# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Vision verifier — a chat model judges a few candidates after scoring (docs/vision.md).

Which candidates is the mode's business (`settings.image_mode`), never more than `top_k`, never the catalog:
- `embedding+vision`: exactly the `top_k` the embedding leg retrieved, nearest first (`vector_rank`) —
  none when the query vector is missing, so a dead embedding backend costs no vision calls;
- `vision` (embedding provider `none`): the `top_k` best-scored candidates of the pool the text legs
  (identifiers, trigram, word similarity) and the free pHash gate built.

It never retrieves and never changes the score; it can only move a decision:
- `same` at or above the threshold lifts `no_match` to `review`, and `review` to `match` only when
  `lift_to_match` is on — never past a brand or variant conflict, and past the image-only cap only when
  `lift_image_only` is on as well;
- `different` at or above the threshold vetoes `match` down to `review`;
- anything else (`unsure`, low confidence) leaves the decision alone.
The list comes back ordered by decision, then confirmed-`same` / unjudged / confirmed-`different`, then
the previous (score) order — so a candidate the model confirmed survives the caller's `limit` cut. Every outcome is a zero-score `Reason`, so a reviewer
sees what the model said and why. A model that is down, slow or unparseable leaves the decision alone
too, with a `vision_unavailable` / `vision_unparsed` reason, a logged warning and a response warning —
never silently. The whole step has one deadline, `budget_s`: a call still running then counts as
unavailable, so a slow model costs a `/check/` at most that long. Calls run on one pool per process
(`concurrency` threads), so calls a deadline left behind can never pile up past it.
"""

import functools
import logging
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import replace

from django_lookup.enums import DECISION_RANK, DecisionAuto, ImageMode
from django_lookup.models import Fingerprint
from django_lookup.services import image_service
from django_lookup.services.image_service import QueryImage
from django_lookup.services.query_parser import ParsedQuery
from django_lookup.services.scoring import CONFLICT_FLAGS, FLAG_IMAGE_ONLY, PairScore, Reason
from django_lookup.settings import image_mode
from django_lookup.vision.base import (
    DIFFERENT,
    SAME,
    Listing,
    Verdict,
    VisionConfig,
    VisionProvider,
    VisionUnparsed,
)
from django_lookup.vision.factory import get_vision_provider

logger = logging.getLogger("process")

WARNING_VISION_UNAVAILABLE = "vision_unavailable"
REASON_VISION_VERDICT = "vision_verdict"
REASON_VISION_UNAVAILABLE = "vision_unavailable"
REASON_VISION_UNPARSED = "vision_unparsed"
_LABELS = {
    REASON_VISION_UNAVAILABLE: "Vision model unavailable",
    REASON_VISION_UNPARSED: "Vision model answer could not be read",
}
_VERDICT_RANK = {SAME: 1, DIFFERENT: -1}
_Scored = tuple[Fingerprint, PairScore]


def verify(parsed: ParsedQuery, image: QueryImage | None, scored: list[_Scored]) -> tuple[list[_Scored], list[str]]:
    """Judge the candidates the mode picks from an already ranked list (module docstring). Off -> zero calls."""
    provider = get_vision_provider()
    if provider is None or image is None or not image.data:
        return scored, []
    config = provider.config
    query = Listing(name=parsed.name_norm, image=image.data)
    picked = picked_for_mode(scored, config.top_k)
    sources = {index: image_service.catalog_image_source(scored[index][0]) for index in picked}
    picked = [index for index in picked if sources[index]]  # no picture, no signal: skip the call
    reasons = _judge_all(provider, query, [(scored[index][0], sources[index]) for index in picked])
    result = list(scored)
    for index, reason in zip(picked, reasons, strict=True):
        if reason is not None:
            row, pair = scored[index]
            result[index] = (row, _applied(pair, reason, config))
    result.sort(key=lambda pair: _judged_rank(pair[1], config), reverse=True)  # stable: score order within
    degraded = any(reason is not None and reason.code != REASON_VISION_VERDICT for reason in reasons)
    return result, [WARNING_VISION_UNAVAILABLE] if degraded else []


@functools.cache
def _pool(workers: int) -> ThreadPoolExecutor:
    """One pool per process and size: the cap on vision calls in flight, across every request."""
    return ThreadPoolExecutor(max_workers=workers, thread_name_prefix="lookup-vision")


def _judge_all(provider: VisionProvider, query: Listing, jobs: list[tuple[Fingerprint, str]]) -> list[Reason | None]:
    """One reason per job, in job order, within `budget_s`. A call still running at the deadline is left to
    finish on its own (its HTTP timeout, never above `budget_s`, ends it) and counts as unavailable."""
    pool = _pool(provider.config.concurrency)
    futures = [pool.submit(_judge, provider, query, row, source) for row, source in jobs]
    done, pending = wait(futures, timeout=provider.config.budget_s)
    for future in pending:
        future.cancel()  # not started yet: never starts
    return [_outcome(future, done, provider, row) for future, (row, _) in zip(futures, jobs, strict=True)]


def _outcome(future: Future, done: set[Future], provider: VisionProvider, row: Fingerprint) -> Reason | None:
    if future in done:
        return future.result()
    late = TimeoutError(f"no answer within budget_s={provider.config.budget_s:g}s")
    return _failure(REASON_VISION_UNAVAILABLE, provider, row, late)


def _judged_rank(pair: PairScore, config: VisionConfig) -> tuple[int, int]:
    """Decision first; within one decision a confident `same` before the unjudged, a confident
    `different` after them — so what the model confirmed survives the caller's `limit` cut."""
    verdict = next((reason for reason in pair.reasons if reason.code == REASON_VISION_VERDICT), None)
    return DECISION_RANK[pair.decision], _VERDICT_RANK.get(_confident_verdict(verdict, config), 0)


def _confident_verdict(reason: Reason | None, config: VisionConfig) -> str | None:
    """The verdict of a `vision_verdict` reason at or above the threshold, else None."""
    if reason is None or reason.code != REASON_VISION_VERDICT:
        return None
    if float(reason.observed["confidence"]) < config.threshold:
        return None
    return reason.observed["verdict"]


def picked_for_mode(scored: list[_Scored], top_k: int) -> list[int]:
    """Indexes of the candidates the vision model judges: the embedding leg's nearest `top_k` when an
    embedding provider is on, else the `top_k` best-scored of the text legs' pool."""
    if image_mode() == ImageMode.EMBEDDING_VISION:
        retrieved = sorted((row.vector_rank, index) for index, (row, _) in enumerate(scored) if _retrieved(row))
        return [index for _, index in retrieved[:top_k]]
    return list(range(min(top_k, len(scored))))


def _retrieved(row: Fingerprint) -> bool:
    return getattr(row, "vector_rank", None) is not None


def _judge(provider: VisionProvider, query: Listing, row: Fingerprint, source: str) -> Reason | None:
    """One model call -> one reason. Runs in a worker thread: no DB access here. Never raises: a provider
    that fails in a way nobody foresaw still leaves the decision alone, it does not fail the request."""
    if (data := image_service.prepared_image(source)) is None:
        return None
    try:
        verdict = provider.compare(query, Listing(name=row.name_norm, image=data))
    except VisionUnparsed as exc:
        return _failure(REASON_VISION_UNPARSED, provider, row, exc)
    except Exception as exc:  # VisionError, or anything a third-party provider raises
        return _failure(REASON_VISION_UNAVAILABLE, provider, row, exc)
    return _verdict_reason(provider.model_id, verdict)


def _failure(code: str, provider: VisionProvider, row: Fingerprint, exc: Exception) -> Reason:
    """The error text goes to the log only: it can carry internal hosts and model output."""
    logger.warning("lookup: vision check of %s:%s failed (%s)", row.kind, row.ref, exc)
    observed = {"model": provider.model_id, "error": type(exc).__name__}
    return Reason(code=code, label=_LABELS[code], score=0, observed=observed)


def _verdict_reason(model_id: str, verdict: Verdict) -> Reason:
    label = f"Vision model says {verdict.verdict} ({verdict.confidence:.2f}): {verdict.reason}"
    observed = {
        "model": model_id,
        "verdict": verdict.verdict,
        "confidence": str(verdict.confidence),  # unrounded: the threshold reads it back
        "reason": verdict.reason,
    }
    return Reason(code=REASON_VISION_VERDICT, label=label, score=0, observed=observed)


def _applied(pair: PairScore, reason: Reason, config: VisionConfig) -> PairScore:
    return replace(pair, decision=_decision(pair, reason, config), reasons=[*pair.reasons, reason])


def _decision(pair: PairScore, reason: Reason, config: VisionConfig) -> str:
    verdict = _confident_verdict(reason, config)
    if verdict == DIFFERENT and pair.decision == DecisionAuto.MATCH:
        return DecisionAuto.REVIEW
    if verdict == SAME and not pair.flags & CONFLICT_FLAGS:
        return _lifted(pair, config)
    return pair.decision


def _lifted(pair: PairScore, config: VisionConfig) -> str:
    """One step up: `no_match` -> `review` (a human looks); `review` -> `match` only with `lift_to_match`,
    and for image-only evidence only with `lift_image_only` too. A model's own confidence is not
    calibrated, so by default it sends a candidate to a human, never past one."""
    if pair.decision == DecisionAuto.NO_MATCH:
        return DecisionAuto.REVIEW
    if pair.decision != DecisionAuto.REVIEW or not config.lift_to_match:
        return pair.decision
    if FLAG_IMAGE_ONLY in pair.flags and not config.lift_image_only:
        return pair.decision
    return DecisionAuto.MATCH
