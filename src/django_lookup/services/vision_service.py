# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Vision verifier — a chat model re-checks the best few candidates after scoring (docs/vision.md).

It never retrieves and never changes the score; it can only move a decision:
- `same` at or above the threshold lifts `review` to `match` — never past a brand or variant conflict,
  and past the image-only cap only when `lift_image_only` is on;
- `different` at or above the threshold vetoes `match` down to `review`;
- anything else (`unsure`, low confidence) leaves the decision alone.
Every outcome is a zero-score `Reason`, so a reviewer sees what the model said and why. A model that
is down, slow or unparseable leaves the decision alone too, with a `vision_unavailable` /
`vision_unparsed` reason, a logged warning and a response warning — never silently.
"""

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

from django_lookup.enums import DecisionAuto
from django_lookup.models import Fingerprint
from django_lookup.services import image_service
from django_lookup.services.image_service import QueryImage
from django_lookup.services.query_parser import ParsedQuery
from django_lookup.services.scoring import CONFLICT_FLAGS, FLAG_IMAGE_ONLY, PairScore, Reason
from django_lookup.vision.base import (
    DIFFERENT,
    SAME,
    Listing,
    Verdict,
    VisionConfig,
    VisionError,
    VisionProvider,
    VisionUnparsed,
)
from django_lookup.vision.factory import get_vision_provider

logger = logging.getLogger("process")

WARNING_VISION_UNAVAILABLE = "vision_unavailable"
_VERIFIABLE = frozenset({DecisionAuto.MATCH, DecisionAuto.REVIEW})
_Scored = tuple[Fingerprint, PairScore]


def verify(parsed: ParsedQuery, image: QueryImage | None, scored: list[_Scored]) -> tuple[list[_Scored], list[str]]:
    """Re-check the top `top_k` verifiable candidates of an already ranked list. Off -> zero calls."""
    provider = get_vision_provider()
    if provider is None or image is None or not image.data:
        return scored, []
    config = provider.config
    query = Listing(name=parsed.name_norm, image=image.data)
    picked = [index for index, (_, pair) in enumerate(scored) if pair.decision in _VERIFIABLE][: config.top_k]
    sources = {index: image_service.catalog_image_source(scored[index][0]) for index in picked}
    picked = [index for index in picked if sources[index]]  # no picture, no signal: skip the call
    with ThreadPoolExecutor(max_workers=max(1, config.concurrency)) as pool:
        reasons = list(pool.map(lambda index: _judge(provider, query, scored[index][0], sources[index]), picked))
    result = list(scored)
    for index, reason in zip(picked, reasons, strict=True):
        if reason is not None:
            row, pair = scored[index]
            result[index] = (row, _applied(pair, reason, config))
    degraded = any(reason is not None and reason.code != "vision_verdict" for reason in reasons)
    return result, [WARNING_VISION_UNAVAILABLE] if degraded else []


def _judge(provider: VisionProvider, query: Listing, row: Fingerprint, source: str) -> Reason | None:
    """One model call -> one reason. Runs in a worker thread: no DB access here."""
    if (data := image_service.prepared_image(source)) is None:
        return None
    try:
        verdict = provider.compare(query, Listing(name=row.name_norm, image=data))
    except VisionUnparsed as exc:
        return _failure("vision_unparsed", "Vision model answer could not be read", provider, row, exc)
    except VisionError as exc:
        return _failure("vision_unavailable", "Vision model unavailable", provider, row, exc)
    return _verdict_reason(provider.model_id, verdict)


def _failure(code: str, label: str, provider: VisionProvider, row: Fingerprint, exc: Exception) -> Reason:
    logger.warning("lookup: vision check of %s:%s failed (%s)", row.kind, row.ref, exc)
    return Reason(code=code, label=f"{label}: {exc}", score=0, observed={"model": provider.model_id})


def _verdict_reason(model_id: str, verdict: Verdict) -> Reason:
    label = f"Vision model says {verdict.verdict} ({verdict.confidence:.2f}): {verdict.reason}"
    observed = {
        "model": model_id,
        "verdict": verdict.verdict,
        "confidence": f"{verdict.confidence:.2f}",
        "reason": verdict.reason,
    }
    return Reason(code="vision_verdict", label=label, score=0, observed=observed)


def _applied(pair: PairScore, reason: Reason, config: VisionConfig) -> PairScore:
    return replace(pair, decision=_decision(pair, reason, config), reasons=[*pair.reasons, reason])


def _decision(pair: PairScore, reason: Reason, config: VisionConfig) -> str:
    if reason.code != "vision_verdict" or float(reason.observed["confidence"]) < config.threshold:
        return pair.decision
    verdict = reason.observed["verdict"]
    if verdict == DIFFERENT and pair.decision == DecisionAuto.MATCH:
        return DecisionAuto.REVIEW
    if verdict == SAME and pair.decision == DecisionAuto.REVIEW and _liftable(pair.flags, config):
        return DecisionAuto.MATCH
    return pair.decision


def _liftable(flags: frozenset[str], config: VisionConfig) -> bool:
    if flags & CONFLICT_FLAGS:
        return False
    return FLAG_IMAGE_ONLY not in flags or config.lift_image_only
