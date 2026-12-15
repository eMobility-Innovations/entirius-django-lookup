# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Vision verifier: reply parsing, the chat provider's wire shape and backoff, and how a verdict moves
a decision (lift, veto, no-op, conflicts, image-only cap, degradation, off = zero calls)."""

import threading
import time

import pytest
from django.core.exceptions import ImproperlyConfigured
from django.test import override_settings

from django_lookup.embedding import transport
from django_lookup.enums import DecisionAuto, ImageMode
from django_lookup.management.commands import lookup_doctor
from django_lookup.models import Fingerprint
from django_lookup.services import image_service, vision_service
from django_lookup.services.image_service import QueryImage
from django_lookup.services.query_parser import ParsedQuery
from django_lookup.services.scoring import FLAG_BRAND_CONFLICT, FLAG_IMAGE_ONLY, PairScore
from django_lookup.settings import image_mode
from django_lookup.vision.base import Listing, Verdict, VisionConfig, VisionError, VisionProvider, VisionUnparsed
from django_lookup.vision.chat_provider import ChatVisionProvider
from django_lookup.vision.factory import get_vision_provider
from django_lookup.vision.parsing import parse_verdict
from tests import images

URL = "https://93.184.216.34/v1/chat/completions"
FAKE = "tests.test_vision.FakeVision"
QUERY = ParsedQuery(name_norm="scooter tyre 10x2")
IMAGE = QueryImage(phash=0, model_id="m", data=b"query-jpeg")


class FakeVision(VisionProvider):
    """Answers `ANSWER` (a Verdict or an exception) and counts calls."""

    ANSWER: Verdict | Exception = Verdict("same", 0.95, "same tread and hub")
    CALLS: list[tuple[str, str]] = []

    def compare(self, query: Listing, candidate: Listing) -> Verdict:
        FakeVision.CALLS.append((query.name, candidate.name))
        if isinstance(FakeVision.ANSWER, Exception):
            raise FakeVision.ANSWER
        return FakeVision.ANSWER


@pytest.fixture(autouse=True)
def _vision(monkeypatch):
    FakeVision.ANSWER, FakeVision.CALLS = Verdict("same", 0.95, "same tread and hub"), []
    monkeypatch.setattr(image_service, "catalog_image_source", lambda row: f"https://example.com/{row.ref}.jpg")
    monkeypatch.setattr(image_service, "prepared_image", lambda source: b"candidate-jpeg")
    with override_settings(LOOKUP_VISION={"provider": FAKE, "model": "vision-model", "threshold": 0.8, "top_k": 3}):
        yield


def _row(index: int, vector_rank: int | None) -> Fingerprint:
    row = Fingerprint(kind="fake", ref=str(index), name_norm=f"item {index}")
    row.vector_rank = vector_rank  # what blocking.candidates tags
    return row


def _scored(*decisions: str, flags: frozenset[str] = frozenset(), ranks: list | None = None) -> list:
    """Candidates in score order; by default each is also the embedding leg's next-nearest (the suite's
    settings have an embedding provider and LOOKUP_VISION on -> mode embedding+vision)."""
    ranks = list(range(len(decisions))) if ranks is None else ranks
    rows = [_row(index, rank) for index, rank in enumerate(ranks)]
    return [
        (row, PairScore(score=60 - index, decision=d, reasons=[], flags=flags))
        for index, (row, d) in enumerate(zip(rows, decisions, strict=True))
    ]


def _judged() -> set[str]:
    return {candidate for _, candidate in FakeVision.CALLS}


def _decisions(scored: list) -> list[str]:
    return [pair.decision for _, pair in scored]


# --- parsing -------------------------------------------------------------------------------------


def test_a_fenced_reply_with_chatter_still_parses():
    text = 'Sure.\n```json\n{"verdict": "Same", "confidence": 1.7, "reason": "identical"}\n```'
    assert parse_verdict(text) == Verdict("same", 1.0, "identical")


@pytest.mark.parametrize(
    "text",
    [
        "I think they match.",
        '{"verdict": "maybe", "confidence": 0.9}',
        "{not json}",
        '{"verdict": "same", "confidence": "high"}',
        '{"verdict": "same", "confidence": NaN}',
        '{"verdict": "same", "confidence": true}',
        "",
    ],
)
def test_junk_is_unparsed_never_guessed(text):
    with pytest.raises(VisionUnparsed):
        parse_verdict(text)


def test_braces_in_the_prose_around_the_verdict_do_not_hide_it():
    text = 'Format {verdict}: {"verdict": "different", "confidence": 0.9, "reason": "x"} (see {notes})'
    assert parse_verdict(text) == Verdict("different", 0.9, "x")


# --- the chat provider ---------------------------------------------------------------------------


class _Response:
    def __init__(self, payload: dict | None = None, status_code: int = 200):
        self.payload, self.status_code = payload or {}, status_code

    @property
    def ok(self) -> bool:
        return self.status_code < 400

    def json(self) -> dict:
        return self.payload


def _chat(content: str) -> _Response:
    return _Response({"choices": [{"message": {"content": content}}]})


def _provider(**extra) -> ChatVisionProvider:
    return ChatVisionProvider(VisionConfig(provider="chat", url=URL, model="vision-model", api_key="k", **extra))


def test_the_chat_provider_sends_both_pictures_as_data_urls_with_the_extra_body(monkeypatch):
    sent = []
    monkeypatch.setattr(
        transport.requests,
        "post",
        lambda url, json, headers, timeout: (
            sent.append((json, headers)) or _chat('{"verdict": "different", "confidence": 0.9, "reason": "other hub"}')
        ),
    )
    extra_body = {"chat_template_kwargs": {"enable_thinking": False}, "model": "other", "messages": []}
    verdict = _provider(extra_body=extra_body).compare(Listing("a", b"one"), Listing("b", b"two"))
    body, headers = sent[0]
    images = [part["image_url"]["url"] for part in body["messages"][1]["content"] if part["type"] == "image_url"]
    assert verdict == Verdict("different", 0.9, "other hub")
    assert images == [transport.data_url(b"one"), transport.data_url(b"two")]
    assert body["model"] == "vision-model" and body["chat_template_kwargs"] == {"enable_thinking": False}
    assert headers == {"Authorization": "Bearer k"}


def test_a_busy_backend_is_retried_then_answers(monkeypatch):
    answers = iter(
        [
            _Response(status_code=429),
            _Response(status_code=503),
            _chat('{"verdict": "same", "confidence": 0.9, "reason": "x"}'),
        ]
    )
    monkeypatch.setattr(transport.requests, "post", lambda *args, **kwargs: next(answers))
    monkeypatch.setattr(transport.time, "sleep", lambda seconds: None)
    assert _provider().compare(Listing("a", b"1"), Listing("b", b"2")).verdict == "same"


def test_a_backend_that_stays_busy_is_a_vision_error(monkeypatch):
    monkeypatch.setattr(transport.requests, "post", lambda *args, **kwargs: _Response(status_code=503))
    monkeypatch.setattr(transport.time, "sleep", lambda seconds: None)
    with pytest.raises(VisionError, match="vision backend still busy"):
        _provider().compare(Listing("a", b"1"), Listing("b", b"2"))


def test_content_in_parts_instead_of_text_is_unparsed(monkeypatch):
    parts = _Response({"choices": [{"message": {"content": [{"type": "text", "text": "{}"}]}}]})
    monkeypatch.setattr(transport.requests, "post", lambda *args, **kwargs: parts)
    with pytest.raises(VisionUnparsed):
        _provider().compare(Listing("a", b"1"), Listing("b", b"2"))


def test_a_reply_without_choices_is_unparsed(monkeypatch):
    monkeypatch.setattr(transport.requests, "post", lambda *args, **kwargs: _Response({"data": []}))
    with pytest.raises(VisionUnparsed):
        _provider().compare(Listing("a", b"1"), Listing("b", b"2"))


def test_an_unknown_provider_name_is_a_configuration_error():
    with override_settings(LOOKUP_VISION={"provider": "gpt"}), pytest.raises(ImproperlyConfigured):
        get_vision_provider()


@pytest.mark.parametrize("setting", [{"treshold": 0.9}, {"threshold": 1.5}, {"top_k": 0}, {"budget_s": 0}])
def test_a_misspelt_or_out_of_range_setting_is_a_configuration_error(setting):
    with override_settings(LOOKUP_VISION={"provider": FAKE, **setting}), pytest.raises(ImproperlyConfigured):
        get_vision_provider()


def test_no_call_may_outlive_the_budget():
    with override_settings(LOOKUP_VISION={"provider": FAKE, "timeout_s": 30, "budget_s": 5}):
        assert get_vision_provider().config.timeout_s == 5


# --- how a verdict moves the decision ------------------------------------------------------------


def test_off_makes_zero_calls_and_changes_nothing():
    scored = _scored(DecisionAuto.REVIEW)
    with override_settings(LOOKUP_VISION={"provider": "none"}):
        assert vision_service.verify(QUERY, IMAGE, scored) == (scored, [])
    assert FakeVision.CALLS == []


def test_same_above_the_threshold_keeps_review_by_default_and_says_why():
    scored, warnings = vision_service.verify(QUERY, IMAGE, _scored(DecisionAuto.REVIEW))
    reason = scored[0][1].reasons[-1]
    assert _decisions(scored) == [DecisionAuto.REVIEW] and warnings == []
    assert reason.code == vision_service.REASON_VISION_VERDICT and reason.score == 0
    assert reason.observed == {
        "model": "vision-model",
        "verdict": "same",
        "confidence": "0.95",
        "reason": "same tread and hub",
    }


def test_same_lifts_review_to_match_only_with_lift_to_match():
    with override_settings(LOOKUP_VISION={"provider": FAKE, "lift_to_match": True}):
        scored, _ = vision_service.verify(QUERY, IMAGE, _scored(DecisionAuto.REVIEW))
    assert _decisions(scored) == [DecisionAuto.MATCH]


def test_different_above_the_threshold_vetoes_a_match():
    FakeVision.ANSWER = Verdict("different", 0.9, "different rim size")
    scored, _ = vision_service.verify(QUERY, IMAGE, _scored(DecisionAuto.MATCH))
    assert _decisions(scored) == [DecisionAuto.REVIEW]


@pytest.mark.parametrize(
    "answer", [Verdict("unsure", 0.99, "blurry"), Verdict("same", 0.5, "maybe"), Verdict("same", 0.799, "edge")]
)
def test_unsure_or_low_confidence_records_the_verdict_and_changes_nothing(answer):
    FakeVision.ANSWER = answer
    scored, _ = vision_service.verify(QUERY, IMAGE, _scored(DecisionAuto.REVIEW))
    assert (
        _decisions(scored) == [DecisionAuto.REVIEW]
        and scored[0][1].reasons[-1].code == vision_service.REASON_VISION_VERDICT
    )


def test_a_brand_conflict_is_never_lifted():
    scored, _ = vision_service.verify(
        QUERY, IMAGE, _scored(DecisionAuto.REVIEW, flags=frozenset({FLAG_BRAND_CONFLICT}))
    )
    assert _decisions(scored) == [DecisionAuto.REVIEW]


def test_image_only_evidence_stays_at_review_unless_the_setting_allows_lifting_it():
    flags = frozenset({FLAG_IMAGE_ONLY})
    assert _decisions(vision_service.verify(QUERY, IMAGE, _scored(DecisionAuto.REVIEW, flags=flags))[0]) == ["review"]
    with override_settings(LOOKUP_VISION={"provider": FAKE, "lift_to_match": True}):
        assert _decisions(vision_service.verify(QUERY, IMAGE, _scored(DecisionAuto.REVIEW, flags=flags))[0]) == [
            "review"
        ]
    with override_settings(LOOKUP_VISION={"provider": FAKE, "lift_to_match": True, "lift_image_only": True}):
        assert _decisions(vision_service.verify(QUERY, IMAGE, _scored(DecisionAuto.REVIEW, flags=flags))[0]) == [
            "match"
        ]


@pytest.mark.parametrize(
    ("failure", "code"),
    [
        (VisionError("timed out"), vision_service.REASON_VISION_UNAVAILABLE),
        (VisionUnparsed("no JSON"), vision_service.REASON_VISION_UNPARSED),
        (RuntimeError("a third-party provider broke"), vision_service.REASON_VISION_UNAVAILABLE),
    ],
)
def test_a_failing_model_leaves_the_decision_but_says_so(failure, code, caplog):
    FakeVision.ANSWER = failure
    scored, warnings = vision_service.verify(QUERY, IMAGE, _scored(DecisionAuto.REVIEW))
    assert _decisions(scored) == [DecisionAuto.REVIEW] and scored[0][1].reasons[-1].code == code
    assert warnings == [vision_service.WARNING_VISION_UNAVAILABLE] and "vision check" in caplog.text
    assert str(failure) not in scored[0][1].reasons[-1].label  # the error text stays in the log


def test_a_candidate_without_a_picture_is_skipped_not_replaced(monkeypatch):
    monkeypatch.setattr(image_service, "catalog_image_source", lambda row: "" if row.ref == "1" else "https://x/y.jpg")
    vision_service.verify(QUERY, IMAGE, _scored(*[DecisionAuto.REVIEW] * 5))
    assert _judged() == {"item 0", "item 2"}  # 1 has no picture, 3 and 4 are past top_k


# --- the three modes: which candidates the model judges ------------------------------------------


@pytest.mark.parametrize(
    ("enabled", "embedding", "vision", "mode"),
    [
        (True, "http", FAKE, ImageMode.EMBEDDING_VISION),
        (True, "http", "none", ImageMode.EMBEDDING),
        (True, "none", FAKE, ImageMode.VISION),
        (True, "none", "none", ImageMode.HASH_ONLY),
        (False, "http", FAKE, ImageMode.OFF),
    ],
)
def test_the_mode_is_read_from_the_three_settings(enabled, embedding, vision, mode):
    with override_settings(
        LOOKUP_IMAGE_ENABLED=enabled, LOOKUP_EMBEDDING={"provider": embedding}, LOOKUP_VISION={"provider": vision}
    ):
        assert image_mode() == mode


def test_embedding_plus_vision_judges_exactly_the_embedding_top_k():
    # Score order: two text-only hits first, then the embedding neighbours ranked 3, 0, 4, 1, 2.
    ranks = [None, None, 3, 0, 4, 1, 2]
    scored, _ = vision_service.verify(QUERY, IMAGE, _scored(*[DecisionAuto.REVIEW] * 7, ranks=ranks))
    assert _judged() == {"item 3", "item 5", "item 6"}  # vector_rank 0, 1, 2 — never the text hits
    assert [pair.reasons[-1].code for _, pair in scored[:3]] == [vision_service.REASON_VISION_VERDICT] * 3


def test_embedding_plus_vision_without_embedding_neighbours_makes_no_call():
    """A degraded query vector means the embedding leg retrieved nothing — the model is not asked to
    judge the text hits instead."""
    vision_service.verify(QUERY, IMAGE, _scored(DecisionAuto.REVIEW, DecisionAuto.MATCH, ranks=[None, None]))
    assert FakeVision.CALLS == []


def test_embedding_only_makes_zero_vision_calls():
    with override_settings(LOOKUP_VISION={"provider": "none"}):
        scored = _scored(DecisionAuto.REVIEW, DecisionAuto.NO_MATCH)
        assert image_mode() == ImageMode.EMBEDDING
        assert vision_service.verify(QUERY, IMAGE, scored) == (scored, [])
    assert FakeVision.CALLS == []


def test_vision_only_judges_the_top_k_of_the_text_pool_whatever_their_decision():
    decisions = [DecisionAuto.MATCH, DecisionAuto.NO_MATCH, DecisionAuto.REVIEW, DecisionAuto.REVIEW]
    with override_settings(LOOKUP_EMBEDDING={"provider": "none"}):
        assert image_mode() == ImageMode.VISION
        vision_service.verify(QUERY, IMAGE, _scored(*decisions, ranks=[None] * 4))
    assert _judged() == {"item 0", "item 1", "item 2"}  # the best-scored three, no_match included


def test_vision_only_never_calls_the_embedding_backend(monkeypatch):
    def refuse():
        raise AssertionError("mode vision must not reach the embedding backend")

    monkeypatch.setattr(image_service, "get_embedding_provider", refuse)
    with override_settings(LOOKUP_EMBEDDING={"provider": "none"}):
        prepared = image_service.prepare_query(images.encode(images.product_image(7)))
    assert prepared.vector is None and prepared.degraded is False and prepared.data


def test_same_lifts_no_match_to_review_never_straight_to_match():
    scored, _ = vision_service.verify(QUERY, IMAGE, _scored(DecisionAuto.NO_MATCH))
    assert _decisions(scored) == [DecisionAuto.REVIEW]


def test_a_conflicted_no_match_is_not_lifted():
    flags = frozenset({FLAG_BRAND_CONFLICT})
    scored, _ = vision_service.verify(QUERY, IMAGE, _scored(DecisionAuto.NO_MATCH, flags=flags))
    assert _decisions(scored) == [DecisionAuto.NO_MATCH]


def test_a_confirmed_candidate_moves_ahead_within_its_decision(monkeypatch):
    answers = {"item 0": Verdict("different", 0.9, "x"), "item 1": Verdict("unsure", 0.9, "x")}
    # Answer by candidate, not through the shared ANSWER: the calls run in worker threads.
    monkeypatch.setattr(
        FakeVision, "compare", lambda self, query, candidate: answers.get(candidate.name, Verdict("same", 0.9, "x"))
    )
    scored, _ = vision_service.verify(QUERY, IMAGE, _scored(*[DecisionAuto.REVIEW] * 3))
    # item 2 (confirmed same) leads; then unsure item 1; item 0 (confirmed different) last.
    assert [row.ref for row, _ in scored] == ["2", "1", "0"]


def test_a_model_slower_than_the_budget_costs_the_budget_not_the_timeout(monkeypatch, caplog):
    release = threading.Event()
    monkeypatch.setattr(
        FakeVision, "compare", lambda self, query, candidate: release.wait(5) and Verdict("same", 1, "")
    )
    started = time.monotonic()
    with override_settings(LOOKUP_VISION={"provider": FAKE, "budget_s": 0.1}):
        scored, warnings = vision_service.verify(QUERY, IMAGE, _scored(DecisionAuto.REVIEW, DecisionAuto.NO_MATCH))
    release.set()
    assert time.monotonic() - started < 2
    assert _decisions(scored) == [DecisionAuto.REVIEW, DecisionAuto.NO_MATCH]
    assert {pair.reasons[-1].code for _, pair in scored} == {vision_service.REASON_VISION_UNAVAILABLE}
    assert warnings == [vision_service.WARNING_VISION_UNAVAILABLE] and "budget_s=0.1s" in caplog.text


def test_no_query_picture_means_no_call():
    vision_service.verify(QUERY, None, _scored(DecisionAuto.REVIEW))
    assert FakeVision.CALLS == []


# --- lookup_doctor -------------------------------------------------------------------------------


def test_the_doctor_fails_a_model_that_cannot_tell_black_from_white():
    assert lookup_doctor._vision_check().ok is False  # FakeVision says "same" for every pair


def test_the_doctor_passes_a_model_that_reads_the_pictures(monkeypatch):
    monkeypatch.setattr(
        FakeVision, "compare", lambda self, a, b: Verdict("same" if a.image == b.image else "different", 1, "")
    )
    assert lookup_doctor._vision_check().ok is True


def test_the_doctor_skips_the_vision_probe_when_the_image_layer_is_off():
    with override_settings(LOOKUP_IMAGE_ENABLED=False):
        check = lookup_doctor._vision_check()
    assert check.ok and "skipped" in check.detail and FakeVision.CALLS == []


def test_the_doctor_in_vision_mode_skips_every_embedding_probe(monkeypatch):
    def refuse():
        raise AssertionError("mode vision must not reach the embedding backend")

    monkeypatch.setattr(lookup_doctor, "get_embedding_provider", refuse)
    with override_settings(LOOKUP_EMBEDDING={"provider": "none"}):
        checks = [
            lookup_doctor._settings_check(),
            lookup_doctor._provider_check(),
            lookup_doctor._discrimination_check(),
        ]
        worker = lookup_doctor._worker_check(timeout=1)
    assert all(check.ok for check in [*checks, worker])
    assert "mode=vision" in checks[0].detail and all("skipped" in check.detail for check in [*checks[1:], worker])
