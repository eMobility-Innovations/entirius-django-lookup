# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The three image modes end to end through `check()` (docs/vision.md § Modes):

- `embedding+vision` — the vision model judges exactly the embedding leg's top `top_k`;
- `embedding` — zero vision calls;
- `vision` — zero embedding calls; the model judges the text legs' best `top_k`, never the catalog.

The catalog holds text twins of the query (similar names, no picture vector) and picture twins (unrelated
names, vectors at a known cosine to the query picture), so which ones the model saw says which leg fed it.
"""

import math

import pytest
from django.test import override_settings

from django_lookup.enums import FingerprintKind
from django_lookup.models import Fingerprint
from django_lookup.providers.base import ProviderItem
from django_lookup.schemas.requests.lookup import LookupQuery
from django_lookup.services import image_service, lookup_service, vision_service
from django_lookup.services.fingerprint_service import build_fingerprint, upsert_fingerprints
from django_lookup.services.image_prep import encode, load_and_crop
from django_lookup.vision.base import Listing, Verdict, VisionError, VisionProvider
from tests import fake_embedding, images, vectors

pytestmark = pytest.mark.django_db

PHOTO = images.encode(images.product_image(31))
QUERY_NAME = "Opona terenowa hulajnoga 10x2.5"
TEXT_TWINS = {
    "TXT-1": "Opona terenowa hulajnoga 10x2.5",
    "TXT-2": "Opona terenowa hulajnoga 10x2.5 Xiaomi",
    "TXT-3": "Opona terenowa hulajnoga 10x2.5 detka",
    "TXT-4": "Opona terenowa hulajnoga 10x2.5 zestaw",
}
# Picture twins, nearest first; names share nothing with the query.
PICTURE_TWINS = {"IMG-1": 0.99, "IMG-2": 0.97, "IMG-3": 0.95, "IMG-4": 0.93}
PICTURE_NAMES = {"IMG-1": "Kask rowerowy", "IMG-2": "Lampka przednia", "IMG-3": "Dzwonek stalowy", "IMG-4": "Pompka"}
FAKE = "tests.test_modes.FakeVision"
VISION = {"provider": FAKE, "model": "vision-model", "threshold": 0.8, "top_k": 3}
SCOPE = [FingerprintKind.PIM_PRODUCT.value]


class FakeVision(VisionProvider):
    """Says `same` to everything and records which candidate names it was shown."""

    SEEN: list[str] = []

    def compare(self, query: Listing, candidate: Listing) -> Verdict:
        FakeVision.SEEN.append(candidate.name)
        return Verdict("same", 0.95, "same product")


@pytest.fixture
def catalog(pim_provider, monkeypatch):
    FakeVision.SEEN = []
    monkeypatch.setattr(image_service, "prepared_image", lambda source: b"candidate-jpeg")
    for ref, name in {**TEXT_TWINS, **PICTURE_NAMES}.items():
        item = ProviderItem(ref=ref, name_by_lang={"pl": name}, image_path_or_url=f"https://example.com/{ref}.jpg")
        pim_provider.add(item)
        upsert_fingerprints([build_fingerprint(item, FingerprintKind.PIM_PRODUCT)])
    query_vector = _unit(fake_embedding.vector_for(encode(load_and_crop(PHOTO))))
    for seed, (ref, cosine) in enumerate(PICTURE_TWINS.items()):
        Fingerprint.objects.filter(ref=ref).update(
            image_vec=vectors.similar_to(query_vector, cosine, seed=seed), vec_model=fake_embedding.MODEL_ID
        )
    return pim_provider


def _check(limit: int = 10) -> lookup_service.CheckResult:
    query = LookupQuery(name=QUERY_NAME, scope=SCOPE, limit=limit)
    return lookup_service.check(query, image_data=PHOTO, log=False)


def _names(refs: list[str]) -> set[str]:
    """What the model is shown as a candidate's name: the indexed `name_norm`."""
    return set(Fingerprint.objects.filter(ref__in=refs).values_list("name_norm", flat=True))


def _unit(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    return [value / norm for value in vector]


def test_embedding_plus_vision_judges_exactly_the_embedding_top_k(catalog):
    with override_settings(LOOKUP_VISION=VISION):
        result = _check(limit=3)
    assert sorted(FakeVision.SEEN) == sorted(_names(["IMG-1", "IMG-2", "IMG-3"]))  # never a text twin, never IMG-4
    # Judged before the limit cut and ranked by what the model confirmed: all three survive limit=3.
    assert {candidate.ref for candidate in result.candidates} == {"IMG-1", "IMG-2", "IMG-3"}
    assert all(candidate.reasons[-1].code == vision_service.REASON_VISION_VERDICT for candidate in result.candidates)


def test_embedding_only_makes_zero_vision_calls(catalog):
    with override_settings(LOOKUP_VISION={"provider": "none"}):
        result = _check()
    assert FakeVision.SEEN == [] and fake_embedding.CALLS == [1]  # the query picture, embedded once
    assert {"IMG-1", "IMG-2"} <= {candidate.ref for candidate in result.candidates}
    assert not any(reason.code.startswith("vision") for c in result.candidates for reason in c.reasons)


def test_vision_only_makes_zero_embedding_calls_and_judges_the_text_legs(catalog):
    with override_settings(LOOKUP_VISION=VISION, LOOKUP_EMBEDDING={"provider": "none"}):
        result = _check()
    assert fake_embedding.CALLS == []
    assert len(FakeVision.SEEN) == 3 and set(FakeVision.SEEN) <= _names(list(TEXT_TWINS))
    assert not {candidate.ref for candidate in result.candidates} & set(PICTURE_TWINS)  # no vector leg at all
    assert lookup_service.WARNING_IMAGE_UNAVAILABLE not in result.warnings  # no vector leg by design, not degraded


def test_search_never_asks_the_vision_model(catalog):
    with override_settings(LOOKUP_VISION=VISION):
        lookup_service.search(LookupQuery(name=QUERY_NAME, scope=SCOPE), image_data=PHOTO)
    assert FakeVision.SEEN == []


def test_a_failing_vision_model_is_reported_in_the_check_warnings(catalog, monkeypatch):
    def down(self, query, candidate):
        raise VisionError("vision request failed")

    monkeypatch.setattr(FakeVision, "compare", down)
    with override_settings(LOOKUP_VISION=VISION):
        result = _check()
    assert vision_service.WARNING_VISION_UNAVAILABLE in result.warnings
