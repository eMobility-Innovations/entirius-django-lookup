# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Name languages: which translation is the fingerprint's `name_norm` (`LOOKUP_NAME_LANGUAGES`) and
which other translations are indexed beside it in `name_alt_norm` (`LOOKUP_NAME_ALT_LANGUAGES`,
off by default). A catalog kept in one language and queried in another must still match by name.
"""

import pytest
from django.test import override_settings

from django_lookup.enums import FingerprintKind
from django_lookup.models import Fingerprint
from django_lookup.providers.base import ProviderItem
from django_lookup.schemas.requests.lookup import LookupQuery
from django_lookup.services.blocking import candidates
from django_lookup.services.fingerprint_service import build_fingerprint
from django_lookup.services.image_service import QueryImage
from django_lookup.services.query_parser import parse
from django_lookup.services.scoring import WEIGHTS, score_pair
from tests.fake_embedding import MODEL_ID as MODEL

SCOPE = [FingerprintKind.PIM_PRODUCT]
QUERY_HASH = 0x0F0F0F0F0F0F0F0F
ITEM = ProviderItem(
    ref="VALVE-SHORT",
    name_by_lang={
        "pl": "Zawór bez wycieku adapter krótki",
        "en": "Valve No Leak Adaptor Short",
        "de": "Ventil Kein Leck Adapter kurz",
        "fr": "",
    },
)


def _build(item: ProviderItem = ITEM) -> Fingerprint:
    return build_fingerprint(item, FingerprintKind.PIM_PRODUCT)


# --- fingerprint ---


def test_by_default_the_name_is_polish_first_and_no_translation_is_indexed():
    fp = _build()
    assert fp.name_norm == "zawor bez wycieku adapter krotki"
    assert fp.name_alt_norm == ""


@override_settings(LOOKUP_NAME_LANGUAGES=["en", "pl"])
def test_the_preferred_name_language_is_a_setting():
    assert _build().name_norm == "valve no leak adaptor short"


@override_settings(LOOKUP_NAME_ALT_LANGUAGES=["en", "de", "fr", "it"])
def test_the_listed_translations_are_indexed_beside_the_name_skipping_empty_and_missing():
    fp = _build()
    assert fp.name_norm == "zawor bez wycieku adapter krotki"
    assert fp.name_alt_norm == "valve no leak adaptor short | ventil kein leck adapter kurz"


@override_settings(LOOKUP_NAME_ALT_LANGUAGES=["pl", "en"])
def test_a_translation_equal_to_the_name_is_not_indexed_twice():
    item = ProviderItem(ref="X", name_by_lang={"pl": "Kabel USB-C", "en": "Kabel USB-C"})
    assert _build(item).name_alt_norm == ""


# --- scoring (no database: annotations injected by hand, as in test_relevance) ---


def _image() -> QueryImage:
    return QueryImage(phash=QUERY_HASH, model_id=MODEL, vector=[0.0], degraded=False)


def _variant(ref: str, alt: str) -> Fingerprint:
    """Two variants sharing one packshot and one Polish name; only the English name tells them apart."""
    row = Fingerprint(
        kind="pim_product", ref=ref, name_norm="zawor adapter", name_alt_norm=alt, phash=QUERY_HASH, vec_model=MODEL
    )
    row.name_similarity = 0.05
    row.image_distance = 0.0
    return row


@override_settings(LOOKUP_NAME_ALT_LANGUAGES=["en"])
def test_a_query_in_an_indexed_translation_ranks_the_right_variant_first():
    parsed = parse(LookupQuery(name="Valve No Leak Adaptor Short"))
    short = score_pair(parsed, _variant("SHORT", "valve no leak adaptor short"), _image())
    long_ = score_pair(parsed, _variant("LONG", "valve no leak adaptor long"), _image())
    assert short.relevance == 100
    assert short.relevance > long_.relevance
    assert any(reason.code == "name_tokens_strong" for reason in short.reasons)


def test_without_indexed_translations_scoring_is_unchanged():
    """Feature off (`name_alt_norm` empty): the photo is the only agreement, the text leg scores 0."""
    parsed = parse(LookupQuery(name="Valve No Leak Adaptor Short"))
    pair = score_pair(parsed, _variant("SHORT", ""), _image())
    assert pair.relevance == 50
    assert pair.score == WEIGHTS["image_near_exact"] + WEIGHTS["image_similar_strong"]
    assert not any(reason.code.startswith("name_") for reason in pair.reasons)


def test_a_row_indexed_before_the_setting_was_switched_off_scores_by_its_name_only():
    """Switched off without a backfill: `name_alt_norm` is still in the row, scoring ignores it like blocking does."""
    parsed = parse(LookupQuery(name="Valve No Leak Adaptor Short"))
    stale = score_pair(parsed, _variant("SHORT", "valve no leak adaptor short"), _image())
    assert stale == score_pair(parsed, _variant("SHORT", ""), _image())


# --- blocking ---


@pytest.fixture
def polish_catalog() -> list[Fingerprint]:
    rows = [
        Fingerprint(
            kind=FingerprintKind.PIM_PRODUCT,
            ref=f"PL-{index:03d}",
            name_norm=f"ladowarka szybka model{index:03d}",
            name_alt_norm=f"fast charger model{index:03d}" if index == 7 else "",
        )
        for index in range(50)
    ]
    rows.append(_build_saved_valve())
    Fingerprint.objects.bulk_create(rows)
    return rows


def _build_saved_valve() -> Fingerprint:
    with override_settings(LOOKUP_NAME_ALT_LANGUAGES=["en"]):
        return _build()


@pytest.mark.django_db
@override_settings(LOOKUP_NAME_ALT_LANGUAGES=["en"])
def test_a_query_in_an_indexed_translation_is_blocked_by_name(polish_catalog):
    parsed = parse(LookupQuery(name="valve no leak adaptor short"))
    assert "VALVE-SHORT" in {row.ref for row in candidates(parsed, SCOPE)}


@pytest.mark.django_db
def test_with_the_setting_off_translations_are_not_searched(polish_catalog):
    """Pins the old behaviour: rows indexed earlier keep `name_alt_norm`, but an install that turns
    the setting off searches `name_norm` only, exactly as before."""
    parsed = parse(LookupQuery(name="valve no leak adaptor short"))
    assert "VALVE-SHORT" not in {row.ref for row in candidates(parsed, SCOPE)}
