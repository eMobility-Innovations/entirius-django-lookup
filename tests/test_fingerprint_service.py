# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

from datetime import UTC, datetime
from decimal import Decimal

import pytest

from django_lookup.enums import FingerprintKind
from django_lookup.models import Fingerprint
from django_lookup.normalize import normalize_brand, normalize_mpn
from django_lookup.providers.base import ProviderItem
from django_lookup.services.fingerprint_service import build_fingerprint, upsert_fingerprints

FULL = ProviderItem(
    ref="42",
    gtin="5901234123457",
    brand="Robert Bosch GmbH",
    mpn="GSR 12V-35",
    name_by_lang={"en": "Bosch GSR 12V-35 drill blue 2x", "pl": "Bosch GSR 12V-35 wiertarka niebieska 2x"},
    attrs={"weight": "1.2", "width": 10, "height": Decimal("20.5"), "deep": "bad"},
    image_path_or_url="/media/p.jpg",
    updated_at=datetime(2026, 8, 22, tzinfo=UTC),
)


def test_full_item_fills_every_normalised_column():
    fp = build_fingerprint(FULL, FingerprintKind.PIM_PRODUCT)
    assert isinstance(fp, Fingerprint) and fp.pk is None
    assert (fp.kind, fp.ref) == ("pim_product", "42")
    assert (fp.gtin14, fp.gtin_trusted) == ("05901234123457", True)
    assert fp.brand_norm == "bosch"
    assert fp.mpn_norm == "GSR12V35"
    assert fp.name_norm == "gsr 12v 35 wiertarka"  # pl preferred over en
    assert fp.name_tokens == ["12v", "35", "gsr", "wiertarka"]
    assert (fp.pack_qty, fp.color, fp.size) == (2, "blue", "")
    assert (fp.weight, fp.width, fp.height, fp.deep) == (Decimal("1.2"), Decimal("10"), Decimal("20.5"), None)
    assert fp.source_updated_at == FULL.updated_at
    assert fp.image_vec is None and fp.phash is None


def test_missing_fields_become_null_or_blank():
    fp = build_fingerprint(ProviderItem(ref="x"), FingerprintKind.ATLAS_SOURCE_PRODUCT)
    assert (fp.gtin14, fp.gtin_trusted, fp.brand_norm, fp.mpn_norm, fp.name_norm) == ("", False, "", "", "")
    assert fp.name_tokens == []
    assert (fp.pack_qty, fp.weight, fp.width, fp.height, fp.deep, fp.source_updated_at) == (None,) * 6


def test_brand_extracted_from_name_when_source_has_none():
    fp = build_fingerprint(ProviderItem(ref="y", name_by_lang={"de": "Bosch Akkuschrauber"}), "pim_product")
    assert (fp.brand_norm, fp.name_norm) == ("bosch", "akkuschrauber")


def test_invalid_gtin_is_not_stored():
    fp = build_fingerprint(ProviderItem(ref="z", gtin="5901234123450"), "pim_product")
    assert (fp.gtin14, fp.gtin_trusted) == ("", False)


@pytest.mark.django_db
def test_fingerprint_saves_and_enforces_unique_kind_ref():
    build_fingerprint(FULL, "pim_product").save()
    assert Fingerprint.objects.count() == 1
    from django.db import IntegrityError

    with pytest.raises(IntegrityError):
        build_fingerprint(FULL, "pim_product").save()


# A Woo store can serialise every brand of a product into one attribute; normalize_brand passes an
# unrecognised string through, so the normalised value can exceed its varchar column.
LONG_BRAND = ", ".join(f"Brand Number {i} Limited Edition" for i in range(12))  # > 255 chars
LONG_MPN = "AB12-" * 80  # strict form > 255 chars
OVERSIZED = ProviderItem(ref="long-1", brand=LONG_BRAND, mpn=LONG_MPN, name_by_lang={"en": "Drill"})


def _limit(field_name: str) -> int:
    return Fingerprint._meta.get_field(field_name).max_length


def test_oversized_values_are_clamped_to_column_max_length():
    assert len(normalize_brand(LONG_BRAND)) > _limit("brand_norm")
    assert len(normalize_mpn(LONG_MPN).strict) > _limit("mpn_norm")
    fp = build_fingerprint(OVERSIZED, FingerprintKind.PIM_PRODUCT)
    assert fp.brand_norm == normalize_brand(LONG_BRAND)[: _limit("brand_norm")]
    assert fp.mpn_norm == normalize_mpn(LONG_MPN).strict[: _limit("mpn_norm")]


def test_values_within_limits_are_unchanged():
    fp = build_fingerprint(FULL, FingerprintKind.PIM_PRODUCT)
    assert (fp.brand_norm, fp.mpn_norm, fp.color) == ("bosch", "GSR12V35", "blue")


def test_identity_ref_is_never_clamped():
    # Truncating `ref` would merge distinct items into one (kind, ref) row on upsert.
    ref = "r" * 300
    assert build_fingerprint(ProviderItem(ref=ref), FingerprintKind.PIM_PRODUCT).ref == ref


@pytest.mark.django_db
def test_oversized_item_upserts_without_overflow():
    assert upsert_fingerprints([build_fingerprint(OVERSIZED, FingerprintKind.PIM_PRODUCT)]) == 1
    row = Fingerprint.objects.get(kind=FingerprintKind.PIM_PRODUCT, ref="long-1")
    assert len(row.brand_norm) == _limit("brand_norm")
    assert len(row.mpn_norm) == _limit("mpn_norm")
