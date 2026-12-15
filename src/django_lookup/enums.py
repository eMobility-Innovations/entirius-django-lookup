# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

from enum import StrEnum

from django.db import models


class FingerprintKind(models.TextChoices):
    """Catalog a fingerprint row describes; the key into settings.LOOKUP_PROVIDERS."""

    PIM_PRODUCT = "pim_product", "PIM product"
    ATLAS_SOURCE_PRODUCT = "atlas_source_product", "Atlas source product"


class DecisionAuto(models.TextChoices):
    MATCH = "match", "Match"
    REVIEW = "review", "Review"
    NO_MATCH = "no_match", "No match"


DECISION_RANK = {DecisionAuto.MATCH: 2, DecisionAuto.REVIEW: 1, DecisionAuto.NO_MATCH: 0}


class DecisionHuman(models.TextChoices):
    ACCEPTED = "accepted", "Accepted"
    REJECTED = "rejected", "Rejected"


class DecisionSource(models.TextChoices):
    API_CHECK = "api_check", "API check"
    CREATE_HOOK = "create_hook", "PIM create hook"
    PROPOSAL = "proposal", "Enrichment proposal"
    LOOKUP_EVAL = "lookup_eval", "Calibration eval (lookup_eval)"


class MatchKind(StrEnum):
    """How a `/search/` hit relates to the query — API vocabulary, never a column.

    `exact`: the same identifier (trusted GTIN, brand+MPN) or the same picture file (pHash near-exact
    the embedding does not contradict — `scoring.SAME_FILE_COSINE`).
    `similar`: something agreed, short of that. `none`: a blocking neighbour nothing agreed on.
    """

    EXACT = "exact"
    SIMILAR = "similar"
    NONE = "none"


class ImageMode(StrEnum):
    """Which picture evidence a lookup uses — never set on its own, always derived from
    `LOOKUP_IMAGE_ENABLED`, `LOOKUP_EMBEDDING` and `LOOKUP_VISION` (`settings.image_mode`, docs/vision.md § Modes).

    `embedding+vision`: the embedding leg retrieves, the vision model judges exactly its top `top_k`.
    `embedding`: the embedding leg retrieves and scores; no vision call.
    `vision`: no embedding call; the vision model judges the top `top_k` of the text legs' pool.
    `hash_only`: the image layer is on with neither model — the free pHash gate alone.
    `off`: `LOOKUP_IMAGE_ENABLED` is False — query pictures are ignored.
    """

    EMBEDDING_VISION = "embedding+vision"
    EMBEDDING = "embedding"
    VISION = "vision"
    HASH_ONLY = "hash_only"
    OFF = "off"
