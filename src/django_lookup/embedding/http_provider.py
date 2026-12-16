# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Self-hosted image embeddings over HTTP — the recommended default; no product photo ever leaves the
network and the Django processes stay torch-free (notes §Embedding providers).

`LOOKUP_EMBEDDING["request_shape"]` picks the documented body that makes the server read the data URLs
*as images* (docs/embedding.md § Request shapes). Sending the wrong one is not an error the server
reports: a text route answers 200 having embedded the data-URL *string*, and the catalog collapses
onto one vector — `lookup_doctor`'s discrimination probe is the check.

- `openai` (default): `{"model", "input": [data URLs]}` -> `{"data": [{"index", "embedding"}]}`.
  Right for a route that only takes images (Infinity's `/embeddings_image`).
- `infinity`: the same plus `"modality": "image"` — Infinity's `/embeddings`, which otherwise treats
  every input as text. Infinity caps image requests at 32 items, so batches are 32.
- `vllm`: vLLM's Cohere-compatible `/v2/embed`, `{"model", "images": [data URLs], "embedding_types":
  ["float"]}` -> `{"embeddings": {"float": [[...], ...]}}` in input order. vLLM reads a bare string in
  `/v1/embeddings` `input` as text; behind LiteLLM, use its `/vllm/v2/embed` pass-through route.
"""

from django.core.exceptions import ImproperlyConfigured

from django_lookup.embedding import transport
from django_lookup.embedding.base import EmbeddingConfig, EmbeddingError
from django_lookup.embedding.hosted import HostedEmbeddingProvider

SHAPE_OPENAI = "openai"
SHAPE_INFINITY = "infinity"
SHAPE_VLLM = "vllm"
REQUEST_SHAPES = (SHAPE_OPENAI, SHAPE_INFINITY, SHAPE_VLLM)
INFINITY_MAX_BATCH = 32  # Infinity's ITEMS_LIMIT_SMALL: min(32, max_client_batch_size) for image inputs


class HttpEmbeddingProvider(HostedEmbeddingProvider):
    def __init__(self, config: EmbeddingConfig) -> None:
        if config.request_shape not in REQUEST_SHAPES:
            raise ImproperlyConfigured(
                f'unknown LOOKUP_EMBEDDING["request_shape"] {config.request_shape!r} (known: {list(REQUEST_SHAPES)})'
            )
        super().__init__(config)

    @property
    def endpoint(self) -> str:
        return self.config.url

    @property
    def batch_size(self) -> int:
        return INFINITY_MAX_BATCH if self.config.request_shape == SHAPE_INFINITY else transport.MAX_BATCH

    def payload(self, images: list[bytes]) -> dict:
        urls = [transport.data_url(image) for image in images]
        if self.config.request_shape == SHAPE_VLLM:
            return {"model": self.config.model, "images": urls, "embedding_types": ["float"]}
        if self.config.request_shape == SHAPE_INFINITY:
            return {"model": self.config.model, "input": urls, "modality": "image"}
        return {"model": self.config.model, "input": urls}

    def vectors(self, body: dict) -> list[list[float]]:
        if self.config.request_shape != SHAPE_VLLM:
            return super().vectors(body)
        try:
            return list(body["embeddings"]["float"])
        except (KeyError, TypeError) as exc:
            raise EmbeddingError(f"unexpected /v2/embed response shape: {exc}") from exc
