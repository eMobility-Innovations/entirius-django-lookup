---
title: Embedding backend
description: Running the image-embedding engine, the wire contract any alternative must satisfy, bringing your own provider, and changing the model later.
---

The vector leg of the image search is an HTTP service — **no model is ever loaded in a Django
process**. The worker calls it when hashing catalog photos (`lookup_backfill --images`, freshness
refreshes) and the web tier calls it once per image query. When it is down or slow the engine
degrades: pHash and the text legs keep answering, `/search/` adds an `image_layer_unavailable`
warning, and nothing turns into a 5xx. Which provider to *choose* (self-hosted `http`, hosted
`voyage`, `none`, or your own class) is the table in `install.md` § Embedding backend; this file is
everything below that choice.

## Enabling it

1. Copy the settings block from `docs/settings_example.py` (`provider`, `url`, `model`, `dim`,
   `timeout_s`) and set `LOOKUP_IMAGE_ENABLED = True`.
2. Name the backend's host in `LOOKUP_EMBED_ALLOWED_HOSTS` when it lives on a private address — the
   SSRF guard refuses private hosts it was not told about.
3. Backfill and verify in the order `install.md` § Bootstrap order gives; the verdict on the whole
   layer is `manage.py lookup_doctor` — exit 0, or do not ship.

## Running the reference backend (Infinity)

[Infinity](https://github.com/michaelfeil/infinity) serving `google/siglip-so400m-patch14-384`
(1152-d) is the reference `http` backend:

```
michaelf34/infinity:0.0.77-cpu   v2 --model-id google/siglip-so400m-patch14-384 --port 7997 --engine torch --device cpu  --no-trust-remote-code
michaelf34/infinity:0.0.77       …same, --device cuda   (GPU; needs nvidia CDI or the container toolkit)
```

- First start downloads ~3.3 GB into `HF_HOME` — put it on a volume, and set `HF_HUB_DISABLE_XET=1`
  (the Xet transfer stalls mid-blob; the plain CDN path finishes).
- **Bind it to loopback or the private network only.** The API has no auth and fetches URLs
  server-side — on a LAN it is an SSRF pivot.
- **The URL ends in `/embeddings_image`** — or use `/embeddings` with `request_shape = "infinity"`
  (§ Request shapes). Plain `/embeddings` without it is the text route: it answers 200 with the
  right model and width, having embedded the `data:image/jpeg;base64,…` *string* — every photo
  shares that prefix, so the whole catalog collapses onto one vector and recall becomes noise
  without an error. `lookup_doctor`'s `discrimination` check exists to catch exactly this.
  Infinity marks `/embeddings_image` deprecated in favour of `/embeddings` with `"modality": "image"`,
  and caps an image request at 32 items.
- Remote GPU box (`https://ai.internal/…`): add `api_key`, keep `timeout_s` ~10, and confirm both the
  web tier **and** the worker reach it — `lookup_doctor` probes both.

CPU vs GPU is only throughput — the vectors are identical; per-image costs are the sizing table in
`install.md`.

## The wire contract (any alternative `http` endpoint)

`provider = "http"` speaks the OpenAI embeddings shape and works with any endpoint that satisfies:

| Aspect | Requirement |
|---|---|
| Request | `POST {url}` with `{"model": "<model>", "input": ["data:image/jpeg;base64,…", …]}` (the default `request_shape`; the others are in § Request shapes), `Authorization: Bearer <api_key>` when configured |
| Input | each item is an inline base64 **data URL**; the endpoint must embed it *as an image* (Infinity: the `/embeddings_image` route; text-only servers disqualify themselves via the doctor's discrimination check) |
| Response | `{"data": [{"index": N, "embedding": [floats]}, …], "model": "…"}` — one vector per input; the declared `index` decides order (the array is documented as unordered) |
| Dimension | every vector must have exactly `LOOKUP_EMBEDDING["dim"]` values — a mismatch fails the batch, never writes a truncated vector |
| Batching | at most 64 images per request (32 with `request_shape = "infinity"`); `LOOKUP_EMBED_CONCURRENCY` (default 2) batches in flight per process |
| Errors | 429/503 are retried 3× with exponential backoff (a shared GPU means "wait"); anything else loses the batch and the caller degrades |

[Infinity](https://github.com/michaelfeil/infinity) is the reference; text-embeddings-inference and
other OpenAI-compatible servers work when they expose a real *image* route — always confirm with
`lookup_doctor`, whose discrimination probe (a black and a white square must embed apart) is the
test that matters.

## Request shapes

An OpenAI-compatible `/embeddings` route reads every string in `input` as **text** unless the server
documents otherwise, so the same data URL that one server decodes as a picture another embeds as a
string — and the catalog collapses. `LOOKUP_EMBEDDING["request_shape"]` (`provider = "http"` only)
picks the body the server documents for images; the default leaves today's behaviour unchanged.

| `request_shape` | Body sent to `url` | Answer read | For |
|---|---|---|---|
| `"openai"` (default) | `{"model", "input": [data URLs]}` | `{"data": [{"index", "embedding"}]}` | a route that only takes images, e.g. Infinity `/embeddings_image` |
| `"infinity"` | `{"model", "input": [data URLs], "modality": "image"}`, ≤ 32 per request | same | Infinity `/embeddings` |
| `"vllm"` | `{"model", "images": [data URLs], "embedding_types": ["float"]}` | `{"embeddings": {"float": [[…], …]}}`, input order | vLLM `/v2/embed` (Cohere Embed v2 compatible) |

Serving SigLIP / SigLIP2 so400m (1152-d, the column width) on vLLM behind an OpenAI-compatible gateway:

```python
LOOKUP_EMBEDDING = {
    "provider": "http",
    # vLLM directly: "https://vllm.internal/v2/embed"; behind LiteLLM, its native-format pass-through:
    "url": "https://gateway.internal/vllm/v2/embed",
    "model": "google/siglip2-so400m-patch14-384",  # the gateway's model name for that deployment
    "dim": 1152,
    "api_key": "<bearer key>",
    "request_shape": "vllm",
}
```

- vLLM documents image embeddings on `/v2/embed` (`images`: base64 data URIs, or mixed `inputs`) and,
  on `/v1/embeddings`, only through chat-style `messages` with a chat template — not as strings in
  `input`. Its `SiglipModel` pooling support covers SigLIP and SigLIP2
  ([vLLM — Embedding Usages](https://docs.vllm.ai/en/latest/models/pooling_models/embed/)).
- LiteLLM's `hosted_vllm` embedding route forwards `input` without transformation, so it carries the
  same text reading; its `/vllm/{endpoint}` pass-through calls any vLLM endpoint in native format and
  picks the deployment by the body's `model`
  ([LiteLLM — VLLM pass-through](https://docs.litellm.ai/docs/pass_through/vllm)).
- Infinity's `/embeddings` defaults `modality` to `text`; image inputs take `"modality": "image"`
  ([Infinity](https://github.com/michaelfeil/infinity), `libs/infinity_emb/infinity_emb/fastapi_schemas/pymodels.py`).

Whatever the shape, `lookup_doctor`'s discrimination probe (a black and a white square must embed
apart) is the check that the server read the pictures — run it before the first backfill.

## Hosted (Voyage)

`provider = "voyage"` posts to `https://api.voyageai.com/v1/multimodalembeddings` (override with
`url`), wraps each image in Voyage's content-list body, and needs `api_key`. Same contract, same
degradation — but **product photography leaves the network**, which is a deployment decision, not a
default (`install.md`'s table).

## Bringing your own provider

`LOOKUP_EMBEDDING["provider"]` accepts a dotted path to an `EmbeddingProvider` subclass — the same
escape hatch `LOOKUP_PROVIDERS` gives the catalogs. The contract (`embedding/base.py`):

- `embed_images(images: list[bytes]) -> list[EmbeddingResult]` — one result per input, **in
  order**; raise `EmbeddingError` on any failure (callers degrade, they never 5xx).
- `info() -> ProviderInfo` — a live handshake reporting the model id and dimension actually
  returned; `lookup_doctor` compares it with the configured column. May cost one request.
- The constructor receives an `EmbeddingConfig` built from the settings dict (`provider`, `url`,
  `model`, `dim`, `api_key`, `timeout_s`, `request_shape` — unknown keys are ignored).

For anything HTTP-shaped, subclass `HostedEmbeddingProvider` instead and override only `endpoint`
and `payload(images)` — plus `vectors(body)` when the answer is not the OpenAI `data[]` shape and
`batch_size` when the server caps a request below 64 — batching, bounded parallelism, dimension validation, index-ordered decoding
and the SSRF-guarded transport with backoff are inherited. `embedding/voyage_provider.py` is the
whole pattern in 24 lines. The test suite's `tests/fake_embedding.py` is the same mechanism used to
inject a deterministic fake.

## Changing the model (or backend) later

- **Same dimension, different model** — change `model`: it is the `vec_model` stamp on every row.
  Rows embedded by the old model are filtered out of the vector leg (never deleted) until
  `lookup_backfill --images` re-embeds them; `lookup_doctor` counts the strays. pHash keeps blocking
  throughout.
- **Different dimension** — the column is frozen: migration 0001 created `Fingerprint.image_vec` as
  `halfvec(dim)`. A new dimension means a new migration and a full re-embed; `makemigrations
  --check` fails on purpose and `lookup_doctor` reports the mismatch. Decide the model before the
  first big backfill (`install.md`).
- After any swap, re-measure the image-leg calibration (`operations.md` § Re-measuring) — cosine
  bands are model-dependent.
