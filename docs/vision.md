---
title: Image modes and the vision verifier
description: The three image modes (embedding + vision, embedding only, vision only), how each is configured and tested, and what a vision verdict does to a decision.
---

An optional chat model looks at the query and a candidate side by side (picture + name) and says
whether they are the same product. It runs **after** scoring on `/check/` and can only move a
decision. It never searches the catalog: pairwise vision over a whole catalog is millions of calls, so
it judges at most `top_k` candidates that a cheaper leg already retrieved.

## Modes

The mode is not a setting of its own: it is what `LOOKUP_IMAGE_ENABLED`, `LOOKUP_EMBEDDING` and
`LOOKUP_VISION` add up to, so the two provider blocks can never contradict a third knob.
`settings.image_mode()` reads it and `manage.py lookup_doctor` prints it (`mode=…`).

| Mode | `LOOKUP_EMBEDDING` | `LOOKUP_VISION` | Who retrieves | What the vision model judges |
|---|---|---|---|---|
| `embedding+vision` | a provider | a provider | identifiers, text, pHash **and** the image embedding | exactly the embedding leg's `top_k` nearest (none when the query vector is missing) |
| `embedding` | a provider | `none` | identifiers, text, pHash, image embedding | nothing — zero vision calls |
| `vision` | `none` | a provider | identifiers, text (trigram, word similarity), pHash | the `top_k` best-scored candidates of that pool — zero embedding calls |
| `hash_only` | `none` | `none` | identifiers, text, pHash | nothing (`lookup_doctor` flags it as a misconfiguration) |
| `off` | any | any | identifiers, text | `LOOKUP_IMAGE_ENABLED = False`: query pictures are ignored |

All three image modes need `LOOKUP_IMAGE_ENABLED = True` — it is what fetches the query picture. The
tests that pin each mode are `tests/test_modes.py` (end to end through `check()`) and the mode
section of `tests/test_vision.py`.

### 1. Image embeddings retrieve, the vision model judges (`embedding+vision`)

```python
LOOKUP_IMAGE_ENABLED = True
LOOKUP_EMBEDDING = {
    "provider": "http",
    "url": "https://gateway.internal/vllm/v2/embed",  # a SigLIP / SigLIP2 so400m route, 1152-d
    "model": "google/siglip2-so400m-patch14-384",
    "dim": 1152,
    "api_key": "<bearer key>",
    "request_shape": "vllm",  # how the images travel — docs/embedding.md § Request shapes
}
LOOKUP_VISION = {
    "provider": "chat",
    "url": "https://gateway.internal/v1/chat/completions",
    "model": "<a vision-capable chat model>",  # e.g. a Gemma 4, Qwen-VL or GPT-4o class model
    "api_key": "<bearer key>",
    "top_k": 3,  # the embedding leg's 3 nearest candidates are judged
}
```

The embedding leg returns its nearest neighbours (`LOOKUP_IMAGE_TOP_K`, default 20); each candidate
carries its place in that leg (`vector_rank`, set by `blocking.candidates`), and the model judges the
`top_k` with the lowest rank — never a candidate only the text legs found, even when it scored higher.
They are judged before the response is cut to `limit`, so a neighbour the additive score ranked low is
still seen. When the embedding backend is down the query has no vector, the leg retrieves nothing and
no vision call is made; the response carries `image_layer_unavailable` as usual.

### 2. Image embeddings only (`embedding`)

```python
LOOKUP_IMAGE_ENABLED = True
LOOKUP_EMBEDDING = {...}  # as in mode 1
LOOKUP_VISION = {"provider": "none"}  # the default
```

Exactly the behaviour before the verifier existed: the embedding leg retrieves, L8 scores the cosine,
image-only evidence is held at `review`. No vision call is ever made.

### 3. Vision only (`vision`)

```python
LOOKUP_IMAGE_ENABLED = True
LOOKUP_EMBEDDING = {"provider": "none"}  # the default
LOOKUP_VISION = {...}  # as in mode 1
```

No embedding request is made — not for the query, not for the catalog backfill (which still writes the
pHash). The pool is built by the identifier legs (GTIN, brand + MPN, catalog reference), the trigram
and word-similarity legs and the free pHash gate; the model judges the `top_k` best-scored candidates
of that pool, whatever their decision, so it can promote a weak name match. It cannot find a product
whose name and identifiers share nothing with the query — that is what mode 1's embedding leg is for.
There is no vector leg by design, so no `image_layer_unavailable` warning is added.

## Settings

| Key | Default | Meaning |
|---|---|---|
| `provider` | `"none"` | `"chat"`, or a dotted path to a `VisionProvider` subclass; `"none"` = off, zero calls |
| `url` | — | any OpenAI-compatible `/chat/completions` endpoint — vLLM, a gateway such as LiteLLM, or OpenAI |
| `model`, `api_key` | — | sent as `model` and `Authorization: Bearer` |
| `timeout_s` | `30.0` | per call, capped at `budget_s`; a timeout is not retried |
| `budget_s` | `20.0` | the whole vision step of one `/check/`; a call still running then counts as unavailable |
| `concurrency` | `2` | model calls in flight per process, across all requests (one shared pool) |
| `top_k` | `3` | candidates judged per query (which ones: the mode table) |
| `threshold` | `0.8` | confidence a verdict needs before it moves a decision |
| `lift_to_match` | `False` | let `same` lift `review` to `match`; off, the model only sends candidates to a human |
| `lift_image_only` | `False` | with `lift_to_match`, also lift image-only evidence from `review` to `match` |
| `extra_body` | `{}` | merged into the request, e.g. `{"chat_template_kwargs": {"enable_thinking": False}}` |

An unknown key or a value out of range (`top_k` or `concurrency` below 1, `threshold` outside 0..1, a
zero `timeout_s` or `budget_s`) is an `ImproperlyConfigured` error, not a silent default: a typo here would
change decisions.

A private host must be listed in `LOOKUP_EMBED_ALLOWED_HOSTS` (the same SSRF guard and 429/503 backoff
as the embedding client); that list also lets catalog pictures be fetched from the host.

Unlike the embedding layer, the verifier sends pictures out: the query picture and each judged catalog
picture go to `url` as base64. Point it at a model inside your network when product photos must not
leave it, and use `https` for anything else. Verify with `manage.py lookup_doctor`: its vision probe expects `same` for one
picture shown twice and `different` for a black and a white square.

## What a verdict does

The model answers `{"verdict": "same" | "different" | "unsure", "confidence": 0..1, "reason": "..."}`.

| Verdict (confidence ≥ `threshold`) | Effect |
|---|---|
| `same` on a `no_match` candidate | lifted to `review` — a human looks; never straight to `match` |
| `same` on a `review` candidate | no change; lifted to `match` only with `lift_to_match` (image-only evidence also needs `lift_image_only`) |
| `same` on a candidate with a brand or variant conflict | no change |
| `different` on a `match` candidate | vetoed down to `review` |
| `unsure`, or below `threshold` | no change |

The score is never touched. Every verdict is added to the candidate's reasons as `vision_verdict`
(score 0) with the model, verdict, confidence and the model's reason in `observed`, so a reviewer sees
why a decision moved — or why it did not. With the verifier on, `/check/` lists candidates by decision,
then confirmed `same` before unjudged before confirmed `different`, then by score — so what the model
confirmed is not lost to `limit`. With it off the order is the score, as before.

## When the model cannot answer

A timeout, a busy backend after three tries, an HTTP error or a reply that is not the verdict JSON
leaves the decision as scoring made it, adds a `vision_unavailable` or `vision_unparsed` reason to the
candidate, logs a warning and puts `vision_unavailable` in the response `warnings`. The reason says only
which kind of error it was (`observed.error`); the error text, which can name internal hosts or quote the
model, goes to the log. The same holds for any exception a custom provider raises. So does a call still
running when `budget_s` runs out: a slow model costs one `/check/` at most `budget_s`, not `top_k` timeouts. A candidate without
a usable picture is skipped (no call, and no other candidate takes its place).

## Bringing your own provider

`provider` may be a dotted path to a `django_lookup.vision.base.VisionProvider` subclass. To keep the
built-in transport and only reshape the request, subclass `ChatVisionProvider` and override
`payload(query, candidate)`.

## Cost

At most `top_k` calls per `/check/`, `concurrency` at a time, each with two small JPEGs prepared by the
same pre-crop the embedding path uses. `/search/` never calls the model. Nothing is cached: a re-check
asks again.
