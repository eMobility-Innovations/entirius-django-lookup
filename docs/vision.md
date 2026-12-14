# Vision verifier

An optional chat model that looks at the query and a candidate side by side (picture + name) and says
whether they are the same product. It runs **after** scoring, on the best few candidates of
`/check/`, and can only move a decision. It never finds candidates: pairwise vision over a whole
catalog is millions of calls, so retrieval stays with the identifier, text and image-embedding legs.

It is configured separately from `LOOKUP_EMBEDDING`; either, both or neither may be on.

## Enabling it

```python
LOOKUP_IMAGE_ENABLED = True  # the verifier needs the query picture, which this switch fetches
LOOKUP_VISION = {
    "provider": "chat",                 # "none" (default) = off, zero calls
    "url": "https://gateway.internal/v1/chat/completions",
    "model": "<a vision-capable chat model>",  # e.g. a Gemma, Qwen-VL or GPT-4o class model
    "api_key": "<bearer key>",
    "timeout_s": 30.0,
    "concurrency": 2,      # model calls in flight per check
    "top_k": 3,            # candidates re-checked per query (those at match or review)
    "threshold": 0.8,      # confidence a verdict needs before it moves a decision
    "lift_image_only": False,
    "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},  # merged into the request
}
```

`url` is any OpenAI-compatible `/chat/completions` endpoint — vLLM, an OpenAI-compatible gateway such
as LiteLLM, or OpenAI. A private host must be listed in `LOOKUP_EMBED_ALLOWED_HOSTS` (same SSRF guard
and the same 429/503 backoff as the embedding client). Verify with `manage.py lookup_doctor`.

With `LOOKUP_IMAGE_ENABLED = True` and no embedding provider, `/check/` still carries the
`image_layer_unavailable` warning: the vector leg is missing, the pHash leg and the verifier work.

## What a verdict does

The model answers `{"verdict": "same" | "different" | "unsure", "confidence": 0..1, "reason": "..."}`.

| Verdict (confidence ≥ `threshold`) | Effect |
|---|---|
| `same` on a `review` candidate | lifted to `match` — never past a brand or variant conflict; past the image-only cap only with `lift_image_only` |
| `different` on a `match` candidate | vetoed down to `review` |
| `unsure`, or below `threshold` | no change |

The score is never touched. Every verdict is added to the candidate's reasons as `vision_verdict`
(score 0) with the model, verdict, confidence and the model's reason in `observed`, so a reviewer
sees why a decision moved — or why it did not.

## When the model cannot answer

A timeout, a busy backend after three tries, an HTTP error or a reply that is not the verdict JSON
leaves the decision as scoring made it, adds a `vision_unavailable` or `vision_unparsed` reason to the
candidate, logs a warning and puts `vision_unavailable` in the response `warnings`. A candidate
without a usable picture is skipped (no call).

## Bringing your own provider

`provider` may be a dotted path to a `django_lookup.vision.base.VisionProvider` subclass. To keep the
built-in transport and only reshape the request, subclass `ChatVisionProvider` and override
`payload(query, candidate)`.

## Cost

At most `top_k` calls per `/check/`, `concurrency` at a time, each with two small JPEGs prepared by
the same pre-crop the embedding path uses. Nothing is cached: a re-check asks again.
