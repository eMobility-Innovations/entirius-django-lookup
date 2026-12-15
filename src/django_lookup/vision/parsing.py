# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Turn a chat model's reply into a `Verdict` — pure, no settings, no I/O.

Models wrap JSON in code fences, add a sentence before it, or answer in prose. Anything that is not
a recognisable verdict raises `VisionUnparsed`; the caller records that instead of guessing.
"""

import json
import math

from django_lookup.vision.base import VERDICTS, Verdict, VisionUnparsed

_SNIPPET = 120
_MAX_REASON_CHARS = 500
_DECODER = json.JSONDecoder()


def parse_verdict(text: str) -> Verdict:
    body = _first_verdict_object(text or "")
    if body is None:
        raise VisionUnparsed(f"no verdict JSON object in the reply: {_snippet(text)!r}")
    return Verdict(_verdict(body), _confidence(body), str(body.get("reason", ""))[:_MAX_REASON_CHARS])


def _first_verdict_object(text: str) -> dict | None:
    """The first JSON object with a `verdict` key, wherever it sits: prose or braces around it do not matter."""
    start = text.find("{")
    while start != -1:
        try:
            body, _ = _DECODER.raw_decode(text, start)
        except ValueError:
            body = None
        if isinstance(body, dict) and "verdict" in body:
            return body
        start = text.find("{", start + 1)
    return None


def _verdict(body: dict) -> str:
    verdict = str(body.get("verdict", "")).strip().lower()
    if verdict not in VERDICTS:
        raise VisionUnparsed(f"unknown verdict {verdict!r} (expected one of {sorted(VERDICTS)})")
    return verdict


def _confidence(body: dict) -> float:
    raw = body.get("confidence")
    try:
        confidence = float(raw)
    except (TypeError, ValueError, OverflowError) as exc:
        raise VisionUnparsed(f"confidence is not a number: {raw!r}") from exc
    if isinstance(raw, bool) or not math.isfinite(confidence):
        raise VisionUnparsed(f"confidence is not a finite number: {raw!r}")
    return min(max(confidence, 0.0), 1.0)


def _snippet(text: str | None) -> str:
    return (text or "")[:_SNIPPET]
