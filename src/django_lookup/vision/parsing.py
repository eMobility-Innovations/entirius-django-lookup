# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Turn a chat model's reply into a `Verdict` — pure, no settings, no I/O.

Models wrap JSON in code fences, add a sentence before it, or answer in prose. Anything that is not
a recognisable verdict raises `VisionUnparsed`; the caller records that instead of guessing.
"""

import json
import re

from django_lookup.vision.base import VERDICTS, Verdict, VisionUnparsed

_OBJECT = re.compile(r"\{.*\}", re.DOTALL)
_SNIPPET = 120


def parse_verdict(text: str) -> Verdict:
    match = _OBJECT.search(text or "")
    if match is None:
        raise VisionUnparsed(f"no JSON object in the reply: {_snippet(text)!r}")
    try:
        body = json.loads(match.group(0))
    except ValueError as exc:
        raise VisionUnparsed(f"reply is not valid JSON: {_snippet(text)!r}") from exc
    if not isinstance(body, dict):
        raise VisionUnparsed(f"reply is not a JSON object: {_snippet(text)!r}")
    return Verdict(_verdict(body), _confidence(body), str(body.get("reason", ""))[:500])


def _verdict(body: dict) -> str:
    verdict = str(body.get("verdict", "")).strip().lower()
    if verdict not in VERDICTS:
        raise VisionUnparsed(f"unknown verdict {verdict!r} (expected one of {sorted(VERDICTS)})")
    return verdict


def _confidence(body: dict) -> float:
    try:
        confidence = float(body.get("confidence"))
    except (TypeError, ValueError) as exc:
        raise VisionUnparsed(f"confidence is not a number: {body.get('confidence')!r}") from exc
    return min(max(confidence, 0.0), 1.0)


def _snippet(text: str | None) -> str:
    return (text or "")[:_SNIPPET]
