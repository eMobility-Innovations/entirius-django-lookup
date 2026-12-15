# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""`settings.LOOKUP_VISION` -> a provider instance (or None when off), resolved at call time.

`provider` is a built-in name or a dotted path to a `VisionProvider` subclass — the same escape hatch
`LOOKUP_EMBEDDING` gives, and how the test suite injects a fake.
"""

from django.core.exceptions import ImproperlyConfigured
from django.utils.module_loading import import_string

from django_lookup.settings import get_vision
from django_lookup.vision.base import PROVIDER_NONE, VisionConfig, VisionProvider
from django_lookup.vision.chat_provider import ChatVisionProvider

BUILTIN_PROVIDERS: dict[str, type[VisionProvider]] = {"chat": ChatVisionProvider}


def vision_config() -> VisionConfig:
    settings_value = dict(get_vision())
    known = {field: settings_value[field] for field in VisionConfig.__dataclass_fields__ if field in settings_value}
    return VisionConfig(**known)


def get_vision_provider() -> VisionProvider | None:
    """None means the verifier is off — no call is ever made."""
    config = vision_config()
    if config.provider == PROVIDER_NONE:
        return None
    return _provider_class(config.provider)(config)


def _provider_class(name: str) -> type[VisionProvider]:
    if name in BUILTIN_PROVIDERS:
        return BUILTIN_PROVIDERS[name]
    if "." not in name:
        raise ImproperlyConfigured(
            f'unknown LOOKUP_VISION["provider"] {name!r} (known: {sorted(BUILTIN_PROVIDERS)}, or a dotted path)'
        )
    try:
        return import_string(name)
    except ImportError as exc:
        raise ImproperlyConfigured(f'LOOKUP_VISION["provider"] {name!r} cannot be imported: {exc}') from exc
