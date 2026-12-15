# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Vision provider contract — a chat model that looks at two product listings and says whether they
are the same product.

It never retrieves: blocking picks the candidates and the image mode decides which `top_k` of them the
model judges (docs/vision.md § Modes). Like the embedding providers, an implementation is an HTTP client, nothing more.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from django_lookup.embedding.base import PROVIDER_NONE

SAME = "same"
DIFFERENT = "different"
UNSURE = "unsure"
VERDICTS = frozenset({SAME, DIFFERENT, UNSURE})


class VisionError(RuntimeError):
    """The model could not answer (transport, HTTP, timeout). Callers degrade, never fail the request."""


class VisionUnparsed(VisionError):
    """The model answered, but not with the verdict JSON it was asked for."""


@dataclass(frozen=True)
class VisionConfig:
    """`settings.LOOKUP_VISION` as a typed value; the factory is the only place that builds it."""

    provider: str = PROVIDER_NONE
    url: str = ""
    model: str = ""
    api_key: str = ""
    timeout_s: float = 30.0
    budget_s: float = 20.0
    concurrency: int = 2
    top_k: int = 3
    threshold: float = 0.8
    lift_to_match: bool = False
    lift_image_only: bool = False
    extra_body: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.top_k < 1 or self.concurrency < 1:
            raise ValueError("top_k and concurrency must be at least 1")
        if not 0 <= self.threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")
        if self.timeout_s <= 0 or self.budget_s <= 0:
            raise ValueError("timeout_s and budget_s must be above 0")


@dataclass(frozen=True)
class Listing:
    """One side of a comparison: a display name and a JPEG prepared by `image_prep`."""

    name: str
    image: bytes


@dataclass(frozen=True)
class Verdict:
    verdict: str
    confidence: float
    reason: str


class VisionProvider(ABC):
    def __init__(self, config: VisionConfig) -> None:
        self.config = config

    @property
    def model_id(self) -> str:
        return self.config.model or self.config.provider

    @abstractmethod
    def compare(self, query: Listing, candidate: Listing) -> Verdict:
        """Same product or not. Raises `VisionError` (or `VisionUnparsed`) when it cannot say."""
