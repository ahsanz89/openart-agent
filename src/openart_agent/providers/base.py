from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

from PIL import Image

from ..library import ModelSpec, Style


@dataclass
class ProviderRequest:
    prompt: str
    images: list[Image.Image]
    style: Style
    width: int
    height: int
    seed: int
    # Called after each real model step. Raises Cancelled when the job was cancelled.
    on_step: Callable[[int, int], None] = field(default=lambda step, total: None)


@dataclass
class Health:
    ok: bool
    detail: str


class ModelProvider(Protocol):
    """Implement this to add a model backend, then register it in registry.PROVIDERS."""

    spec: ModelSpec

    def health(self) -> Health:
        """Cheap check that must not load weights."""

    def generate(self, request: ProviderRequest) -> Image.Image: ...

    def unload(self) -> None: ...
