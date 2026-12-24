import threading

from ..config import Settings
from ..errors import InvalidRequest, ModelUnavailable
from ..library import Library, ModelSpec
from .base import ModelProvider
from .classical import ClassicalProvider
from .comfyui import ComfyUIProvider
from .diffusers import DiffusersProvider

PROVIDERS: dict[str, type] = {
    "diffusers": DiffusersProvider,
    "comfyui": ComfyUIProvider,
    "classical": ClassicalProvider,
}


class Registry:
    """Chooses a model for a job and keeps at most one set of weights loaded."""

    def __init__(self, library: Library, settings: Settings, providers: dict[str, type] | None = None):
        self.library, self.settings = library, settings
        self._types = providers or PROVIDERS
        self._instances: dict[str, ModelProvider] = {}
        self._lock = threading.Lock()

    def get(self, model_id: str) -> ModelProvider:
        with self._lock:
            if model_id not in self._instances:
                spec = self.library.models[model_id]
                if spec.provider not in self._types:
                    raise ModelUnavailable(f"Unknown provider '{spec.provider}'.")
                self._instances[model_id] = self._types[spec.provider](spec, self.settings)
            return self._instances[model_id]

    @staticmethod
    def fits(spec: ModelSpec, images: int, composition: bool) -> bool:
        return images <= spec.capabilities.max_images and (spec.capabilities.compositions or not composition)

    def select(self, requested: str | None, images: int, composition: bool) -> ModelProvider:
        choice = requested or self.settings.default_model
        if choice != "auto":
            if choice not in self.library.models:
                raise InvalidRequest(f"Unknown model '{choice}'.")
            if not self.fits(self.library.models[choice], images, composition):
                raise InvalidRequest(f"The model '{choice}' can't do this kind of painting.")
            provider = self.get(choice)
            if not (health := provider.health()).ok:
                raise ModelUnavailable(f"The model '{choice}' is not available: {health.detail}")
            return provider
        reasons = []
        for spec in self.library.models.values():
            if spec.dev_only or not self.fits(spec, images, composition):
                continue
            provider = self.get(spec.id)
            health = provider.health()
            if health.ok:
                return provider
            reasons.append(f"{spec.id}: {health.detail}")
        raise ModelUnavailable("No AI model is available. " + " ".join(reasons))

    def unload_others(self, keep: str) -> None:
        with self._lock:
            for model_id, provider in self._instances.items():
                if model_id != keep:
                    provider.unload()
