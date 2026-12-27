"""Hugging Face Diffusers backend for any image-editing pipeline named in models.yaml."""

import gc
import importlib.util
import logging

from PIL import Image

from ..config import Settings
from ..errors import GenerationFailed, ModelUnavailable
from ..library import ModelSpec
from .base import Health, ProviderRequest

log = logging.getLogger(__name__)


class DiffusersProvider:
    def __init__(self, spec: ModelSpec, settings: Settings):
        self.spec, self.settings = spec, settings
        self._pipe = None

    def _device(self) -> str:
        import torch

        if self.settings.device != "auto":
            return self.settings.device
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "none"

    def health(self) -> Health:
        for package in ("torch", "diffusers", "transformers"):
            if importlib.util.find_spec(package) is None:
                return Health(False, f"'{package}' is not installed. Install openart-agent[models].")
        import diffusers
        import torch

        if not hasattr(diffusers, self.spec.pipeline or ""):
            return Health(False, f"This diffusers version has no {self.spec.pipeline}. Upgrade diffusers.")
        device = self._device()
        if device == "none":
            return Health(False, "No GPU was found. Set OPENART_DEVICE=cpu to accept very slow CPU generation.")
        if self.settings.offload == "staged" and not self.spec.supports_staged:
            return Health(False, "This model does not support staged loading.")
        if device == "cuda":
            total = torch.cuda.get_device_properties(0).total_memory / 1024**3
            if self.settings.offload == "none" and total < self.spec.min_vram_gb:
                return Health(False, f"Needs about {self.spec.min_vram_gb:g} GB of GPU memory; found {total:.0f} GB.")
            return Health(True, f"cuda, {total:.0f} GB, offload {self.settings.offload}")
        return Health(True, f"{device}, offload {self.settings.offload}")

    def _from_pretrained(self, **extra):
        import diffusers
        import torch

        kwargs = {"dtype": torch.bfloat16, "revision": self.spec.revision, **extra}
        if self.spec.quantize == "nf4":
            kwargs["quantization_config"] = diffusers.PipelineQuantizationConfig(
                quant_backend="bitsandbytes_4bit",
                quant_kwargs={
                    "load_in_4bit": True,
                    "bnb_4bit_quant_type": "nf4",
                    "bnb_4bit_compute_dtype": torch.bfloat16,
                },
                components_to_quantize=["transformer", "text_encoder"],
            )
        pipe = getattr(diffusers, self.spec.pipeline).from_pretrained(self.spec.repo, **kwargs)
        if self.spec.lora:
            pipe.load_lora_weights(self.spec.lora["repo"], weight_name=self.spec.lora["weight_name"])
        pipe.set_progress_bar_config(disable=True)
        return pipe

    def download(self) -> None:
        """Fetch the weights ahead of time, so that the first job doesn't wait or fail on a full disk."""
        import diffusers
        from huggingface_hub import hf_hub_download

        getattr(diffusers, self.spec.pipeline).download(self.spec.repo, revision=self.spec.revision)
        if self.spec.lora:
            hf_hub_download(self.spec.lora["repo"], self.spec.lora["weight_name"])

    def _load(self):
        if self._pipe is None:
            log.info("Loading %s", self.spec.repo)
            pipe, device = self._from_pretrained(), self._device()
            if device == "cuda" and self.settings.offload == "model":
                pipe.enable_model_cpu_offload()
            elif device == "cuda" and self.settings.offload == "sequential":
                pipe.enable_sequential_cpu_offload()
            else:
                pipe.to(device)
            self._pipe = pipe
        return self._pipe

    def _staged(self, prompt: str):
        """Encode the prompt and free the text encoder before the image model is loaded."""
        import torch

        device = self._device()
        encoder = self._from_pretrained(transformer=None, vae=None)
        encoder.to(device)
        with torch.inference_mode():
            embeds = encoder.encode_prompt(prompt, device=device)[0]
        del encoder
        self._free()
        pipe = self._from_pretrained(text_encoder=None, tokenizer=None)
        pipe.to(device)
        return pipe, embeds

    def generate(self, request: ProviderRequest) -> Image.Image:
        import torch

        total = self.spec.params.get("num_inference_steps", 0)

        def on_step_end(pipe, step, timestep, kwargs):
            request.on_step(step + 1, total)
            return kwargs

        call = dict(
            image=request.images or None,
            width=request.width,
            height=request.height,
            generator=torch.Generator("cpu").manual_seed(request.seed),
            callback_on_step_end=on_step_end,
            **self.spec.params,
        )
        staged = self.settings.offload == "staged"
        try:
            if staged:
                pipe, embeds = self._staged(request.prompt)
                call["prompt_embeds"] = embeds
            else:
                pipe = self._load()
                call["prompt"] = request.prompt
        except torch.cuda.OutOfMemoryError as exc:
            self.unload()
            raise ModelUnavailable("The GPU does not have enough memory to load this model.") from exc
        except (OSError, ImportError, RuntimeError) as exc:  # Downloads fail with RuntimeError when the disk is full.
            log.exception("Could not load %s", self.spec.repo)
            self._free()
            raise ModelUnavailable("The model could not be loaded. See the server log.") from exc
        try:
            with torch.inference_mode():
                return pipe(**call).images[0].convert("RGB")
        except torch.cuda.OutOfMemoryError as exc:
            self.unload()
            raise GenerationFailed("The GPU ran out of memory. Try a lower resolution.", "out_of_memory") from exc
        finally:
            if staged:
                del pipe
                self._free()

    @staticmethod
    def _free():
        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def unload(self) -> None:
        if self._pipe is not None:
            self._pipe = None
            self._free()
