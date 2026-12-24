"""Runs a workflow on a ComfyUI server that you host.

Export the workflow in API format and use these placeholders as input values:
{{prompt}} {{seed}} {{width}} {{height}} {{image_1}} {{image_2}} {{image_3}}
"""

import copy
import io
import json
import time
import uuid
from pathlib import Path

import httpx
from PIL import Image

from ..config import Settings
from ..errors import GenerationFailed, ModelUnavailable
from ..library import ModelSpec
from .base import Health, ProviderRequest


def fill(node, values: dict):
    """Replace placeholders, keeping the value's own type when it is the whole string."""
    if isinstance(node, dict):
        return {k: fill(v, values) for k, v in node.items()}
    if isinstance(node, list):
        return [fill(v, values) for v in node]
    if isinstance(node, str):
        for key, value in values.items():
            token = "{{" + key + "}}"
            if node == token:
                return value
            node = node.replace(token, str(value))
    return node


class ComfyUIProvider:
    poll_seconds = 1.0
    timeout_seconds = 1800

    def __init__(self, spec: ModelSpec, settings: Settings, transport: httpx.BaseTransport | None = None):
        self.spec, self.settings, self._transport = spec, settings, transport

    def _client(self) -> httpx.Client:
        return httpx.Client(base_url=self.settings.comfyui_url, timeout=60, transport=self._transport)

    def health(self) -> Health:
        if not self.settings.comfyui_url:
            return Health(False, "OPENART_COMFYUI_URL is not set.")
        if not self.spec.workflow or not Path(self.spec.workflow).is_file():
            return Health(False, "The workflow file was not found.")
        try:
            with self._client() as client:
                client.get("/system_stats", timeout=5).raise_for_status()
        except httpx.HTTPError as exc:
            return Health(False, f"ComfyUI did not answer: {exc}")
        return Health(True, "ComfyUI is reachable")

    def generate(self, request: ProviderRequest) -> Image.Image:
        values = {
            "prompt": request.prompt,
            "seed": request.seed,
            "width": request.width,
            "height": request.height,
        }
        try:
            with self._client() as client:
                for i, image in enumerate(request.images, 1):
                    buf = io.BytesIO()
                    image.save(buf, "PNG")
                    name = f"openart-{uuid.uuid4().hex}.png"
                    sent = client.post("/upload/image", files={"image": (name, buf.getvalue(), "image/png")})
                    values[f"image_{i}"] = sent.raise_for_status().json()["name"]
                workflow = fill(copy.deepcopy(json.loads(Path(self.spec.workflow).read_text())), values)
                response = client.post("/prompt", json={"prompt": workflow})
                prompt_id = response.raise_for_status().json()["prompt_id"]
                deadline = time.monotonic() + self.timeout_seconds
                while time.monotonic() < deadline:
                    request.on_step(0, 0)
                    entry = client.get(f"/history/{prompt_id}").raise_for_status().json().get(prompt_id)
                    if entry:
                        if entry.get("status", {}).get("status_str") == "error":
                            raise GenerationFailed("The ComfyUI workflow failed.")
                        for output in entry.get("outputs", {}).values():
                            for ref in output.get("images", []):
                                view = client.get("/view", params=ref).raise_for_status()
                                return Image.open(io.BytesIO(view.content)).convert("RGB")
                        raise GenerationFailed("The ComfyUI workflow returned no image.")
                    time.sleep(self.poll_seconds)
        except httpx.HTTPError as exc:
            raise ModelUnavailable(f"ComfyUI request failed: {exc}") from exc
        raise GenerationFailed("The ComfyUI workflow timed out.", "timeout")

    def unload(self) -> None:
        pass
