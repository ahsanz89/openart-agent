from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All settings come from OPENART_* environment variables or a local .env file."""

    model_config = SettingsConfigDict(env_prefix="OPENART_", env_file=".env", extra="ignore")

    data_dir: Path = Path("data")
    # Extra directory holding styles.yaml / poses.yaml / backgrounds.yaml / models.yaml overrides.
    templates_dir: Path | None = None

    # "auto" picks the first installed and healthy model able to do the job. It never picks a dev-only model.
    default_model: str = "auto"
    device: Literal["auto", "cuda", "mps", "cpu"] = "auto"
    # none: everything on the device. model: swap whole parts in and out. sequential: lowest VRAM, slowest.
    # staged: load the text encoder, free it, then load the image model (for low RAM or CPU-only hosts).
    offload: Literal["none", "model", "sequential", "staged"] = "model"
    comfyui_url: str | None = None

    # Comma-separated keys. Empty is allowed only when binding to localhost (see cli.py).
    api_keys: str = ""
    rate_limit_per_minute: int = 30
    max_upload_mb: int = 15
    max_queue: int = 100
    workers: int = 1

    max_retries: int = 1
    # Files and job records older than this are deleted. 0 keeps them until deleted through the API.
    retention_hours: int = 24
    # required: refuse to generate if the safety models are not installed. auto: use them if installed.
    safety: Literal["required", "auto", "off"] = "auto"

    @property
    def api_key_set(self) -> set[str]:
        return {k.strip() for k in self.api_keys.split(",") if k.strip()}
