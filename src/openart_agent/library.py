"""Loads versioned style, pose, background and model templates, with optional user overrides."""

from importlib import resources
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

from .schemas import SubjectLabel


class Style(BaseModel):
    id: str
    name: str
    description: str = ""
    recommended: list[str] = Field(default_factory=list)
    prompt: str
    underpainting: bool = False
    classical: dict = Field(default_factory=dict)


class Pose(BaseModel):
    id: str
    name: str
    category: str
    prompt: str
    adults_only: bool = False
    min_subjects: int = 2
    max_subjects: int = 3
    allowed_labels: list[SubjectLabel] = Field(default_factory=lambda: list(SubjectLabel))
    required_labels: list[SubjectLabel] = Field(default_factory=list)


class Background(BaseModel):
    id: str
    name: str
    prompt: str = ""


class Capabilities(BaseModel):
    max_images: int = 1
    compositions: bool = False


class ModelSpec(BaseModel):
    id: str
    provider: str
    repo: str | None = None
    revision: str | None = None
    pipeline: str | None = None
    lora: dict | None = None
    quantize: str | None = None
    workflow: str | None = None
    license: str
    license_url: str
    commercial_use: bool
    dev_only: bool = False
    supports_staged: bool = False
    min_vram_gb: float = 0
    capabilities: Capabilities = Field(default_factory=Capabilities)
    params: dict = Field(default_factory=dict)


class Library:
    """User templates with an existing id replace the built-in one; new ids are added."""

    def __init__(self, override_dir: Path | None = None):
        self.override_dir = override_dir
        self.versions: dict[str, int] = {}
        self.styles = self._load("styles", Style)
        self.poses = self._load("poses", Pose)
        self.backgrounds = self._load("backgrounds", Background)
        self.models = self._load("models", ModelSpec)

    def _load(self, kind: str, cls):
        raw = yaml.safe_load(resources.files("openart_agent").joinpath(f"templates/{kind}.yaml").read_text())
        self.versions[kind] = raw["version"]
        items = {}
        if self.override_dir and (path := self.override_dir / f"{kind}.yaml").is_file():
            user = yaml.safe_load(path.read_text()) or {}
            # User entries come first so that user models are preferred by `auto`.
            items = {e["id"]: cls(**e) for e in user.get(kind, [])}
        for entry in raw[kind]:
            items.setdefault(entry["id"], cls(**entry))
        return items
