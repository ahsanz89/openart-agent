"""Request rules that need no model, plus optional local image classifiers."""

from __future__ import annotations

import logging
from functools import cached_property

from PIL import Image

from .errors import ModelUnavailable, ModerationRejected
from .library import Pose
from .schemas import GenerationRequest, SubjectLabel

log = logging.getLogger(__name__)
ANIMALS = ["cat", "dog", "rabbit", "parrot", "horse", "hamster", "guinea pig", "turtle", "goat", "chicken"]
ADULT_LABELS = {SubjectLabel.PERSON_1, SubjectLabel.PERSON_2}


def check_request(request: GenerationRequest, pose: Pose | None) -> None:
    """Romantic and wedding scenes are for adults only, whatever a template override says."""
    if pose is None:
        return
    if pose.adults_only or pose.category in {"romantic", "wedding"}:
        if set(request.subjects) - ADULT_LABELS:
            raise ModerationRejected("Romantic and wedding scenes are only for two adults.")
        if not request.adults_confirmed:
            raise ModerationRejected("Confirm that everyone in this romantic or wedding scene is an adult.")


class SafetyChecker:
    """Local classifiers. Nothing is sent to a third party and no scores are stored."""

    NSFW = "Falconsai/nsfw_image_detection"
    CLIP = "openai/clip-vit-base-patch32"
    AGE_PROMPTS = ["a photo of a child", "a photo of a baby", "a photo of an adult", "a photo of an elderly person"]

    def __init__(self, mode: str):
        self.mode = mode

    @cached_property
    def _pipes(self):
        if self.mode == "off":
            return None
        try:
            from transformers import pipeline

            return (
                pipeline("image-classification", model=self.NSFW, device=-1),
                pipeline("zero-shot-image-classification", model=self.CLIP, device=-1),
            )
        except Exception as exc:
            if self.mode == "required":
                raise ModelUnavailable("The safety models are not available, so nothing can be generated.") from exc
            log.warning("Image safety models are not available: %s", exc)
            return None

    @property
    def active(self) -> bool:
        return self._pipes is not None

    def check_images(self, images: list[Image.Image], adults_only: bool) -> None:
        if self._pipes is None:
            return
        nsfw, clip = self._pipes
        for image in images:
            scores = {r["label"].lower(): r["score"] for r in nsfw(image)}
            if scores.get("nsfw", 0) > 0.7:
                raise ModerationRejected("This image can't be used because it appears to contain sexual content.")
            if adults_only:
                result = {r["label"]: r["score"] for r in clip(image, candidate_labels=self.AGE_PROMPTS)}
                if result[self.AGE_PROMPTS[0]] + result[self.AGE_PROMPTS[1]] > 0.5:
                    raise ModerationRejected("Romantic and wedding scenes are only for adults.")

    def animal(self, image: Image.Image) -> str | None:
        """Name a pet's species, or None when unsure. Told only "pet", models tend to paint a dog."""
        if self._pipes is None:
            return None
        labels = [f"a photo of a {a}" for a in ANIMALS]
        best = max(self._pipes[1](image, candidate_labels=labels), key=lambda r: r["score"])
        return best["label"].removeprefix("a photo of a ") if best["score"] > 0.6 else None
