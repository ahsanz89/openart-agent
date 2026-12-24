"""Checks on finished images. Faces are counted, never identified, and nothing about them is stored."""

import logging
from functools import cached_property

import cv2
import numpy as np
from PIL import Image

log = logging.getLogger(__name__)


class QualityChecker:
    REPO, FILE = "opencv/face_detection_yunet", "face_detection_yunet_2023mar.onnx"

    @cached_property
    def _model_path(self) -> str | None:
        try:
            from huggingface_hub import hf_hub_download

            return hf_hub_download(self.REPO, self.FILE)
        except Exception as exc:
            log.warning("Face counting is off: %s", exc)
            return None

    @property
    def counts_faces(self) -> bool:
        return self._model_path is not None

    def face_count(self, image: Image.Image) -> int | None:
        if not self._model_path:
            return None
        small = image.copy()
        small.thumbnail((1024, 1024))
        detector = cv2.FaceDetectorYN.create(self._model_path, "", small.size, 0.75)
        _, faces = detector.detect(cv2.cvtColor(np.asarray(small), cv2.COLOR_RGB2BGR))
        return 0 if faces is None else len(faces)

    def problems(self, output: Image.Image, inputs: list[Image.Image], composition: bool) -> list[tuple[str, str]]:
        gray = cv2.cvtColor(np.asarray(output), cv2.COLOR_RGB2GRAY)
        if gray.std() < 4:
            return [("blank_output", "The painting came out blank.")]
        if not composition and self.unchanged(output, inputs[0]):
            return [("unchanged_output", "The painting looks the same as the photo.")]
        if composition:
            expected = [self.face_count(i) for i in inputs]
            found = self.face_count(output)
            # Judge only when each photo shows at most one face; a group photo is ambiguous.
            if found is not None and all(n is not None and n <= 1 for n in expected) and sum(expected) != found:
                if found < sum(expected):
                    return [("missing_person", "Someone may be missing or turned away in this painting.")]
                return [("extra_person", "This painting may show an extra person.")]
        return []

    @staticmethod
    def unchanged(output: Image.Image, source: Image.Image) -> bool:
        a = np.asarray(output.resize((256, 256)), np.int16)
        b = np.asarray(source.resize((256, 256)), np.int16)
        return float(np.abs(a - b).mean()) < 1.5
