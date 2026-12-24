"""Decoding, checking and preparing photographs."""

import io
import warnings as pywarnings

import cv2
import numpy as np
from PIL import Image, ImageCms, ImageOps, UnidentifiedImageError

from .schemas import ImageIssue, ImageReport

FORMATS = {"JPEG", "PNG", "WEBP"}
MIN_SIDE = 256
MAX_PIXELS = 50_000_000
WORKING_SIDE = 2048

SIZES = {  # width, height; every side divides by 16
    "draft": {"square": (512, 512), "portrait": (448, 576), "landscape": (576, 448)},
    "standard": {"square": (1024, 1024), "portrait": (896, 1152), "landscape": (1152, 896)},
    "high": {"square": (1408, 1408), "portrait": (1232, 1584), "landscape": (1584, 1232)},
}


def _issue(code, severity, message):
    return ImageIssue(code=code, severity=severity, message=message)


def decode(data: bytes, index: int = 0, max_bytes: int = 15_000_000) -> tuple[Image.Image | None, ImageReport]:
    """Return an upright sRGB image and a report. Metadata such as GPS position is dropped."""

    def fail(code, message):
        return None, ImageReport(index=index, ok=False, issues=[_issue(code, "error", message)])

    if len(data) > max_bytes:
        return fail("file_too_large", f"This photo is over {max_bytes // 1_000_000} MB. Choose a smaller one.")
    try:
        with pywarnings.catch_warnings():
            pywarnings.simplefilter("error", Image.DecompressionBombWarning)
            img = Image.open(io.BytesIO(data), formats=sorted(FORMATS))
            if img.width * img.height > MAX_PIXELS:
                return fail("too_many_pixels", "This photo is too large. Choose one under 50 megapixels.")
            size = img.size
            img.load()
    except (UnidentifiedImageError, Image.DecompressionBombError, Image.DecompressionBombWarning):
        return fail("unsupported_file", "This file is not a JPEG, PNG or WebP photo.")
    except (OSError, SyntaxError, ValueError):
        return fail("unreadable", "This photo is damaged and can't be opened.")

    if min(size) < MIN_SIDE:
        return fail("too_small", f"This photo is too small. Each side needs at least {MIN_SIDE} pixels.")

    icc = img.info.get("icc_profile")
    img = ImageOps.exif_transpose(img)
    if icc and img.mode in ("RGB", "RGBA"):
        try:
            img = ImageCms.profileToProfile(
                img, ImageCms.ImageCmsProfile(io.BytesIO(icc)), ImageCms.createProfile("sRGB"), outputMode=img.mode
            )
        except (ImageCms.PyCMSError, OSError):
            pass  # A broken profile is ignored and the pixels are read as sRGB.
    if img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info:
        rgba = img.convert("RGBA")
        img = Image.new("RGB", rgba.size, "white")
        img.paste(rgba, mask=rgba.getchannel("A"))
    img = img.convert("RGB")
    img.info.clear()
    img.thumbnail((WORKING_SIDE, WORKING_SIDE), Image.Resampling.LANCZOS)
    report = ImageReport(index=index, ok=True, width=size[0], height=size[1], issues=quality_issues(img))
    return img, report


def quality_issues(img: Image.Image) -> list[ImageIssue]:
    """Advice only: none of these block a job, and a missing face is never an issue."""
    small = img.copy()
    small.thumbnail((768, 768))
    gray = cv2.cvtColor(np.asarray(small), cv2.COLOR_RGB2GRAY)
    issues = []
    if gray.std() < 8:
        issues.append(_issue("low_contrast", "warning", "The subject is hard to see. Try a photo with more contrast."))
    elif cv2.Laplacian(gray, cv2.CV_64F).var() < 40:
        issues.append(
            _issue("blurry", "warning", "This photo looks blurry. A sharper one will give a better painting.")
        )
    mean = gray.mean()
    if mean < 45:
        issues.append(_issue("too_dark", "warning", "This photo is quite dark. Try one taken in better light."))
    elif mean > 225:
        issues.append(_issue("too_bright", "warning", "This photo is very bright. Try one with softer light."))
    if min(img.size) < 512:
        issues.append(_issue("low_resolution", "warning", "This photo is small, so fine details may be lost."))
    return issues


def output_size(images: list[Image.Image], aspect: str, resolution: str, composition: bool) -> tuple[int, int]:
    if aspect == "auto":
        if composition:
            aspect = "portrait" if len(images) == 2 else "landscape"
        else:  # Keep the photo's own shape at the same pixel budget.
            w, h = images[0].size
            ratio = min(max(w / h, 0.5), 2.0)
            area = SIZES[resolution]["square"][0] ** 2
            height = (area / ratio) ** 0.5
            return max(256, round(height * ratio / 16) * 16), max(256, round(height / 16) * 16)
    return SIZES[resolution][aspect]
