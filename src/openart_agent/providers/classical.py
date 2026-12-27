"""Non-AI preview renderer: real brush strokes placed over the photo, after Hertzmann (1998).

It needs no weights or GPU, which makes it useful for development, tests and offline previews.
It can't combine photos or change a scene, and `auto` never selects it.
"""

import cv2
import numpy as np
from PIL import Image, ImageOps

from ..config import Settings
from ..library import ModelSpec, Style
from .base import Health, ProviderRequest


def _texture(kind: str, h: int, w: int, rng) -> np.ndarray:
    noise = rng.normal(0, 1, (h, w)).astype(np.float32)
    if kind == "canvas":
        y, x = np.mgrid[0:h, 0:w].astype(np.float32)
        weave = np.sin(x * 2.1) * (np.floor(y / 3) % 2 * 2 - 1) + np.sin(y * 2.1) * (np.floor(x / 3) % 2 * 2 - 1)
        return 0.6 * weave + 0.4 * cv2.GaussianBlur(noise, (0, 0), 1.0) * 2
    grain = cv2.GaussianBlur(noise, (0, 0), 1.3) * 3 + cv2.GaussianBlur(noise, (0, 0), 4) * 6
    return grain * 0.5


def _strokes(src: np.ndarray, o: dict, rng, on_step) -> np.ndarray:
    h, w = src.shape[:2]
    canvas = np.full_like(src, src.reshape(-1, 3).mean(0).astype(np.uint8))
    radii = o.get("radii", [16, 8, 4])
    for n, radius in enumerate(radii):
        ref = cv2.GaussianBlur(src, (0, 0), radius * 0.6)
        gray = cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx, gy = cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1)
        gx, gy = (cv2.GaussianBlur(g, (0, 0), radius * 1.5) for g in (gx, gy))
        error = cv2.absdiff(ref, canvas).sum(2).astype(np.float32)
        error = cv2.blur(error, (radius * 2 + 1, radius * 2 + 1))
        limit = 0 if n == 0 else 28
        ys, xs = np.mgrid[radius // 2 : h : radius, radius // 2 : w : radius]
        points = np.stack([xs.ravel(), ys.ravel()], 1)
        points = points + rng.integers(-radius // 2, radius // 2 + 1, points.shape)
        points = np.clip(points, 0, [w - 1, h - 1])
        points = points[error[points[:, 1], points[:, 0]] > limit]
        rng.shuffle(points)
        shade = rng.normal(0, o.get("jitter", 0.05) * 90, (len(points), 1)) + rng.normal(
            0, o.get("jitter", 0.05) * 60, (len(points), 3)
        )
        for (x, y), delta in zip(points, shade, strict=True):
            base = ref[y, x]
            color = tuple(int(c) for c in np.clip(base + delta, 0, 255))
            path, dx, dy, px, py = [(int(x), int(y))], 0.0, 0.0, float(x), float(y)
            for step in range(o.get("max_length", 9)):
                ix, iy = int(px), int(py)
                if step > 2 and np.abs(ref[iy, ix].astype(int) - base).sum() > 60:
                    break
                nx, ny = -gy[iy, ix], gx[iy, ix]
                norm = float(np.hypot(nx, ny))
                nx, ny = (nx / norm, ny / norm) if norm > 0.5 else (dx or 0.8, dy or 0.6)
                if nx * dx + ny * dy < 0:
                    nx, ny = -nx, -ny
                dx, dy = nx, ny
                px, py = px + dx * radius, py + dy * radius
                if not (0 <= px < w and 0 <= py < h):
                    break
                path.append((int(px), int(py)))
            if len(path) == 1:
                cv2.circle(canvas, path[0], radius // 2 + 1, color, -1, cv2.LINE_AA)
            else:
                cv2.polylines(canvas, [np.array(path, np.int32)], False, color, max(1, radius), cv2.LINE_AA)
        on_step(n + 1, len(radii))
    return canvas


def _relief(img: np.ndarray, strength: float) -> np.ndarray:
    """Light the paint surface from the top left so that strokes look raised."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    emboss = cv2.filter2D(gray, -1, np.array([[1, 1, 0], [1, 0, -1], [0, -1, -1]], np.float32))
    return np.clip(img + np.clip(emboss, -60, 60)[..., None] * strength, 0, 255)


def _watercolor(src: np.ndarray, rng, wobble_px: float = 40) -> np.ndarray:
    small = cv2.resize(src, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    for _ in range(3):
        small = cv2.bilateralFilter(small, 9, 40, 9)
    flat = cv2.resize(cv2.pyrMeanShiftFiltering(small, 8, 22), src.shape[1::-1], interpolation=cv2.INTER_CUBIC)
    h, w = src.shape[:2]
    wobble = [cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 6) * wobble_px for _ in range(2)]
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    flat = cv2.remap(flat, x + wobble[0], y + wobble[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    out = 255 - (255 - flat.astype(np.float32)) * 0.82
    edges = cv2.GaussianBlur(cv2.Canny(cv2.GaussianBlur(flat, (0, 0), 2), 20, 60), (0, 0), 1.2).astype(np.float32)
    out *= 1 - 0.35 * (edges / 255)[..., None]
    wash = cv2.GaussianBlur(rng.normal(0, 1, (h // 8 + 1, w // 8 + 1)).astype(np.float32), (0, 0), 5)
    out *= 1 + 0.6 * cv2.resize(wash, (w, h), interpolation=cv2.INTER_CUBIC)[..., None]
    return np.clip(out, 0, 255)


def _pencil(src: np.ndarray, o: dict, rng) -> np.ndarray:
    gray = cv2.cvtColor(src, cv2.COLOR_RGB2GRAY)
    gray = cv2.createCLAHE(2.0, (8, 8)).apply(gray)
    blur = cv2.GaussianBlur(255 - gray, (0, 0), o.get("blur", 17) / 2)
    line = cv2.divide(gray, 255 - blur, scale=256).astype(np.float32) / 255
    h, w = gray.shape
    tone, hatch = 1 - gray.astype(np.float32) / 255, np.zeros((h, w), np.float32)
    for angle, threshold in ((45, 0.35), (-45, 0.55), (15, 0.75)):
        noise = rng.normal(0, 1, (h, w)).astype(np.float32)
        k = np.zeros((25, 25), np.float32)
        t = np.deg2rad(angle)
        end = (int(12 + 12 * np.cos(t)), int(12 - 12 * np.sin(t)))
        start = (int(12 - 12 * np.cos(t)), int(12 + 12 * np.sin(t)))
        cv2.line(k, start, end, 1)
        streaks = np.clip(cv2.filter2D(noise, -1, k / k.sum()) * 3.5 + 0.45, 0, 1)
        hatch += streaks * np.clip((tone - threshold) * 2.5, 0, 0.45)
    out = np.clip(line ** o.get("darkness", 1.2) - hatch * o.get("darkness", 1.2) * 0.8, 0.05, 1) * 250
    return np.repeat(out[..., None], 3, 2)


def underpaint(image: Image.Image, style: Style, width: int, height: int, seed: int) -> Image.Image:
    """Break a photo into fine strokes as a reference for a generative model.

    Strokes are smaller than in the preview renderer, so faces and eyes stay readable.
    """
    rng = np.random.default_rng(seed)
    src = np.asarray(ImageOps.fit(image, (width, height), Image.Resampling.LANCZOS)).copy()
    if style.classical.get("renderer") == "watercolor":
        out = _watercolor(src, rng, wobble_px=6)
    else:
        scale = min(width, height) / 1024
        radii = sorted({max(2, round(r * scale)) for r in (14, 7, 4, 2)}, reverse=True)
        out = _strokes(src, {"radii": radii, "jitter": 0.03, "max_length": 7}, rng, lambda *_: None)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


class ClassicalProvider:
    def __init__(self, spec: ModelSpec, settings: Settings):
        self.spec = spec

    def health(self) -> Health:
        return Health(True, "built-in non-AI preview renderer")

    def generate(self, request: ProviderRequest) -> Image.Image:
        o, rng = request.style.classical, np.random.default_rng(request.seed)
        fitted = ImageOps.fit(request.images[0], (request.width, request.height), Image.Resampling.LANCZOS)
        src = np.asarray(fitted).copy()
        if (saturation := o.get("saturation", 1.0)) != 1.0:
            hsv = cv2.cvtColor(src, cv2.COLOR_RGB2HSV)
            hsv[..., 1] = cv2.convertScaleAbs(hsv[..., 1], alpha=saturation)
            src = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        renderer = o.get("renderer", "strokes")
        if renderer == "watercolor":
            out = _watercolor(src, rng)
        elif renderer == "pencil":
            out = _pencil(src, o, rng)
        else:
            out = _relief(_strokes(src, o, rng, request.on_step), 0.35)
        h, w = out.shape[:2]
        out = out.astype(np.float32)
        out += o.get("lift", 0) * (255 - out)
        if warmth := o.get("warmth", 0):
            out = out * (1 - warmth) + out * np.array([1.08, 0.94, 0.66], np.float32) * warmth
        out *= 1 + (_texture(o.get("texture", "paper"), h, w, rng) * 0.09 * o.get("texture_strength", 0.3))[..., None]
        if vignette := o.get("vignette", 0):
            y, x = np.mgrid[-1 : 1 : h * 1j, -1 : 1 : w * 1j].astype(np.float32)
            out *= (1 - vignette * np.clip((x * x + y * y) / 2, 0, 1))[..., None]
        request.on_step(1, 1)
        return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))

    def unload(self) -> None:
        pass
