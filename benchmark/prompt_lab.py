"""Compare ways of asking for a painting on the same photos and seed. Results guide the templates."""

import argparse
import time
from pathlib import Path

import torch
from PIL import Image

from openart_agent.config import Settings
from openart_agent.library import Library
from openart_agent.providers import ProviderRequest
from openart_agent.providers.classical import ClassicalProvider
from openart_agent.providers.diffusers import DiffusersProvider

BOLD = {
    "watercolor": "A loose, expressive watercolor painting of image 1 on rough paper. Big transparent washes that bleed "
    "into each other, blooms, drips, soft irregular edges, a few pencil lines, areas of bare white paper.",
    "impressionist": "An impressionist oil painting of image 1. Thick, short, separate dabs of unblended color, broken "
    "brushwork everywhere, shimmering light, forms dissolve into strokes.",
    "acrylic": "A bold acrylic painting of image 1 on canvas. Flat, chunky, clearly visible brush strokes, simplified "
    "color shapes, thick opaque paint, confident edges.",
    "classic_portrait": "An old-master oil portrait of image 1. Visible brush strokes in the skin and clothing, layered "
    "glazes, loose dark background, painted light.",
}
TAIL = (
    " Painted entirely by hand: every shape is simplified into brushwork and no photographic detail or sharpness is left."
    " Same subject, pose and composition, and any face stays recognizable. No text, no frame."
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photos", type=Path, help="folder with photo-<style>.jpg files")
    parser.add_argument("styles", nargs="+")
    parser.add_argument("--out", type=Path, default=Path("output"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True)
    library, settings = Library(), Settings(device="cpu", offload="staged")
    provider = DiffusersProvider(library.models["flux2-klein-4b"], settings)
    painter = ClassicalProvider(library.models["classical-preview"], settings)
    with torch.inference_mode():
        encoder = provider._from_pretrained(transformer=None, vae=None)
        embeds = {s: encoder.encode_prompt(BOLD[s] + TAIL, device="cpu")[0] for s in args.styles}
        del encoder
        provider._free()
        pipe = provider._from_pretrained(text_encoder=None, tokenizer=None)
        for style in args.styles:
            photo = Image.open(args.photos / f"photo-{style}.jpg").convert("RGB")
            width, height = photo.size
            strokes = painter.generate(ProviderRequest("", [photo], library.styles[style], width, height, 1))
            strokes.save(args.out / f"lab-{style}-ref.jpg")
            small = photo.resize((width * 5 // 8 // 16 * 16, height * 5 // 8 // 16 * 16), Image.Resampling.LANCZOS)
            for name, reference in {"bold": photo, "small": small, "strokes": strokes}.items():
                started = time.monotonic()
                out = pipe(
                    image=[reference], prompt_embeds=embeds[style], width=width, height=height,
                    generator=torch.Generator("cpu").manual_seed(7), **library.models["flux2-klein-4b"].params,
                ).images[0]  # fmt: skip
                out.convert("RGB").save(args.out / f"lab-{style}-{name}.jpg", quality=92)
                print(style, name, round(time.monotonic() - started), "s", flush=True)


if __name__ == "__main__":
    main()
