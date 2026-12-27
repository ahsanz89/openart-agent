"""Make preview art for every style, pose and background with the default model.

Everyone shown is invented by the model. Each style sample is a real photo-to-painting edit that uses the
same instruction an app user's photo would get. Prompts are encoded first, so the model loads only once.
"""

import argparse
import time
from pathlib import Path

import torch
from PIL import Image

from openart_agent import prompts
from openart_agent.config import Settings
from openart_agent.library import Library
from openart_agent.providers.classical import underpaint
from openart_agent.providers.diffusers import DiffusersProvider

PHOTOS = {
    "classic_oil": "a wooden table with ripe pears, a blue ceramic jug and a linen cloth beside a window",
    "watercolor": "a quiet canal lined with colorful old houses and moored rowing boats, morning light",
    "acrylic": "a scarlet macaw perched on a branch, side view, green blurred background",
    "impressionist": "a garden path with poppies and irises leading to a small white bridge, summer afternoon",
    "pencil_sketch": "an elderly man with a kind lined face and a knitted hat, head and shoulders, soft light",
    "charcoal": "a cello player in a dark concert hall, lit from one side, eyes closed",
    "pastel": "a golden retriever lying on grass looking at the camera, soft evening light",
    "classic_portrait": "a woman of about forty with silver earrings and dark hair in a loose bun, burgundy dress, three-quarter view, dark background",
    "vintage": "a harbor with wooden sailing boats and stone warehouses under a cloudy sky",
    "canvas": "a mountain lake with pine trees and snow-capped peaks reflected in still water",
}
MEDIUM = "loose gouache illustration on textured paper, muted greens, ochre and cream, visible brush marks, simple background, no text"
POSE_WHO = {
    "romantic": "a man and a woman in their thirties, both adults, fully clothed in casual clothes",
    "wedding": "an adult bride in a modest gown and an adult groom in a suit",
    "family": "a mother, a father and their young daughter, everyday clothes",
    "friends": "three adult friends in everyday clothes",
}
PET_WHO = {
    "person_dog": "a woman and her brown dog", "person_cat": "a man and his grey cat",
    "couple_pet": "an adult couple and their small dog", "family_pets": "a mother, a father, their young son and their dog",
}  # fmt: skip
BACKDROP = "landscape painting in oil on canvas, visible brushstrokes, rich natural color, no people, no text"


def jobs(library: Library) -> dict[str, tuple[str, tuple[int, int], str | None]]:
    """name -> (prompt, size, name of the input photo)"""
    out = {}
    for style_id, scene in PHOTOS.items():
        out[f"photo-{style_id}"] = (f"A natural photograph of {scene}", (512, 640), None)
        text = prompts.single(library.styles[style_id], library.backgrounds["auto"])
        out[f"style-{style_id}"] = (text, (512, 640), f"photo-{style_id}")
    for pose in library.poses.values():
        who = PET_WHO.get(pose.id) or POSE_WHO[pose.category]
        out[f"pose-{pose.id}"] = (f"{who}, {pose.prompt}, {MEDIUM}", (448, 560), None)
    for bg in library.backgrounds.values():
        if bg.prompt:
            out[f"background-{bg.id}"] = (f"{bg.prompt}, {BACKDROP}", (448, 560), None)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--only", default="")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, default=Path("output"))
    args = parser.parse_args()
    library = Library()
    todo = jobs(library)
    # A style sample needs its photo, so the pair stays in one shard.
    groups: dict[str, list[str]] = {}
    for name in todo:
        groups.setdefault(name.replace("style-", "photo-", 1) if name.startswith("style-") else name, []).append(name)
    names = [n for i, g in enumerate(groups.values()) if i % args.shards == args.shard for n in g]
    if args.only:
        names = [n for n in names if any(part in n for part in args.only.split(","))]
    args.out.mkdir(exist_ok=True)
    if not names:
        return

    spec = library.models["flux2-klein-4b"]
    provider = DiffusersProvider(spec, Settings(device="cpu", offload="staged"))
    with torch.inference_mode():
        encoder = provider._from_pretrained(transformer=None, vae=None)
        embeds = {n: encoder.encode_prompt(todo[n][0], device="cpu")[0] for n in names}
        del encoder
        provider._free()
        pipe = provider._from_pretrained(text_encoder=None, tokenizer=None)
        for name in names:
            _, (width, height), source = todo[name]
            started = time.monotonic()
            image = [Image.open(args.out / f"{source}.jpg")] if source else None
            style = library.styles.get(name.removeprefix("style-"))
            if image and style.underpainting:  # Same preparation as the agent.
                image = [underpaint(image[0], style, width, height, args.seed)]
            result = pipe(
                image=image, prompt_embeds=embeds[name], width=width, height=height,
                generator=torch.Generator("cpu").manual_seed(args.seed), **spec.params,
            ).images[0]  # fmt: skip
            result.convert("RGB").save(args.out / f"{name}.jpg", quality=92)
            print(name, round(time.monotonic() - started), "s", flush=True)


if __name__ == "__main__":
    main()
