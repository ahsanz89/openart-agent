"""Run a real model through the whole agent and save what it makes. Used by the real-model workflow.

People are invented by the model itself, so no real person's photo is needed. This proves that the
pipeline works and shows its output. It is not the scored benchmark, which needs real photos and reviewers.
"""

import argparse
import io
import json
import resource
import time
from pathlib import Path

from PIL import Image

from openart_agent.agent import Agent
from openart_agent.providers import ProviderRequest
from openart_agent.schemas import GenerationRequest

PEOPLE = {
    "woman": "A photo of a 30-year-old woman with shoulder-length dark curly hair and a green blouse, facing the camera, "
    "head and shoulders, plain grey wall, natural window light",
    "man": "A photo of a 35-year-old man with a short beard, glasses and a navy shirt, facing the camera, "
    "head and shoulders, plain beige wall, natural window light",
}
COUPLE = dict(type="composition", subjects=["person_1", "person_2"], adults_confirmed=True)
CASES = {
    "cat-oil": (["cat"], dict(style="classic_oil")),
    "cat-pencil": (["cat"], dict(style="pencil_sketch")),
    "coffee-watercolor": (["coffee"], dict(style="watercolor")),
    "coffee-impressionist": (["coffee"], dict(style="impressionist")),
    "portrait-oil": (["woman"], dict(style="classic_portrait")),
    "portrait-charcoal": (["man"], dict(style="charcoal")),
    "couple-hands-watercolor": (["woman", "man"], dict(style="watercolor", pose="holding_hands", background="garden", **COUPLE)),
    "couple-sunset-oil": (["woman", "man"], dict(style="classic_oil", pose="sunset_portrait", background="sunset", **COUPLE)),
    "person-cat-pastel": (["woman", "cat"], dict(style="pastel", type="composition", pose="person_cat", subjects=["person_1", "pet"])),
    "three-oil": (["woman", "man", "cat"], dict(style="acrylic", type="composition", pose="couple_pet", subjects=["person_1", "person_2", "pet"])),
}  # fmt: skip


def load(name: str, agent: Agent, model: str, out: Path) -> bytes:
    path = out / f"input-{name}.png"
    if not path.exists():
        if name in PEOPLE:
            provider = agent.registry.get(model)
            style = agent.library.styles["classic_oil"]  # Unused by generative models.
            image = provider.generate(ProviderRequest(PEOPLE[name], [], style, 512, 512, 11))
        else:  # CC0 photographs bundled with scikit-image.
            from skimage import data

            image = Image.fromarray({"cat": data.chelsea, "coffee": data.coffee}[name]())
        image.save(path)
    return path.read_bytes()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+", choices=list(CASES))
    parser.add_argument("--model", default="flux2-klein-4b")
    parser.add_argument("--out", type=Path, default=Path("output"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True)
    agent, failed = Agent(), 0
    print("safety models:", agent.safety.active, "| face counting:", agent.quality.counts_faces, flush=True)
    for case in args.cases:
        names, extra = CASES[case]
        started = time.monotonic()
        photos = [load(n, agent, args.model, args.out) for n in names]
        job, _ = agent.submit(GenerationRequest(model=args.model, seed=42, resolution="draft", **extra), photos)
        agent.run(job.id)
        job = agent.store.get(job.id)
        info = dict(
            case=case, status=job.status, seconds=job.generation_seconds, wall=round(time.monotonic() - started),
            attempts=job.attempts, seed=job.seed, warnings=job.warnings, error=job.error_message,
            steps=[job.step, job.total_steps], peak_rss_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1),
        )  # fmt: skip
        print(json.dumps(info), flush=True)
        (args.out / f"{case}.json").write_text(json.dumps(info, indent=2))
        if job.status == "COMPLETED":
            data = agent.store.result_path(job.id).read_bytes()
            Image.open(io.BytesIO(data)).save(args.out / f"{case}.png")
        else:
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
