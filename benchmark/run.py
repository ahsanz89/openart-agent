"""Run every model on the same photos, styles and seeds, and build a blinded review sheet.

python -m benchmark.run benchmark/manifest.yaml --models flux2-klein-4b qwen-image-edit-2511
"""

import argparse
import csv
import html
import json
import platform
import random
from pathlib import Path

import yaml

from openart_agent.agent import Agent
from openart_agent.schemas import GenerationRequest, JobStatus

CRITERIA = ["identity", "composition", "style", "quality"]


def machine() -> dict:
    info = {"python": platform.python_version(), "cpu": platform.processor() or platform.machine(), "gpu": None}
    try:
        import torch

        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            info["gpu"] = f"{p.name}, {p.total_memory / 1024**3:.0f} GB"
    except ImportError:
        pass
    return info


def peak_vram_gb() -> float | None:
    try:
        import torch

        if torch.cuda.is_available():
            peak = torch.cuda.max_memory_allocated() / 1024**3
            torch.cuda.reset_peak_memory_stats()
            return round(peak, 2)
    except ImportError:
        pass
    return None


def run(manifest: Path, models: list[str], out: Path, agent: Agent | None = None, resolution="standard") -> list[dict]:
    spec = yaml.safe_load(manifest.read_text())
    for case in spec["cases"]:
        if case.get("permission") is not True:
            raise SystemExit(
                f"Case '{case['id']}' has no recorded permission. Set permission: true only if you have it."
            )
    out.mkdir(parents=True, exist_ok=True)
    agent, rows, order = agent or Agent(), [], random.Random(spec.get("review_seed", 7))
    for model in models:
        for case in spec["cases"]:
            for style in spec["styles"]:
                request = GenerationRequest(
                    style=style,
                    model=model,
                    seed=spec.get("seed", 42),
                    resolution=resolution,
                    **case.get("request", {}),
                )
                photos = [(manifest.parent / p).read_bytes() for p in case["photos"]]
                job, _ = agent.submit(request, photos)
                agent.run(job.id)
                job = agent.store.get(job.id)
                review_id = f"{order.randrange(16**8):08x}"
                if job.status is JobStatus.COMPLETED:
                    (out / f"{review_id}.png").write_bytes(agent.store.result_path(job.id).read_bytes())
                rows.append(
                    {
                        "review_id": review_id, "model": model, "revision": job.model_revision, "case": case["id"],
                        "category": case["category"], "style": style, "status": job.status.value, "seed": job.seed,
                        "attempts": job.attempts, "seconds": job.generation_seconds, "peak_vram_gb": peak_vram_gb(),
                        "error": job.error_message or "", "warnings": " | ".join(job.warnings),
                        "photos": json.dumps([str(manifest.parent / p) for p in case["photos"]]),
                    }
                )  # fmt: skip
                agent.store.delete(job.id)
                print(rows[-1]["status"], model, case["id"], style, rows[-1]["seconds"])
    with (out / "key.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (out / "machine.json").write_text(json.dumps(machine(), indent=2))
    done = [r for r in rows if r["status"] == "COMPLETED"]
    order.shuffle(done)
    write_review(done, out)
    return rows


def write_review(rows: list[dict], out: Path) -> None:
    """Reviewers see photos and paintings but never the model name. Keep key.csv away from them."""
    with (out / "review_template.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["review_id", *CRITERIA, "accepted"])
        writer.writerows([r["review_id"], *[""] * (len(CRITERIA) + 1)] for r in rows)
    cards = "".join(
        f"<section><h2>{r['review_id']}</h2><p>{html.escape(r['style'])}</p>"
        + "".join(f'<img src="{html.escape(Path(p).resolve().as_uri())}">' for p in json.loads(r["photos"]))
        + f'<img src="{r["review_id"]}.png"></section>'
        for r in rows
    )
    (out / "review.html").write_text(
        "<!doctype html><meta charset=utf-8><title>Blinded review</title><style>body{font-family:sans-serif}"
        "img{height:360px;margin:4px}</style><h1>Blinded review</h1><p>Score each criterion from 1 to 5 in a copy of "
        "review_template.csv. Set accepted to yes or no.</p>" + cards
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--resolution", default="standard")
    parser.add_argument("--out", type=Path, default=Path("benchmark/results"))
    a = parser.parse_args()
    run(a.manifest, a.models, a.out, resolution=a.resolution)
