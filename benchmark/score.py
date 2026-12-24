"""Combine reviewers' sheets with the hidden key into weighted scores.

    python -m benchmark.score benchmark/results reviewer1.csv reviewer2.csv

A failed generation scores 0 and counts as not accepted, so failures can't be hidden.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

WEIGHTS = {"identity": 0.35, "composition": 0.20, "style": 0.20, "quality": 0.15, "speed": 0.10}


def read(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def score(results: Path, reviews: list[Path]) -> dict:
    key = read(results / "key.csv")
    marks = defaultdict(list)
    for path in reviews:
        for row in read(path):
            values = {c: float(row[c]) for c in ("identity", "composition", "style", "quality")}
            if not all(1 <= v <= 5 for v in values.values()) or row["accepted"].lower() not in {"yes", "no"}:
                raise ValueError(f"{path.name}: incomplete or invalid scores for {row['review_id']}")
            marks[row["review_id"]].append({**values, "accepted": row["accepted"].lower() == "yes"})
    seconds = [float(r["seconds"]) for r in key if r["status"] == "COMPLETED"]
    fastest = min(seconds) if seconds else 0
    report = {}
    for model in dict.fromkeys(r["model"] for r in key):
        rows, totals, accepted, quality = [r for r in key if r["model"] == model], [], [], []
        for row in rows:
            if row["status"] != "COMPLETED":
                totals.append(0)
                accepted.append(0)
                continue
            if not (got := marks.get(row["review_id"])):
                raise ValueError(f"No review for {row['review_id']}")
            avg = {c: mean(m[c] for m in got) for c in ("identity", "composition", "style", "quality")}
            avg["speed"] = 1 + 4 * fastest / float(row["seconds"])
            totals.append(sum(WEIGHTS[c] * (avg[c] - 1) / 4 for c in WEIGHTS) * 100)
            accepted.append(mean(m["accepted"] for m in got))
            quality.append(avg["quality"])
        warned = sum("missing" in r["warnings"] or "extra person" in r["warnings"] for r in rows)
        report[model] = {
            "outputs": len(rows),
            "failed": sum(r["status"] != "COMPLETED" for r in rows),
            "weighted_score": round(mean(totals), 1),
            "accepted_percent": round(mean(accepted) * 100, 1),
            "visual_quality": round(mean(quality), 2) if quality else 0,
            "person_count_warnings": warned,
        }
        r = report[model]
        r["meets_targets"] = r["accepted_percent"] >= 80 and r["visual_quality"] >= 4 and warned <= len(rows) * 0.02
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("reviews", nargs="+", type=Path)
    a = parser.parse_args()
    print(json.dumps(score(a.results, a.reviews), indent=2))
