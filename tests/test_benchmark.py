import csv

import pytest
from conftest import photo

from benchmark.run import run
from benchmark.score import score

MANIFEST = (
    "styles: [classic_oil, watercolor]\ncases:\n  - {id: a, category: portrait, permission: %s, photos: [a.jpg]}\n"
)


def test_benchmark_is_blinded_and_scored(make_agent, tmp_path):
    (tmp_path / "a.jpg").write_bytes(photo())
    manifest, out = tmp_path / "m.yaml", tmp_path / "out"
    manifest.write_text(MANIFEST % "true")
    rows = run(manifest, ["flux2-klein-4b", "classical-preview"], out, make_agent(), "draft")
    assert len(rows) == 4 and all((out / f"{r['review_id']}.png").exists() for r in rows)
    page = (out / "review.html").read_text()
    assert "flux" not in page and "classical" not in page

    review = tmp_path / "r.csv"
    with review.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["review_id", "identity", "composition", "style", "quality", "accepted"])
        w.writerows([r["review_id"], 5, 5, 5, 5, "yes"] for r in rows)
    report = score(out, [review])
    assert report["classical-preview"]["meets_targets"]
    assert max(m["weighted_score"] for m in report.values()) > 90


def test_failures_lower_the_score(tmp_path):
    (tmp_path / "key.csv").write_text("review_id,model,status,seconds,warnings\na,m,COMPLETED,2,\nb,m,FAILED,,\n")
    (tmp_path / "r.csv").write_text("review_id,identity,composition,style,quality,accepted\na,5,5,5,5,yes\n")
    report = score(tmp_path, [tmp_path / "r.csv"])["m"]
    assert report["weighted_score"] == 50 and report["accepted_percent"] == 50 and not report["meets_targets"]


def test_photos_need_permission(make_agent, tmp_path):
    (tmp_path / "m.yaml").write_text(MANIFEST % "false")
    with pytest.raises(SystemExit, match="permission"):
        run(tmp_path / "m.yaml", ["flux2-klein-4b"], tmp_path / "out", make_agent())
