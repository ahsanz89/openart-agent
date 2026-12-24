import io
import json
import threading

import pytest
from conftest import FakeModel, photo, wait
from fastapi.testclient import TestClient
from PIL import Image

from openart_agent.api import create_app


def post(client, request, photos=None, **headers):
    files = [("photos", (f"{i}.jpg", p, "image/jpeg")) for i, p in enumerate(photos or [photo()])]
    return client.post("/v1/generations", data={"request": json.dumps(request)}, files=files, headers=headers)


COUPLE = {
    "type": "composition",
    "style": "watercolor",
    "pose": "holding_hands",
    "subjects": ["person_1", "person_2"],
    "adults_confirmed": True,
    "background": "garden",
}


def test_single_painting_end_to_end(client):
    r = post(client, {"style": "classic_oil", "resolution": "draft"})
    assert r.status_code == 202
    job = wait(client, r.json()["id"])
    assert job["status"] == "COMPLETED", job
    assert (job["step"], job["total_steps"]) == (4, 4)
    result = client.get(f"/v1/generations/{job['id']}/result")
    img = Image.open(io.BytesIO(result.content))
    assert img.format == "PNG" and "trainedAlgorithmicMedia" in img.info["DigitalSourceType"]
    assert result.headers["cache-control"] == "private, no-store"


def test_couple_composition_uses_both_photos(client):
    job = wait(client, post(client, COUPLE, [photo(1), photo(2)]).json()["id"])
    assert job["status"] == "COMPLETED", job
    call = FakeModel.calls[-1]
    assert len(call.images) == 2
    assert "person from image 1 and the person from image 2" in call.prompt
    assert "holding hands" in call.prompt and "watercolor" in call.prompt and "garden" in call.prompt


def test_three_photos_with_a_pet(client):
    request = {
        "type": "composition",
        "style": "pastel",
        "pose": "couple_pet",
        "subjects": ["person_1", "person_2", "pet"],
    }
    job = wait(client, post(client, request, [photo(i) for i in range(3)]).json()["id"])
    assert job["status"] == "COMPLETED"
    assert "the pet from image 3" in FakeModel.calls[-1].prompt


@pytest.mark.parametrize("change", [{"subjects": ["person_1", "child"]}, {"adults_confirmed": False}])
def test_romantic_scenes_are_adults_only(client, change):
    r = post(client, {**COUPLE, **change}, [photo(1), photo(2)])
    assert r.status_code == 403 and r.json()["error"]["code"] == "moderation_rejected"
    assert not FakeModel.calls


@pytest.mark.parametrize(
    ("change", "photos"),
    [
        ({"style": "nope"}, 1),
        ({"background": "nope"}, 1),
        ({}, 2),
        ({"prompt": "free text"}, 1),
        ({"type": "composition", "pose": "nope", "subjects": ["person_1", "person_2"]}, 2),
        ({"type": "composition", "pose": "person_dog", "subjects": ["person_1", "person_2"]}, 2),
        ({"type": "composition", "pose": "couple_pet", "subjects": ["person_1", "pet"]}, 2),
        ({"type": "composition", "pose": "full_family", "subjects": ["person_1", "child"]}, 3),
        ({"pose": "holding_hands"}, 1),
        ({"model": "nope"}, 1),
    ],
)
def test_bad_requests(client, change, photos):
    r = post(client, {"style": "classic_oil", **change}, [photo(i) for i in range(photos)])
    if change.get("model"):  # Model choice is checked by the worker.
        assert wait(client, r.json()["id"])["error_code"] == "invalid_request"
    else:
        assert r.status_code == 422, r.text


def test_keys_are_required_and_isolate_jobs(client):
    job_id = post(client, {"style": "charcoal"}).json()["id"]
    wait(client, job_id)
    for auth, code in (("", 401), ("Bearer wrong", 401), ("Bearer beta", 404)):
        for path in ("", "/result"):
            assert client.get(f"/v1/generations/{job_id}{path}", headers={"Authorization": auth}).status_code == code
    assert client.delete(f"/v1/generations/{job_id}", headers={"Authorization": "Bearer beta"}).status_code == 404


def test_idempotency(client):
    first = post(client, {"style": "charcoal"}, **{"Idempotency-Key": "k1"})
    again = post(client, {"style": "charcoal"}, **{"Idempotency-Key": "k1"})
    assert (first.status_code, again.status_code) == (202, 200)
    assert first.json()["id"] == again.json()["id"]
    assert post(client, {"style": "pastel"}, **{"Idempotency-Key": "k1"}).status_code == 409
    other = post(client, {"style": "charcoal"}, **{"Idempotency-Key": "k1", "Authorization": "Bearer beta"})
    assert other.status_code == 202 and other.json()["id"] != first.json()["id"]


def test_parallel_duplicates_make_one_job(client):
    ids = []
    threads = [
        threading.Thread(
            target=lambda: ids.append(post(client, {"style": "charcoal"}, **{"Idempotency-Key": "same"}).json()["id"])
        )
        for _ in range(8)
    ]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(ids) == 8 and len(set(ids)) == 1


def test_cancel_stops_the_model(client):
    started, release = threading.Event(), threading.Event()

    def slow(request):
        started.set()
        release.wait(5)
        request.on_step(1, 4)  # Raises, because the job was cancelled meanwhile.
        raise AssertionError("kept painting after cancel")

    FakeModel.behaviour = slow
    job_id = post(client, {"style": "charcoal"}).json()["id"]
    assert started.wait(5)
    assert client.post(f"/v1/generations/{job_id}/cancel").json()["status"] == "CANCELLED"
    release.set()
    FakeModel.behaviour = None
    after = wait(client, post(client, {"style": "pastel"}).json()["id"])
    assert after["status"] == "COMPLETED"
    assert client.get(f"/v1/generations/{job_id}").json()["status"] == "CANCELLED"
    assert client.get(f"/v1/generations/{job_id}/result").status_code == 409


def test_delete_removes_files(client):
    job_id = post(client, {"style": "charcoal"}).json()["id"]
    wait(client, job_id)
    folder = client.app.state.agent.store.folder(job_id)
    assert (folder / "input_0").exists() and (folder / "result.png").exists()
    assert client.delete(f"/v1/generations/{job_id}").status_code == 204
    assert not folder.exists()
    assert client.get(f"/v1/generations/{job_id}").status_code == 404


def test_validate_reports_each_photo(client):
    files = [("photos", ("a", photo(), "image/jpeg")), ("photos", ("b", b"not a photo", "image/jpeg"))]
    good, bad = client.post("/v1/validate", files=files).json()
    assert good["ok"] and not bad["ok"] and bad["issues"][0]["code"] == "unsupported_file"


def test_size_limits(make_agent):
    with TestClient(create_app(agent=make_agent(max_upload_mb=1))) as c:
        assert post(c, {"style": "charcoal"}, [b"x" * 1_100_000]).status_code == 413
        assert post(c, {"style": "charcoal"}, [b"x" * 9_000_000]).status_code == 413
        chunks = c.post("/v1/generations", content=iter([b"x"]), headers={"Content-Type": "multipart/form-data"})
        assert chunks.status_code == 411


def test_rate_limit(make_agent):
    with TestClient(create_app(agent=make_agent(rate_limit_per_minute=2))) as c:
        codes = [post(c, {"style": "charcoal"}).status_code for _ in range(3)]
    assert codes == [202, 202, 429]


def test_library_endpoints(client):
    assert len(client.get("/v1/styles").json()["styles"]) == 10
    poses = client.get("/v1/poses").json()["poses"]
    assert {p["category"] for p in poses} == {"romantic", "wedding", "family", "friends", "pets"}
    assert len(client.get("/v1/backgrounds").json()["backgrounds"]) == 11
    models = client.get("/v1/models").json()["models"]
    assert all(m["license"] and m["license_url"] for m in models)
    assert client.get("/openapi.json").json()["info"]["title"] == "OpenArt Agent"
