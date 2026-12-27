import io
import json
import sys
import time

import httpx
import pytest
from conftest import FakeModel, NoFaces, photo
from PIL import Image

from openart_agent import imaging, prompts
from openart_agent.config import Settings
from openart_agent.errors import GenerationFailed, ModelUnavailable, ModerationRejected
from openart_agent.library import Library, ModelSpec
from openart_agent.moderation import SafetyChecker
from openart_agent.providers import Health, ProviderRequest
from openart_agent.providers.comfyui import ComfyUIProvider, fill
from openart_agent.quality import QualityChecker
from openart_agent.schemas import GenerationRequest, JobStatus


def run(agent, photos=None, **request):
    job, _ = agent.submit(
        GenerationRequest(**{"style": "classic_oil", "resolution": "draft", **request}), photos or [photo()]
    )
    agent.run(job.id)
    return agent.store.get(job.id)


def test_retry_after_a_failure_uses_a_new_seed(make_agent):
    def flaky(request):
        if len(FakeModel.calls) == 1:
            raise GenerationFailed("first try")
        return Image.effect_noise((request.width, request.height), 90).convert("RGB")

    FakeModel.behaviour = flaky
    job = run(make_agent(), seed=5)
    assert job.status is JobStatus.COMPLETED and job.attempts == 2 and job.seed == 6


def test_blank_output_is_never_returned(make_agent):
    FakeModel.behaviour = lambda r: Image.new("RGB", (r.width, r.height), "gray")
    job = run(make_agent())
    assert job.status is JobStatus.FAILED and job.error_code == "quality_check_failed"
    assert not make_agent().store.result_path(job.id).exists()


def test_returning_the_photo_unchanged_fails(make_agent):
    FakeModel.behaviour = lambda r: r.images[0].copy()
    assert run(make_agent()).error_code == "quality_check_failed"


def test_missing_person_retries_then_says_so(make_agent):
    agent = make_agent()
    agent.quality = NoFaces()
    agent.quality.face_count = lambda img: 1
    couple = dict(type="composition", pose="side_hug", subjects=["person_1", "person_2"], adults_confirmed=True)
    job = run(agent, [photo(1), photo(2)], **couple)
    assert job.status is JobStatus.COMPLETED and job.attempts == 2
    assert any("missing" in w for w in job.warnings)


def test_unexpected_crash_gives_a_safe_message(make_agent):
    def crash(request):
        raise RuntimeError("/secret/path")

    FakeModel.behaviour = crash
    agent = make_agent()
    job, _ = agent.submit(GenerationRequest(style="charcoal"), [photo()])
    agent._queue.put(None)
    agent._work()
    job = agent.store.get(job.id)
    assert job.status is JobStatus.FAILED and "secret" not in job.error_message


def test_interrupted_jobs_resume_after_restart(make_agent):
    agent = make_agent()
    job, _ = agent.submit(GenerationRequest(style="charcoal"), [photo()])
    agent.store.update(job.id, status=JobStatus.GENERATING)
    agent.store.close()
    again = make_agent()
    again.start()
    for _ in range(500):
        if again.store.get(job.id).status is JobStatus.COMPLETED:
            break
        time.sleep(0.02)
    again.stop()
    assert again.store.get(job.id).status is JobStatus.COMPLETED


def test_purge_removes_only_old_finished_jobs(make_agent):
    agent = make_agent()
    done = run(agent)
    waiting, _ = agent.submit(GenerationRequest(style="charcoal"), [photo(3)])
    old = "2000-01-01T00:00:00+00:00"
    agent.store._db.execute("update jobs set created=?", (old,))
    assert agent.store.purge(24) == 1
    assert agent.store.get(done.id) is None and agent.store.get(waiting.id)


def test_auto_never_uses_the_non_ai_renderer(make_agent):
    agent = make_agent()
    FakeModel.health = lambda self: Health(False, "off")
    try:
        with pytest.raises(ModelUnavailable, match="No AI model"):
            agent.registry.select(None, 1, False)
        assert agent.registry.select("classical-preview", 1, False).spec.id == "classical-preview"
    finally:
        FakeModel.health = lambda self: Health(True, "fake")


@pytest.mark.parametrize("style", list(Library().styles))
def test_every_style_renders_in_the_preview_renderer(make_agent, style):
    source = photo()
    job = run(make_agent(), [source], style=style, model="classical-preview", seed=1)
    assert job.status is JobStatus.COMPLETED, job.error_message


def test_required_safety_fails_closed(monkeypatch):
    monkeypatch.setitem(sys.modules, "transformers", None)
    with pytest.raises(ModelUnavailable):
        SafetyChecker("required").check_images([Image.new("RGB", (8, 8))], False)
    SafetyChecker("auto").check_images([Image.new("RGB", (8, 8))], False)


def test_safety_rejects_children_in_romantic_scenes_and_nudity():
    def checker(nsfw, child):
        c = SafetyChecker("required")
        ages = [child, 0, 1 - child, 0]
        c.__dict__["_pipes"] = (
            lambda i: [{"label": "nsfw", "score": nsfw}],
            lambda i, candidate_labels: [{"label": k, "score": s} for k, s in zip(candidate_labels, ages, strict=True)],
        )
        return c

    img = [Image.new("RGB", (8, 8))]
    checker(0.1, 0.1).check_images(img, True)
    checker(0.1, 0.9).check_images(img, False)
    with pytest.raises(ModerationRejected):
        checker(0.1, 0.9).check_images(img, True)
    with pytest.raises(ModerationRejected):
        checker(0.9, 0.0).check_images(img, False)


def test_decode_uprights_and_strips_metadata():
    exif = Image.Exif()
    exif[0x0112] = 6
    exif[0x010F] = "Camera maker"
    img, report = imaging.decode(photo(exif=exif))
    assert img.size == (480, 640) and report.ok and not img.info and not img.getexif()


@pytest.mark.parametrize(
    ("data", "code"),
    [
        (b"", "unsupported_file"),
        (b"GIF89a" + b"0" * 50, "unsupported_file"),
        (photo()[:4000], "unreadable"),
        (photo(size=(250, 400)), "too_small"),
        (b"x" * 16_000_000, "file_too_large"),
    ],
)
def test_decode_errors(data, code):
    img, report = imaging.decode(data)
    assert img is None and report.issues[0].code == code


def test_photo_advice_never_blocks():
    buf = io.BytesIO()
    Image.new("RGB", (600, 600), (10, 10, 10)).save(buf, "PNG")
    img, report = imaging.decode(buf.getvalue())
    assert img and report.ok and {i.code for i in report.issues} == {"low_contrast", "too_dark"}


def test_output_sizes_suit_the_models():
    for size in [(4000, 500), (500, 4000), (777, 555), (300, 300)]:
        w, h = imaging.output_size([Image.new("RGB", size)], "auto", "standard", False)
        assert w % 16 == h % 16 == 0 and min(w, h) >= 256 and w * h < 1.1 * 1024**2


def test_templates_are_consistent():
    lib = Library()
    assert len(lib.poses) == 28
    for pose in lib.poses.values():
        assert pose.min_subjects <= pose.max_subjects <= 3
        assert set(pose.required_labels) <= set(pose.allowed_labels)
        assert pose.adults_only == (pose.category in {"romantic", "wedding"})
        subjects = [*pose.required_labels, *[s for s in pose.allowed_labels if s not in pose.required_labels]]
        assert pose.prompt in prompts.composition(
            lib.styles["classic_oil"], pose, lib.backgrounds["auto"], subjects[: pose.min_subjects]
        )


def test_user_templates_override_and_extend(tmp_path):
    (tmp_path / "styles.yaml").write_text(
        "styles: [{id: watercolor, name: Mine, prompt: p}, {id: gouache, name: Gouache, prompt: gouache}]"
    )
    lib = Library(tmp_path)
    assert lib.styles["watercolor"].name == "Mine" and "gouache" in lib.styles and len(lib.styles) == 11


def test_comfyui_provider(tmp_path):
    workflow = tmp_path / "w.json"
    workflow.write_text(
        json.dumps({"1": {"inputs": {"image": "{{image_1}}", "seed": "{{seed}}", "text": "A {{prompt}}"}}})
    )
    seen, polls = {}, []

    def server(req: httpx.Request):
        path = req.url.path
        if path == "/upload/image":
            return httpx.Response(200, json={"name": "up.png"})
        if path == "/prompt":
            seen.update(json.loads(req.content)["prompt"])
            return httpx.Response(200, json={"prompt_id": "p"})
        if path == "/history/p":
            polls.append(1)
            done = {"p": {"outputs": {"9": {"images": [{"filename": "o.png", "subfolder": "", "type": "output"}]}}}}
            return httpx.Response(200, json=done if len(polls) > 1 else {})
        if path == "/view":
            buf = io.BytesIO()
            Image.new("RGB", (64, 64), "red").save(buf, "PNG")
            return httpx.Response(200, content=buf.getvalue())
        return httpx.Response(200, json={})

    spec = ModelSpec(
        id="c", provider="comfyui", workflow=str(workflow), license="x", license_url="x", commercial_use=True
    )
    provider = ComfyUIProvider(spec, Settings(comfyui_url="http://comfy"), httpx.MockTransport(server))
    provider.poll_seconds = 0
    assert provider.health().ok
    out = provider.generate(ProviderRequest("cat", [Image.new("RGB", (64, 64))], Library().styles["pastel"], 64, 64, 7))
    assert out.size == (64, 64)
    assert seen["1"]["inputs"] == {"image": "up.png", "seed": 7, "text": "A cat"}


def test_fill_keeps_types():
    assert fill({"a": ["{{n}}", "x{{n}}"]}, {"n": 3}) == {"a": [3, "x3"]}


def test_unchanged_detection():
    img = Image.effect_noise((300, 300), 80).convert("RGB")
    assert QualityChecker.unchanged(img, img) and not QualityChecker.unchanged(img, Image.new("RGB", (300, 300)))


def test_underpainting_replaces_only_a_single_photo_for_ai_models(make_agent):
    source = photo()
    run(make_agent(), [source], style="classic_oil", seed=1)
    seen = FakeModel.calls[-1]
    assert not QualityChecker.unchanged(seen.images[0], imaging.decode(source)[0])
    assert seen.images[0].size == (seen.width, seen.height)
    run(make_agent(), [source], style="pencil_sketch", seed=1)
    assert QualityChecker.unchanged(FakeModel.calls[-1].images[0], imaging.decode(source)[0])
    couple = dict(type="composition", pose="side_hug", subjects=["person_1", "person_2"], adults_confirmed=True)
    run(make_agent(), [source, photo(2)], style="classic_oil", **couple)
    assert QualityChecker.unchanged(FakeModel.calls[-1].images[0], imaging.decode(source)[0])


def test_a_recognized_pet_is_named_in_the_instruction(make_agent):
    agent = make_agent()
    trio = dict(type="composition", pose="couple_pet", subjects=["person_1", "person_2", "pet"])
    run(agent, [photo(1), photo(2), photo(3)], **trio)
    assert "the pet from image 3" in FakeModel.calls[-1].prompt
    agent.safety.animal = lambda image: "cat"
    run(agent, [photo(1), photo(2), photo(3)], **trio)
    prompt = FakeModel.calls[-1].prompt
    assert "the cat from image 3" in prompt and "with the cat between them" in prompt and "pet" not in prompt


def test_an_uncertain_animal_stays_a_pet():
    checker = SafetyChecker("auto")
    for score, expected in ((0.9, "cat"), (0.4, None)):
        checker.__dict__["_pipes"] = (
            None,
            lambda i, candidate_labels, s=score: [{"label": "a photo of a cat", "score": s}],
        )
        assert checker.animal(Image.new("RGB", (8, 8))) == expected


def test_a_failed_download_is_reported_without_internal_details(monkeypatch):
    torch = pytest.importorskip("torch")
    from openart_agent.providers.diffusers import DiffusersProvider

    provider = DiffusersProvider(Library().models["flux2-klein-4b"], Settings(device="cpu"))
    monkeypatch.setattr(provider, "_load", lambda: (_ for _ in ()).throw(RuntimeError("/models: disk full")))
    monkeypatch.setattr(provider.settings, "offload", "none")
    with pytest.raises(ModelUnavailable) as error, torch.inference_mode():
        provider.generate(ProviderRequest("", [], Library().styles["pastel"], 64, 64, 1))
    assert "disk" not in error.value.message


def test_download_refuses_unknown_models(capsys, monkeypatch, tmp_path):
    from openart_agent.cli import main

    monkeypatch.setenv("OPENART_DATA_DIR", str(tmp_path))
    assert main(["download", "nope"]) == 2 and main(["download", "classical-preview"]) == 2
