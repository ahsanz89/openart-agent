import io
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from openart_agent.agent import Agent
from openart_agent.api import create_app
from openart_agent.config import Settings
from openart_agent.library import Library
from openart_agent.providers import Health, Registry
from openart_agent.providers.classical import ClassicalProvider
from openart_agent.schemas import TERMINAL


def photo(seed=0, size=(640, 480), fmt="JPEG", **save) -> bytes:
    rng = np.random.default_rng(seed)
    img = Image.fromarray(rng.integers(60, 200, (*size[::-1], 3), np.uint8).astype(np.uint8))
    ImageDraw.Draw(img).ellipse([100, 80, size[0] - 100, size[1] - 80], fill=(200, 60 + seed * 40, 40))
    buf = io.BytesIO()
    img.save(buf, fmt, **save)
    return buf.getvalue()


class FakeModel:
    """Stands in for a generative model. Records what it was asked and draws a plain test pattern."""

    behaviour = None
    calls: list = []

    def __init__(self, spec, settings):
        self.spec = spec

    def health(self):
        return Health(True, "fake")

    def generate(self, request):
        FakeModel.calls.append(request)
        for step in range(1, 5):
            request.on_step(step, 4)
        if FakeModel.behaviour:
            return FakeModel.behaviour(request)
        rng = np.random.default_rng(request.seed)
        return Image.fromarray(rng.integers(0, 255, (request.height, request.width, 3), np.uint8))

    def unload(self):
        pass


class NoFaces:
    """Quality checker with face counting off, so tests need no downloads."""

    def __new__(cls):
        from openart_agent.quality import QualityChecker

        checker = QualityChecker()
        checker.__dict__["_model_path"] = None
        return checker


@pytest.fixture(autouse=True)
def reset_fake():
    FakeModel.behaviour, FakeModel.calls = None, []


@pytest.fixture
def make_agent(tmp_path):
    def build(**overrides):
        settings = Settings(
            _env_file=None, data_dir=tmp_path / "data", safety="off", **{"rate_limit_per_minute": 1000, **overrides}
        )
        registry = Registry(
            Library(), settings, {"diffusers": FakeModel, "comfyui": FakeModel, "classical": ClassicalProvider}
        )
        return Agent(settings, registry=registry, quality=NoFaces())

    return build


@pytest.fixture
def client(make_agent):
    with TestClient(create_app(agent=make_agent(api_keys="alpha,beta"))) as c:
        c.headers["Authorization"] = "Bearer alpha"
        yield c


def wait(client, job_id, seconds=20):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        body = client.get(f"/v1/generations/{job_id}").json()
        if body["status"] in TERMINAL:
            return body
        time.sleep(0.02)
    raise AssertionError(f"Job did not finish: {body}")
