import hashlib
import secrets
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import ValidationError

from . import __version__, imaging
from .agent import Agent, QueueFull
from .config import Settings
from .errors import AgentError, ModerationRejected
from .schemas import GenerationRequest, ImageReport, Job, JobStatus, JobView

MAX_PHOTOS = 8


class RateLimiter:
    def __init__(self, per_minute: int):
        self.limit, self._hits, self._lock = per_minute, defaultdict(deque), threading.Lock()

    def allow(self, who: str) -> bool:
        current = time.monotonic()
        with self._lock:
            if len(self._hits) > 10_000:
                self._hits = defaultdict(deque, {k: v for k, v in self._hits.items() if v and v[-1] > current - 60})
            hits = self._hits[who]
            while hits and hits[0] <= current - 60:
                hits.popleft()
            if len(hits) >= self.limit:
                return False
            hits.append(current)
            return True


def create_app(settings: Settings | None = None, agent: Agent | None = None) -> FastAPI:
    settings = settings or (agent.settings if agent else Settings())
    agent = agent or Agent(settings)
    limiter = RateLimiter(settings.rate_limit_per_minute)

    @asynccontextmanager
    async def lifespan(app):
        agent.start()
        yield
        agent.stop()

    app = FastAPI(
        title="OpenArt Agent",
        version=__version__,
        lifespan=lifespan,
        description="Turn photos into paintings and combine separate photos into one composition.",
        license_info={"name": "Apache-2.0", "identifier": "Apache-2.0"},
    )
    app.state.agent = agent

    @app.middleware("http")
    async def limit_body(request: Request, call_next):
        """Refuse oversized bodies while they stream in, before they are written anywhere."""
        limit = settings.max_upload_mb * 1_000_000 * MAX_PHOTOS + 100_000
        length = request.headers.get("content-length")
        too_large = JSONResponse({"error": {"code": "body_too_large", "message": "The upload is too large."}}, 413)
        if request.method == "POST":
            if length is None or not length.isdigit():
                return JSONResponse(
                    {"error": {"code": "length_required", "message": "Send a Content-Length header."}}, 411
                )
            if int(length) > limit:
                return too_large
        return await call_next(request)

    @app.exception_handler(AgentError)
    async def on_agent_error(_, exc: AgentError):
        status = 429 if isinstance(exc, QueueFull) else 403 if isinstance(exc, ModerationRejected) else 422
        if exc.code == "idempotency_conflict":
            status = 409
        return JSONResponse({"error": {"code": exc.code, "message": exc.message}}, status)

    def caller(
        request: Request,
        authorization: Annotated[str | None, Header()] = None,
        x_api_key: Annotated[str | None, Header()] = None,
    ) -> str:
        """Return an opaque owner id. Jobs are visible only to the key that made them."""
        keys = settings.api_key_set
        who = "local"
        if keys:
            given = x_api_key or (authorization or "").removeprefix("Bearer ").strip()
            matches = [k for k in keys if secrets.compare_digest(k.encode(), given.encode())]
            if not matches:
                raise HTTPException(401, "A valid API key is required.", {"WWW-Authenticate": "Bearer"})
            who = hashlib.sha256(matches[0].encode()).hexdigest()[:24]
        return who

    def limited(request: Request, who: Annotated[str, Depends(caller)]) -> str:
        if not limiter.allow(who if settings.api_key_set else request.client.host):
            raise HTTPException(429, "Too many requests. Try again in a minute.", {"Retry-After": "60"})
        return who

    Caller, Limited = Annotated[str, Depends(caller)], Annotated[str, Depends(limited)]

    def owned(job_id: str, who: str) -> Job:
        job = agent.store.get(job_id)
        if job is None or job.owner != who:
            raise HTTPException(404, "Job not found.")
        return job

    async def read(photos: list[UploadFile]) -> list[bytes]:
        if not 1 <= len(photos) <= MAX_PHOTOS:
            raise HTTPException(422, f"Send 1 to {MAX_PHOTOS} photos.")
        limit = settings.max_upload_mb * 1_000_000
        data = [await p.read(limit + 1) for p in photos]
        if any(len(d) > limit for d in data):
            raise HTTPException(413, f"Each photo must be under {settings.max_upload_mb} MB.")
        return data

    @app.get("/health", tags=["service"])
    def health():
        """Liveness only. See /v1/models for model readiness."""
        return {"status": "ok", "version": __version__}

    @app.get("/v1/models", tags=["library"])
    def models(who: Caller):
        out = []
        for spec in agent.library.models.values():
            state = agent.registry.get(spec.id).health()
            out.append({**spec.model_dump(exclude={"params", "lora"}), "available": state.ok, "detail": state.detail})
        return {"models": out}

    @app.get("/v1/styles", tags=["library"])
    def styles(who: Caller):
        items = [
            s.model_dump(include={"id", "name", "description", "recommended"}) for s in agent.library.styles.values()
        ]
        return {"version": agent.library.versions["styles"], "styles": items}

    @app.get("/v1/poses", tags=["library"])
    def poses(who: Caller):
        items = [p.model_dump(exclude={"prompt"}) for p in agent.library.poses.values()]
        return {"version": agent.library.versions["poses"], "poses": items}

    @app.get("/v1/backgrounds", tags=["library"])
    def backgrounds(who: Caller):
        items = [b.model_dump(include={"id", "name"}) for b in agent.library.backgrounds.values()]
        return {"version": agent.library.versions["backgrounds"], "backgrounds": items}

    @app.post("/v1/validate", tags=["generations"])
    async def validate(who: Limited, photos: Annotated[list[UploadFile], File()]) -> list[ImageReport]:
        """Check photos without keeping them."""
        limit = settings.max_upload_mb * 1_000_000
        return [imaging.decode(d, i, limit)[1] for i, d in enumerate(await read(photos))]

    @app.post("/v1/generations", status_code=202, tags=["generations"])
    async def create(
        response: Response,
        who: Limited,
        request: Annotated[str, Form(description="A GenerationRequest as JSON")],
        photos: Annotated[list[UploadFile], File(description="One photo per subject, in order")],
        idempotency_key: Annotated[str | None, Header(max_length=200)] = None,
    ) -> JobView:
        try:
            parsed = GenerationRequest.model_validate_json(request)
        except ValidationError as exc:
            detail = [{"field": ".".join(map(str, e["loc"])), "message": e["msg"]} for e in exc.errors()]
            raise HTTPException(422, detail) from exc
        job, created = agent.submit(parsed, await read(photos), who, idempotency_key)
        if not created:
            response.status_code = 200
        return JobView.of(job)

    @app.get("/v1/generations/{job_id}", tags=["generations"])
    def status(job_id: str, who: Caller) -> JobView:
        return JobView.of(owned(job_id, who))

    @app.get("/v1/generations/{job_id}/result", response_class=FileResponse, tags=["generations"])
    def result(job_id: str, who: Caller):
        job = owned(job_id, who)
        if job.status is not JobStatus.COMPLETED:
            raise HTTPException(409, f"This job is {job.status}.")
        return FileResponse(
            agent.store.result_path(job_id), media_type="image/png", headers={"Cache-Control": "private, no-store"}
        )

    @app.post("/v1/generations/{job_id}/cancel", tags=["generations"])
    def cancel(job_id: str, who: Caller) -> JobView:
        owned(job_id, who)
        return JobView.of(agent.cancel(job_id))

    @app.delete("/v1/generations/{job_id}", status_code=204, tags=["generations"])
    def delete(job_id: str, who: Caller):
        """Stop the job if needed, then delete its photos, painting and record."""
        owned(job_id, who)
        agent.cancel(job_id)
        agent.store.delete(job_id)

    return app
