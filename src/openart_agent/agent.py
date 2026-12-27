"""The agent: validates a request, picks a model, runs it, checks the result and retries when it helps."""

import hashlib
import logging
import queue
import random
import threading
import time
import uuid

from PIL.PngImagePlugin import PngInfo

from . import imaging, prompts
from .config import Settings
from .errors import AgentError, Cancelled, GenerationFailed, InvalidRequest, ModerationRejected
from .library import Library
from .moderation import SafetyChecker, check_request
from .providers import ProviderRequest, Registry
from .providers.classical import underpaint
from .quality import QualityChecker
from .schemas import TERMINAL, GenerationRequest, GenerationType, Job, JobStatus, SubjectLabel, now
from .store import Store

log = logging.getLogger(__name__)


class QueueFull(AgentError):
    code = "queue_full"


class Agent:
    def __init__(self, settings: Settings | None = None, registry=None, safety=None, quality=None):
        self.settings = settings or Settings()
        self.library = Library(self.settings.templates_dir)
        self.registry = registry or Registry(self.library, self.settings)
        self.safety = safety or SafetyChecker(self.settings.safety)
        self.quality = quality or QualityChecker()
        self.store = Store(self.settings.data_dir)
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._model_lock = threading.Lock()
        self._threads: list[threading.Thread] = []
        self._stop = threading.Event()

    # Lifecycle

    def start(self) -> None:
        for job in self.store.unfinished():  # Work interrupted by a restart runs again.
            self.store.update(job.id, status=JobStatus.QUEUED, step=None)
            self._queue.put(job.id)
        for i in range(self.settings.workers):
            self._spawn(self._work, f"worker-{i}")
        self._spawn(self._purge_loop, "purge")

    def _spawn(self, target, name):
        thread = threading.Thread(target=target, name=name, daemon=True)
        thread.start()
        self._threads.append(thread)

    def stop(self) -> None:
        self._stop.set()
        for _ in range(self.settings.workers):
            self._queue.put(None)
        for thread in self._threads:
            thread.join(timeout=10)

    def _purge_loop(self) -> None:
        while not self._stop.wait(600):
            self.store.purge(self.settings.retention_hours)

    def _work(self) -> None:
        while (job_id := self._queue.get()) is not None:
            if self._stop.is_set():
                return
            try:
                self.run(job_id)
            except Exception:
                log.exception("Job %s crashed", job_id)
                self._finish(job_id, JobStatus.FAILED, "internal_error", "Something went wrong while painting.")

    # Requests

    def check(self, request: GenerationRequest, photo_count: int) -> None:
        """Fast checks that don't need the photos' contents."""
        lib = self.library
        if request.style not in lib.styles:
            raise InvalidRequest(f"Unknown style '{request.style}'.")
        if request.background not in lib.backgrounds:
            raise InvalidRequest(f"Unknown background '{request.background}'.")
        pose = None
        if request.type is GenerationType.SINGLE:
            if photo_count != 1:
                raise InvalidRequest("A single painting needs exactly one photo.")
        else:
            pose = lib.poses.get(request.pose)
            if pose is None:
                raise InvalidRequest(f"Unknown pose '{request.pose}'.")
            if photo_count != len(request.subjects):
                raise InvalidRequest("Send one photo for each labelled subject.")
        check_request(request, pose)
        if pose:
            if not pose.min_subjects <= photo_count <= pose.max_subjects:
                raise InvalidRequest(f"'{pose.name}' needs {pose.min_subjects} to {pose.max_subjects} photos.")
            if set(request.subjects) - set(pose.allowed_labels):
                raise InvalidRequest(f"'{pose.name}' can't use one of these subject labels.")
            if set(pose.required_labels) - set(request.subjects):
                raise InvalidRequest(f"'{pose.name}' needs a {pose.required_labels[0].value} photo.")

    def submit(
        self, request: GenerationRequest, photos: list[bytes], owner: str = "", key: str | None = None
    ) -> tuple[Job, bool]:
        """Queue a job. The same key and content returns the first job; different content is refused."""
        digest = hashlib.sha256(request.model_dump_json().encode())
        for photo in photos:
            digest.update(hashlib.sha256(photo).digest())
        fingerprint = digest.hexdigest()
        if key and (old := self.store.by_key(owner, key)):
            return self._same(old, fingerprint), False
        self.check(request, len(photos))
        if self._queue.qsize() >= self.settings.max_queue:
            raise QueueFull("The studio is busy. Try again in a few minutes.")
        job = Job(id=uuid.uuid4().hex, request=request, owner=owner, idempotency_key=key, request_hash=fingerprint)
        job, created = self.store.insert(job, photos)
        if created:
            self._queue.put(job.id)
        return self._same(job, fingerprint), created

    @staticmethod
    def _same(job: Job, fingerprint: str) -> Job:
        if job.request_hash != fingerprint:
            raise InvalidRequest(
                "This idempotency key was already used for a different request.", "idempotency_conflict"
            )
        return job

    def cancel(self, job_id: str) -> Job | None:
        return self.store.update(job_id, status=JobStatus.CANCELLED, completed_at=now())

    # Workflow

    def _finish(self, job_id, status, code=None, message=None, **extra) -> None:
        self.store.update(job_id, status=status, error_code=code, error_message=message, completed_at=now(), **extra)

    def _advance(self, job_id: str, **changes) -> Job:
        job = self.store.update(job_id, **changes)
        if job is None or job.status is JobStatus.CANCELLED:
            raise Cancelled("The job was cancelled.")
        return job

    def run(self, job_id: str) -> None:
        job = self.store.get(job_id)
        if job is None or job.status in TERMINAL:
            return
        try:
            self._paint(job)
        except Cancelled:
            log.info("Job %s was cancelled", job_id)
        except ModerationRejected as exc:
            self._finish(job_id, JobStatus.REJECTED_BY_MODERATION, exc.code, exc.message)
        except AgentError as exc:
            self._finish(job_id, JobStatus.FAILED, exc.code, exc.message)

    def _paint(self, job: Job) -> None:
        request, lib = job.request, self.library
        composition = request.type is GenerationType.COMPOSITION
        self._advance(job.id, status=JobStatus.VALIDATING, started_at=now())
        images, notes = [], []
        photos = self.store.photos(job.id)
        for i, data in enumerate(photos):
            image, report = imaging.decode(data, i, self.settings.max_upload_mb * 1_000_000)
            prefix = f"Photo {i + 1}: " if len(photos) > 1 else ""
            if image is None:
                raise InvalidRequest(prefix + report.issues[0].message, report.issues[0].code)
            notes += [prefix + issue.message for issue in report.issues]
            images.append(image)
        pose = lib.poses[request.pose] if composition else None
        adults_only = bool(pose and (pose.adults_only or pose.category in {"romantic", "wedding"}))
        self.safety.check_images(images, adults_only)

        self._advance(job.id, status=JobStatus.PREPARING_IMAGES, warnings=notes)
        provider = self.registry.select(request.model, len(images), composition)
        style, background = lib.styles[request.style], lib.backgrounds[request.background]
        if composition:
            pets = {i: images[i] for i, label in enumerate(request.subjects) if label is SubjectLabel.PET}
            animals = {i: kind for i, image in pets.items() if (kind := self.safety.animal(image))}
            prompt = prompts.composition(style, pose, background, request.subjects, animals)
        else:
            prompt = prompts.single(style, background)
        width, height = imaging.output_size(images, request.aspect, request.resolution, composition)
        seed = request.seed if request.seed is not None else random.randrange(2**32)

        references = images
        if style.underpainting and not composition and provider.spec.provider != "classical":
            references = [underpaint(images[0], style, width, height, seed)]

        def on_step(step: int, total: int) -> None:
            self._advance(job.id, step=step or None, total_steps=total or None)

        fallback = None
        started = time.monotonic()
        for attempt in range(self.settings.max_retries + 1):
            attempt_seed = (seed + attempt) % 2**32
            self._advance(
                job.id,
                status=JobStatus.GENERATING,
                attempts=attempt + 1,
                seed=attempt_seed,
                step=None,
                total_steps=None,
                model_id=provider.spec.id,
                model_revision=provider.spec.revision,
            )
            last = attempt == self.settings.max_retries
            try:
                with self._model_lock:  # One job on the GPU at a time.
                    self.registry.unload_others(provider.spec.id)
                    output = provider.generate(
                        ProviderRequest(prompt, references, style, width, height, attempt_seed, on_step)
                    )
            except AgentError as exc:
                if exc.retryable and not last:
                    continue
                if fallback is None:
                    raise
                break
            self._advance(job.id, status=JobStatus.QUALITY_CHECK)
            self.safety.check_images([output], False)
            problems = self.quality.problems(output, images, composition)
            if not problems and references is not images and self.quality.unchanged(output, references[0]):
                problems = [("unchanged_output", "The model returned its underpainting.")]
            if not problems:
                fallback = (output, [], attempt_seed)
                break
            code, message = problems[0]
            if code not in {"blank_output", "unchanged_output"}:
                fallback = fallback or (output, [message], attempt_seed)  # Usable, so keep it with a clear note.
        if fallback is None:
            raise GenerationFailed("The painting didn't pass the quality check.", "quality_check_failed")
        output, extra, used_seed = fallback
        self._save(job, output, provider)
        self._finish(
            job.id,
            JobStatus.COMPLETED,
            warnings=notes + extra,
            seed=used_seed,
            generation_seconds=round(time.monotonic() - started, 2),
        )

    def _save(self, job: Job, image, provider) -> None:
        info = PngInfo()  # Mark the file as machine-made for anyone who inspects it.
        info.add_text("Software", "OpenArt Agent")
        info.add_text(
            "DigitalSourceType",
            "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"
            if provider.spec.provider != "classical"
            else "http://cv.iptc.org/newscodes/digitalsourcetype/algorithmicallyEnhanced",
        )
        path = self.store.result_path(job.id)
        temp = path.with_suffix(".tmp")
        try:
            image.save(temp, "PNG", pnginfo=info)
            temp.replace(path)
        except FileNotFoundError as exc:  # The job was deleted while it ran.
            raise Cancelled("The job was deleted.") from exc
