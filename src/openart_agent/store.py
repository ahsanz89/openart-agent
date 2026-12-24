"""Job records in SQLite and photos on disk. One folder per job, so deletion is complete and simple."""

import shutil
import sqlite3
import threading
from datetime import timedelta
from pathlib import Path

from .schemas import TERMINAL, Job, JobStatus, now


class Store:
    def __init__(self, root: Path):
        self.root = root
        (root / "jobs").mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(root / "jobs.db", check_same_thread=False)
        self._db.execute(
            "create table if not exists jobs (id text primary key, owner text not null, idem text,"
            " status text not null, created text not null, body text not null)"
        )
        self._db.execute("create unique index if not exists jobs_idem on jobs(owner, idem) where idem is not null")
        self._db.commit()

    def folder(self, job_id: str) -> Path:
        return self.root / "jobs" / job_id

    def insert(self, job: Job, photos: list[bytes]) -> tuple[Job, bool]:
        """Add a job, or return the earlier one with the same owner and idempotency key."""
        with self._lock:
            if job.idempotency_key and (old := self.by_key(job.owner, job.idempotency_key)):
                return old, False
            folder = self.folder(job.id)
            folder.mkdir()
            for i, data in enumerate(photos):
                (folder / f"input_{i}").write_bytes(data)
            self._db.execute(
                "insert into jobs values (?,?,?,?,?,?)",
                (job.id, job.owner, job.idempotency_key, job.status, job.created_at.isoformat(), job.model_dump_json()),
            )
            self._db.commit()
            return job, True

    def by_key(self, owner: str, key: str) -> Job | None:
        return self._one("select body from jobs where owner=? and idem=?", (owner, key))

    def get(self, job_id: str) -> Job | None:
        return self._one("select body from jobs where id=?", (job_id,))

    def _one(self, sql, args) -> Job | None:
        with self._lock:
            row = self._db.execute(sql, args).fetchone()
        return Job.model_validate_json(row[0]) if row else None

    def update(self, job_id: str, **changes) -> Job | None:
        """Finished jobs never change again, so a late worker can't overwrite a cancellation."""
        with self._lock:
            job = self.get(job_id)
            if job is None or job.status in TERMINAL:
                return job
            job = job.model_copy(update=changes)
            self._db.execute("update jobs set status=?, body=? where id=?", (job.status, job.model_dump_json(), job_id))
            self._db.commit()
            return job

    def unfinished(self) -> list[Job]:
        marks = ",".join("?" * len(TERMINAL))
        with self._lock:
            rows = self._db.execute(
                f"select body from jobs where status not in ({marks}) order by created",  # noqa: S608
                [str(s) for s in TERMINAL],
            ).fetchall()
        return [Job.model_validate_json(r[0]) for r in rows]

    def photos(self, job_id: str) -> list[bytes]:
        folder = self.folder(job_id)
        paths = sorted(folder.glob("input_*"), key=lambda p: int(p.name.split("_")[1]))
        return [p.read_bytes() for p in paths]

    def result_path(self, job_id: str) -> Path:
        return self.folder(job_id) / "result.png"

    def delete(self, job_id: str) -> None:
        with self._lock:
            self._db.execute("delete from jobs where id=?", (job_id,))
            self._db.commit()
            shutil.rmtree(self.folder(job_id), ignore_errors=True)

    def purge(self, hours: int) -> int:
        if hours <= 0:
            return 0
        cutoff = (now() - timedelta(hours=hours)).isoformat()
        with self._lock:
            rows = self._db.execute("select id, status from jobs where created < ?", (cutoff,)).fetchall()
        old = [r[0] for r in rows if JobStatus(r[1]) in TERMINAL]
        for job_id in old:
            self.delete(job_id)
        return len(old)

    def close(self) -> None:
        with self._lock:
            self._db.close()
