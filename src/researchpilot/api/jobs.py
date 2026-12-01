import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class IngestionJobManager:
    """Thread-safe background job tracker for multi-PDF ingestion."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}

    def create_job(self, filenames: list[str]) -> dict[str, Any]:
        job_id = str(uuid.uuid4())
        now = _utc_now()
        record: dict[str, Any] = {
            "job_id": job_id,
            "status": "queued",
            "total_files": len(filenames),
            "completed_files": 0,
            "current_file": None,
            "filenames": filenames,
            "ingested_papers": [],
            "skipped_duplicates": [],
            "total_chunks": 0,
            "error": None,
            "created_at": now,
            "updated_at": now,
        }
        with self._lock:
            self._jobs[job_id] = record
        return dict(record)

    def start_job(
        self,
        job_id: str,
        saved_paths: list[Path],
        worker_fn,
    ) -> dict[str, Any]:
        def _run() -> None:
            with self._lock:
                if job_id not in self._jobs:
                    return
                self._jobs[job_id]["status"] = "running"
                self._jobs[job_id]["updated_at"] = _utc_now()

            try:
                result = worker_fn(job_id, saved_paths, self._update_progress)
                with self._lock:
                    if job_id in self._jobs:
                        self._jobs[job_id].update(
                            {
                                "status": "completed",
                                "current_file": None,
                                "completed_files": len(saved_paths),
                                "ingested_papers": result.get("ingested_papers", []),
                                "skipped_duplicates": result.get("skipped_duplicates", []),
                                "total_chunks": result.get("total_chunks", 0),
                                "updated_at": _utc_now(),
                            }
                        )
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    if job_id in self._jobs:
                        self._jobs[job_id].update(
                            {
                                "status": "failed",
                                "current_file": None,
                                "error": str(exc),
                                "updated_at": _utc_now(),
                            }
                        )

        thread = threading.Thread(target=_run, daemon=True, name=f"ingest-{job_id[:8]}")
        thread.start()
        return self.get_job(job_id) or {}

    def _update_progress(
        self,
        job_id: str,
        completed_files: int,
        current_file: str | None = None,
    ) -> None:
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id]["completed_files"] = completed_files
                self._jobs[job_id]["current_file"] = current_file
                self._jobs[job_id]["updated_at"] = _utc_now()

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return dict(job) if job else None