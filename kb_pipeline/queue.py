"""Background processing queue and customer notification store for slow (>30s) requests."""

from __future__ import annotations

import json
import os
import threading
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .clock import Clock
from .config import PipelineConfig
from .models import CustomerNotification
from .monitoring import AuditLogger
from .security import SensitiveDataMasker


@dataclass
class QueuedJob:
    """Persisted background analysis job."""

    job_id: str
    customer_id: str
    query_masked: str
    upload_ids: list[str]
    attachment_specs: list[dict[str, str]]
    status: str  # "queued" | "processing" | "completed" | "failed"
    queued_at: str
    started_at: str | None = None
    completed_at: str | None = None
    result: dict[str, Any] | None = None
    error: str | None = None


class BackgroundProcessingQueue:
    """Persists slow requests (>30s) for asynchronous completion and notifies customers."""

    def __init__(
        self,
        config: PipelineConfig,
        clock: Clock,
        audit: AuditLogger,
        masker: SensitiveDataMasker | None = None,
    ) -> None:
        self.config = config
        self.clock = clock
        self.audit = audit
        self.masker = masker or SensitiveDataMasker()
        self._lock = threading.Lock()
        self.config.queue_dir.mkdir(parents=True, exist_ok=True)

    @property
    def _jobs_path(self) -> Path:
        return self.config.queue_dir / "jobs.json"

    @property
    def _notifications_path(self) -> Path:
        return self.config.queue_dir / "notifications.json"

    def _load_json(self, path: Path, default: Any) -> Any:
        if not path.exists():
            return default
        return json.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def _save_json(path: Path, data: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, path)

    def enqueue(
        self,
        *,
        customer_id: str,
        query: str,
        upload_ids: list[str],
        attachment_specs: list[dict[str, str]],
        reason: str,
    ) -> tuple[QueuedJob, CustomerNotification]:
        """Enqueue a delayed request and emit an immediate customer notification."""
        now_iso = self.clock.now().isoformat()
        job_id = f"job-{uuid.uuid4().hex[:10]}"
        masked_query = self.masker.mask(query).masked_text

        job = QueuedJob(
            job_id=job_id,
            customer_id=customer_id,
            query_masked=masked_query,
            upload_ids=list(upload_ids),
            attachment_specs=list(attachment_specs),
            status="queued",
            queued_at=now_iso,
        )
        notif = CustomerNotification(
            notification_id=f"notif-{uuid.uuid4().hex[:10]}",
            customer_id=customer_id,
            job_id=job_id,
            created_at=now_iso,
            status="queued",
            message=(
                f"Processing exceeded {self.config.sync_processing_timeout_seconds:.0f} seconds. "
                f"Your request has been moved to our background queue ({job_id}); "
                f"we will notify you once analysis is complete."
            ),
        )

        with self._lock:
            jobs = self._load_json(self._jobs_path, {})
            jobs[job_id] = asdict(job)
            self._save_json(self._jobs_path, jobs)

            notifs = self._load_json(self._notifications_path, [])
            notifs.append(asdict(notif))
            self._save_json(self._notifications_path, notifs)

        self.audit.log(
            event_type="REQUEST_MOVED_TO_BACKGROUND_QUEUE",
            actor=customer_id,
            outcome="queued",
            details={"job_id": job_id, "reason": reason, "upload_ids": upload_ids},
        )
        return job, notif

    def mark_completed(
        self,
        job_id: str,
        result_payload: dict[str, Any],
        summary_message: str,
    ) -> tuple[QueuedJob, CustomerNotification]:
        now_iso = self.clock.now().isoformat()
        masked_summary = self.masker.mask(summary_message).masked_text
        masked_result = self.audit._mask_obj(result_payload)

        with self._lock:
            jobs = self._load_json(self._jobs_path, {})
            if job_id not in jobs:
                raise KeyError(f"Unknown job {job_id!r}")
            job = QueuedJob(**jobs[job_id])
            job.status = "completed"
            job.completed_at = now_iso
            job.result = masked_result
            jobs[job_id] = asdict(job)
            self._save_json(self._jobs_path, jobs)

            notif = CustomerNotification(
                notification_id=f"notif-{uuid.uuid4().hex[:10]}",
                customer_id=job.customer_id,
                job_id=job_id,
                created_at=now_iso,
                status="completed",
                message=f"Background analysis for {job_id} is complete: {masked_summary}",
            )
            notifs = self._load_json(self._notifications_path, [])
            notifs.append(asdict(notif))
            self._save_json(self._notifications_path, notifs)

        self.audit.log(
            event_type="BACKGROUND_JOB_COMPLETED",
            actor=job.customer_id,
            outcome="completed",
            details={"job_id": job_id},
        )
        return job, notif

    def mark_failed(self, job_id: str, error: str) -> tuple[QueuedJob, CustomerNotification]:
        now_iso = self.clock.now().isoformat()
        masked_err = self.masker.mask(error).masked_text

        with self._lock:
            jobs = self._load_json(self._jobs_path, {})
            if job_id not in jobs:
                raise KeyError(f"Unknown job {job_id!r}")
            job = QueuedJob(**jobs[job_id])
            job.status = "failed"
            job.completed_at = now_iso
            job.error = masked_err
            jobs[job_id] = asdict(job)
            self._save_json(self._jobs_path, jobs)

            notif = CustomerNotification(
                notification_id=f"notif-{uuid.uuid4().hex[:10]}",
                customer_id=job.customer_id,
                job_id=job_id,
                created_at=now_iso,
                status="failed",
                message=f"Background analysis for {job_id} could not be completed: {masked_err}",
            )
            notifs = self._load_json(self._notifications_path, [])
            notifs.append(asdict(notif))
            self._save_json(self._notifications_path, notifs)

        self.audit.log(
            event_type="BACKGROUND_JOB_FAILED",
            actor=job.customer_id,
            outcome="failed",
            details={"job_id": job_id, "error": masked_err},
        )
        return job, notif

    def get_job(self, job_id: str) -> QueuedJob | None:
        with self._lock:
            jobs = self._load_json(self._jobs_path, {})
            raw = jobs.get(job_id)
            return QueuedJob(**raw) if raw else None

    def list_jobs(self, *, status: str | None = None) -> list[QueuedJob]:
        with self._lock:
            jobs = self._load_json(self._jobs_path, {})
            items = [QueuedJob(**v) for v in jobs.values()]
            if status is not None:
                items = [j for j in items if j.status == status]
            return items

    def get_notifications(self, customer_id: str | None = None) -> list[CustomerNotification]:
        with self._lock:
            notifs = [
                CustomerNotification(**n)
                for n in self._load_json(self._notifications_path, [])
            ]
            if customer_id is not None:
                notifs = [n for n in notifs if n.customer_id == customer_id]
            return notifs
