"""Update scheduling, exponential/configured retries (15, 30, 60 min), and tick orchestration."""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from .clock import Clock
from .config import PipelineConfig, parse_hhmm


@dataclass
class RetryStatus:
    """Current retry and schedule state."""

    last_scheduled_date: str | None = None
    retry_attempt: int = 0
    next_retry_at: str | None = None
    failed_permanently_at: str | None = None
    last_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "last_scheduled_date": self.last_scheduled_date,
            "retry_attempt": self.retry_attempt,
            "next_retry_at": self.next_retry_at,
            "failed_permanently_at": self.failed_permanently_at,
            "last_error": self.last_error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RetryStatus":
        return cls(
            last_scheduled_date=data.get("last_scheduled_date"),
            retry_attempt=int(data.get("retry_attempt", 0)),
            next_retry_at=data.get("next_retry_at"),
            failed_permanently_at=data.get("failed_permanently_at"),
            last_error=data.get("last_error"),
        )


class UpdateScheduler:
    """Manages configurable daily schedule times and 15/30/60 minute failure retries."""

    def __init__(self, config: PipelineConfig, clock: Clock) -> None:
        self.config = config
        self.clock = clock
        self._lock = threading.Lock()
        self.config.state_dir.mkdir(parents=True, exist_ok=True)

    @property
    def _state_path(self) -> Path:
        return self.config.state_dir / "scheduler_state.json"

    def load_status(self) -> RetryStatus:
        with self._lock:
            if not self._state_path.exists():
                return RetryStatus()
            data = json.loads(self._state_path.read_text(encoding="utf-8"))
            return RetryStatus.from_dict(data)

    def _save_status(self, status: RetryStatus) -> None:
        tmp = self._state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(status.to_dict(), indent=2), encoding="utf-8")
        os.replace(tmp, self._state_path)

    def is_retry_due(self) -> bool:
        status = self.load_status()
        if not status.next_retry_at:
            return False
        due_at = datetime.fromisoformat(status.next_retry_at)
        return self.clock.now() >= due_at

    def is_scheduled_run_due(self) -> bool:
        status = self.load_status()
        if status.next_retry_at is not None:
            return False
        now = self.clock.now()
        today_str = now.date().isoformat()
        if status.last_scheduled_date == today_str:
            return False
        sched_time = parse_hhmm(self.config.schedule_time_utc)
        today_slot = datetime.combine(now.date(), sched_time, tzinfo=now.tzinfo)
        return now >= today_slot

    def mark_scheduled_triggered(self) -> None:
        with self._lock:
            status = (
                RetryStatus.from_dict(
                    json.loads(self._state_path.read_text(encoding="utf-8"))
                )
                if self._state_path.exists()
                else RetryStatus()
            )
            status.last_scheduled_date = self.clock.now().date().isoformat()
            self._save_status(status)

    def record_success(self) -> RetryStatus:
        with self._lock:
            status = (
                RetryStatus.from_dict(
                    json.loads(self._state_path.read_text(encoding="utf-8"))
                )
                if self._state_path.exists()
                else RetryStatus()
            )
            status.retry_attempt = 0
            status.next_retry_at = None
            status.failed_permanently_at = None
            status.last_error = None
            self._save_status(status)
            return status

    def record_failure(self, error_message: str) -> tuple[RetryStatus, int | None]:
        """Schedule the next retry (15, 30, 60 min) or mark permanently failed.

        Returns (updated_status, delay_minutes_or_None_if_exhausted).
        """
        with self._lock:
            status = (
                RetryStatus.from_dict(
                    json.loads(self._state_path.read_text(encoding="utf-8"))
                )
                if self._state_path.exists()
                else RetryStatus()
            )
            delays = self.config.retry_delays_minutes
            now = self.clock.now()
            status.last_error = error_message

            if status.retry_attempt < len(delays):
                delay_min = delays[status.retry_attempt]
                status.retry_attempt += 1
                status.next_retry_at = (
                    now + timedelta(minutes=delay_min)
                ).isoformat()
                status.failed_permanently_at = None
                self._save_status(status)
                return status, delay_min

            # Exhausted all retries
            status.retry_attempt = 0
            status.next_retry_at = None
            status.failed_permanently_at = now.isoformat()
            self._save_status(status)
            return status, None
