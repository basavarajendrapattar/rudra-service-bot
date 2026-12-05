"""Clock abstractions for deterministic scheduling, retries, and health checks."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Protocol


class Clock(Protocol):
    """Protocol providing the current UTC-aware datetime."""

    def now(self) -> datetime:
        """Return the current timezone-aware UTC datetime."""
        ...


class SystemClock:
    """Production clock backed by system UTC time."""

    def now(self) -> datetime:
        return datetime.now(timezone.utc)


class SimulatedClock:
    """Deterministic controllable clock for testing and simulated evaluations."""

    def __init__(self, initial_time: datetime | None = None) -> None:
        if initial_time is None:
            self._current = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
        elif initial_time.tzinfo is None:
            self._current = initial_time.replace(tzinfo=timezone.utc)
        else:
            self._current = initial_time.astimezone(timezone.utc)

    def now(self) -> datetime:
        return self._current

    def set(self, new_time: datetime) -> datetime:
        """Set the simulated clock to a specific datetime."""
        if new_time.tzinfo is None:
            self._current = new_time.replace(tzinfo=timezone.utc)
        else:
            self._current = new_time.astimezone(timezone.utc)
        return self._current

    def advance(
        self,
        *,
        days: int = 0,
        hours: int = 0,
        minutes: int = 0,
        seconds: int = 0,
    ) -> datetime:
        """Advance the simulated clock by the given duration."""
        self._current += timedelta(
            days=days, hours=hours, minutes=minutes, seconds=seconds
        )
        return self._current
