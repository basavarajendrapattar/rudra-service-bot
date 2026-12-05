"""Configuration dataclasses and validation for the knowledge base pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import time
from pathlib import Path
from typing import Any
import json


def parse_hhmm(value: str) -> time:
    """Parse an HH:MM 24-hour time string into a datetime.time object."""
    parts = value.strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"Invalid HH:MM time format: {value!r}")
    hour = int(parts[0])
    minute = int(parts[1])
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"Time out of range: {value!r}")
    return time(hour=hour, minute=minute)


@dataclass
class PipelineConfig:
    """Configuration for ingestion, quality gates, scheduling, security, and monitoring."""

    workspace_dir: Path = field(default_factory=lambda: Path("./kb_data"))
    source_dir: Path | None = None
    allowed_extensions: tuple[str, ...] = (".txt", ".md", ".json", ".csv")
    max_file_bytes: int = 2 * 1024 * 1024  # 2 MiB
    min_content_chars: int = 10
    near_duplicate_threshold: float = 0.90

    chunk_size_chars: int = 500
    chunk_overlap_chars: int = 75
    top_k_retrieval: int = 3

    # Quality gate thresholds
    min_accuracy: float = 0.70
    min_grounding: float = 0.70
    allow_accuracy_regression: bool = False
    allow_grounding_regression: bool = False

    # Scheduling, retries & maintenance window (UTC HH:MM)
    schedule_time_utc: str = "02:00"
    retry_delays_minutes: tuple[int, ...] = (15, 30, 60)
    maintenance_window_start_utc: str = "01:00"
    maintenance_window_end_utc: str = "04:00"
    health_check_window_minutes: int = 5

    # Chatbot & monitoring SLAs
    confidence_escalation_threshold: float = 0.35
    max_health_latency_ms: float = 2000.0
    max_error_rate_for_health: float = 0.25

    # Multimodal attachments, OCR, queue & retention
    allowed_attachment_extensions: tuple[str, ...] = (
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".bmp",
        ".gif",
        ".tiff",
        ".ppm",
        ".pgm",
        ".pdf",
    )
    max_attachment_bytes: int = 10 * 1024 * 1024  # 10 MiB
    min_image_width: int = 32
    min_image_height: int = 32
    min_laplacian_variance: float = 25.0
    min_image_contrast_std: float = 8.0
    min_ocr_confidence: float = 0.55
    sync_processing_timeout_seconds: float = 30.0
    upload_retention_seconds: int = 24 * 3600  # 24 hours

    # Multilingual conversation & session lifecycle
    supported_languages: tuple[str, ...] = ("en", "es", "fr", "de")
    min_language_confidence: float = 0.45
    min_intent_confidence: float = 0.45
    fuzzy_match_cutoff: float = 0.78
    max_session_context_messages: int = 20
    session_inactivity_timeout_minutes: float = 30.0
    session_summary_retention_hours: float = 24.0

    # Security
    require_auth_for_queries: bool = False
    require_tokens: bool = False

    def __post_init__(self) -> None:
        self.workspace_dir = Path(self.workspace_dir)
        if self.source_dir is None:
            self.source_dir = self.workspace_dir / "source_docs"
        else:
            self.source_dir = Path(self.source_dir)

        # Validate times and numeric bounds
        parse_hhmm(self.schedule_time_utc)
        parse_hhmm(self.maintenance_window_start_utc)
        parse_hhmm(self.maintenance_window_end_utc)

        if not (0.0 < self.near_duplicate_threshold <= 1.0):
            raise ValueError("near_duplicate_threshold must be in (0, 1]")
        if not (0.0 <= self.min_accuracy <= 1.0):
            raise ValueError("min_accuracy must be in [0, 1]")
        if not (0.0 <= self.min_grounding <= 1.0):
            raise ValueError("min_grounding must be in [0, 1]")
        if self.health_check_window_minutes <= 0:
            raise ValueError("health_check_window_minutes must be positive")
        if self.chunk_size_chars <= self.chunk_overlap_chars:
            raise ValueError("chunk_size_chars must exceed chunk_overlap_chars")
        if self.sync_processing_timeout_seconds <= 0:
            raise ValueError("sync_processing_timeout_seconds must be positive")
        if self.upload_retention_seconds <= 0:
            raise ValueError("upload_retention_seconds must be positive")
        if self.max_session_context_messages < 10:
            raise ValueError("max_session_context_messages must be at least 10")
        if self.session_inactivity_timeout_minutes <= 0:
            raise ValueError("session_inactivity_timeout_minutes must be positive")
        if self.session_summary_retention_hours <= 0:
            raise ValueError("session_summary_retention_hours must be positive")

    @property
    def quarantine_dir(self) -> Path:
        return self.workspace_dir / "quarantine"

    @property
    def versions_dir(self) -> Path:
        return self.workspace_dir / "versions"

    @property
    def state_dir(self) -> Path:
        return self.workspace_dir / "state"

    @property
    def uploads_dir(self) -> Path:
        return self.workspace_dir / "uploads"

    @property
    def queue_dir(self) -> Path:
        return self.workspace_dir / "queue"

    @property
    def audit_log_path(self) -> Path:
        return self.state_dir / "audit.jsonl"

    @classmethod
    def from_json_file(cls, path: Path | str) -> "PipelineConfig":
        """Load configuration from a JSON file."""
        data: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
        if "allowed_extensions" in data:
            data["allowed_extensions"] = tuple(data["allowed_extensions"])
        if "allowed_attachment_extensions" in data:
            data["allowed_attachment_extensions"] = tuple(
                data["allowed_attachment_extensions"]
            )
        if "retry_delays_minutes" in data:
            data["retry_delays_minutes"] = tuple(data["retry_delays_minutes"])
        if "supported_languages" in data:
            data["supported_languages"] = tuple(data["supported_languages"])
        return cls(**data)

    def is_in_maintenance_window(self, dt_utc) -> bool:
        """Check if a UTC datetime falls within the configured maintenance window."""
        start = parse_hhmm(self.maintenance_window_start_utc)
        end = parse_hhmm(self.maintenance_window_end_utc)
        current = dt_utc.timetz().replace(tzinfo=None)
        if start == end:
            # 24-hour window if start == end
            return True
        if start < end:
            return start <= current < end
        # Overnight window (e.g. 22:00 to 04:00)
        return current >= start or current < end
