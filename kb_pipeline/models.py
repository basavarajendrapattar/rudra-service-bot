"""Core data models and exceptions for the knowledge base pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any


class PipelineError(Exception):
    """Base exception for pipeline failures."""


class AccessDeniedError(PipelineError):
    """Raised when an unauthorized or unauthenticated request is rejected."""


class ServiceOutageError(PipelineError):
    """Raised when an underlying storage, index, or inference service is unavailable."""


class QualityGateFailedError(PipelineError):
    """Raised when candidate KB version fails accuracy or grounding checks."""


class MaintenanceWindowError(PipelineError):
    """Raised when activation is attempted outside the configured maintenance window."""


class VersionError(PipelineError):
    """Raised for invalid version or rollback operations."""


class UnsafeFileError(PipelineError):
    """Raised when an uploaded attachment is unsafe, malformed, or contains hidden instructions."""


class UploadExpiredError(PipelineError):
    """Raised when an uploaded file has expired and been deleted per retention policy."""


class VersionStatus(str, Enum):
    STAGED = "staged"
    APPROVED = "approved"
    REJECTED = "rejected"
    ACTIVE = "active"
    SUPERSEDED = "superseded"
    ROLLED_BACK = "rolled_back"
    FAILED = "failed"


@dataclass
class DocumentRecord:
    """Normalized and masked document stored in a KB version."""

    doc_id: str
    source_path: str
    content: str
    content_hash: str
    mtime_ns: int
    size_bytes: int
    pii_redactions: dict[str, int] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DocumentRecord":
        return cls(**data)


@dataclass
class DocumentChunk:
    """Indexed text chunk linked to a document."""

    chunk_id: str
    doc_id: str
    chunk_index: int
    text: str
    tokens: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DocumentChunk":
        return cls(**data)


@dataclass
class QuarantinedFile:
    """Metadata for a quarantined invalid or unsafe file."""

    original_path: str
    quarantine_path: str
    reason: str
    details: str
    detected_at: str
    sha256: str


@dataclass
class IngestionReport:
    """Summary of an incremental document ingestion pass."""

    processed_new: list[str] = field(default_factory=list)
    processed_modified: list[str] = field(default_factory=list)
    skipped_unchanged: list[str] = field(default_factory=list)
    removed_docs: list[str] = field(default_factory=list)
    duplicates_exact: list[dict[str, str]] = field(default_factory=list)
    duplicates_near: list[dict[str, Any]] = field(default_factory=list)
    quarantined: list[QuarantinedFile] = field(default_factory=list)
    pii_redactions_total: dict[str, int] = field(default_factory=dict)

    @property
    def has_changes(self) -> bool:
        return bool(
            self.processed_new or self.processed_modified or self.removed_docs
        )


@dataclass
class EvalCase:
    """Single golden test case for evaluating KB quality."""

    case_id: str
    query: str
    expected_keywords: list[str]
    expected_doc_ids: list[str] = field(default_factory=list)
    should_escalate: bool = False


@dataclass
class EvalCaseResult:
    """Evaluation result for one golden test case."""

    case_id: str
    passed_accuracy: bool
    grounding_score: float
    confidence: float
    escalated: bool
    cited_doc_ids: list[str]
    answer: str
    reason: str = ""


@dataclass
class QualityReport:
    """Aggregate quality test report for a KB version."""

    version_id: str
    accuracy: float
    grounding: float
    avg_confidence: float
    total_cases: int
    passed_cases: int
    approved: bool
    rejection_reasons: list[str] = field(default_factory=list)
    baseline_version_id: str | None = None
    baseline_accuracy: float | None = None
    baseline_grounding: float | None = None
    case_results: list[EvalCaseResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "QualityReport":
        cases = [EvalCaseResult(**c) for c in data.get("case_results", [])]
        payload = dict(data)
        payload["case_results"] = cases
        return cls(**payload)


@dataclass
class VersionRecord:
    """Immutable metadata record for a KB snapshot version."""

    version_id: str
    created_at: str
    status: VersionStatus
    doc_count: int
    chunk_count: int
    snapshot_checksum: str
    parent_version_id: str | None = None
    activated_at: str | None = None
    rolled_back_at: str | None = None
    rollback_reason: str | None = None
    quality_report: QualityReport | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["status"] = self.status.value
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "VersionRecord":
        payload = dict(data)
        payload["status"] = VersionStatus(payload["status"])
        if payload.get("quality_report") is not None:
            payload["quality_report"] = QualityReport.from_dict(
                payload["quality_report"]
            )
        return cls(**payload)


@dataclass
class ChatResponse:
    """Response returned by the chatbot runtime."""

    query: str
    answer: str
    confidence: float
    escalated: bool
    escalation_reason: str | None
    cited_doc_ids: list[str]
    version_id: str | None
    latency_ms: float
    blocked_injection: bool = False
    pii_masked: bool = False


@dataclass
class HealthCheckResult:
    """Result of a KB & service health check."""

    healthy: bool
    checked_at: str
    active_version_id: str | None
    checks: dict[str, bool]
    details: dict[str, Any]
    auto_rolled_back: bool = False
    rolled_back_to: str | None = None


class AttachmentKind(str, Enum):
    SCREENSHOT = "screenshot"
    INVOICE = "invoice"
    PDF = "pdf"
    PRODUCT_IMAGE = "product_image"
    IMAGE = "image"


@dataclass
class AttachmentInput:
    """Uploaded customer file to analyze alongside a message."""

    filename: str
    content: bytes
    kind: AttachmentKind = AttachmentKind.IMAGE


@dataclass
class ImageQualityReport:
    """Quality and sharpness assessment for an uploaded image."""

    acceptable: bool
    width: int | None = None
    height: int | None = None
    laplacian_variance: float | None = None
    contrast_std: float | None = None
    reasons: list[str] = field(default_factory=list)


@dataclass
class ExtractedEntities:
    """Structured fields extracted strictly from text/OCR without inventing missing values."""

    order_ids: list[str] = field(default_factory=list)
    dates: list[str] = field(default_factory=list)
    amounts: list[dict[str, Any]] = field(default_factory=list)  # {"currency": str, "value": float, "raw": str, "label": str|None}
    product_info: list[str] = field(default_factory=list)
    error_codes: list[str] = field(default_factory=list)


@dataclass
class EvidenceConflict:
    """Detected discrepancy between customer message and OCR/document evidence."""

    field: str
    message_values: list[str]
    attachment_values: list[str]
    description: str


@dataclass
class AttachmentAnalysis:
    """Per-attachment OCR, quality, entity extraction, and safety outcome."""

    upload_id: str | None
    filename: str
    kind: AttachmentKind
    accepted: bool
    rejection_reason: str | None = None
    ocr_confidence: float = 0.0
    quality: ImageQualityReport | None = None
    extracted_text_masked: str = ""
    entities: ExtractedEntities = field(default_factory=ExtractedEntities)
    conflicts: list[EvidenceConflict] = field(default_factory=list)
    low_quality: bool = False


@dataclass
class CustomerNotification:
    """Notification sent to a customer regarding queued or completed background processing."""

    notification_id: str
    customer_id: str
    job_id: str
    created_at: str
    status: str  # "queued" | "completed" | "failed"
    message: str


@dataclass
class MultimodalChatResponse:
    """Response from analyzing a customer message and any attached screenshots, invoices, PDFs, or images."""

    query: str
    answer: str
    status: str  # "completed" | "needs_clarification" | "rejected" | "queued" | "escalated"
    confidence: float
    escalated: bool
    escalation_reason: str | None
    needs_clarification: bool
    clarification_reasons: list[str]
    rejected_attachments: list[dict[str, str]]
    message_entities: ExtractedEntities
    attachment_analyses: list[AttachmentAnalysis]
    conflicts: list[EvidenceConflict]
    cited_doc_ids: list[str]
    version_id: str | None
    latency_ms: float
    queued: bool = False
    job_id: str | None = None
    notification: CustomerNotification | None = None
    blocked_injection: bool = False
    pii_masked: bool = False

