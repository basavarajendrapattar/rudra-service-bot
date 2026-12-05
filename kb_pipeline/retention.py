"""Retention management for uploaded customer files with automatic expiration and deletion."""

from __future__ import annotations

import json
import os
import re
import threading
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path

from .clock import Clock
from .config import PipelineConfig
from .models import AttachmentKind, UploadExpiredError
from .monitoring import AuditLogger


@dataclass
class StoredUpload:
    """Metadata for a persisted uploaded file under retention tracking."""

    upload_id: str
    original_filename: str
    kind: str
    stored_path: str
    size_bytes: int
    uploaded_at: str
    expires_at: str
    deleted_at: str | None = None
    status: str = "active"  # "active" | "deleted"


class AttachmentRetentionManager:
    """Persists uploaded files temporarily and deletes them once retention expires."""

    def __init__(
        self,
        config: PipelineConfig,
        clock: Clock,
        audit: AuditLogger,
    ) -> None:
        self.config = config
        self.clock = clock
        self.audit = audit
        self._lock = threading.Lock()
        self.config.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.config.state_dir.mkdir(parents=True, exist_ok=True)

    @property
    def _manifest_path(self) -> Path:
        return self.config.state_dir / "uploads_manifest.json"

    def _load_manifest(self) -> dict[str, dict]:
        if not self._manifest_path.exists():
            return {}
        return json.loads(self._manifest_path.read_text(encoding="utf-8"))

    def _save_manifest(self, data: dict[str, dict]) -> None:
        tmp = self._manifest_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, self._manifest_path)

    @staticmethod
    def _safe_filename(filename: str) -> str:
        base = Path(filename).name
        cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", base)
        return cleaned[:80] or "upload.bin"

    def store_upload(
        self,
        *,
        filename: str,
        content: bytes,
        kind: AttachmentKind,
        actor: str,
    ) -> StoredUpload:
        """Persist an uploaded file and schedule its expiration timestamp."""
        with self._lock:
            now = self.clock.now()
            expires = now + timedelta(seconds=self.config.upload_retention_seconds)
            upload_id = uuid.uuid4().hex[:12]
            safe_name = self._safe_filename(filename)
            dest = self.config.uploads_dir / f"{upload_id}_{safe_name}"
            dest.write_bytes(content)

            rec = StoredUpload(
                upload_id=upload_id,
                original_filename=safe_name,
                kind=kind.value,
                stored_path=str(dest),
                size_bytes=len(content),
                uploaded_at=now.isoformat(),
                expires_at=expires.isoformat(),
            )
            manifest = self._load_manifest()
            manifest[upload_id] = asdict(rec)
            self._save_manifest(manifest)

        self.audit.log(
            event_type="UPLOAD_STORED",
            actor=actor,
            outcome="stored",
            details={
                "upload_id": upload_id,
                "kind": kind.value,
                "size_bytes": len(content),
                "expires_at": expires.isoformat(),
            },
        )
        return rec

    def get_upload_bytes(self, upload_id: str) -> tuple[StoredUpload, bytes]:
        """Load an upload's bytes if still within retention, else delete and raise UploadExpiredError."""
        with self._lock:
            manifest = self._load_manifest()
            entry = manifest.get(upload_id)
            if entry is None:
                raise UploadExpiredError(f"Unknown or deleted upload {upload_id!r}")
            rec = StoredUpload(**entry)
            now = self.clock.now()
            expires_at = datetime.fromisoformat(rec.expires_at)

            if rec.status != "active" or now >= expires_at:
                self._delete_entry_locked(manifest, upload_id, rec, now)
                self._save_manifest(manifest)
                raise UploadExpiredError(
                    f"Uploaded file {upload_id!r} expired at {rec.expires_at} and was deleted"
                )

            path = Path(rec.stored_path)
            if not path.exists():
                rec.status = "deleted"
                rec.deleted_at = now.isoformat()
                manifest[upload_id] = asdict(rec)
                self._save_manifest(manifest)
                raise UploadExpiredError(f"Uploaded file {upload_id!r} no longer exists")
            return rec, path.read_bytes()

    def _delete_entry_locked(
        self,
        manifest: dict[str, dict],
        upload_id: str,
        rec: StoredUpload,
        now: datetime,
    ) -> bool:
        if rec.status == "deleted":
            return False
        path = Path(rec.stored_path)
        if path.exists():
            path.unlink()
        rec.status = "deleted"
        rec.deleted_at = now.isoformat()
        manifest[upload_id] = asdict(rec)
        return True

    def purge_expired(self, *, actor: str = "retention_sweeper") -> list[str]:
        """Delete all uploaded files whose retention period has elapsed."""
        deleted_ids: list[str] = []
        now = self.clock.now()
        with self._lock:
            manifest = self._load_manifest()
            changed = False
            for upload_id, raw in list(manifest.items()):
                rec = StoredUpload(**raw)
                if rec.status != "active":
                    continue
                if now >= datetime.fromisoformat(rec.expires_at):
                    if self._delete_entry_locked(manifest, upload_id, rec, now):
                        deleted_ids.append(upload_id)
                        changed = True
            if changed:
                self._save_manifest(manifest)

        for uid in deleted_ids:
            self.audit.log(
                event_type="UPLOAD_DELETED_RETENTION",
                actor=actor,
                outcome="deleted",
                details={"upload_id": uid, "deleted_at": now.isoformat()},
            )
        return deleted_ids

    def list_uploads(self) -> list[StoredUpload]:
        with self._lock:
            manifest = self._load_manifest()
            return [StoredUpload(**v) for v in manifest.values()]
