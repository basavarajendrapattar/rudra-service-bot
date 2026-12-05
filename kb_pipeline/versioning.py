"""Immutable knowledge-base versioning, atomic activation, integrity checks, and rollback."""

from __future__ import annotations

import hashlib
import json
import os
import threading
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from .clock import Clock
from .config import PipelineConfig
from .models import (
    DocumentChunk,
    DocumentRecord,
    QualityReport,
    VersionError,
    VersionRecord,
    VersionStatus,
)


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp_path, path)


def compute_snapshot_checksum(
    docs: dict[str, DocumentRecord],
    chunks: list[DocumentChunk],
) -> str:
    """Compute a deterministic SHA-256 checksum over snapshot documents and chunks."""
    payload = {
        "documents": [docs[k].to_dict() for k in sorted(docs.keys())],
        "chunks": [c.to_dict() for c in chunks],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class VersionManager:
    """Manages immutable KB versions, atomic active pointer, and rollbacks."""

    def __init__(self, config: PipelineConfig, clock: Clock) -> None:
        self.config = config
        self.clock = clock
        self._lock = threading.Lock()
        self.config.versions_dir.mkdir(parents=True, exist_ok=True)
        self.config.state_dir.mkdir(parents=True, exist_ok=True)

    @property
    def _state_path(self) -> Path:
        return self.config.state_dir / "versions_state.json"

    def _load_state(self) -> dict[str, Any]:
        if not self._state_path.exists():
            return {
                "next_seq": 1,
                "active_version_id": None,
                "pending_version_id": None,
                "post_activation_watch_until": None,
                "activation_history": [],
            }
        return json.loads(self._state_path.read_text(encoding="utf-8"))

    def _save_state(self, state: dict[str, Any]) -> None:
        _atomic_write_json(self._state_path, state)

    def _version_dir(self, version_id: str) -> Path:
        return self.config.versions_dir / version_id

    def get_active_version_id(self) -> str | None:
        with self._lock:
            return self._load_state().get("active_version_id")

    def get_pending_version_id(self) -> str | None:
        with self._lock:
            return self._load_state().get("pending_version_id")

    def get_post_activation_watch_until(self) -> datetime | None:
        with self._lock:
            raw = self._load_state().get("post_activation_watch_until")
            return datetime.fromisoformat(raw) if raw else None

    def clear_post_activation_watch(self) -> None:
        with self._lock:
            state = self._load_state()
            state["post_activation_watch_until"] = None
            self._save_state(state)

    def create_staged_version(
        self,
        *,
        docs: dict[str, DocumentRecord],
        chunks: list[DocumentChunk],
        source_manifest: dict[str, dict[str, Any]],
        parent_version_id: str | None,
    ) -> VersionRecord:
        """Persist a new immutable staged KB snapshot."""
        with self._lock:
            state = self._load_state()
            seq = int(state["next_seq"])
            version_id = f"v{seq}"
            state["next_seq"] = seq + 1

            checksum = compute_snapshot_checksum(docs, chunks)
            record = VersionRecord(
                version_id=version_id,
                created_at=self.clock.now().isoformat(),
                status=VersionStatus.STAGED,
                doc_count=len(docs),
                chunk_count=len(chunks),
                snapshot_checksum=checksum,
                parent_version_id=parent_version_id,
            )

            vdir = self._version_dir(version_id)
            vdir.mkdir(parents=True, exist_ok=True)
            _atomic_write_json(
                vdir / "documents.json",
                {k: docs[k].to_dict() for k in sorted(docs.keys())},
            )
            _atomic_write_json(
                vdir / "chunks.json",
                [c.to_dict() for c in chunks],
            )
            _atomic_write_json(vdir / "source_manifest.json", source_manifest)
            _atomic_write_json(vdir / "metadata.json", record.to_dict())

            self._save_state(state)
            return record

    def get_version_record(self, version_id: str) -> VersionRecord:
        meta_path = self._version_dir(version_id) / "metadata.json"
        if not meta_path.exists():
            raise VersionError(f"Unknown version {version_id!r}")
        return VersionRecord.from_dict(json.loads(meta_path.read_text(encoding="utf-8")))

    def _save_version_record(self, record: VersionRecord) -> None:
        _atomic_write_json(
            self._version_dir(record.version_id) / "metadata.json",
            record.to_dict(),
        )

    def load_snapshot(
        self, version_id: str
    ) -> tuple[dict[str, DocumentRecord], list[DocumentChunk], dict[str, dict[str, Any]]]:
        """Load snapshot documents, chunks, and manifest, verifying checksum integrity."""
        vdir = self._version_dir(version_id)
        if not vdir.exists():
            raise VersionError(f"Version directory missing for {version_id!r}")

        record = self.get_version_record(version_id)
        try:
            raw_docs = json.loads((vdir / "documents.json").read_text(encoding="utf-8"))
            raw_chunks = json.loads((vdir / "chunks.json").read_text(encoding="utf-8"))
            manifest = json.loads((vdir / "source_manifest.json").read_text(encoding="utf-8"))

            docs = {k: DocumentRecord.from_dict(v) for k, v in raw_docs.items()}
            chunks = [DocumentChunk.from_dict(c) for c in raw_chunks]
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise VersionError(
                f"Corrupted snapshot files for {version_id!r}: {exc}"
            ) from exc

        actual_checksum = compute_snapshot_checksum(docs, chunks)
        if actual_checksum != record.snapshot_checksum:
            raise VersionError(
                f"Snapshot checksum mismatch for {version_id!r}: "
                f"expected {record.snapshot_checksum}, got {actual_checksum}"
            )
        return docs, chunks, manifest

    def record_quality_result(
        self, version_id: str, report: QualityReport
    ) -> VersionRecord:
        """Update a staged version with its quality test outcome."""
        with self._lock:
            record = self.get_version_record(version_id)
            record.quality_report = report
            record.status = (
                VersionStatus.APPROVED if report.approved else VersionStatus.REJECTED
            )
            self._save_version_record(record)
            if report.approved:
                state = self._load_state()
                state["pending_version_id"] = version_id
                self._save_state(state)
            return record

    def mark_version_failed(self, version_id: str, reason: str) -> VersionRecord:
        """Mark a staged version as FAILED when indexing/staging fails."""
        with self._lock:
            record = self.get_version_record(version_id)
            record.status = VersionStatus.FAILED
            record.rollback_reason = reason
            self._save_version_record(record)
            return record

    def activate_version(self, version_id: str) -> VersionRecord:
        """Atomically promote an approved version to active and start 5-minute health watch."""
        with self._lock:
            record = self.get_version_record(version_id)
            if record.status not in (VersionStatus.APPROVED, VersionStatus.ACTIVE):
                raise VersionError(
                    f"Cannot activate version {version_id!r} with status {record.status.value!r}"
                )

            # Verify snapshot integrity before activating
            self.load_snapshot(version_id)

            state = self._load_state()
            prev_active_id = state.get("active_version_id")
            if prev_active_id and prev_active_id != version_id:
                try:
                    prev_rec = self.get_version_record(prev_active_id)
                    if prev_rec.status == VersionStatus.ACTIVE:
                        prev_rec.status = VersionStatus.SUPERSEDED
                        self._save_version_record(prev_rec)
                except VersionError:
                    pass

            now = self.clock.now()
            record.status = VersionStatus.ACTIVE
            record.activated_at = now.isoformat()
            if prev_active_id and prev_active_id != version_id:
                record.parent_version_id = prev_active_id
            self._save_version_record(record)

            watch_until = now + timedelta(
                minutes=self.config.health_check_window_minutes
            )
            state["active_version_id"] = version_id
            if state.get("pending_version_id") == version_id:
                state["pending_version_id"] = None
            state["post_activation_watch_until"] = watch_until.isoformat()
            history = list(state.get("activation_history", []))
            history.append(
                {
                    "version_id": version_id,
                    "activated_at": now.isoformat(),
                    "previous_version_id": prev_active_id,
                }
            )
            state["activation_history"] = history
            self._save_state(state)
            return record

    def rollback(
        self,
        *,
        target_version_id: str | None = None,
        reason: str = "manual_rollback",
    ) -> tuple[VersionRecord | None, VersionRecord]:
        """Roll back from the active version to a target or previous known-good version.

        Returns (rolled_back_from, restored_version).
        """
        with self._lock:
            state = self._load_state()
            current_id = state.get("active_version_id")
            if current_id is None:
                raise VersionError("No active version to roll back from")

            current_rec = self.get_version_record(current_id)

            if target_version_id is None:
                target_version_id = current_rec.parent_version_id
                if target_version_id is None:
                    # Search activation history for an earlier eligible version
                    for entry in reversed(state.get("activation_history", [])):
                        cand = entry.get("previous_version_id")
                        if cand and cand != current_id:
                            cand_rec = self.get_version_record(cand)
                            if cand_rec.status in (
                                VersionStatus.SUPERSEDED,
                                VersionStatus.APPROVED,
                                VersionStatus.ACTIVE,
                            ):
                                target_version_id = cand
                                break

            if target_version_id is None or target_version_id == current_id:
                raise VersionError(
                    f"No previous version available to roll back from {current_id!r}"
                )

            target_rec = self.get_version_record(target_version_id)
            if target_rec.status in (VersionStatus.REJECTED, VersionStatus.FAILED):
                raise VersionError(
                    f"Cannot roll back to unhealthy/rejected version {target_version_id!r}"
                )

            # Verify integrity of rollback target before switching
            self.load_snapshot(target_version_id)

            now_iso = self.clock.now().isoformat()
            current_rec.status = VersionStatus.ROLLED_BACK
            current_rec.rolled_back_at = now_iso
            current_rec.rollback_reason = reason
            self._save_version_record(current_rec)

            target_rec.status = VersionStatus.ACTIVE
            target_rec.activated_at = now_iso
            self._save_version_record(target_rec)

            state["active_version_id"] = target_version_id
            state["post_activation_watch_until"] = None
            if state.get("pending_version_id") == current_id:
                state["pending_version_id"] = None
            self._save_state(state)
            return current_rec, target_rec

    def list_versions(self) -> list[VersionRecord]:
        """List all recorded versions in creation order."""
        records: list[VersionRecord] = []
        if not self.config.versions_dir.exists():
            return records
        for child in self.config.versions_dir.iterdir():
            meta = child / "metadata.json"
            if child.is_dir() and meta.exists():
                records.append(
                    VersionRecord.from_dict(json.loads(meta.read_text(encoding="utf-8")))
                )
        records.sort(key=lambda r: (r.created_at, r.version_id))
        return records
