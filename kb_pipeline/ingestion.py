"""Incremental document ingestion, validation, duplicate detection, and quarantine."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import shutil
from pathlib import Path
from typing import Any

from .clock import Clock
from .config import PipelineConfig
from .models import (
    DocumentChunk,
    DocumentRecord,
    IngestionReport,
    QuarantinedFile,
)
from .security import PromptInjectionDetector, SensitiveDataMasker


_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer used consistently for similarity, retrieval, and grounding."""
    return _TOKEN_RE.findall(text.lower())


def normalized_content_hash(text: str) -> str:
    """Compute SHA-256 over whitespace-collapsed lowercase text for exact-duplicate detection."""
    collapsed = re.sub(r"\s+", " ", text.strip().lower())
    return hashlib.sha256(collapsed.encode("utf-8")).hexdigest()


def _shingles(tokens: list[str], k: int = 3) -> set[tuple[str, ...]]:
    if not tokens:
        return set()
    if len(tokens) < k:
        return {tuple(tokens)}
    return {tuple(tokens[i : i + k]) for i in range(len(tokens) - k + 1)}


def jaccard_similarity(a: set[Any], b: set[Any]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def chunk_text(
    doc_id: str,
    text: str,
    chunk_size: int,
    overlap: int,
) -> list[DocumentChunk]:
    """Split text into overlapping chunks with precomputed tokens."""
    cleaned = text.strip()
    if not cleaned:
        return []
    chunks: list[DocumentChunk] = []
    start = 0
    idx = 0
    text_len = len(cleaned)
    while start < text_len:
        end = min(text_len, start + chunk_size)
        if end < text_len:
            # Prefer breaking on whitespace near the end of the chunk
            ws = cleaned.rfind(" ", start + max(1, chunk_size // 2), end)
            if ws > start:
                end = ws
        slice_text = cleaned[start:end].strip()
        if slice_text:
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc_id}#chunk-{idx}",
                    doc_id=doc_id,
                    chunk_index=idx,
                    text=slice_text,
                    tokens=tokenize(slice_text),
                )
            )
            idx += 1
        if end >= text_len:
            break
        next_start = max(start + 1, end - overlap)
        start = next_start
    return chunks


class DocumentIngestor:
    """Ingests only new/modified source files, quarantines invalid/unsafe ones, and deduplicates."""

    def __init__(
        self,
        config: PipelineConfig,
        clock: Clock,
        injection_detector: PromptInjectionDetector | None = None,
        masker: SensitiveDataMasker | None = None,
    ) -> None:
        self.config = config
        self.clock = clock
        self.injection_detector = injection_detector or PromptInjectionDetector()
        self.masker = masker or SensitiveDataMasker()

    def _quarantine_file(
        self,
        file_path: Path,
        rel_id: str,
        reason: str,
        details: str,
        raw_bytes: bytes | None = None,
    ) -> QuarantinedFile:
        ts = self.clock.now().strftime("%Y%m%dT%H%M%SZ")
        safe_name = rel_id.replace("/", "__").replace("\\", "__")
        dest_dir = self.config.quarantine_dir / f"{ts}_{reason}"
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_path = dest_dir / safe_name

        if raw_bytes is None:
            try:
                raw_bytes = file_path.read_bytes()
            except OSError:
                raw_bytes = b""
        sha = hashlib.sha256(raw_bytes).hexdigest()

        if file_path.exists():
            shutil.move(str(file_path), str(dest_path))

        meta = {
            "original_path": rel_id,
            "quarantine_path": str(dest_path),
            "reason": reason,
            "details": details,
            "detected_at": self.clock.now().isoformat(),
            "sha256": sha,
        }
        meta_path = dest_dir / f"{safe_name}.meta.json"
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

        return QuarantinedFile(
            original_path=rel_id,
            quarantine_path=str(dest_path),
            reason=reason,
            details=details,
            detected_at=meta["detected_at"],
            sha256=sha,
        )

    def _extract_valid_text(self, file_path: Path, raw_bytes: bytes) -> tuple[str | None, str | None, str | None]:
        """Validate file format, encoding, size, and extract text.

        Returns (extracted_text, error_reason, error_details).
        """
        ext = file_path.suffix.lower()
        if ext not in self.config.allowed_extensions:
            return None, "invalid_extension", f"Extension {ext!r} is not allowed"

        if len(raw_bytes) == 0:
            return None, "empty_file", "File has 0 bytes"

        if len(raw_bytes) > self.config.max_file_bytes:
            return (
                None,
                "file_too_large",
                f"File size {len(raw_bytes)} exceeds limit {self.config.max_file_bytes}",
            )

        if b"\x00" in raw_bytes:
            return None, "binary_content", "Null bytes detected in text file"

        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            return None, "invalid_encoding", f"UTF-8 decoding failed: {exc}"

        if ext == ".json":
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as exc:
                return None, "invalid_json", f"Malformed JSON: {exc}"
            if isinstance(parsed, dict):
                # Support structured KB JSON entries or generic dicts
                parts: list[str] = []
                for key in ("title", "content", "text", "body", "answer", "summary"):
                    if key in parsed and isinstance(parsed[key], str):
                        parts.append(parsed[key])
                if not parts:
                    parts = [json.dumps(parsed, ensure_ascii=False)]
                extracted = "\n".join(parts)
            elif isinstance(parsed, list):
                extracted = "\n".join(
                    item if isinstance(item, str) else json.dumps(item, ensure_ascii=False)
                    for item in parsed
                )
            elif isinstance(parsed, str):
                extracted = parsed
            else:
                return None, "invalid_json_structure", "JSON must contain text, object, or array"
        elif ext == ".csv":
            try:
                rows = list(csv.reader(io.StringIO(text)))
            except csv.Error as exc:
                return None, "invalid_csv", f"Malformed CSV: {exc}"
            if not rows:
                return None, "empty_csv", "CSV contains no rows"
            extracted = "\n".join(" | ".join(cell.strip() for cell in row) for row in rows if any(c.strip() for c in row))
        else:
            extracted = text

        if len(extracted.strip()) < self.config.min_content_chars:
            return (
                None,
                "insufficient_content",
                f"Extracted content shorter than {self.config.min_content_chars} chars",
            )

        return extracted, None, None

    def ingest(
        self,
        *,
        existing_docs: dict[str, DocumentRecord],
        previous_manifest: dict[str, dict[str, Any]],
    ) -> tuple[dict[str, DocumentRecord], dict[str, dict[str, Any]], IngestionReport]:
        """Scan source_dir incrementally and produce updated document set + manifest + report."""
        self.config.source_dir.mkdir(parents=True, exist_ok=True)
        self.config.quarantine_dir.mkdir(parents=True, exist_ok=True)

        report = IngestionReport()
        candidate_docs: dict[str, DocumentRecord] = dict(existing_docs)
        new_manifest: dict[str, dict[str, Any]] = {}

        # Discover all files currently in source_dir
        discovered_files = sorted(
            (p for p in self.config.source_dir.rglob("*") if p.is_file()),
            key=lambda p: p.relative_to(self.config.source_dir).as_posix(),
        )
        discovered_ids: set[str] = set()

        # Track removed documents (previously active, now gone from source_dir)
        present_rel_ids = {
            p.relative_to(self.config.source_dir).as_posix() for p in discovered_files
        }
        for old_doc_id in list(candidate_docs.keys()):
            if old_doc_id not in present_rel_ids:
                candidate_docs.pop(old_doc_id)
                report.removed_docs.append(old_doc_id)

        # Build index of existing active docs' hashes & shingles for duplicate checks
        # Note: updated doc_id replaces its own previous version, so comparisons skip same doc_id.
        doc_norm_hashes: dict[str, str] = {
            doc_id: normalized_content_hash(doc.content)
            for doc_id, doc in candidate_docs.items()
        }
        doc_shingles: dict[str, set[tuple[str, ...]]] = {
            doc_id: _shingles(tokenize(doc.content))
            for doc_id, doc in candidate_docs.items()
        }

        for file_path in discovered_files:
            rel_id = file_path.relative_to(self.config.source_dir).as_posix()
            discovered_ids.add(rel_id)

            try:
                stat = file_path.stat()
                raw_bytes = file_path.read_bytes()
            except OSError as exc:
                q = self._quarantine_file(
                    file_path, rel_id, "unreadable_file", str(exc), raw_bytes=b""
                )
                report.quarantined.append(q)
                continue

            raw_sha256 = hashlib.sha256(raw_bytes).hexdigest()
            prev_entry = previous_manifest.get(rel_id)

            # Incremental check: skip unchanged files
            if prev_entry is not None and prev_entry.get("raw_sha256") == raw_sha256:
                prev_status = prev_entry.get("status")
                if prev_status == "indexed" and rel_id in candidate_docs:
                    report.skipped_unchanged.append(rel_id)
                    new_manifest[rel_id] = dict(prev_entry)
                    continue
                if prev_status == "duplicate":
                    report.skipped_unchanged.append(rel_id)
                    new_manifest[rel_id] = dict(prev_entry)
                    continue

            # Validate format, encoding, size, and extract text
            extracted, err_reason, err_details = self._extract_valid_text(
                file_path, raw_bytes
            )
            if err_reason is not None or extracted is None:
                q = self._quarantine_file(
                    file_path,
                    rel_id,
                    err_reason or "invalid_file",
                    err_details or "Validation failed",
                    raw_bytes=raw_bytes,
                )
                report.quarantined.append(q)
                continue

            # Prompt-injection protection on ingested document content
            inj = self.injection_detector.scan(extracted)
            if inj.is_malicious:
                q = self._quarantine_file(
                    file_path,
                    rel_id,
                    "prompt_injection_detected",
                    f"Matched rules: {', '.join(inj.matched_rules)} (score={inj.risk_score:.2f})",
                    raw_bytes=raw_bytes,
                )
                report.quarantined.append(q)
                continue

            # Sensitive-data masking before indexing
            mask_res = self.masker.mask(extracted)
            masked_text = mask_res.masked_text
            if mask_res.had_redactions:
                SensitiveDataMasker.merge_counts(
                    report.pii_redactions_total, mask_res.redaction_counts.items()
                )

            # Duplicate detection against all *other* docs in candidate set
            norm_hash = normalized_content_hash(masked_text)
            exact_match_id = next(
                (
                    other_id
                    for other_id, other_hash in doc_norm_hashes.items()
                    if other_id != rel_id and other_hash == norm_hash
                ),
                None,
            )
            if exact_match_id is not None:
                report.duplicates_exact.append(
                    {"doc_id": rel_id, "duplicate_of": exact_match_id}
                )
                # Remove old doc if an existing doc was modified to become a duplicate of another
                candidate_docs.pop(rel_id, None)
                doc_norm_hashes.pop(rel_id, None)
                doc_shingles.pop(rel_id, None)
                new_manifest[rel_id] = {
                    "raw_sha256": raw_sha256,
                    "mtime_ns": stat.st_mtime_ns,
                    "size_bytes": stat.st_size,
                    "status": "duplicate",
                    "duplicate_of": exact_match_id,
                }
                continue

            cand_shingles = _shingles(tokenize(masked_text))
            best_near_id: str | None = None
            best_sim = 0.0
            for other_id, other_shingles in doc_shingles.items():
                if other_id == rel_id:
                    continue
                sim = jaccard_similarity(cand_shingles, other_shingles)
                if sim >= self.config.near_duplicate_threshold and sim > best_sim:
                    best_sim = sim
                    best_near_id = other_id

            if best_near_id is not None:
                report.duplicates_near.append(
                    {
                        "doc_id": rel_id,
                        "duplicate_of": best_near_id,
                        "similarity": round(best_sim, 4),
                    }
                )
                candidate_docs.pop(rel_id, None)
                doc_norm_hashes.pop(rel_id, None)
                doc_shingles.pop(rel_id, None)
                new_manifest[rel_id] = {
                    "raw_sha256": raw_sha256,
                    "mtime_ns": stat.st_mtime_ns,
                    "size_bytes": stat.st_size,
                    "status": "duplicate",
                    "duplicate_of": best_near_id,
                    "similarity": round(best_sim, 4),
                }
                continue

            is_modification = rel_id in existing_docs or (
                prev_entry is not None and prev_entry.get("status") == "indexed"
            )
            record = DocumentRecord(
                doc_id=rel_id,
                source_path=str(file_path),
                content=masked_text,
                content_hash=norm_hash,
                mtime_ns=stat.st_mtime_ns,
                size_bytes=stat.st_size,
                pii_redactions=mask_res.redaction_counts,
                metadata={"extension": file_path.suffix.lower()},
            )
            candidate_docs[rel_id] = record
            doc_norm_hashes[rel_id] = norm_hash
            doc_shingles[rel_id] = cand_shingles

            new_manifest[rel_id] = {
                "raw_sha256": raw_sha256,
                "mtime_ns": stat.st_mtime_ns,
                "size_bytes": stat.st_size,
                "status": "indexed",
            }
            if is_modification:
                report.processed_modified.append(rel_id)
            else:
                report.processed_new.append(rel_id)

        return candidate_docs, new_manifest, report

    def build_chunks(self, docs: dict[str, DocumentRecord]) -> list[DocumentChunk]:
        """Chunk all documents deterministically."""
        all_chunks: list[DocumentChunk] = []
        for doc_id in sorted(docs.keys()):
            all_chunks.extend(
                chunk_text(
                    doc_id=doc_id,
                    text=docs[doc_id].content,
                    chunk_size=self.config.chunk_size_chars,
                    overlap=self.config.chunk_overlap_chars,
                )
            )
        return all_chunks
