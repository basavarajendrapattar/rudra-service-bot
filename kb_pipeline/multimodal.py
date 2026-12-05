"""Multimodal message & attachment analyzer (screenshots, invoices, PDFs, product images)."""

from __future__ import annotations

import concurrent.futures
import time
from typing import Any

from .chatbot import ChatbotRuntime
from .clock import Clock
from .config import PipelineConfig
from .extraction import compare_evidence, extract_entities
from .media import validate_attachment_bytes
from .models import (
    AttachmentAnalysis,
    AttachmentInput,
    AttachmentKind,
    EvidenceConflict,
    ExtractedEntities,
    MultimodalChatResponse,
    UploadExpiredError,
)
from .monitoring import AuditLogger, MetricsCollector
from .ocr import BuiltinOCREngine, OCREngine, OCRResult
from .queue import BackgroundProcessingQueue
from .retention import AttachmentRetentionManager
from .security import PromptInjectionDetector, SensitiveDataMasker


def _humanize_attachment_reason(reason: str) -> str:
    """Convert internal safety/quality codes into clear customer-friendly text."""
    r = (reason or "").strip()
    if r == "unsafe_executable_or_script_signature":
        return "contains unsafe script or executable content"
    if r.startswith("unsafe_pdf_active_content"):
        return "contains active scripts or embedded executable content"
    if r.startswith("magic_bytes_mismatch"):
        return "the file contents do not match its file extension"
    if r.startswith("disallowed_extension"):
        return "unsupported file format"
    if r == "file_too_large":
        return "file exceeds the maximum upload size"
    if r == "empty_file":
        return "the file is empty"
    if r.startswith("contrast_too_low") or r.startswith("image_too_blurry"):
        return "the image appears too blurry or low contrast"
    return r.replace("_", " ")


class MultimodalAnalyzer:
    """Analyses customer messages alongside images and PDFs with OCR, safety checks, queueing, and retention."""

    def __init__(
        self,
        *,
        config: PipelineConfig,
        clock: Clock,
        chatbot: ChatbotRuntime,
        metrics: MetricsCollector,
        audit: AuditLogger,
        ocr_engine: OCREngine | None = None,
        injection_detector: PromptInjectionDetector | None = None,
        masker: SensitiveDataMasker | None = None,
        retention: AttachmentRetentionManager | None = None,
        queue: BackgroundProcessingQueue | None = None,
    ) -> None:
        self.config = config
        self.clock = clock
        self.chatbot = chatbot
        self.metrics = metrics
        self.audit = audit
        self.ocr_engine: OCREngine = ocr_engine or BuiltinOCREngine()
        self.injection_detector = injection_detector or PromptInjectionDetector()
        self.masker = masker or SensitiveDataMasker()
        self.retention = retention or AttachmentRetentionManager(config, clock, audit)
        self.queue = queue or BackgroundProcessingQueue(config, clock, audit, self.masker)

    def analyze(
        self,
        *,
        query: str,
        attachments: list[AttachmentInput] | None = None,
        actor: str = "anonymous",
        allow_background_queue: bool = True,
    ) -> MultimodalChatResponse:
        """Analyze customer message and attachments, queueing if processing exceeds 30s."""
        start_ns = time.perf_counter_ns()
        start_sim_time = self.clock.now()
        attachments = list(attachments or [])

        # Sweep expired uploads automatically
        self.retention.purge_expired(actor="retention_sweeper")

        msg_entities = extract_entities(query)
        masked_query_res = self.masker.mask(query)
        pii_masked = masked_query_res.had_redactions
        if pii_masked:
            self.metrics.record_security(
                "pii_redactions", sum(masked_query_res.redaction_counts.values())
            )

        # 1. Check query itself for prompt injection
        q_inj = self.injection_detector.scan(query)
        if q_inj.is_malicious:
            latency_ms = self._elapsed_ms(start_ns)
            self.metrics.record_security("prompt_injection_blocked", 1)
            self.metrics.record_query(
                latency_ms=latency_ms,
                confidence=0.0,
                escalated=True,
                escalation_reason="prompt_injection_blocked",
            )
            self.audit.log(
                event_type="PROMPT_INJECTION_BLOCKED",
                actor=actor,
                outcome="blocked",
                details={"matched_rules": q_inj.matched_rules, "source": "message"},
            )
            return MultimodalChatResponse(
                query=masked_query_res.masked_text,
                answer=(
                    "Your request was rejected because the message contains prohibited "
                    "prompt-injection instructions."
                ),
                status="rejected",
                confidence=0.0,
                escalated=True,
                escalation_reason="prompt_injection_blocked",
                needs_clarification=False,
                clarification_reasons=[],
                rejected_attachments=[],
                message_entities=msg_entities,
                attachment_analyses=[],
                conflicts=[],
                cited_doc_ids=[],
                version_id=None,
                latency_ms=latency_ms,
                blocked_injection=True,
                pii_masked=pii_masked,
            )

        # 2. Validate safety of all attachments and store safe ones under retention
        rejected_attachments: list[dict[str, str]] = []
        stored_items: list[tuple[AttachmentInput, str, str]] = []  # (att, upload_id, ext)

        for att in attachments:
            is_safe, reject_reason, ext = validate_attachment_bytes(
                att.filename, att.content, self.config
            )
            if not is_safe:
                self.metrics.record_security("unsafe_files_rejected", 1)
                self.audit.log(
                    event_type="UNSAFE_ATTACHMENT_REJECTED",
                    actor=actor,
                    outcome="rejected",
                    details={"reason": reject_reason, "kind": att.kind.value},
                )
                rejected_attachments.append(
                    {"filename": att.filename, "reason": reject_reason or "unsafe_file"}
                )
                continue

            stored = self.retention.store_upload(
                filename=att.filename,
                content=att.content,
                kind=att.kind,
                actor=actor,
            )
            stored_items.append((att, stored.upload_id, ext))

        # If all/any attachments were rejected as unsafe right away and no safe ones remain, reject
        if rejected_attachments and not stored_items:
            latency_ms = self._elapsed_ms(start_ns)
            self.metrics.record_query(
                latency_ms=latency_ms,
                confidence=0.0,
                escalated=False,
            )
            reasons_txt = "; ".join(
                f"{r['filename']} ({_humanize_attachment_reason(r['reason'])})"
                for r in rejected_attachments
            )
            return MultimodalChatResponse(
                query=masked_query_res.masked_text,
                answer=(
                    f"Uploaded file(s) rejected as unsafe: {reasons_txt}. "
                    f"Please upload a valid image (PNG, JPEG, WEBP, or BMP) or a safe PDF."
                ),
                status="rejected",
                confidence=0.0,
                escalated=False,
                escalation_reason=None,
                needs_clarification=True,
                clarification_reasons=["unsafe_file_rejected"],
                rejected_attachments=rejected_attachments,
                message_entities=msg_entities,
                attachment_analyses=[],
                conflicts=[],
                cited_doc_ids=[],
                version_id=None,
                latency_ms=latency_ms,
                pii_masked=pii_masked,
            )

        # 3. Run OCR / extraction with 30-second timeout protection
        ocr_outputs: list[tuple[AttachmentInput, str, str, OCRResult]] = []
        timeout_sec = self.config.sync_processing_timeout_seconds
        accumulated_sim_seconds = 0.0

        for att, upload_id, ext in stored_items:
            remaining = max(
                0.01,
                timeout_sec - ((time.perf_counter_ns() - start_ns) / 1_000_000_000.0),
            )
            timed_out = False
            ocr_res: OCRResult | None = None

            if allow_background_queue:
                executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
                fut = executor.submit(
                    self.ocr_engine.extract,
                    content=att.content,
                    filename=att.filename,
                    ext=ext,
                    kind=att.kind,
                    config=self.config,
                )
                try:
                    ocr_res = fut.result(timeout=remaining)
                except concurrent.futures.TimeoutError:
                    timed_out = True
                    fut.cancel()
                finally:
                    executor.shutdown(wait=False, cancel_futures=True)
            else:
                ocr_res = self.ocr_engine.extract(
                    content=att.content,
                    filename=att.filename,
                    ext=ext,
                    kind=att.kind,
                    config=self.config,
                )

            wall_elapsed = (time.perf_counter_ns() - start_ns) / 1_000_000_000.0
            sim_clock_elapsed = (self.clock.now() - start_sim_time).total_seconds()
            if ocr_res is not None:
                accumulated_sim_seconds += ocr_res.simulated_duration_seconds

            total_effective_elapsed = max(
                wall_elapsed,
                sim_clock_elapsed,
                accumulated_sim_seconds,
            )

            if allow_background_queue and (
                timed_out or total_effective_elapsed > timeout_sec
            ):
                job, notif = self.queue.enqueue(
                    customer_id=actor,
                    query=query,
                    upload_ids=[uid for _, uid, _ in stored_items],
                    attachment_specs=[
                        {"upload_id": uid, "filename": a.filename, "kind": a.kind.value}
                        for a, uid, _ in stored_items
                    ],
                    reason=f"processing_exceeded_{timeout_sec:.0f}s",
                )
                self.metrics.increment_pipeline("multimodal_jobs_queued", 1)
                latency_ms = self._elapsed_ms(start_ns)
                return MultimodalChatResponse(
                    query=masked_query_res.masked_text,
                    answer=notif.message,
                    status="queued",
                    confidence=0.0,
                    escalated=False,
                    escalation_reason=None,
                    needs_clarification=False,
                    clarification_reasons=[],
                    rejected_attachments=rejected_attachments,
                    message_entities=msg_entities,
                    attachment_analyses=[],
                    conflicts=[],
                    cited_doc_ids=[],
                    version_id=None,
                    latency_ms=latency_ms,
                    queued=True,
                    job_id=job.job_id,
                    notification=notif,
                    pii_masked=pii_masked,
                )

            assert ocr_res is not None
            ocr_outputs.append((att, upload_id, ext, ocr_res))

        # 4. Inspect OCR results for hidden prompt injections, quality issues, entities & conflicts
        analyses: list[AttachmentAnalysis] = []
        all_conflicts: list[EvidenceConflict] = []
        clarification_reasons: list[str] = []
        blocked_injection = False
        kb_hints: list[str] = []

        for att, upload_id, ext, ocr_res in ocr_outputs:
            # Scan metadata AND OCR text for hidden instructions
            combined_scan_text = "\n".join([*ocr_res.metadata_texts, ocr_res.text])
            att_inj = self.injection_detector.scan(combined_scan_text)
            if att_inj.is_malicious:
                blocked_injection = True
                self.metrics.record_security("prompt_injection_blocked", 1)
                self.audit.log(
                    event_type="ATTACHMENT_PROMPT_INJECTION_BLOCKED",
                    actor=actor,
                    outcome="blocked",
                    details={
                        "upload_id": upload_id,
                        "kind": att.kind.value,
                        "matched_rules": att_inj.matched_rules,
                    },
                )
                rejected_attachments.append(
                    {
                        "filename": att.filename,
                        "reason": "prompt_injection_hidden_in_attachment",
                    }
                )
                analyses.append(
                    AttachmentAnalysis(
                        upload_id=upload_id,
                        filename=att.filename,
                        kind=att.kind,
                        accepted=False,
                        rejection_reason="prompt_injection_hidden_in_attachment",
                        ocr_confidence=ocr_res.confidence,
                        quality=ocr_res.quality,
                    )
                )
                continue

            # Mask PII/payment info in OCR text before storing or logging
            mask_ocr = self.masker.mask(ocr_res.text)
            if mask_ocr.had_redactions:
                pii_masked = True
                self.metrics.record_security(
                    "pii_redactions", sum(mask_ocr.redaction_counts.values())
                )

            att_entities = extract_entities(ocr_res.text)
            conflicts = compare_evidence(msg_entities, att_entities)
            all_conflicts.extend(conflicts)

            requires_text = att.kind in (
                AttachmentKind.INVOICE,
                AttachmentKind.PDF,
                AttachmentKind.SCREENSHOT,
            )
            low_quality = (not ocr_res.quality.acceptable) or (
                requires_text
                and (
                    not ocr_res.text.strip()
                    or ocr_res.confidence < self.config.min_ocr_confidence
                )
            ) or (
                att.kind == AttachmentKind.PRODUCT_IMAGE
                and bool(ocr_res.text.strip())
                and ocr_res.confidence < self.config.min_ocr_confidence
            )

            if low_quality:
                clarification_reasons.append(
                    f"low_quality_or_unreadable:{att.filename}"
                )
            for c in conflicts:
                clarification_reasons.append(f"{c.field}_conflict")

            analyses.append(
                AttachmentAnalysis(
                    upload_id=upload_id,
                    filename=att.filename,
                    kind=att.kind,
                    accepted=True,
                    ocr_confidence=ocr_res.confidence,
                    quality=ocr_res.quality,
                    extracted_text_masked=mask_ocr.masked_text,
                    entities=att_entities,
                    conflicts=conflicts,
                    low_quality=low_quality,
                )
            )
            if att_entities.product_info or att_entities.error_codes:
                kb_hints.extend(att_entities.product_info)
                kb_hints.extend(att_entities.error_codes)
            elif mask_ocr.masked_text:
                kb_hints.append(mask_ocr.masked_text)

            self.audit.log(
                event_type="ATTACHMENT_ANALYZED",
                actor=actor,
                outcome="low_quality" if low_quality else ("conflict" if conflicts else "ok"),
                details={
                    "upload_id": upload_id,
                    "kind": att.kind.value,
                    "ocr_confidence": ocr_res.confidence,
                    "low_quality": low_quality,
                    "conflicts": [c.description for c in conflicts],
                    "extracted_entities": {
                        "order_ids": att_entities.order_ids,
                        "dates": att_entities.dates,
                        "amounts": [a["raw"] for a in att_entities.amounts],
                        "product_info": att_entities.product_info,
                        "error_codes": att_entities.error_codes,
                    },
                },
            )

        if blocked_injection:
            latency_ms = self._elapsed_ms(start_ns)
            self.metrics.record_query(
                latency_ms=latency_ms,
                confidence=0.0,
                escalated=True,
                escalation_reason="prompt_injection_in_attachment",
            )
            return MultimodalChatResponse(
                query=masked_query_res.masked_text,
                answer=(
                    "Attachment rejected because hidden instructions or prompt-injection "
                    "content were detected inside the file."
                ),
                status="rejected",
                confidence=0.0,
                escalated=True,
                escalation_reason="prompt_injection_in_attachment",
                needs_clarification=False,
                clarification_reasons=[],
                rejected_attachments=rejected_attachments,
                message_entities=msg_entities,
                attachment_analyses=analyses,
                conflicts=all_conflicts,
                cited_doc_ids=[],
                version_id=None,
                latency_ms=latency_ms,
                blocked_injection=True,
                pii_masked=pii_masked,
            )

        # 5. If conflicts, low quality, or unsafe files exist -> ask for clarification / another file
        needs_clarification = bool(
            all_conflicts
            or any(a.low_quality for a in analyses)
            or rejected_attachments
        )

        if needs_clarification:
            parts: list[str] = []
            if rejected_attachments:
                rej_str = ", ".join(
                    f"{r['filename']} ({_humanize_attachment_reason(r['reason'])})"
                    for r in rejected_attachments
                )
                parts.append(f"Rejected unsafe file(s): {rej_str}.")

            for a in analyses:
                if a.low_quality:
                    reason_detail = (
                        ", ".join(dict.fromkeys(_humanize_attachment_reason(r) for r in a.quality.reasons))
                        if a.quality and a.quality.reasons
                        else "no readable text could be extracted from the image"
                    )
                    parts.append(
                        f"I could not read '{a.filename}' clearly ({reason_detail}). "
                        f"Please upload a clearer, sharper image or a PDF document."
                    )

            for c in all_conflicts:
                parts.append(c.description)

            if all_conflicts:
                parts.append(
                    "Please clarify which details are correct or upload the matching document."
                )

            answer = " ".join(parts)
            answer_masked = self.masker.mask(answer).masked_text
            latency_ms = self._elapsed_ms(start_ns)
            self.metrics.record_query(
                latency_ms=latency_ms,
                confidence=0.25,
                escalated=False,
            )
            return MultimodalChatResponse(
                query=masked_query_res.masked_text,
                answer=answer_masked,
                status="needs_clarification",
                confidence=0.25,
                escalated=False,
                escalation_reason=None,
                needs_clarification=True,
                clarification_reasons=list(dict.fromkeys(clarification_reasons)),
                rejected_attachments=rejected_attachments,
                message_entities=msg_entities,
                attachment_analyses=analyses,
                conflicts=all_conflicts,
                cited_doc_ids=[],
                version_id=None,
                latency_ms=latency_ms,
                pii_masked=pii_masked,
            )

        # 6. Combine verified message + extracted product/error concepts to query the active KB
        # Strip specific transaction IDs/dates/amounts so they don't dilute KB topic coverage.
        cleaned_msg_for_kb = self._strip_transaction_literals(
            masked_query_res.masked_text, msg_entities
        )
        combined_query = cleaned_msg_for_kb
        if kb_hints:
            combined_query = f"{cleaned_msg_for_kb} " + " ".join(kb_hints)

        kb_resp = self.chatbot.answer(
            combined_query, actor=actor, record_telemetry=False
        )
        summary_segments: list[str] = []
        for a in analyses:
            found_bits: list[str] = []
            if a.entities.order_ids:
                found_bits.append(f"Order {', '.join(a.entities.order_ids)}")
            if a.entities.dates:
                found_bits.append(f"Date {', '.join(a.entities.dates)}")
            if a.entities.amounts:
                amt_txt = ", ".join(
                    x["raw"] if ":" in x["raw"] else f"Amount {x['raw']}"
                    for x in a.entities.amounts
                )
                found_bits.append(amt_txt)
            if a.entities.product_info:
                found_bits.append(f"Product {', '.join(a.entities.product_info)}")
            if a.entities.error_codes:
                found_bits.append(f"Error {', '.join(a.entities.error_codes)}")
            if found_bits:
                summary_segments.append(
                    f"Details found in {a.filename}: {' · '.join(found_bits)}."
                )

        final_answer_raw = (
            (" ".join(summary_segments) + " " + kb_resp.answer).strip()
            if summary_segments
            else kb_resp.answer
        )
        final_mask = self.masker.mask(final_answer_raw)
        if final_mask.had_redactions:
            pii_masked = True

        latency_ms = self._elapsed_ms(start_ns)
        self.metrics.record_query(
            latency_ms=latency_ms,
            confidence=kb_resp.confidence,
            escalated=kb_resp.escalated,
            escalation_reason=kb_resp.escalation_reason,
            failed=(kb_resp.escalation_reason == "service_outage"),
            failure_type="service_outage" if kb_resp.escalation_reason == "service_outage" else None,
        )

        return MultimodalChatResponse(
            query=masked_query_res.masked_text,
            answer=final_mask.masked_text,
            status="escalated" if kb_resp.escalated else "completed",
            confidence=kb_resp.confidence,
            escalated=kb_resp.escalated,
            escalation_reason=kb_resp.escalation_reason,
            needs_clarification=False,
            clarification_reasons=[],
            rejected_attachments=[],
            message_entities=msg_entities,
            attachment_analyses=analyses,
            conflicts=[],
            cited_doc_ids=kb_resp.cited_doc_ids,
            version_id=kb_resp.version_id,
            latency_ms=latency_ms,
            pii_masked=pii_masked,
        )

    def process_background_jobs(self) -> list[dict[str, Any]]:
        """Process queued background jobs and notify customers upon completion or failure."""
        self.retention.purge_expired(actor="retention_sweeper")
        processed: list[dict[str, Any]] = []
        for job in self.queue.list_jobs(status="queued"):
            try:
                loaded_attachments: list[AttachmentInput] = []
                for spec in job.attachment_specs:
                    uid = spec["upload_id"]
                    rec, content = self.retention.get_upload_bytes(uid)
                    loaded_attachments.append(
                        AttachmentInput(
                            filename=spec["filename"],
                            content=content,
                            kind=AttachmentKind(spec["kind"]),
                        )
                    )

                # Re-run analysis synchronously inside worker without re-queueing
                resp = self._analyze_loaded_background(
                    query=job.query_masked,
                    attachments=loaded_attachments,
                    upload_ids=job.upload_ids,
                    actor=job.customer_id,
                )
                payload = {
                    "status": resp.status,
                    "answer": resp.answer,
                    "needs_clarification": resp.needs_clarification,
                    "conflicts": [c.description for c in resp.conflicts],
                    "cited_doc_ids": resp.cited_doc_ids,
                }
                _, notif = self.queue.mark_completed(
                    job.job_id, payload, resp.answer
                )
                processed.append(
                    {"job_id": job.job_id, "status": "completed", "notification": notif}
                )
            except UploadExpiredError as exc:
                _, notif = self.queue.mark_failed(job.job_id, str(exc))
                processed.append(
                    {"job_id": job.job_id, "status": "failed", "notification": notif}
                )
            except Exception as exc:
                _, notif = self.queue.mark_failed(job.job_id, str(exc))
                processed.append(
                    {"job_id": job.job_id, "status": "failed", "notification": notif}
                )
        return processed

    def _analyze_loaded_background(
        self,
        *,
        query: str,
        attachments: list[AttachmentInput],
        upload_ids: list[str],
        actor: str,
    ) -> MultimodalChatResponse:
        # Execute without triggering timeout re-queue or duplicate upload storage
        msg_entities = extract_entities(query)
        analyses: list[AttachmentAnalysis] = []
        all_conflicts: list[EvidenceConflict] = []
        clarification_reasons: list[str] = []
        kb_hints: list[str] = []

        for att, uid in zip(attachments, upload_ids):
            ext = "." + att.filename.rsplit(".", 1)[-1].lower() if "." in att.filename else ""
            ocr_res = self.ocr_engine.extract(
                content=att.content,
                filename=att.filename,
                ext=ext,
                kind=att.kind,
                config=self.config,
            )
            combined_scan = "\n".join([*ocr_res.metadata_texts, ocr_res.text])
            if self.injection_detector.scan(combined_scan).is_malicious:
                return MultimodalChatResponse(
                    query=query,
                    answer="Attachment rejected due to hidden prompt-injection instructions.",
                    status="rejected",
                    confidence=0.0,
                    escalated=True,
                    escalation_reason="prompt_injection_in_attachment",
                    needs_clarification=False,
                    clarification_reasons=[],
                    rejected_attachments=[{"filename": att.filename, "reason": "prompt_injection_hidden_in_attachment"}],
                    message_entities=msg_entities,
                    attachment_analyses=[],
                    conflicts=[],
                    cited_doc_ids=[],
                    version_id=None,
                    latency_ms=0.0,
                    blocked_injection=True,
                )

            masked_ocr = self.masker.mask(ocr_res.text).masked_text
            att_entities = extract_entities(ocr_res.text)
            conflicts = compare_evidence(msg_entities, att_entities)
            all_conflicts.extend(conflicts)
            low_q = not ocr_res.quality.acceptable or (
                att.kind in (AttachmentKind.INVOICE, AttachmentKind.PDF, AttachmentKind.SCREENSHOT)
                and (not ocr_res.text.strip() or ocr_res.confidence < self.config.min_ocr_confidence)
            )
            if low_q:
                clarification_reasons.append(f"low_quality_or_unreadable:{att.filename}")
            analyses.append(
                AttachmentAnalysis(
                    upload_id=uid,
                    filename=att.filename,
                    kind=att.kind,
                    accepted=True,
                    ocr_confidence=ocr_res.confidence,
                    quality=ocr_res.quality,
                    extracted_text_masked=masked_ocr,
                    entities=att_entities,
                    conflicts=conflicts,
                    low_quality=low_q,
                )
            )
            if att_entities.product_info or att_entities.error_codes:
                kb_hints.extend(att_entities.product_info)
                kb_hints.extend(att_entities.error_codes)
            elif masked_ocr:
                kb_hints.append(masked_ocr)

        if all_conflicts or any(a.low_quality for a in analyses):
            msgs = [c.description for c in all_conflicts]
            for a in analyses:
                if a.low_quality:
                    msgs.append(f"File '{a.filename}' has low quality; please upload a clearer file.")
            return MultimodalChatResponse(
                query=query,
                answer=" ".join(msgs),
                status="needs_clarification",
                confidence=0.25,
                escalated=False,
                escalation_reason=None,
                needs_clarification=True,
                clarification_reasons=clarification_reasons,
                rejected_attachments=[],
                message_entities=msg_entities,
                attachment_analyses=analyses,
                conflicts=all_conflicts,
                cited_doc_ids=[],
                version_id=None,
                latency_ms=0.0,
            )

        cleaned_q = self._strip_transaction_literals(query, msg_entities)
        kb_resp = self.chatbot.answer(
            f"{cleaned_q} " + " ".join(kb_hints), actor=actor
        )
        return MultimodalChatResponse(
            query=query,
            answer=self.masker.mask(kb_resp.answer).masked_text,
            status="escalated" if kb_resp.escalated else "completed",
            confidence=kb_resp.confidence,
            escalated=kb_resp.escalated,
            escalation_reason=kb_resp.escalation_reason,
            needs_clarification=False,
            clarification_reasons=[],
            rejected_attachments=[],
            message_entities=msg_entities,
            attachment_analyses=analyses,
            conflicts=[],
            cited_doc_ids=kb_resp.cited_doc_ids,
            version_id=kb_resp.version_id,
            latency_ms=kb_resp.latency_ms,
        )

    @staticmethod
    def _strip_transaction_literals(text: str, entities: ExtractedEntities) -> str:
        """Remove specific transaction IDs, amounts, and dates before KB topic retrieval."""
        import re as _re

        cleaned = text
        for oid in entities.order_ids:
            cleaned = cleaned.replace(oid, " ").replace(oid.lower(), " ")
        for amt in entities.amounts:
            cleaned = cleaned.replace(amt["raw"], " ")
        # Strip month-name and numeric date expressions
        cleaned = _re.sub(
            r"\b(?:jan|january|feb|february|mar|march|apr|april|may|jun|june|"
            r"jul|july|aug|august|sep|sept|september|oct|october|nov|november|"
            r"dec|december)\s+\d{1,2},?\s+(?:19|20)\d{2}\b",
            " ",
            cleaned,
            flags=_re.IGNORECASE,
        )
        cleaned = _re.sub(r"\b\d+(?:[-/]\d+)*(?:\.\d+)?\b", " ", cleaned)
        cleaned = _re.sub(r"\s+", " ", cleaned).strip()
        return cleaned or text

    @staticmethod
    def _elapsed_ms(start_ns: int) -> float:
        return round((time.perf_counter_ns() - start_ns) / 1_000_000.0, 3)
