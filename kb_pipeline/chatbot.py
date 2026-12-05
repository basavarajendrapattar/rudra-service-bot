"""Chatbot runtime with prompt-injection defense, sensitive-data masking, confidence gating, and escalations."""

from __future__ import annotations

import time
from typing import Callable

from .config import PipelineConfig
from .models import ChatResponse, DocumentChunk, ServiceOutageError
from .monitoring import AuditLogger, MetricsCollector
from .retriever import KnowledgeBackend, LocalBM25Backend, synthesize_grounded_answer
from .security import PromptInjectionDetector, SensitiveDataMasker


class ChatbotRuntime:
    """Serves grounded answers from the active KB version while monitoring latency, confidence, and escalations."""

    def __init__(
        self,
        *,
        config: PipelineConfig,
        backend: KnowledgeBackend,
        metrics: MetricsCollector,
        audit: AuditLogger,
        injection_detector: PromptInjectionDetector | None = None,
        masker: SensitiveDataMasker | None = None,
        get_active_snapshot: Callable[[], tuple[str | None, list[DocumentChunk]]],
    ) -> None:
        self.config = config
        self.backend = backend
        self.metrics = metrics
        self.audit = audit
        self.injection_detector = injection_detector or PromptInjectionDetector()
        self.masker = masker or SensitiveDataMasker()
        self._get_active_snapshot = get_active_snapshot

    def answer(self, query: str, *, actor: str = "anonymous", record_telemetry: bool = True) -> ChatResponse:
        """Process a user query against the active KB version."""
        start_ns = time.perf_counter_ns()
        version_id: str | None = None

        # 1. Query-time prompt-injection check
        inj = self.injection_detector.scan(query)
        if inj.is_malicious:
            latency_ms = self._elapsed_ms(start_ns)
            if record_telemetry:
                self.metrics.record_security("prompt_injection_blocked", 1)
                self.metrics.record_query(
                    latency_ms=latency_ms,
                    confidence=0.0,
                    escalated=True,
                    escalation_reason="prompt_injection_blocked",
                    failed=False,
                )
                self.audit.log(
                    event_type="PROMPT_INJECTION_BLOCKED",
                    actor=actor,
                    outcome="blocked",
                    details={"matched_rules": inj.matched_rules, "risk_score": inj.risk_score},
                )
            return ChatResponse(
                query=query,
                answer=(
                    "Your request was blocked by security policy because it appears to "
                    "contain prompt-injection instructions."
                ),
                confidence=0.0,
                escalated=True,
                escalation_reason="prompt_injection_blocked",
                cited_doc_ids=[],
                version_id=None,
                latency_ms=round(latency_ms, 3),
                blocked_injection=True,
                pii_masked=False,
            )

        # 2. Retrieve from active snapshot
        try:
            version_id, chunks = self._get_active_snapshot()
            if version_id is None or not chunks:
                latency_ms = self._elapsed_ms(start_ns)
                if record_telemetry:
                    self.metrics.record_query(
                        latency_ms=latency_ms,
                        confidence=0.0,
                        escalated=True,
                        escalation_reason="empty_knowledge_base",
                        failed=False,
                    )
                return ChatResponse(
                    query=query,
                    answer=(
                        "I do not have an active knowledge base available to answer this "
                        "question. Escalating to a human specialist."
                    ),
                    confidence=0.0,
                    escalated=True,
                    escalation_reason="empty_knowledge_base",
                    cited_doc_ids=[],
                    version_id=version_id,
                    latency_ms=round(latency_ms, 3),
                )

            hits, confidence = self.backend.retrieve(
                query=query,
                chunks=chunks,
                top_k=self.config.top_k_retrieval,
            )
        except ServiceOutageError as exc:
            latency_ms = self._elapsed_ms(start_ns)
            if record_telemetry:
                self.metrics.record_query(
                    latency_ms=latency_ms,
                    confidence=0.0,
                    escalated=True,
                    escalation_reason="service_outage",
                    failed=True,
                    failure_type="service_outage",
                )
                self.metrics.emit_alert(
                    severity="critical",
                    category="service_outage",
                    message=str(exc),
                    details={"version_id": version_id},
                )
            return ChatResponse(
                query=query,
                answer=(
                    "The knowledge service is temporarily unavailable. Your request has "
                    "been escalated to a support engineer."
                ),
                confidence=0.0,
                escalated=True,
                escalation_reason="service_outage",
                cited_doc_ids=[],
                version_id=version_id,
                latency_ms=round(latency_ms, 3),
            )

        # 3. Synthesize grounded answer & check confidence threshold
        raw_answer = synthesize_grounded_answer(query, hits)
        mask_res = self.masker.mask(raw_answer)
        masked_answer = mask_res.masked_text
        if mask_res.had_redactions and record_telemetry:
            self.metrics.record_security(
                "pii_redactions", sum(mask_res.redaction_counts.values())
            )

        cited_doc_ids = list(dict.fromkeys(h.chunk.doc_id for h in hits))

        escalated = False
        escalation_reason: str | None = None
        if not hits or not masked_answer:
            escalated = True
            escalation_reason = "no_relevant_knowledge"
            masked_answer = (
                "I could not find grounded information in the knowledge base for your "
                "question. Escalating to a human agent."
            )
            confidence = 0.0
        elif confidence < self.config.confidence_escalation_threshold:
            escalated = True
            escalation_reason = "low_confidence"
            masked_answer = (
                f"I am not sufficiently confident in this answer (confidence={confidence:.2f}). "
                f"Escalating to a human agent. Closest reference: {masked_answer}"
            )

        latency_ms = self._elapsed_ms(start_ns)
        if record_telemetry:
            self.metrics.record_query(
                latency_ms=latency_ms,
                confidence=confidence,
                escalated=escalated,
                escalation_reason=escalation_reason,
                failed=False,
            )

        return ChatResponse(
            query=query,
            answer=masked_answer,
            confidence=confidence,
            escalated=escalated,
            escalation_reason=escalation_reason,
            cited_doc_ids=cited_doc_ids,
            version_id=version_id,
            latency_ms=round(latency_ms, 3),
            blocked_injection=False,
            pii_masked=mask_res.had_redactions,
        )

    def _elapsed_ms(self, start_ns: int) -> float:
        elapsed = (time.perf_counter_ns() - start_ns) / 1_000_000.0
        if isinstance(self.backend, LocalBM25Backend):
            elapsed += self.backend._simulated_latency_ms
        return elapsed
