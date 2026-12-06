"""Unified production orchestrator for KB updates, quality gates, scheduling, security, and monitoring."""

from __future__ import annotations

from dataclasses import dataclass
import os
import secrets
from typing import Any

from .ai_orchestrator import AIOrchestrator
from .chatbot import ChatbotRuntime
from .clock import Clock, SystemClock
from .commerce import CommerceService
from .config import PipelineConfig
from .db import Database, decode_json_field, hash_token
from .ingestion import DocumentIngestor
from .orgs import DEFAULT_ECOMMERCE_ORG_ID, OrganizationManager
from .llm import LLMGenerator, OptionalHTTPLLMGenerator
from .models import (
    AccessDeniedError,
    AttachmentInput,
    ChatResponse,
    CustomerNotification,
    DocumentChunk,
    DocumentRecord,
    EvalCase,
    HealthCheckResult,
    IngestionReport,
    MaintenanceWindowError,
    MultimodalChatResponse,
    QualityReport,
    ServiceOutageError,
    VersionError,
    VersionRecord,
    VersionStatus,
)
from .monitoring import AuditLogger, MetricsCollector
from .multimodal import MultimodalAnalyzer
from .multilingual import (
    MultilingualChatEngine,
    MultilingualChatResponse,
    SessionSnapshot,
)
from .ocr import BuiltinOCREngine, OCREngine
from .quality import QualityEvaluator
from .queue import BackgroundProcessingQueue, QueuedJob
from .rag import (
    ClaimVerificationResult,
    RAGAnswer,
    RAGDocument,
    RAGKnowledgeAssistant,
)
from .retention import AttachmentRetentionManager, StoredUpload
from .retriever import KnowledgeBackend, LocalBM25Backend
from .sentiment import (
    ConversationState,
    EscalationRecord,
    SentimentChatOutcome,
    SentimentEscalationEngine,
)
from .tickets import (
    BusinessHoursConfig,
    ConversationTurn,
    SLAPolicy,
    SupportAgent,
    Ticket,
    TicketCreationResult,
    TicketStatus,
    TicketWorkflowManager,
)
from .scheduler import RetryStatus, UpdateScheduler
from .security import (
    AccessController,
    AuthContext,
    Permission,
    PromptInjectionDetector,
    Role,
    SensitiveDataMasker,
)
from .versioning import VersionManager


@dataclass
class UpdateOutcome:
    """Result of running an update cycle."""

    status: str  # "no_changes" | "rejected" | "pending_maintenance" | "activated" | "failed_retry_scheduled" | "failed_permanently"
    ingestion: IngestionReport | None = None
    version: VersionRecord | None = None
    quality: QualityReport | None = None
    retry_delay_minutes: int | None = None
    error: str | None = None


@dataclass
class TickReport:
    """Summary of a scheduler tick evaluation."""

    timestamp: str
    in_maintenance_window: bool
    scheduled_update_ran: bool = False
    retry_ran: bool = False
    update_outcome: UpdateOutcome | None = None
    activated_pending_version: str | None = None
    health_check: HealthCheckResult | None = None


class KnowledgeBasePipeline:
    """End-to-end production pipeline for updating, securing, evaluating, and monitoring a chatbot KB."""

    def __init__(
        self,
        config: PipelineConfig,
        *,
        clock: Clock | None = None,
        backend: KnowledgeBackend | None = None,
        eval_cases: list[EvalCase] | None = None,
        ocr_engine: OCREngine | None = None,
        sla_policy: SLAPolicy | None = None,
        business_hours: BusinessHoursConfig | None = None,
        llm_generator: LLMGenerator | None = None,
    ) -> None:
        self.config = config
        self.clock: Clock = clock or SystemClock()
        self.backend: KnowledgeBackend = backend or LocalBM25Backend()
        self.eval_cases: list[EvalCase] = list(eval_cases or [])
        effective_llm = llm_generator or OptionalHTTPLLMGenerator.from_env()
        self.ocr_engine: OCREngine = ocr_engine or BuiltinOCREngine(llm_generator=effective_llm)

        config.state_dir.mkdir(parents=True, exist_ok=True)
        secret_path = config.state_dir / ".session_secret"
        if secret_path.exists():
            session_secret = secret_path.read_text(encoding="utf-8").strip()
        else:
            session_secret = secrets.token_hex(32)
            secret_path.write_text(session_secret, encoding="utf-8")
            try:
                os.chmod(secret_path, 0o600)
            except OSError:
                pass

        self.access = AccessController(
            require_tokens=config.require_tokens,
            session_secret=session_secret,
        )
        self.db = Database(config.state_dir / "rudra.db")
        self.orgs = OrganizationManager(self.db, config.workspace_dir, self.clock)
        self.commerce = CommerceService(self.db, self.orgs, self.clock)
        self._hydrate_principals_from_db()
        self.injection_detector = PromptInjectionDetector()
        self.masker = SensitiveDataMasker()
        self.metrics = MetricsCollector(self.clock)
        self.audit = AuditLogger(config.audit_log_path, self.clock, self.masker)

        self.ingestor = DocumentIngestor(
            config=config,
            clock=self.clock,
            injection_detector=self.injection_detector,
            masker=self.masker,
        )
        self.versions = VersionManager(config=config, clock=self.clock)
        self.evaluator = QualityEvaluator(
            config=config,
            backend=self.backend,
            masker=self.masker,
        )
        self.scheduler = UpdateScheduler(config=config, clock=self.clock)
        self.chatbot = ChatbotRuntime(
            config=config,
            backend=self.backend,
            metrics=self.metrics,
            audit=self.audit,
            injection_detector=self.injection_detector,
            masker=self.masker,
            get_active_snapshot=self._get_active_snapshot_for_chat,
        )
        self.retention = AttachmentRetentionManager(
            config=config,
            clock=self.clock,
            audit=self.audit,
        )
        self.queue = BackgroundProcessingQueue(
            config=config,
            clock=self.clock,
            audit=self.audit,
            masker=self.masker,
        )
        self.multimodal = MultimodalAnalyzer(
            config=config,
            clock=self.clock,
            chatbot=self.chatbot,
            metrics=self.metrics,
            audit=self.audit,
            ocr_engine=self.ocr_engine,
            injection_detector=self.injection_detector,
            masker=self.masker,
            retention=self.retention,
            queue=self.queue,
        )
        self.tickets = TicketWorkflowManager(
            state_dir=config.state_dir,
            clock=self.clock,
            metrics=self.metrics,
            audit=self.audit,
            masker=self.masker,
            sla_policy=sla_policy,
            business_hours=business_hours,
        )
        self.rag = RAGKnowledgeAssistant(
            clock=self.clock,
            metrics=self.metrics,
            audit=self.audit,
            injection_detector=self.injection_detector,
            masker=self.masker,
            min_confidence=config.confidence_escalation_threshold,
            llm_generator=effective_llm,
        )
        self.sentiment_engine = SentimentEscalationEngine(
            state_dir=config.state_dir,
            clock=self.clock,
            metrics=self.metrics,
            audit=self.audit,
            masker=self.masker,
            business_hours=self.tickets.business_hours,
        )
        self.multilingual = MultilingualChatEngine(
            config=config,
            clock=self.clock,
            metrics=self.metrics,
            audit=self.audit,
            masker=self.masker,
            kb_answer_fn=self._multilingual_kb_lookup,
        )
        self.ai = AIOrchestrator(
            db=self.db,
            orgs=self.orgs,
            commerce=self.commerce,
            clock=self.clock,
            masker=self.masker,
            rag_assistant=self.rag,
            ticket_manager=self.tickets,
        )

    def close(self) -> None:
        """Close backing database resources cleanly."""
        self.db.close()

    def _authorize(self, auth: AuthContext | None, permission: Permission) -> AuthContext:
        try:
            return self.access.authorize(auth, permission)
        except AccessDeniedError as exc:
            actor = auth.user_id if auth and auth.user_id else "unauthenticated"
            self.metrics.record_security("unauthorized_access", 1)
            self.metrics.emit_alert(
                severity="warning",
                category="unauthorized_access",
                message=str(exc),
                details={"permission": permission.value, "actor": actor},
            )
            self.audit.log(
                event_type="ACCESS_DENIED",
                actor=actor,
                outcome="denied",
                details={"permission": permission.value, "reason": str(exc)},
            )
            raise

    def _hydrate_principals_from_db(self) -> None:
        rows = self.db.query_all(
            "SELECT org_id, user_id, role, token_digest FROM users WHERE is_active = 1"
        )
        for row in rows:
            try:
                self.access.register_principal_digest(
                    row["user_id"],
                    Role(row["role"]),
                    row["token_digest"],
                    org_id=row["org_id"],
                )
            except ValueError:
                pass

    def register_user(
        self,
        *,
        admin_auth: AuthContext | None,
        user_id: str,
        role: Role,
        token: str,
        org_id: str | None = None,
        display_name: str = "",
        email: str = "",
    ) -> None:
        """Register an API principal scoped to an organization (requires ADMIN)."""
        caller = self._authorize(admin_auth, Permission.CONFIGURE)
        target_org = org_id or caller.org_id or "org-store"
        self.orgs.assert_tenant_scope(caller.org_id or "org-store", target_org)
        self.access.register_principal(user_id, role, token, org_id=target_org)
        now = self.clock.now().isoformat()
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO users (org_id, user_id, role, token_digest, display_name, email, is_active, created_at)
                VALUES (?, ?, ?, ?, ?, ?, 1, ?)
                ON CONFLICT(org_id, user_id) DO UPDATE SET
                  role = excluded.role,
                  token_digest = excluded.token_digest,
                  display_name = COALESCE(NULLIF(excluded.display_name, ''), users.display_name),
                  email = COALESCE(NULLIF(excluded.email, ''), users.email),
                  is_active = 1
                """,
                (target_org, user_id, role.value, hash_token(token), display_name, email, now),
            )
        self.audit.log(
            event_type="PRINCIPAL_REGISTERED",
            actor=caller.user_id,
            outcome="success",
            details={"target_user": user_id, "role": role.value, "org_id": target_org},
        )

    def set_eval_cases(self, auth: AuthContext | None, cases: list[EvalCase]) -> None:
        """Update the golden quality evaluation test suite."""
        caller = self._authorize(auth, Permission.CONFIGURE)
        self.eval_cases = list(cases)
        self.audit.log(
            event_type="EVAL_CASES_UPDATED",
            actor=caller.user_id,
            outcome="success",
            details={"count": len(self.eval_cases)},
        )

    def _get_active_snapshot_for_chat(self) -> tuple[str | None, list[DocumentChunk]]:
        active_id = self.versions.get_active_version_id()
        if active_id is None:
            return None, []
        _, chunks, _ = self.versions.load_snapshot(active_id)
        return active_id, chunks

    def _load_active_baseline(
        self,
    ) -> tuple[
        str | None,
        dict[str, DocumentRecord],
        dict[str, dict[str, Any]],
        QualityReport | None,
    ]:
        active_id = self.versions.get_active_version_id()
        if active_id is None:
            return None, {}, {}, None
        rec = self.versions.get_version_record(active_id)
        docs, _, manifest = self.versions.load_snapshot(active_id)
        return active_id, docs, manifest, rec.quality_report

    def run_update(
        self,
        auth: AuthContext | None,
        *,
        activate_if_in_window: bool = True,
        force_if_no_changes: bool = False,
    ) -> UpdateOutcome:
        """Run incremental ingestion -> staging -> quality tests -> (maintenance-gated) activation.

        Transient failures (e.g., ServiceOutageError) trigger the 15, 30, 60 minute retry schedule.
        """
        caller = self._authorize(auth, Permission.STAGE)

        try:
            (
                active_id,
                existing_docs,
                prev_manifest,
                baseline_quality,
            ) = self._load_active_baseline()

            candidate_docs, new_manifest, ing_report = self.ingestor.ingest(
                existing_docs=existing_docs,
                previous_manifest=prev_manifest,
            )

            # Update ingestion metrics
            self.metrics.increment_pipeline(
                "docs_processed_new", len(ing_report.processed_new)
            )
            self.metrics.increment_pipeline(
                "docs_processed_modified", len(ing_report.processed_modified)
            )
            self.metrics.increment_pipeline(
                "docs_skipped_unchanged", len(ing_report.skipped_unchanged)
            )
            self.metrics.increment_pipeline(
                "duplicates_detected",
                len(ing_report.duplicates_exact) + len(ing_report.duplicates_near),
            )
            self.metrics.increment_pipeline(
                "files_quarantined", len(ing_report.quarantined)
            )
            if ing_report.pii_redactions_total:
                self.metrics.record_security(
                    "pii_redactions", sum(ing_report.pii_redactions_total.values())
                )

            for qf in ing_report.quarantined:
                if qf.reason == "prompt_injection_detected":
                    self.metrics.record_security("prompt_injection_blocked", 1)
                self.audit.log(
                    event_type="FILE_QUARANTINED",
                    actor=caller.user_id,
                    outcome="quarantined",
                    details={
                        "original_path": qf.original_path,
                        "reason": qf.reason,
                        "details": qf.details,
                        "sha256": qf.sha256,
                    },
                )

            if not ing_report.has_changes and not force_if_no_changes:
                self.scheduler.record_success()
                self.audit.log(
                    event_type="UPDATE_NO_CHANGES",
                    actor=caller.user_id,
                    outcome="skipped",
                    details={
                        "skipped_unchanged": len(ing_report.skipped_unchanged),
                        "duplicates_exact": len(ing_report.duplicates_exact),
                        "duplicates_near": len(ing_report.duplicates_near),
                        "quarantined": len(ing_report.quarantined),
                    },
                )
                return UpdateOutcome(status="no_changes", ingestion=ing_report)

            chunks = self.ingestor.build_chunks(candidate_docs)
            staged_rec = self.versions.create_staged_version(
                docs=candidate_docs,
                chunks=chunks,
                source_manifest=new_manifest,
                parent_version_id=active_id,
            )

            # Index snapshot in backend (can raise ServiceOutageError)
            try:
                self.backend.index_snapshot(staged_rec.version_id, candidate_docs, chunks)
            except Exception as exc:
                self.versions.mark_version_failed(staged_rec.version_id, str(exc))
                raise

            # Pre-activation quality tests
            quality_report = self.evaluator.evaluate(
                version_id=staged_rec.version_id,
                chunks=chunks,
                eval_cases=self.eval_cases,
                baseline_report=baseline_quality,
            )
            updated_rec = self.versions.record_quality_result(
                staged_rec.version_id, quality_report
            )

            if not quality_report.approved:
                self.metrics.increment_pipeline("quality_gates_rejected", 1)
                self.metrics.record_failure("quality_gate_rejected")
                self.scheduler.record_success()
                self.audit.log(
                    event_type="UPDATE_REJECTED_QUALITY",
                    actor=caller.user_id,
                    outcome="rejected",
                    details={
                        "version_id": updated_rec.version_id,
                        "accuracy": quality_report.accuracy,
                        "grounding": quality_report.grounding,
                        "reasons": quality_report.rejection_reasons,
                    },
                )
                return UpdateOutcome(
                    status="rejected",
                    ingestion=ing_report,
                    version=updated_rec,
                    quality=quality_report,
                )

            self.metrics.increment_pipeline("quality_gates_passed", 1)
            self.scheduler.record_success()
            self.audit.log(
                event_type="UPDATE_APPROVED",
                actor=caller.user_id,
                outcome="approved",
                details={
                    "version_id": updated_rec.version_id,
                    "accuracy": quality_report.accuracy,
                    "grounding": quality_report.grounding,
                },
            )

            if activate_if_in_window and self.config.is_in_maintenance_window(
                self.clock.now()
            ):
                activated = self._do_activate(updated_rec.version_id, caller.user_id)
                return UpdateOutcome(
                    status="activated",
                    ingestion=ing_report,
                    version=activated,
                    quality=quality_report,
                )

            return UpdateOutcome(
                status="pending_maintenance",
                ingestion=ing_report,
                version=updated_rec,
                quality=quality_report,
            )

        except (ServiceOutageError, OSError, RuntimeError) as exc:
            self.metrics.record_failure("update_failed")
            retry_status, delay_min = self.scheduler.record_failure(str(exc))
            if delay_min is not None:
                self.metrics.increment_pipeline("retries_scheduled", 1)
                self.metrics.emit_alert(
                    severity="warning",
                    category="update_retry_scheduled",
                    message=f"Update failed ({exc}); retry #{retry_status.retry_attempt} scheduled in {delay_min} minutes",
                    details={
                        "retry_attempt": retry_status.retry_attempt,
                        "delay_minutes": delay_min,
                        "next_retry_at": retry_status.next_retry_at,
                    },
                )
                self.audit.log(
                    event_type="UPDATE_FAILED_RETRY_SCHEDULED",
                    actor=caller.user_id,
                    outcome="failed",
                    details={
                        "error": str(exc),
                        "retry_attempt": retry_status.retry_attempt,
                        "delay_minutes": delay_min,
                        "next_retry_at": retry_status.next_retry_at,
                    },
                )
                return UpdateOutcome(
                    status="failed_retry_scheduled",
                    retry_delay_minutes=delay_min,
                    error=str(exc),
                )

            self.metrics.emit_alert(
                severity="critical",
                category="update_failed_permanently",
                message=f"Update failed permanently after exhausting retries: {exc}",
                details={"error": str(exc)},
            )
            self.audit.log(
                event_type="UPDATE_FAILED_PERMANENTLY",
                actor=caller.user_id,
                outcome="failed",
                details={"error": str(exc)},
            )
            return UpdateOutcome(
                status="failed_permanently",
                retry_delay_minutes=None,
                error=str(exc),
            )

    def _do_activate(self, version_id: str, actor: str) -> VersionRecord:
        activated = self.versions.activate_version(version_id)
        self.metrics.increment_pipeline("updates_activated", 1)
        self.audit.log(
            event_type="VERSION_ACTIVATED",
            actor=actor,
            outcome="success",
            details={
                "version_id": activated.version_id,
                "parent_version_id": activated.parent_version_id,
                "doc_count": activated.doc_count,
                "chunk_count": activated.chunk_count,
            },
        )
        return activated

    def activate_version(
        self,
        auth: AuthContext | None,
        version_id: str | None = None,
    ) -> VersionRecord:
        """Activate a specific approved version or the pending approved version (maintenance-window enforced)."""
        caller = self._authorize(auth, Permission.ACTIVATE)
        now = self.clock.now()
        if not self.config.is_in_maintenance_window(now):
            self.audit.log(
                event_type="ACTIVATION_BLOCKED_MAINTENANCE_WINDOW",
                actor=caller.user_id,
                outcome="rejected",
                details={
                    "timestamp": now.isoformat(),
                    "window": f"{self.config.maintenance_window_start_utc}-{self.config.maintenance_window_end_utc}",
                },
            )
            raise MaintenanceWindowError(
                f"Cannot activate update outside maintenance window "
                f"({self.config.maintenance_window_start_utc}-"
                f"{self.config.maintenance_window_end_utc} UTC)"
            )

        target_id = version_id or self.versions.get_pending_version_id()
        if target_id is None:
            raise VersionError("No approved pending version to activate")
        return self._do_activate(target_id, caller.user_id)

    def rollback(
        self,
        auth: AuthContext | None,
        *,
        target_version_id: str | None = None,
        reason: str = "manual_rollback",
    ) -> VersionRecord:
        """Manually roll back to the previous or specified valid version."""
        caller = self._authorize(auth, Permission.ROLLBACK)
        from_rec, to_rec = self.versions.rollback(
            target_version_id=target_version_id,
            reason=reason,
        )
        self.metrics.increment_pipeline("rollbacks_manual", 1)
        self.audit.log(
            event_type="VERSION_ROLLED_BACK",
            actor=caller.user_id,
            outcome="success",
            details={
                "from_version": from_rec.version_id if from_rec else None,
                "to_version": to_rec.version_id,
                "reason": reason,
            },
        )
        return to_rec

    def run_health_check(self, auth: AuthContext | None) -> HealthCheckResult:
        """Run health checks and auto-rollback if a failure occurs within 5 minutes of activation."""
        caller = self._authorize(auth, Permission.RUN_HEALTH_CHECK)
        now = self.clock.now()
        active_id = self.versions.get_active_version_id()

        checks: dict[str, bool] = {}
        details: dict[str, Any] = {}

        # 1. Backend service health
        try:
            backend_ok, backend_info = self.backend.check_health()
        except ServiceOutageError as exc:
            backend_ok = False
            backend_info = {"error": str(exc)}
        checks["backend_available"] = backend_ok
        details["backend"] = backend_info

        # 2. Snapshot integrity & probe retrieval
        snapshot_ok = True
        probe_ok = True
        if active_id is not None:
            try:
                _, chunks, _ = self.versions.load_snapshot(active_id)
                if chunks:
                    probe_query = (
                        self.eval_cases[0].query
                        if self.eval_cases
                        else " ".join(chunks[0].tokens[:3]) or "health"
                    )
                    self.backend.retrieve(probe_query, chunks, 1)
            except ServiceOutageError as exc:
                probe_ok = False
                details["probe_error"] = str(exc)
            except Exception as exc:
                snapshot_ok = False
                details["snapshot_error"] = str(exc)
        checks["snapshot_integrity"] = snapshot_ok
        checks["retrieval_probe"] = probe_ok

        # 3. Latency & error rate SLAs
        summary = self.metrics.summary()
        recent_err_rate = summary["failures"]["recent_query_error_rate"]
        sim_latency = float(backend_info.get("simulated_latency_ms", 0.0)) if isinstance(backend_info, dict) else 0.0
        latency_ok = (
            summary["latency_ms"]["p95"] <= self.config.max_health_latency_ms
            and sim_latency <= self.config.max_health_latency_ms
        )
        error_rate_ok = recent_err_rate <= self.config.max_error_rate_for_health
        checks["latency_sla"] = latency_ok
        checks["error_rate_sla"] = error_rate_ok
        details["recent_error_rate"] = recent_err_rate

        healthy = all(checks.values())
        auto_rolled_back = False
        rolled_back_to: str | None = None

        watch_until = self.versions.get_post_activation_watch_until()
        in_watch_window = watch_until is not None and now <= watch_until

        if healthy:
            if watch_until is not None and now > watch_until:
                self.versions.clear_post_activation_watch()
        else:
            self.metrics.record_failure("health_check_failed")
            if in_watch_window and active_id is not None:
                try:
                    from_rec, to_rec = self.versions.rollback(
                        reason="health_check_failed_within_5m"
                    )
                    auto_rolled_back = True
                    rolled_back_to = to_rec.version_id
                    self.metrics.increment_pipeline("rollbacks_auto", 1)
                    self.metrics.emit_alert(
                        severity="critical",
                        category="auto_rollback",
                        message=(
                            f"Health check failed within {self.config.health_check_window_minutes}m "
                            f"of activating {active_id}; automatically rolled back to {to_rec.version_id}"
                        ),
                        details={"checks": checks, "details": details},
                    )
                    self.audit.log(
                        event_type="AUTO_ROLLBACK",
                        actor=caller.user_id,
                        outcome="rolled_back",
                        details={
                            "from_version": from_rec.version_id if from_rec else active_id,
                            "to_version": to_rec.version_id,
                            "checks": checks,
                        },
                    )
                except VersionError as exc:
                    details["auto_rollback_error"] = str(exc)
                    self.metrics.emit_alert(
                        severity="critical",
                        category="health_check_failed",
                        message=f"Health check failed for {active_id}, rollback unavailable: {exc}",
                        details={"checks": checks},
                    )
            else:
                self.metrics.emit_alert(
                    severity="critical",
                    category="health_check_failed",
                    message=f"Health check failed for active version {active_id}",
                    details={"checks": checks, "in_5m_watch_window": in_watch_window},
                )

        return HealthCheckResult(
            healthy=healthy,
            checked_at=now.isoformat(),
            active_version_id=self.versions.get_active_version_id(),
            checks=checks,
            details=details,
            auto_rolled_back=auto_rolled_back,
            rolled_back_to=rolled_back_to,
        )

    def tick(self, auth: AuthContext | None) -> TickReport:
        """Advance scheduler: run due scheduled/retry updates, activate pending inside window, and run health check."""
        caller = self._authorize(auth, Permission.ACTIVATE)
        now = self.clock.now()
        in_window = self.config.is_in_maintenance_window(now)
        report = TickReport(
            timestamp=now.isoformat(),
            in_maintenance_window=in_window,
        )

        # 1. Activate any previously approved pending version once inside maintenance window
        pending_id = self.versions.get_pending_version_id()
        if pending_id is not None and in_window:
            activated = self._do_activate(pending_id, caller.user_id)
            report.activated_pending_version = activated.version_id

        # 2. Due retry takes priority over fresh daily schedule
        if self.scheduler.is_retry_due():
            report.retry_ran = True
            report.update_outcome = self.run_update(
                caller, activate_if_in_window=True
            )
        elif self.scheduler.is_scheduled_run_due():
            self.scheduler.mark_scheduled_triggered()
            report.scheduled_update_ran = True
            report.update_outcome = self.run_update(
                caller, activate_if_in_window=True
            )

        # 3. Activate if the scheduled/retry update produced an approved pending version
        pending_after = self.versions.get_pending_version_id()
        if pending_after is not None and in_window:
            activated = self._do_activate(pending_after, caller.user_id)
            report.activated_pending_version = activated.version_id

        # 4. Run health check if an active version exists
        if self.versions.get_active_version_id() is not None:
            report.health_check = self.run_health_check(caller)

        # 5. Sweep expired uploaded customer files per retention policy
        self.retention.purge_expired(actor=caller.user_id)

        # 6. Evaluate SLAs (75% warning, breach auto-escalation) & route queued tickets
        self.tickets.evaluate_slas_and_route(actor=caller.user_id)

        # 7. Auto-escalate negative conversations unresolved > 15 minutes
        self.sentiment_engine.evaluate_unresolved_conversations()

        # 8. End sessions inactive > 30 minutes and expire > 24h summaries
        self.multilingual.sweep_sessions()

        return report

    def query(
        self,
        query_text: str,
        *,
        auth: AuthContext | None = None,
    ) -> ChatResponse:
        """Answer a user query through the secured chatbot runtime."""
        if self.config.require_auth_for_queries or auth is not None:
            caller = self._authorize(auth, Permission.QUERY)
            actor = caller.user_id
        else:
            actor = "anonymous"
        return self.chatbot.answer(query_text, actor=actor)

    def analyze_request(
        self,
        query_text: str,
        *,
        attachments: list[AttachmentInput] | None = None,
        auth: AuthContext | None = None,
        allow_background_queue: bool = True,
    ) -> MultimodalChatResponse:
        """Analyze a customer message and uploaded screenshots, invoices, PDFs, or product images."""
        if self.config.require_auth_for_queries or auth is not None:
            caller = self._authorize(auth, Permission.QUERY)
            actor = caller.user_id
        else:
            actor = "anonymous"
        return self.multimodal.analyze(
            query=query_text,
            attachments=attachments,
            actor=actor,
            allow_background_queue=allow_background_queue,
        )

    def process_background_jobs(self, auth: AuthContext | None) -> list[dict[str, Any]]:
        """Process queued slow (>30s) multimodal requests and notify customers."""
        self._authorize(auth, Permission.ACTIVATE)
        return self.multimodal.process_background_jobs()

    def cleanup_expired_uploads(self, auth: AuthContext | None) -> list[str]:
        """Delete uploaded files whose retention period has expired."""
        caller = self._authorize(auth, Permission.MANAGE_QUARANTINE)
        return self.retention.purge_expired(actor=caller.user_id)

    def get_job_status(self, job_id: str, *, auth: AuthContext | None = None) -> QueuedJob | None:
        if self.config.require_auth_for_queries or auth is not None:
            self._authorize(auth, Permission.QUERY)
        return self.queue.get_job(job_id)

    def get_customer_notifications(
        self,
        *,
        customer_id: str | None = None,
        auth: AuthContext | None = None,
    ) -> list[CustomerNotification]:
        if self.config.require_auth_for_queries or auth is not None:
            caller = self._authorize(auth, Permission.QUERY)
            if customer_id is None:
                customer_id = caller.user_id
        return self.queue.get_notifications(customer_id=customer_id)

    def list_uploads(self, auth: AuthContext | None) -> list[StoredUpload]:
        self._authorize(auth, Permission.VIEW_METRICS)
        return self.retention.list_uploads()

    def register_support_agent(
        self, auth: AuthContext | None, agent: SupportAgent
    ) -> SupportAgent:
        self._authorize(auth, Permission.CONFIGURE)
        return self.tickets.register_agent(agent)

    def set_support_agent_availability(
        self, auth: AuthContext | None, agent_id: str, available: bool
    ) -> SupportAgent:
        self._authorize(auth, Permission.ACTIVATE)
        return self.tickets.set_agent_availability(agent_id, available)

    def update_sla_conditions(
        self,
        auth: AuthContext | None,
        *,
        sla_policy: SLAPolicy | None = None,
        business_hours: BusinessHoursConfig | None = None,
    ) -> list[Ticket]:
        caller = self._authorize(auth, Permission.CONFIGURE)
        if business_hours is not None:
            self.sentiment_engine.business_hours = business_hours
        return self.tickets.update_sla_policy(
            sla_policy=sla_policy,
            business_hours=business_hours,
            actor=caller.user_id,
        )

    def convert_conversation_to_tickets(
        self,
        *,
        turns: list[ConversationTurn],
        customer_id: str = "",
        customer_name: str | None = None,
        contact_email: str | None = None,
        contact_phone: str | None = None,
        customer_impact: str = "single_user",
        waiting_time_minutes: float = 0.0,
        severity_override: str | None = None,
        attachments_evidence: list[dict[str, Any]] | None = None,
        bot_responses: list[ChatResponse | MultimodalChatResponse] | None = None,
        auth: AuthContext | None = None,
    ) -> TicketCreationResult:
        if self.config.require_auth_for_queries or auth is not None:
            caller = self._authorize(auth, Permission.QUERY)
            actor = caller.user_id
        else:
            actor = customer_id or "anonymous"
        return self.tickets.create_from_conversation(
            turns=turns,
            customer_id=customer_id,
            customer_name=customer_name,
            contact_email=contact_email,
            contact_phone=contact_phone,
            customer_impact=customer_impact,
            waiting_time_minutes=waiting_time_minutes,
            severity_override=severity_override,
            attachments_evidence=attachments_evidence,
            bot_responses=bot_responses,
            actor=actor,
        )

    def provide_ticket_info(
        self,
        ticket_id: str,
        *,
        customer_id: str | None = None,
        customer_name: str | None = None,
        contact_email: str | None = None,
        contact_phone: str | None = None,
        order_id: str | None = None,
        product_info: str | None = None,
        additional_issue_text: str | None = None,
        auth: AuthContext | None = None,
    ) -> Ticket:
        if self.config.require_auth_for_queries or auth is not None:
            caller = self._authorize(auth, Permission.QUERY)
            actor = caller.user_id
        else:
            actor = customer_id or "customer"
        return self.tickets.provide_missing_info(
            ticket_id,
            customer_id=customer_id,
            customer_name=customer_name,
            contact_email=contact_email,
            contact_phone=contact_phone,
            order_id=order_id,
            product_info=product_info,
            additional_issue_text=additional_issue_text,
            actor=actor,
        )

    def evaluate_ticket_slas(self, auth: AuthContext | None) -> list[Ticket]:
        caller = self._authorize(auth, Permission.RUN_HEALTH_CHECK)
        return self.tickets.evaluate_slas_and_route(actor=caller.user_id)

    def list_tickets(
        self, auth: AuthContext | None, *, status: TicketStatus | None = None
    ) -> list[Ticket]:
        self._authorize(auth, Permission.VIEW_METRICS)
        return self.tickets.list_tickets(status=status)

    def add_rag_document(
        self, auth: AuthContext | None, document: RAGDocument
    ) -> None:
        """Add or update a metadata-tagged RAG document (requires INGEST)."""
        caller = self._authorize(auth, Permission.INGEST)
        self.rag.add_document(document)
        self.audit.log(
            event_type="RAG_DOCUMENT_ADDED",
            actor=caller.user_id,
            outcome="success",
            details={
                "doc_id": document.doc_id,
                **document.metadata.to_dict(),
            },
        )

    def ask_rag(
        self,
        query_text: str,
        *,
        auth: AuthContext | None = None,
        region: str | None = None,
        product: str | None = None,
        as_of_date: str | None = None,
    ) -> RAGAnswer:
        """Query the metadata-aware RAG assistant with auth, temporal, and citation enforcement."""
        if self.config.require_auth_for_queries or auth is not None:
            self._authorize(auth, Permission.QUERY)
        return self.rag.answer(
            query_text,
            auth=auth,
            region=region,
            product=product,
            as_of_date=as_of_date,
        )

    def verify_rag_claim(
        self,
        claim_text: str,
        *,
        auth: AuthContext | None = None,
        region: str | None = None,
        product: str | None = None,
        as_of_date: str | None = None,
    ) -> ClaimVerificationResult:
        """Verify whether a claim is supported by authorized, temporally active RAG sources."""
        if self.config.require_auth_for_queries or auth is not None:
            self._authorize(auth, Permission.QUERY)
        return self.rag.check_claim_support(
            claim_text,
            auth=auth,
            region=region,
            product=product,
            as_of_date=as_of_date,
        )

    def chat_with_sentiment(
        self,
        *,
        conversation_id: str,
        message: str,
        auth: AuthContext | None = None,
        customer_id: str | None = None,
        use_rag: bool = False,
        region: str | None = None,
        product: str | None = None,
        resolved: bool = False,
        precomputed_policy_core: str | None = None,
        precomputed_cited_doc_ids: list[str] | None = None,
    ) -> SentimentChatOutcome:
        """Process a customer message with multilingual sentiment, tone adjustment, and escalation routing."""
        if self.config.require_auth_for_queries or auth is not None:
            caller = self._authorize(auth, Permission.QUERY)
            actor = caller.user_id
        else:
            actor = customer_id or "anonymous"

        cited_doc_ids: list[str] = []
        if precomputed_policy_core is not None:
            policy_core = precomputed_policy_core
            cited_doc_ids = list(precomputed_cited_doc_ids or [])
        elif use_rag:
            rag_resp = self.rag.answer(
                message, auth=auth, region=region, product=product
            )
            policy_core = rag_resp.answer
            cited_doc_ids = list(rag_resp.cited_doc_ids)
        else:
            kb_resp = self.chatbot.answer(message, actor=actor)
            policy_core = kb_resp.answer
            cited_doc_ids = list(kb_resp.cited_doc_ids)

        lang_det = self.multilingual.detect_language(message, set())
        norm_toks = self.multilingual._normalize_with_spelling_and_transliteration(
            message, set()
        )
        detected_intent, _ = self.multilingual.classify_intent(norm_toks)

        return self.sentiment_engine.process_turn(
            conversation_id=conversation_id,
            customer_id=customer_id or actor,
            message=message,
            policy_response=policy_core,
            resolved=resolved,
            intent=detected_intent if detected_intent != "unknown" else None,
            language=lang_det.primary_language,
            cited_doc_ids=cited_doc_ids,
        )

    def evaluate_sentiment_escalations(
        self, auth: AuthContext | None
    ) -> list[EscalationRecord]:
        """Auto-escalate negative conversations unresolved for more than 15 minutes."""
        self._authorize(auth, Permission.RUN_HEALTH_CHECK)
        return self.sentiment_engine.evaluate_unresolved_conversations()

    def resolve_conversation(
        self, auth: AuthContext | None, conversation_id: str
    ) -> ConversationState:
        self._authorize(auth, Permission.QUERY)
        return self.sentiment_engine.resolve_conversation(conversation_id)

    def list_sentiment_escalations(
        self, auth: AuthContext | None, *, queue_type: str | None = None
    ) -> list[EscalationRecord]:
        self._authorize(auth, Permission.VIEW_METRICS)
        return self.sentiment_engine.list_escalations(queue_type=queue_type)

    def _multilingual_kb_lookup(self, query_text: str, *, use_rag: bool = False) -> str:
        if use_rag and self.rag.list_documents():
            return self.rag.answer(query_text).answer
        if self.versions.get_active_version_id() is not None:
            return self.chatbot.answer(query_text, record_telemetry=False).answer
        return ""

    def chat_multilingual(
        self,
        *,
        customer_id: str,
        message: str,
        auth: AuthContext | None = None,
        use_rag: bool = False,
    ) -> MultilingualChatResponse:
        """Process a multilingual, multi-turn message with isolated 30m/24h customer sessions."""
        if self.config.require_auth_for_queries or auth is not None:
            self._authorize(auth, Permission.QUERY)
        return self.multilingual.chat(
            customer_id=customer_id,
            message=message,
            use_rag=use_rag,
        )

    def sweep_multilingual_sessions(
        self, auth: AuthContext | None
    ) -> dict[str, list[str]]:
        self._authorize(auth, Permission.ACTIVATE)
        return self.multilingual.sweep_sessions()

    def get_multilingual_session(
        self, customer_id: str, *, auth: AuthContext | None = None
    ) -> SessionSnapshot | None:
        if self.config.require_auth_for_queries or auth is not None:
            self._authorize(auth, Permission.QUERY)
        return self.multilingual.get_session(customer_id)

    def get_metrics(self, auth: AuthContext | None) -> dict[str, Any]:
        self._authorize(auth, Permission.VIEW_METRICS)
        return self.metrics.summary()

    def get_audit_events(
        self, auth: AuthContext | None, *, limit: int | None = 100
    ) -> list[dict[str, Any]]:
        self._authorize(auth, Permission.VIEW_AUDIT)
        return self.audit.read_events(limit=limit)

    def get_retry_status(self, auth: AuthContext | None) -> RetryStatus:
        self._authorize(auth, Permission.VIEW_METRICS)
        return self.scheduler.load_status()

    def list_versions(self, auth: AuthContext | None) -> list[VersionRecord]:
        self._authorize(auth, Permission.VIEW_METRICS)
        return self.versions.list_versions()

    def list_quarantined_files(self, auth: AuthContext | None) -> list[dict[str, Any]]:
        self._authorize(auth, Permission.MANAGE_QUARANTINE)
        import json

        items: list[dict[str, Any]] = []
        if not self.config.quarantine_dir.exists():
            return items
        for meta_path in sorted(self.config.quarantine_dir.rglob("*.meta.json")):
            items.append(json.loads(meta_path.read_text(encoding="utf-8")))
        return items

    def get_status(self, auth: AuthContext | None) -> dict[str, Any]:
        self._authorize(auth, Permission.VIEW_METRICS)
        now = self.clock.now()
        watch_until = self.versions.get_post_activation_watch_until()
        return {
            "timestamp": now.isoformat(),
            "active_version_id": self.versions.get_active_version_id(),
            "pending_version_id": self.versions.get_pending_version_id(),
            "in_maintenance_window": self.config.is_in_maintenance_window(now),
            "post_activation_watch_until": watch_until.isoformat() if watch_until else None,
            "scheduler": self.scheduler.load_status().to_dict(),
            "versions": [v.to_dict() for v in self.versions.list_versions()],
            "metrics": self.metrics.summary(),
        }

    # ---- Phase 5: Conversation Handoff, AI Takeover, Internal Notes & Ticket Lifecycle ----

    def get_conversation_ops(
        self, conversation_id: str, *, org_id: str = DEFAULT_ECOMMERCE_ORG_ID
    ) -> dict[str, Any]:
        row = self.db.query_one(
            "SELECT * FROM conversation_ops WHERE conversation_id = ?",
            (conversation_id,),
        )
        if row is None:
            return {
                "conversation_id": conversation_id,
                "org_id": org_id,
                "customer_id": "",
                "assigned_agent_id": "",
                "ai_paused": False,
                "status": "active",
                "priority": "P3",
                "channel": "web",
                "order_ids": [],
                "internal_notes": [],
                "resolution_history": [],
                "updated_at": "",
            }
        return {
            "conversation_id": row["conversation_id"],
            "org_id": row["org_id"],
            "customer_id": row["customer_id"],
            "assigned_agent_id": row["assigned_agent_id"],
            "ai_paused": bool(row["ai_paused"]),
            "status": row["status"],
            "priority": row["priority"],
            "channel": row["channel"],
            "order_ids": decode_json_field(row.get("order_ids_json"), []),
            "internal_notes": decode_json_field(row.get("internal_notes_json"), []),
            "resolution_history": decode_json_field(row.get("resolution_history_json"), []),
            "updated_at": row["updated_at"],
        }

    def _upsert_conversation_ops(
        self,
        *,
        conversation_id: str,
        org_id: str,
        customer_id: str,
        assigned_agent_id: str | None = None,
        ai_paused: bool | None = None,
        status: str | None = None,
        priority: str | None = None,
        order_ids: list[str] | None = None,
        append_note: dict[str, Any] | None = None,
        append_history: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        import json

        cur = self.get_conversation_ops(conversation_id, org_id=org_id)
        now = self.clock.now().isoformat()
        notes = list(cur["internal_notes"])
        if append_note is not None:
            notes.append(append_note)
        history = list(cur["resolution_history"])
        if append_history is not None:
            history.append(append_history)
        merged_orders = list(cur["order_ids"])
        for oid in (order_ids or []):
            if oid and oid not in merged_orders:
                merged_orders.append(oid)

        new_assigned = assigned_agent_id if assigned_agent_id is not None else cur["assigned_agent_id"]
        new_paused = ai_paused if ai_paused is not None else cur["ai_paused"]
        new_status = status if status is not None else cur["status"]
        new_priority = priority if priority is not None else cur["priority"]
        new_cust = customer_id or cur["customer_id"]

        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO conversation_ops
                  (conversation_id, org_id, customer_id, assigned_agent_id, ai_paused, status, priority, channel,
                   order_ids_json, internal_notes_json, resolution_history_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, 'web', ?, ?, ?, ?)
                ON CONFLICT(conversation_id) DO UPDATE SET
                  customer_id = COALESCE(NULLIF(excluded.customer_id, ''), conversation_ops.customer_id),
                  assigned_agent_id = excluded.assigned_agent_id,
                  ai_paused = excluded.ai_paused,
                  status = excluded.status,
                  priority = excluded.priority,
                  order_ids_json = excluded.order_ids_json,
                  internal_notes_json = excluded.internal_notes_json,
                  resolution_history_json = excluded.resolution_history_json,
                  updated_at = excluded.updated_at
                """,
                (
                    conversation_id,
                    org_id,
                    new_cust,
                    new_assigned,
                    1 if new_paused else 0,
                    new_status,
                    new_priority,
                    json.dumps(merged_orders),
                    json.dumps(notes),
                    json.dumps(history),
                    now,
                ),
            )
        return self.get_conversation_ops(conversation_id, org_id=org_id)

    def assign_conversation(
        self, auth: AuthContext | None, conversation_id: str, agent_id: str
    ) -> dict[str, Any]:
        caller = self._authorize(auth, Permission.ACTIVATE)
        conv = self.sentiment_engine.get_conversation(conversation_id)
        if conv is None:
            raise ValueError(f"Unknown conversation {conversation_id!r}")
        org_id = caller.org_id or DEFAULT_ECOMMERCE_ORG_ID
        ops = self._upsert_conversation_ops(
            conversation_id=conversation_id,
            org_id=org_id,
            customer_id=conv.customer_id,
            assigned_agent_id=agent_id,
            append_history={
                "action": "assigned",
                "actor": caller.user_id,
                "agent_id": agent_id,
                "timestamp": self.clock.now().isoformat(),
            },
        )
        self.audit.log(
            event_type="CONVERSATION_ASSIGNED",
            actor=caller.user_id,
            outcome="success",
            details={"conversation_id": conversation_id, "agent_id": agent_id, "org_id": org_id},
        )
        return ops

    def takeover_conversation(
        self, auth: AuthContext | None, conversation_id: str, *, reason: str = ""
    ) -> dict[str, Any]:
        caller = self._authorize(auth, Permission.ACTIVATE)
        conv = self.sentiment_engine.get_conversation(conversation_id)
        if conv is None:
            raise ValueError(f"Unknown conversation {conversation_id!r}")
        org_id = caller.org_id or DEFAULT_ECOMMERCE_ORG_ID
        ops = self._upsert_conversation_ops(
            conversation_id=conversation_id,
            org_id=org_id,
            customer_id=conv.customer_id,
            assigned_agent_id=caller.user_id,
            ai_paused=True,
            status="escalated" if not conv.resolved else "resolved",
            append_history={
                "action": "ai_takeover",
                "actor": caller.user_id,
                "reason": reason or "Agent took over conversation",
                "timestamp": self.clock.now().isoformat(),
            },
        )
        self.audit.log(
            event_type="CONVERSATION_AI_TAKEOVER",
            actor=caller.user_id,
            outcome="success",
            details={"conversation_id": conversation_id, "org_id": org_id},
        )
        return ops

    def resume_ai_conversation(
        self, auth: AuthContext | None, conversation_id: str
    ) -> dict[str, Any]:
        caller = self._authorize(auth, Permission.ACTIVATE)
        conv = self.sentiment_engine.get_conversation(conversation_id)
        if conv is None:
            raise ValueError(f"Unknown conversation {conversation_id!r}")
        org_id = caller.org_id or DEFAULT_ECOMMERCE_ORG_ID
        ops = self._upsert_conversation_ops(
            conversation_id=conversation_id,
            org_id=org_id,
            customer_id=conv.customer_id,
            ai_paused=False,
            append_history={
                "action": "ai_resumed",
                "actor": caller.user_id,
                "timestamp": self.clock.now().isoformat(),
            },
        )
        return ops

    def add_internal_note(
        self, auth: AuthContext | None, conversation_id: str, note: str
    ) -> dict[str, Any]:
        caller = self._authorize(auth, Permission.ACTIVATE)
        if not note.strip():
            raise ValueError("note must not be empty")
        conv = self.sentiment_engine.get_conversation(conversation_id)
        if conv is None:
            raise ValueError(f"Unknown conversation {conversation_id!r}")
        org_id = caller.org_id or DEFAULT_ECOMMERCE_ORG_ID
        masked_note = self.masker.mask(note.strip()).masked_text
        ops = self._upsert_conversation_ops(
            conversation_id=conversation_id,
            org_id=org_id,
            customer_id=conv.customer_id,
            append_note={
                "author": caller.user_id,
                "role": caller.role.value,
                "text": masked_note,
                "timestamp": self.clock.now().isoformat(),
            },
        )
        self.audit.log(
            event_type="INTERNAL_NOTE_ADDED",
            actor=caller.user_id,
            outcome="success",
            details={"conversation_id": conversation_id, "org_id": org_id},
        )
        return ops

    def update_conversation_status(
        self, auth: AuthContext | None, conversation_id: str, status: str
    ) -> dict[str, Any]:
        caller = self._authorize(auth, Permission.ACTIVATE)
        clean = status.strip().lower()
        if clean not in ("active", "pending_customer", "escalated", "resolved"):
            raise ValueError(f"Invalid conversation status: {status!r}")
        conv = self.sentiment_engine.get_conversation(conversation_id)
        if conv is None:
            raise ValueError(f"Unknown conversation {conversation_id!r}")
        if clean == "resolved":
            self.sentiment_engine.resolve_conversation(conversation_id)
        org_id = caller.org_id or DEFAULT_ECOMMERCE_ORG_ID
        return self._upsert_conversation_ops(
            conversation_id=conversation_id,
            org_id=org_id,
            customer_id=conv.customer_id,
            status=clean,
            append_history={
                "action": f"status_{clean}",
                "actor": caller.user_id,
                "timestamp": self.clock.now().isoformat(),
            },
        )
