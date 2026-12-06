"""HTTP REST + Server-Sent Events (SSE) server for Rudra — The Service Bot."""

from __future__ import annotations

import base64
import json
import mimetypes
import os
import queue
import secrets
import threading
import time
import uuid
from collections import Counter, deque
from dataclasses import asdict
from datetime import datetime, timedelta
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from .api import (
    dispatch_modular_get,
    dispatch_modular_patch,
    dispatch_modular_post,
    normalize_api_path,
)
from .config import PipelineConfig
from .db import hash_token
from .models import (
    AccessDeniedError,
    AttachmentInput,
    AttachmentKind,
    MaintenanceWindowError,
    PipelineError,
    VersionError,
)
from .pipeline import KnowledgeBasePipeline
from .rag import RAGKnowledgeAssistant, parse_document_with_frontmatter, parse_faq_csv
from .security import AuthContext, Permission, ROLE_PERMISSIONS, Role
from .tickets import BusinessHoursConfig, ConversationTurn, SLAPolicy, SupportAgent


WEB_DIR = Path(__file__).resolve().parent / "web"


class EventBus:
    """Thread-safe Server-Sent Events pub-sub hub with per-subscriber role/user filtering."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subscribers: dict[str, tuple[queue.Queue[dict[str, Any]], AuthContext | None]] = {}

    def subscribe(self, auth: AuthContext | None = None) -> tuple[str, queue.Queue[dict[str, Any]]]:
        sub_id = uuid.uuid4().hex[:12]
        q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=256)
        with self._lock:
            self._subscribers[sub_id] = (q, auth)
        return sub_id, q

    def unsubscribe(self, sub_id: str) -> None:
        with self._lock:
            self._subscribers.pop(sub_id, None)

    @staticmethod
    def _is_visible_to(event_name: str, data: dict[str, Any], auth: AuthContext | None) -> bool:
        if auth is None:
            return False
        auth_org = auth.org_id or auth.attributes.get("org_id", "org-store")
        data_org = data.get("org_id") or (data.get("conversation") or {}).get("org_id")
        if data_org is not None and data_org != auth_org:
            return False
        if auth.role != Role.CHATBOT_USER:
            return True
        # Customers only receive conversation/stream events belonging to their own user_id
        if event_name in ("ai_typing", "ai_stream_chunk", "conversation_updated", "agent_message"):
            owner = data.get("customer_id") or (data.get("conversation") or {}).get("customer_id")
            if owner is not None:
                return owner == auth.user_id
            return True
        return False

    def publish(self, event_name: str, data: dict[str, Any]) -> None:
        payload = {"event": event_name, "data": data}
        with self._lock:
            dead: list[str] = []
            for sub_id, (q, sub_auth) in self._subscribers.items():
                if not self._is_visible_to(event_name, data, sub_auth):
                    continue
                try:
                    q.put_nowait(payload)
                except queue.Full:
                    dead.append(sub_id)
            for sub_id in dead:
                self._subscribers.pop(sub_id, None)


class SlidingWindowRateLimiter:
    """Thread-safe sliding-window rate limiter to protect auth and chat endpoints."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._hits: dict[str, deque[float]] = {}

    def allow(
        self, key: str, *, limit: int, window_seconds: float = 60.0
    ) -> tuple[bool, int]:
        now = time.monotonic()
        cutoff = now - window_seconds
        with self._lock:
            q = self._hits.setdefault(key, deque())
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= limit:
                retry_after = max(1, int(window_seconds - (now - q[0])) + 1)
                return False, retry_after
            q.append(now)
            return True, 0


class RudraBackendApp:
    """Application state, session auth, SSE bus, and real-time API handlers around KnowledgeBasePipeline."""

    def __init__(
        self,
        pipeline: KnowledgeBasePipeline,
        *,
        bootstrap_demo_users: bool = True,
    ) -> None:
        self.pipeline = pipeline
        self.bootstrap_demo_users = bootstrap_demo_users
        self.events = EventBus()
        self.rate_limiter = SlidingWindowRateLimiter()
        self._lock = threading.Lock()
        self._sessions: dict[str, AuthContext] = {}
        self._demo_credentials: dict[str, str] = {}
        self._processing_docs: set[str] = set()
        self._rag_by_org: dict[str, RAGKnowledgeAssistant] = {}

        env_req_tokens = os.environ.get("RUDRA_REQUIRE_TOKENS", "").strip().lower()
        if env_req_tokens in ("1", "true", "yes"):
            self.pipeline.config.require_tokens = True
            self.pipeline.access._require_tokens = True

        if bootstrap_demo_users and not self.pipeline.access._principals:
            demo_users = [
                ("admin", Role.ADMIN, os.environ.get("RUDRA_ADMIN_TOKEN") or "rudra-admin"),
                ("operator", Role.OPERATOR, os.environ.get("RUDRA_OPS_TOKEN") or "rudra-ops"),
                ("editor", Role.EDITOR, os.environ.get("RUDRA_EDITOR_TOKEN") or "rudra-editor"),
                ("viewer", Role.VIEWER, os.environ.get("RUDRA_VIEWER_TOKEN") or "rudra-viewer"),
                ("customer", Role.CHATBOT_USER, os.environ.get("RUDRA_USER_TOKEN") or "rudra-user"),
            ]
            now = self.pipeline.clock.now().isoformat()
            with self.pipeline.db.transaction() as conn:
                for org in self.pipeline.orgs.list_organizations():
                    for uid, r, tok in demo_users:
                        self.pipeline.access.register_principal(uid, r, tok, org_id=org.org_id)
                        conn.execute(
                            """
                            INSERT OR IGNORE INTO users
                              (org_id, user_id, role, token_digest, display_name, email, is_active, created_at)
                            VALUES (?, ?, ?, ?, ?, '', 1, ?)
                            """,
                            (org.org_id, uid, r.value, hash_token(tok), uid.title(), now),
                        )
            for uid, _, tok in demo_users:
                self._demo_credentials[uid] = tok
            self.pipeline.commerce.seed_ecommerce_demo()

        self._ensure_bot_profile()

    def _get_rag_for_org(self, org_id: str) -> RAGKnowledgeAssistant:
        """Return the active RAG assistant for `org_id`, lazily loading org-isolated docs when non-default."""
        if org_id == "org-store":
            return self.pipeline.rag
        cached = self._rag_by_org.get(org_id)
        if cached is not None:
            return cached
        org_rag = RAGKnowledgeAssistant(
            clock=self.pipeline.clock,
            metrics=self.pipeline.metrics,
            audit=self.pipeline.audit,
            injection_detector=self.pipeline.injection_detector,
            masker=self.pipeline.masker,
            min_confidence=self.pipeline.config.confidence_escalation_threshold,
            llm_generator=getattr(self.pipeline.rag, "llm_generator", None),
        )
        src_dir = self.pipeline.orgs.org_source_dir(org_id)
        if src_dir.exists():
            for fp in sorted(p for p in src_dir.rglob("*") if p.is_file()):
                rel = fp.relative_to(src_dir).as_posix()
                raw = fp.read_text(encoding="utf-8", errors="ignore")
                if rel.lower().endswith(".csv"):
                    for faq_doc in parse_faq_csv(rel, raw):
                        org_rag.add_document(faq_doc)
                elif fp.suffix.lower() in self.pipeline.config.allowed_extensions:
                    org_rag.add_document(parse_document_with_frontmatter(rel, raw))
        self._rag_by_org[org_id] = org_rag
        return org_rag

    def _sync_rag_snapshot(self) -> None:
        """Synchronize RAGKnowledgeAssistant with the active versioned KB snapshot."""
        self._rag_by_org.clear()
        active_id = self.pipeline.versions.get_active_version_id()
        if not active_id:
            return
        try:
            docs, _, _ = self.pipeline.versions.load_snapshot(active_id)
        except Exception:
            return
        self.pipeline.rag.clear_documents()
        for doc_id, rec in docs.items():
            if doc_id.lower().endswith(".csv"):
                disk_path = self.pipeline.config.source_dir / doc_id
                if disk_path.is_file():
                    for faq_doc in parse_faq_csv(doc_id, disk_path.read_text(encoding="utf-8", errors="ignore")):
                        self.pipeline.rag.add_document(faq_doc)
                    continue
            self.pipeline.rag.add_document(
                parse_document_with_frontmatter(doc_id, rec.content)
            )

    @property
    def _bot_profile_path(self) -> Path:
        return self.pipeline.config.state_dir / "bot_profile.json"

    def _ensure_bot_profile(self) -> dict[str, Any]:
        default = {
            "bot_name": "Rudra",
            "bot_subtitle": "The Service Bot",
            "welcome_message": "Hello! I am Rudra, your AI customer service assistant. How can I help you today?",
            "escalation_fallback_message": (
                "I am escalating your conversation to a specialist with full context so you get an accurate resolution."
            ),
            "prefer_rag_when_available": True,
        }
        if not self._bot_profile_path.exists():
            self._bot_profile_path.parent.mkdir(parents=True, exist_ok=True)
            self._bot_profile_path.write_text(json.dumps(default, indent=2), encoding="utf-8")
            return default
        data = json.loads(self._bot_profile_path.read_text(encoding="utf-8"))
        return {**default, **data}

    def _save_bot_profile(self, updates: dict[str, Any]) -> dict[str, Any]:
        cur = self._ensure_bot_profile()
        for k in ("bot_name", "bot_subtitle", "welcome_message", "escalation_fallback_message", "prefer_rag_when_available"):
            if k in updates:
                cur[k] = updates[k]
        self._bot_profile_path.write_text(json.dumps(cur, indent=2), encoding="utf-8")
        return cur

    def _issue_session(
        self,
        *,
        user_id: str,
        role: Role,
        org_id: str,
        token: str | None = None,
        ttl_seconds: int = 86400,
        is_sse_ticket: bool = False,
    ) -> tuple[str, AuthContext]:
        session_token = secrets.token_urlsafe(32)
        now_dt = self.pipeline.clock.now()
        exp_dt = now_dt + timedelta(seconds=ttl_seconds)
        sig = self.pipeline.access.sign_session(org_id=org_id, user_id=user_id, role=role)
        candidate = AuthContext(
            user_id=user_id,
            role=role,
            token=token,
            org_id=org_id,
            attributes={"org_id": org_id, "_session_sig": sig},
        )
        with self.pipeline.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO sessions
                  (session_token_hash, user_id, org_id, role, attributes_json, created_at, expires_at, is_sse_ticket, consumed)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0)
                """,
                (
                    hash_token(session_token),
                    user_id,
                    org_id,
                    role.value,
                    json.dumps({"org_id": org_id}),
                    now_dt.isoformat(),
                    exp_dt.isoformat(),
                    1 if is_sse_ticket else 0,
                ),
            )
        if not is_sse_ticket:
            with self._lock:
                self._sessions[session_token] = candidate
        return session_token, candidate

    def login(self, user_id: str, token: str, *, org_id: str = "org-store") -> dict[str, Any]:
        entry = self.pipeline.access._lookup_principal(org_id, user_id)
        if entry is None:
            raise AccessDeniedError(f"Unknown user {user_id!r} for organization {org_id!r}")
        role, _ = entry
        candidate = AuthContext(
            user_id=user_id, role=role, token=token, org_id=org_id, attributes={"org_id": org_id}
        )
        # Verify credential via AccessController
        self.pipeline.access.authorize(candidate, Permission.QUERY)
        session_token, _ = self._issue_session(
            user_id=user_id, role=role, org_id=org_id, token=token
        )
        org = self.pipeline.orgs.get_organization(org_id)
        perms = sorted(p.value for p in ROLE_PERMISSIONS[role])
        return {
            "token": session_token,
            "user_id": user_id,
            "org_id": org_id,
            "organization": org.to_dict() if org else None,
            "role": role.value,
            "permissions": perms,
        }

    def demo_available(self) -> bool:
        return bool(self.bootstrap_demo_users and not self.pipeline.config.require_tokens)

    def demo_login(self, user_id: str = "admin", *, org_id: str = "org-store") -> dict[str, Any]:
        """Issue a local quick-start session only when strict token mode is disabled."""
        if not self.demo_available():
            raise AccessDeniedError("Demo quick-start is disabled when require_tokens=True")
        entry = self.pipeline.access._lookup_principal(org_id, user_id)
        if entry is None or user_id not in self._demo_credentials:
            user_id = next(iter(self._demo_credentials.keys()), "")
            entry = self.pipeline.access._lookup_principal(org_id, user_id)
        if entry is None or user_id not in self._demo_credentials:
            raise AccessDeniedError("No demo principals configured")
        role, _ = entry
        session_token, _ = self._issue_session(
            user_id=user_id,
            role=role,
            org_id=org_id,
            token=self._demo_credentials[user_id],
        )
        org = self.pipeline.orgs.get_organization(org_id)
        perms = sorted(p.value for p in ROLE_PERMISSIONS[role])
        return {
            "token": session_token,
            "user_id": user_id,
            "org_id": org_id,
            "organization": org.to_dict() if org else None,
            "role": role.value,
            "permissions": perms,
        }

    def create_sse_ticket(self, auth: AuthContext) -> dict[str, Any]:
        """Mint a short-lived, single-use SSE connection ticket to keep long-lived session tokens out of URLs."""
        org_id = auth.org_id or auth.attributes.get("org_id", "org-store")
        ticket, _ = self._issue_session(
            user_id=auth.user_id,
            role=auth.role,
            org_id=org_id,
            ttl_seconds=60,
            is_sse_ticket=True,
        )
        return {"ticket": ticket, "expires_in_seconds": 60}

    def authenticate_token(
        self, token: str | None, *, allow_sse_ticket: bool = False
    ) -> AuthContext | None:
        if not token:
            return None
        with self._lock:
            cached = self._sessions.get(token)
        if cached is not None:
            return cached

        tok_hash = hash_token(token)
        now_iso = self.pipeline.clock.now().isoformat()
        with self.pipeline.db.transaction() as conn:
            row = conn.execute(
                """
                SELECT user_id, org_id, role, expires_at, is_sse_ticket, consumed
                FROM sessions
                WHERE session_token_hash = ?
                """,
                (tok_hash,),
            ).fetchone()
            if row is None or int(row["consumed"]) != 0:
                return None
            if str(row["expires_at"]) <= now_iso:
                return None
            is_ticket = int(row["is_sse_ticket"]) == 1
            if is_ticket and not allow_sse_ticket:
                return None
            if is_ticket:
                conn.execute(
                    "UPDATE sessions SET consumed = 1 WHERE session_token_hash = ?",
                    (tok_hash,),
                )
        role_obj = Role(row["role"])
        org_id = str(row["org_id"])
        user_id = str(row["user_id"])
        sig = self.pipeline.access.sign_session(org_id=org_id, user_id=user_id, role=role_obj)
        ctx = AuthContext(
            user_id=user_id,
            role=role_obj,
            token=None,
            org_id=org_id,
            attributes={"org_id": org_id, "_session_sig": sig},
        )
        if not is_ticket:
            with self._lock:
                self._sessions[token] = ctx
        return ctx

    def _serialize_conversation(
        self,
        conv,
        *,
        include_sources: bool = False,
        mask_internal_notes: bool = False,
    ) -> dict[str, Any]:
        data = asdict(conv)
        last_turn = conv.turns[-1] if conv.turns else None
        data["last_message_preview"] = last_turn["text"][:140] if last_turn else ""
        data["last_sender"] = last_turn["sender"] if last_turn else None
        data["status"] = (
            "resolved"
            if conv.resolved
            else ("escalated" if conv.escalated else "active")
        )
        ops = self.pipeline.get_conversation_ops(conv.conversation_id)
        data["assigned_agent_id"] = ops["assigned_agent_id"]
        data["ai_paused"] = ops["ai_paused"]
        data["ops_status"] = ops["status"] if not conv.resolved else "resolved"
        data["org_id"] = ops["org_id"]
        if not mask_internal_notes:
            data["internal_notes"] = ops["internal_notes"]
            data["resolution_history"] = ops["resolution_history"]
        else:
            data["internal_notes"] = []
        if include_sources:
            all_escs = [
                asdict(e)
                for e in self.pipeline.sentiment_engine.list_escalations()
                if e.conversation_id == conv.conversation_id
            ]
            data["escalations"] = all_escs
            data["kb_sources"] = self._lookup_kb_sources(conv.cited_doc_ids)
            data["linked_ticket"] = (
                asdict(self.pipeline.tickets.get_ticket(conv.ticket_id))
                if conv.ticket_id and self.pipeline.tickets.get_ticket(conv.ticket_id)
                else None
            )
            ml_sess = self.pipeline.multilingual.get_session(conv.customer_id)
            if ml_sess:
                data["preserved_entities"] = {
                    "customer_name": ml_sess.customer_name,
                    "order_ids": ml_sess.order_ids,
                    "product_codes": ml_sess.product_codes,
                    "dates": ml_sess.dates,
                }
        return data

    def _lookup_kb_sources(self, doc_ids: list[str]) -> list[dict[str, Any]]:
        sources: list[dict[str, Any]] = []
        active_id = self.pipeline.versions.get_active_version_id()
        active_docs: dict[str, Any] = {}
        if active_id:
            try:
                active_docs, _, _ = self.pipeline.versions.load_snapshot(active_id)
            except Exception:
                active_docs = {}
        rag_docs = {d.doc_id: d for d in self.pipeline.rag.list_documents()}

        for did in doc_ids:
            if did in rag_docs:
                rd = rag_docs[did]
                sources.append(
                    {
                        "doc_id": rd.doc_id,
                        "title": rd.title,
                        "excerpt": rd.content[:220],
                        "metadata": rd.metadata.to_dict(),
                    }
                )
            elif did in active_docs:
                ad = active_docs[did]
                sources.append(
                    {
                        "doc_id": ad.doc_id,
                        "title": ad.doc_id,
                        "excerpt": ad.content[:220],
                        "metadata": ad.metadata,
                    }
                )
            else:
                sources.append({"doc_id": did, "title": did, "excerpt": "", "metadata": {}})
        return sources

    def get_overview(self, auth: AuthContext) -> dict[str, Any]:
        self.pipeline._authorize(auth, Permission.VIEW_METRICS)
        for esc in self.pipeline.sentiment_engine.evaluate_unresolved_conversations():
            self.events.publish("escalation_triggered", asdict(esc))
        convs = self.pipeline.sentiment_engine.list_conversations()
        escs = self.pipeline.sentiment_engine.list_escalations()
        metrics = self.pipeline.metrics.summary()
        audit_events = self.pipeline.audit.read_events(limit=12)
        profile = self._ensure_bot_profile()

        total = len(convs)
        active = sum(1 for c in convs if not c.resolved and not c.escalated)
        escalated = sum(1 for c in convs if c.escalated and not c.resolved)
        resolved = sum(1 for c in convs if c.resolved)

        resolved_convs = [c for c in convs if c.resolved]
        ai_resolved = [c for c in resolved_convs if not c.escalated]
        ai_resolution_rate = (
            round(len(ai_resolved) / len(resolved_convs), 4)
            if resolved_convs
            else None
        )

        csat_scores = [c.csat_score for c in convs if c.csat_score is not None]
        csat_avg = round(sum(csat_scores) / len(csat_scores), 2) if csat_scores else None

        # Hourly conversation activity from real timestamps
        hour_buckets: Counter[str] = Counter()
        for c in convs:
            for t in c.turns:
                if t.get("sender") == "customer" and t.get("timestamp"):
                    try:
                        dt = datetime.fromisoformat(t["timestamp"])
                        hour_buckets[dt.strftime("%Y-%m-%d %H:00")] += 1
                    except ValueError:
                        pass
        activity_series = [
            {"bucket": k, "count": hour_buckets[k]} for k in sorted(hour_buckets.keys())[-24:]
        ]

        return {
            "bot_profile": profile,
            "kpis": {
                "total_conversations": total,
                "active_conversations": active,
                "resolved_conversations": resolved,
                "escalated_conversations": escalated,
                "avg_response_time_ms": metrics["latency_ms"]["avg"],
                "p95_response_time_ms": metrics["latency_ms"]["p95"],
                "ai_resolution_rate": ai_resolution_rate,
                "csat_score": csat_avg,
                "csat_count": len(csat_scores),
            },
            "status_distribution": {
                "active": active,
                "resolved": resolved,
                "escalated": escalated,
            },
            "activity_series": activity_series,
            "ai_performance": {
                "queries_total": metrics["queries_total"],
                "avg_confidence": metrics["confidence"]["avg"],
                "min_confidence": metrics["confidence"]["min"],
                "escalation_rate": metrics["escalations"]["rate"],
                "escalations_total": len(escs),
                "failures_total": metrics["failures"]["total"],
                "prompt_injection_blocked": metrics["security"].get("prompt_injection_blocked", 0),
                "pii_redactions": metrics["security"].get("pii_redactions", 0),
                "active_kb_version": self.pipeline.versions.get_active_version_id(),
            },
            "recent_conversations": [
                self._serialize_conversation(c) for c in convs[:6]
            ],
            "recent_activity": list(reversed(audit_events)),
        }

    def get_analytics(self, auth: AuthContext) -> dict[str, Any]:
        self.pipeline._authorize(auth, Permission.VIEW_METRICS)
        convs = self.pipeline.sentiment_engine.list_conversations()
        metrics = self.pipeline.metrics.summary()

        day_buckets: Counter[str] = Counter()
        hour_hist = [0] * 24
        intent_counts: Counter[str] = Counter()
        sentiment_counts: Counter[str] = Counter()
        question_counts: Counter[str] = Counter()

        for c in convs:
            if c.intent:
                intent_counts[c.intent] += 1
            sentiment_counts[c.sentiment or "neutral"] += 1
            try:
                day_buckets[datetime.fromisoformat(c.created_at).strftime("%Y-%m-%d")] += 1
            except ValueError:
                pass
            for t in c.turns:
                if t.get("sender") == "customer":
                    txt = t.get("text", "").strip()
                    if txt:
                        question_counts[txt[:100]] += 1
                    if t.get("timestamp"):
                        try:
                            hour_hist[datetime.fromisoformat(t["timestamp"]).hour] += 1
                        except ValueError:
                            pass

        resolved_convs = [c for c in convs if c.resolved]
        ai_res_rate = (
            round(sum(1 for c in resolved_convs if not c.escalated) / len(resolved_convs), 4)
            if resolved_convs
            else None
        )
        esc_rate = round(sum(1 for c in convs if c.escalated) / len(convs), 4) if convs else None
        csat_scores = [c.csat_score for c in convs if c.csat_score is not None]

        return {
            "total_conversations": len(convs),
            "ai_resolution_rate": ai_res_rate,
            "escalation_rate": esc_rate,
            "avg_response_time_ms": metrics["latency_ms"]["avg"],
            "p95_response_time_ms": metrics["latency_ms"]["p95"],
            "csat_score": round(sum(csat_scores) / len(csat_scores), 2) if csat_scores else None,
            "csat_count": len(csat_scores),
            "conversations_over_time": [
                {"date": d, "count": day_buckets[d]} for d in sorted(day_buckets.keys())
            ],
            "top_intents": [
                {"intent": k, "count": v} for k, v in intent_counts.most_common(10)
            ],
            "frequently_asked_questions": [
                {"question": k, "count": v} for k, v in question_counts.most_common(8)
            ],
            "sentiment_breakdown": dict(sentiment_counts),
            "peak_hours": [{"hour": h, "count": hour_hist[h]} for h in range(24)],
            "metrics": metrics,
        }

    def list_conversations_filtered(
        self, auth: AuthContext, params: dict[str, list[str]]
    ) -> dict[str, Any]:
        if auth.role == Role.CHATBOT_USER:
            self.pipeline._authorize(auth, Permission.QUERY)
        else:
            self.pipeline._authorize(auth, Permission.VIEW_METRICS)
        for esc in self.pipeline.sentiment_engine.evaluate_unresolved_conversations():
            self.events.publish("escalation_triggered", asdict(esc))
        convs = self.pipeline.sentiment_engine.list_conversations()

        status_f = params.get("status", ["all"])[0].lower()
        q = params.get("q", [""])[0].strip().lower()
        cust_f = params.get("customer", [""])[0].strip().lower()
        res_f = params.get("resolution", ["all"])[0].lower()
        date_from = params.get("date_from", [""])[0].strip()
        date_to = params.get("date_to", [""])[0].strip()
        page = max(1, int(params.get("page", ["1"])[0]))
        page_size = max(1, min(100, int(params.get("page_size", ["25"])[0])))

        auth_org = auth.org_id or auth.attributes.get("org_id", "org-store")
        filtered = []
        for c in convs:
            ops = self.pipeline.get_conversation_ops(c.conversation_id)
            if ops["org_id"] != auth_org:
                continue
            if auth.role == Role.CHATBOT_USER and c.customer_id != auth.user_id:
                continue
            c_status = "resolved" if c.resolved else ("escalated" if c.escalated else "active")
            if status_f != "all" and c_status != status_f:
                continue
            if cust_f and cust_f not in c.customer_id.lower():
                continue
            if res_f == "ai" and not (c.resolved and not c.escalated):
                continue
            if res_f == "escalated" and not c.escalated:
                continue
            if res_f == "unresolved" and c.resolved:
                continue
            if date_from and c.created_at[:10] < date_from:
                continue
            if date_to and c.created_at[:10] > date_to:
                continue
            if q:
                haystack = " ".join(
                    [
                        c.conversation_id,
                        c.customer_id,
                        c.intent or "",
                        c.summary or "",
                        *(t.get("text", "") for t in c.turns),
                    ]
                ).lower()
                if q not in haystack:
                    continue
            filtered.append(
                self._serialize_conversation(
                    c, mask_internal_notes=(auth.role == Role.CHATBOT_USER)
                )
            )

        total = len(filtered)
        total_pages = max(1, (total + page_size - 1) // page_size)
        start = (page - 1) * page_size
        return {
            "items": filtered[start : start + page_size],
            "total": total,
            "page": page,
            "page_size": page_size,
            "total_pages": total_pages,
        }

    def post_customer_message(
        self, auth: AuthContext, body: dict[str, Any]
    ) -> dict[str, Any]:
        self.pipeline._authorize(auth, Permission.QUERY)
        message = str(body.get("message", "")).strip()
        if not message:
            raise ValueError("message is required")
        org_id = auth.org_id or auth.attributes.get("org_id", "org-store")
        conv_id = str(body.get("conversation_id") or f"conv-{uuid.uuid4().hex[:8]}")
        customer_id = (
            auth.user_id
            if auth.role == Role.CHATBOT_USER
            else str(body.get("customer_id") or auth.user_id)
        )
        existing = self.pipeline.sentiment_engine.get_conversation(conv_id)
        if existing is not None and auth.role == Role.CHATBOT_USER and existing.customer_id != auth.user_id:
            raise AccessDeniedError("Cannot post to another customer's conversation")

        conv_ops = self.pipeline.get_conversation_ops(conv_id, org_id=org_id)
        # If an agent took over this thread (AI paused), forward customer message cleanly to the agent without AI reply
        if conv_ops["ai_paused"] and existing is not None and not existing.resolved:
            now_iso = self.pipeline.clock.now().isoformat()
            convs = self.pipeline.sentiment_engine._load_json(
                self.pipeline.sentiment_engine._conversations_path, {}
            )
            if conv_id in convs:
                convs[conv_id].setdefault("turns", []).append(
                    {"sender": "customer", "text": message, "timestamp": now_iso}
                )
                convs[conv_id]["updated_at"] = now_iso
                self.pipeline.sentiment_engine._save_json(
                    self.pipeline.sentiment_engine._conversations_path, convs
                )
            conv_after = self.pipeline.sentiment_engine.get_conversation(conv_id)
            conv_payload = self._serialize_conversation(
                conv_after,
                include_sources=(auth.role != Role.CHATBOT_USER),
                mask_internal_notes=(auth.role == Role.CHATBOT_USER),
            )
            self.events.publish("conversation_updated", {**conv_payload, "org_id": org_id})
            return {
                "conversation": conv_payload,
                "ai_paused": True,
                "outcome": {"escalated": conv_after.escalated, "queue_type": "human_assigned"},
            }

        profile = self._ensure_bot_profile()
        org_rag = self._get_rag_for_org(org_id)
        use_rag = bool(
            body.get("use_rag")
            if "use_rag" in body
            else (profile.get("prefer_rag_when_available") and bool(org_rag.list_documents()))
        )

        # Notify SSE clients that AI is typing
        self.events.publish(
            "ai_typing",
            {
                "org_id": org_id,
                "conversation_id": conv_id,
                "customer_id": customer_id,
                "typing": True,
                "bot_name": profile["bot_name"],
            },
        )

        # Run multilingual NLU + session lifecycle
        ml_resp = self.pipeline.chat_multilingual(
            customer_id=customer_id,
            message=message,
            auth=auth,
            use_rag=use_rag,
        )

        # Run enterprise AI orchestrator (catalog, orders, shipments, returns, tickets, human handoff)
        orch_res = None
        if (
            ml_resp.primary_language == "en"
            and ml_resp.intent not in ("greeting", "thanks")
            and not ml_resp.corrected_fields
        ):
            orch_res = self.pipeline.ai.handle_customer_turn(
                auth=auth,
                message=message,
                customer_id=customer_id,
                conversation_id=conv_id,
                known_order_ids=conv_ops.get("order_ids"),
                rag_assistant=org_rag,
            )

        rag_citations: list[str] | None = None
        precomputed_core: str | None = None
        if ml_resp.intent == "greeting":
            org_obj = self.pipeline.orgs.get_organization(org_id)
            welcome = (org_obj.branding.get("welcome_message") if org_obj else "") or ml_resp.answer
            precomputed_core = welcome
        elif ml_resp.intent == "thanks" or ml_resp.primary_language != "en" or bool(ml_resp.corrected_fields):
            precomputed_core = ml_resp.answer
        elif orch_res is not None and orch_res.handled_by_tool:
            precomputed_core = orch_res.reply_text
            if orch_res.citations:
                rag_citations = [c.get("doc_id", "") for c in orch_res.citations if c.get("doc_id")]
        elif use_rag and org_rag.list_documents():
            rag_ans = org_rag.answer(
                message,
                auth=auth,
                region=body.get("region"),
                product=body.get("product"),
            )
            if rag_ans.status in ("answered", "refused"):
                precomputed_core = rag_ans.answer
                rag_citations = list(rag_ans.cited_doc_ids)
            elif rag_ans.needs_clarification and rag_ans.refusal_or_clarification_reason != "insufficient_evidence":
                precomputed_core = rag_ans.answer
            elif ml_resp.needs_clarification and ml_resp.clarification_reason == "low_language_confidence":
                precomputed_core = ml_resp.answer
            else:
                precomputed_core = rag_ans.answer
        elif ml_resp.needs_clarification:
            precomputed_core = ml_resp.answer

        t_ai = time.perf_counter()
        outcome = self.pipeline.chat_with_sentiment(
            conversation_id=conv_id,
            customer_id=customer_id,
            message=message,
            auth=auth,
            use_rag=use_rag,
            region=body.get("region"),
            product=body.get("product"),
            resolved=bool(body.get("resolved", False)),
            precomputed_policy_core=precomputed_core,
            precomputed_cited_doc_ids=rag_citations,
        )
        total_lat_ms = (time.perf_counter() - t_ai) * 1000.0 + (
            orch_res.latency_ms if orch_res else 0.0
        )

        if orch_res is not None and orch_res.requires_human_handoff and not outcome.escalated:
            self.pipeline.sentiment_engine.manual_escalate(
                conversation_id=conv_id,
                actor="rudra-ai",
                reason="Customer requested human specialist or policy review required",
            )

        self.pipeline._upsert_conversation_ops(
            conversation_id=conv_id,
            org_id=org_id,
            customer_id=customer_id,
            order_ids=(orch_res.order_ids_mentioned if orch_res else []),
            status="escalated" if (outcome.escalated or (orch_res and orch_res.requires_human_handoff)) else "active",
        )
        llm_gen = getattr(self.pipeline.rag, "llm_generator", None)
        llm_active = bool(llm_gen and getattr(llm_gen, "enabled", False))
        self.pipeline.ai.record_telemetry(
            org_id=org_id,
            conversation_id=conv_id,
            intent=(orch_res.intent if orch_res else ml_resp.intent or "faq"),
            provider=(getattr(llm_gen, "provider", "local") if llm_active else "local"),
            model=(getattr(llm_gen, "model", "bm25-hybrid") if llm_active else "bm25-hybrid"),
            prompt_text=message,
            reply_text=outcome.adjusted_response,
            latency_ms=total_lat_ms,
            confidence=(orch_res.confidence if (orch_res and orch_res.handled_by_tool) else ml_resp.intent_confidence),
            used_rag=use_rag,
            tools_called=(orch_res.tools_called if orch_res else []),
            error=(orch_res.error if orch_res else ""),
        )

        # Stream the AI reply over SSE in real word chunks
        stream_id = f"msg-{uuid.uuid4().hex[:8]}"
        words = outcome.adjusted_response.split(" ")
        chunk_size = 4
        for i in range(0, len(words), chunk_size):
            part = " ".join(words[i : i + chunk_size])
            if i + chunk_size < len(words):
                part += " "
            self.events.publish(
                "ai_stream_chunk",
                {
                    "org_id": org_id,
                    "conversation_id": conv_id,
                    "customer_id": customer_id,
                    "message_id": stream_id,
                    "chunk": part,
                    "done": (i + chunk_size >= len(words)),
                },
            )
            time.sleep(0.015)

        self.events.publish(
            "ai_typing",
            {"org_id": org_id, "conversation_id": conv_id, "customer_id": customer_id, "typing": False},
        )

        conv = self.pipeline.sentiment_engine.get_conversation(conv_id)
        conv_payload = self._serialize_conversation(
            conv,
            include_sources=True,
            mask_internal_notes=(auth.role == Role.CHATBOT_USER),
        )
        conv_payload["multilingual"] = asdict(ml_resp)
        conv_payload["tool_cards"] = orch_res.tool_cards if orch_res else []
        self.events.publish("conversation_updated", conv_payload)

        if outcome.escalated and outcome.escalation is not None:
            self.events.publish("escalation_triggered", {**asdict(outcome.escalation), "org_id": org_id})

        return {
            "conversation": conv_payload,
            "tool_cards": orch_res.tool_cards if orch_res else [],
            "outcome": {
                "sentiment": asdict(outcome.sentiment),
                "escalated": outcome.escalated,
                "escalation": asdict(outcome.escalation) if outcome.escalation else None,
                "queue_type": outcome.queue_type,
                "scheduled_for": outcome.scheduled_for,
            },
            "stream_message_id": stream_id,
        }

    def get_kb_overview(self, auth: AuthContext, query: str = "") -> dict[str, Any]:
        self.pipeline._authorize(auth, Permission.VIEW_METRICS)
        active_id = self.pipeline.versions.get_active_version_id()
        pending_id = self.pipeline.versions.get_pending_version_id()
        active_docs: dict[str, Any] = {}
        active_manifest: dict[str, Any] = {}
        if active_id:
            try:
                active_docs, _, active_manifest = self.pipeline.versions.load_snapshot(active_id)
            except Exception:
                pass

        versions = [v.to_dict() for v in self.pipeline.versions.list_versions()]
        rejected_versions = [v for v in versions if v["status"] in ("rejected", "failed")]
        quarantined = self.pipeline.list_quarantined_files(auth) if Permission.MANAGE_QUARANTINE in ROLE_PERMISSIONS[auth.role] else []

        docs_list: list[dict[str, Any]] = []
        src_dir = self.pipeline.config.source_dir
        src_dir.mkdir(parents=True, exist_ok=True)
        for fp in sorted((p for p in src_dir.rglob("*") if p.is_file()), key=lambda p: p.relative_to(src_dir).as_posix()):
            rel = fp.relative_to(src_dir).as_posix()
            if query and query.lower() not in rel.lower():
                continue
            stat = fp.stat()
            if rel in self._processing_docs:
                state = "Processing"
            elif rel in active_docs:
                import hashlib
                raw_sha = hashlib.sha256(fp.read_bytes()).hexdigest()
                prev_sha = (active_manifest.get(rel) or {}).get("raw_sha256")
                state = "Indexed" if raw_sha == prev_sha else "Pending"
            else:
                state = "Pending"
            ad = active_docs.get(rel)
            docs_list.append(
                {
                    "doc_id": rel,
                    "status": state,
                    "size_bytes": stat.st_size,
                    "modified_at": datetime.fromtimestamp(stat.st_mtime).isoformat(),
                    "pii_redactions": ad.pii_redactions if ad else {},
                    "excerpt": ad.content[:200] if ad else "",
                }
            )

        for qf in quarantined:
            if query and query.lower() not in qf.get("original_path", "").lower():
                continue
            docs_list.append(
                {
                    "doc_id": qf.get("original_path", "unknown"),
                    "status": "Failed",
                    "failure_reason": f"{qf.get('reason')}: {qf.get('details')}",
                    "size_bytes": 0,
                    "modified_at": qf.get("detected_at"),
                    "pii_redactions": {},
                    "excerpt": "",
                }
            )

        return {
            "active_version_id": active_id,
            "pending_version_id": pending_id,
            "in_maintenance_window": self.pipeline.config.is_in_maintenance_window(self.pipeline.clock.now()),
            "supported_extensions": list(self.pipeline.config.allowed_extensions),
            "max_file_bytes": self.pipeline.config.max_file_bytes,
            "documents": docs_list,
            "quarantined": quarantined,
            "rejected_versions": rejected_versions,
            "versions": list(reversed(versions)),
        }

    def upload_kb_document(self, auth: AuthContext, body: dict[str, Any]) -> dict[str, Any]:
        self.pipeline._authorize(auth, Permission.INGEST)
        filename = str(body.get("filename", "")).strip()
        if not filename or ".." in Path(filename).parts or Path(filename).is_absolute():
            raise ValueError("Invalid filename")
        raw_content = body.get("content", "")
        is_b64 = bool(body.get("is_base64", False))
        data = base64.b64decode(raw_content) if is_b64 else str(raw_content).encode("utf-8")

        safe_rel = filename.lstrip("/\\")
        dest = self.pipeline.config.source_dir / safe_rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)

        self.events.publish("kb_status_changed", {"doc_id": safe_rel, "status": "Pending"})
        outcome = None
        if body.get("auto_update", True):
            self._processing_docs.add(safe_rel)
            self.events.publish("kb_status_changed", {"doc_id": safe_rel, "status": "Processing"})
            try:
                outcome = self.pipeline.run_update(auth)
            finally:
                self._processing_docs.discard(safe_rel)
            if outcome.status == "activated":
                self._sync_rag_snapshot()
            final_status = (
                "Indexed"
                if outcome.status == "activated"
                else ("Pending" if outcome.status == "pending_maintenance" else "Failed")
            )
            self.events.publish(
                "kb_status_changed",
                {"doc_id": safe_rel, "status": final_status, "update_status": outcome.status},
            )

        return {
            "doc_id": safe_rel,
            "update_outcome": asdict(outcome) if outcome else None,
        }


class PayloadTooLargeError(PipelineError):
    """Raised when an HTTP request payload exceeds the configured maximum size."""


def create_http_server(
    app: RudraBackendApp,
    *,
    host: str = "127.0.0.1",
    port: int = 8080,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer bound to `app`."""

    MAX_BODY_BYTES = 16 * 1024 * 1024  # 16 MiB

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            # Suppress noisy stdout access logs during tests/CLI
            return

        def _send_security_headers(self) -> None:
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "strict-origin-when-cross-origin")
            self.send_header("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                "script-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'",
            )

        def _client_ip(self) -> str:
            fwd = self.headers.get("X-Forwarded-For", "").split(",")[0].strip()
            return fwd or (self.client_address[0] if self.client_address else "unknown")

        def _check_rate_limit(self, bucket: str, *, limit: int) -> bool:
            allowed, retry_after = app.rate_limiter.allow(
                f"{bucket}:{self._client_ip()}", limit=limit, window_seconds=60.0
            )
            if not allowed:
                raw = json.dumps({"error": "Rate limit exceeded", "retry_after_seconds": retry_after}).encode("utf-8")
                self.send_response(429)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Retry-After", str(retry_after))
                self._send_security_headers()
                self.end_headers()
                self.wfile.write(raw)
                return False
            return True

        def _send_json(self, status: int, payload: Any) -> None:
            raw = json.dumps(payload, default=str).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self._send_security_headers()
            self.end_headers()
            self.wfile.write(raw)

        def _send_text_download(self, filename: str, content_type: str, text: str) -> None:
            raw = text.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", f"{content_type}; charset=utf-8")
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self._send_security_headers()
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length > MAX_BODY_BYTES:
                raise PayloadTooLargeError("Payload too large (exceeds 16 MiB limit)")
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def _extract_auth(
            self,
            query_params: dict[str, list[str]],
            *,
            allow_sse_ticket: bool = False,
        ) -> AuthContext | None:
            auth_hdr = self.headers.get("Authorization", "")
            token: str | None = None
            if auth_hdr.startswith("Bearer "):
                token = auth_hdr[7:].strip()
            elif allow_sse_ticket and "ticket" in query_params:
                token = query_params["ticket"][0]
            elif "token" in query_params:
                token = query_params["token"][0]
            return app.authenticate_token(token, allow_sse_ticket=allow_sse_ticket)

        def _serve_static(self, req_path: str) -> None:
            rel = "index.html" if req_path in ("/", "") else req_path.lstrip("/")
            if ".." in Path(rel).parts:
                self._send_json(403, {"error": "Forbidden"})
                return
            target = (WEB_DIR / rel).resolve()
            if not str(target).startswith(str(WEB_DIR.resolve())) or not target.is_file():
                target = WEB_DIR / "index.html"
            if not target.is_file():
                self._send_json(404, {"error": "Frontend assets not found"})
                return
            mime, _ = mimetypes.guess_type(str(target))
            data = target.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", f"{mime or 'application/octet-stream'}; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self._send_security_headers()
            self.end_headers()
            self.wfile.write(data)

        def _handle_sse(self, query_params: dict[str, list[str]]) -> None:
            auth = self._extract_auth(query_params, allow_sse_ticket=True)
            if auth is None:
                self._send_json(401, {"error": "Authentication required"})
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.end_headers()

            sub_id, q = app.events.subscribe(auth)
            try:
                init_payload = json.dumps(
                    {
                        "service": "Rudra — The Service Bot",
                        "user_id": auth.user_id,
                        "role": auth.role.value,
                        "timestamp": app.pipeline.clock.now().isoformat(),
                    }
                )
                self.wfile.write(f"event: connected\ndata: {init_payload}\n\n".encode("utf-8"))
                self.wfile.flush()

                while True:
                    try:
                        msg = q.get(timeout=15.0)
                        frame = (
                            f"event: {msg['event']}\n"
                            f"data: {json.dumps(msg['data'], default=str)}\n\n"
                        ).encode("utf-8")
                        self.wfile.write(frame)
                        self.wfile.flush()
                    except queue.Empty:
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            finally:
                app.events.unsubscribe(sub_id)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = normalize_api_path(parsed.path)
            params = parse_qs(parsed.query)

            if not path.startswith("/api/"):
                self._serve_static(path)
                return

            if path == "/api/events":
                self._handle_sse(params)
                return

            if path == "/api/health/ping":
                self._send_json(200, {"status": "ok", "service": "Rudra — The Service Bot"})
                return

            if path == "/api/auth/mode":
                self._send_json(200, {"demo_available": app.demo_available()})
                return

            auth = self._extract_auth(params)
            if auth is None:
                self._send_json(401, {"error": "Authentication required"})
                return

            try:
                if path == "/api/auth/me":
                    org_id = auth.org_id or auth.attributes.get("org_id", "org-store")
                    org = app.pipeline.orgs.get_organization(org_id)
                    self._send_json(
                        200,
                        {
                            "user_id": auth.user_id,
                            "org_id": org_id,
                            "organization": org.to_dict() if org else None,
                            "role": auth.role.value,
                            "permissions": sorted(p.value for p in ROLE_PERMISSIONS[auth.role]),
                        },
                    )
                elif path == "/api/overview":
                    self._send_json(200, app.get_overview(auth))
                elif path == "/api/analytics":
                    self._send_json(200, app.get_analytics(auth))
                elif path == "/api/analytics/export":
                    data = app.get_analytics(auth)
                    fmt = params.get("format", ["csv"])[0].lower()
                    if fmt == "json":
                        self._send_text_download(
                            "rudra_analytics.json",
                            "application/json",
                            json.dumps(data, indent=2, default=str),
                        )
                    else:
                        rows = [
                            "metric,value",
                            f"total_conversations,{data['total_conversations']}",
                            f"ai_resolution_rate,{data['ai_resolution_rate']}",
                            f"escalation_rate,{data['escalation_rate']}",
                            f"avg_response_time_ms,{data['avg_response_time_ms']}",
                            f"p95_response_time_ms,{data['p95_response_time_ms']}",
                            f"csat_score,{data['csat_score']}",
                            f"csat_count,{data['csat_count']}",
                        ]
                        for item in data.get("top_intents", []):
                            rows.append(f"intent:{item['intent']},{item['count']}")
                        self._send_text_download(
                            "rudra_analytics.csv",
                            "text/csv",
                            "\n".join(rows) + "\n",
                        )
                elif path == "/api/conversations":
                    self._send_json(200, app.list_conversations_filtered(auth, params))
                elif path.startswith("/api/conversations/") and path.endswith("/export"):
                    cid = unquote(path[len("/api/conversations/") : -len("/export")])
                    conv = app.pipeline.sentiment_engine.get_conversation(cid)
                    if auth.role == Role.CHATBOT_USER:
                        app.pipeline._authorize(auth, Permission.QUERY)
                        if conv is None or conv.customer_id != auth.user_id:
                            raise AccessDeniedError("Cannot export another customer's conversation")
                    else:
                        app.pipeline._authorize(auth, Permission.VIEW_METRICS)
                    if conv is None:
                        self._send_json(404, {"error": f"Unknown conversation {cid!r}"})
                        return
                    payload = app._serialize_conversation(conv, include_sources=(auth.role != Role.CHATBOT_USER))
                    fmt = params.get("format", ["md"])[0].lower()
                    if fmt == "json":
                        self._send_text_download(
                            f"{cid}.json",
                            "application/json",
                            json.dumps(payload, indent=2, default=str),
                        )
                    else:
                        md_lines = [
                            f"# Conversation {conv.conversation_id}",
                            f"- **Customer**: {conv.customer_id}",
                            f"- **Status**: {payload['status']}",
                            f"- **Intent**: {conv.intent or 'unknown'} | **Sentiment**: {conv.sentiment} | **Language**: {conv.language}",
                            "",
                            "## Summary",
                            conv.summary or "N/A",
                            "",
                            "## Transcript",
                        ]
                        for t in conv.turns:
                            md_lines.append(f"- **{t.get('sender', 'unknown').upper()}** ({t.get('timestamp', '')}): {t.get('text', '')}")
                        self._send_text_download(f"{cid}.md", "text/markdown", "\n".join(md_lines) + "\n")
                elif path.startswith("/api/conversations/"):
                    cid = unquote(path.split("/api/conversations/", 1)[1])
                    conv = app.pipeline.sentiment_engine.get_conversation(cid)
                    auth_org = auth.org_id or auth.attributes.get("org_id", "org-store")
                    if conv is not None and app.pipeline.get_conversation_ops(cid)["org_id"] != auth_org:
                        raise AccessDeniedError("Cross-tenant conversation access denied")
                    if auth.role == Role.CHATBOT_USER:
                        app.pipeline._authorize(auth, Permission.QUERY)
                        if conv is None or conv.customer_id != auth.user_id:
                            raise AccessDeniedError("Cannot access another customer's conversation")
                    else:
                        app.pipeline._authorize(auth, Permission.VIEW_METRICS)
                    if conv is None:
                        self._send_json(404, {"error": f"Unknown conversation {cid!r}"})
                        return
                    self._send_json(200, app._serialize_conversation(conv, include_sources=(auth.role != Role.CHATBOT_USER), mask_internal_notes=(auth.role == Role.CHATBOT_USER)))
                elif path == "/api/kb/documents":
                    q = params.get("q", [""])[0]
                    self._send_json(200, app.get_kb_overview(auth, query=q))
                elif path == "/api/kb/versions":
                    self._send_json(200, [v.to_dict() for v in app.pipeline.list_versions(auth)])
                elif path == "/api/tickets":
                    if auth.role == Role.CHATBOT_USER:
                        app.pipeline._authorize(auth, Permission.QUERY)
                        mine = [
                            asdict(t)
                            for t in app.pipeline.tickets.list_tickets()
                            if t.customer_id == auth.user_id
                        ]
                        self._send_json(200, mine)
                    else:
                        app.pipeline._authorize(auth, Permission.VIEW_METRICS)
                        self._send_json(200, [asdict(t) for t in app.pipeline.list_tickets(auth)])
                elif path == "/api/agents":
                    app.pipeline._authorize(auth, Permission.VIEW_METRICS)
                    self._send_json(200, [asdict(a) for a in app.pipeline.tickets.list_agents()])
                elif path == "/api/escalations":
                    self._send_json(200, [asdict(e) for e in app.pipeline.list_sentiment_escalations(auth)])
                elif path == "/api/config":
                    app.pipeline._authorize(auth, Permission.VIEW_METRICS)
                    cfg = app.pipeline.config
                    llm_gen = getattr(app.pipeline.rag, "llm_generator", None)
                    gemini_status = (
                        llm_gen.status_dict()
                        if llm_gen is not None and callable(getattr(llm_gen, "status_dict", None))
                        else {"enabled": False, "provider": "gemini", "model": "gemini-2.0-flash", "key_hint": ""}
                    )
                    self._send_json(
                        200,
                        {
                            "bot_profile": app._ensure_bot_profile(),
                            "gemini": gemini_status,
                            "pipeline_config": {
                                "confidence_escalation_threshold": cfg.confidence_escalation_threshold,
                                "min_accuracy": cfg.min_accuracy,
                                "min_grounding": cfg.min_grounding,
                                "schedule_time_utc": cfg.schedule_time_utc,
                                "retry_delays_minutes": list(cfg.retry_delays_minutes),
                                "maintenance_window_start_utc": cfg.maintenance_window_start_utc,
                                "maintenance_window_end_utc": cfg.maintenance_window_end_utc,
                                "health_check_window_minutes": cfg.health_check_window_minutes,
                                "supported_languages": list(cfg.supported_languages),
                                "min_language_confidence": cfg.min_language_confidence,
                                "min_intent_confidence": cfg.min_intent_confidence,
                                "max_session_context_messages": cfg.max_session_context_messages,
                                "session_inactivity_timeout_minutes": cfg.session_inactivity_timeout_minutes,
                                "session_summary_retention_hours": cfg.session_summary_retention_hours,
                                "upload_retention_seconds": cfg.upload_retention_seconds,
                                "sync_processing_timeout_seconds": cfg.sync_processing_timeout_seconds,
                                "require_auth_for_queries": cfg.require_auth_for_queries,
                                "require_tokens": cfg.require_tokens,
                            },
                            "sla_policy": asdict(app.pipeline.tickets.sla_policy),
                            "business_hours": asdict(app.pipeline.tickets.business_hours),
                        },
                    )
                elif path == "/api/health":
                    self._send_json(200, asdict(app.pipeline.run_health_check(auth)))
                elif path == "/api/audit":
                    limit = int(params.get("limit", ["50"])[0])
                    self._send_json(200, app.pipeline.get_audit_events(auth, limit=limit))
                elif path == "/api/status":
                    self._send_json(200, app.pipeline.get_status(auth))
                elif path == "/api/users":
                    app.pipeline._authorize(auth, Permission.CONFIGURE)
                    org_id = auth.org_id or "org-store"
                    db_users = app.pipeline.db.query_all(
                        "SELECT user_id, role, org_id, display_name, email, is_active FROM users WHERE org_id = ? ORDER BY user_id ASC",
                        (org_id,),
                    )
                    if db_users:
                        self._send_json(200, db_users)
                    else:
                        users = [
                            {"user_id": uid, "role": r.value, "org_id": org_id}
                            for (uorg, uid), (r, _) in sorted(app.pipeline.access._principals_by_org.items())
                            if uorg == org_id
                        ]
                        self._send_json(200, users)
                elif path in ("/api/orgs", "/api/v1/orgs"):
                    org_id = auth.org_id or "org-store"
                    if auth.role == Role.ADMIN:
                        self._send_json(
                            200,
                            [o.to_dict() for o in app.pipeline.orgs.list_organizations()],
                        )
                    else:
                        org = app.pipeline.orgs.get_organization(org_id)
                        self._send_json(200, [org.to_dict()] if org else [])
                else:
                    mod_res = dispatch_modular_get(app, auth, path, params)
                    if mod_res is not None:
                        self._send_json(mod_res[0], mod_res[1])
                    else:
                        self._send_json(404, {"error": f"Unknown endpoint {path}"})
            except PayloadTooLargeError as exc:
                self._send_json(413, {"error": str(exc)})
            except AccessDeniedError as exc:
                self._send_json(403, {"error": str(exc)})
            except PipelineError as exc:
                self._send_json(400, {"error": str(exc)})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = normalize_api_path(parsed.path)
            params = parse_qs(parsed.query)

            if path in ("/api/auth/login", "/api/v1/auth/login"):
                if not self._check_rate_limit("auth_login", limit=30):
                    return
                try:
                    body = self._read_json()
                    res = app.login(
                        str(body.get("user_id", "")),
                        str(body.get("token", "")),
                        org_id=str(body.get("org_id", "org-store")),
                    )
                    self._send_json(200, res)
                except AccessDeniedError as exc:
                    self._send_json(401, {"error": str(exc)})
                except Exception as exc:
                    self._send_json(400, {"error": str(exc)})
                return

            if path in ("/api/auth/demo", "/api/v1/auth/demo"):
                try:
                    body = self._read_json()
                    res = app.demo_login(
                        str(body.get("user_id", "operator")),
                        org_id=str(body.get("org_id", "org-store")),
                    )
                    self._send_json(200, res)
                except AccessDeniedError as exc:
                    self._send_json(403, {"error": str(exc)})
                except Exception as exc:
                    self._send_json(400, {"error": str(exc)})
                return

            auth = self._extract_auth(params)
            if auth is None:
                self._send_json(401, {"error": "Authentication required"})
                return

            try:
                body = self._read_json()
                if path in ("/api/auth/sse-ticket", "/api/v1/auth/sse-ticket"):
                    self._send_json(200, app.create_sse_ticket(auth))
                elif path in ("/api/orgs", "/api/v1/orgs"):
                    app.pipeline._authorize(auth, Permission.MANAGE_ORGS)
                    created = app.pipeline.orgs.create_organization(
                        org_id=body.get("org_id"),
                        name=str(body["name"]),
                        slug=body.get("slug"),
                        industry=str(body.get("industry", "ecommerce")),
                        settings=body.get("settings"),
                        branding=body.get("branding"),
                    )
                    if app.bootstrap_demo_users:
                        now_iso = app.pipeline.clock.now().isoformat()
                        with app.pipeline.db.transaction() as conn:
                            for uid, tok in app._demo_credentials.items():
                                r = Role.CHATBOT_USER if uid == "customer" else Role(
                                    "admin" if uid == "admin" else ("operator" if uid == "operator" else ("editor" if uid == "editor" else "viewer"))
                                )
                                app.pipeline.access.register_principal(uid, r, tok, org_id=created.org_id)
                                conn.execute(
                                    "INSERT OR IGNORE INTO users (org_id, user_id, role, token_digest, display_name, email, is_active, created_at) VALUES (?, ?, ?, ?, ?, '', 1, ?)",
                                    (created.org_id, uid, r.value, hash_token(tok), uid.title(), now_iso),
                                )
                    self._send_json(201, created.to_dict())
                elif path == "/api/conversations":
                    if not self._check_rate_limit("chat", limit=180):
                        return
                    self._send_json(200, app.post_customer_message(auth, body))
                elif path.startswith("/api/conversations/") and path.endswith("/agent-reply"):
                    cid = unquote(path[len("/api/conversations/") : -len("/agent-reply")])
                    app.pipeline._authorize(auth, Permission.ACTIVATE)
                    msg = str(body.get("message", "")).strip()
                    if not msg:
                        raise ValueError("message is required")
                    conv = app.pipeline.sentiment_engine.add_agent_reply(
                        conversation_id=cid, agent_id=auth.user_id, message=msg
                    )
                    payload = app._serialize_conversation(conv, include_sources=True)
                    app.events.publish("agent_message", {"conversation_id": cid, "conversation": payload})
                    app.events.publish("conversation_updated", payload)
                    self._send_json(200, payload)
                elif path.startswith("/api/conversations/") and path.endswith("/resolve"):
                    cid = unquote(path[len("/api/conversations/") : -len("/resolve")])
                    conv = app.pipeline.resolve_conversation(auth, cid)
                    payload = app._serialize_conversation(conv, include_sources=True)
                    app.events.publish("conversation_updated", payload)
                    self._send_json(200, payload)
                elif path.startswith("/api/conversations/") and path.endswith("/escalate"):
                    cid = unquote(path[len("/api/conversations/") : -len("/escalate")])
                    app.pipeline._authorize(auth, Permission.ACTIVATE)
                    reason = str(body.get("reason") or "Escalated by support operator")
                    conv, esc = app.pipeline.sentiment_engine.manual_escalate(
                        conversation_id=cid, actor=auth.user_id, reason=reason
                    )
                    if body.get("create_ticket", True):
                        turns = [
                            ConversationTurn(t["sender"], t["text"], t.get("timestamp"))
                            for t in conv.turns
                        ]
                        t_res = app.pipeline.convert_conversation_to_tickets(
                            turns=turns,
                            customer_id=conv.customer_id,
                            contact_email=body.get("contact_email"),
                            auth=auth,
                        )
                        if t_res.tickets:
                            conv.ticket_id = t_res.tickets[0].ticket_id
                            convs = app.pipeline.sentiment_engine._load_json(
                                app.pipeline.sentiment_engine._conversations_path, {}
                            )
                            if cid in convs:
                                convs[cid]["ticket_id"] = conv.ticket_id
                                app.pipeline.sentiment_engine._save_json(
                                    app.pipeline.sentiment_engine._conversations_path, convs
                                )
                            app.events.publish("ticket_updated", asdict(t_res.tickets[0]))
                    payload = app._serialize_conversation(conv, include_sources=True)
                    app.events.publish("escalation_triggered", asdict(esc))
                    app.events.publish("conversation_updated", payload)
                    self._send_json(200, payload)
                elif path.startswith("/api/conversations/") and path.endswith("/read"):
                    cid = unquote(path[len("/api/conversations/") : -len("/read")])
                    app.pipeline._authorize(auth, Permission.VIEW_METRICS)
                    conv = app.pipeline.sentiment_engine.mark_read(cid)
                    payload = app._serialize_conversation(conv, include_sources=True)
                    app.events.publish("conversation_updated", payload)
                    self._send_json(200, payload)
                elif path.startswith("/api/conversations/") and path.endswith("/csat"):
                    cid = unquote(path[len("/api/conversations/") : -len("/csat")])
                    app.pipeline._authorize(auth, Permission.QUERY)
                    existing = app.pipeline.sentiment_engine.get_conversation(cid)
                    if existing and auth.role == Role.CHATBOT_USER and existing.customer_id != auth.user_id:
                        raise AccessDeniedError("Cannot rate another customer's conversation")
                    conv = app.pipeline.sentiment_engine.set_csat(cid, int(body["score"]))
                    payload = app._serialize_conversation(conv, include_sources=(auth.role != Role.CHATBOT_USER))
                    app.events.publish("conversation_updated", payload)
                    self._send_json(200, payload)
                elif path.startswith("/api/conversations/") and path.endswith("/attachment"):
                    cid = unquote(path[len("/api/conversations/") : -len("/attachment")])
                    app.pipeline._authorize(auth, Permission.QUERY)
                    existing = app.pipeline.sentiment_engine.get_conversation(cid)
                    if existing and auth.role == Role.CHATBOT_USER and existing.customer_id != auth.user_id:
                        raise AccessDeniedError("Cannot attach to another customer's conversation")
                    eff_customer = auth.user_id if auth.role == Role.CHATBOT_USER else str(body.get("customer_id", auth.user_id))
                    raw_bytes = base64.b64decode(body["content_base64"])
                    att = AttachmentInput(
                        filename=str(body["filename"]),
                        content=raw_bytes,
                        kind=AttachmentKind(body.get("kind", "image")),
                    )
                    raw_msg = str(body.get("message") or "").strip()
                    mm_resp = app.pipeline.analyze_request(
                        raw_msg or "Please review attachment",
                        attachments=[att],
                        auth=auth,
                    )
                    outcome = app.pipeline.chat_with_sentiment(
                        conversation_id=cid,
                        customer_id=eff_customer,
                        message=f"[Attachment: {att.filename}] {raw_msg}".strip(),
                        auth=auth,
                        precomputed_policy_core=mm_resp.answer,
                        precomputed_cited_doc_ids=mm_resp.cited_doc_ids,
                    )
                    if mm_resp.escalated and not outcome.escalated:
                        _, sec_esc = app.pipeline.sentiment_engine.manual_escalate(
                            conversation_id=cid,
                            actor="security_policy",
                            reason=mm_resp.escalation_reason or "Escalated during attachment inspection",
                        )
                        app.events.publish("escalation_triggered", asdict(sec_esc))
                    elif outcome.escalated and outcome.escalation is not None:
                        app.events.publish("escalation_triggered", asdict(outcome.escalation))
                    conv = app.pipeline.sentiment_engine.get_conversation(cid)
                    payload = app._serialize_conversation(conv, include_sources=(auth.role != Role.CHATBOT_USER)) if conv else {}
                    app.events.publish("conversation_updated", payload)
                    self._send_json(200, {"multimodal": asdict(mm_resp), "conversation": payload})
                elif path == "/api/kb/upload":
                    self._send_json(200, app.upload_kb_document(auth, body))
                elif path == "/api/kb/update":
                    app.pipeline._authorize(auth, Permission.STAGE)
                    out = app.pipeline.run_update(auth)
                    if out.status == "activated":
                        app._sync_rag_snapshot()
                    app.events.publish("kb_status_changed", {"update_status": out.status})
                    self._send_json(200, asdict(out))
                elif path == "/api/kb/activate":
                    rec = app.pipeline.activate_version(auth, version_id=body.get("version_id"))
                    app._sync_rag_snapshot()
                    app.events.publish("kb_status_changed", {"activated": rec.version_id})
                    self._send_json(200, rec.to_dict())
                elif path == "/api/kb/rollback":
                    rec = app.pipeline.rollback(
                        auth,
                        target_version_id=body.get("target_version_id"),
                        reason=str(body.get("reason", "ui_manual_rollback")),
                    )
                    app._sync_rag_snapshot()
                    app.events.publish("kb_status_changed", {"rolled_back_to": rec.version_id})
                    self._send_json(200, rec.to_dict())
                elif path == "/api/tickets/evaluate-slas":
                    res = app.pipeline.evaluate_ticket_slas(auth)
                    for esc in app.pipeline.sentiment_engine.evaluate_unresolved_conversations():
                        app.events.publish("escalation_triggered", asdict(esc))
                    self._send_json(200, [asdict(t) for t in res])
                elif path == "/api/escalations/evaluate":
                    escs = app.pipeline.evaluate_sentiment_escalations(auth)
                    for esc in escs:
                        app.events.publish("escalation_triggered", asdict(esc))
                    self._send_json(200, [asdict(e) for e in escs])
                elif path == "/api/agents":
                    ag = SupportAgent(
                        agent_id=str(body["agent_id"]),
                        name=str(body["name"]),
                        team=str(body["team"]),
                        skills=list(body.get("skills", [])),
                        available=bool(body.get("available", True)),
                        active_tickets=int(body.get("active_tickets", 0)),
                        max_capacity=int(body.get("max_capacity", 5)),
                    )
                    self._send_json(200, asdict(app.pipeline.register_support_agent(auth, ag)))
                elif path == "/api/tick":
                    res = app.pipeline.tick(auth)
                    self._send_json(200, asdict(res))
                elif path == "/api/cleanup-uploads":
                    self._send_json(200, {"deleted": app.pipeline.cleanup_expired_uploads(auth)})
                elif path == "/api/users":
                    app.pipeline.register_user(
                        admin_auth=auth,
                        user_id=str(body["user_id"]),
                        role=Role(body["role"]),
                        token=str(body["token"]),
                        org_id=body.get("org_id") or auth.org_id,
                        display_name=str(body.get("display_name", "")),
                        email=str(body.get("email", "")),
                    )
                    self._send_json(200, {"status": "registered", "user_id": body["user_id"], "org_id": body.get("org_id") or auth.org_id})
                else:
                    mod_res = dispatch_modular_post(app, auth, path, body)
                    if mod_res is not None:
                        self._send_json(mod_res[0], mod_res[1])
                    else:
                        self._send_json(404, {"error": f"Unknown endpoint {path}"})
            except PayloadTooLargeError as exc:
                self._send_json(413, {"error": str(exc)})
            except AccessDeniedError as exc:
                self._send_json(403, {"error": str(exc)})
            except MaintenanceWindowError as exc:
                self._send_json(409, {"error": str(exc)})
            except (PipelineError, ValueError, KeyError) as exc:
                self._send_json(400, {"error": str(exc)})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

        def do_PATCH(self) -> None:
            parsed = urlparse(self.path)
            path = normalize_api_path(parsed.path)
            params = parse_qs(parsed.query)
            auth = self._extract_auth(params)
            if auth is None:
                self._send_json(401, {"error": "Authentication required"})
                return
            try:
                body = self._read_json()
                if path == "/api/config":
                    app.pipeline._authorize(auth, Permission.CONFIGURE)
                    if "bot_profile" in body:
                        app._save_bot_profile(body["bot_profile"])
                    cfg = app.pipeline.config
                    pc = body.get("pipeline_config", {})
                    for attr in (
                        "confidence_escalation_threshold",
                        "min_accuracy",
                        "min_grounding",
                        "schedule_time_utc",
                        "maintenance_window_start_utc",
                        "maintenance_window_end_utc",
                        "health_check_window_minutes",
                        "min_language_confidence",
                        "min_intent_confidence",
                        "max_session_context_messages",
                        "session_inactivity_timeout_minutes",
                        "session_summary_retention_hours",
                        "upload_retention_seconds",
                        "sync_processing_timeout_seconds",
                    ):
                        if attr in pc:
                            setattr(cfg, attr, pc[attr])
                    if "supported_languages" in pc:
                        cfg.supported_languages = tuple(pc["supported_languages"])
                    cfg.__post_init__()

                    gem_payload = body.get("gemini")
                    if isinstance(gem_payload, dict):
                        llm_gen = getattr(app.pipeline.rag, "llm_generator", None)
                        if llm_gen is not None and callable(getattr(llm_gen, "configure", None)):
                            new_key = gem_payload.get("api_key")
                            if gem_payload.get("clear_key"):
                                llm_gen.configure(api_key="")
                            elif isinstance(new_key, str) and new_key.strip():
                                llm_gen.configure(api_key=new_key.strip())
                            llm_gen.configure(
                                model=gem_payload.get("model"),
                                provider=gem_payload.get("provider"),
                            )

                    sla_payload = body.get("sla_policy")
                    bh_payload = body.get("business_hours")
                    sla_obj = (
                        SLAPolicy(**sla_payload) if sla_payload else None
                    )
                    bh_obj = (
                        BusinessHoursConfig(
                            start_hhmm=bh_payload.get("start_hhmm", app.pipeline.tickets.business_hours.start_hhmm),
                            end_hhmm=bh_payload.get("end_hhmm", app.pipeline.tickets.business_hours.end_hhmm),
                            weekend_days=tuple(bh_payload.get("weekend_days", app.pipeline.tickets.business_hours.weekend_days)),
                            holidays=tuple(bh_payload.get("holidays", app.pipeline.tickets.business_hours.holidays)),
                        )
                        if bh_payload
                        else None
                    )
                    if sla_obj or bh_obj:
                        app.pipeline.update_sla_conditions(
                            auth, sla_policy=sla_obj, business_hours=bh_obj
                        )
                    self._send_json(200, {"status": "updated"})
                else:
                    mod_res = dispatch_modular_patch(app, auth, path, body)
                    if mod_res is not None:
                        self._send_json(mod_res[0], mod_res[1])
                    else:
                        self._send_json(404, {"error": f"Unknown endpoint {path}"})
            except PayloadTooLargeError as exc:
                self._send_json(413, {"error": str(exc)})
            except AccessDeniedError as exc:
                self._send_json(403, {"error": str(exc)})
            except (PipelineError, ValueError, KeyError) as exc:
                self._send_json(400, {"error": str(exc)})

        def do_DELETE(self) -> None:
            parsed = urlparse(self.path)
            path = normalize_api_path(parsed.path)
            params = parse_qs(parsed.query)
            auth = self._extract_auth(params)
            if auth is None:
                self._send_json(401, {"error": "Authentication required"})
                return
            try:
                if path.startswith("/api/kb/documents/"):
                    app.pipeline._authorize(auth, Permission.ACTIVATE)
                    doc_id = unquote(path[len("/api/kb/documents/") :])
                    if ".." in Path(doc_id).parts:
                        raise ValueError("Invalid doc_id")
                    target = (app.pipeline.config.source_dir / doc_id).resolve()
                    src_root = app.pipeline.config.source_dir.resolve()
                    if not str(target).startswith(str(src_root)) or not target.is_file():
                        self._send_json(404, {"error": f"Document not found: {doc_id}"})
                        return
                    target.unlink()
                    app.pipeline.rag.remove_document(doc_id)
                    out = app.pipeline.run_update(auth)
                    if out.status == "activated":
                        app._sync_rag_snapshot()
                    app.events.publish("kb_status_changed", {"deleted": doc_id, "update_status": out.status})
                    self._send_json(200, {"deleted": doc_id, "update_outcome": asdict(out)})
                else:
                    self._send_json(404, {"error": f"Unknown endpoint {path}"})
            except PayloadTooLargeError as exc:
                self._send_json(413, {"error": str(exc)})
            except AccessDeniedError as exc:
                self._send_json(403, {"error": str(exc)})
            except (PipelineError, ValueError) as exc:
                self._send_json(400, {"error": str(exc)})

    return ThreadingHTTPServer((host, port), Handler)


def serve_forever(
    config: PipelineConfig,
    *,
    host: str = "127.0.0.1",
    port: int = 8080,
    eval_cases: list | None = None,
) -> None:
    """Start Rudra — The Service Bot HTTP + SSE server."""
    pipeline = KnowledgeBasePipeline(config=config, eval_cases=eval_cases)
    app = RudraBackendApp(pipeline=pipeline, bootstrap_demo_users=True)
    if config.source_dir.exists() and any(config.source_dir.iterdir()):
        if pipeline.versions.get_active_version_id() is None:
            try:
                adm_tok = os.environ.get("RUDRA_ADMIN_TOKEN") or "rudra-admin"
                pipeline.run_update(AuthContext("admin", Role.ADMIN, adm_tok))
            except (MaintenanceWindowError, PipelineError):
                pass
        app._sync_rag_snapshot()
        if not pipeline.rag.list_documents():
            pipeline.rag.load_directory(config.source_dir)
    server = create_http_server(app, host=host, port=port)
    print(f"Rudra — The Service Bot running at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Rudra server...")
    finally:
        server.server_close()
