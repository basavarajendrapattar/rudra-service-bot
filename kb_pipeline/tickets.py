"""Structured support ticket conversion, priority/SLA engine, skill routing, deduplication, and masked handoffs."""

from __future__ import annotations

import json
import os
import re
import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, time, timedelta
from enum import Enum
from pathlib import Path
from typing import Any

from .clock import Clock
from .config import parse_hhmm
from .extraction import extract_entities
from .ingestion import jaccard_similarity, tokenize
from .models import ChatResponse, ExtractedEntities, MultimodalChatResponse
from .monitoring import AuditLogger, MetricsCollector
from .security import SensitiveDataMasker


class TicketStatus(str, Enum):
    PENDING_INFO = "pending_info"
    OPEN = "open"
    QUEUED_AFTER_HOURS = "queued_after_hours"
    QUEUED_UNAVAILABLE = "queued_unavailable"
    ASSIGNED = "assigned"
    ESCALATED = "escalated"
    DUPLICATE = "duplicate"
    RESOLVED = "resolved"


class TicketPriority(str, Enum):
    P1 = "P1"  # Critical
    P2 = "P2"  # High
    P3 = "P3"  # Medium
    P4 = "P4"  # Low


@dataclass
class ConversationTurn:
    """Single message turn in an unresolved customer conversation."""

    sender: str  # "customer" | "bot" | "agent"
    text: str
    timestamp: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class BusinessHoursConfig:
    """Configurable business hours, weekends, and holidays (UTC)."""

    start_hhmm: str = "09:00"
    end_hhmm: str = "17:00"
    weekend_days: tuple[int, ...] = (5, 6)  # Saturday=5, Sunday=6
    holidays: tuple[str, ...] = ()  # ISO YYYY-MM-DD strings

    def __post_init__(self) -> None:
        start = parse_hhmm(self.start_hhmm)
        end = parse_hhmm(self.end_hhmm)
        if end <= start:
            raise ValueError("BusinessHoursConfig end_hhmm must be after start_hhmm")
        self.weekend_days = tuple(sorted(set(self.weekend_days)))
        self.holidays = tuple(sorted(set(self.holidays)))

    def is_working_day(self, d: date) -> bool:
        if d.weekday() in self.weekend_days:
            return False
        if d.isoformat() in self.holidays:
            return False
        return True

    def is_business_hours(self, dt: datetime) -> bool:
        if not self.is_working_day(dt.date()):
            return False
        start = parse_hhmm(self.start_hhmm)
        end = parse_hhmm(self.end_hhmm)
        t = dt.timetz().replace(tzinfo=None)
        return start <= t < end

    def next_business_open(self, dt: datetime) -> datetime:
        """Return the next datetime at or after `dt` that is within business hours."""
        if self.is_business_hours(dt):
            return dt
        start = parse_hhmm(self.start_hhmm)
        end = parse_hhmm(self.end_hhmm)
        cur_date = dt.date()
        t = dt.timetz().replace(tzinfo=None)

        if self.is_working_day(cur_date) and t < start:
            return datetime.combine(cur_date, start, tzinfo=dt.tzinfo)

        # Otherwise advance day by day until a working day is found (guard 3660 days)
        for offset in range(1, 3660):
            cand_date = cur_date + timedelta(days=offset)
            if self.is_working_day(cand_date):
                return datetime.combine(cand_date, start, tzinfo=dt.tzinfo)
        return dt


@dataclass
class SLAPolicy:
    """Configurable SLA limits and priority thresholds (supports runtime updates)."""

    allowed_minutes_by_priority: dict[str, int] = field(
        default_factory=lambda: {
            "P1": 60,
            "P2": 240,
            "P3": 480,
            "P4": 1440,
        }
    )
    warning_threshold_ratio: float = 0.75
    count_business_hours_only: bool = True
    mandatory_fields: tuple[str, ...] = ("customer", "contact", "issue", "order_or_product")
    duplicate_similarity_threshold: float = 0.80
    group_similarity_threshold: float = 0.45
    priority_cutoffs: dict[str, int] = field(
        default_factory=lambda: {"P1": 80, "P2": 55, "P3": 30}
    )

    def allowed_minutes_for(self, priority: TicketPriority) -> int:
        return int(self.allowed_minutes_by_priority.get(priority.value, 480))


def business_minutes_between(
    start_dt: datetime,
    end_dt: datetime,
    business_hours: BusinessHoursConfig,
    *,
    business_hours_only: bool = True,
) -> float:
    """Calculate elapsed minutes excluding configured weekends and holidays."""
    if end_dt <= start_dt:
        return 0.0

    start_time_cfg = parse_hhmm(business_hours.start_hhmm)
    end_time_cfg = parse_hhmm(business_hours.end_hhmm)

    total_minutes = 0.0
    cur_date = start_dt.date()
    end_date = end_dt.date()

    while cur_date <= end_date:
        if business_hours.is_working_day(cur_date):
            if business_hours_only:
                win_start = datetime.combine(cur_date, start_time_cfg, tzinfo=start_dt.tzinfo)
                win_end = datetime.combine(cur_date, end_time_cfg, tzinfo=start_dt.tzinfo)
            else:
                win_start = datetime.combine(cur_date, time(0, 0), tzinfo=start_dt.tzinfo)
                win_end = win_start + timedelta(days=1)

            eff_start = max(start_dt, win_start)
            eff_end = min(end_dt, win_end)
            if eff_end > eff_start:
                total_minutes += (eff_end - eff_start).total_seconds() / 60.0
        cur_date += timedelta(days=1)

    return round(total_minutes, 3)


@dataclass
class SupportAgent:
    """Support agent profile with skills, availability, and current ticket load."""

    agent_id: str
    name: str
    team: str
    skills: list[str] = field(default_factory=list)
    available: bool = True
    active_tickets: int = 0
    max_capacity: int = 5


@dataclass
class TicketPriorityBreakdown:
    """Explainable breakdown of calculated ticket priority."""

    score: int
    priority: TicketPriority
    severity: str
    sentiment: str
    waiting_time_minutes: float
    customer_impact: str
    components: dict[str, int]


@dataclass
class Ticket:
    """Structured support ticket with routing, SLA tracking, grouping, and masked handoff."""

    ticket_id: str
    created_at: str
    updated_at: str
    status: TicketStatus
    priority: TicketPriority
    priority_breakdown: TicketPriorityBreakdown
    customer_id: str
    customer_name: str | None
    contact_details_masked: dict[str, str]
    order_details: dict[str, Any]
    product_info: list[str]
    error_codes: list[str]
    issue_summary_masked: str
    issue_category: str
    required_skills: list[str]
    evidence: list[dict[str, Any]]
    missing_mandatory_fields: list[str] = field(default_factory=list)
    assigned_agent_id: str | None = None
    assigned_team: str | None = None
    routing_note: str | None = None
    next_routing_window_at: str | None = None
    sla_started_at: str = ""
    sla_allowed_minutes: int = 480
    sla_elapsed_minutes: float = 0.0
    sla_warning_triggered: bool = False
    sla_warning_at: str | None = None
    sla_breached: bool = False
    sla_breached_at: str | None = None
    escalated_at: str | None = None
    duplicate_of: str | None = None
    merged_duplicate_ids: list[str] = field(default_factory=list)
    group_id: str | None = None
    handoff_summary_masked: str = ""


@dataclass
class TicketCreationResult:
    """Outcome of converting an unresolved conversation into one or more tickets."""

    tickets: list[Ticket]
    clarification_required: bool
    missing_mandatory_fields: list[str]
    clarification_message: str | None
    duplicate_ticket_ids: list[str] = field(default_factory=list)
    grouped_ticket_ids: list[str] = field(default_factory=list)
    split_count: int = 1


_EMAIL_EXTRACT_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_EXTRACT_RE = re.compile(
    r"(?<!\w)(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]\d{3}[-.\s]\d{4}(?!\w)"
)
_NAME_EXTRACT_RE = re.compile(
    r"\b(?:my name is|i am|this is|customer[:=])\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\b"
)

_SEVERITY_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    (
        "critical",
        (
            "outage", "production down", "system down", "data loss", "security breach",
            "unauthorized", "fraud", "charged twice", "double charged", "cannot login",
            "locked out", "http 500", "http 503", "emergency", "urgent",
        ),
    ),
    (
        "high",
        (
            "broken", "failed", "failing", "error", "err_", "err-", "crash", "blocked",
            "not working", "missing order", "wrong item", "damaged", "refund",
        ),
    ),
    (
        "medium",
        (
            "delay", "delayed", "slow", "question", "mismatch", "clarify", "billing",
            "invoice", "update", "change",
        ),
    ),
]

_NEGATIVE_SENTIMENT_WORDS = (
    "angry", "furious", "unacceptable", "terrible", "horrible", "worst",
    "frustrated", "ridiculous", "scam", "lawsuit", "cancel immediately",
    "fed up", "disappointed", "outraged", "useless", "awful",
)
_POSITIVE_SENTIMENT_WORDS = ("thanks", "thank you", "appreciate", "great", "please help")


def detect_severity(text: str, error_codes: list[str]) -> str:
    low = text.lower()
    for level, words in _SEVERITY_KEYWORDS:
        if any(w in low for w in words):
            return level
    if error_codes:
        return "high"
    return "low"


def detect_sentiment(text: str) -> str:
    low = text.lower()
    neg_hits = sum(1 for w in _NEGATIVE_SENTIMENT_WORDS if w in low)
    exclamations = text.count("!")
    upper_words = sum(1 for w in text.split() if len(w) >= 4 and w.isupper())
    if neg_hits >= 2 or (neg_hits >= 1 and (exclamations >= 2 or upper_words >= 2)):
        return "angry"
    if neg_hits >= 1 or exclamations >= 3:
        return "frustrated"
    if any(w in low for w in _POSITIVE_SENTIMENT_WORDS):
        return "positive"
    return "neutral"


def infer_category_and_skills(
    text: str,
    entities: ExtractedEntities,
) -> tuple[str, list[str]]:
    low = text.lower()
    skills: list[str] = []
    category = "general_support"

    if any(k in low for k in ("refund", "invoice", "charged", "billing", "payment", "amount")) or entities.amounts:
        category = "billing"
        skills.append("billing")
    if entities.error_codes or any(
        k in low
        for k in (
            "error", "crash", "bug", "timeout", "gateway", "api",
            "firmware", "login", "broken", "not working", "won't turn on",
            "device", "hardware",
        )
    ):
        if category == "general_support":
            category = "technical"
        skills.append("technical")
    if any(k in low for k in ("shipping", "delivery", "damaged", "missing", "package", "tracking")):
        if category == "general_support":
            category = "shipping"
        skills.append("shipping")
    if any(k in low for k in ("security", "unauthorized", "breach", "fraud")):
        category = "security"
        skills.append("security")

    if not skills:
        skills.append("general")
    return category, list(dict.fromkeys(skills))


def calculate_priority(
    *,
    severity: str,
    sentiment: str,
    waiting_time_minutes: float,
    customer_impact: str,
    sla_policy: SLAPolicy,
) -> TicketPriorityBreakdown:
    """Compute explainable priority score from severity, sentiment, wait time, impact, and SLA cutoffs."""
    sev_scores = {"critical": 45, "high": 30, "medium": 18, "low": 8}
    sent_scores = {"angry": 20, "frustrated": 14, "neutral": 5, "positive": 0}
    impact_scores = {
        "enterprise": 25,
        "vip": 22,
        "multi_user": 20,
        "blocking": 18,
        "single_user": 8,
    }

    sev_pts = sev_scores.get(severity.lower(), 10)
    sent_pts = sent_scores.get(sentiment.lower(), 5)
    imp_pts = impact_scores.get(customer_impact.lower(), 8)
    wait_pts = min(20, int(max(0.0, waiting_time_minutes) // 15) * 5)

    total = sev_pts + sent_pts + imp_pts + wait_pts
    cutoffs = sla_policy.priority_cutoffs
    if total >= cutoffs.get("P1", 80):
        priority = TicketPriority.P1
    elif total >= cutoffs.get("P2", 55):
        priority = TicketPriority.P2
    elif total >= cutoffs.get("P3", 30):
        priority = TicketPriority.P3
    else:
        priority = TicketPriority.P4

    return TicketPriorityBreakdown(
        score=total,
        priority=priority,
        severity=severity,
        sentiment=sentiment,
        waiting_time_minutes=round(waiting_time_minutes, 2),
        customer_impact=customer_impact,
        components={
            "severity": sev_pts,
            "sentiment": sent_pts,
            "customer_impact": imp_pts,
            "waiting_time": wait_pts,
        },
    )


_UNRELATED_SPLIT_RE = re.compile(
    r"(?:\badditionally\b|\balso,?\s+unrelated|\bseparate\s+issue\b|\bunrelated\s+question\b|\bon\s+another\s+note\b|;\s*also\b)",
    re.IGNORECASE,
)


def split_unrelated_issue_segments(
    customer_messages: list[str],
) -> list[str]:
    """Separate unrelated customer issues into independent segments while keeping related sentences together."""
    raw_segments: list[str] = []
    for msg in customer_messages:
        parts = [p.strip() for p in _UNRELATED_SPLIT_RE.split(msg) if p.strip()]
        raw_segments.extend(parts if parts else [msg.strip()])

    if len(raw_segments) <= 1:
        return [seg for seg in raw_segments if seg]

    # Merge segments back together if they share order IDs, error codes, products, or category
    merged: list[str] = [raw_segments[0]]
    for seg in raw_segments[1:]:
        prev = merged[-1]
        e_prev = extract_entities(prev)
        e_seg = extract_entities(seg)
        cat_prev, _ = infer_category_and_skills(prev, e_prev)
        cat_seg, _ = infer_category_and_skills(seg, e_seg)

        shares_order = bool(set(e_prev.order_ids) & set(e_seg.order_ids))
        shares_err = bool(set(e_prev.error_codes) & set(e_seg.error_codes))
        shares_prod = bool(set(e_prev.product_info) & set(e_seg.product_info))
        sim = jaccard_similarity(set(tokenize(prev)), set(tokenize(seg)))

        if shares_order or shares_err or shares_prod or (cat_prev == cat_seg and sim >= 0.20):
            merged[-1] = f"{prev} {seg}"
        else:
            merged.append(seg)
    return merged


class TicketWorkflowManager:
    """Converts unresolved conversations into tickets, enforces SLAs, routes by skills/hours, and builds masked handoffs."""

    def __init__(
        self,
        *,
        state_dir: Path,
        clock: Clock,
        metrics: MetricsCollector,
        audit: AuditLogger,
        masker: SensitiveDataMasker | None = None,
        sla_policy: SLAPolicy | None = None,
        business_hours: BusinessHoursConfig | None = None,
    ) -> None:
        self.state_dir = Path(state_dir)
        self.clock = clock
        self.metrics = metrics
        self.audit = audit
        self.masker = masker or SensitiveDataMasker()
        self.sla_policy = sla_policy or SLAPolicy()
        self.business_hours = business_hours or BusinessHoursConfig()
        self._lock = threading.Lock()
        self.state_dir.mkdir(parents=True, exist_ok=True)

    @property
    def _tickets_path(self) -> Path:
        return self.state_dir / "tickets.json"

    @property
    def _agents_path(self) -> Path:
        return self.state_dir / "agents.json"

    def _load_tickets_raw(self) -> dict[str, dict[str, Any]]:
        if not self._tickets_path.exists():
            return {}
        return json.loads(self._tickets_path.read_text(encoding="utf-8"))

    def _save_tickets_raw(self, data: dict[str, dict[str, Any]]) -> None:
        tmp = self._tickets_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, self._tickets_path)

    def _load_agents_raw(self) -> dict[str, dict[str, Any]]:
        if not self._agents_path.exists():
            return {}
        return json.loads(self._agents_path.read_text(encoding="utf-8"))

    def _save_agents_raw(self, data: dict[str, dict[str, Any]]) -> None:
        tmp = self._agents_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, self._agents_path)

    @staticmethod
    def _ticket_to_dict(t: Ticket) -> dict[str, Any]:
        d = asdict(t)
        d["status"] = t.status.value
        d["priority"] = t.priority.value
        d["priority_breakdown"]["priority"] = t.priority_breakdown.priority.value
        return d

    @staticmethod
    def _ticket_from_dict(d: dict[str, Any]) -> Ticket:
        payload = dict(d)
        payload["status"] = TicketStatus(payload["status"])
        payload["priority"] = TicketPriority(payload["priority"])
        pb = dict(payload["priority_breakdown"])
        pb["priority"] = TicketPriority(pb["priority"])
        payload["priority_breakdown"] = TicketPriorityBreakdown(**pb)
        return Ticket(**payload)

    def register_agent(self, agent: SupportAgent) -> SupportAgent:
        with self._lock:
            agents = self._load_agents_raw()
            agents[agent.agent_id] = asdict(agent)
            self._save_agents_raw(agents)
        return agent

    def set_agent_availability(self, agent_id: str, available: bool) -> SupportAgent:
        with self._lock:
            agents = self._load_agents_raw()
            if agent_id not in agents:
                raise KeyError(f"Unknown agent {agent_id!r}")
            agents[agent_id]["available"] = available
            self._save_agents_raw(agents)
            return SupportAgent(**agents[agent_id])

    def list_agents(self) -> list[SupportAgent]:
        with self._lock:
            return [SupportAgent(**v) for v in self._load_agents_raw().values()]

    def update_sla_policy(
        self,
        *,
        sla_policy: SLAPolicy | None = None,
        business_hours: BusinessHoursConfig | None = None,
        actor: str = "system",
    ) -> list[Ticket]:
        """Update SLA conditions or business hours at runtime and immediately re-evaluate active tickets."""
        if sla_policy is not None:
            self.sla_policy = sla_policy
        if business_hours is not None:
            self.business_hours = business_hours

        self.audit.log(
            event_type="SLA_POLICY_UPDATED_RUNTIME",
            actor=actor,
            outcome="updated",
            details={
                "allowed_minutes": self.sla_policy.allowed_minutes_by_priority,
                "warning_ratio": self.sla_policy.warning_threshold_ratio,
                "weekends": list(self.business_hours.weekend_days),
                "holidays": list(self.business_hours.holidays),
                "business_hours": f"{self.business_hours.start_hhmm}-{self.business_hours.end_hhmm}",
            },
        )
        return self.evaluate_slas_and_route(actor=actor)

    def create_from_conversation(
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
        actor: str = "ticket_workflow",
    ) -> TicketCreationResult:
        """Convert an unresolved conversation into one or more structured tickets."""
        now = self.clock.now()
        customer_msgs = [t.text for t in turns if t.sender == "customer" and t.text.strip()]
        full_conv_text = "\n".join(t.text for t in turns if t.text.strip())

        # Extract customer name & contact details cleanly (never inventing missing ones)
        detected_name = customer_name
        if not detected_name:
            nm = _NAME_EXTRACT_RE.search(full_conv_text)
            if nm:
                detected_name = nm.group(1).strip()

        raw_emails = _EMAIL_EXTRACT_RE.findall(full_conv_text)
        raw_phones = _PHONE_EXTRACT_RE.findall(full_conv_text)
        eff_email = contact_email or (raw_emails[0] if raw_emails else None)
        eff_phone = contact_phone or (raw_phones[0] if raw_phones else None)

        contact_masked: dict[str, str] = {}
        if eff_email:
            contact_masked["email"] = self.masker.mask(eff_email).masked_text
        if eff_phone:
            contact_masked["phone"] = self.masker.mask(eff_phone).masked_text

        # Split unrelated issues into independent segments
        segments = split_unrelated_issue_segments(customer_msgs or [full_conv_text])
        if not segments:
            segments = [""]

        # Collect attachment evidence across multimodal responses
        evidence_list: list[dict[str, Any]] = list(attachments_evidence or [])
        extra_order_ids: list[str] = []
        extra_products: list[str] = []
        extra_errors: list[str] = []
        extra_dates: list[str] = []
        extra_amounts: list[dict[str, Any]] = []

        for resp in bot_responses or []:
            if isinstance(resp, MultimodalChatResponse):
                for att in resp.attachment_analyses:
                    evidence_list.append(
                        {
                            "upload_id": att.upload_id,
                            "filename": att.filename,
                            "kind": att.kind.value,
                            "ocr_confidence": att.ocr_confidence,
                            "low_quality": att.low_quality,
                            "conflicts": [c.description for c in att.conflicts],
                        }
                    )
                    extra_order_ids.extend(att.entities.order_ids)
                    extra_products.extend(att.entities.product_info)
                    extra_errors.extend(att.entities.error_codes)
                    extra_dates.extend(att.entities.dates)
                    extra_amounts.extend(att.entities.amounts)
            else:
                evidence_list.append(
                    {
                        "cited_doc_ids": resp.cited_doc_ids,
                        "confidence": resp.confidence,
                        "escalation_reason": resp.escalation_reason,
                    }
                )

        created_tickets: list[Ticket] = []
        duplicate_ids: list[str] = []
        grouped_ids: list[str] = []
        all_missing: list[str] = []

        for seg_text in segments:
            ent = extract_entities(seg_text)
            # Only attach extra attachment entities if single segment or matching segment
            if len(segments) == 1:
                order_ids = list(dict.fromkeys(ent.order_ids + extra_order_ids))
                products = list(dict.fromkeys(ent.product_info + extra_products))
                errors = list(dict.fromkeys(ent.error_codes + extra_errors))
                dates = list(dict.fromkeys(ent.dates + extra_dates))
                amounts = ent.amounts or extra_amounts
            else:
                order_ids = ent.order_ids
                products = ent.product_info
                errors = ent.error_codes
                dates = ent.dates
                amounts = ent.amounts

            # Check mandatory fields strictly without inventing missing ones
            missing: list[str] = []
            for req_field in self.sla_policy.mandatory_fields:
                if req_field == "customer" and not (customer_id.strip() or detected_name):
                    missing.append("customer")
                elif req_field == "contact" and not contact_masked:
                    missing.append("contact")
                elif req_field == "issue" and len(seg_text.strip()) < 5:
                    missing.append("issue")
                elif req_field == "order_or_product" and not (order_ids or products):
                    missing.append("order_or_product")

            all_missing.extend(m for m in missing if m not in all_missing)

            severity = severity_override or detect_severity(seg_text, errors)
            sentiment = detect_sentiment(seg_text)
            prio_bd = calculate_priority(
                severity=severity,
                sentiment=sentiment,
                waiting_time_minutes=waiting_time_minutes,
                customer_impact=customer_impact,
                sla_policy=self.sla_policy,
            )
            category, req_skills = infer_category_and_skills(seg_text, ent)

            masked_issue = self.masker.mask(seg_text).masked_text
            masked_evidence = self.audit._mask_obj(evidence_list)
            order_details = {
                "order_ids": order_ids,
                "dates": dates,
                "amounts": [a["raw"] for a in amounts],
            }

            ticket = Ticket(
                ticket_id=f"TKT-{uuid.uuid4().hex[:8].upper()}",
                created_at=now.isoformat(),
                updated_at=now.isoformat(),
                status=TicketStatus.PENDING_INFO if missing else TicketStatus.OPEN,
                priority=prio_bd.priority,
                priority_breakdown=prio_bd,
                customer_id=customer_id or "unknown",
                customer_name=detected_name,
                contact_details_masked=contact_masked,
                order_details=order_details,
                product_info=products,
                error_codes=errors,
                issue_summary_masked=masked_issue,
                issue_category=category,
                required_skills=req_skills,
                evidence=masked_evidence,
                missing_mandatory_fields=missing,
                sla_started_at=now.isoformat(),
                sla_allowed_minutes=self.sla_policy.allowed_minutes_for(prio_bd.priority),
            )

            with self._lock:
                tickets_raw = self._load_tickets_raw()
                agents_raw = self._load_agents_raw()

                # Duplicate check against existing open/active tickets for the same customer
                dup_target = self._find_duplicate_locked(ticket, tickets_raw)
                if dup_target is not None:
                    ticket.status = TicketStatus.DUPLICATE
                    ticket.duplicate_of = dup_target.ticket_id
                    dup_target.merged_duplicate_ids.append(ticket.ticket_id)
                    dup_target.evidence.extend(ticket.evidence)
                    dup_target.updated_at = now.isoformat()
                    tickets_raw[dup_target.ticket_id] = self._ticket_to_dict(dup_target)
                    duplicate_ids.append(ticket.ticket_id)
                    self.metrics.increment_pipeline("duplicate_tickets_detected", 1)
                else:
                    # Group related issues (shared error code, product+category, or high similarity)
                    grp_id = self._find_or_assign_group_locked(ticket, tickets_raw)
                    if grp_id is not None:
                        ticket.group_id = grp_id
                        grouped_ids.append(ticket.ticket_id)

                    # Route only if mandatory info is complete
                    if not missing:
                        self._route_ticket_locked(ticket, agents_raw, now)

                ticket.handoff_summary_masked = self._build_handoff_summary(ticket)
                tickets_raw[ticket.ticket_id] = self._ticket_to_dict(ticket)
                self._save_tickets_raw(tickets_raw)
                self._save_agents_raw(agents_raw)

            self.metrics.increment_pipeline("tickets_created", 1)
            self.audit.log(
                event_type="TICKET_CREATED",
                actor=actor,
                outcome=ticket.status.value,
                details={
                    "ticket_id": ticket.ticket_id,
                    "priority": ticket.priority.value,
                    "category": ticket.issue_category,
                    "missing_mandatory_fields": ticket.missing_mandatory_fields,
                    "duplicate_of": ticket.duplicate_of,
                    "group_id": ticket.group_id,
                    "assigned_agent_id": ticket.assigned_agent_id,
                },
            )
            created_tickets.append(ticket)

        clarification_msg: str | None = None
        if all_missing:
            clarification_msg = (
                "Before we can finalize and route your support ticket, please provide the "
                f"following missing mandatory details: {', '.join(all_missing)}."
            )

        return TicketCreationResult(
            tickets=created_tickets,
            clarification_required=bool(all_missing),
            missing_mandatory_fields=all_missing,
            clarification_message=clarification_msg,
            duplicate_ticket_ids=duplicate_ids,
            grouped_ticket_ids=grouped_ids,
            split_count=len(created_tickets),
        )

    def provide_missing_info(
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
        actor: str = "customer",
    ) -> Ticket:
        """Supply missing mandatory fields for a PENDING_INFO ticket and route it."""
        now = self.clock.now()
        with self._lock:
            tickets_raw = self._load_tickets_raw()
            agents_raw = self._load_agents_raw()
            if ticket_id not in tickets_raw:
                raise KeyError(f"Unknown ticket {ticket_id!r}")
            ticket = self._ticket_from_dict(tickets_raw[ticket_id])

            if customer_id:
                ticket.customer_id = customer_id
            if customer_name:
                ticket.customer_name = customer_name
            if contact_email:
                ticket.contact_details_masked["email"] = self.masker.mask(contact_email).masked_text
            if contact_phone:
                ticket.contact_details_masked["phone"] = self.masker.mask(contact_phone).masked_text
            if order_id:
                oids = list(ticket.order_details.get("order_ids", []))
                if order_id.upper() not in oids:
                    oids.append(order_id.upper())
                ticket.order_details["order_ids"] = oids
            if product_info and product_info not in ticket.product_info:
                ticket.product_info.append(product_info)
            if additional_issue_text:
                masked_extra = self.masker.mask(additional_issue_text).masked_text
                ticket.issue_summary_masked = f"{ticket.issue_summary_masked} {masked_extra}".strip()

            # Re-evaluate missing mandatory fields
            missing: list[str] = []
            for req in self.sla_policy.mandatory_fields:
                if req == "customer" and (ticket.customer_id in ("", "unknown") and not ticket.customer_name):
                    missing.append("customer")
                elif req == "contact" and not ticket.contact_details_masked:
                    missing.append("contact")
                elif req == "issue" and len(ticket.issue_summary_masked.strip()) < 5:
                    missing.append("issue")
                elif req == "order_or_product" and not (
                    ticket.order_details.get("order_ids") or ticket.product_info
                ):
                    missing.append("order_or_product")

            ticket.missing_mandatory_fields = missing
            ticket.updated_at = now.isoformat()
            if not missing:
                ticket.status = TicketStatus.OPEN
                ticket.sla_started_at = now.isoformat()
                self._route_ticket_locked(ticket, agents_raw, now)
            ticket.handoff_summary_masked = self._build_handoff_summary(ticket)

            tickets_raw[ticket_id] = self._ticket_to_dict(ticket)
            self._save_tickets_raw(tickets_raw)
            self._save_agents_raw(agents_raw)
        return ticket

    def _find_duplicate_locked(
        self, candidate: Ticket, tickets_raw: dict[str, dict[str, Any]]
    ) -> Ticket | None:
        cand_toks = set(tokenize(candidate.issue_summary_masked))
        cand_orders = set(candidate.order_details.get("order_ids", []))

        for raw in tickets_raw.values():
            existing = self._ticket_from_dict(raw)
            if existing.status in (TicketStatus.DUPLICATE, TicketStatus.RESOLVED):
                continue
            if existing.customer_id != candidate.customer_id:
                continue
            ex_orders = set(existing.order_details.get("order_ids", []))
            ex_toks = set(tokenize(existing.issue_summary_masked))
            sim = jaccard_similarity(cand_toks, ex_toks)
            same_order_and_cat = (
                bool(cand_orders & ex_orders)
                and existing.issue_category == candidate.issue_category
                and sim >= 0.45
            )
            if sim >= self.sla_policy.duplicate_similarity_threshold or same_order_and_cat:
                return existing
        return None

    def _find_or_assign_group_locked(
        self, candidate: Ticket, tickets_raw: dict[str, dict[str, Any]]
    ) -> str | None:
        if candidate.error_codes:
            return f"GRP-{candidate.error_codes[0]}"

        cand_toks = set(tokenize(candidate.issue_summary_masked))
        cand_prods = set(p.lower() for p in candidate.product_info)

        for raw in tickets_raw.values():
            existing = self._ticket_from_dict(raw)
            if existing.status == TicketStatus.DUPLICATE:
                continue
            if existing.issue_category != candidate.issue_category:
                continue
            ex_prods = set(p.lower() for p in existing.product_info)
            ex_toks = set(tokenize(existing.issue_summary_masked))
            sim = jaccard_similarity(cand_toks, ex_toks)
            if (cand_prods & ex_prods) and sim >= 0.25:
                grp = existing.group_id or f"GRP-{existing.ticket_id}"
                if existing.group_id is None:
                    existing.group_id = grp
                    tickets_raw[existing.ticket_id] = self._ticket_to_dict(existing)
                return grp
            if sim >= self.sla_policy.group_similarity_threshold:
                grp = existing.group_id or f"GRP-{existing.ticket_id}"
                if existing.group_id is None:
                    existing.group_id = grp
                    tickets_raw[existing.ticket_id] = self._ticket_to_dict(existing)
                return grp
        return None

    def _route_ticket_locked(
        self,
        ticket: Ticket,
        agents_raw: dict[str, dict[str, Any]],
        now: datetime,
    ) -> None:
        if not self.business_hours.is_business_hours(now):
            ticket.status = TicketStatus.QUEUED_AFTER_HOURS
            ticket.routing_note = "outside_business_hours"
            ticket.next_routing_window_at = self.business_hours.next_business_open(now).isoformat()
            self.metrics.increment_pipeline("tickets_queued_after_hours", 1)
            return

        req_skills = set(s.lower() for s in ticket.required_skills)
        candidates: list[tuple[int, float, str, SupportAgent]] = []

        for raw in agents_raw.values():
            agent = SupportAgent(**raw)
            if not agent.available:
                continue
            if agent.active_tickets >= agent.max_capacity:
                continue
            agent_skills = set(s.lower() for s in agent.skills)
            overlap = len(req_skills & agent_skills)
            if req_skills and overlap == 0 and "general" not in agent_skills:
                continue
            load_ratio = agent.active_tickets / max(1, agent.max_capacity)
            # Higher skill overlap first, then lower load ratio
            candidates.append((-overlap, load_ratio, agent.agent_id, agent))

        if not candidates:
            ticket.status = TicketStatus.QUEUED_UNAVAILABLE
            ticket.routing_note = "no_available_agent_with_required_skills"
            self.metrics.increment_pipeline("tickets_queued_unavailable_team", 1)
            self.metrics.emit_alert(
                severity="warning",
                category="unavailable_team",
                message=f"No available agent with skills {ticket.required_skills} for {ticket.ticket_id}",
                details={"ticket_id": ticket.ticket_id, "skills": ticket.required_skills},
            )
            return

        candidates.sort(key=lambda item: (item[0], item[1], item[2]))
        chosen = candidates[0][3]
        chosen.active_tickets += 1
        agents_raw[chosen.agent_id] = asdict(chosen)

        ticket.assigned_agent_id = chosen.agent_id
        ticket.assigned_team = chosen.team
        ticket.status = TicketStatus.ASSIGNED
        ticket.routing_note = f"assigned_to_{chosen.agent_id}"
        ticket.next_routing_window_at = None

    def evaluate_slas_and_route(self, *, actor: str = "sla_monitor") -> list[Ticket]:
        """Re-evaluate SLAs (75% warning, breach auto-escalation) and route queued tickets."""
        now = self.clock.now()
        updated_tickets: list[Ticket] = []

        with self._lock:
            tickets_raw = self._load_tickets_raw()
            agents_raw = self._load_agents_raw()

            for tid, raw in list(tickets_raw.items()):
                ticket = self._ticket_from_dict(raw)
                if ticket.status in (
                    TicketStatus.DUPLICATE,
                    TicketStatus.RESOLVED,
                    TicketStatus.PENDING_INFO,
                ):
                    updated_tickets.append(ticket)
                    continue

                # Recompute allowed SLA from current runtime SLA policy
                allowed = self.sla_policy.allowed_minutes_for(ticket.priority)
                ticket.sla_allowed_minutes = allowed

                sla_start = datetime.fromisoformat(ticket.sla_started_at)
                elapsed = business_minutes_between(
                    sla_start,
                    now,
                    self.business_hours,
                    business_hours_only=self.sla_policy.count_business_hours_only,
                )
                ticket.sla_elapsed_minutes = elapsed

                # Route queued tickets if business hours / agents are now available
                if ticket.status in (
                    TicketStatus.OPEN,
                    TicketStatus.QUEUED_AFTER_HOURS,
                    TicketStatus.QUEUED_UNAVAILABLE,
                ):
                    self._route_ticket_locked(ticket, agents_raw, now)

                ratio = elapsed / max(1, allowed)
                if ratio >= self.sla_policy.warning_threshold_ratio and not ticket.sla_warning_triggered:
                    ticket.sla_warning_triggered = True
                    ticket.sla_warning_at = now.isoformat()
                    self.metrics.increment_pipeline("sla_warnings", 1)
                    self.metrics.emit_alert(
                        severity="warning",
                        category="sla_warning_75pct",
                        message=(
                            f"Ticket {ticket.ticket_id} consumed {ratio * 100:.1f}% of SLA "
                            f"({elapsed:.1f}/{allowed} business mins)"
                        ),
                        details={"ticket_id": ticket.ticket_id, "priority": ticket.priority.value},
                    )
                    self.audit.log(
                        event_type="SLA_WARNING_75PCT",
                        actor=actor,
                        outcome="warning",
                        details={"ticket_id": ticket.ticket_id, "elapsed": elapsed, "allowed": allowed},
                    )

                if elapsed >= allowed and not ticket.sla_breached:
                    ticket.sla_breached = True
                    ticket.sla_breached_at = now.isoformat()
                    ticket.escalated_at = now.isoformat()
                    ticket.status = TicketStatus.ESCALATED
                    # Escalate priority one tier on breach if not already P1
                    if ticket.priority == TicketPriority.P4:
                        ticket.priority = TicketPriority.P3
                    elif ticket.priority == TicketPriority.P3:
                        ticket.priority = TicketPriority.P2
                    elif ticket.priority == TicketPriority.P2:
                        ticket.priority = TicketPriority.P1
                    self.metrics.increment_pipeline("sla_breaches_escalated", 1)
                    self.metrics.emit_alert(
                        severity="critical",
                        category="sla_breach_escalated",
                        message=(
                            f"Ticket {ticket.ticket_id} breached SLA ({elapsed:.1f}/{allowed} mins) "
                            f"and was escalated automatically to {ticket.priority.value}"
                        ),
                        details={"ticket_id": ticket.ticket_id, "priority": ticket.priority.value},
                    )
                    self.audit.log(
                        event_type="SLA_BREACHED_AUTO_ESCALATED",
                        actor=actor,
                        outcome="escalated",
                        details={"ticket_id": ticket.ticket_id, "elapsed": elapsed, "allowed": allowed},
                    )

                ticket.updated_at = now.isoformat()
                ticket.handoff_summary_masked = self._build_handoff_summary(ticket)
                tickets_raw[tid] = self._ticket_to_dict(ticket)
                updated_tickets.append(ticket)

            self._save_tickets_raw(tickets_raw)
            self._save_agents_raw(agents_raw)

        return updated_tickets

    def _build_handoff_summary(self, ticket: Ticket) -> str:
        """Create a masked, structured handoff summary safe for agent consoles and logs."""
        lines = [
            f"Ticket {ticket.ticket_id} | Status: {ticket.status.value} | Priority: {ticket.priority.value} (score={ticket.priority_breakdown.score})",
            f"Customer: {ticket.customer_id}" + (f" ({ticket.customer_name})" if ticket.customer_name else ""),
            f"Contact: {json.dumps(ticket.contact_details_masked) if ticket.contact_details_masked else 'not_provided'}",
            f"Category/Skills: {ticket.issue_category} {ticket.required_skills}",
            f"Order Details: {json.dumps(ticket.order_details)}",
            f"Products: {ticket.product_info or 'none_extracted'} | Error Codes: {ticket.error_codes or 'none_extracted'}",
            f"Issue: {ticket.issue_summary_masked}",
            f"SLA: {ticket.sla_elapsed_minutes:.1f}/{ticket.sla_allowed_minutes} business mins (warning={ticket.sla_warning_triggered}, breached={ticket.sla_breached})",
        ]
        if ticket.group_id:
            lines.append(f"Related Issue Group: {ticket.group_id}")
        if ticket.duplicate_of:
            lines.append(f"Duplicate Of: {ticket.duplicate_of}")
        if ticket.missing_mandatory_fields:
            lines.append(f"Missing Mandatory Fields: {ticket.missing_mandatory_fields}")
        if ticket.assigned_agent_id:
            lines.append(f"Routed To: {ticket.assigned_agent_id} (team={ticket.assigned_team})")
        return self.masker.mask("\n".join(lines)).masked_text

    def get_ticket(self, ticket_id: str) -> Ticket | None:
        with self._lock:
            raw = self._load_tickets_raw().get(ticket_id)
            return self._ticket_from_dict(raw) if raw else None

    def list_tickets(self, *, status: TicketStatus | None = None) -> list[Ticket]:
        with self._lock:
            items = [
                self._ticket_from_dict(v) for v in self._load_tickets_raw().values()
            ]
            if status is not None:
                items = [t for t in items if t.status == status]
            return items

    def update_ticket(
        self,
        ticket_id: str,
        *,
        status: TicketStatus | None = None,
        priority: TicketPriority | None = None,
        assigned_agent_id: str | None = None,
        issue_category: str | None = None,
        sla_allowed_minutes: int | None = None,
    ) -> Ticket:
        """Update ticket operational fields (status, priority, assignee, category, or SLA deadline)."""
        now = self.clock.now()
        with self._lock:
            tickets_raw = self._load_tickets_raw()
            if ticket_id not in tickets_raw:
                raise KeyError(f"Unknown ticket {ticket_id!r}")
            ticket = self._ticket_from_dict(tickets_raw[ticket_id])
            if status is not None:
                ticket.status = status
            if priority is not None:
                ticket.priority = priority
                ticket.sla_allowed_minutes = self.sla_policy.allowed_minutes_for(priority)
            if assigned_agent_id is not None:
                ticket.assigned_agent_id = assigned_agent_id or None
                if assigned_agent_id and ticket.status == TicketStatus.OPEN:
                    ticket.status = TicketStatus.ASSIGNED
            if issue_category is not None and issue_category.strip():
                ticket.issue_category = issue_category.strip()
            if sla_allowed_minutes is not None and int(sla_allowed_minutes) > 0:
                ticket.sla_allowed_minutes = int(sla_allowed_minutes)
            ticket.updated_at = now.isoformat()
            ticket.handoff_summary_masked = self._build_handoff_summary(ticket)
            tickets_raw[ticket_id] = self._ticket_to_dict(ticket)
            self._save_tickets_raw(tickets_raw)
        return ticket
