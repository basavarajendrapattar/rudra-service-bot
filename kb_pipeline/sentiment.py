"""Multilingual sentiment analysis, sarcasm/risk detection, tone adaptation, and escalation queues."""

from __future__ import annotations

import json
import os
import re
import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any

from .clock import Clock, SystemClock
from .monitoring import AuditLogger, MetricsCollector
from .security import SensitiveDataMasker
from .tickets import BusinessHoursConfig, ConversationTurn


class SentimentLabel(str, Enum):
    POSITIVE = "positive"
    NEUTRAL = "neutral"
    NEGATIVE = "negative"
    FRUSTRATED = "frustrated"
    URGENT = "urgent"
    SARCASTIC = "sarcastic"


_NEGATIVE_SENTIMENTS = frozenset(
    {
        SentimentLabel.NEGATIVE,
        SentimentLabel.FRUSTRATED,
        SentimentLabel.SARCASTIC,
        SentimentLabel.URGENT,
    }
)


@dataclass
class SentimentResult:
    """Result of analyzing a single message (and optional conversation history)."""

    label: SentimentLabel
    confidence: float
    language_hint: str
    scores: dict[str, float]
    cues_matched: list[str]
    high_risk_issues: list[str]
    negative_turns_in_history: int
    trend: str  # "worsening" | "stable" | "improving"


@dataclass
class EscalationRecord:
    """Structured escalation audit record with reason, activated condition, and masked summary."""

    escalation_id: str
    conversation_id: str
    escalated_at: str
    reason: str
    activated_condition: str
    conversation_summary: str
    queue_type: str  # "immediate_live" | "on_call_queue" | "next_working_day_queue"
    scheduled_for: str
    sentiment: str
    sentiment_confidence: float
    high_risk_issues: list[str] = field(default_factory=list)


@dataclass
class ConversationState:
    """Tracked conversation state for 15-minute unresolved negative escalation, history, and live agent UI."""

    conversation_id: str
    customer_id: str
    created_at: str
    updated_at: str
    resolved: bool = False
    first_negative_at: str | None = None
    turns: list[dict[str, Any]] = field(default_factory=list)
    escalated: bool = False
    escalation_ids: list[str] = field(default_factory=list)
    queue_type: str | None = None
    scheduled_for: str | None = None
    unread_count: int = 0
    csat_score: int | None = None
    intent: str | None = None
    language: str = "en"
    sentiment: str = "neutral"
    sentiment_confidence: float = 0.0
    high_risk_issues: list[str] = field(default_factory=list)
    cited_doc_ids: list[str] = field(default_factory=list)
    summary: str | None = None
    ticket_id: str | None = None
    priority: str = "normal"


@dataclass
class SentimentChatOutcome:
    """Full response from sentiment-aware conversation handling."""

    conversation_id: str
    sentiment: SentimentResult
    adjusted_response: str
    policy_response_core: str
    escalated: bool
    escalation: EscalationRecord | None
    queue_type: str  # "immediate_live" | "on_call_queue" | "next_working_day_queue" | "none"
    scheduled_for: str | None


# Multilingual lexicons (EN, ES, FR, DE, PT, IT, HI, JA, ZH, AR)
_POSITIVE_PATTERNS: list[tuple[str, str]] = [
    ("en", r"\b(?:thank you|thanks|appreciate|awesome|great|wonderful|love|perfect|helpful|happy|amazing|brilliant|fantastic)\b"),
    ("es", r"\b(?:gracias|muchas gracias|excelente|genial|maravilla|perfecto|amable)\b"),
    ("fr", r"\b(?:merci|merci beaucoup|parfait|génial|super|excellent|formidable)\b"),
    ("de", r"\b(?:danke|vielen dank|wunderbar|super|ausgezeichnet|toll|perfekt)\b"),
    ("pt", r"\b(?:obrigado|obrigada|ótimo|excelente|maravilhoso|perfeito)\b"),
    ("it", r"\b(?:grazie|perfetto|ottimo|fantastico)\b"),
    ("hi", r"(?:धन्यवाद|शुक्रिया|बहुत बढ़िया|अच्छा)"),
    ("ja", r"(?:ありがとう|感謝|素晴らしい|助かりました)"),
    ("zh", r"(?:谢谢|感谢|太好了|很棒)"),
    ("ar", r"(?:شكرا|شكراً|ممتاز|رائع)"),
]

_NEGATIVE_PATTERNS: list[tuple[str, str]] = [
    ("en", r"\b(?:bad|broken|failed|failing|error|wrong|issue|problem|terrible|horrible|worst|awful|useless|disappointed|missing|lost|crash|crashed|poor)\b"),
    ("es", r"\b(?:malo|mala|roto|falló|falla|error|problema|terrible|horrible|peor|inútil|decepcionado|perdido)\b"),
    ("fr", r"\b(?:mauvais|cassé|échoué|erreur|problème|terrible|horrible|pire|inutile|déçu|perdu)\b"),
    ("de", r"\b(?:schlecht|kaputt|fehler|problem|schrecklich|furchtbar|nutzlos|enttäuscht|verloren)\b"),
    ("pt", r"\b(?:ruim|quebrado|erro|falhou|problema|terrível|horrível|pior|inútil|decepcionado)\b"),
    ("it", r"\b(?:rotto|errore|problema|terribile|pessimo|deluso)\b"),
    ("hi", r"(?:बुरा|खराब|गलत|समस्या|बेकार|टूटा)"),
    ("ja", r"(?:壊れた|エラー|問題|最悪|ひどい|動かない)"),
    ("zh", r"(?:坏了|错误|问题|糟糕|太差|失败)"),
    ("ar", r"(?:سيئ|مكسور|خطأ|مشكلة|فشل|فظيع)"),
]

_FRUSTRATED_PATTERNS: list[tuple[str, str]] = [
    ("en", r"\b(?:still not working|again|for the \w+ time|how many times|waiting for (?:hours|days)|fed up|sick of|tired of|unacceptable|ridiculous|waste of time|never works|keep getting)\b"),
    ("es", r"\b(?:otra vez|todavía no funciona|cuántas veces|harto|hartazgo|inaceptable|ridículo|pérdida de tiempo)\b"),
    ("fr", r"\b(?:encore|toujours pas|combien de fois|marre|ras le bol|inacceptable|ridicule|perte de temps)\b"),
    ("de", r"\b(?:schon wieder|immer noch nicht|wie oft noch|satt|genug|inakzeptabel|lächerlich|zeitverschwendung)\b"),
    ("pt", r"\b(?:de novo|ainda não funciona|quantas vezes|cansado|inaceitável|ridículo)\b"),
    ("hi", r"(?:फिर से|परेशान|कितनी बार|अस्वीकार्य)"),
    ("ja", r"(?:また|何度も|いい加減|うんざり)"),
    ("zh", r"(?:又|烦死了|几次了|受够了|不可接受)"),
    ("ar", r"(?:مرة أخرى|كم مرة|غير مقبول|سئمت)"),
]

_URGENT_PATTERNS: list[tuple[str, str]] = [
    ("en", r"\b(?:urgent|urgently|asap|immediately|right now|emergency|critical|system down|outage|locked out|deadline|cannot wait|right away)\b"),
    ("es", r"\b(?:urgente|urgentemente|inmediatamente|ahora mismo|emergencia|crítico|caído)\b"),
    ("fr", r"\b(?:urgent|urgence|immédiatement|tout de suite|critique|panne)\b"),
    ("de", r"\b(?:dringend|sofort|notfall|kritisch|ausfall|unverzüglich)\b"),
    ("pt", r"\b(?:urgente|imediatamente|agora mesmo|emergência|crítico)\b"),
    ("it", r"\b(?:urgente|immediatamente|subito|emergenza|critico)\b"),
    ("hi", r"(?:तुरंत|अत्यावश्यक|आपातकालीन|अभी)"),
    ("ja", r"(?:緊急|至急|今すぐ|重大)"),
    ("zh", r"(?:紧急|立即|马上|刻不容缓)"),
    ("ar", r"(?:عاجل|فوراً|طارئ|حرج)"),
]

_SARCASM_PATTERNS: list[tuple[str, str]] = [
    ("en", r"(?:\boh\s+great\b|\bjust\s+what\s+i\s+needed\b|\blove\s+that\s+for\s+me\b|\byeah\s+right\b|\bbest\s+(?:service|day)\s+ever\b|/s\b|\bthanks\s+(?:so\s+much\s+)?for\s+(?:breaking|losing|deleting|wasting|ruining)\b|\bbrilliant\s+job\s+(?:breaking|losing|deleting)\b)"),
    ("es", r"(?:\bqué\s+maravilla\b.*\b(?:error|roto|otra\s+vez)\b|\bgenial,?\s+otra\s+vez\b|\bgracias\s+por\s+(?:romper|perder)\b)"),
    ("fr", r"(?:\bmerci\s+(?:beaucoup\s+)?d'avoir\s+(?:cassé|perdu)\b|\bsuper,?\s+encore\s+(?:un|une)\s+(?:erreur|panne)\b)"),
    ("de", r"(?:\btolle\s+leistung\b.*\b(?:kaputt|fehler)\b|\bsuper,?\s+wieder\s+(?:kaputt|fehler)\b|\bdanke\s+für\s+nichts\b)"),
    ("pt", r"(?:\bque\s+ótimo,?\s+mais\s+um\s+erro\b|\bobrigado\s+por\s+(?:quebrar|perder)\b)"),
    ("ja", r"(?:最高ですね.*(?:エラー|壊れた)|ありがとう.*(?:壊|失))"),
    ("zh", r"(?:太棒了.*(?:又|错误|坏)|谢谢.*(?:搞砸|丢失))"),
]

_QUOTED_PRAISE_RE = re.compile(
    r"['\"“”](?:amazing|great|wonderful|awesome|best|fast|helpful|perfect)['\"“”]",
    re.IGNORECASE,
)

# High-risk detection runs independently of emotional tone (catches calm high-risk complaints!)
_HIGH_RISK_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "account_compromise",
        re.compile(
            r"\b(?:hacked|account\s+compromise(?:d)?|account\s+takeover|unauthorized\s+(?:login|access|activity)|"
            r"unfamiliar\s+ip|someone\s+(?:logged\s+in|accessed\s+my\s+account)|"
            r"(?:email|password)\s+(?:was\s+)?changed\s+without\s+(?:my\s+)?(?:permission|consent|knowledge)|"
            r"stolen\s+credentials|cuenta\s+comprometida|compte\s+piraté|konto\s+gehackt)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "duplicate_payment",
        re.compile(
            r"\b(?:charged\s+twice|double\s+charged?|duplicate\s+(?:payment|charge|billing)|"
            r"billed\s+twice|paid\s+twice|cobro\s+doble|double\s+facturation|doppelt\s+abgebucht)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "legal_threat",
        re.compile(
            r"\b(?:lawyer|attorney|solicitor|lawsuit|sue\b|legal\s+(?:action|counsel|department|matter)|"
            r"small\s+claims\s+court|regulatory\s+complaint|consumer\s+protection|ftc\s+complaint|"
            r"gdpr\s+complaint|ombudsman|abogado|demanda|avocat|poursuite|anwalt|klage)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "fraud_or_data_breach",
        re.compile(
            r"\b(?:fraudulent\s+(?:charge|transaction)|identity\s+theft|data\s+breach|leaked\s+(?:my\s+)?data)\b",
            re.IGNORECASE,
        ),
    ),
]


def detect_high_risk_issues(text: str) -> list[str]:
    """Detect high-risk issues (account compromise, duplicate payment, legal threats) regardless of tone."""
    found: list[str] = []
    for risk_name, pattern in _HIGH_RISK_PATTERNS:
        if pattern.search(text):
            found.append(risk_name)
    return found


def analyze_message_sentiment(
    text: str,
    history: list[ConversationTurn] | None = None,
) -> SentimentResult:
    """Classify multilingual sentiment (positive, neutral, negative, frustrated, urgent, sarcastic)."""
    history = list(history or [])
    cues: list[str] = []
    lang_votes: dict[str, int] = {}

    def _match_group(patterns: list[tuple[str, str]], tag: str) -> int:
        hits = 0
        for lang, pat in patterns:
            matches = re.findall(pat, text, flags=re.IGNORECASE)
            if matches:
                hits += len(matches)
                lang_votes[lang] = lang_votes.get(lang, 0) + len(matches)
                cues.append(f"{tag}:{lang}:{matches[0]}")
        return hits

    pos_hits = _match_group(_POSITIVE_PATTERNS, "pos")
    neg_hits = _match_group(_NEGATIVE_PATTERNS, "neg")
    fru_hits = _match_group(_FRUSTRATED_PATTERNS, "fru")
    urg_hits = _match_group(_URGENT_PATTERNS, "urg")
    sar_hits = _match_group(_SARCASM_PATTERNS, "sar")

    if _QUOTED_PRAISE_RE.search(text):
        sar_hits += 2
        cues.append("sar:quoted_praise")

    # Irony heuristic: explicit positive praise combined with negative/frustrated events or trailing ellipsis
    if pos_hits > 0 and (neg_hits > 0 or fru_hits > 0):
        # Avoid flagging polite high-risk or polite problem reports ("Thank you, I noticed a billing error")
        # unless ironic cues or exclamations/ellipsis/sarcastic phrasing appear
        has_irony_punctuation = ("..." in text or text.count("!") >= 1 and ("again" in text.lower() or "another" in text.lower()))
        if sar_hits > 0 or has_irony_punctuation or "sure," in text.lower() or "totally" in text.lower():
            sar_hits += 2
            cues.append("sar:positive_negative_irony")

    exclamations = text.count("!")
    all_caps_words = sum(1 for w in text.split() if len(w) >= 4 and w.isupper())

    raw_scores: dict[str, float] = {
        SentimentLabel.POSITIVE.value: pos_hits * 1.0,
        SentimentLabel.NEUTRAL.value: 0.5 if (pos_hits + neg_hits + fru_hits + urg_hits + sar_hits) == 0 else 0.1,
        SentimentLabel.NEGATIVE.value: neg_hits * 1.1,
        SentimentLabel.FRUSTRATED.value: fru_hits * 1.5 + (0.4 if exclamations >= 2 else 0.0) + (0.4 if all_caps_words >= 2 else 0.0),
        SentimentLabel.URGENT.value: urg_hits * 1.8,
        SentimentLabel.SARCASTIC.value: sar_hits * 2.2,
    }

    # Precedence & confidence calculation
    if sar_hits > 0:
        label = SentimentLabel.SARCASTIC
        strength = raw_scores[SentimentLabel.SARCASTIC.value]
        confidence = min(0.96, 0.72 + 0.06 * strength)
    elif urg_hits > 0:
        label = SentimentLabel.URGENT
        strength = raw_scores[SentimentLabel.URGENT.value]
        confidence = min(0.96, 0.74 + 0.06 * strength)
    elif fru_hits > 0 or (neg_hits >= 2 and (exclamations >= 2 or all_caps_words >= 2)):
        label = SentimentLabel.FRUSTRATED
        strength = raw_scores[SentimentLabel.FRUSTRATED.value] + neg_hits * 0.4
        confidence = min(0.95, 0.68 + 0.06 * strength)
    elif neg_hits > 0:
        label = SentimentLabel.NEGATIVE
        strength = raw_scores[SentimentLabel.NEGATIVE.value]
        confidence = min(0.93, 0.66 + 0.07 * strength)
    elif pos_hits > 0:
        label = SentimentLabel.POSITIVE
        strength = raw_scores[SentimentLabel.POSITIVE.value]
        confidence = min(0.94, 0.70 + 0.06 * strength)
    else:
        label = SentimentLabel.NEUTRAL
        confidence = 0.75

    # Conversation history trajectory
    prev_neg_count = 0
    prev_labels: list[SentimentLabel] = []
    for turn in history:
        if turn.sender != "customer":
            continue
        prev_res = analyze_message_sentiment(turn.text, history=None)
        prev_labels.append(prev_res.label)
        if prev_res.label in _NEGATIVE_SENTIMENTS:
            prev_neg_count += 1

    total_neg_turns = prev_neg_count + (1 if label in _NEGATIVE_SENTIMENTS else 0)
    if prev_labels:
        was_neg = prev_labels[-1] in _NEGATIVE_SENTIMENTS
        is_neg = label in _NEGATIVE_SENTIMENTS
        if (not was_neg and is_neg) or (was_neg and label in (SentimentLabel.FRUSTRATED, SentimentLabel.URGENT, SentimentLabel.SARCASTIC)):
            trend = "worsening"
        elif was_neg and not is_neg:
            trend = "improving"
        else:
            trend = "stable"
    else:
        trend = "stable"

    lang_hint = max(lang_votes.items(), key=lambda kv: kv[1])[0] if lang_votes else "en"
    risks = detect_high_risk_issues(text)
    for turn in history:
        if turn.sender == "customer":
            for r in detect_high_risk_issues(turn.text):
                if r not in risks:
                    risks.append(r)

    return SentimentResult(
        label=label,
        confidence=round(confidence, 4),
        language_hint=lang_hint,
        scores={k: round(v, 3) for k, v in raw_scores.items()},
        cues_matched=cues,
        high_risk_issues=risks,
        negative_turns_in_history=total_neg_turns,
        trend=trend,
    )


_TONE_PREFIXES: dict[SentimentLabel, str] = {
    SentimentLabel.POSITIVE: "Thank you for reaching out!",
    SentimentLabel.NEUTRAL: "",
    SentimentLabel.NEGATIVE: "I'm sorry to hear you're experiencing this issue.",
    SentimentLabel.FRUSTRATED: "I understand how frustrating this ongoing issue has been, and I sincerely apologize for the trouble.",
    SentimentLabel.URGENT: "I understand this is urgent and I am prioritizing your request right away.",
    SentimentLabel.SARCASTIC: "I hear your frustration with how this has gone, and I want to address this directly and clearly.",
}


def adjust_response_tone(policy_response: str, sentiment: SentimentLabel) -> str:
    """Adjust empathy and tone without modifying any underlying business policy statements or citations."""
    core = policy_response.strip()
    if core.startswith(("You're welcome", "Hello!", "¡Hola!", "Bonjour !", "Hallo!")):
        return core
    prefix = _TONE_PREFIXES.get(sentiment, "")
    if not prefix:
        return core
    if not core:
        return prefix
    return f"{prefix} {core}"


class SentimentEscalationEngine:
    """Tracks conversation sentiment, triggers policy-safe escalations, manages after-hours queues, and auto-escalates >15m unresolved negative threads."""

    def __init__(
        self,
        *,
        state_dir: Path,
        clock: Clock,
        metrics: MetricsCollector,
        audit: AuditLogger,
        masker: SensitiveDataMasker | None = None,
        business_hours: BusinessHoursConfig | None = None,
        unresolved_negative_timeout_minutes: float = 15.0,
        repeated_negative_threshold: int = 2,
    ) -> None:
        self.state_dir = Path(state_dir)
        self.clock = clock
        self.metrics = metrics
        self.audit = audit
        self.masker = masker or SensitiveDataMasker()
        self.business_hours = business_hours or BusinessHoursConfig()
        self.unresolved_negative_timeout_minutes = unresolved_negative_timeout_minutes
        self.repeated_negative_threshold = repeated_negative_threshold
        self._lock = threading.Lock()
        self.state_dir.mkdir(parents=True, exist_ok=True)

    @property
    def _conversations_path(self) -> Path:
        return self.state_dir / "conversations.json"

    @property
    def _escalations_path(self) -> Path:
        return self.state_dir / "escalations.json"

    def _load_json(self, path: Path, default: Any) -> Any:
        if not path.exists():
            return default
        return json.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def _save_json(path: Path, data: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, path)

    def _build_conversation_summary(self, conv: ConversationState) -> str:
        lines: list[str] = [
            f"Conversation {conv.conversation_id} (customer={conv.customer_id}, resolved={conv.resolved})"
        ]
        for t in conv.turns[-6:]:
            masked_txt = self.masker.mask(t["text"]).masked_text
            lines.append(f"- [{t['sender']} @ {t.get('timestamp', '')}]: {masked_txt}")
        return self.masker.mask("\n".join(lines)).masked_text

    def _determine_queue(
        self, now: datetime, is_urgent: bool
    ) -> tuple[str, str]:
        if self.business_hours.is_business_hours(now):
            return "immediate_live", now.isoformat()
        if is_urgent:
            return "on_call_queue", now.isoformat()
        next_open = self.business_hours.next_business_open(now)
        return "next_working_day_queue", next_open.isoformat()

    def process_turn(
        self,
        *,
        conversation_id: str,
        customer_id: str,
        message: str,
        policy_response: str,
        resolved: bool = False,
        intent: str | None = None,
        language: str | None = None,
        cited_doc_ids: list[str] | None = None,
    ) -> SentimentChatOutcome:
        """Analyze message + history, adjust response tone, trigger escalations, and route after-hours queues."""
        now = self.clock.now()
        now_iso = now.isoformat()

        with self._lock:
            convs = self._load_json(self._conversations_path, {})
            raw_conv = convs.get(conversation_id)
            if raw_conv is None:
                conv = ConversationState(
                    conversation_id=conversation_id,
                    customer_id=customer_id,
                    created_at=now_iso,
                    updated_at=now_iso,
                )
            else:
                conv = ConversationState(**raw_conv)

            history_turns = [
                ConversationTurn(
                    sender=t["sender"],
                    text=t["text"],
                    timestamp=t.get("timestamp"),
                )
                for t in conv.turns
            ]
            sent_res = analyze_message_sentiment(message, history=history_turns)
            adjusted = adjust_response_tone(policy_response, sent_res.label)

            # Record masked turns
            conv.turns.append(
                {
                    "sender": "customer",
                    "text": self.masker.mask(message).masked_text,
                    "timestamp": now_iso,
                    "sentiment": sent_res.label.value,
                    "confidence": sent_res.confidence,
                }
            )
            conv.turns.append(
                {
                    "sender": "bot",
                    "text": self.masker.mask(adjusted).masked_text,
                    "timestamp": now_iso,
                }
            )
            conv.updated_at = now_iso
            conv.resolved = resolved
            conv.unread_count += 1
            conv.sentiment = sent_res.label.value
            conv.sentiment_confidence = sent_res.confidence
            conv.language = language or sent_res.language_hint
            if intent:
                conv.intent = intent
            conv.high_risk_issues = list(sent_res.high_risk_issues)
            if cited_doc_ids:
                conv.cited_doc_ids = list(
                    dict.fromkeys([*conv.cited_doc_ids, *cited_doc_ids])
                )
            if sent_res.high_risk_issues or sent_res.label == SentimentLabel.URGENT:
                conv.priority = "urgent"
            elif sent_res.label in (SentimentLabel.FRUSTRATED, SentimentLabel.SARCASTIC):
                conv.priority = "high"
            elif conv.priority == "normal" and sent_res.label == SentimentLabel.NEGATIVE:
                conv.priority = "medium"
            conv.summary = self._build_conversation_summary(conv)

            if sent_res.label in _NEGATIVE_SENTIMENTS and conv.first_negative_at is None:
                conv.first_negative_at = now_iso

            # Determine escalation conditions
            activated_condition: str | None = None
            reason: str | None = None
            if sent_res.high_risk_issues:
                activated_condition = f"high_risk:{sent_res.high_risk_issues[0]}"
                reason = (
                    f"High-risk issue detected ({', '.join(sent_res.high_risk_issues)}) "
                    f"requiring immediate specialist review."
                )
            elif sent_res.label == SentimentLabel.URGENT:
                activated_condition = "urgent_complaint"
                reason = "Customer message classified as urgent complaint."
            elif (
                sent_res.label in _NEGATIVE_SENTIMENTS
                and sent_res.negative_turns_in_history >= self.repeated_negative_threshold
            ):
                activated_condition = "repeated_negative_messages"
                reason = (
                    f"Repeated negative sentiment detected across "
                    f"{sent_res.negative_turns_in_history} customer messages."
                )

            is_urgent = (
                sent_res.label == SentimentLabel.URGENT
                or bool(sent_res.high_risk_issues)
            )
            is_complaint = (
                sent_res.label in _NEGATIVE_SENTIMENTS
                or bool(sent_res.high_risk_issues)
                or activated_condition is not None
            )

            queue_type = "none"
            scheduled_for: str | None = None
            escalation: EscalationRecord | None = None

            if activated_condition is not None:
                queue_type, scheduled_for = self._determine_queue(now, is_urgent)
                escalation = self._record_escalation_locked(
                    conv=conv,
                    now=now,
                    reason=reason or activated_condition,
                    activated_condition=activated_condition,
                    queue_type=queue_type,
                    scheduled_for=scheduled_for,
                    sentiment=sent_res,
                )
            elif is_complaint and not self.business_hours.is_business_hours(now):
                # Outside business hours: urgent -> on_call_queue, normal -> next_working_day_queue
                queue_type, scheduled_for = self._determine_queue(now, is_urgent)
                conv.queue_type = queue_type
                conv.scheduled_for = scheduled_for
                self.metrics.increment_pipeline(
                    "sentiment_on_call_queued"
                    if queue_type == "on_call_queue"
                    else "sentiment_next_day_queued",
                    1,
                )

            if escalation is not None and "escalat" not in adjusted.lower():
                esc_note = (
                    "I have also escalated this to our on-call specialist team so it is reviewed right away."
                    if queue_type == "on_call_queue"
                    else "I have also escalated this to a human support specialist so our team can assist you directly."
                )
                adjusted = f"{adjusted}\n\n{esc_note}".strip()
                if conv.turns and conv.turns[-1].get("sender") == "bot":
                    conv.turns[-1]["text"] = self.masker.mask(adjusted).masked_text

            convs[conversation_id] = asdict(conv)
            self._save_json(self._conversations_path, convs)

        return SentimentChatOutcome(
            conversation_id=conversation_id,
            sentiment=sent_res,
            adjusted_response=adjusted,
            policy_response_core=policy_response,
            escalated=escalation is not None,
            escalation=escalation,
            queue_type=queue_type,
            scheduled_for=scheduled_for,
        )

    def _record_escalation_locked(
        self,
        *,
        conv: ConversationState,
        now: datetime,
        reason: str,
        activated_condition: str,
        queue_type: str,
        scheduled_for: str,
        sentiment: SentimentResult,
    ) -> EscalationRecord:
        esc_id = f"ESC-{uuid.uuid4().hex[:8].upper()}"
        summary = self._build_conversation_summary(conv)
        record = EscalationRecord(
            escalation_id=esc_id,
            conversation_id=conv.conversation_id,
            escalated_at=now.isoformat(),
            reason=reason,
            activated_condition=activated_condition,
            conversation_summary=summary,
            queue_type=queue_type,
            scheduled_for=scheduled_for,
            sentiment=sentiment.label.value,
            sentiment_confidence=sentiment.confidence,
            high_risk_issues=list(sentiment.high_risk_issues),
        )
        conv.escalated = True
        conv.escalation_ids.append(esc_id)
        conv.queue_type = queue_type
        conv.scheduled_for = scheduled_for

        escs = self._load_json(self._escalations_path, [])
        escs.append(asdict(record))
        self._save_json(self._escalations_path, escs)

        self.metrics.increment_pipeline("sentiment_escalations", 1)
        if queue_type == "on_call_queue":
            self.metrics.increment_pipeline("sentiment_on_call_queued", 1)
        elif queue_type == "next_working_day_queue":
            self.metrics.increment_pipeline("sentiment_next_day_queued", 1)

        self.audit.log(
            event_type="CONVERSATION_ESCALATED",
            actor=conv.customer_id,
            outcome="escalated",
            details={
                "escalation_id": esc_id,
                "conversation_id": conv.conversation_id,
                "reason": reason,
                "activated_condition": activated_condition,
                "queue_type": queue_type,
                "scheduled_for": scheduled_for,
            },
        )
        return record

    def evaluate_unresolved_conversations(self) -> list[EscalationRecord]:
        """Auto-escalate unresolved negative conversations exceeding 15 minutes and activate scheduled queues."""
        now = self.clock.now()
        triggered: list[EscalationRecord] = []

        with self._lock:
            convs = self._load_json(self._conversations_path, {})
            any_changed = False
            for cid, raw in list(convs.items()):
                conv = ConversationState(**raw)
                if conv.resolved:
                    continue
                item_changed = False

                # 1. Check 15-minute unresolved negative timeout
                if conv.first_negative_at and not conv.escalated:
                    neg_start = datetime.fromisoformat(conv.first_negative_at)
                    elapsed_min = (now - neg_start).total_seconds() / 60.0
                    if elapsed_min > self.unresolved_negative_timeout_minutes:
                        customer_turns = [
                            ConversationTurn("customer", t["text"], t.get("timestamp"))
                            for t in conv.turns
                            if t["sender"] == "customer"
                        ]
                        latest_msg = customer_turns[-1].text if customer_turns else ""
                        sent_res = analyze_message_sentiment(
                            latest_msg, history=customer_turns[:-1]
                        )
                        is_urgent = (
                            sent_res.label == SentimentLabel.URGENT
                            or bool(sent_res.high_risk_issues)
                        )
                        queue_type, scheduled_for = self._determine_queue(now, is_urgent)
                        rec = self._record_escalation_locked(
                            conv=conv,
                            now=now,
                            reason=(
                                f"Negative conversation remained unresolved for "
                                f"{elapsed_min:.1f} minutes (exceeding {self.unresolved_negative_timeout_minutes:.0f} minutes)."
                            ),
                            activated_condition="unresolved_negative_over_15m",
                            queue_type=queue_type,
                            scheduled_for=scheduled_for,
                            sentiment=sent_res,
                        )
                        triggered.append(rec)
                        item_changed = True

                # 2. Activate next_working_day_queue items once business hours begin
                if (
                    conv.queue_type == "next_working_day_queue"
                    and conv.scheduled_for
                    and now >= datetime.fromisoformat(conv.scheduled_for)
                    and self.business_hours.is_business_hours(now)
                ):
                    conv.queue_type = "immediate_live"
                    conv.updated_at = now.isoformat()
                    item_changed = True

                if item_changed:
                    convs[cid] = asdict(conv)
                    any_changed = True

            if any_changed:
                self._save_json(self._conversations_path, convs)

        return triggered

    def resolve_conversation(self, conversation_id: str) -> ConversationState:
        with self._lock:
            convs = self._load_json(self._conversations_path, {})
            if conversation_id not in convs:
                raise KeyError(f"Unknown conversation {conversation_id!r}")
            conv = ConversationState(**convs[conversation_id])
            conv.resolved = True
            conv.updated_at = self.clock.now().isoformat()
            convs[conversation_id] = asdict(conv)
            self._save_json(self._conversations_path, convs)
            return conv

    def get_conversation(self, conversation_id: str) -> ConversationState | None:
        with self._lock:
            raw = self._load_json(self._conversations_path, {}).get(conversation_id)
            return ConversationState(**raw) if raw else None

    def list_conversations(self) -> list[ConversationState]:
        with self._lock:
            convs = self._load_json(self._conversations_path, {})
            items = [ConversationState(**v) for v in convs.values()]
            items.sort(key=lambda c: c.updated_at, reverse=True)
            return items

    def add_agent_reply(
        self, *, conversation_id: str, agent_id: str, message: str
    ) -> ConversationState:
        now_iso = self.clock.now().isoformat()
        with self._lock:
            convs = self._load_json(self._conversations_path, {})
            if conversation_id not in convs:
                raise KeyError(f"Unknown conversation {conversation_id!r}")
            conv = ConversationState(**convs[conversation_id])
            conv.turns.append(
                {
                    "sender": "agent",
                    "agent_id": agent_id,
                    "text": self.masker.mask(message).masked_text,
                    "timestamp": now_iso,
                }
            )
            conv.unread_count = 0
            conv.updated_at = now_iso
            conv.summary = self._build_conversation_summary(conv)
            convs[conversation_id] = asdict(conv)
            self._save_json(self._conversations_path, convs)
            return conv

    def mark_read(self, conversation_id: str) -> ConversationState:
        with self._lock:
            convs = self._load_json(self._conversations_path, {})
            if conversation_id not in convs:
                raise KeyError(f"Unknown conversation {conversation_id!r}")
            conv = ConversationState(**convs[conversation_id])
            conv.unread_count = 0
            convs[conversation_id] = asdict(conv)
            self._save_json(self._conversations_path, convs)
            return conv

    def set_csat(self, conversation_id: str, score: int) -> ConversationState:
        if not (1 <= score <= 5):
            raise ValueError("CSAT score must be between 1 and 5")
        with self._lock:
            convs = self._load_json(self._conversations_path, {})
            if conversation_id not in convs:
                raise KeyError(f"Unknown conversation {conversation_id!r}")
            conv = ConversationState(**convs[conversation_id])
            conv.csat_score = int(score)
            conv.updated_at = self.clock.now().isoformat()
            convs[conversation_id] = asdict(conv)
            self._save_json(self._conversations_path, convs)
            return conv

    def manual_escalate(
        self, *, conversation_id: str, actor: str, reason: str
    ) -> tuple[ConversationState, EscalationRecord]:
        now = self.clock.now()
        with self._lock:
            convs = self._load_json(self._conversations_path, {})
            if conversation_id not in convs:
                raise KeyError(f"Unknown conversation {conversation_id!r}")
            conv = ConversationState(**convs[conversation_id])
            customer_turns = [
                ConversationTurn("customer", t["text"], t.get("timestamp"))
                for t in conv.turns
                if t["sender"] == "customer"
            ]
            latest_msg = customer_turns[-1].text if customer_turns else ""
            sent_res = analyze_message_sentiment(latest_msg, history=customer_turns[:-1])
            queue_type, scheduled_for = self._determine_queue(now, True)
            esc = self._record_escalation_locked(
                conv=conv,
                now=now,
                reason=reason,
                activated_condition=f"manual_escalation_by_{actor}",
                queue_type=queue_type,
                scheduled_for=scheduled_for,
                sentiment=sent_res,
            )
            conv.updated_at = now.isoformat()
            conv.priority = "urgent"
            conv.summary = self._build_conversation_summary(conv)
            convs[conversation_id] = asdict(conv)
            self._save_json(self._conversations_path, convs)
            return conv, esc

    def list_escalations(self, *, queue_type: str | None = None) -> list[EscalationRecord]:
        with self._lock:
            items = [
                EscalationRecord(**e)
                for e in self._load_json(self._escalations_path, [])
            ]
            if queue_type is not None:
                items = [e for e in items if e.queue_type == queue_type]
            return items
