"""Multilingual conversation engine: language switching, fuzzy/transliterated NLU, entity preservation, and 30m/24h sessions."""

from __future__ import annotations

import difflib
import json
import os
import re
import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from .clock import Clock
from .config import PipelineConfig
from .extraction import extract_entities
from .models import ExtractedEntities
from .monitoring import AuditLogger, MetricsCollector
from .security import SensitiveDataMasker


# Built-in language packs (English + 5 additional languages; default config enables en, es, fr, de)
_LANGUAGE_STOP_AND_CUES: dict[str, set[str]] = {
    "en": {
        "the", "is", "are", "was", "were", "my", "order", "refund", "where", "what",
        "when", "how", "please", "thank", "thanks", "want", "need", "help",
        "cancel", "status", "shipping", "warranty", "broken", "error", "meant",
        "actually", "hello", "hi", "hey", "can", "could", "would", "you", "your",
        "check", "for", "with", "do", "we", "have", "has", "had", "an", "a",
        "should", "learn", "or", "which", "use", "using", "on", "in", "at", "to",
        "of", "and", "not", "no", "yes", "does", "did", "will", "this", "that",
        "these", "those", "from", "any", "some", "get", "give", "there", "here",
        "am", "me", "us", "our", "it", "its", "they", "them", "who", "why",
        "about", "explain", "tell", "show", "know", "between", "difference",
        "unable", "issue", "problem", "wrong", "missing", "working", "work",
        "support", "policy", "account", "price", "cost", "fee", "buy", "enroll",
        "course", "courses", "bootcamp", "internship", "emi", "powerbi", "power",
        "tableau", "excel", "sql", "mac", "windows", "laptop", "computer",
        "system", "code", "formula", "pivot", "chart", "table", "data",
        "database", "foreign", "key", "job", "assistance", "lifetime", "access",
        "duration", "prerequisite", "discord", "microsoft", "nullclass",
        "refunded", "charged", "twice", "double", "payment", "card", "invoice",
    },
    "es": {
        "hola", "mi", "pedido", "orden", "reembolso", "devolucion", "devolución",
        "quiero", "necesito", "donde", "dónde", "esta", "está", "por", "favor",
        "gracias", "ayuda", "cancelar", "estado", "envio", "envío", "garantia",
        "garantía", "roto", "llegó", "llego", "pero", "para", "con", "perdon",
        "perdón", "quise", "decir", "factura", "precio", "problema",
    },
    "fr": {
        "bonjour", "salut", "mon", "ma", "mes", "commande", "remboursement",
        "veux", "voudrais", "besoin", "ou", "où", "est", "svp", "merci",
        "aide", "annuler", "statut", "livraison", "garantie", "casse", "cassé",
        "pour", "avec", "pardon", "desole", "désolé", "facture", "probleme",
        "problème", "pouvez", "vous", "verifier", "vérifier",
    },
    "de": {
        "hallo", "guten", "mein", "meine", "bestellung", "rueckerstattung",
        "rückerstattung", "erstattung", "ich", "moechte", "möchte", "brauche",
        "wo", "ist", "bitte", "danke", "hilfe", "stornieren", "status",
        "versand", "lieferung", "garantie", "kaputt", "fuer", "für", "mit",
        "entschuldigung", "meinte", "rechnung", "problem", "pruefen", "prüfen",
    },
    "pt": {
        "ola", "olá", "meu", "minha", "pedido", "reembolso", "quero", "preciso",
        "onde", "esta", "está", "por", "favor", "obrigado", "obrigada", "ajuda",
        "cancelar", "envio", "garantia", "quebrado", "para", "com", "desculpa",
    },
    "hi": {
        "namaste", "mera", "meri", "order", "paisa", "wapas", "kab", "aayega",
        "toota", "madad", "chahiye", "dhanyavaad", "shukriya", "kya", "hai",
        "galat", "samasya", "kripya", "bhejo", "radd", "karna",
    },
}

_LANGUAGE_CHAR_HINTS: dict[str, re.Pattern[str]] = {
    "es": re.compile(r"[áéíóúñ¿¡]", re.IGNORECASE),
    "fr": re.compile(r"[àâçéèêëîïôùûüÿœ]", re.IGNORECASE),
    "de": re.compile(r"[äöüß]", re.IGNORECASE),
    "pt": re.compile(r"[ãõçáéíóú]", re.IGNORECASE),
    "hi": re.compile(r"[\u0900-\u097F]"),
}

# Transliteration normalization (German digraphs, unaccented ES/FR/PT, Hinglish -> canonical cues)
_TRANSLITERATION_MAP: dict[str, str] = {
    # German transliterations
    "rueckerstattung": "refund",
    "ruckerstattung": "refund",
    "rückerstattung": "refund",
    "erstattung": "refund",
    "bestellung": "order",
    "versand": "shipping",
    "lieferung": "shipping",
    "stornieren": "cancel",
    "garantie": "warranty",
    "kaputt": "broken",
    "rechnung": "invoice",
    "pruefen": "check",
    "prüfen": "check",
    "meinte": "meant",
    # Spanish & unaccented transliterations
    "reembolso": "refund",
    "rembolso": "refund",
    "devolucion": "refund",
    "devolución": "refund",
    "pedido": "order",
    "orden": "order",
    "envio": "shipping",
    "envío": "shipping",
    "seguimiento": "tracking",
    "cancelar": "cancel",
    "garantia": "warranty",
    "garantía": "warranty",
    "roto": "broken",
    "factura": "invoice",
    "quise": "meant",
    # French & unaccented transliterations
    "remboursement": "refund",
    "commande": "order",
    "livraison": "shipping",
    "annuler": "cancel",
    "casse": "broken",
    "cassé": "broken",
    "facture": "invoice",
    "verifier": "check",
    "vérifier": "check",
    "statut": "status",
    # Portuguese
    "quebrado": "broken",
    # Hinglish / transliterated Hindi
    "paisa": "refund",
    "wapas": "refund",
    "radd": "cancel",
    "toota": "broken",
    "samasya": "issue",
    "madad": "help",
    "kab": "when",
    "aayega": "delivery",
    "bhejo": "send",
    "kahan": "where",
}

_INTENT_KEYWORDS: dict[str, set[str]] = {
    "refund": {"refund", "reembolso", "remboursement", "erstattung", "return", "money", "back"},
    "order_status": {"status", "track", "tracking", "shipping", "delivery", "where", "arrived", "when"},
    "cancel_order": {"cancel", "cancellation", "stop", "abort"},
    "technical_support": {"broken", "error", "issue", "problem", "crash", "fix", "troubleshoot", "not", "working", "help"},
    "warranty": {"warranty", "repair", "replace", "replacement", "defect"},
    "invoice_billing": {"invoice", "bill", "billing", "charged", "payment", "receipt", "amount"},
    "course_faq": {
        "course", "bootcamp", "internship", "emi", "powerbi", "power", "tableau",
        "excel", "sql", "pivot", "vlookup", "xlookup", "discord", "mac", "laptop",
        "lifetime", "duration", "microsoft", "nullclass", "data", "analyst",
        "analytics", "learn", "virtual", "job", "assistance", "prerequisite",
    },
}

_ANAPHORA_TOKENS = frozenset(
    {
        "it", "that", "this", "one", "same", "eso", "esto", "esa", "ese",
        "lo", "la", "cela", "ça", "celui", "das", "es", "dies", "isso", "isto",
    }
)

_CORRECTION_RE = re.compile(
    r"\b(?:sorry,?\s+i\s+meant|i\s+meant|actually(?:\s+it\s+is|\s+the)?|correction\s*:?|"
    r"not\s+[A-Z0-9-]+,?\s+but|instead\s+of|perdon,?\s+quise\s+decir|perdón,?\s+quise\s+decir|"
    r"desole,?\s+je\s+voulais\s+dire|désolé,?\s+je\s+voulais\s+dire|"
    r"entschuldigung,?\s+ich\s+meinte)\b",
    re.IGNORECASE,
)

_MULTI_REQUEST_SPLIT_RE = re.compile(
    r"(?:\band\s+also\b|\by\s+tambien\b|\by\s+también\b|\bet\s+aussi\b|\bund\s+auch\b|\balso\b|;|\?)",
    re.IGNORECASE,
)

_NAME_INTRO_RE = re.compile(
    r"\b(?i:my\s+name\s+is|i\s+am|me\s+llamo|soy|je\s+m'appelle|je\s+suis|"
    r"ich\s+heiße|ich\s+heisse|ich\s+bin|mera\s+naam)\s+"
    r"([A-Z][a-zA-Z'-]{1,24}(?:\s+[A-Z][a-zA-Z'-]{1,24})?)"
)
_NON_NAME_WORDS = frozenset(
    {
        "Order", "Sorry", "Looking", "Checking", "Asking", "Writing",
        "Calling", "Waiting", "Trying", "Having", "Getting", "Using",
        "Here", "Not", "Very", "Really",
    }
)

_GREETING_ONLY_TOKENS = frozenset(
    {
        "hi", "hello", "hey", "greetings", "morning", "afternoon", "evening",
        "good", "hola", "buenos", "dias", "días", "bonjour", "salut", "bonsoir",
        "hallo", "guten", "tag", "morgen", "ola", "olá", "namaste",
    }
)
_THANKS_ONLY_TOKENS = frozenset(
    {
        "thanks", "thank", "you", "gracias", "merci", "danke", "obrigado",
        "obrigada", "shukriya", "dhanyavaad", "ok", "okay", "bye", "goodbye",
    }
)

_RESPONSE_TEMPLATES: dict[str, dict[str, str]] = {
    "en": {
        "greeting": "Hello! I'm Rudra, your Nullclass E-Learning assistant. You can ask me about bootcamp courses, virtual internships, EMI or refunds, Power BI / Excel / SQL labs, or attach a receipt or screenshot.",
        "thanks": "You're welcome! Let me know if there is anything else I can help you with.",
        "clarify_lang": "I could not reliably determine the language of your message. Could you please clarify or write in one of our supported languages ({langs})?",
        "clarify_intent": "I am not sure what you need help with. Could you please clarify your request (for example: refund, order status, cancellation, warranty, or technical support)?",
        "clarify_ambiguous": "You mentioned multiple items ({items}). Which one are you referring to?",
        "restored": "Welcome back! Restoring summary from your previous session: {summary}",
        "corrected": "Updated your details ({changes}).",
        "ack_entity": "Details noted: {entities}.",
    },
    "es": {
        "greeting": "¡Hola! Soy Rudra, su asistente de soporte de Nullclass E-Learning. ¿En qué puedo ayudarle hoy con cursos, pasantías virtuales, reembolsos o dudas técnicas?",
        "thanks": "¡De nada! Avíseme si necesita ayuda con algo más.",
        "clarify_lang": "No pude identificar con certeza el idioma de su mensaje. ¿Podría aclararlo o escribir en uno de los idiomas admitidos ({langs})?",
        "clarify_intent": "No estoy seguro de su solicitud. ¿Podría aclarar si necesita ayuda con reembolso, estado del pedido, cancelación, garantía o soporte técnico?",
        "clarify_ambiguous": "Mencionó varios elementos ({items}). ¿A cuál se refiere?",
        "restored": "¡Bienvenido de nuevo! Resumen restaurado de su sesión anterior: {summary}",
        "corrected": "Detalles actualizados ({changes}).",
        "ack_entity": "Datos registrados: {entities}.",
    },
    "fr": {
        "greeting": "Bonjour ! Je suis Rudra, votre assistant Nullclass E-Learning. Comment puis-je vous aider aujourd'hui (cours, stages virtuels, remboursements ou questions techniques) ?",
        "thanks": "Avec plaisir ! N'hésitez pas si vous avez d'autres questions.",
        "clarify_lang": "Je n'ai pas pu déterminer la langue de votre message avec certitude. Pouvez-vous préciser ou écrire dans une langue prise en charge ({langs}) ?",
        "clarify_intent": "Je ne suis pas sûr de votre demande. Pouvez-vous préciser (remboursement, suivi de commande, annulation, garantie ou support technique) ?",
        "clarify_ambiguous": "Vous avez mentionné plusieurs éléments ({items}). Auquel faites-vous référence ?",
        "restored": "Bon retour ! Résumé restauré de votre session précédente : {summary}",
        "corrected": "Informations mises à jour ({changes}).",
        "ack_entity": "Informations conservées : {entities}.",
    },
    "de": {
        "greeting": "Hallo! Ich bin Rudra, Ihr Nullclass E-Learning-Assistent. Wie kann ich Ihnen heute zu Kursen, virtuellen Praktika, Erstattungen oder technischen Fragen helfen?",
        "thanks": "Gern geschehen! Lassen Sie mich wissen, wenn Sie weitere Fragen haben.",
        "clarify_lang": "Ich konnte die Sprache Ihrer Nachricht nicht sicher erkennen. Könnten Sie dies bitte in einer unterstützten Sprache ({langs}) präzisieren?",
        "clarify_intent": "Ich bin mir bei Ihrem Anliegen nicht sicher. Bitte präzisieren Sie Ihre Anfrage (z. B. Rückerstattung, Bestellstatus, Stornierung, Garantie oder technischer Support).",
        "clarify_ambiguous": "Sie haben mehrere Einträge erwähnt ({items}). Auf welchen beziehen Sie sich?",
        "restored": "Willkommen zurück! Zusammenfassung Ihrer vorherigen Sitzung wiederhergestellt: {summary}",
        "corrected": "Angaben aktualisiert ({changes}).",
        "ack_entity": "Erfasste Angaben: {entities}.",
    },
    "pt": {
        "clarify_lang": "Não consegui identificar o idioma com segurança. Poderia esclarecer em um dos idiomas suportados ({langs})?",
        "clarify_intent": "Não tenho certeza do seu pedido. Poderia esclarecer (reembolso, status do pedido, cancelamento, garantia ou suporte)?",
        "clarify_ambiguous": "Você mencionou vários itens ({items}). A qual deles se refere?",
        "restored": "Bem-vindo de volta! Resumo restaurado da sessão anterior: {summary}",
        "corrected": "Detalhes atualizados ({changes}).",
        "ack_entity": "Detalhes preservados: {entities}.",
    },
    "hi": {
        "clarify_lang": "Main aapki bhasha sahi se samajh nahi paaya. Kripya samarthit bhashaon ({langs}) mein likhein.",
        "clarify_intent": "Kripya apna prashn spasht karein (refund, order status, cancel, warranty, ya support).",
        "clarify_ambiguous": "Aapne kai items ({items}) bataye hain. Aap kis ki baat kar rahe hain?",
        "restored": "Wapas swagat hai! Pichhle session ka summary restore kiya gaya: {summary}",
        "corrected": "Jaankari update kar di gayi ({changes}).",
        "ack_entity": "Jaankari surakshit: {entities}.",
    },
}


@dataclass
class LanguageDetection:
    primary_language: str
    detected_languages: list[str]
    is_mixed: bool
    confidence: float


@dataclass
class SubRequestAnalysis:
    segment_text: str
    intent: str
    intent_confidence: float
    entities: ExtractedEntities
    kb_answer: str


@dataclass
class SessionSnapshot:
    """Isolated per-customer conversation state with >=10 turn retention and 30m/24h lifecycle."""

    session_id: str
    customer_id: str
    status: str  # "active" | "ended_inactivity"
    created_at: str
    last_activity_at: str
    ended_at: str | None = None
    active_language: str = "en"
    customer_name: str | None = None
    order_ids: list[str] = field(default_factory=list)
    product_codes: list[str] = field(default_factory=list)
    dates: list[str] = field(default_factory=list)
    last_intent: str | None = None
    turns: list[dict[str, Any]] = field(default_factory=list)
    archived_summary: str | None = None


@dataclass
class ArchivedSessionSummary:
    customer_id: str
    ended_at: str
    last_activity_at: str
    summary_text: str
    active_language: str
    customer_name: str | None
    order_ids: list[str]
    product_codes: list[str]
    dates: list[str]
    last_intent: str | None


@dataclass
class MultilingualChatResponse:
    """Response from the multilingual session-aware chatbot."""

    session_id: str
    customer_id: str
    session_status: str  # "active" | "restored_from_summary" | "new_session"
    primary_language: str
    detected_languages: list[str]
    is_mixed_language: bool
    language_confidence: float
    intent: str
    intent_confidence: float
    needs_clarification: bool
    clarification_reason: str | None
    preserved_entities: dict[str, Any]
    corrected_fields: dict[str, Any]
    sub_requests: list[SubRequestAnalysis]
    restored_summary: str | None
    context_turn_count: int
    answer: str


class MultilingualChatEngine:
    """Handles multilingual NLU, spelling/transliteration, multi-request splitting, corrections, and 30m/24h sessions."""

    def __init__(
        self,
        *,
        config: PipelineConfig,
        clock: Clock,
        metrics: MetricsCollector,
        audit: AuditLogger,
        masker: SensitiveDataMasker,
        kb_answer_fn,
    ) -> None:
        self.config = config
        self.clock = clock
        self.metrics = metrics
        self.audit = audit
        self.masker = masker
        self._kb_answer_fn = kb_answer_fn
        self._lock = threading.Lock()
        self.config.state_dir.mkdir(parents=True, exist_ok=True)

        # Build canonical fuzzy vocabulary from supported languages + intent keywords
        vocab: set[str] = set(_TRANSLITERATION_MAP.keys())
        for lang in self.config.supported_languages:
            vocab.update(_LANGUAGE_STOP_AND_CUES.get(lang, set()))
        for words in _INTENT_KEYWORDS.values():
            vocab.update(words)
        self._fuzzy_vocab = sorted(vocab)

    @property
    def _sessions_path(self) -> Path:
        return self.config.state_dir / "multilingual_sessions.json"

    @property
    def _summaries_path(self) -> Path:
        return self.config.state_dir / "multilingual_summaries.json"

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

    def _normalize_with_spelling_and_transliteration(
        self, text: str, protected_tokens: set[str]
    ) -> list[str]:
        """Normalize words via transliteration map and fuzzy spell-correction while protecting IDs/names."""
        raw_words = re.findall(r"[A-Za-zÀ-ÿ\u0900-\u097F0-9'-]+", text)
        normalized: list[str] = []
        for w in raw_words:
            if w.upper() in protected_tokens or w in protected_tokens or any(ch.isdigit() for ch in w):
                normalized.append(w.lower())
                continue
            low = w.lower()
            if low in _TRANSLITERATION_MAP:
                normalized.append(_TRANSLITERATION_MAP[low])
                continue
            # Check fuzzy match against vocabulary if word isn't already known
            if low in self._fuzzy_vocab:
                normalized.append(low)
                continue
            if len(low) >= 4:
                matches = difflib.get_close_matches(
                    low, self._fuzzy_vocab, n=1, cutoff=self.config.fuzzy_match_cutoff
                )
                if matches:
                    cand = matches[0]
                    normalized.append(_TRANSLITERATION_MAP.get(cand, cand))
                    continue
            normalized.append(low)
        return normalized

    def detect_language(
        self, text: str, protected_tokens: set[str], fallback_lang: str = "en"
    ) -> LanguageDetection:
        """Detect primary & mixed languages among configured supported_languages."""
        supported = self.config.supported_languages
        # Detect non-Latin unsupported scripts immediately so confidence drops cleanly
        non_ascii_letters = [
            ch for ch in text if ch.isalpha() and ord(ch) > 0x024F
        ]
        scores: dict[str, float] = {lang: 0.0 for lang in supported}

        for lang in supported:
            pat = _LANGUAGE_CHAR_HINTS.get(lang)
            if pat:
                scores[lang] += len(pat.findall(text)) * 1.2

        raw_words = re.findall(r"[A-Za-zÀ-ÿ\u0900-\u097F'-]+", text.lower())
        meaningful_words = [
            w for w in raw_words if w.upper() not in protected_tokens and len(w) >= 2
        ]

        for w in meaningful_words:
            matched_lang = False
            for lang in supported:
                if w in _LANGUAGE_STOP_AND_CUES.get(lang, set()):
                    scores[lang] += 1.0
                    matched_lang = True
            if not matched_lang and len(w) >= 4:
                # Try fuzzy match against supported language cues
                for lang in supported:
                    cues = _LANGUAGE_STOP_AND_CUES.get(lang, set())
                    if difflib.get_close_matches(w, cues, n=1, cutoff=self.config.fuzzy_match_cutoff):
                        scores[lang] += 0.75
                        break

        total_score = sum(scores.values())
        if non_ascii_letters and total_score == 0.0:
            # Unsupported script (e.g., Cyrillic/Japanese/Arabic when not configured)
            return LanguageDetection(
                primary_language=fallback_lang,
                detected_languages=[],
                is_mixed=False,
                confidence=0.15,
            )

        if total_score == 0.0:
            has_pronounceable_ascii = bool(meaningful_words) and any(
                re.search(r"[aeiouy]", w) for w in meaningful_words
            )
            if has_pronounceable_ascii and not non_ascii_letters and "en" in supported:
                return LanguageDetection(
                    primary_language="en",
                    detected_languages=["en"],
                    is_mixed=False,
                    confidence=0.60,
                )
            return LanguageDetection(
                primary_language=fallback_lang,
                detected_languages=[],
                is_mixed=False,
                confidence=0.25 if meaningful_words else 0.10,
            )

        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        primary, top_score = ranked[0]
        primary_cues = _LANGUAGE_STOP_AND_CUES.get(primary, set())
        detected = [primary]
        for lang, sc in ranked[1:]:
            if sc < 1.0:
                continue
            lang_cues = _LANGUAGE_STOP_AND_CUES.get(lang, set())
            exclusive_hits = any(
                w in lang_cues and w not in primary_cues for w in meaningful_words
            )
            if exclusive_hits or sc >= top_score * 0.35:
                detected.append(lang)
        is_mixed = len(detected) > 1

        # Confidence scales with coverage of meaningful words
        coverage = min(1.0, top_score / max(1.0, len(meaningful_words) * 0.6))
        confidence = round(min(0.98, 0.45 + 0.50 * coverage), 4)
        return LanguageDetection(
            primary_language=primary,
            detected_languages=detected or [primary],
            is_mixed=is_mixed,
            confidence=confidence,
        )

    def classify_intent(
        self, norm_tokens: list[str], fallback_intent: str | None = None
    ) -> tuple[str, float]:
        """Classify customer intent from spelling/transliteration-normalized tokens."""
        tok_set = set(norm_tokens)
        best_intent = "unknown"
        best_hits = 0

        for intent, kws in _INTENT_KEYWORDS.items():
            hits = len(tok_set & kws)
            if hits > best_hits:
                best_hits = hits
                best_intent = intent

        if best_hits == 0:
            if fallback_intent and (tok_set & _ANAPHORA_TOKENS):
                return fallback_intent, 0.72
            return "unknown", 0.25

        confidence = round(min(0.96, 0.55 + 0.15 * best_hits), 4)
        return best_intent, confidence

    def _template(self, lang: str, key: str, **kwargs: Any) -> str:
        pack = _RESPONSE_TEMPLATES.get(lang, _RESPONSE_TEMPLATES["en"])
        tmpl = pack.get(key, _RESPONSE_TEMPLATES["en"][key])
        return tmpl.format(**kwargs)

    def _build_session_summary(self, sess: SessionSnapshot) -> str:
        parts = [f"Language: {sess.active_language.upper()}"]
        if sess.customer_name:
            parts.append(f"Customer: {sess.customer_name}")
        if sess.order_ids:
            parts.append(f"Orders: {', '.join(sess.order_ids)}")
        if sess.product_codes:
            parts.append(f"Products: {', '.join(sess.product_codes)}")
        if sess.dates:
            parts.append(f"Dates: {', '.join(sess.dates)}")
        if sess.last_intent:
            parts.append(f"Topic: {sess.last_intent.replace('_', ' ')}")
        raw_summary = " · ".join(parts)
        return self.masker.mask(raw_summary).masked_text

    def sweep_sessions(self) -> dict[str, list[str]]:
        """End sessions inactive > 30 minutes and expire summaries older than 24 hours."""
        now = self.clock.now()
        ended_ids: list[str] = []
        purged_summaries: list[str] = []

        with self._lock:
            sessions = self._load_json(self._sessions_path, {})
            summaries = self._load_json(self._summaries_path, {})
            sess_changed = False
            sum_changed = False

            for cid, raw in list(sessions.items()):
                sess = SessionSnapshot(**raw)
                last_act = datetime.fromisoformat(sess.last_activity_at)
                inact_mins = (now - last_act).total_seconds() / 60.0
                if (
                    sess.status == "active"
                    and inact_mins > self.config.session_inactivity_timeout_minutes
                ):
                    sess.status = "ended_inactivity"
                    sess.ended_at = now.isoformat()
                    summary_txt = self._build_session_summary(sess)
                    sess.archived_summary = summary_txt
                    sessions[cid] = asdict(sess)
                    summaries[cid] = asdict(
                        ArchivedSessionSummary(
                            customer_id=cid,
                            ended_at=now.isoformat(),
                            last_activity_at=sess.last_activity_at,
                            summary_text=summary_txt,
                            active_language=sess.active_language,
                            customer_name=sess.customer_name,
                            order_ids=list(sess.order_ids),
                            product_codes=list(sess.product_codes),
                            dates=list(sess.dates),
                            last_intent=sess.last_intent,
                        )
                    )
                    ended_ids.append(sess.session_id)
                    sess_changed = True
                    sum_changed = True

            for cid, raw_sum in list(summaries.items()):
                last_act = datetime.fromisoformat(raw_sum["last_activity_at"])
                hours_elapsed = (now - last_act).total_seconds() / 3600.0
                if hours_elapsed > self.config.session_summary_retention_hours:
                    summaries.pop(cid)
                    purged_summaries.append(cid)
                    sum_changed = True

            if sess_changed:
                self._save_json(self._sessions_path, sessions)
            if sum_changed:
                self._save_json(self._summaries_path, summaries)

        return {"ended_sessions": ended_ids, "purged_summaries": purged_summaries}

    def get_session(self, customer_id: str) -> SessionSnapshot | None:
        with self._lock:
            raw = self._load_json(self._sessions_path, {}).get(customer_id)
            return SessionSnapshot(**raw) if raw else None

    def chat(
        self,
        *,
        customer_id: str,
        message: str,
        use_rag: bool = False,
    ) -> MultilingualChatResponse:
        """Process a multilingual message with isolated session state, context retention, and 30m/24h lifecycle."""
        self.sweep_sessions()
        now = self.clock.now()
        now_iso = now.isoformat()

        with self._lock:
            sessions = self._load_json(self._sessions_path, {})
            summaries = self._load_json(self._summaries_path, {})

            raw_sess = sessions.get(customer_id)
            restored_summary: str | None = None
            session_status = "active"

            if raw_sess is not None and raw_sess.get("status") == "active":
                sess = SessionSnapshot(**raw_sess)
            else:
                # Check if customer has an archived summary within 24h retention
                raw_sum = summaries.get(customer_id)
                if raw_sum is not None:
                    arch = ArchivedSessionSummary(**raw_sum)
                    hours_since = (
                        now - datetime.fromisoformat(arch.last_activity_at)
                    ).total_seconds() / 3600.0
                    if hours_since <= self.config.session_summary_retention_hours:
                        summaries.pop(customer_id, None)
                        session_status = "restored_from_summary"
                        restored_summary = arch.summary_text
                        sess = SessionSnapshot(
                            session_id=f"sess-{uuid.uuid4().hex[:10]}",
                            customer_id=customer_id,
                            status="active",
                            created_at=now_iso,
                            last_activity_at=now_iso,
                            active_language=arch.active_language,
                            customer_name=arch.customer_name,
                            order_ids=list(arch.order_ids),
                            product_codes=list(arch.product_codes),
                            dates=list(arch.dates),
                            last_intent=arch.last_intent,
                            archived_summary=restored_summary,
                        )
                    else:
                        summaries.pop(customer_id, None)
                        session_status = "new_session"
                        sess = SessionSnapshot(
                            session_id=f"sess-{uuid.uuid4().hex[:10]}",
                            customer_id=customer_id,
                            status="active",
                            created_at=now_iso,
                            last_activity_at=now_iso,
                        )
                else:
                    session_status = "new_session"
                    sess = SessionSnapshot(
                        session_id=f"sess-{uuid.uuid4().hex[:10]}",
                        customer_id=customer_id,
                        status="active",
                        created_at=now_iso,
                        last_activity_at=now_iso,
                    )

            # 1. Extract & preserve names, order IDs, dates, product codes
            ent = extract_entities(message)
            name_m = _NAME_INTRO_RE.search(message)
            extracted_name = name_m.group(1).strip() if name_m else None
            if extracted_name and extracted_name.split()[0] in _NON_NAME_WORDS:
                extracted_name = None

            protected: set[str] = set()
            for oid in ent.order_ids:
                protected.add(oid.upper())
            for prod in ent.product_codes if hasattr(ent, "product_codes") else ent.product_info:
                protected.add(prod.upper())
            for d in ent.dates:
                protected.add(d)
            if extracted_name:
                for part in extracted_name.split():
                    protected.add(part.upper())

            # 2. Detect corrections ("I meant ORD-200, not ORD-100" / "Actually my name is ...")
            corrected_fields: dict[str, Any] = {}
            is_correction = bool(_CORRECTION_RE.search(message))
            if is_correction:
                negated_tokens = {
                    m.group(1).upper()
                    for m in re.finditer(
                        r"\b(?:not|instead\s+of|no)\s+([A-Za-z0-9-]+)",
                        message,
                        flags=re.IGNORECASE,
                    )
                }
                if ent.order_ids:
                    non_negated = [o for o in ent.order_ids if o not in negated_tokens]
                    new_order = non_negated[-1] if non_negated else ent.order_ids[-1]
                    old_orders = [o for o in sess.order_ids if o != new_order]
                    negated_orders = [o for o in ent.order_ids if o in negated_tokens and o != new_order]
                    if old_orders or negated_orders:
                        old_val = negated_orders[-1] if negated_orders else old_orders[-1]
                        corrected_fields["order_id"] = {"old": old_val, "new": new_order}
                    sess.order_ids = [new_order]
                if ent.product_info:
                    new_prod = ent.product_info[-1]
                    if sess.product_codes and sess.product_codes[-1] != new_prod:
                        corrected_fields["product_code"] = {
                            "old": sess.product_codes[-1],
                            "new": new_prod,
                        }
                    sess.product_codes = [new_prod]
                if ent.dates:
                    new_date = ent.dates[-1]
                    if sess.dates and sess.dates[-1] != new_date:
                        corrected_fields["date"] = {"old": sess.dates[-1], "new": new_date}
                    sess.dates = [new_date]
                if extracted_name:
                    if sess.customer_name and sess.customer_name != extracted_name:
                        corrected_fields["customer_name"] = {
                            "old": sess.customer_name,
                            "new": extracted_name,
                        }
                    sess.customer_name = extracted_name
            else:
                for oid in ent.order_ids:
                    if oid not in sess.order_ids:
                        sess.order_ids.append(oid)
                for prod in ent.product_info:
                    if prod not in sess.product_codes:
                        sess.product_codes.append(prod)
                for d in ent.dates:
                    if d not in sess.dates:
                        sess.dates.append(d)
                if extracted_name:
                    sess.customer_name = extracted_name

            # 3. Language detection (supports mixed-language & switching)
            lang_det = self.detect_language(
                message, protected, fallback_lang=sess.active_language
            )
            if lang_det.confidence >= self.config.min_language_confidence:
                sess.active_language = lang_det.primary_language
            resp_lang = sess.active_language

            # Check low language confidence
            if lang_det.confidence < self.config.min_language_confidence:
                clar_msg = self._template(
                    resp_lang,
                    "clarify_lang",
                    langs=", ".join(self.config.supported_languages),
                )
                self._append_turn_and_save(
                    sess, sessions, summaries, message, clar_msg, now_iso
                )
                return MultilingualChatResponse(
                    session_id=sess.session_id,
                    customer_id=customer_id,
                    session_status=session_status,
                    primary_language=lang_det.primary_language,
                    detected_languages=lang_det.detected_languages,
                    is_mixed_language=lang_det.is_mixed,
                    language_confidence=lang_det.confidence,
                    intent="unknown",
                    intent_confidence=0.0,
                    needs_clarification=True,
                    clarification_reason="low_language_confidence",
                    preserved_entities=self._preserved_dict(sess),
                    corrected_fields=corrected_fields,
                    sub_requests=[],
                    restored_summary=restored_summary,
                    context_turn_count=len(sess.turns),
                    answer=clar_msg,
                )

            # Pure conversational greeting / thanks fast-path (prevents matching random KB docs on "hi"/"hello")
            msg_words = re.findall(r"[A-Za-zÀ-ÿ\u0900-\u097F]+", message.lower())
            if (
                msg_words
                and not ent.order_ids
                and not ent.product_info
                and not ent.error_codes
                and len(msg_words) <= 4
            ):
                if all(w in _GREETING_ONLY_TOKENS for w in msg_words):
                    g_msg = self._template(resp_lang, "greeting")
                    if restored_summary:
                        g_msg = f"{self._template(resp_lang, 'restored', summary=restored_summary)}\n\n{g_msg}"
                    self._append_turn_and_save(
                        sess, sessions, summaries, message, g_msg, now_iso
                    )
                    return MultilingualChatResponse(
                        session_id=sess.session_id,
                        customer_id=customer_id,
                        session_status=session_status,
                        primary_language=lang_det.primary_language,
                        detected_languages=lang_det.detected_languages,
                        is_mixed_language=lang_det.is_mixed,
                        language_confidence=lang_det.confidence,
                        intent="greeting",
                        intent_confidence=0.95,
                        needs_clarification=False,
                        clarification_reason=None,
                        preserved_entities=self._preserved_dict(sess),
                        corrected_fields=corrected_fields,
                        sub_requests=[],
                        restored_summary=restored_summary,
                        context_turn_count=len(sess.turns),
                        answer=g_msg,
                    )
                if all(w in _THANKS_ONLY_TOKENS for w in msg_words):
                    t_msg = self._template(resp_lang, "thanks")
                    self._append_turn_and_save(
                        sess, sessions, summaries, message, t_msg, now_iso
                    )
                    return MultilingualChatResponse(
                        session_id=sess.session_id,
                        customer_id=customer_id,
                        session_status=session_status,
                        primary_language=lang_det.primary_language,
                        detected_languages=lang_det.detected_languages,
                        is_mixed_language=lang_det.is_mixed,
                        language_confidence=lang_det.confidence,
                        intent="thanks",
                        intent_confidence=0.95,
                        needs_clarification=False,
                        clarification_reason=None,
                        preserved_entities=self._preserved_dict(sess),
                        corrected_fields=corrected_fields,
                        sub_requests=[],
                        restored_summary=restored_summary,
                        context_turn_count=len(sess.turns),
                        answer=t_msg,
                    )

            # 4. Ambiguous follow-up check (anaphora when >1 active order/product and none specified)
            raw_lower_tokens = set(re.findall(r"[a-zA-ZÀ-ÿ]+", message.lower()))
            uses_anaphora = bool(raw_lower_tokens & _ANAPHORA_TOKENS)
            if uses_anaphora and not ent.order_ids and len(sess.order_ids) > 1:
                clar_msg = self._template(
                    resp_lang,
                    "clarify_ambiguous",
                    items=", ".join(sess.order_ids),
                )
                self._append_turn_and_save(
                    sess, sessions, summaries, message, clar_msg, now_iso
                )
                return MultilingualChatResponse(
                    session_id=sess.session_id,
                    customer_id=customer_id,
                    session_status=session_status,
                    primary_language=lang_det.primary_language,
                    detected_languages=lang_det.detected_languages,
                    is_mixed_language=lang_det.is_mixed,
                    language_confidence=lang_det.confidence,
                    intent=sess.last_intent or "unknown",
                    intent_confidence=0.40,
                    needs_clarification=True,
                    clarification_reason="ambiguous_followup",
                    preserved_entities=self._preserved_dict(sess),
                    corrected_fields=corrected_fields,
                    sub_requests=[],
                    restored_summary=restored_summary,
                    context_turn_count=len(sess.turns),
                    answer=clar_msg,
                )

            # 5. Split multiple requests and analyze each segment (with fuzzy spelling & transliteration)
            raw_segments = [
                s.strip() for s in _MULTI_REQUEST_SPLIT_RE.split(message) if s.strip()
            ] or [message.strip()]
            # Also split on coordinating conjunctions ("and", "y", "et", "und") if halves carry distinct intents
            expanded_segments: list[str] = []
            for rseg in raw_segments:
                conj_parts = [
                    p.strip()
                    for p in re.split(r"\b(?:and|y|et|und)\b", rseg, flags=re.IGNORECASE)
                    if p.strip()
                ]
                if len(conj_parts) == 2:
                    i1, c1 = self.classify_intent(
                        self._normalize_with_spelling_and_transliteration(conj_parts[0], protected)
                    )
                    i2, c2 = self.classify_intent(
                        self._normalize_with_spelling_and_transliteration(conj_parts[1], protected)
                    )
                    if i1 != "unknown" and i2 != "unknown" and i1 != i2 and c1 >= 0.5 and c2 >= 0.5:
                        expanded_segments.extend(conj_parts)
                        continue
                expanded_segments.append(rseg)
            raw_segments = expanded_segments

            sub_analyses: list[SubRequestAnalysis] = []
            for seg in raw_segments:
                seg_ent = extract_entities(seg)
                norm_toks = self._normalize_with_spelling_and_transliteration(
                    seg, protected
                )
                seg_intent, seg_conf = self.classify_intent(
                    norm_toks, fallback_intent=sess.last_intent
                )
                if seg_intent == "unknown" and len(raw_segments) > 1:
                    # Skip non-actionable filler segment (e.g., greeting before another request)
                    continue
                order_toks = {oid.lower() for oid in seg_ent.order_ids} | {
                    tok
                    for oid in seg_ent.order_ids
                    for tok in re.findall(r"[a-z0-9]+", oid.lower())
                }
                kb_toks = [t for t in norm_toks if t not in order_toks] or norm_toks
                kb_query = " ".join(kb_toks)
                if not seg_ent.product_info and sess.product_codes:
                    kb_query = f"{kb_query} {sess.product_codes[-1]}"
                kb_ans = self._kb_answer_fn(kb_query, use_rag=use_rag)
                sub_analyses.append(
                    SubRequestAnalysis(
                        segment_text=seg,
                        intent=seg_intent,
                        intent_confidence=seg_conf,
                        entities=seg_ent,
                        kb_answer=kb_ans,
                    )
                )

            if not sub_analyses:
                norm_all = self._normalize_with_spelling_and_transliteration(
                    message, protected
                )
                top_intent, top_conf = self.classify_intent(
                    norm_all, fallback_intent=sess.last_intent
                )
                sub_analyses.append(
                    SubRequestAnalysis(
                        segment_text=message,
                        intent=top_intent,
                        intent_confidence=top_conf,
                        entities=ent,
                        kb_answer="",
                    )
                )

            top_intent = sub_analyses[0].intent
            top_conf = max(s.intent_confidence for s in sub_analyses)

            has_kb_hit = any(
                bool(sr.kb_answer.strip())
                and not sr.kb_answer.lstrip().startswith(
                    (
                        "I could not find",
                        "I do not have",
                        "Refusing to answer",
                        "I am not sufficiently confident",
                    )
                )
                for sr in sub_analyses
            )
            if has_kb_hit and (top_intent == "unknown" or top_conf < self.config.min_intent_confidence):
                if top_intent == "unknown":
                    top_intent = "kb_faq"
                top_conf = max(top_conf, 0.78)

            # Low intent confidence -> request clarification (unless pure correction or grounded KB match)
            if (
                top_conf < self.config.min_intent_confidence or top_intent == "unknown"
            ) and not corrected_fields:
                clar_msg = self._template(resp_lang, "clarify_intent")
                self._append_turn_and_save(
                    sess, sessions, summaries, message, clar_msg, now_iso
                )
                return MultilingualChatResponse(
                    session_id=sess.session_id,
                    customer_id=customer_id,
                    session_status=session_status,
                    primary_language=lang_det.primary_language,
                    detected_languages=lang_det.detected_languages,
                    is_mixed_language=lang_det.is_mixed,
                    language_confidence=lang_det.confidence,
                    intent=top_intent,
                    intent_confidence=top_conf,
                    needs_clarification=True,
                    clarification_reason="low_intent_confidence",
                    preserved_entities=self._preserved_dict(sess),
                    corrected_fields=corrected_fields,
                    sub_requests=sub_analyses,
                    restored_summary=restored_summary,
                    context_turn_count=len(sess.turns),
                    answer=clar_msg,
                )

            if top_intent != "unknown":
                sess.last_intent = top_intent

            # 6. Compose final answer preserving exact entities, restoration notice, corrections, and sub-request answers
            answer_parts: list[str] = []
            if restored_summary:
                answer_parts.append(
                    self._template(resp_lang, "restored", summary=restored_summary)
                )
            if corrected_fields:
                readable_changes = ", ".join(
                    f"{k.replace('_', ' ')}: {v['old']} → {v['new']}"
                    if isinstance(v, dict) and "old" in v and "new" in v
                    else f"{k.replace('_', ' ')}: {v}"
                    for k, v in corrected_fields.items()
                )
                answer_parts.append(
                    self._template(
                        resp_lang, "corrected", changes=readable_changes
                    )
                )

            _ENTITY_LABELS = {
                "en": ("Name", "Order", "Product", "Date"),
                "es": ("Nombre", "Pedido", "Producto", "Fecha"),
                "fr": ("Nom", "Commande", "Produit", "Date"),
                "de": ("Name", "Bestellung", "Produkt", "Datum"),
                "pt": ("Nome", "Pedido", "Produto", "Data"),
                "hi": ("Naam", "Order", "Product", "Date"),
            }
            lbl_name, lbl_ord, lbl_prod, lbl_date = _ENTITY_LABELS.get(
                resp_lang, _ENTITY_LABELS["en"]
            )
            preserved_bits = []
            if sess.customer_name:
                preserved_bits.append(f"{lbl_name}: {sess.customer_name}")
            if sess.order_ids:
                preserved_bits.append(f"{lbl_ord}: {', '.join(sess.order_ids)}")
            if sess.product_codes:
                preserved_bits.append(f"{lbl_prod}: {', '.join(sess.product_codes)}")
            if sess.dates:
                preserved_bits.append(f"{lbl_date}: {', '.join(sess.dates)}")
            if preserved_bits:
                answer_parts.append(
                    self._template(
                        resp_lang, "ack_entity", entities=" · ".join(preserved_bits)
                    )
                )

            for sr in sub_analyses:
                if sr.kb_answer:
                    answer_parts.append(sr.kb_answer)

            final_answer = self.masker.mask("\n\n".join(answer_parts).strip()).masked_text
            self._append_turn_and_save(
                sess, sessions, summaries, message, final_answer, now_iso
            )

        return MultilingualChatResponse(
            session_id=sess.session_id,
            customer_id=customer_id,
            session_status=session_status,
            primary_language=lang_det.primary_language,
            detected_languages=lang_det.detected_languages,
            is_mixed_language=lang_det.is_mixed,
            language_confidence=lang_det.confidence,
            intent=top_intent,
            intent_confidence=top_conf,
            needs_clarification=False,
            clarification_reason=None,
            preserved_entities=self._preserved_dict(sess),
            corrected_fields=corrected_fields,
            sub_requests=sub_analyses,
            restored_summary=restored_summary,
            context_turn_count=len(sess.turns),
            answer=final_answer,
        )

    @staticmethod
    def _preserved_dict(sess: SessionSnapshot) -> dict[str, Any]:
        return {
            "customer_name": sess.customer_name,
            "order_ids": list(sess.order_ids),
            "product_codes": list(sess.product_codes),
            "dates": list(sess.dates),
        }

    def _append_turn_and_save(
        self,
        sess: SessionSnapshot,
        sessions: dict[str, dict[str, Any]],
        summaries: dict[str, dict[str, Any]],
        user_msg: str,
        bot_msg: str,
        now_iso: str,
    ) -> None:
        sess.turns.append(
            {
                "sender": "customer",
                "text": self.masker.mask(user_msg).masked_text,
                "timestamp": now_iso,
            }
        )
        sess.turns.append(
            {
                "sender": "bot",
                "text": self.masker.mask(bot_msg).masked_text,
                "timestamp": now_iso,
            }
        )
        # Retain at least 10 customer-bot exchanges (>= 10 messages)
        limit = max(20, self.config.max_session_context_messages * 2)
        if len(sess.turns) > limit:
            sess.turns = sess.turns[-limit:]
        sess.last_activity_at = now_iso
        sessions[sess.customer_id] = asdict(sess)
        self._save_json(self._sessions_path, sessions)
        self._save_json(self._summaries_path, summaries)
