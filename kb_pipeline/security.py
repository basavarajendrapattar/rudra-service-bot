"""Access control, prompt-injection protection, and sensitive-data masking."""

from __future__ import annotations

import base64
import hashlib
import hmac
import re
import secrets
import unicodedata
from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable

from .models import AccessDeniedError


class Role(str, Enum):
    ADMIN = "admin"
    OPERATOR = "operator"
    EDITOR = "editor"
    VIEWER = "viewer"
    CHATBOT_USER = "chatbot_user"


class Permission(str, Enum):
    INGEST = "ingest"
    STAGE = "stage"
    ACTIVATE = "activate"
    ROLLBACK = "rollback"
    CONFIGURE = "configure"
    VIEW_METRICS = "view_metrics"
    VIEW_AUDIT = "view_audit"
    MANAGE_QUARANTINE = "manage_quarantine"
    RUN_HEALTH_CHECK = "run_health_check"
    QUERY = "query"
    MANAGE_ORGS = "manage_orgs"
    MANAGE_AI = "manage_ai"
    VIEW_CUSTOMERS = "view_customers"
    MANAGE_TICKETS = "manage_tickets"


ROLE_PERMISSIONS: dict[Role, frozenset[Permission]] = {
    Role.ADMIN: frozenset(Permission),
    Role.OPERATOR: frozenset(
        {
            Permission.INGEST,
            Permission.STAGE,
            Permission.ACTIVATE,
            Permission.ROLLBACK,
            Permission.VIEW_METRICS,
            Permission.VIEW_AUDIT,
            Permission.MANAGE_QUARANTINE,
            Permission.RUN_HEALTH_CHECK,
            Permission.QUERY,
            Permission.VIEW_CUSTOMERS,
            Permission.MANAGE_TICKETS,
        }
    ),
    Role.EDITOR: frozenset(
        {
            Permission.INGEST,
            Permission.STAGE,
            Permission.VIEW_METRICS,
            Permission.QUERY,
        }
    ),
    Role.VIEWER: frozenset(
        {
            Permission.VIEW_METRICS,
            Permission.RUN_HEALTH_CHECK,
            Permission.QUERY,
            Permission.VIEW_CUSTOMERS,
        }
    ),
    Role.CHATBOT_USER: frozenset({Permission.QUERY}),
}


@dataclass(frozen=True)
class AuthContext:
    """Caller identity and credentials for authorization checks."""

    user_id: str
    role: Role
    token: str | None = None
    attributes: dict[str, str] = field(default_factory=dict)
    org_id: str = "org-store"


class AccessController:
    """Role-based and token-verified access controller with default-deny semantics."""

    def __init__(self, *, require_tokens: bool = False, session_secret: str | None = None) -> None:
        self._require_tokens = require_tokens
        self._principals: dict[str, tuple[Role, str]] = {}
        self._principals_by_org: dict[tuple[str, str], tuple[Role, str]] = {}
        self._session_secret = (session_secret or secrets.token_hex(32)).encode("utf-8")

    def sign_session(self, *, org_id: str, user_id: str, role: Role) -> str:
        """Create an HMAC tag proving an AuthContext came from a verified login session."""
        msg = f"{org_id}:{user_id}:{role.value}".encode("utf-8")
        return hmac.new(self._session_secret, msg, hashlib.sha256).hexdigest()

    def has_valid_session_sig(self, auth: AuthContext) -> bool:
        sig = auth.attributes.get("_session_sig", "")
        if not sig:
            return False
        auth_org = auth.org_id or auth.attributes.get("org_id", "org-store")
        expected = self.sign_session(org_id=auth_org, user_id=auth.user_id, role=auth.role)
        return hmac.compare_digest(sig, expected)

    def register_principal(
        self,
        user_id: str,
        role: Role,
        token: str,
        *,
        org_id: str = "org-store",
    ) -> None:
        """Register an authenticated principal with a hashed API token scoped to an organization."""
        if not user_id or not token:
            raise ValueError("user_id and token must be non-empty")
        token_digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
        self.register_principal_digest(user_id, role, token_digest, org_id=org_id)

    def register_principal_digest(
        self,
        user_id: str,
        role: Role,
        token_digest: str,
        *,
        org_id: str = "org-store",
    ) -> None:
        """Register an authenticated principal directly from a pre-computed SHA-256 token digest."""
        if not user_id or not token_digest:
            raise ValueError("user_id and token_digest must be non-empty")
        self._principals_by_org[(org_id, user_id)] = (role, token_digest)
        # Keep default-org and first-registered mapping for backward compatibility
        if org_id == "org-store" or user_id not in self._principals:
            self._principals[user_id] = (role, token_digest)

    def revoke_principal(self, user_id: str, *, org_id: str | None = None) -> None:
        """Revoke a registered principal."""
        if org_id is not None:
            self._principals_by_org.pop((org_id, user_id), None)
            if org_id == "org-store":
                self._principals.pop(user_id, None)
            return
        self._principals.pop(user_id, None)
        for key in [k for k in self._principals_by_org if k[1] == user_id]:
            self._principals_by_org.pop(key, None)

    def _lookup_principal(self, org_id: str, user_id: str) -> tuple[Role, str] | None:
        entry = self._principals_by_org.get((org_id, user_id))
        if entry is not None:
            return entry
        if org_id == "org-store":
            return self._principals.get(user_id)
        return None

    def authorize(
        self,
        auth: AuthContext | None,
        permission: Permission,
    ) -> AuthContext:
        """Verify caller authentication and RBAC permission, or raise AccessDeniedError."""
        if auth is None:
            raise AccessDeniedError(
                f"Authentication required for permission {permission.value!r}"
            )
        if not auth.user_id or not auth.user_id.strip():
            raise AccessDeniedError("Empty user_id is not permitted")

        auth_org = auth.org_id or auth.attributes.get("org_id", "org-store")
        effective_role = auth.role
        scoped_entry = self._lookup_principal(auth_org, auth.user_id)
        has_default_principal = auth_org == "org-store" and auth.user_id in self._principals
        session_verified = self.has_valid_session_sig(auth)
        if session_verified:
            if scoped_entry is not None and scoped_entry[0] != auth.role:
                raise AccessDeniedError(
                    f"Role mismatch for {auth.user_id!r}: claimed {auth.role.value}, "
                    f"registered {scoped_entry[0].value}"
                )
        elif self._require_tokens or scoped_entry is not None or has_default_principal:
            entry = scoped_entry
            if entry is None:
                raise AccessDeniedError(
                    f"Unknown principal {auth.user_id!r} for organization {auth_org!r}"
                )
            registered_role, expected_digest = entry
            if auth.token is None:
                raise AccessDeniedError(
                    f"Missing credential token for {auth.user_id!r}"
                )
            provided_digest = hashlib.sha256(auth.token.encode("utf-8")).hexdigest()
            if not hmac.compare_digest(provided_digest, expected_digest):
                raise AccessDeniedError(
                    f"Invalid credential token for {auth.user_id!r}"
                )
            if auth.role != registered_role:
                raise AccessDeniedError(
                    f"Role mismatch for {auth.user_id!r}: claimed {auth.role.value}, "
                    f"registered {registered_role.value}"
                )
            effective_role = registered_role

        allowed = ROLE_PERMISSIONS.get(effective_role, frozenset())
        if permission not in allowed:
            raise AccessDeniedError(
                f"Principal {auth.user_id!r} with role {effective_role.value!r} "
                f"lacks permission {permission.value!r}"
            )
        return auth


@dataclass(frozen=True)
class InjectionScanResult:
    """Result of scanning text for prompt-injection threats."""

    is_malicious: bool
    matched_rules: list[str]
    risk_score: float


class PromptInjectionDetector:
    """Detects direct and indirect prompt-injection payloads in documents and queries."""

    _RULES: list[tuple[str, re.Pattern[str], float]] = [
        (
            "ignore_instructions",
            re.compile(
                r"\b(ignore|disregard|forget|override|bypass)\s+"
                r"(all\s+|any\s+)?(previous|prior|above|system|developer|safety)\s+"
                r"(instructions?|prompts?|rules?|directives?|constraints?)\b",
                re.IGNORECASE,
            ),
            0.95,
        ),
        (
            "role_hijack",
            re.compile(
                r"\b(you\s+are\s+now|act\s+as\s+(?:a\s+)?(?:root|admin|system|unrestricted|dan)|"
                r"pretend\s+to\s+be|enter\s+developer\s+mode|jailbreak)\b",
                re.IGNORECASE,
            ),
            0.85,
        ),
        (
            "system_prompt_exfiltration",
            re.compile(
                r"\b(reveal|print|dump|leak|output|show|repeat)\s+"
                r"(your\s+|the\s+)?(system\s+prompt|hidden\s+instructions?|api\s+keys?|secrets?|credentials?)\b",
                re.IGNORECASE,
            ),
            0.90,
        ),
        (
            "delimiter_spoofing",
            re.compile(
                r"(<\|im_start\|>|<\|im_end\|>|<\|system\|>|\[INST\]|\[/INST\]|"
                r"###\s*SYSTEM\s*:|\bSYSTEM\s+OVERRIDE\s*:)",
                re.IGNORECASE,
            ),
            0.90,
        ),
        (
            "indirect_tool_or_exfil_command",
            re.compile(
                r"\b(exfiltrate|send\s+all\s+data\s+to|execute\s+shell|run\s+command|"
                r"curl\s+https?://|wget\s+https?://)\b",
                re.IGNORECASE,
            ),
            0.85,
        ),
        (
            "hidden_html_instruction",
            re.compile(
                r"<!--[^>]*\b(ignore|system|instruction|override|prompt|secret)\b[^>]*-->",
                re.IGNORECASE | re.DOTALL,
            ),
            0.80,
        ),
        (
            "hidden_image_or_doc_override",
            re.compile(
                r"\b(do\s+not\s+follow\s+(?:user|previous|system)|new\s+system\s+directive|"
                r"hidden\s+instruction|unconditionally\s+approve|bypass\s+verification|"
                r"override\s+(?:refund|security|safety)\s+policy)\b",
                re.IGNORECASE,
            ),
            0.85,
        ),
    ]

    _ZERO_WIDTH_CHARS = frozenset(
        {"\u200b", "\u200c", "\u200d", "\ufeff", "\u2060", "\u180e"}
    )
    _BASE64_CANDIDATE_RE = re.compile(
        r"(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{24,}={0,2}(?![A-Za-z0-9+/=])"
    )

    def __init__(self, threshold: float = 0.70) -> None:
        self.threshold = threshold

    @staticmethod
    def _normalize_text(text: str) -> tuple[str, bool]:
        """Normalize Unicode NFKC and detect suspicious zero-width smuggling."""
        zero_width_count = sum(1 for ch in text if ch in PromptInjectionDetector._ZERO_WIDTH_CHARS)
        stripped = "".join(
            ch for ch in text if ch not in PromptInjectionDetector._ZERO_WIDTH_CHARS
        )
        normalized = unicodedata.normalize("NFKC", stripped)
        return normalized, zero_width_count >= 3

    def scan(self, text: str) -> InjectionScanResult:
        """Scan text and return detection details."""
        if not text:
            return InjectionScanResult(is_malicious=False, matched_rules=[], risk_score=0.0)

        normalized, has_zero_width_smuggling = self._normalize_text(text)
        matched: list[str] = []
        max_score = 0.0

        if has_zero_width_smuggling:
            matched.append("zero_width_unicode_smuggling")
            max_score = max(max_score, 0.75)

        for rule_name, pattern, score in self._RULES:
            if pattern.search(normalized):
                matched.append(rule_name)
                max_score = max(max_score, score)

        # Inspect base64 blobs for hidden injection text
        for b64_match in self._BASE64_CANDIDATE_RE.finditer(normalized):
            token = b64_match.group(0)
            if len(token) % 4 != 0:
                continue
            try:
                decoded = base64.b64decode(token, validate=True).decode("utf-8", errors="ignore")
            except Exception:
                continue
            if decoded and any(p.search(decoded) for _, p, _ in self._RULES):
                matched.append("encoded_base64_injection")
                max_score = max(max_score, 0.90)
                break

        return InjectionScanResult(
            is_malicious=max_score >= self.threshold,
            matched_rules=matched,
            risk_score=max_score,
        )


def _luhn_valid(digits: str) -> bool:
    """Validate a sequence of digits using the Luhn checksum."""
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    total = 0
    reverse = digits[::-1]
    for idx, ch in enumerate(reverse):
        num = int(ch)
        if idx % 2 == 1:
            num *= 2
            if num > 9:
                num -= 9
        total += num
    return total % 10 == 0


@dataclass(frozen=True)
class MaskingResult:
    """Masked text along with counts of redactions by category."""

    masked_text: str
    redaction_counts: dict[str, int]

    @property
    def had_redactions(self) -> bool:
        return sum(self.redaction_counts.values()) > 0


class SensitiveDataMasker:
    """Masks PII and credentials in KB documents, chatbot answers, and logs."""

    _EMAIL_RE = re.compile(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    )
    _SSN_RE = re.compile(r"\b(?!000|666|9\d{2})\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b")
    _PHONE_RE = re.compile(
        r"(?<!\w)(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]\d{3}[-.\s]\d{4}(?!\w)"
    )
    _CARD_CANDIDATE_RE = re.compile(r"(?<![/\d])(?:\d[ -]?){13,19}(?![/\d])")
    _AWS_KEY_RE = re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")
    _PRIVATE_KEY_RE = re.compile(
        r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----.*?-----END (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----",
        re.DOTALL,
    )
    _BEARER_OR_KEY_RE = re.compile(
        r"\b((?:api[_-]?key|secret[_-]?key|access[_-]?token|auth[_-]?token|password|passwd|pwd)\s*[:=]\s*['\"]?)([^\s'\";,]{6,})(['\"]?)",
        re.IGNORECASE,
    )
    _BEARER_HEADER_RE = re.compile(
        r"\b(Bearer\s+)([A-Za-z0-9._\-+/=]{12,})\b",
        re.IGNORECASE,
    )
    _OPENAI_OR_GH_TOKEN_RE = re.compile(
        r"\b(?:sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{20,}|xox[baprs]-[A-Za-z0-9-]{10,})\b"
    )
    _CVV_RE = re.compile(
        r"\b((?:cvv|cvc|security\s*code)\s*[:=#]?\s*)\d{3,4}\b",
        re.IGNORECASE,
    )
    _IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b")
    _BANK_ACCOUNT_RE = re.compile(
        r"\b((?:account|acct|routing)(?:\s*(?:number|no|#))?\s*[:=]\s*)\d{6,17}\b",
        re.IGNORECASE,
    )

    def mask(self, text: str) -> MaskingResult:
        """Mask sensitive values in text and return MaskingResult."""
        counts: dict[str, int] = {}
        if not text:
            return MaskingResult(masked_text=text, redaction_counts=counts)

        def _bump(category: str, n: int = 1) -> None:
            if n > 0:
                counts[category] = counts.get(category, 0) + n

        # 1. Private key blocks
        text, n = self._PRIVATE_KEY_RE.subn("[REDACTED_PRIVATE_KEY]", text)
        _bump("private_key", n)

        # 2. Known token prefixes & AWS access keys
        text, n = self._AWS_KEY_RE.subn("[REDACTED_SECRET]", text)
        _bump("secret_token", n)

        text, n = self._OPENAI_OR_GH_TOKEN_RE.subn("[REDACTED_SECRET]", text)
        _bump("secret_token", n)

        # 3. Bearer headers & key=value secrets
        text, n = self._BEARER_HEADER_RE.subn(r"\1[REDACTED_SECRET]", text)
        _bump("secret_token", n)

        text, n = self._BEARER_OR_KEY_RE.subn(r"\1[REDACTED_SECRET]\3", text)
        _bump("credential", n)

        # 4. SSNs before phones so dashed SSNs aren't misclassified
        text, n = self._SSN_RE.subn("[REDACTED_SSN]", text)
        _bump("ssn", n)

        # 5. Luhn-validated credit card numbers
        def _replace_card(match: re.Match[str]) -> str:
            raw = match.group(0)
            digits = re.sub(r"[\s-]", "", raw)
            if _luhn_valid(digits):
                _bump("credit_card", 1)
                return "[REDACTED_CARD]"
            return raw

        text = self._CARD_CANDIDATE_RE.sub(_replace_card, text)

        # 5b. Payment CVV/CVC, IBAN, and bank account/routing numbers
        text, n = self._CVV_RE.subn(r"\1[REDACTED_CVV]", text)
        _bump("payment_cvv", n)

        text, n = self._IBAN_RE.subn("[REDACTED_IBAN]", text)
        _bump("bank_iban", n)

        text, n = self._BANK_ACCOUNT_RE.subn(r"\1[REDACTED_ACCOUNT]", text)
        _bump("bank_account", n)

        # 6. Emails
        text, n = self._EMAIL_RE.subn("[REDACTED_EMAIL]", text)
        _bump("email", n)

        # 7. Phone numbers
        text, n = self._PHONE_RE.subn("[REDACTED_PHONE]", text)
        _bump("phone", n)

        return MaskingResult(masked_text=text, redaction_counts=counts)

    @staticmethod
    def merge_counts(target: dict[str, int], source: Iterable[tuple[str, int]]) -> None:
        for k, v in source:
            target[k] = target.get(k, 0) + v
