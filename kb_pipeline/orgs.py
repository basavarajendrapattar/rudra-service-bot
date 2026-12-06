"""Multi-organization tenant registry, onboarding, configuration, and isolation controls."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .clock import Clock
from .db import Database, decode_json_field
from .models import AccessDeniedError


DEFAULT_ECOMMERCE_ORG_ID = "org-store"
DEFAULT_EDTECH_ORG_ID = "org-nullclass"

_SAFE_ORG_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,48}$")


@dataclass
class OrganizationSettings:
    """Business, AI, refund, and SLA configuration scoped to a single organization."""

    currency: str = "USD"
    return_window_days: int = 30
    auto_refund_max_amount: float = 150.0
    allow_self_service_cancellation: bool = True
    escalation_email: str = "support@apexshop.example"
    supported_languages: tuple[str, ...] = ("en", "es", "fr", "de")
    business_hours_utc: str = "09:00-18:00"
    weekend_days: tuple[int, ...] = (5, 6)
    ai_enabled: bool = True
    prefer_rag_when_available: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "currency": self.currency,
            "return_window_days": self.return_window_days,
            "auto_refund_max_amount": self.auto_refund_max_amount,
            "allow_self_service_cancellation": self.allow_self_service_cancellation,
            "escalation_email": self.escalation_email,
            "supported_languages": list(self.supported_languages),
            "business_hours_utc": self.business_hours_utc,
            "weekend_days": list(self.weekend_days),
            "ai_enabled": self.ai_enabled,
            "prefer_rag_when_available": self.prefer_rag_when_available,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "OrganizationSettings":
        langs = tuple(data.get("supported_languages") or ("en", "es", "fr", "de"))
        wk = tuple(int(x) for x in (data.get("weekend_days") or (5, 6)))
        return cls(
            currency=str(data.get("currency", "USD")),
            return_window_days=int(data.get("return_window_days", 30)),
            auto_refund_max_amount=float(data.get("auto_refund_max_amount", 150.0)),
            allow_self_service_cancellation=bool(data.get("allow_self_service_cancellation", True)),
            escalation_email=str(data.get("escalation_email", "support@apexshop.example")),
            supported_languages=langs,
            business_hours_utc=str(data.get("business_hours_utc", "09:00-18:00")),
            weekend_days=wk,
            ai_enabled=bool(data.get("ai_enabled", True)),
            prefer_rag_when_available=bool(data.get("prefer_rag_when_available", True)),
        )


@dataclass
class Organization:
    """Tenant record representing an isolated business onboarded onto Rudra."""

    org_id: str
    name: str
    slug: str
    industry: str = "ecommerce"
    status: str = "active"
    settings: OrganizationSettings = field(default_factory=OrganizationSettings)
    branding: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "org_id": self.org_id,
            "name": self.name,
            "slug": self.slug,
            "industry": self.industry,
            "status": self.status,
            "settings": self.settings.to_dict(),
            "branding": dict(self.branding),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


def sanitize_org_id(raw: str) -> str:
    slug = re.sub(r"[^a-z0-9_-]+", "-", raw.strip().lower()).strip("-")
    if not slug or not _SAFE_ORG_ID_RE.match(slug):
        raise ValueError(f"Invalid organization identifier: {raw!r}")
    return slug


class OrganizationManager:
    """Manages multi-tenant organization onboarding, workspace directories, and tenant isolation."""

    def __init__(self, db: Database, base_workspace_dir: Path, clock: Clock) -> None:
        self.db = db
        self.base_workspace_dir = Path(base_workspace_dir)
        self.clock = clock
        self._ensure_default_organizations()

    def _row_to_org(self, row: dict[str, Any]) -> Organization:
        return Organization(
            org_id=row["org_id"],
            name=row["name"],
            slug=row["slug"],
            industry=row["industry"],
            status=row["status"],
            settings=OrganizationSettings.from_dict(
                decode_json_field(row.get("config_json"), {})
            ),
            branding=decode_json_field(row.get("branding_json"), {}),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def _ensure_default_organizations(self) -> None:
        now = self.clock.now().isoformat()
        defaults = [
            (
                DEFAULT_ECOMMERCE_ORG_ID,
                "ApexShop Commerce",
                "apexshop",
                "ecommerce",
                OrganizationSettings(
                    currency="USD",
                    return_window_days=30,
                    auto_refund_max_amount=150.0,
                    escalation_email="care@apexshop.example",
                ),
                {
                    "bot_name": "Rudra",
                    "bot_subtitle": "ApexShop Customer Service",
                    "welcome_message": (
                        "Hello! I'm Rudra, your ApexShop shopping & order specialist. "
                        "Ask about products, track orders & shipments, request returns/refunds, or upload an invoice."
                    ),
                    "accent_color": "#2563eb",
                },
            ),
            (
                DEFAULT_EDTECH_ORG_ID,
                "Nullclass E-Learning",
                "nullclass",
                "edtech",
                OrganizationSettings(
                    currency="USD",
                    return_window_days=14,
                    auto_refund_max_amount=100.0,
                    escalation_email="mentors@nullclass.example",
                ),
                {
                    "bot_name": "Rudra",
                    "bot_subtitle": "Nullclass Bootcamp Support",
                    "welcome_message": (
                        "Hello! I'm Rudra, your Nullclass E-Learning assistant. "
                        "Ask about bootcamp courses, virtual internships, Power BI / Excel / SQL labs, or refunds."
                    ),
                    "accent_color": "#059669",
                },
            ),
        ]
        with self.db.transaction() as conn:
            for org_id, name, slug, industry, settings, branding in defaults:
                existing = conn.execute(
                    "SELECT org_id FROM organizations WHERE org_id = ?", (org_id,)
                ).fetchone()
                if existing is None:
                    conn.execute(
                        """
                        INSERT INTO organizations
                          (org_id, name, slug, industry, status, config_json, branding_json, created_at, updated_at)
                        VALUES (?, ?, ?, ?, 'active', ?, ?, ?, ?)
                        """,
                        (
                            org_id,
                            name,
                            slug,
                            industry,
                            json.dumps(settings.to_dict()),
                            json.dumps(branding),
                            now,
                            now,
                        ),
                    )
                self.org_workspace_dir(org_id).mkdir(parents=True, exist_ok=True)
                self.org_source_dir(org_id).mkdir(parents=True, exist_ok=True)

    def org_workspace_dir(self, org_id: str) -> Path:
        safe = sanitize_org_id(org_id)
        if safe == DEFAULT_ECOMMERCE_ORG_ID:
            return self.base_workspace_dir
        return self.base_workspace_dir / "orgs" / safe

    def org_source_dir(self, org_id: str) -> Path:
        safe = sanitize_org_id(org_id)
        if safe == DEFAULT_ECOMMERCE_ORG_ID:
            return self.base_workspace_dir / "source_docs"
        return self.base_workspace_dir / "orgs" / safe / "source_docs"

    def get_organization(self, org_id: str) -> Organization | None:
        row = self.db.query_one(
            "SELECT * FROM organizations WHERE org_id = ? OR slug = ?", (org_id, org_id)
        )
        return self._row_to_org(row) if row else None

    def list_organizations(self) -> list[Organization]:
        rows = self.db.query_all("SELECT * FROM organizations ORDER BY created_at ASC, org_id ASC")
        return [self._row_to_org(r) for r in rows]

    def create_organization(
        self,
        *,
        org_id: str | None = None,
        name: str,
        slug: str | None = None,
        industry: str = "ecommerce",
        settings: dict[str, Any] | None = None,
        branding: dict[str, Any] | None = None,
    ) -> Organization:
        if not name or not name.strip():
            raise ValueError("Organization name must not be empty")
        clean_slug = sanitize_org_id(slug or name)
        clean_id = sanitize_org_id(org_id or f"org-{clean_slug}")
        if self.get_organization(clean_id) or self.get_organization(clean_slug):
            raise ValueError(f"Organization {clean_id!r} or slug {clean_slug!r} already exists")

        now = self.clock.now().isoformat()
        org_settings = OrganizationSettings.from_dict(settings or {})
        org_branding = {
            "bot_name": "Rudra",
            "bot_subtitle": f"{name.strip()} Support",
            "welcome_message": f"Hello! I'm Rudra, the AI customer service assistant for {name.strip()}. How can I help today?",
            "accent_color": "#2563eb",
            **(branding or {}),
        }

        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO organizations
                  (org_id, name, slug, industry, status, config_json, branding_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, 'active', ?, ?, ?, ?)
                """,
                (
                    clean_id,
                    name.strip(),
                    clean_slug,
                    industry.strip() or "ecommerce",
                    json.dumps(org_settings.to_dict()),
                    json.dumps(org_branding),
                    now,
                    now,
                ),
            )
            conn.execute(
                """
                INSERT INTO ai_prompts
                  (org_id, prompt_id, version, name, system_prompt, tone, temperature, top_k, min_confidence, use_semantic, allow_tool_calls, is_active, updated_by, updated_at)
                VALUES (?, 'default', 1, 'Default Support Prompt', ?, 'helpful_concise', 0.15, 3, 0.35, 1, 1, 1, 'system', ?)
                """,
                (
                    clean_id,
                    (
                        f"You are Rudra, the enterprise customer service assistant for {name.strip()}. "
                        "Use verified catalog, order, shipment, and policy tools cleanly; never fabricate order "
                        "statuses or refund approvals; escalate high-risk or unauthorized requests."
                    ),
                    now,
                ),
            )

        self.org_source_dir(clean_id).mkdir(parents=True, exist_ok=True)
        org = self.get_organization(clean_id)
        assert org is not None
        return org

    def update_organization(
        self,
        org_id: str,
        *,
        name: str | None = None,
        status: str | None = None,
        settings_updates: dict[str, Any] | None = None,
        branding_updates: dict[str, Any] | None = None,
    ) -> Organization:
        org = self.get_organization(org_id)
        if org is None:
            raise ValueError(f"Unknown organization {org_id!r}")
        now = self.clock.now().isoformat()
        merged_settings = org.settings.to_dict()
        if settings_updates:
            merged_settings.update(settings_updates)
        validated = OrganizationSettings.from_dict(merged_settings)
        merged_branding = {**org.branding, **(branding_updates or {})}
        new_name = name.strip() if name and name.strip() else org.name
        new_status = status.strip() if status and status.strip() else org.status

        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE organizations
                SET name = ?, status = ?, config_json = ?, branding_json = ?, updated_at = ?
                WHERE org_id = ?
                """,
                (
                    new_name,
                    new_status,
                    json.dumps(validated.to_dict()),
                    json.dumps(merged_branding),
                    now,
                    org.org_id,
                ),
            )
        updated = self.get_organization(org.org_id)
        assert updated is not None
        return updated

    @staticmethod
    def assert_tenant_scope(caller_org_id: str, target_org_id: str) -> str:
        """Enforce strict tenant isolation so principals never access another organization's data."""
        if not caller_org_id or not target_org_id:
            raise AccessDeniedError("Organization scope is required")
        if caller_org_id != target_org_id:
            raise AccessDeniedError(
                f"Cross-tenant access denied: principal belongs to {caller_org_id!r}, "
                f"attempted to access {target_org_id!r}"
            )
        return target_org_id
