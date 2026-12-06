"""Generative AI Orchestrator: intent routing, verified e-commerce tool calling, prompt versioning, and telemetry."""

from __future__ import annotations

from datetime import datetime
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

from .clock import Clock
from .commerce import CommerceService
from .db import Database, decode_json_field
from .models import AccessDeniedError
from .orgs import DEFAULT_ECOMMERCE_ORG_ID, OrganizationManager
from .security import AuthContext, Role, SensitiveDataMasker


_ORD_RE = re.compile(r"\b(ORD-[A-Z0-9-]+)\b", re.IGNORECASE)
_TRK_RE = re.compile(r"\b(TRK-[A-Z0-9-]+)\b", re.IGNORECASE)
_SKU_RE = re.compile(r"\b(SKU-[A-Z0-9-]+)\b", re.IGNORECASE)
_TCK_RE = re.compile(r"\b(TCK-[A-Z0-9-]+)\b", re.IGNORECASE)
_PRICE_CAP_RE = re.compile(r"(?:under|below|less than|max(?:imum)?|budget)\s*\$?\s*(\d+(?:\.\d+)?)", re.IGNORECASE)


@dataclass
class AIPromptConfig:
    org_id: str
    prompt_id: str = "default"
    version: int = 1
    name: str = "Default Support Prompt"
    system_prompt: str = (
        "You are Rudra, an enterprise customer service AI specialist. Use verified tools and approved KB policies; "
        "never fabricate order statuses, tracking numbers, or refund approvals."
    )
    tone: str = "helpful_concise"
    temperature: float = 0.15
    top_k: int = 3
    min_confidence: float = 0.35
    use_semantic: bool = True
    allow_tool_calls: bool = True
    updated_by: str = "system"
    updated_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "org_id": self.org_id,
            "prompt_id": self.prompt_id,
            "version": self.version,
            "name": self.name,
            "system_prompt": self.system_prompt,
            "tone": self.tone,
            "temperature": self.temperature,
            "top_k": self.top_k,
            "min_confidence": self.min_confidence,
            "use_semantic": self.use_semantic,
            "allow_tool_calls": self.allow_tool_calls,
            "updated_by": self.updated_by,
            "updated_at": self.updated_at,
        }


@dataclass
class OrchestratorResult:
    handled_by_tool: bool
    intent: str
    reply_text: str
    confidence: float
    tools_called: list[str] = field(default_factory=list)
    tool_cards: list[dict[str, Any]] = field(default_factory=list)
    requires_human_handoff: bool = False
    clarification_requested: bool = False
    order_ids_mentioned: list[str] = field(default_factory=list)
    citations: list[dict[str, Any]] = field(default_factory=list)
    latency_ms: float = 0.0
    error: str = ""


class AIOrchestrator:
    """Enterprise AI orchestrator managing prompts, grounded tool calls, business guardrails, and telemetry."""

    def __init__(
        self,
        *,
        db: Database,
        orgs: OrganizationManager,
        commerce: CommerceService,
        clock: Clock,
        masker: SensitiveDataMasker,
        rag_assistant: Any = None,
        ticket_manager: Any = None,
    ) -> None:
        self.db = db
        self.orgs = orgs
        self.commerce = commerce
        self.clock = clock
        self.masker = masker
        self.rag = rag_assistant
        self.tickets = ticket_manager
        self._ensure_default_prompts()

    def _ensure_default_prompts(self) -> None:
        now = self.clock.now().isoformat()
        with self.db.transaction() as conn:
            for org in self.orgs.list_organizations():
                existing = conn.execute(
                    "SELECT 1 FROM ai_prompts WHERE org_id = ? AND is_active = 1 LIMIT 1",
                    (org.org_id,),
                ).fetchone()
                if existing is None:
                    conn.execute(
                        """
                        INSERT INTO ai_prompts
                          (org_id, prompt_id, version, name, system_prompt, tone, temperature, top_k, min_confidence, use_semantic, allow_tool_calls, is_active, updated_by, updated_at)
                        VALUES (?, 'default', 1, 'Default Support Prompt', ?, 'helpful_concise', 0.15, 3, 0.35, 1, 1, 1, 'system', ?)
                        """,
                        (
                            org.org_id,
                            (
                                f"You are Rudra, the enterprise customer service specialist for {org.name}. "
                                "Answer strictly from verified catalog, order, shipment, and policy tools; never invent "
                                "statuses or promises; escalate billing disputes and sensitive cases to human agents."
                            ),
                            now,
                        ),
                    )

    # ---- Prompt & Retrieval Config Management ----

    def get_active_prompt(self, org_id: str) -> AIPromptConfig:
        row = self.db.query_one(
            """
            SELECT * FROM ai_prompts
            WHERE org_id = ? AND is_active = 1
            ORDER BY version DESC LIMIT 1
            """,
            (org_id,),
        )
        if row is None:
            return AIPromptConfig(org_id=org_id, updated_at=self.clock.now().isoformat())
        return AIPromptConfig(
            org_id=row["org_id"],
            prompt_id=row["prompt_id"],
            version=int(row["version"]),
            name=row["name"],
            system_prompt=row["system_prompt"],
            tone=row["tone"],
            temperature=float(row["temperature"]),
            top_k=int(row["top_k"]),
            min_confidence=float(row["min_confidence"]),
            use_semantic=bool(row["use_semantic"]),
            allow_tool_calls=bool(row["allow_tool_calls"]),
            updated_by=row["updated_by"],
            updated_at=row["updated_at"],
        )

    def list_prompts(self, org_id: str) -> list[AIPromptConfig]:
        rows = self.db.query_all(
            "SELECT * FROM ai_prompts WHERE org_id = ? ORDER BY version DESC",
            (org_id,),
        )
        return [
            AIPromptConfig(
                org_id=r["org_id"],
                prompt_id=r["prompt_id"],
                version=int(r["version"]),
                name=r["name"],
                system_prompt=r["system_prompt"],
                tone=r["tone"],
                temperature=float(r["temperature"]),
                top_k=int(r["top_k"]),
                min_confidence=float(r["min_confidence"]),
                use_semantic=bool(r["use_semantic"]),
                allow_tool_calls=bool(r["allow_tool_calls"]),
                updated_by=r["updated_by"],
                updated_at=r["updated_at"],
            )
            for r in rows
        ]

    def save_prompt_version(
        self,
        *,
        org_id: str,
        actor: str,
        system_prompt: str,
        name: str = "Support Prompt",
        tone: str = "helpful_concise",
        temperature: float = 0.15,
        top_k: int = 3,
        min_confidence: float = 0.35,
        use_semantic: bool = True,
        allow_tool_calls: bool = True,
    ) -> AIPromptConfig:
        if not system_prompt.strip():
            raise ValueError("system_prompt must not be empty")
        cur = self.get_active_prompt(org_id)
        next_ver = cur.version + 1 if cur.updated_at else 1
        now = self.clock.now().isoformat()
        with self.db.transaction() as conn:
            conn.execute(
                "UPDATE ai_prompts SET is_active = 0 WHERE org_id = ? AND prompt_id = 'default'",
                (org_id,),
            )
            conn.execute(
                """
                INSERT INTO ai_prompts
                  (org_id, prompt_id, version, name, system_prompt, tone, temperature, top_k, min_confidence,
                   use_semantic, allow_tool_calls, is_active, updated_by, updated_at)
                VALUES (?, 'default', ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                """,
                (
                    org_id,
                    next_ver,
                    name.strip() or "Support Prompt",
                    system_prompt.strip(),
                    tone,
                    max(0.0, min(1.0, float(temperature))),
                    max(1, min(10, int(top_k))),
                    max(0.05, min(0.95, float(min_confidence))),
                    1 if use_semantic else 0,
                    1 if allow_tool_calls else 0,
                    actor,
                    now,
                ),
            )
        return self.get_active_prompt(org_id)

    # ---- Intent & Entity Classification ----

    @staticmethod
    def classify_intent(message: str, *, has_context_order: bool = False) -> str:
        low = message.lower()
        if any(p in low for p in ("human agent", "talk to a human", "real person", "speak to agent", "speak with agent", "human support", "transfer me", "live agent")):
            return "human_handoff"
        if any(p in low for p in ("charged twice", "duplicate charge", "double charge", "payment failed", "unauthorized charge", "account compromised", "hacked", "billing issue")):
            return "payment_issue"
        if any(
            p in low
            for p in (
                "cancel my order",
                "cancel order",
                "cancel ord-",
                "return ord-",
                "can i return",
                "return eligibility",
                "request a return",
                "initiate return",
                "refund for ord-",
                "refund for order",
                "want a refund",
                "refund ord-",
                "refund order",
                "return my order",
                "return for order",
                "return item",
            )
        ):
            return "return_refund"
        if has_context_order and any(
            p in low for p in ("cancel it", "cancel that", "cancel this", "can i cancel", "return it", "return that", "refund it", "refund that")
        ):
            return "return_refund"
        if _TRK_RE.search(message) or any(p in low for p in ("track ", "tracking", "shipment", "where is my package", "delivery status", "out for delivery", "estimated delivery", "when will it arrive", "when does it arrive", "eta")):
            return "shipment_tracking"
        if has_context_order and any(
            p in low for p in ("where is it", "status of it", "when arrive", "has it shipped", "shipped yet")
        ):
            return "shipment_tracking"
        if any(p in low for p in ("order status", "check my order", "check order", "check status of ord", "status of ord", "my orders", "recent orders", "all my orders", "where is my order")):
            return "order_status"
        if _ORD_RE.search(message) and not any(
            k in low for k in ("broken", "damaged", "defective", "warranty", "err_", "error", "invoice", "receipt", "policy", "expired")
        ):
            return "order_status"
        if _TCK_RE.search(message) or any(p in low for p in ("my ticket", "my tickets", "open ticket", "create a ticket", "support ticket")):
            return "ticket_status"
        if _SKU_RE.search(message) and not any(
            k in low for k in ("refund", "return", "policy", "warranty", "broken", "damaged", "shipping", "cancel")
        ):
            return "product_search"
        if any(
            p in low
            for p in (
                "recommend",
                "search product",
                "find product",
                "headphones",
                "keyboard",
                "webcam",
                "smartwatch",
                "backpack",
                "usb-c",
                "laptop stand",
                "laptop",
                "in stock",
                "price of",
                "catalog",
                "looking to buy",
                "do you sell",
                "do you have",
            )
        ):
            return "product_search"
        return "knowledge_faq"

    # ---- Grounded Tool Execution ----

    @staticmethod
    def _unique_preserve(items: list[str]) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for item in items:
            key = item.upper()
            if key not in seen:
                seen.add(key)
                out.append(key)
        return out

    @staticmethod
    def _format_order_details(order: Any, ship: Any | None) -> str:
        """Render rich verified order, financial breakdown, and shipment scan details."""
        parts = [
            f"Order **{order.order_id}** is currently **{order.status.replace('_', ' ')}** "
            f"(Payment: {order.payment_status} via {order.payment_method_masked}, "
            f"Total: **{order.currency} {order.total_amount:.2f}**"
            + (f", Discount applied: -{order.currency} {order.discount:.2f}" if float(order.discount) > 0 else "")
            + (f", Shipping: {order.currency} {order.shipping_fee:.2f}" if float(order.shipping_fee) > 0 else ", Free shipping")
            + ")."
        ]
        if order.items:
            items_txt = ", ".join(
                f"{it.get('qty', 1)}x {it.get('name', it.get('sku'))} (`{it.get('sku', 'SKU')}`)"
                for it in order.items
            )
            parts.append(f"Items: {items_txt}.")
        if ship:
            parts.append(
                f"Shipment **{ship.tracking_number}** via {ship.carrier} is **{ship.status.replace('_', ' ')}**"
                + (f" (Last scan: {ship.last_location})" if ship.last_location else "")
                + (f", delivered **{ship.delivered_at[:10]}**." if ship.delivered_at else (f", estimated delivery **{ship.estimated_delivery}**." if ship.estimated_delivery else "."))
            )
        elif order.status in ("placed", "processing"):
            parts.append("Your order is queued in fulfillment; self-service cancellation is available before dispatch.")
        return " ".join(parts)

    def _run_product_task(
        self,
        *,
        org_id: str,
        message: str,
        sku_matches: list[str],
    ) -> tuple[str, list[dict[str, Any]], bool]:
        """Execute verified catalog or warranty lookup for SKU or product search terms."""
        cards: list[dict[str, Any]] = []
        matches = []
        if sku_matches:
            for sku in sku_matches[:3]:
                prod = self.commerce.get_product(org_id=org_id, sku=sku)
                if prod is not None:
                    matches.append(prod)
        else:
            cap_m = _PRICE_CAP_RE.search(message)
            max_p = float(cap_m.group(1)) if cap_m else None
            matches = self.commerce.search_products(
                org_id=org_id,
                query=message,
                max_price=max_p,
                in_stock_only=("in stock" in message.lower() or "available" in message.lower()),
                limit=4,
            )
            if not matches and any(
                g in message.lower()
                for g in ("catalog", "what do you sell", "show products", "all products", "recommend products")
            ):
                matches = self.commerce.search_products(org_id=org_id, query="", max_price=max_p, limit=4)

        is_warranty_q = "warranty" in message.lower()
        if matches and is_warranty_q:
            lines = []
            for p in matches[:2]:
                months = max(1, round(p.warranty_days / 30))
                lines.append(
                    f"**{p.name}** (`{p.sku}`) includes a **{p.warranty_days}-day ({months}-month) manufacturer warranty** "
                    "covering manufacturing defects, with replacement units dispatched within 48 business hours after verification."
                )
                cards.append({"type": "product", "data": p.to_dict()})
            return "\n".join(lines), cards, True
        if matches:
            lines = ["Here are the matching products from our verified catalog:"]
            for p in matches:
                stock_lbl = f"In stock ({p.stock_qty} units)" if p.stock_qty > 0 else "Currently out of stock"
                lines.append(
                    f"- **{p.name}** (`{p.sku}`) — ${p.price:.2f} {p.currency} · {stock_lbl}. {p.description}"
                )
                cards.append({"type": "product", "data": p.to_dict()})
            return "\n".join(lines), cards, True
        if not sku_matches:
            sample_prods = self.commerce.search_products(org_id=org_id, query="", limit=4)
            cats = ", ".join(sorted({p.category for p in sample_prods}))
            examples = ", ".join(f"{p.name} (`{p.sku}`)" for p in sample_prods[:2])
            reply = (
                "We don't currently carry an exact match for that item in our active catalog. "
                + (f"Our active categories are {cats} (for example: {examples})." if sample_prods else "")
            ).strip()
            return reply, cards, False
        return "", cards, False

    def _run_ticket_task(
        self,
        *,
        auth: AuthContext,
        customer_id: str,
    ) -> tuple[str, list[dict[str, Any]]]:
        """Lookup open and recent support tickets authorized for this caller."""
        if self.tickets is None:
            return "", []
        all_t = self.tickets.list_tickets()
        mine = [
            t
            for t in all_t
            if (t.customer_id == customer_id or auth.role != Role.CHATBOT_USER)
        ][:5]
        cards: list[dict[str, Any]] = []
        if mine:
            lines = ["Here are the latest support tickets:"]
            for t in mine:
                lines.append(f"- **{t.ticket_id}** ({t.priority}, {t.status.value}): {t.issue_summary[:90]}")
                cards.append(
                    {
                        "type": "ticket",
                        "data": {
                            "ticket_id": t.ticket_id,
                            "priority": t.priority,
                            "status": t.status.value,
                            "issue_summary": t.issue_summary,
                        },
                    }
                )
            return "\n".join(lines), cards
        return (
            "You currently have no open support tickets. If you'd like me to open one for an unresolved "
            "order or product issue, just describe the problem or ask to connect to a human agent.",
            cards,
        )

    def _evaluate_return_eligibility(
        self,
        *,
        auth: AuthContext,
        org_id: str,
        order_id: str,
    ) -> tuple[str, list[dict[str, Any]]]:
        """Inspect return/refund eligibility under ApexShop policy without creating a return row."""
        order = self.commerce.get_order(org_id=org_id, order_id=order_id, auth=auth)
        if order is None:
            return (
                f"I could not find an order matching {order_id}. Please verify your order ID (`ORD-...`).",
                [],
            )
        ship = self.commerce.get_shipment(org_id=org_id, order_id=order.order_id)
        cards: list[dict[str, Any]] = [{"type": "order", "data": order.to_dict()}]
        if ship:
            cards.append({"type": "shipment", "data": ship.to_dict()})

        ref_dt_str = (ship.delivered_at if ship and ship.delivered_at else order.placed_at)
        try:
            ref_dt = datetime.fromisoformat(ref_dt_str.replace("Z", "+00:00"))
        except Exception:
            ref_dt = self.clock.now()
        days_since = max(0, int((self.clock.now() - ref_dt).total_seconds() // 86400))

        non_returnable_items = []
        for it in order.items:
            prod = self.commerce.get_product(org_id=org_id, sku=str(it.get("sku", "")))
            if prod is not None and not prod.returnable:
                non_returnable_items.append(f"{prod.name} (`{prod.sku}`)")

        if order.status in ("placed", "processing"):
            msg = (
                f"Order **{order.order_id}** (`{order.status}`) has not shipped yet, so it is eligible for "
                f"**instant self-service cancellation** and a full automatic refund of {order.currency} {order.total_amount:.2f}."
            )
        elif order.status in ("cancelled", "refunded"):
            msg = f"Order **{order.order_id}** is already marked **{order.status}**."
        elif order.status == "shipped":
            msg = (
                f"Order **{order.order_id}** is currently **in transit** (`shipped`). Per store policy, self-service "
                "cancellation is locked during transit; once delivered, standard hardware qualifies for a **30-day return**."
            )
        elif days_since > 30:
            msg = (
                f"Order **{order.order_id}** was delivered **{days_since} days ago** (on {ref_dt_str[:10]}), which is **outside "
                "our standard 30-day return window**. Physical hardware still carries a 1-to-2 year manufacturer warranty for defects, "
                "or a human specialist can review a late-return exception request."
            )
        elif float(order.total_amount) > 150.0:
            msg = (
                f"Order **{order.order_id}** was delivered **{days_since} days ago** (within the 30-day window). "
                f"Because its total is **{order.currency} {order.total_amount:.2f}** (over the $150.00 auto-approval limit), "
                "a return request will be queued for fast human specialist approval."
            )
        else:
            msg = (
                f"Order **{order.order_id}** was delivered **{days_since} days ago** (within the 30-day return window) "
                f"and totals **{order.currency} {order.total_amount:.2f}**, making physical items eligible for **instant auto-approved 100% refund**."
            )
        if non_returnable_items:
            msg += f" Note: {', '.join(non_returnable_items)} is a digital/activated service and is **non-returnable** per policy."
        return msg, cards

    def handle_customer_turn(
        self,
        *,
        auth: AuthContext,
        message: str,
        customer_id: str,
        conversation_id: str,
        known_order_ids: list[str] | None = None,
        rag_assistant: Any = None,
    ) -> OrchestratorResult:
        """Attempt structured, policy-checked tool execution (including multi-task queries)."""
        t0 = time.perf_counter()
        org_id = auth.org_id or auth.attributes.get("org_id", DEFAULT_ECOMMERCE_ORG_ID)
        prompt_cfg = self.get_active_prompt(org_id)
        active_rag = rag_assistant or self.rag
        intent = self.classify_intent(message, has_context_order=bool(known_order_ids))
        ord_matches = self._unique_preserve(_ORD_RE.findall(message))
        trk_matches = self._unique_preserve(_TRK_RE.findall(message))
        sku_matches = self._unique_preserve(_SKU_RE.findall(message))
        if not ord_matches and known_order_ids and intent in ("order_status", "shipment_tracking", "return_refund", "payment_issue"):
            ord_matches = [known_order_ids[-1].upper()]

        # If tools are disabled at org AI config, skip directly to RAG/clarification
        if not prompt_cfg.allow_tool_calls:
            return OrchestratorResult(
                handled_by_tool=False,
                intent=intent,
                reply_text="",
                confidence=0.0,
                order_ids_mentioned=ord_matches,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        tools_called: list[str] = []
        tool_cards: list[dict[str, Any]] = []
        reply_text = ""
        handled = False
        confidence = 0.0
        handoff = False
        clarify = False
        error_str = ""
        citations: list[dict[str, Any]] = []
        low = message.lower()

        try:
            # 1. Explicit Human Handoff Request
            if intent == "human_handoff":
                tools_called.append("escalate_to_human")
                handled = True
                handoff = True
                confidence = 0.99
                reply_text = (
                    "I've connected this conversation with our human support team and shared your full context. "
                    "A specialist will join shortly and AI auto-replies are paused once an agent takes over."
                )

            # 2. Billing / Duplicate Charge / Payment Issue -> Verify Order Billing & Escalate
            elif intent == "payment_issue":
                tools_called.append("check_payment_and_escalate")
                handled = True
                handoff = True
                confidence = 0.96
                if ord_matches:
                    order = self.commerce.get_order(org_id=org_id, order_id=ord_matches[0], auth=auth)
                    if order is not None:
                        tool_cards.append({"type": "order", "data": order.to_dict()})
                        reply_text = (
                            f"I verified billing details for **{order.order_id}** (`{order.payment_status}` via **{order.payment_method_masked}**, "
                            f"Subtotal: {order.currency} {order.subtotal:.2f}, Discount: -{order.currency} {order.discount:.2f}, "
                            f"Shipping: {order.currency} {order.shipping_fee:.2f}, Total billed: **{order.currency} {order.total_amount:.2f}**).\n\n"
                            "Because duplicate or disputed charges require payment-processor verification, I have **escalated this case to a Billing Specialist** "
                            "who will reconcile the duplicate authorization and confirm the refund to your original card."
                        )
                    else:
                        clarify = True
                        reply_text = (
                            f"I could not find order `{ord_matches[0]}` on your account, so I have flagged this billing alert "
                            "for immediate specialist review. Please share your bank reference or receipt if available."
                        )
                else:
                    cust_orders = self.commerce.list_orders(org_id=org_id, customer_id=customer_id, limit=3)
                    for o in cust_orders:
                        tool_cards.append({"type": "order", "data": o.to_dict()})
                    reply_text = (
                        "I've flagged your duplicate/unauthorized payment concern for immediate **Billing Specialist** review. "
                        "Please confirm the order ID (`ORD-...`) affected or upload your card statement screenshot for faster reconciliation."
                    )

            # 3. Product Catalog Search & Recommendations
            elif intent == "product_search":
                tools_called.append("search_catalog")
                p_reply, p_cards, p_found = self._run_product_task(
                    org_id=org_id, message=message, sku_matches=sku_matches
                )
                if p_reply:
                    handled = True
                    confidence = 0.93 if p_found else 0.78
                    tool_cards.extend(p_cards)
                    reply_text = p_reply

            # 4. Order Status & Shipment Tracking (Single or Multi-Order!)
            elif intent in ("order_status", "shipment_tracking"):
                tools_called.append("lookup_order_and_shipment")
                handled = True
                if ord_matches or trk_matches:
                    if len(ord_matches) > 1:
                        lines = [f"Here is the live verified status across **{len(ord_matches)} orders**:"]
                        found_any = False
                        for oid in ord_matches[:5]:
                            order = self.commerce.get_order(org_id=org_id, order_id=oid, auth=auth)
                            ship = self.commerce.get_shipment(org_id=org_id, order_id=oid) if order else None
                            if order is not None:
                                found_any = True
                                tool_cards.append({"type": "order", "data": order.to_dict()})
                                if ship:
                                    tool_cards.append({"type": "shipment", "data": ship.to_dict()})
                                lines.append(f"- {self._format_order_details(order, ship)}")
                            else:
                                lines.append(f"- Order **{oid}**: not found on this account.")
                        confidence = 0.96 if found_any else 0.80
                        reply_text = "\n".join(lines)
                    else:
                        ship = self.commerce.get_shipment(
                            org_id=org_id,
                            tracking_number=trk_matches[0] if trk_matches else None,
                            order_id=ord_matches[0] if ord_matches else None,
                        )
                        target_oid = ord_matches[0] if ord_matches else (ship.order_id if ship else "")
                        order = (
                            self.commerce.get_order(org_id=org_id, order_id=target_oid, auth=auth)
                            if target_oid
                            else None
                        )
                        if order is None:
                            explicit_order_q = any(
                                k in low
                                for k in ("order status", "track", "tracking", "shipment", "where is my order", "check order", "status of ord")
                            )
                            if not explicit_order_q and not trk_matches:
                                handled = False
                            else:
                                confidence = 0.85
                                clarify = True
                                reply_text = (
                                    f"I could not find an order matching {target_oid or trk_matches[0]}. "
                                    "Please verify your order ID (for example `ORD-5001`) or tracking number (`TRK-...`)."
                                )
                        else:
                            confidence = 0.97
                            tool_cards.append({"type": "order", "data": order.to_dict()})
                            if ship:
                                tool_cards.append({"type": "shipment", "data": ship.to_dict()})
                            reply_text = self._format_order_details(order, ship)
                else:
                    cust_orders = self.commerce.list_orders(org_id=org_id, customer_id=customer_id, limit=8)
                    if not cust_orders:
                        clarify = True
                        confidence = 0.80
                        reply_text = (
                            "I don't see any orders linked to your account yet. Please share your order ID (`ORD-...`) "
                            "or attach your order invoice so I can check it for you."
                        )
                    elif len(cust_orders) == 1:
                        o = cust_orders[0]
                        ship = self.commerce.get_shipment(org_id=org_id, order_id=o.order_id)
                        tool_cards.append({"type": "order", "data": o.to_dict()})
                        if ship:
                            tool_cards.append({"type": "shipment", "data": ship.to_dict()})
                        confidence = 0.93
                        reply_text = self._format_order_details(o, ship)
                    else:
                        wants_all = any(k in low for k in ("my orders", "recent orders", "all my orders", "list orders"))
                        clarify = not wants_all
                        confidence = 0.91 if wants_all else 0.88
                        order_summaries = ", ".join(f"**{o.order_id}** ({o.status}, {o.currency} {o.total_amount:.2f})" for o in cust_orders)
                        for o in cust_orders[:4]:
                            tool_cards.append({"type": "order", "data": o.to_dict()})
                        if wants_all:
                            reply_text = (
                                f"Here are all **{len(cust_orders)} orders** on your account: {order_summaries}. "
                                "Ask about any specific `ORD-...` for live carrier checkpoints, cancellation, or return eligibility."
                            )
                        else:
                            reply_text = (
                                f"I found {len(cust_orders)} recent orders on your account: {order_summaries}. "
                                "Which order ID would you like to inspect or track?"
                            )

            # 5. Policy-Checked Cancellation / Return Eligibility / Refund Execution
            elif intent == "return_refund":
                is_cancel = "cancel" in low
                is_eligibility_check = (
                    not is_cancel
                    and any(p in low for p in ("can i return", "eligible for return", "return eligibility", "return window for", "still return"))
                    and not any(p in low for p in ("initiate", "request", "submit", "want a refund", "refund ord-", "refund my order", "return my order"))
                )
                if not ord_matches:
                    cust_orders = self.commerce.list_orders(org_id=org_id, customer_id=customer_id, limit=6)
                    handled = True
                    clarify = True
                    confidence = 0.85
                    if cust_orders:
                        summary = ", ".join(f"**{o.order_id}** ({o.status}, ${o.total_amount:.2f})" for o in cust_orders)
                        reply_text = (
                            f"To process a {'cancellation' if is_cancel else 'return or refund'} under store policy, "
                            f"please confirm which order ID you mean: {summary}."
                        )
                    else:
                        reply_text = "Please share the order ID (`ORD-...`) for the item you would like to return, cancel, or refund."
                else:
                    oid = ord_matches[0]
                    if is_cancel:
                        tools_called.append("cancel_order")
                        res = self.commerce.cancel_order(auth=auth, order_id=oid, reason=message)
                        handled = True
                        confidence = 0.96
                        if res["cancelled"]:
                            tool_cards.append({"type": "return_request", "data": res["return_request"]})
                            reply_text = (
                                f"Order **{oid}** has been cancelled per store policy and your full refund "
                                f"({res['return_request']['currency']} {res['return_request']['refund_amount']:.2f}) "
                                f"was automatically approved (Ref: `{res['return_request']['return_id']}`)."
                            )
                        else:
                            handoff = False
                            reply_text = res["reason"]
                    elif is_eligibility_check:
                        tools_called.append("check_return_eligibility")
                        handled = True
                        confidence = 0.95
                        elig_msg, elig_cards = self._evaluate_return_eligibility(
                            auth=auth, org_id=org_id, order_id=oid
                        )
                        tool_cards.extend(elig_cards)
                        reply_text = elig_msg
                    else:
                        action_verbs = ("initiate", "request", "submit", "refund ord-", "return ord-", "want a refund for ord-", "process a refund", "refund my order")
                        if any(v in low for v in action_verbs) or ord_matches:
                            tools_called.append("request_return_or_refund")
                            ret = self.commerce.request_return_or_refund(
                                auth=auth,
                                order_id=oid,
                                reason=message,
                                request_type="refund",
                            )
                            handled = True
                            confidence = 0.96
                            tool_cards.append({"type": "return_request", "data": ret.to_dict()})
                            if ret.status == "approved":
                                reply_text = (
                                    f"Your refund request **{ret.return_id}** for order **{ret.order_id}** "
                                    f"({ret.currency} {ret.refund_amount:.2f}) has been **approved** automatically. "
                                    f"{ret.policy_notes}"
                                )
                            elif ret.status == "rejected_policy":
                                handoff = True
                                reply_text = (
                                    f"Refund request **{ret.return_id}** for **{ret.order_id}** could not be auto-approved: "
                                    f"{ret.policy_notes}"
                                )
                            else:
                                handoff = True
                                reply_text = (
                                    f"Your return/refund request **{ret.return_id}** for **{ret.order_id}** "
                                    f"has been submitted for specialist review (**{ret.status.replace('_', ' ')}**). "
                                    f"{ret.policy_notes}"
                                )

            # 6. Ticket Status Lookup
            elif intent == "ticket_status" and self.tickets is not None:
                tools_called.append("lookup_customer_tickets")
                handled = True
                confidence = 0.91
                t_msg, t_cards = self._run_ticket_task(auth=auth, customer_id=customer_id)
                reply_text = t_msg
                tool_cards.extend(t_cards)

            # 7. Compound / Multi-Task Execution (handle multiple queries & tools in one turn)
            is_compound = any(sep in low for sep in (" and ", " also ", " + ", ";"))
            if handled and is_compound:
                sections: list[str] = [reply_text]
                # Secondary product / warranty lookup
                if intent != "product_search" and (
                    sku_matches
                    or any(k in low for k in ("recommend", "under $", "headphones", "keyboard", "webcam", "warranty"))
                ):
                    p_msg, p_cards, _ = self._run_product_task(
                        org_id=org_id, message=message, sku_matches=sku_matches
                    )
                    if p_msg:
                        tools_called.append("search_catalog")
                        tool_cards.extend(p_cards)
                        sections.append(f"**Product & Warranty Check:**\n{p_msg}")

                # Secondary ticket lookup
                if intent != "ticket_status" and self.tickets is not None and any(
                    k in low for k in ("my ticket", "open ticket", "support ticket")
                ):
                    t_msg, t_cards = self._run_ticket_task(auth=auth, customer_id=customer_id)
                    if t_msg:
                        tools_called.append("lookup_customer_tickets")
                        tool_cards.extend(t_cards)
                        sections.append(f"**Support Tickets:**\n{t_msg}")

                # Secondary verified KB policy lookup (shipping speeds, holiday return policy, etc.)
                if (
                    active_rag is not None
                    and active_rag.list_documents()
                    and any(
                        k in low
                        for k in (
                            "express shipping",
                            "standard shipping",
                            "express vs standard",
                            "shipping speed",
                            "shipping rate",
                            "holiday",
                            "return policy",
                            "warranty policy",
                            "refund policy",
                        )
                    )
                ):
                    rag_ans = active_rag.answer(message, auth=auth)
                    if rag_ans.status == "answered" and rag_ans.answer:
                        tools_called.append("rag_policy_lookup")
                        citations = [{"doc_id": d} for d in rag_ans.cited_doc_ids]
                        sections.append(f"**Store Policy Summary:**\n{rag_ans.answer}")

                if len(sections) > 1:
                    reply_text = "\n\n".join(sections)
                    confidence = max(confidence, 0.93)

        except AccessDeniedError as exc:
            handled = True
            confidence = 1.0
            error_str = str(exc)
            reply_text = (
                "For account security, you can only view or modify orders associated with your own customer profile. "
                "Please sign in with the account that placed that order or ask a support specialist for verified assistance."
            )
        except Exception as exc:
            error_str = str(exc)
            handled = True
            confidence = 0.70
            reply_text = f"I checked your request carefully: {exc}"

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return OrchestratorResult(
            handled_by_tool=handled,
            intent=intent,
            reply_text=reply_text,
            confidence=confidence,
            tools_called=list(dict.fromkeys(tools_called)),
            tool_cards=tool_cards,
            requires_human_handoff=handoff,
            clarification_requested=clarify,
            order_ids_mentioned=ord_matches,
            citations=citations,
            latency_ms=elapsed_ms,
            error=error_str,
        )

    # ---- Telemetry & Feedback ----

    def record_telemetry(
        self,
        *,
        org_id: str,
        conversation_id: str,
        intent: str,
        provider: str,
        model: str,
        prompt_text: str,
        reply_text: str,
        latency_ms: float,
        confidence: float,
        used_rag: bool,
        tools_called: list[str] | None = None,
        error: str = "",
    ) -> None:
        now = self.clock.now().isoformat()
        p_tokens = max(1, len(prompt_text.split()) * 4 // 3)
        c_tokens = max(1, len(reply_text.split()) * 4 // 3)
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO ai_telemetry
                  (org_id, conversation_id, intent, provider, model, prompt_tokens, completion_tokens,
                   latency_ms, confidence, used_rag, tools_called_json, error, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    org_id,
                    conversation_id,
                    intent,
                    provider,
                    model,
                    p_tokens,
                    c_tokens,
                    round(float(latency_ms), 2),
                    round(float(confidence), 4),
                    1 if used_rag else 0,
                    json.dumps(tools_called or []),
                    error,
                    now,
                ),
            )

    def record_feedback(
        self,
        *,
        org_id: str,
        conversation_id: str,
        rating: int,
        comment: str = "",
    ) -> None:
        now = self.clock.now().isoformat()
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO ai_telemetry
                  (org_id, conversation_id, intent, provider, model, prompt_tokens, completion_tokens,
                   latency_ms, confidence, used_rag, tools_called_json, error, feedback_rating, feedback_comment, created_at)
                VALUES (?, ?, 'feedback', 'user', 'csat', 0, 0, 0.0, 1.0, 0, '[]', '', ?, ?, ?)
                """,
                (org_id, conversation_id, int(rating), comment.strip()[:400], now),
            )

    def get_telemetry_summary(self, org_id: str, *, limit: int = 40) -> dict[str, Any]:
        rows = self.db.query_all(
            """
            SELECT * FROM ai_telemetry WHERE org_id = ? ORDER BY id DESC LIMIT ?
            """,
            (org_id, limit),
        )
        all_stats = self.db.query_one(
            """
            SELECT
              COUNT(*) AS turns,
              COALESCE(SUM(prompt_tokens), 0) AS total_prompt_tokens,
              COALESCE(SUM(completion_tokens), 0) AS total_completion_tokens,
              COALESCE(AVG(latency_ms), 0.0) AS avg_latency_ms,
              COALESCE(AVG(confidence), 0.0) AS avg_confidence,
              SUM(CASE WHEN error != '' THEN 1 ELSE 0 END) AS error_count,
              SUM(CASE WHEN used_rag = 1 THEN 1 ELSE 0 END) AS rag_count
            FROM ai_telemetry WHERE org_id = ? AND intent != 'feedback'
            """,
            (org_id,),
        ) or {}
        tool_rows = self.db.query_all(
            "SELECT tools_called_json, intent, feedback_rating FROM ai_telemetry WHERE org_id = ?",
            (org_id,),
        )
        tool_counts: dict[str, int] = {}
        feedback_list: list[int] = []
        for tr in tool_rows:
            for tname in decode_json_field(tr.get("tools_called_json"), []):
                tool_counts[tname] = tool_counts.get(tname, 0) + 1
            if tr.get("feedback_rating") is not None:
                feedback_list.append(int(tr["feedback_rating"]))

        return {
            "org_id": org_id,
            "turns_total": int(all_stats.get("turns") or 0),
            "total_prompt_tokens": int(all_stats.get("total_prompt_tokens") or 0),
            "total_completion_tokens": int(all_stats.get("total_completion_tokens") or 0),
            "avg_latency_ms": round(float(all_stats.get("avg_latency_ms") or 0.0), 2),
            "avg_confidence": round(float(all_stats.get("avg_confidence") or 0.0), 4),
            "error_count": int(all_stats.get("error_count") or 0),
            "rag_turns": int(all_stats.get("rag_count") or 0),
            "tool_usage": tool_counts,
            "feedback_count": len(feedback_list),
            "avg_feedback_rating": round(sum(feedback_list) / len(feedback_list), 2) if feedback_list else None,
            "recent_events": [
                {
                    "id": r["id"],
                    "conversation_id": r["conversation_id"],
                    "intent": r["intent"],
                    "provider": r["provider"],
                    "model": r["model"],
                    "prompt_tokens": r["prompt_tokens"],
                    "completion_tokens": r["completion_tokens"],
                    "latency_ms": r["latency_ms"],
                    "confidence": r["confidence"],
                    "tools_called": decode_json_field(r.get("tools_called_json"), []),
                    "error": r["error"],
                    "feedback_rating": r["feedback_rating"],
                    "feedback_comment": r["feedback_comment"],
                    "created_at": r["created_at"],
                }
                for r in rows[:20]
            ],
        }
