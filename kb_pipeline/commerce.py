"""E-commerce domain engine: customers, product catalog, orders, shipments, cancellations, and policy-driven returns/refunds."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from .clock import Clock
from .db import Database, decode_json_field
from .models import AccessDeniedError
from .orgs import DEFAULT_ECOMMERCE_ORG_ID, OrganizationManager
from .security import AuthContext, Role


@dataclass
class CustomerProfile:
    org_id: str
    customer_id: str
    name: str
    email: str = ""
    phone: str = ""
    tier: str = "standard"
    locale: str = "en"
    notes: str = ""
    created_at: str = ""
    updated_at: str = ""

    def to_dict(self, *, mask_pii: bool = False) -> dict[str, Any]:
        email_val = self.email
        phone_val = self.phone
        if mask_pii:
            if "@" in email_val:
                local, dom = email_val.split("@", 1)
                email_val = f"{local[:2]}***@{dom}"
            if len(phone_val) >= 4:
                phone_val = f"***-***-{phone_val[-4:]}"
        return {
            "org_id": self.org_id,
            "customer_id": self.customer_id,
            "name": self.name,
            "email": email_val,
            "phone": phone_val,
            "tier": self.tier,
            "locale": self.locale,
            "notes": self.notes,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


@dataclass
class Product:
    org_id: str
    sku: str
    name: str
    category: str
    price: float
    currency: str = "USD"
    stock_qty: int = 0
    status: str = "active"
    specs: dict[str, Any] = field(default_factory=dict)
    warranty_days: int = 365
    returnable: bool = True
    return_window_days: int = 30
    tags: str = ""
    description: str = ""
    updated_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "org_id": self.org_id,
            "sku": self.sku,
            "name": self.name,
            "category": self.category,
            "price": self.price,
            "currency": self.currency,
            "stock_qty": self.stock_qty,
            "in_stock": self.stock_qty > 0 and self.status == "active",
            "status": self.status,
            "specs": dict(self.specs),
            "warranty_days": self.warranty_days,
            "returnable": self.returnable,
            "return_window_days": self.return_window_days,
            "tags": self.tags,
            "description": self.description,
            "updated_at": self.updated_at,
        }


@dataclass
class Order:
    org_id: str
    order_id: str
    customer_id: str
    status: str
    payment_status: str
    payment_method_masked: str
    subtotal: float
    discount: float
    shipping_fee: float
    total_amount: float
    currency: str
    items: list[dict[str, Any]]
    shipping_address_masked: str
    placed_at: str
    updated_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "org_id": self.org_id,
            "order_id": self.order_id,
            "customer_id": self.customer_id,
            "status": self.status,
            "payment_status": self.payment_status,
            "payment_method_masked": self.payment_method_masked,
            "subtotal": self.subtotal,
            "discount": self.discount,
            "shipping_fee": self.shipping_fee,
            "total_amount": self.total_amount,
            "currency": self.currency,
            "items": list(self.items),
            "shipping_address_masked": self.shipping_address_masked,
            "placed_at": self.placed_at,
            "updated_at": self.updated_at,
        }


@dataclass
class Shipment:
    org_id: str
    tracking_number: str
    order_id: str
    carrier: str
    status: str
    estimated_delivery: str
    delivered_at: str
    last_location: str
    events: list[dict[str, Any]]
    updated_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "org_id": self.org_id,
            "tracking_number": self.tracking_number,
            "order_id": self.order_id,
            "carrier": self.carrier,
            "status": self.status,
            "estimated_delivery": self.estimated_delivery,
            "delivered_at": self.delivered_at,
            "last_location": self.last_location,
            "events": list(self.events),
            "updated_at": self.updated_at,
        }


@dataclass
class ReturnRequest:
    return_id: str
    org_id: str
    order_id: str
    customer_id: str
    reason: str
    request_type: str
    status: str
    refund_amount: float
    currency: str
    policy_notes: str
    approved_by: str
    created_at: str
    updated_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "return_id": self.return_id,
            "org_id": self.org_id,
            "order_id": self.order_id,
            "customer_id": self.customer_id,
            "reason": self.reason,
            "request_type": self.request_type,
            "status": self.status,
            "refund_amount": self.refund_amount,
            "currency": self.currency,
            "policy_notes": self.policy_notes,
            "approved_by": self.approved_by,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class CommerceService:
    """Multi-tenant E-Commerce backend managing catalog, customers, orders, shipments, and rule-checked refunds."""

    def __init__(self, db: Database, orgs: OrganizationManager, clock: Clock) -> None:
        self.db = db
        self.orgs = orgs
        self.clock = clock

    # ---- Authorization Helpers ----

    @staticmethod
    def _auth_org(auth: AuthContext | None, explicit_org: str | None = None) -> str:
        if auth is None:
            return explicit_org or DEFAULT_ECOMMERCE_ORG_ID
        caller_org = auth.org_id or auth.attributes.get("org_id", DEFAULT_ECOMMERCE_ORG_ID)
        if explicit_org and explicit_org != caller_org:
            raise AccessDeniedError(
                f"Cross-tenant access denied: principal belongs to {caller_org!r}, requested {explicit_org!r}"
            )
        return caller_org

    # ---- Customers ----

    def upsert_customer(
        self,
        *,
        org_id: str,
        customer_id: str,
        name: str,
        email: str = "",
        phone: str = "",
        tier: str = "standard",
        locale: str = "en",
        notes: str = "",
    ) -> CustomerProfile:
        now = self.clock.now().isoformat()
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO customers
                  (org_id, customer_id, name, email, phone, tier, locale, notes, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(org_id, customer_id) DO UPDATE SET
                  name = excluded.name,
                  email = CASE WHEN excluded.email != '' THEN excluded.email ELSE customers.email END,
                  phone = CASE WHEN excluded.phone != '' THEN excluded.phone ELSE customers.phone END,
                  tier = excluded.tier,
                  locale = excluded.locale,
                  notes = CASE WHEN excluded.notes != '' THEN excluded.notes ELSE customers.notes END,
                  updated_at = excluded.updated_at
                """,
                (org_id, customer_id, name, email, phone, tier, locale, notes, now, now),
            )
        prof = self.get_customer(org_id=org_id, customer_id=customer_id)
        assert prof is not None
        return prof

    def get_customer(self, *, org_id: str, customer_id: str) -> CustomerProfile | None:
        row = self.db.query_one(
            "SELECT * FROM customers WHERE org_id = ? AND customer_id = ?",
            (org_id, customer_id),
        )
        return CustomerProfile(**row) if row else None

    def list_customers(self, *, org_id: str, query: str = "", limit: int = 50) -> list[CustomerProfile]:
        rows = self.db.query_all(
            "SELECT * FROM customers WHERE org_id = ? ORDER BY updated_at DESC LIMIT ?",
            (org_id, limit * 2),
        )
        out: list[CustomerProfile] = []
        ql = query.strip().lower()
        for r in rows:
            if ql and ql not in (
                f"{r['customer_id']} {r['name']} {r['email']} {r['tier']}".lower()
            ):
                continue
            out.append(CustomerProfile(**r))
            if len(out) >= limit:
                break
        return out

    # ---- Products & Recommendations ----

    def upsert_product(
        self,
        *,
        org_id: str,
        sku: str,
        name: str,
        category: str,
        price: float,
        currency: str = "USD",
        stock_qty: int = 10,
        status: str = "active",
        specs: dict[str, Any] | None = None,
        warranty_days: int = 365,
        returnable: bool = True,
        return_window_days: int = 30,
        tags: str = "",
        description: str = "",
    ) -> Product:
        now = self.clock.now().isoformat()
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO products
                  (org_id, sku, name, category, price, currency, stock_qty, status, specs_json,
                   warranty_days, returnable, return_window_days, tags, description, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(org_id, sku) DO UPDATE SET
                  name = excluded.name,
                  category = excluded.category,
                  price = excluded.price,
                  currency = excluded.currency,
                  stock_qty = excluded.stock_qty,
                  status = excluded.status,
                  specs_json = excluded.specs_json,
                  warranty_days = excluded.warranty_days,
                  returnable = excluded.returnable,
                  return_window_days = excluded.return_window_days,
                  tags = excluded.tags,
                  description = excluded.description,
                  updated_at = excluded.updated_at
                """,
                (
                    org_id,
                    sku,
                    name,
                    category,
                    float(price),
                    currency,
                    int(stock_qty),
                    status,
                    json.dumps(specs or {}),
                    int(warranty_days),
                    1 if returnable else 0,
                    int(return_window_days),
                    tags,
                    description,
                    now,
                ),
            )
        p = self.get_product(org_id=org_id, sku=sku)
        assert p is not None
        return p

    @staticmethod
    def _row_to_product(row: dict[str, Any]) -> Product:
        return Product(
            org_id=row["org_id"],
            sku=row["sku"],
            name=row["name"],
            category=row["category"],
            price=float(row["price"]),
            currency=row["currency"],
            stock_qty=int(row["stock_qty"]),
            status=row["status"],
            specs=decode_json_field(row.get("specs_json"), {}),
            warranty_days=int(row["warranty_days"]),
            returnable=bool(row["returnable"]),
            return_window_days=int(row["return_window_days"]),
            tags=row["tags"],
            description=row["description"],
            updated_at=row["updated_at"],
        )

    def get_product(self, *, org_id: str, sku: str) -> Product | None:
        row = self.db.query_one(
            "SELECT * FROM products WHERE org_id = ? AND LOWER(sku) = LOWER(?)",
            (org_id, sku.strip()),
        )
        return self._row_to_product(row) if row else None

    def search_products(
        self,
        *,
        org_id: str,
        query: str = "",
        category: str = "",
        max_price: float | None = None,
        in_stock_only: bool = False,
        limit: int = 12,
    ) -> list[Product]:
        rows = self.db.query_all(
            "SELECT * FROM products WHERE org_id = ? AND status = 'active' ORDER BY name ASC",
            (org_id,),
        )
        tokens = [t.strip("?!.,'\"") for t in query.lower().replace(",", " ").split()]
        stop = {
            "for", "with", "under", "below", "the", "and", "can", "you", "recommend",
            "need", "want", "find", "show", "me", "any", "good", "best", "product",
            "products", "what", "which", "is", "are", "on", "in", "of", "to", "do",
            "does", "have", "has", "about", "tell", "warranty", "price", "cost",
            "how", "much", "many", "this", "that", "your", "my", "please", "some",
            "looking", "buy", "sell", "carrying", "carry",
        }
        terms = [
            t for t in tokens
            if t and t not in stop and (len(t) >= 3 or t in ("4k", "bt", "pc"))
        ]
        if not query.strip():
            terms = []
        elif not terms:
            return []
        cat_l = category.strip().lower()

        scored: list[tuple[int, Product]] = []
        for r in rows:
            prod = self._row_to_product(r)
            if cat_l and cat_l not in prod.category.lower():
                continue
            if max_price is not None and prod.price > max_price:
                continue
            if in_stock_only and prod.stock_qty <= 0:
                continue
            if not terms:
                scored.append((1, prod))
                continue
            hay = " ".join(
                [
                    prod.sku,
                    prod.name,
                    prod.category,
                    prod.tags,
                    prod.description,
                    json.dumps(prod.specs),
                ]
            ).lower()
            hits = sum(1 for t in terms if t in hay)
            if hits > 0:
                # Boost name/SKU exact token matches
                name_hits = sum(1 for t in terms if t in prod.name.lower() or t in prod.sku.lower())
                scored.append((hits * 2 + name_hits, prod))

        scored.sort(key=lambda item: (-item[0], -int(item[1].stock_qty > 0), item[1].price))
        return [p for _, p in scored[:limit]]

    # ---- Orders & Shipments ----

    def upsert_order(
        self,
        *,
        org_id: str,
        order_id: str,
        customer_id: str,
        status: str,
        payment_status: str = "paid",
        payment_method_masked: str = "Visa **** 4242",
        items: list[dict[str, Any]],
        discount: float = 0.0,
        shipping_fee: float = 0.0,
        currency: str = "USD",
        shipping_address_masked: str = "",
        placed_at: str | None = None,
    ) -> Order:
        now = self.clock.now().isoformat()
        placed = placed_at or now
        subtotal = round(
            sum(float(it.get("unit_price", 0.0)) * int(it.get("qty", 1)) for it in items),
            2,
        )
        total = round(max(0.0, subtotal - float(discount) + float(shipping_fee)), 2)
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO orders
                  (org_id, order_id, customer_id, status, payment_status, payment_method_masked,
                   subtotal, discount, shipping_fee, total_amount, currency, items_json,
                   shipping_address_masked, placed_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(org_id, order_id) DO UPDATE SET
                  status = excluded.status,
                  payment_status = excluded.payment_status,
                  payment_method_masked = excluded.payment_method_masked,
                  subtotal = excluded.subtotal,
                  discount = excluded.discount,
                  shipping_fee = excluded.shipping_fee,
                  total_amount = excluded.total_amount,
                  items_json = excluded.items_json,
                  shipping_address_masked = excluded.shipping_address_masked,
                  updated_at = excluded.updated_at
                """,
                (
                    org_id,
                    order_id,
                    customer_id,
                    status,
                    payment_status,
                    payment_method_masked,
                    subtotal,
                    float(discount),
                    float(shipping_fee),
                    total,
                    currency,
                    json.dumps(items),
                    shipping_address_masked,
                    placed,
                    now,
                ),
            )
        ord_obj = self.get_order(org_id=org_id, order_id=order_id)
        assert ord_obj is not None
        return ord_obj

    @staticmethod
    def _row_to_order(row: dict[str, Any]) -> Order:
        return Order(
            org_id=row["org_id"],
            order_id=row["order_id"],
            customer_id=row["customer_id"],
            status=row["status"],
            payment_status=row["payment_status"],
            payment_method_masked=row["payment_method_masked"],
            subtotal=float(row["subtotal"]),
            discount=float(row["discount"]),
            shipping_fee=float(row["shipping_fee"]),
            total_amount=float(row["total_amount"]),
            currency=row["currency"],
            items=decode_json_field(row.get("items_json"), []),
            shipping_address_masked=row["shipping_address_masked"],
            placed_at=row["placed_at"],
            updated_at=row["updated_at"],
        )

    def get_order(
        self,
        *,
        org_id: str,
        order_id: str,
        auth: AuthContext | None = None,
    ) -> Order | None:
        row = self.db.query_one(
            "SELECT * FROM orders WHERE org_id = ? AND UPPER(order_id) = UPPER(?)",
            (org_id, order_id.strip()),
        )
        if not row:
            return None
        order = self._row_to_order(row)
        if auth is not None and auth.role == Role.CHATBOT_USER and order.customer_id != auth.user_id:
            raise AccessDeniedError(
                f"Customer {auth.user_id!r} cannot access order {order.order_id!r}"
            )
        return order

    def list_orders(
        self,
        *,
        org_id: str,
        customer_id: str | None = None,
        status: str = "",
        limit: int = 50,
    ) -> list[Order]:
        sql = "SELECT * FROM orders WHERE org_id = ?"
        params: list[Any] = [org_id]
        if customer_id:
            sql += " AND customer_id = ?"
            params.append(customer_id)
        if status and status != "all":
            sql += " AND status = ?"
            params.append(status)
        sql += " ORDER BY placed_at DESC LIMIT ?"
        params.append(limit)
        return [self._row_to_order(r) for r in self.db.query_all(sql, tuple(params))]

    def upsert_shipment(
        self,
        *,
        org_id: str,
        tracking_number: str,
        order_id: str,
        carrier: str,
        status: str,
        estimated_delivery: str = "",
        delivered_at: str = "",
        last_location: str = "",
        events: list[dict[str, Any]] | None = None,
    ) -> Shipment:
        now = self.clock.now().isoformat()
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO shipments
                  (org_id, tracking_number, order_id, carrier, status, estimated_delivery,
                   delivered_at, last_location, events_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(org_id, tracking_number) DO UPDATE SET
                  status = excluded.status,
                  estimated_delivery = excluded.estimated_delivery,
                  delivered_at = excluded.delivered_at,
                  last_location = excluded.last_location,
                  events_json = excluded.events_json,
                  updated_at = excluded.updated_at
                """,
                (
                    org_id,
                    tracking_number,
                    order_id,
                    carrier,
                    status,
                    estimated_delivery,
                    delivered_at,
                    last_location,
                    json.dumps(events or []),
                    now,
                ),
            )
        s = self.get_shipment(org_id=org_id, order_id=order_id)
        assert s is not None
        return s

    @staticmethod
    def _row_to_shipment(row: dict[str, Any]) -> Shipment:
        return Shipment(
            org_id=row["org_id"],
            tracking_number=row["tracking_number"],
            order_id=row["order_id"],
            carrier=row["carrier"],
            status=row["status"],
            estimated_delivery=row["estimated_delivery"],
            delivered_at=row["delivered_at"],
            last_location=row["last_location"],
            events=decode_json_field(row.get("events_json"), []),
            updated_at=row["updated_at"],
        )

    def get_shipment(
        self,
        *,
        org_id: str,
        order_id: str | None = None,
        tracking_number: str | None = None,
    ) -> Shipment | None:
        if tracking_number:
            row = self.db.query_one(
                "SELECT * FROM shipments WHERE org_id = ? AND UPPER(tracking_number) = UPPER(?)",
                (org_id, tracking_number.strip()),
            )
            if row:
                return self._row_to_shipment(row)
        if order_id:
            row = self.db.query_one(
                "SELECT * FROM shipments WHERE org_id = ? AND UPPER(order_id) = UPPER(?)",
                (org_id, order_id.strip()),
            )
            if row:
                return self._row_to_shipment(row)
        return None

    # ---- Policy-Governed Returns, Refunds & Cancellations ----

    def list_returns(
        self,
        *,
        org_id: str,
        customer_id: str | None = None,
        order_id: str | None = None,
    ) -> list[ReturnRequest]:
        sql = "SELECT * FROM return_requests WHERE org_id = ?"
        params: list[Any] = [org_id]
        if customer_id:
            sql += " AND customer_id = ?"
            params.append(customer_id)
        if order_id:
            sql += " AND UPPER(order_id) = UPPER(?)"
            params.append(order_id)
        sql += " ORDER BY created_at DESC"
        return [ReturnRequest(**r) for r in self.db.query_all(sql, tuple(params))]

    def request_return_or_refund(
        self,
        *,
        auth: AuthContext,
        order_id: str,
        reason: str,
        request_type: str = "refund",
    ) -> ReturnRequest:
        """Evaluate configurable org + product policies and execute or escalate return/refund requests."""
        org_id = self._auth_org(auth)
        order = self.get_order(org_id=org_id, order_id=order_id, auth=auth)
        if order is None:
            raise ValueError(f"Order {order_id!r} not found in organization {org_id!r}")

        org = self.orgs.get_organization(org_id)
        assert org is not None
        now_dt = self.clock.now()
        now_iso = now_dt.isoformat()

        if order.status == "refunded":
            raise ValueError(f"Order {order.order_id} has already been refunded.")
        if order.status == "cancelled":
            raise ValueError(f"Order {order.order_id} is already cancelled.")

        # Check product returnability & days since delivery/order
        window_days = org.settings.return_window_days
        non_returnable_items: list[str] = []
        for item in order.items:
            prod = self.get_product(org_id=org_id, sku=str(item.get("sku", "")))
            if prod is not None:
                if not prod.returnable:
                    non_returnable_items.append(prod.name)
                window_days = min(window_days, prod.return_window_days)

        anchor_iso = order.placed_at
        ship = self.get_shipment(org_id=org_id, order_id=order.order_id)
        if ship and ship.delivered_at:
            anchor_iso = ship.delivered_at
        try:
            anchor_dt = datetime.fromisoformat(anchor_iso)
            if anchor_dt.tzinfo is None:
                anchor_dt = anchor_dt.replace(tzinfo=now_dt.tzinfo)
            age_days = max(0, (now_dt - anchor_dt).days)
        except ValueError:
            age_days = 0

        if non_returnable_items:
            status = "rejected_policy"
            policy_notes = (
                f"Item(s) marked non-returnable per catalog policy: {', '.join(non_returnable_items)}. "
                "Human specialist review required for billing exceptions."
            )
            approved_by = ""
        elif age_days > window_days:
            status = "pending_exception_review"
            policy_notes = (
                f"Order age ({age_days} days) exceeds the configured {window_days}-day return window. "
                "Queued for human supervisor exception review."
            )
            approved_by = ""
        elif order.total_amount <= org.settings.auto_refund_max_amount and request_type in (
            "refund",
            "return",
            "cancel",
        ):
            status = "approved"
            policy_notes = (
                f"Auto-approved within {window_days}-day policy window and "
                f"<= {org.settings.currency} {org.settings.auto_refund_max_amount:.2f} limit."
            )
            approved_by = "policy-engine"
        else:
            status = "pending_agent_review"
            policy_notes = (
                f"Refund amount ({org.settings.currency} {order.total_amount:.2f}) exceeds self-service limit "
                f"({org.settings.auto_refund_max_amount:.2f}); routed to support specialist."
            )
            approved_by = ""

        ret_id = f"RET-{uuid.uuid4().hex[:8].upper()}"
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO return_requests
                  (return_id, org_id, order_id, customer_id, reason, request_type, status,
                   refund_amount, currency, policy_notes, approved_by, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ret_id,
                    org_id,
                    order.order_id,
                    order.customer_id,
                    reason.strip() or "Customer requested return/refund",
                    request_type,
                    status,
                    order.total_amount if status != "rejected_policy" else 0.0,
                    order.currency,
                    policy_notes,
                    approved_by,
                    now_iso,
                    now_iso,
                ),
            )
            if status == "approved":
                new_order_status = "cancelled" if (request_type == "cancel" and order.status in ("placed", "processing")) else "refunded"
                conn.execute(
                    "UPDATE orders SET status = ?, payment_status = 'refunded', updated_at = ? WHERE org_id = ? AND order_id = ?",
                    (new_order_status, now_iso, org_id, order.order_id),
                )
            elif status in ("pending_agent_review", "pending_exception_review"):
                conn.execute(
                    "UPDATE orders SET status = 'return_requested', updated_at = ? WHERE org_id = ? AND order_id = ?",
                    (now_iso, org_id, order.order_id),
                )

        row = self.db.query_one("SELECT * FROM return_requests WHERE return_id = ?", (ret_id,))
        assert row is not None
        return ReturnRequest(**row)

    def cancel_order(self, *, auth: AuthContext, order_id: str, reason: str = "") -> dict[str, Any]:
        """Cancel an unshipped order if allowed by organization business rules."""
        org_id = self._auth_org(auth)
        order = self.get_order(org_id=org_id, order_id=order_id, auth=auth)
        if order is None:
            raise ValueError(f"Order {order_id!r} not found")
        org = self.orgs.get_organization(org_id)
        assert org is not None
        if not org.settings.allow_self_service_cancellation:
            raise AccessDeniedError("Self-service order cancellation is disabled by organization policy.")
        if order.status not in ("placed", "processing"):
            return {
                "cancelled": False,
                "order": order.to_dict(),
                "reason": (
                    f"Order {order.order_id} is currently '{order.status}' and has already left fulfillment. "
                    "You can request a return once delivered or connect with a support specialist."
                ),
            }
        ret = self.request_return_or_refund(
            auth=auth,
            order_id=order.order_id,
            reason=reason or "Cancelled prior to shipment",
            request_type="cancel",
        )
        updated_order = self.get_order(org_id=org_id, order_id=order.order_id)
        return {
            "cancelled": ret.status == "approved",
            "order": updated_order.to_dict() if updated_order else order.to_dict(),
            "return_request": ret.to_dict(),
        }

    # ---- Demo Seeder ----

    def seed_ecommerce_demo(self, *, org_id: str = DEFAULT_ECOMMERCE_ORG_ID) -> None:
        """Seed realistic e-commerce customers, catalog products, orders, and shipment timelines if empty."""
        existing = self.db.query_one(
            "SELECT COUNT(*) AS cnt FROM products WHERE org_id = ?", (org_id,)
        )
        has_products = bool(existing and int(existing["cnt"]) > 0)
        has_extended_orders = bool(
            self.db.query_one(
                "SELECT 1 FROM orders WHERE org_id = ? AND order_id = ?",
                (org_id, "ORD-5005"),
            )
        )
        if has_products and has_extended_orders:
            return

        now = self.clock.now()
        from datetime import timedelta

        if not has_products:
            # Customers
            self.upsert_customer(
                org_id=org_id,
                customer_id="customer",
                name="Maya Lin",
                email="maya.lin@example.com",
                phone="555-014-8821",
                tier="vip",
                locale="en",
                notes="Prefers email & express delivery notifications.",
            )
            self.upsert_customer(
                org_id=org_id,
                customer_id="cust-alex",
                name="Alex Rivera",
                email="alex.rivera@example.com",
                phone="555-019-4410",
                tier="standard",
                locale="es",
            )
            self.upsert_customer(
                org_id=org_id,
                customer_id="cust-priya",
                name="Priya Nair",
                email="priya.nair@example.com",
                phone="555-017-2209",
                tier="enterprise",
                locale="en",
            )

            # Catalog Products
            catalog = [
                dict(
                    sku="SKU-ANC-700",
                    name="ApexSound ANC-700 Wireless Headphones",
                    category="Audio",
                    price=129.00,
                    stock_qty=42,
                    specs={"battery_hours": 40, "bluetooth": "5.3", "weight_g": 245, "usb_c": True},
                    warranty_days=730,
                    return_window_days=30,
                    tags="headphones wireless noise cancelling bluetooth audio travel",
                    description="Active noise-cancelling wireless over-ear headphones with 40-hour battery life and multipoint Bluetooth 5.3.",
                ),
                dict(
                    sku="SKU-KEY-410",
                    name="ApexType K410 Mechanical Keyboard",
                    category="Peripherals",
                    price=89.50,
                    stock_qty=27,
                    specs={"switches": "Hot-swappable Tactile Brown", "layout": "75%", "wireless": "2.4GHz + BT"},
                    warranty_days=365,
                    return_window_days=30,
                    tags="keyboard mechanical wireless mac windows ergonomics desk",
                    description="Compact 75% gasket-mounted mechanical keyboard compatible with macOS, Windows, and Linux.",
                ),
                dict(
                    sku="SKU-HUB-220",
                    name="ApexDock 11-in-1 USB-C Hub",
                    category="Accessories",
                    price=54.00,
                    stock_qty=65,
                    specs={"power_delivery_w": 100, "hdmi": "4K@60Hz", "ethernet": "1Gbps"},
                    warranty_days=365,
                    return_window_days=30,
                    tags="usb-c dock hub macbook hdmi adapter",
                    description="11-in-1 aluminum USB-C hub with 100W Power Delivery, dual display HDMI, SD/TF slots, and Gigabit Ethernet.",
                ),
                dict(
                    sku="SKU-WATCH-500",
                    name="ApexPulse S500 Smart Fitness Watch",
                    category="Wearables",
                    price=139.00,
                    stock_qty=19,
                    specs={"water_resistance": "5ATM", "gps": "Dual-band", "battery_days": 14},
                    warranty_days=365,
                    return_window_days=30,
                    tags="smartwatch fitness tracker gps waterproof health",
                    description="Lightweight AMOLED GPS fitness smartwatch with 14-day battery, heart rate, and 5ATM swim rating.",
                ),
                dict(
                    sku="SKU-CAM-900",
                    name="ApexVision 4K Studio Webcam",
                    category="Peripherals",
                    price=169.00,
                    stock_qty=14,
                    specs={"resolution": "4K@30fps / 1080p@60fps", "hdr": True, "autofocus": "PDAF"},
                    warranty_days=730,
                    return_window_days=30,
                    tags="webcam 4k streaming video conferencing camera",
                    description="Sony STARVIS sensor 4K webcam with low-light HDR, privacy shutter, and dual beamforming mics.",
                ),
                dict(
                    sku="SKU-STAND-105",
                    name="ApexLift Ergonomic Laptop Stand",
                    category="Accessories",
                    price=39.00,
                    stock_qty=88,
                    specs={"material": "Anodized Aluminum", "max_size_in": 17},
                    warranty_days=365,
                    return_window_days=30,
                    tags="stand laptop desk ergonomics cooling",
                    description="Adjustable 6-angle aluminum laptop stand supporting notebooks up to 17 inches.",
                ),
                dict(
                    sku="SKU-BAG-310",
                    name="ApexPack Weatherproof Tech Backpack",
                    category="Travel",
                    price=95.00,
                    stock_qty=0,
                    specs={"capacity_l": 24, "laptop_sleeve_in": 16, "fabric": "Cordura 1000D"},
                    warranty_days=730,
                    return_window_days=30,
                    tags="backpack laptop bag travel waterproof",
                    description="24L water-resistant commuter backpack with padded 16-inch laptop compartment (currently restocking).",
                ),
                dict(
                    sku="SKU-CARE-100",
                    name="ApexCare+ 2-Year Accidental Digital Plan",
                    category="Protection",
                    price=29.00,
                    stock_qty=999,
                    specs={"coverage_years": 2, "delivery": "Digital instant"},
                    warranty_days=730,
                    returnable=False,
                    return_window_days=0,
                    tags="warranty care protection digital non-returnable",
                    description="2-year accidental damage & express replacement plan (digital service, non-returnable once activated).",
                ),
            ]
            for prod in catalog:
                self.upsert_product(org_id=org_id, **prod)

        # Base Orders & Enriched Shipments (seed if missing so existing orders stay intact if modified)
        base_orders = [
            dict(
                order_id="ORD-5001",
                customer_id="customer",
                status="shipped",
                payment_status="paid",
                payment_method_masked="Visa **** 4242",
                items=[{"sku": "SKU-ANC-700", "name": "ApexSound ANC-700 Wireless Headphones", "qty": 1, "unit_price": 129.0}],
                discount=0.0,
                shipping_fee=0.0,
                shipping_address_masked="742 Evergreen St, Seattle, WA ****98101",
                placed_at=(now - timedelta(days=2)).isoformat(),
            ),
            dict(
                order_id="ORD-5002",
                customer_id="customer",
                status="delivered",
                payment_status="paid",
                payment_method_masked="Mastercard **** 8819",
                items=[{"sku": "SKU-WATCH-500", "name": "ApexPulse S500 Smart Fitness Watch", "qty": 1, "unit_price": 139.0}],
                discount=0.0,
                shipping_fee=0.0,
                shipping_address_masked="742 Evergreen St, Seattle, WA ****98101",
                placed_at=(now - timedelta(days=7)).isoformat(),
            ),
            dict(
                order_id="ORD-5003",
                customer_id="customer",
                status="processing",
                payment_status="paid",
                payment_method_masked="Visa **** 4242",
                items=[{"sku": "SKU-HUB-220", "name": "ApexDock 11-in-1 USB-C Hub", "qty": 1, "unit_price": 54.0}],
                discount=0.0,
                shipping_fee=5.0,
                shipping_address_masked="742 Evergreen St, Seattle, WA ****98101",
                placed_at=(now - timedelta(hours=4)).isoformat(),
            ),
            dict(
                order_id="ORD-5004",
                customer_id="customer",
                status="delivered",
                payment_status="paid",
                payment_method_masked="Visa **** 4242",
                items=[{"sku": "SKU-STAND-105", "name": "ApexLift Ergonomic Laptop Stand", "qty": 1, "unit_price": 39.0}],
                discount=0.0,
                shipping_fee=0.0,
                shipping_address_masked="742 Evergreen St, Seattle, WA ****98101",
                placed_at=(now - timedelta(days=48)).isoformat(),
            ),
            dict(
                order_id="ORD-5005",
                customer_id="customer",
                status="placed",
                payment_status="paid",
                payment_method_masked="Apple Pay **** 3190",
                items=[
                    {"sku": "SKU-KEY-410", "name": "ApexType K410 Mechanical Keyboard", "qty": 1, "unit_price": 89.5},
                    {"sku": "SKU-CARE-100", "name": "ApexCare+ 2-Year Accidental Digital Plan", "qty": 1, "unit_price": 29.0},
                ],
                discount=10.0,
                shipping_fee=0.0,
                shipping_address_masked="742 Evergreen St, Seattle, WA ****98101",
                placed_at=(now - timedelta(hours=1)).isoformat(),
            ),
            dict(
                order_id="ORD-5006",
                customer_id="customer",
                status="shipped",
                payment_status="paid",
                payment_method_masked="Visa **** 4242",
                items=[{"sku": "SKU-CAM-900", "name": "ApexVision 4K Studio Webcam", "qty": 1, "unit_price": 169.0}],
                discount=0.0,
                shipping_fee=0.0,
                shipping_address_masked="742 Evergreen St, Seattle, WA ****98101",
                placed_at=(now - timedelta(days=1)).isoformat(),
            ),
            dict(
                order_id="ORD-5007",
                customer_id="customer",
                status="delivered",
                payment_status="paid",
                payment_method_masked="Mastercard **** 8819",
                items=[
                    {"sku": "SKU-STAND-105", "name": "ApexLift Ergonomic Laptop Stand", "qty": 2, "unit_price": 39.0},
                    {"sku": "SKU-HUB-220", "name": "ApexDock 11-in-1 USB-C Hub", "qty": 1, "unit_price": 54.0},
                ],
                discount=12.0,
                shipping_fee=0.0,
                shipping_address_masked="742 Evergreen St, Seattle, WA ****98101",
                placed_at=(now - timedelta(days=5)).isoformat(),
            ),
            dict(
                order_id="ORD-6100",
                customer_id="cust-alex",
                status="delivered",
                payment_status="paid",
                payment_method_masked="Visa **** 9104",
                items=[{"sku": "SKU-CAM-900", "name": "ApexVision 4K Studio Webcam", "qty": 1, "unit_price": 169.0}],
                discount=0.0,
                shipping_fee=0.0,
                shipping_address_masked="108 Oak Ave, Austin, TX ****78701",
                placed_at=(now - timedelta(days=6)).isoformat(),
            ),
            dict(
                order_id="ORD-6200",
                customer_id="cust-priya",
                status="processing",
                payment_status="paid",
                payment_method_masked="Amex **** 1008",
                items=[{"sku": "SKU-CAM-900", "name": "ApexVision 4K Studio Webcam", "qty": 2, "unit_price": 169.0}],
                discount=0.0,
                shipping_fee=0.0,
                shipping_address_masked="500 Market St, San Francisco, CA ****94105",
                placed_at=(now - timedelta(hours=6)).isoformat(),
            ),
        ]
        for o_data in base_orders:
            exists = self.db.query_one(
                "SELECT 1 FROM orders WHERE org_id = ? AND order_id = ?",
                (org_id, o_data["order_id"]),
            )
            if not exists:
                self.upsert_order(org_id=org_id, **o_data)

        seed_shipments = [
            dict(
                tracking_number="TRK-998811",
                order_id="ORD-5001",
                carrier="FedEx Express",
                status="in_transit",
                estimated_delivery=(now + timedelta(days=1)).strftime("%Y-%m-%d"),
                last_location="Portland Regional Hub, OR",
                events=[
                    {"time": (now - timedelta(days=2)).strftime("%Y-%m-%d 10:05"), "location": "San Jose Fulfillment", "description": "Order packed & shipping label generated"},
                    {"time": (now - timedelta(days=2)).strftime("%Y-%m-%d 14:20"), "location": "San Jose Hub, CA", "description": "Package picked up by FedEx Express"},
                    {"time": (now - timedelta(days=1)).strftime("%Y-%m-%d 08:45"), "location": "Sacramento Sort Facility, CA", "description": "Cleared regional sortation"},
                    {"time": (now - timedelta(days=1)).strftime("%Y-%m-%d 21:10"), "location": "Portland Regional Hub, OR", "description": "Departed sorting facility en route to Seattle"},
                ],
            ),
            dict(
                tracking_number="TRK-998744",
                order_id="ORD-5002",
                carrier="UPS Ground",
                status="delivered",
                estimated_delivery=(now - timedelta(days=4)).strftime("%Y-%m-%d"),
                delivered_at=(now - timedelta(days=4)).isoformat(),
                last_location="Seattle, WA (Front Porch)",
                events=[
                    {"time": (now - timedelta(days=6)).strftime("%Y-%m-%d 09:00"), "location": "Tacoma Hub, WA", "description": "Origin scan — UPS Ground"},
                    {"time": (now - timedelta(days=5)).strftime("%Y-%m-%d 06:30"), "location": "Seattle Metro Depot, WA", "description": "Arrived at destination facility"},
                    {"time": (now - timedelta(days=4)).strftime("%Y-%m-%d 15:42"), "location": "Seattle, WA", "description": "Delivered — signed / porch drop"},
                ],
            ),
            dict(
                tracking_number="TRK-991002",
                order_id="ORD-5004",
                carrier="UPS Ground",
                status="delivered",
                estimated_delivery=(now - timedelta(days=45)).strftime("%Y-%m-%d"),
                delivered_at=(now - timedelta(days=45)).isoformat(),
                last_location="Seattle, WA",
                events=[
                    {"time": (now - timedelta(days=47)).strftime("%Y-%m-%d 13:10"), "location": "San Jose Fulfillment", "description": "Shipped via UPS Ground"},
                    {"time": (now - timedelta(days=45)).strftime("%Y-%m-%d 11:15"), "location": "Seattle, WA", "description": "Delivered to reception"},
                ],
            ),
            dict(
                tracking_number="TRK-999120",
                order_id="ORD-5006",
                carrier="FedEx Priority Overnight",
                status="out_for_delivery",
                estimated_delivery=now.strftime("%Y-%m-%d"),
                last_location="Seattle Downtown Courier Van #14, WA",
                events=[
                    {"time": (now - timedelta(days=1)).strftime("%Y-%m-%d 16:40"), "location": "San Jose Fulfillment", "description": "Priority Overnight dispatch scan"},
                    {"time": (now - timedelta(days=1)).strftime("%Y-%m-%d 23:15"), "location": "Memphis Air Hub, TN", "description": "Loaded onto overnight cargo flight"},
                    {"time": now.strftime("%Y-%m-%d 06:20"), "location": "Seattle Airport Hub, WA", "description": "Arrived at local sortation depot"},
                    {"time": now.strftime("%Y-%m-%d 08:15"), "location": "Seattle Downtown Courier Van #14, WA", "description": "Out for delivery today"},
                ],
            ),
            dict(
                tracking_number="TRK-998905",
                order_id="ORD-5007",
                carrier="UPS 2nd Day Air",
                status="delivered",
                estimated_delivery=(now - timedelta(days=2)).strftime("%Y-%m-%d"),
                delivered_at=(now - timedelta(days=2)).isoformat(),
                last_location="Seattle, WA (Mailroom Locker #4B)",
                events=[
                    {"time": (now - timedelta(days=4)).strftime("%Y-%m-%d 17:05"), "location": "Oakland Air Hub, CA", "description": "Picked up by UPS 2nd Day Air"},
                    {"time": (now - timedelta(days=3)).strftime("%Y-%m-%d 09:30"), "location": "Seattle Metro Depot, WA", "description": "Arrived at Seattle facility"},
                    {"time": (now - timedelta(days=2)).strftime("%Y-%m-%d 13:50"), "location": "Seattle, WA", "description": "Delivered — Mailroom Locker #4B"},
                ],
            ),
        ]
        for s_data in seed_shipments:
            cur_ship = self.get_shipment(org_id=org_id, tracking_number=s_data["tracking_number"])
            if cur_ship is None or len(cur_ship.events) < len(s_data["events"]):
                self.upsert_shipment(org_id=org_id, **s_data)
