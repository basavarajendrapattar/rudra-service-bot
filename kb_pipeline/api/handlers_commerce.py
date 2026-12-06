"""Modular API handlers for E-Commerce catalog, customers, orders, shipments, cancellations, and returns."""

from __future__ import annotations

from typing import Any
from urllib.parse import unquote

from ..models import AccessDeniedError
from ..orgs import DEFAULT_ECOMMERCE_ORG_ID
from ..security import AuthContext, Permission, Role


def _caller_org(auth: AuthContext) -> str:
    return auth.org_id or auth.attributes.get("org_id", DEFAULT_ECOMMERCE_ORG_ID)


def handle_commerce_get(
    app: Any, auth: AuthContext, path: str, params: dict[str, list[str]]
) -> tuple[int, Any] | None:
    org_id = _caller_org(auth)

    if path == "/api/products":
        app.pipeline._authorize(auth, Permission.QUERY)
        q = params.get("q", [""])[0]
        cat = params.get("category", [""])[0]
        max_p_raw = params.get("max_price", [""])[0]
        max_p = float(max_p_raw) if max_p_raw else None
        in_stock = params.get("in_stock", ["false"])[0].lower() in ("1", "true", "yes")
        items = app.pipeline.commerce.search_products(
            org_id=org_id, query=q, category=cat, max_price=max_p, in_stock_only=in_stock, limit=50
        )
        return 200, {"org_id": org_id, "items": [p.to_dict() for p in items]}

    if path.startswith("/api/products/"):
        app.pipeline._authorize(auth, Permission.QUERY)
        sku = unquote(path[len("/api/products/") :])
        prod = app.pipeline.commerce.get_product(org_id=org_id, sku=sku)
        if prod is None:
            return 404, {"error": f"Unknown SKU {sku!r}"}
        return 200, prod.to_dict()

    if path == "/api/orders":
        app.pipeline._authorize(auth, Permission.QUERY)
        if auth.role == Role.CHATBOT_USER:
            cust_id = auth.user_id
        else:
            cust_id = params.get("customer_id", [""])[0] or None
        status_f = params.get("status", ["all"])[0]
        orders = app.pipeline.commerce.list_orders(
            org_id=org_id, customer_id=cust_id, status=status_f, limit=100
        )
        enriched = []
        for o in orders:
            od = o.to_dict()
            ship = app.pipeline.commerce.get_shipment(org_id=org_id, order_id=o.order_id)
            od["shipment"] = ship.to_dict() if ship else None
            od["returns"] = [
                r.to_dict() for r in app.pipeline.commerce.list_returns(org_id=org_id, order_id=o.order_id)
            ]
            enriched.append(od)
        return 200, {"org_id": org_id, "items": enriched}

    if path.startswith("/api/orders/"):
        app.pipeline._authorize(auth, Permission.QUERY)
        oid = unquote(path[len("/api/orders/") :])
        order = app.pipeline.commerce.get_order(org_id=org_id, order_id=oid, auth=auth)
        if order is None:
            return 404, {"error": f"Order {oid!r} not found"}
        ship = app.pipeline.commerce.get_shipment(org_id=org_id, order_id=order.order_id)
        rets = app.pipeline.commerce.list_returns(org_id=org_id, order_id=order.order_id)
        out = order.to_dict()
        out["shipment"] = ship.to_dict() if ship else None
        out["returns"] = [r.to_dict() for r in rets]
        return 200, out

    if path.startswith("/api/shipments/"):
        app.pipeline._authorize(auth, Permission.QUERY)
        key = unquote(path[len("/api/shipments/") :])
        ship = app.pipeline.commerce.get_shipment(
            org_id=org_id, tracking_number=key
        ) or app.pipeline.commerce.get_shipment(org_id=org_id, order_id=key)
        if ship is None:
            return 404, {"error": f"No shipment found for {key!r}"}
        # Enforce customer isolation via parent order
        app.pipeline.commerce.get_order(org_id=org_id, order_id=ship.order_id, auth=auth)
        return 200, ship.to_dict()

    if path == "/api/returns":
        app.pipeline._authorize(auth, Permission.QUERY)
        cust_id = auth.user_id if auth.role == Role.CHATBOT_USER else (params.get("customer_id", [""])[0] or None)
        rets = app.pipeline.commerce.list_returns(org_id=org_id, customer_id=cust_id)
        return 200, {"org_id": org_id, "items": [r.to_dict() for r in rets]}

    if path == "/api/customers":
        app.pipeline._authorize(auth, Permission.VIEW_CUSTOMERS)
        q = params.get("q", [""])[0]
        profs = app.pipeline.commerce.list_customers(org_id=org_id, query=q, limit=50)
        mask_pii = auth.role == Role.VIEWER
        items = []
        for p in profs:
            orders = app.pipeline.commerce.list_orders(org_id=org_id, customer_id=p.customer_id, limit=20)
            tickets = [
                t for t in app.pipeline.tickets.list_tickets() if t.customer_id == p.customer_id
            ]
            convs = [
                c for c in app.pipeline.sentiment_engine.list_conversations() if c.customer_id == p.customer_id
            ]
            d = p.to_dict(mask_pii=mask_pii)
            d["order_count"] = len(orders)
            d["total_spend"] = round(sum(o.total_amount for o in orders), 2)
            d["ticket_count"] = len(tickets)
            d["conversation_count"] = len(convs)
            items.append(d)
        return 200, {"org_id": org_id, "items": items}

    if path.startswith("/api/customers/"):
        cid = unquote(path[len("/api/customers/") :])
        if auth.role == Role.CHATBOT_USER:
            if cid != auth.user_id:
                raise AccessDeniedError("Customers can only view their own profile")
            mask_pii = False
        else:
            app.pipeline._authorize(auth, Permission.VIEW_CUSTOMERS)
            mask_pii = auth.role == Role.VIEWER
        prof = app.pipeline.commerce.get_customer(org_id=org_id, customer_id=cid)
        if prof is None:
            return 404, {"error": f"Customer {cid!r} not found"}
        orders = app.pipeline.commerce.list_orders(org_id=org_id, customer_id=cid, limit=50)
        rets = app.pipeline.commerce.list_returns(org_id=org_id, customer_id=cid)
        tickets = [
            t.ticket_id for t in app.pipeline.tickets.list_tickets() if t.customer_id == cid
        ]
        convs = [
            app._serialize_conversation(c)
            for c in app.pipeline.sentiment_engine.list_conversations()
            if c.customer_id == cid
        ]
        return 200, {
            "profile": prof.to_dict(mask_pii=mask_pii),
            "orders": [o.to_dict() for o in orders],
            "returns": [r.to_dict() for r in rets],
            "ticket_ids": tickets,
            "conversations": convs[:20],
        }

    return None


def handle_commerce_post(
    app: Any, auth: AuthContext, path: str, body: dict[str, Any]
) -> tuple[int, Any] | None:
    org_id = _caller_org(auth)

    if path == "/api/products":
        app.pipeline._authorize(auth, Permission.CONFIGURE)
        prod = app.pipeline.commerce.upsert_product(
            org_id=org_id,
            sku=str(body["sku"]),
            name=str(body["name"]),
            category=str(body.get("category", "General")),
            price=float(body["price"]),
            currency=str(body.get("currency", "USD")),
            stock_qty=int(body.get("stock_qty", 10)),
            specs=body.get("specs"),
            warranty_days=int(body.get("warranty_days", 365)),
            returnable=bool(body.get("returnable", True)),
            return_window_days=int(body.get("return_window_days", 30)),
            tags=str(body.get("tags", "")),
            description=str(body.get("description", "")),
        )
        return 200, prod.to_dict()

    if path == "/api/customers":
        app.pipeline._authorize(auth, Permission.ACTIVATE)
        prof = app.pipeline.commerce.upsert_customer(
            org_id=org_id,
            customer_id=str(body["customer_id"]),
            name=str(body["name"]),
            email=str(body.get("email", "")),
            phone=str(body.get("phone", "")),
            tier=str(body.get("tier", "standard")),
            locale=str(body.get("locale", "en")),
            notes=str(body.get("notes", "")),
        )
        return 200, prof.to_dict()

    if path == "/api/orders":
        app.pipeline._authorize(auth, Permission.ACTIVATE)
        ord_obj = app.pipeline.commerce.upsert_order(
            org_id=org_id,
            order_id=str(body["order_id"]),
            customer_id=str(body["customer_id"]),
            status=str(body.get("status", "processing")),
            payment_status=str(body.get("payment_status", "paid")),
            items=list(body.get("items", [])),
            shipping_fee=float(body.get("shipping_fee", 0.0)),
            currency=str(body.get("currency", "USD")),
            shipping_address_masked=str(body.get("shipping_address_masked", "")),
        )
        return 201, ord_obj.to_dict()

    if path.startswith("/api/orders/") and path.endswith("/cancel"):
        app.pipeline._authorize(auth, Permission.QUERY)
        oid = unquote(path[len("/api/orders/") : -len("/cancel")])
        res = app.pipeline.commerce.cancel_order(
            auth=auth, order_id=oid, reason=str(body.get("reason", ""))
        )
        app.events.publish("order_updated", {"org_id": org_id, "order_id": oid, **res})
        return 200, res

    if path == "/api/returns":
        app.pipeline._authorize(auth, Permission.QUERY)
        ret = app.pipeline.commerce.request_return_or_refund(
            auth=auth,
            order_id=str(body["order_id"]),
            reason=str(body.get("reason", "")),
            request_type=str(body.get("request_type", "refund")),
        )
        app.events.publish("return_requested", {"org_id": org_id, "return": ret.to_dict()})
        return 201, ret.to_dict()

    return None
