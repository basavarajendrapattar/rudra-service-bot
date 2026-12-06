"""Modular API handlers for conversation handoff/takeover/notes, tickets, org management, and AI platform admin."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any
from urllib.parse import unquote

from ..orgs import DEFAULT_ECOMMERCE_ORG_ID
from ..security import AuthContext, Permission, Role
from ..tickets import ConversationTurn, TicketPriority, TicketStatus


def _caller_org(auth: AuthContext) -> str:
    return auth.org_id or auth.attributes.get("org_id", DEFAULT_ECOMMERCE_ORG_ID)


def handle_ops_get(
    app: Any, auth: AuthContext, path: str, params: dict[str, list[str]]
) -> tuple[int, Any] | None:
    org_id = _caller_org(auth)

    if path == "/api/ai/prompts":
        app.pipeline._authorize(auth, Permission.MANAGE_AI)
        return 200, {
            "org_id": org_id,
            "active": app.pipeline.ai.get_active_prompt(org_id).to_dict(),
            "versions": [p.to_dict() for p in app.pipeline.ai.list_prompts(org_id)],
        }

    if path == "/api/ai/telemetry":
        app.pipeline._authorize(auth, Permission.VIEW_METRICS)
        limit = max(1, min(200, int(params.get("limit", ["40"])[0])))
        return 200, app.pipeline.ai.get_telemetry_summary(org_id, limit=limit)

    return None


def handle_ops_post(
    app: Any, auth: AuthContext, path: str, body: dict[str, Any]
) -> tuple[int, Any] | None:
    org_id = _caller_org(auth)

    # Conversation assignment, AI takeover, resume AI, internal notes, status lifecycle
    if path.startswith("/api/conversations/") and path.endswith("/assign"):
        cid = unquote(path[len("/api/conversations/") : -len("/assign")])
        ops = app.pipeline.assign_conversation(auth, cid, str(body["agent_id"]))
        conv = app.pipeline.sentiment_engine.get_conversation(cid)
        payload = app._serialize_conversation(conv, include_sources=True) if conv else {"conversation_id": cid, "ops": ops}
        app.events.publish("conversation_updated", {**payload, "org_id": org_id})
        return 200, payload

    if path.startswith("/api/conversations/") and path.endswith("/takeover"):
        cid = unquote(path[len("/api/conversations/") : -len("/takeover")])
        app.pipeline.takeover_conversation(auth, cid, reason=str(body.get("reason", "")))
        conv = app.pipeline.sentiment_engine.get_conversation(cid)
        payload = app._serialize_conversation(conv, include_sources=True)
        app.events.publish("conversation_updated", {**payload, "org_id": org_id})
        return 200, payload

    if path.startswith("/api/conversations/") and path.endswith("/resume-ai"):
        cid = unquote(path[len("/api/conversations/") : -len("/resume-ai")])
        app.pipeline.resume_ai_conversation(auth, cid)
        conv = app.pipeline.sentiment_engine.get_conversation(cid)
        payload = app._serialize_conversation(conv, include_sources=True)
        app.events.publish("conversation_updated", {**payload, "org_id": org_id})
        return 200, payload

    if path.startswith("/api/conversations/") and path.endswith("/notes"):
        cid = unquote(path[len("/api/conversations/") : -len("/notes")])
        app.pipeline.add_internal_note(auth, cid, str(body["note"]))
        conv = app.pipeline.sentiment_engine.get_conversation(cid)
        payload = app._serialize_conversation(conv, include_sources=True)
        app.events.publish("conversation_updated", {**payload, "org_id": org_id})
        return 200, payload

    if path.startswith("/api/conversations/") and path.endswith("/status"):
        cid = unquote(path[len("/api/conversations/") : -len("/status")])
        app.pipeline.update_conversation_status(auth, cid, str(body["status"]))
        conv = app.pipeline.sentiment_engine.get_conversation(cid)
        payload = app._serialize_conversation(conv, include_sources=True)
        app.events.publish("conversation_updated", {**payload, "org_id": org_id})
        return 200, payload

    # Direct Ticket Creation (from Customer UI or Org Desk)
    if path == "/api/tickets":
        app.pipeline._authorize(auth, Permission.QUERY)
        cid = (
            auth.user_id
            if auth.role == Role.CHATBOT_USER
            else str(body.get("customer_id") or auth.user_id)
        )
        issue = str(body.get("issue") or body.get("subject") or "").strip()
        if not issue:
            raise ValueError("issue is required")
        order_ref = str(body.get("order_id", "")).strip()
        full_text = f"{issue}" + (f" (Order: {order_ref})" if order_ref else "")
        res = app.pipeline.convert_conversation_to_tickets(
            turns=[ConversationTurn("customer", full_text)],
            customer_id=cid,
            customer_name=body.get("customer_name"),
            contact_email=body.get("contact_email"),
            auth=auth,
        )
        tickets_out = [asdict(t) for t in res.tickets]
        for t_dict in tickets_out:
            app.events.publish("ticket_updated", {**t_dict, "org_id": org_id})
        return 201, {
            "tickets": tickets_out,
            "clarification_required": res.clarification_required,
            "missing_mandatory_fields": res.missing_mandatory_fields,
            "clarification_message": res.clarification_message,
        }

    # AI Prompt Config Versioning & Telemetry Feedback
    if path == "/api/ai/prompts":
        app.pipeline._authorize(auth, Permission.MANAGE_AI)
        saved = app.pipeline.ai.save_prompt_version(
            org_id=org_id,
            actor=auth.user_id,
            system_prompt=str(body["system_prompt"]),
            name=str(body.get("name", "Support Prompt")),
            tone=str(body.get("tone", "helpful_concise")),
            temperature=float(body.get("temperature", 0.15)),
            top_k=int(body.get("top_k", 3)),
            min_confidence=float(body.get("min_confidence", 0.35)),
            use_semantic=bool(body.get("use_semantic", True)),
            allow_tool_calls=bool(body.get("allow_tool_calls", True)),
        )
        return 201, saved.to_dict()

    if path == "/api/ai/feedback":
        app.pipeline._authorize(auth, Permission.QUERY)
        rating = int(body["rating"])
        if not 1 <= rating <= 5:
            raise ValueError("rating must be between 1 and 5")
        app.pipeline.ai.record_feedback(
            org_id=org_id,
            conversation_id=str(body.get("conversation_id", "")),
            rating=rating,
            comment=str(body.get("comment", "")),
        )
        return 200, {"status": "recorded"}

    return None


def handle_ops_patch(
    app: Any, auth: AuthContext, path: str, body: dict[str, Any]
) -> tuple[int, Any] | None:
    org_id = _caller_org(auth)

    if path.startswith("/api/tickets/"):
        app.pipeline._authorize(auth, Permission.MANAGE_TICKETS)
        tid = unquote(path[len("/api/tickets/") :])
        raw_st = body.get("status")
        st_obj = (
            TicketStatus("assigned" if str(raw_st).lower() == "in_progress" else str(raw_st).lower())
            if raw_st
            else None
        )
        updated = app.pipeline.tickets.update_ticket(
            tid,
            status=st_obj,
            priority=TicketPriority(body["priority"]) if "priority" in body else None,
            assigned_agent_id=body.get("assigned_agent_id"),
            issue_category=body.get("issue_category"),
            sla_allowed_minutes=body.get("sla_allowed_minutes"),
        )
        t_dict = asdict(updated)
        app.events.publish("ticket_updated", {**t_dict, "org_id": org_id})
        return 200, t_dict

    if path.startswith("/api/orgs/"):
        app.pipeline._authorize(auth, Permission.MANAGE_ORGS)
        target_org = unquote(path[len("/api/orgs/") :])
        app.pipeline.orgs.assert_tenant_scope(org_id, target_org)
        updated_org = app.pipeline.orgs.update_organization(
            target_org,
            name=body.get("name"),
            status=body.get("status"),
            settings_updates=body.get("settings"),
            branding_updates=body.get("branding"),
        )
        return 200, updated_org.to_dict()

    return None
