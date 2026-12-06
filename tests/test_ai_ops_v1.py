"""Integration tests for Phase 3b, 4 & 5: /api/v1 modular routes, AI tool calling, handoff/takeover, notes, tickets & AI admin."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from kb_pipeline import (
    KnowledgeBasePipeline,
    PipelineConfig,
    RudraBackendApp,
    SimulatedClock,
    create_http_server,
)


class AIOpsAndV1APITests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.clock = SimulatedClock(datetime(2026, 9, 12, 11, 0, tzinfo=timezone.utc))
        self.cfg = PipelineConfig(
            workspace_dir=Path(self.tmp.name) / "ws",
            maintenance_window_start_utc="00:00",
            maintenance_window_end_utc="00:00",
            require_auth_for_queries=False,
            require_tokens=True,
        )
        self.pipeline = KnowledgeBasePipeline(config=self.cfg, clock=self.clock)
        self.app = RudraBackendApp(self.pipeline, bootstrap_demo_users=True)
        self.srv = create_http_server(self.app, host="127.0.0.1", port=0)
        self.base = f"http://127.0.0.1:{self.srv.server_address[1]}"
        self.t = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.t.start()

    def tearDown(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()
        self.pipeline.close()
        self.tmp.cleanup()

    def _req(self, method: str, path: str, body=None, token=None):
        headers = {"Content-Type": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = Request(f"{self.base}{path}", data=data, headers=headers, method=method)
        try:
            with urlopen(req, timeout=5) as r:
                return r.status, json.loads(r.read().decode("utf-8"))
        except HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))

    def test_v1_commerce_customer_isolation_and_pii_masking(self) -> None:
        _, cust = self._req("POST", "/api/v1/auth/login", {"user_id": "customer", "token": "rudra-user"})
        _, view = self._req("POST", "/api/v1/auth/login", {"user_id": "viewer", "token": "rudra-viewer"})
        _, adm = self._req("POST", "/api/v1/auth/login", {"user_id": "admin", "token": "rudra-admin"})

        # Customer sees own orders (ORD-5001) but forbidden from ORD-6100 & GET /api/v1/customers
        code_o, orders_res = self._req("GET", "/api/v1/orders", token=cust["token"])
        self.assertEqual(code_o, 200)
        oids = {o["order_id"] for o in orders_res["items"]}
        self.assertIn("ORD-5001", oids)
        self.assertNotIn("ORD-6100", oids)

        code_other, _ = self._req("GET", "/api/v1/orders/ORD-6100", token=cust["token"])
        self.assertEqual(code_other, 403)
        code_custs_forb, _ = self._req("GET", "/api/v1/customers", token=cust["token"])
        self.assertEqual(code_custs_forb, 403)

        # Viewer sees masked customer PII; Admin sees unmasked customer profile
        code_v, view_custs = self._req("GET", "/api/v1/customers", token=view["token"])
        self.assertEqual(code_v, 200)
        maya_v = next(c for c in view_custs["items"] if c["customer_id"] == "customer")
        self.assertIn("***", maya_v["email"])

        code_a, adm_detail = self._req("GET", "/api/v1/customers/customer", token=adm["token"])
        self.assertEqual(code_a, 200)
        self.assertEqual(adm_detail["profile"]["email"], "maya.lin@example.com")

    def test_ai_orchestrator_tool_calling_and_telemetry(self) -> None:
        _, cust = self._req("POST", "/api/v1/auth/login", {"user_id": "customer", "token": "rudra-user"})
        _, adm = self._req("POST", "/api/v1/auth/login", {"user_id": "admin", "token": "rudra-admin"})
        ctok, atok = cust["token"], adm["token"]

        # 1. Product recommendation tool
        code_p, res_p = self._req(
            "POST",
            "/api/v1/conversations",
            {"message": "Can you recommend wireless headphones under $150?"},
            token=ctok,
        )
        self.assertEqual(code_p, 200)
        self.assertTrue(any(c["type"] == "product" and c["data"]["sku"] == "SKU-ANC-700" for c in res_p["tool_cards"]))
        self.assertIn("ApexSound ANC-700", res_p["conversation"]["turns"][-1]["text"])

        # 2. Order + Shipment tracking tool + contextual pronoun follow-ups
        code_s, res_s = self._req(
            "POST",
            "/api/v1/conversations",
            {"message": "Where is my order ORD-5001?"},
            token=ctok,
        )
        self.assertEqual(code_s, 200)
        self.assertIn("TRK-998811", res_s["conversation"]["turns"][-1]["text"])
        self.assertTrue(any(c["type"] == "shipment" for c in res_s["tool_cards"]))

        conv_id = res_s["conversation"]["conversation_id"]
        code_f1, res_f1 = self._req(
            "POST",
            "/api/v1/conversations",
            {"conversation_id": conv_id, "message": "When will it arrive?"},
            token=ctok,
        )
        self.assertEqual(code_f1, 200)
        self.assertIn("TRK-998811", res_f1["conversation"]["turns"][-1]["text"])

        code_f2, res_f2 = self._req(
            "POST",
            "/api/v1/conversations",
            {"conversation_id": conv_id, "message": "Can I cancel it?"},
            token=ctok,
        )
        self.assertEqual(code_f2, 200)
        self.assertIn("shipped", res_f2["conversation"]["turns"][-1]["text"].lower())

        # 3. Cross-customer order inquiry via AI tool blocked cleanly
        code_x, res_x = self._req(
            "POST",
            "/api/v1/conversations",
            {"message": "Check order status for ORD-6100"},
            token=ctok,
        )
        self.assertEqual(code_x, 200)
        self.assertIn("only view or modify orders", res_x["conversation"]["turns"][-1]["text"])

        # 4. Feedback & AI Telemetry + Prompt Versioning
        conv_id = res_s["conversation"]["conversation_id"]
        code_fb, _ = self._req(
            "POST",
            "/api/v1/ai/feedback",
            {"conversation_id": conv_id, "rating": 5, "comment": "Super accurate tracking info"},
            token=ctok,
        )
        self.assertEqual(code_fb, 200)

        code_tel, tel = self._req("GET", "/api/v1/ai/telemetry", token=atok)
        self.assertEqual(code_tel, 200)
        self.assertGreaterEqual(tel["turns_total"], 3)
        self.assertEqual(tel["avg_feedback_rating"], 5.0)
        self.assertIn("lookup_order_and_shipment", tel["tool_usage"])

        code_pr, saved_p = self._req(
            "POST",
            "/api/v1/ai/prompts",
            {
                "name": "ApexShop Holiday Support v2",
                "system_prompt": "Always cite order IDs accurately and prioritize fast return checks.",
                "tone": "empathetic_formal",
                "top_k": 5,
            },
            token=atok,
        )
        self.assertEqual(code_pr, 201)
        self.assertEqual(saved_p["version"], 2)

    def test_handoff_ai_takeover_internal_notes_and_ticket_crud(self) -> None:
        _, cust = self._req("POST", "/api/v1/auth/login", {"user_id": "customer", "token": "rudra-user"})
        _, op = self._req("POST", "/api/v1/auth/login", {"user_id": "operator", "token": "rudra-ops"})
        ctok, otok = cust["token"], op["token"]

        # Customer initiates chat
        _, res = self._req(
            "POST",
            "/api/v1/conversations",
            {"message": "Check status of my order ORD-5001"},
            token=ctok,
        )
        cid = res["conversation"]["conversation_id"]

        # Operator takes over AI & adds internal note
        code_to, to_conv = self._req(
            "POST", f"/api/v1/conversations/{cid}/takeover", {"reason": "VIP check"}, token=otok
        )
        self.assertEqual(code_to, 200)
        self.assertTrue(to_conv["ai_paused"])

        code_note, note_conv = self._req(
            "POST",
            f"/api/v1/conversations/{cid}/notes",
            {"note": "VIP Maya email maya@example.com — expedite courier"},
            token=otok,
        )
        self.assertEqual(code_note, 200)
        self.assertEqual(len(note_conv["internal_notes"]), 1)
        self.assertIn("[REDACTED_EMAIL]", note_conv["internal_notes"][0]["text"])

        # Customer must NOT see internal notes, and follow-up message must NOT trigger AI auto-reply while paused
        code_cview, cust_conv = self._req("GET", f"/api/v1/conversations/{cid}", token=ctok)
        self.assertEqual(code_cview, 200)
        self.assertEqual(cust_conv["internal_notes"], [])

        _, paused_msg = self._req(
            "POST",
            "/api/v1/conversations",
            {"conversation_id": cid, "message": "Are you still there?"},
            token=ctok,
        )
        self.assertTrue(paused_msg.get("ai_paused"))
        self.assertEqual(paused_msg["conversation"]["turns"][-1]["sender"], "customer")

        # Resume AI & resolve
        code_res, _ = self._req("POST", f"/api/v1/conversations/{cid}/resume-ai", {}, token=otok)
        self.assertEqual(code_res, 200)
        code_st, st_conv = self._req(
            "POST", f"/api/v1/conversations/{cid}/status", {"status": "resolved"}, token=otok
        )
        self.assertEqual(code_st, 200)
        self.assertEqual(st_conv["status"], "resolved")

        # Direct ticket creation & PATCH update
        code_tk, tk_res = self._req(
            "POST",
            "/api/v1/tickets",
            {"issue": "Carrier left package outside gate for ORD-5001", "order_id": "ORD-5001", "contact_email": "maya@example.com"},
            token=ctok,
        )
        self.assertEqual(code_tk, 201)
        tid = tk_res["tickets"][0]["ticket_id"]

        code_up, up_tk = self._req(
            "PATCH",
            f"/api/v1/tickets/{tid}",
            {"priority": "P1", "status": "assigned", "assigned_agent_id": "operator", "issue_category": "delivery_exception"},
            token=otok,
        )
        self.assertEqual(code_up, 200)
        self.assertEqual(up_tk["priority"], "P1")
        self.assertEqual(up_tk["status"], "assigned")
        self.assertEqual(up_tk["issue_category"], "delivery_exception")

    def test_modular_frontend_es_assets_and_cross_org_isolation(self) -> None:
        # 1. Modular ES assets served cleanly with security headers & path-traversal blocked
        for path in ("/app.js", "/js/api.js", "/js/customer_portal.js", "/js/org_dashboard.js", "/js/ai_admin.js"):
            with urlopen(f"{self.base}{path}", timeout=5) as r:
                self.assertEqual(r.status, 200)
                self.assertEqual(r.headers.get("X-Frame-Options"), "DENY")
                self.assertEqual(r.headers.get("X-Content-Type-Options"), "nosniff")
                self.assertIn("javascript", (r.headers.get("Content-Type") or "").lower())

        try:
            with urlopen(f"{self.base}/js/../server.py", timeout=5) as r:
                self.fail(f"Expected 403 on traversal, got {r.status}")
        except HTTPError as exc:
            self.assertEqual(exc.code, 403)

        # 2. Cross-tenant conversation isolation across org-store vs org-nullclass
        _, store_cust = self._req("POST", "/api/v1/auth/login", {"user_id": "customer", "token": "rudra-user", "org_id": "org-store"})
        _, nc_adm = self._req("POST", "/api/v1/auth/login", {"user_id": "admin", "token": "rudra-admin", "org_id": "org-nullclass"})
        _, s_res = self._req("POST", "/api/v1/conversations", {"message": "Where is my order ORD-5001?"}, token=store_cust["token"])
        cid = s_res["conversation"]["conversation_id"]

        code_list, nc_list = self._req("GET", "/api/v1/conversations", token=nc_adm["token"])
        self.assertEqual(code_list, 200)
        self.assertFalse(any(c["conversation_id"] == cid for c in nc_list["items"]))

        code_get, _ = self._req("GET", f"/api/v1/conversations/{cid}", token=nc_adm["token"])
        self.assertEqual(code_get, 403)

        # 3. Customer portal exposes 10 askable starter questions and invoice timeline controls
        with urlopen(f"{self.base}/js/customer_portal.js", timeout=5) as r:
            cp_js = r.read().decode("utf-8")
            self.assertIn("10 Askable Questions", cp_js)
            self.assertIn("Invoice &amp; Timeline", cp_js)
            self.assertIn("Check status of ORD-5005, ORD-5006, and ORD-5007", cp_js)

    def test_multi_task_queries_billing_escalation_and_return_eligibility(self) -> None:
        _, cust = self._req("POST", "/api/v1/auth/login", {"user_id": "customer", "token": "rudra-user"})
        _, adm = self._req("POST", "/api/v1/auth/login", {"user_id": "admin", "token": "rudra-admin"})
        ctok, atok = cust["token"], adm["token"]

        # 1. Compound multi-task: Order tracking + SKU warranty lookup in one turn
        code_mt, res_mt = self._req(
            "POST",
            "/api/v1/conversations",
            {"message": "Track ORD-5001 and check the warranty for SKU-ANC-700"},
            token=ctok,
        )
        self.assertEqual(code_mt, 200)
        txt_mt = res_mt["conversation"]["turns"][-1]["text"]
        self.assertIn("ORD-5001", txt_mt)
        self.assertIn("SKU-ANC-700", txt_mt)
        card_types = {c["type"] for c in res_mt["tool_cards"]}
        self.assertTrue({"order", "shipment", "product"}.issubset(card_types))

        # 2. Multi-order status check in one query
        code_mo, res_mo = self._req(
            "POST",
            "/api/v1/conversations",
            {"message": "Check status of ORD-5005, ORD-5006, and ORD-5007"},
            token=ctok,
        )
        self.assertEqual(code_mo, 200)
        txt_mo = res_mo["conversation"]["turns"][-1]["text"]
        for oid in ("ORD-5005", "ORD-5006", "ORD-5007"):
            self.assertIn(oid, txt_mo)

        # 3. Duplicate charge / billing check escalates cleanly with order verification
        code_pay, res_pay = self._req(
            "POST",
            "/api/v1/conversations",
            {"message": "I noticed a duplicate charge on ORD-5003"},
            token=ctok,
        )
        self.assertEqual(code_pay, 200)
        self.assertTrue(res_pay["conversation"].get("escalated"))
        self.assertIn("ORD-5003", res_pay["conversation"]["turns"][-1]["text"])
        self.assertIn("Billing Specialist", res_pay["conversation"]["turns"][-1]["text"])

        # 4. Return eligibility question checks 30-day rule without modifying ORD-5004 status
        code_el, res_el = self._req(
            "POST",
            "/api/v1/conversations",
            {"message": "Can I return ORD-5004 which was delivered over 30 days ago?"},
            token=ctok,
        )
        self.assertEqual(code_el, 200)
        self.assertIn("30-day return window", res_el["conversation"]["turns"][-1]["text"])

        # 5. Telemetry captured multi-tool calls
        code_t, tel = self._req("GET", "/api/v1/ai/telemetry", token=atok)
        self.assertEqual(code_t, 200)
        self.assertIn("check_payment_and_escalate", tel["tool_usage"])
        self.assertIn("check_return_eligibility", tel["tool_usage"])


if __name__ == "__main__":
    unittest.main()
