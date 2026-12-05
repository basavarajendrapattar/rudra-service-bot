"""Integration tests for Rudra HTTP REST API, SSE streaming, auth/RBAC, and static UI serving."""

from __future__ import annotations

import base64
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


class RudraServerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.workspace = Path(self.tmp.name) / "srv_ws"
        self.clock = SimulatedClock(datetime(2026, 8, 1, 10, 0, tzinfo=timezone.utc))
        self.config = PipelineConfig(
            workspace_dir=self.workspace,
            maintenance_window_start_utc="00:00",
            maintenance_window_end_utc="00:00",
            require_auth_for_queries=True,
            require_tokens=True,
        )
        self.config.source_dir.mkdir(parents=True, exist_ok=True)
        (self.config.source_dir / "refunds.md").write_text(
            "Refunds for SKU-PRO-900 are processed within 30 days of purchase.",
            encoding="utf-8",
        )
        self.pipeline = KnowledgeBasePipeline(config=self.config, clock=self.clock)
        self.app = RudraBackendApp(self.pipeline, bootstrap_demo_users=True)
        self.server = create_http_server(self.app, host="127.0.0.1", port=0)
        self.port = self.server.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.tmp.cleanup()

    def _req(self, method: str, path: str, body=None, token: str | None = None):
        headers = {}
        data = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        if token:
            headers["Authorization"] = f"Bearer {token}"
        req = Request(f"{self.base}{path}", data=data, headers=headers, method=method)
        try:
            with urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def test_static_frontend_and_auth_rbac(self) -> None:
        # Static UI assets served cleanly
        for path in ("/", "/styles.css", "/app.js"):
            with urlopen(f"{self.base}{path}", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                body = resp.read().decode("utf-8")
                if path == "/":
                    self.assertIn("Rudra", body)
                    self.assertIn("Ask Rudra", body)
                    self.assertIn("New Chat", body)
                    self.assertIn("theme-toggle-btn", body)
                elif path == "/styles.css":
                    self.assertIn('[data-theme="dark"]', body)
                elif path == "/app.js":
                    self.assertIn("toggleTheme", body)

        # Strict mode (require_tokens=True): demo quick-start disabled
        code_mode, mode_data = self._req("GET", "/api/auth/mode")
        self.assertEqual(code_mode, 200)
        self.assertFalse(mode_data["demo_available"])
        code_demo, _ = self._req("POST", "/api/auth/demo", {"user_id": "admin"})
        self.assertEqual(code_demo, 403)

        # Unauthenticated API call returns 401
        code, _ = self._req("GET", "/api/overview")
        self.assertEqual(code, 401)

        # Bad login returns 401
        code_bad, _ = self._req("POST", "/api/auth/login", {"user_id": "admin", "token": "wrong"})
        self.assertEqual(code_bad, 401)

        # Valid logins
        code_adm, adm_auth = self._req("POST", "/api/auth/login", {"user_id": "admin", "token": "rudra-admin"})
        self.assertEqual(code_adm, 200)
        code_cust, cust_auth = self._req("POST", "/api/auth/login", {"user_id": "customer", "token": "rudra-user"})
        self.assertEqual(code_cust, 200)

        # Customer cannot access admin/operator endpoints (403)
        code_forb, _ = self._req("GET", "/api/audit", token=cust_auth["token"])
        self.assertEqual(code_forb, 403)
        code_forb_up, _ = self._req(
            "POST",
            "/api/kb/upload",
            {"filename": "hack.md", "content": "hello world test"},
            token=cust_auth["token"],
        )
        self.assertEqual(code_forb_up, 403)

        # Admin can list overview & KB
        code_ov, ov = self._req("GET", "/api/overview", token=adm_auth["token"])
        self.assertEqual(code_ov, 200)
        self.assertEqual(ov["bot_profile"]["bot_name"], "Rudra")

    def test_live_sse_streaming_conversations_kb_analytics_and_config(self) -> None:
        _, adm_auth = self._req("POST", "/api/auth/login", {"user_id": "admin", "token": "rudra-admin"})
        tok = adm_auth["token"]

        # 1. Index initial KB doc
        code_up, up_res = self._req("POST", "/api/kb/update", {}, token=tok)
        self.assertEqual(code_up, 200)
        self.assertEqual(up_res["status"], "activated")

        # 2. Open SSE stream and capture events emitted during a customer message
        captured_events: list[str] = []
        sse_ready = threading.Event()

        def _read_sse():
            with urlopen(f"{self.base}/api/events?token={tok}", timeout=5) as resp:
                while len(captured_events) < 4:
                    line = resp.readline().decode("utf-8")
                    if line.startswith("event: "):
                        ev_name = line[len("event: ") :].strip()
                        captured_events.append(ev_name)
                        if ev_name == "connected":
                            sse_ready.set()

        t_sse = threading.Thread(target=_read_sse, daemon=True)
        t_sse.start()
        self.assertTrue(sse_ready.wait(timeout=3))

        # 3. Send live customer message
        code_msg, msg_res = self._req(
            "POST",
            "/api/conversations",
            {
                "customer_id": "cust-live-1",
                "message": "What is the refund window for SKU-PRO-900?",
            },
            token=tok,
        )
        self.assertEqual(code_msg, 200)
        cid = msg_res["conversation"]["conversation_id"]
        self.assertIn("30 days", msg_res["conversation"]["turns"][-1]["text"])

        t_sse.join(timeout=3)
        self.assertIn("connected", captured_events)
        self.assertIn("ai_typing", captured_events)
        self.assertIn("ai_stream_chunk", captured_events)

        # 4. Human agent reply, CSAT, escalate (with ticket), and resolve
        code_ag, ag_res = self._req(
            "POST",
            f"/api/conversations/{cid}/agent-reply",
            {"message": "I have confirmed your 30-day eligibility."},
            token=tok,
        )
        self.assertEqual(code_ag, 200)
        self.assertEqual(ag_res["turns"][-1]["sender"], "agent")

        code_csat, csat_res = self._req(
            "POST", f"/api/conversations/{cid}/csat", {"score": 5}, token=tok
        )
        self.assertEqual(code_csat, 200)
        self.assertEqual(csat_res["csat_score"], 5)

        code_res, res_conv = self._req(
            "POST", f"/api/conversations/{cid}/resolve", {}, token=tok
        )
        self.assertEqual(code_res, 200)
        self.assertTrue(res_conv["resolved"])

        # 5. Start a second conversation and escalate with ticket creation
        _, msg2 = self._req(
            "POST",
            "/api/conversations",
            {"customer_id": "cust-live-2", "message": "Order ORD-800 is broken!"},
            token=tok,
        )
        cid2 = msg2["conversation"]["conversation_id"]
        code_esc, esc_res = self._req(
            "POST",
            f"/api/conversations/{cid2}/escalate",
            {"reason": "Hardware escalation", "contact_email": "c2@example.com"},
            token=tok,
        )
        self.assertEqual(code_esc, 200)
        self.assertTrue(esc_res["escalated"])
        self.assertIsNotNone(esc_res["ticket_id"])

        # 6. Verify real Overview & Analytics metrics
        _, ov = self._req("GET", "/api/overview", token=tok)
        self.assertEqual(ov["kpis"]["total_conversations"], 2)
        self.assertEqual(ov["kpis"]["resolved_conversations"], 1)
        self.assertEqual(ov["kpis"]["escalated_conversations"], 1)
        self.assertEqual(ov["kpis"]["csat_score"], 5.0)
        self.assertEqual(ov["kpis"]["ai_resolution_rate"], 1.0)

        _, an = self._req("GET", "/api/analytics", token=tok)
        self.assertEqual(an["total_conversations"], 2)
        self.assertEqual(an["csat_score"], 5.0)

        # 7. Upload & delete KB doc via API
        code_new, new_doc = self._req(
            "POST",
            "/api/kb/upload",
            {
                "filename": "warranty.md",
                "content": "All SKU-PRO-900 devices carry a 2-year hardware warranty.",
            },
            token=tok,
        )
        self.assertEqual(code_new, 200)
        self.assertEqual(new_doc["update_outcome"]["status"], "activated")

        code_del, _ = self._req("DELETE", "/api/kb/documents/warranty.md", token=tok)
        self.assertEqual(code_del, 200)

        # 8. Update configuration via PATCH /api/config
        code_cfg, _ = self._req(
            "PATCH",
            "/api/config",
            {
                "bot_profile": {"bot_name": "Rudra"},
                "pipeline_config": {"confidence_escalation_threshold": 0.4},
            },
            token=tok,
        )
        self.assertEqual(code_cfg, 200)
        _, cfg_get = self._req("GET", "/api/config", token=tok)
        self.assertEqual(cfg_get["pipeline_config"]["confidence_escalation_threshold"], 0.4)

    def test_beginner_demo_quick_start_when_require_tokens_false(self) -> None:
        ws2 = Path(self.tmp.name) / "demo_ws"
        cfg2 = PipelineConfig(workspace_dir=ws2, require_tokens=False)
        pipe2 = KnowledgeBasePipeline(config=cfg2, clock=self.clock)
        app2 = RudraBackendApp(pipe2, bootstrap_demo_users=True)
        srv2 = create_http_server(app2, host="127.0.0.1", port=0)
        port2 = srv2.server_address[1]
        th2 = threading.Thread(target=srv2.serve_forever, daemon=True)
        th2.start()
        try:
            with urlopen(f"http://127.0.0.1:{port2}/api/auth/mode", timeout=5) as r:
                self.assertTrue(json.loads(r.read().decode())["demo_available"])
            req = Request(
                f"http://127.0.0.1:{port2}/api/auth/demo",
                data=json.dumps({"user_id": "admin"}).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req, timeout=5) as r:
                demo = json.loads(r.read().decode())
                self.assertEqual(demo["user_id"], "admin")
                self.assertTrue(demo["token"])
        finally:
            srv2.shutdown()
            srv2.server_close()
            th2.join(timeout=2)

    def test_customer_isolation_and_per_role_restrictions(self) -> None:
        _, adm = self._req("POST", "/api/auth/login", {"user_id": "admin", "token": "rudra-admin"})
        _, cust = self._req("POST", "/api/auth/login", {"user_id": "customer", "token": "rudra-user"})
        _, ops = self._req("POST", "/api/auth/login", {"user_id": "operator", "token": "rudra-ops"})
        _, ed = self._req("POST", "/api/auth/login", {"user_id": "editor", "token": "rudra-editor"})
        _, vw = self._req("POST", "/api/auth/login", {"user_id": "viewer", "token": "rudra-viewer"})

        # Admin creates a conversation for another customer
        _, adm_conv = self._req(
            "POST",
            "/api/conversations",
            {"customer_id": "other-vip", "message": "VIP secret order ORD-999"},
            token=adm["token"],
        )
        other_cid = adm_conv["conversation"]["conversation_id"]

        # Customer creates their own conversation
        _, cust_conv = self._req(
            "POST",
            "/api/conversations",
            {"customer_id": "spoofed-vip", "message": "My refund question"},
            token=cust["token"],
        )
        # Backend enforces customer's own user_id ("customer"), preventing impersonation
        self.assertEqual(cust_conv["conversation"]["customer_id"], "customer")
        my_cid = cust_conv["conversation"]["conversation_id"]

        # Customer listing sees ONLY their own conversation, NOT other-vip
        code_list, cust_list = self._req("GET", "/api/conversations", token=cust["token"])
        self.assertEqual(code_list, 200)
        self.assertEqual([c["conversation_id"] for c in cust_list["items"]], [my_cid])

        # Customer cannot fetch other-vip conversation or admin/ops/analytics/kb endpoints
        self.assertEqual(self._req("GET", f"/api/conversations/{other_cid}", token=cust["token"])[0], 403)
        self.assertEqual(self._req("GET", "/api/overview", token=cust["token"])[0], 403)
        self.assertEqual(self._req("GET", "/api/analytics", token=cust["token"])[0], 403)
        self.assertEqual(self._req("GET", "/api/kb/documents", token=cust["token"])[0], 403)
        self.assertEqual(self._req("GET", "/api/config", token=cust["token"])[0], 403)

        # Viewer can read overview/analytics but cannot reply as agent or modify config
        self.assertEqual(self._req("GET", "/api/overview", token=vw["token"])[0], 200)
        self.assertEqual(
            self._req("POST", f"/api/conversations/{other_cid}/agent-reply", {"message": "hi"}, token=vw["token"])[0],
            403,
        )

        # Editor can upload KB docs but cannot activate/delete or update bot config
        self.assertEqual(
            self._req("POST", "/api/kb/upload", {"filename": "ed.md", "content": "Editor doc content test"}, token=ed["token"])[0],
            200,
        )
        self.assertEqual(self._req("DELETE", "/api/kb/documents/ed.md", token=ed["token"])[0], 403)
        self.assertEqual(self._req("PATCH", "/api/config", {"bot_profile": {"bot_name": "X"}}, token=ed["token"])[0], 403)

        # Operator can reply as agent and manage KB, but cannot change admin config
        self.assertEqual(
            self._req("POST", f"/api/conversations/{other_cid}/agent-reply", {"message": "Operator here"}, token=ops["token"])[0],
            200,
        )
        self.assertEqual(self._req("PATCH", "/api/config", {"bot_profile": {"bot_name": "X"}}, token=ops["token"])[0], 403)

    def test_exports_and_security_headers(self) -> None:
        _, adm = self._req("POST", "/api/auth/login", {"user_id": "admin", "token": "rudra-admin"})
        _, cust = self._req("POST", "/api/auth/login", {"user_id": "customer", "token": "rudra-user"})
        tok = adm["token"]

        _, c_res = self._req(
            "POST",
            "/api/conversations",
            {"customer_id": "exp-cust", "message": "Hello, check ORD-101 refund"},
            token=tok,
        )
        cid = c_res["conversation"]["conversation_id"]

        # Verify Markdown transcript export + security headers
        req_md = Request(
            f"{self.base}/api/conversations/{cid}/export?format=md",
            headers={"Authorization": f"Bearer {tok}"},
        )
        with urlopen(req_md, timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            self.assertEqual(resp.headers.get("X-Content-Type-Options"), "nosniff")
            self.assertEqual(resp.headers.get("X-Frame-Options"), "DENY")
            md_body = resp.read().decode("utf-8")
            self.assertIn(f"# Conversation {cid}", md_body)
            self.assertIn("ORD-101", md_body)

        # Verify CSV analytics export
        req_csv = Request(
            f"{self.base}/api/analytics/export?format=csv",
            headers={"Authorization": f"Bearer {tok}"},
        )
        with urlopen(req_csv, timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            csv_body = resp.read().decode("utf-8")
            self.assertIn("total_conversations,1", csv_body)

        # Customer cannot export another customer's transcript
        req_forb = Request(
            f"{self.base}/api/conversations/{cid}/export?format=md",
            headers={"Authorization": f"Bearer {cust['token']}"},
        )
        with self.assertRaises(HTTPError) as ctx:
            urlopen(req_forb, timeout=5)
        self.assertEqual(ctx.exception.code, 403)

    def test_attachment_reply_and_duplicate_charge_escalation(self) -> None:
        import zlib
        from kb_pipeline import AccessLevel, AuthContext, RAGDocType, RAGDocument, RAGDocumentMetadata, Role

        adm_ctx = AuthContext("admin", Role.ADMIN, "rudra-admin")
        self.pipeline.add_rag_document(
            adm_ctx,
            RAGDocument(
                doc_id="err502.md",
                title="ERR_502 Guide",
                content="Error code ERR_502 on SKU-PRO-900 requires restarting the gateway module.",
                metadata=RAGDocumentMetadata(
                    doc_type=RAGDocType.TROUBLESHOOTING,
                    doc_version="1.0",
                    product="SKU-PRO-900",
                    region="GLOBAL",
                    access_level=AccessLevel.PUBLIC,
                    effective_date="2026-01-01",
                ),
            ),
        )
        _, adm = self._req("POST", "/api/auth/login", {"user_id": "admin", "token": "rudra-admin"})
        _, cust = self._req("POST", "/api/auth/login", {"user_id": "customer", "token": "rudra-user"})
        self._req(
            "POST",
            "/api/kb/upload",
            {
                "filename": "err502.md",
                "content": "Error code ERR_502 on SKU-PRO-900 requires restarting the gateway module.",
            },
            token=adm["token"],
        )
        tok = cust["token"]

        # 1. Duplicate charge triggers escalation AND clearly informs customer in chat bubble (even in RAG mode)
        code_dup, dup_res = self._req(
            "POST",
            "/api/conversations",
            {"message": "I think my card was charged twice for order ORD-200."},
            token=tok,
        )
        self.assertEqual(code_dup, 200)
        self.assertTrue(dup_res["outcome"]["escalated"])
        self.assertTrue(dup_res["conversation"]["escalated"])
        bot_reply = dup_res["conversation"]["turns"][-1]["text"]
        self.assertIn("escalat", bot_reply.lower())

        # 2. Unsafe attachment rejection is stored in the chat turn (not replaced by KB fallback)
        cid = dup_res["conversation"]["conversation_id"]
        bad_b64 = base64.b64encode(b"<script>alert('xss')</script>").decode("ascii")
        code_att, att_res = self._req(
            "POST",
            f"/api/conversations/{cid}/attachment",
            {
                "filename": "unsafe_script_fake.png",
                "kind": "invoice",
                "content_base64": bad_b64,
                "message": "Please check unsafe_script_fake.png",
            },
            token=tok,
        )
        self.assertEqual(code_att, 200)
        self.assertEqual(att_res["multimodal"]["status"], "rejected")
        att_bot_reply = att_res["conversation"]["turns"][-1]["text"]
        self.assertIn("rejected as unsafe", att_bot_reply)
        self.assertNotIn("ERR_502", att_bot_reply)

        # 3. Valid PDF attachment extracts text and answers from KB in chat turn
        stream = zlib.compress(b"BT /F1 12 Tf 50 750 Td (Product: SKU-PRO-900 Error Code: ERR_502) Tj ET")
        pdf_bytes = (
            b"%PDF-1.4\n1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
            b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n"
            b"3 0 obj << /Type /Page /Parent 2 0 R /Contents 4 0 R >> endobj\n"
            + f"4 0 obj << /Filter /FlateDecode /Length {len(stream)} >>\nstream\n".encode("latin-1")
            + stream
            + b"\nendstream\nendobj\n%%EOF\n"
        )
        code_pdf, pdf_res = self._req(
            "POST",
            f"/api/conversations/{cid}/attachment",
            {
                "filename": "error_report.pdf",
                "kind": "pdf",
                "content_base64": base64.b64encode(pdf_bytes).decode("ascii"),
                "message": "Check error_report.pdf",
            },
            token=tok,
        )
        self.assertEqual(code_pdf, 200)
        pdf_bot_reply = pdf_res["conversation"]["turns"][-1]["text"]
        self.assertIn("restarting the gateway module", pdf_bot_reply.lower())

    def test_multilingual_starters_broken_item_and_live_kb_rag_sync(self) -> None:
        _, adm = self._req("POST", "/api/auth/login", {"user_id": "admin", "token": "rudra-admin"})
        _, cust = self._req("POST", "/api/auth/login", {"user_id": "customer", "token": "rudra-user"})
        adm_tok = adm["token"]
        cust_tok = cust["token"]

        # Upload sample KB docs via API and verify RAG syncs without server restart
        warranty_md = (
            "---\n"
            "title: Hardware Warranty FAQ\n"
            "doc_type: faq\n"
            "doc_version: 1.0\n"
            "product: SKU-PRO-900\n"
            "region: GLOBAL\n"
            "access_level: public\n"
            "effective_date: 2026-01-01\n"
            "---\n"
            "SKU-PRO-900 and standard orders include a 2 year hardware warranty covering "
            "manufacturing defects and items that arrived broken or damaged in transit. "
            "Replacement units ship within 48 business hours after verification.\n"
        )
        code_up, up_res = self._req(
            "POST",
            "/api/kb/upload",
            {"filename": "warranty.md", "content": warranty_md},
            token=adm_tok,
        )
        self.assertEqual(code_up, 200)
        self.assertEqual(up_res["update_outcome"]["status"], "activated")
        self.assertTrue(
            any(d.doc_id == "warranty.md" for d in self.pipeline.rag.list_documents())
        )

        # 1. Spanish starter prompt retrieves English refund KB + answers in Spanish session
        code_es, es_res = self._req(
            "POST",
            "/api/conversations",
            {"message": "Hola, necesito ayuda con un reembolso para mi pedido ORD-100"},
            token=cust_tok,
        )
        self.assertEqual(code_es, 200)
        self.assertEqual(es_res["conversation"]["multilingual"]["primary_language"], "es")
        es_reply = es_res["conversation"]["turns"][-1]["text"]
        self.assertIn("ORD-100", es_reply)
        self.assertIn("30 days", es_reply)

        # 2. Broken item complaint gets empathetic tone + grounded warranty answer
        code_br, br_res = self._req(
            "POST",
            "/api/conversations",
            {"message": "My order ORD-500 arrived broken — what should I do?"},
            token=cust_tok,
        )
        self.assertEqual(code_br, 200)
        br_reply = br_res["conversation"]["turns"][-1]["text"]
        self.assertIn("sorry", br_reply.lower())
        self.assertIn("48 business hours", br_reply.lower())

        # 3. Deleting KB doc removes it from live RAG immediately
        code_del, _ = self._req("DELETE", "/api/kb/documents/warranty.md", token=adm_tok)
        self.assertEqual(code_del, 200)
        self.assertFalse(
            any(d.doc_id == "warranty.md" for d in self.pipeline.rag.list_documents())
        )

    def test_rate_limiting_env_tokens_csp_and_live_15m_escalation(self) -> None:
        import os

        # 1. Verify CSP and Permissions-Policy security headers on UI & API responses
        with urlopen(f"{self.base}/", timeout=5) as r:
            self.assertEqual(r.status, 200)
            self.assertIsNotNone(r.headers.get("Content-Security-Policy"))
            self.assertIsNotNone(r.headers.get("Permissions-Policy"))

        # 2. Simulate customer negative message and >15m unresolved auto-escalation via API
        _, cust = self._req("POST", "/api/auth/login", {"user_id": "customer", "token": "rudra-user"})
        _, adm = self._req("POST", "/api/auth/login", {"user_id": "admin", "token": "rudra-admin"})
        _, neg_res = self._req(
            "POST",
            "/api/conversations",
            {"message": "My shipment has an error and arrived damaged."},
            token=cust["token"],
        )
        self.assertFalse(neg_res["outcome"]["escalated"])
        self.clock.advance(minutes=17)
        code_eval, escs = self._req("POST", "/api/escalations/evaluate", {}, token=adm["token"])
        self.assertEqual(code_eval, 200)
        self.assertEqual(len(escs), 1)
        self.assertEqual(escs[0]["activated_condition"], "unresolved_negative_over_15m")

        # 3. Rate limiter returns HTTP 429 when limit exceeded
        for _ in range(30):
            self.app.rate_limiter.allow("auth_login:127.0.0.1", limit=30, window_seconds=60.0)
        code_429, body_429 = self._req(
            "POST", "/api/auth/login", {"user_id": "customer", "token": "rudra-user"}
        )
        self.assertEqual(code_429, 429)
        self.assertIn("Rate limit", body_429["error"])

        # 4. Environment variable token lockdown overrides defaults
        ws_env = Path(self.tmp.name) / "env_ws"
        prev_req = os.environ.get("RUDRA_REQUIRE_TOKENS")
        prev_adm = os.environ.get("RUDRA_ADMIN_TOKEN")
        try:
            os.environ["RUDRA_REQUIRE_TOKENS"] = "true"
            os.environ["RUDRA_ADMIN_TOKEN"] = "super-prod-secret"
            cfg_env = PipelineConfig(workspace_dir=ws_env, require_tokens=False)
            pipe_env = KnowledgeBasePipeline(cfg_env, clock=self.clock)
            app_env = RudraBackendApp(pipe_env, bootstrap_demo_users=True)
            self.assertFalse(app_env.demo_available())
            login_ok = app_env.login("admin", "super-prod-secret")
            self.assertEqual(login_ok["user_id"], "admin")
        finally:
            if prev_req is None:
                os.environ.pop("RUDRA_REQUIRE_TOKENS", None)
            else:
                os.environ["RUDRA_REQUIRE_TOKENS"] = prev_req
            if prev_adm is None:
                os.environ.pop("RUDRA_ADMIN_TOKEN", None)
            else:
                os.environ["RUDRA_ADMIN_TOKEN"] = prev_adm


if __name__ == "__main__":
    unittest.main()
