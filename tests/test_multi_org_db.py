"""Tests for Phase 2: SQLite WAL persistence, multi-organization onboarding, tenant isolation, and SSE tickets."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from kb_pipeline import (
    AccessDeniedError,
    AuthContext,
    DEFAULT_ECOMMERCE_ORG_ID,
    DEFAULT_EDTECH_ORG_ID,
    KnowledgeBasePipeline,
    PipelineConfig,
    Permission,
    Role,
    RudraBackendApp,
    SimulatedClock,
    create_http_server,
)


class MultiOrgAndDBTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.ws = Path(self.tmp.name) / "ws"
        self.clock = SimulatedClock(datetime(2026, 9, 1, 10, 0, tzinfo=timezone.utc))
        self.cfg = PipelineConfig(
            workspace_dir=self.ws,
            maintenance_window_start_utc="00:00",
            maintenance_window_end_utc="00:00",
            require_auth_for_queries=False,
            require_tokens=True,
        )
        self.pipeline = KnowledgeBasePipeline(config=self.cfg, clock=self.clock)
        self.app = RudraBackendApp(self.pipeline, bootstrap_demo_users=True)
        self.srv = create_http_server(self.app, host="127.0.0.1", port=0)
        self.base = f"http://127.0.0.1:{self.srv.server_address[1]}"
        import threading

        self.t = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.t.start()

    def tearDown(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()
        self.pipeline.db.close()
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

    def test_wal_schema_and_atomic_transaction_rollback(self) -> None:
        self.assertGreaterEqual(self.pipeline.db.schema_version(), 1)
        orgs = self.pipeline.orgs.list_organizations()
        ids = {o.org_id for o in orgs}
        self.assertIn(DEFAULT_ECOMMERCE_ORG_ID, ids)
        self.assertIn(DEFAULT_EDTECH_ORG_ID, ids)

        # Rolled-back transaction must leave zero partial writes
        with self.assertRaises(RuntimeError):
            with self.pipeline.db.transaction() as conn:
                conn.execute(
                    "INSERT INTO organizations (org_id, name, slug, industry, status, config_json, branding_json, created_at, updated_at) "
                    "VALUES ('org-txfail', 'Tx Fail', 'txfail', 'ecommerce', 'active', '{}', '{}', '2026-01-01', '2026-01-01')"
                )
                raise RuntimeError("boom")
        self.assertIsNone(self.pipeline.orgs.get_organization("org-txfail"))

    def test_persistent_sessions_and_single_use_sse_ticket(self) -> None:
        code, login_res = self._req(
            "POST",
            "/api/v1/auth/login",
            {"user_id": "admin", "token": "rudra-admin", "org_id": DEFAULT_ECOMMERCE_ORG_ID},
        )
        self.assertEqual(code, 200)
        tok = login_res["token"]

        # Simulate restart of RudraBackendApp / KnowledgeBasePipeline sharing the same SQLite DB
        self.app._sessions.clear()
        p2 = KnowledgeBasePipeline(config=self.cfg, clock=self.clock)
        app2 = RudraBackendApp(p2, bootstrap_demo_users=False)
        restored = app2.authenticate_token(tok)
        self.assertIsNotNone(restored)
        self.assertEqual(restored.user_id, "admin")
        self.assertEqual(restored.org_id, DEFAULT_ECOMMERCE_ORG_ID)
        # Restored session can pass AccessController RBAC without plaintext password
        app2.pipeline._authorize(restored, Permission.CONFIGURE)
        p2.db.close()

        # Single-use SSE ticket works once on /api/events?ticket=... and is rejected on REST & 2nd reuse
        code_t, tick = self._req("POST", "/api/v1/auth/sse-ticket", {}, token=tok)
        self.assertEqual(code_t, 200)
        sse_tok = tick["ticket"]
        code_rest, _ = self._req("GET", "/api/overview", token=sse_tok)
        self.assertEqual(code_rest, 401)
        # First authenticate for SSE consumes it
        ctx1 = self.app.authenticate_token(sse_tok, allow_sse_ticket=True)
        self.assertIsNotNone(ctx1)
        ctx2 = self.app.authenticate_token(sse_tok, allow_sse_ticket=True)
        self.assertIsNone(ctx2)

    def test_multi_org_onboarding_and_strict_tenant_isolation(self) -> None:
        _, adm_res = self._req(
            "POST",
            "/api/v1/auth/login",
            {"user_id": "admin", "token": "rudra-admin", "org_id": DEFAULT_ECOMMERCE_ORG_ID},
        )
        adm_tok = adm_res["token"]

        code_c, org_res = self._req(
            "POST",
            "/api/v1/orgs",
            {"name": "NovaGadgets Retail", "slug": "novagadgets", "industry": "ecommerce"},
            token=adm_tok,
        )
        self.assertEqual(code_c, 201)
        self.assertEqual(org_res["org_id"], "org-novagadgets")
        self.assertTrue((self.ws / "orgs" / "org-novagadgets" / "source_docs").is_dir())

        # Cross-tenant authorization denied
        nova_admin = AuthContext("nova-adm", Role.ADMIN, "secret-nova", org_id="org-novagadgets")
        self.pipeline.access.register_principal("nova-adm", Role.ADMIN, "secret-nova", org_id="org-novagadgets")
        with self.assertRaises(AccessDeniedError):
            self.pipeline.orgs.assert_tenant_scope(nova_admin.org_id, DEFAULT_ECOMMERCE_ORG_ID)
        with self.assertRaises(AccessDeniedError):
            self.pipeline.register_user(
                admin_auth=nova_admin,
                user_id="rogue",
                role=Role.OPERATOR,
                token="x",
                org_id=DEFAULT_ECOMMERCE_ORG_ID,
            )

        # SSE EventBus hides org-novagadgets events from org-store operators
        _, q_store = self.app.events.subscribe(
            AuthContext("operator", Role.OPERATOR, org_id=DEFAULT_ECOMMERCE_ORG_ID)
        )
        _, q_nova = self.app.events.subscribe(nova_admin)
        self.app.events.publish("conversation_updated", {"org_id": "org-novagadgets", "conversation_id": "c1"})
        self.assertTrue(q_store.empty())
        self.assertFalse(q_nova.empty())


if __name__ == "__main__":
    unittest.main()
