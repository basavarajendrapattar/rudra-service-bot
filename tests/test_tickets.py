"""Tests for structured ticket conversion, priority, SLA tracking, routing, dedup/grouping, and handoffs."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from kb_pipeline import (
    AuthContext,
    BusinessHoursConfig,
    ConversationTurn,
    KnowledgeBasePipeline,
    PipelineConfig,
    Role,
    SLAPolicy,
    SimulatedClock,
    SupportAgent,
    TicketPriority,
    TicketStatus,
)


class TicketWorkflowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.workspace = Path(self.tmp.name) / "tkt_ws"
        # Friday May 1, 2026 at 10:00 UTC (within business hours 09:00-17:00)
        self.clock = SimulatedClock(datetime(2026, 5, 1, 10, 0, tzinfo=timezone.utc))
        self.config = PipelineConfig(
            workspace_dir=self.workspace,
            require_auth_for_queries=True,
            require_tokens=True,
        )
        self.bh = BusinessHoursConfig(
            start_hhmm="09:00",
            end_hhmm="17:00",
            weekend_days=(5, 6),  # Sat, Sun
            holidays=("2026-05-04",),  # Monday May 4 is a holiday
        )
        self.sla = SLAPolicy()
        self.pipeline = KnowledgeBasePipeline(
            config=self.config,
            clock=self.clock,
            sla_policy=self.sla,
            business_hours=self.bh,
        )
        self.pipeline.access.register_principal("admin", Role.ADMIN, "adm-tok")
        self.pipeline.access.register_principal("ops", Role.OPERATOR, "ops-tok")
        self.pipeline.access.register_principal("cust1", Role.CHATBOT_USER, "c1-tok")
        self.admin = AuthContext("admin", Role.ADMIN, "adm-tok")
        self.ops = AuthContext("ops", Role.OPERATOR, "ops-tok")
        self.cust = AuthContext("cust1", Role.CHATBOT_USER, "c1-tok")

        # Register agents with distinct skills & capacities
        self.pipeline.register_support_agent(
            self.admin,
            SupportAgent("ag-bill-1", "Alice Billing", "billing-team", ["billing"], True, 1, 5),
        )
        self.pipeline.register_support_agent(
            self.admin,
            SupportAgent("ag-bill-2", "Bob Billing", "billing-team", ["billing"], True, 0, 5),
        )
        self.pipeline.register_support_agent(
            self.admin,
            SupportAgent("ag-tech-1", "Carol Tech", "tech-team", ["technical", "security"], True, 0, 3),
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_missing_mandatory_info_requested_then_routed_when_supplied(self) -> None:
        res = self.pipeline.convert_conversation_to_tickets(
            turns=[
                ConversationTurn("customer", "My device is broken and won't turn on!"),
                ConversationTurn("bot", "Escalating your request."),
            ],
            customer_id="",
            auth=self.cust,
        )
        self.assertTrue(res.clarification_required)
        self.assertEqual(
            set(res.missing_mandatory_fields),
            {"customer", "contact", "order_or_product"},
        )
        draft = res.tickets[0]
        self.assertEqual(draft.status, TicketStatus.PENDING_INFO)
        self.assertIsNone(draft.assigned_agent_id)

        # Supply missing mandatory details
        final = self.pipeline.provide_ticket_info(
            draft.ticket_id,
            customer_id="cust-900",
            customer_name="Jane Smith",
            contact_email="jane.smith@example.com",
            order_id="ORD-7070",
            product_info="SKU-PRO-900",
            auth=self.cust,
        )
        self.assertEqual(final.missing_mandatory_fields, [])
        self.assertEqual(final.status, TicketStatus.ASSIGNED)
        self.assertEqual(final.assigned_agent_id, "ag-tech-1")
        # Contact masked in ticket & handoff
        self.assertEqual(final.contact_details_masked["email"], "[REDACTED_EMAIL]")
        self.assertNotIn("jane.smith@example.com", final.handoff_summary_masked)

    def test_priority_calculation_and_skill_workload_routing(self) -> None:
        # High severity + angry sentiment + waiting 45m + enterprise impact -> P1
        res = self.pipeline.convert_conversation_to_tickets(
            turns=[
                ConversationTurn(
                    "customer",
                    "This is UNACCEPTABLE and TERRIBLE!! We were charged twice $499.00 on Order ORD-1001! "
                    "Contact me at vip@corp.example or 415-555-0144.",
                )
            ],
            customer_id="cust-ent-1",
            customer_impact="enterprise",
            waiting_time_minutes=45.0,
            auth=self.cust,
        )
        self.assertFalse(res.clarification_required)
        t = res.tickets[0]
        self.assertEqual(t.priority, TicketPriority.P1)
        self.assertGreaterEqual(t.priority_breakdown.score, 80)
        # Routed to billing agent with lowest workload (ag-bill-2 has 0/5 vs ag-bill-1 1/5)
        self.assertEqual(t.status, TicketStatus.ASSIGNED)
        self.assertEqual(t.assigned_agent_id, "ag-bill-2")
        self.assertNotIn("vip@corp.example", t.handoff_summary_masked)
        self.assertNotIn("415-555-0144", t.handoff_summary_masked)

    def test_unavailable_team_and_after_hours_routing(self) -> None:
        # 1. Unavailable technical team during business hours
        self.pipeline.set_support_agent_availability(self.ops, "ag-tech-1", False)
        r_unavail = self.pipeline.convert_conversation_to_tickets(
            turns=[
                ConversationTurn(
                    "customer",
                    "SKU-CAM-50 throws ERR_502. Reach me at tech@example.com.",
                )
            ],
            customer_id="cust-2",
            auth=self.cust,
        )
        t_unavail = r_unavail.tickets[0]
        self.assertEqual(t_unavail.status, TicketStatus.QUEUED_UNAVAILABLE)
        self.assertIsNone(t_unavail.assigned_agent_id)

        # Agent comes back online -> evaluate_ticket_slas routes it
        self.pipeline.set_support_agent_availability(self.ops, "ag-tech-1", True)
        self.pipeline.evaluate_ticket_slas(self.ops)
        reloaded = self.pipeline.tickets.get_ticket(t_unavail.ticket_id)
        self.assertEqual(reloaded.status, TicketStatus.ASSIGNED)
        self.assertEqual(reloaded.assigned_agent_id, "ag-tech-1")

        # 2. After-hours request (Friday 18:30 UTC; Sat/Sun weekend; Mon May 4 holiday)
        self.clock.set(datetime(2026, 5, 1, 18, 30, tzinfo=timezone.utc))
        r_after = self.pipeline.convert_conversation_to_tickets(
            turns=[
                ConversationTurn(
                    "customer",
                    "Need invoice copy for Order ORD-2020. Email user@example.com.",
                )
            ],
            customer_id="cust-3",
            auth=self.cust,
        )
        t_after = r_after.tickets[0]
        self.assertEqual(t_after.status, TicketStatus.QUEUED_AFTER_HOURS)
        # Next business open skips Sat (May 2), Sun (May 3), and Holiday Mon (May 4) -> Tue May 5 09:00
        self.assertTrue(t_after.next_routing_window_at.startswith("2026-05-05T09:00:00"))

        # On Monday May 4 (holiday) at 11:00 -> still queued after hours!
        self.clock.set(datetime(2026, 5, 4, 11, 0, tzinfo=timezone.utc))
        self.pipeline.evaluate_ticket_slas(self.ops)
        self.assertEqual(
            self.pipeline.tickets.get_ticket(t_after.ticket_id).status,
            TicketStatus.QUEUED_AFTER_HOURS,
        )

        # On Tuesday May 5 at 09:05 -> automatically routed!
        self.clock.set(datetime(2026, 5, 5, 9, 5, tzinfo=timezone.utc))
        self.pipeline.evaluate_ticket_slas(self.ops)
        t_routed = self.pipeline.tickets.get_ticket(t_after.ticket_id)
        self.assertEqual(t_routed.status, TicketStatus.ASSIGNED)

    def test_sla_excludes_weekends_holidays_warns_at_75pct_and_escalates_on_breach(self) -> None:
        # Create P1 ticket (allowed=60 business mins) on Friday May 1 at 16:30 UTC
        self.clock.set(datetime(2026, 5, 1, 16, 30, tzinfo=timezone.utc))
        res = self.pipeline.convert_conversation_to_tickets(
            turns=[
                ConversationTurn(
                    "customer",
                    "URGENT outage on SKU-GW-1, error HTTP 500! Contact ops@acme.example",
                )
            ],
            customer_id="cust-p1",
            customer_impact="enterprise",
            waiting_time_minutes=30.0,
            auth=self.cust,
        )
        tid = res.tickets[0].ticket_id
        self.assertEqual(res.tickets[0].priority, TicketPriority.P1)

        # Monday May 4 at 14:00 (holiday, after Sat/Sun weekend) -> only Fri 16:30-17:00 = 30m elapsed!
        self.clock.set(datetime(2026, 5, 4, 14, 0, tzinfo=timezone.utc))
        self.pipeline.evaluate_ticket_slas(self.ops)
        t_mon = self.pipeline.tickets.get_ticket(tid)
        self.assertEqual(t_mon.sla_elapsed_minutes, 30.0)
        self.assertFalse(t_mon.sla_warning_triggered)
        self.assertFalse(t_mon.sla_breached)

        # Tuesday May 5 at 09:15 -> 30 + 15 = 45m (75% of 60m) -> 75% warning triggered!
        self.clock.set(datetime(2026, 5, 5, 9, 15, tzinfo=timezone.utc))
        self.pipeline.evaluate_ticket_slas(self.ops)
        t_warn = self.pipeline.tickets.get_ticket(tid)
        self.assertEqual(t_warn.sla_elapsed_minutes, 45.0)
        self.assertTrue(t_warn.sla_warning_triggered)
        self.assertFalse(t_warn.sla_breached)

        # Tuesday May 5 at 09:35 -> 30 + 35 = 65m (> 60m) -> breach + auto-escalation!
        self.clock.set(datetime(2026, 5, 5, 9, 35, tzinfo=timezone.utc))
        self.pipeline.evaluate_ticket_slas(self.ops)
        t_breach = self.pipeline.tickets.get_ticket(tid)
        self.assertTrue(t_breach.sla_breached)
        self.assertEqual(t_breach.status, TicketStatus.ESCALATED)

    def test_runtime_sla_policy_changes_trigger_immediate_warning_and_breach(self) -> None:
        # P3 ticket created at 10:00 (default P3 SLA = 480m)
        res = self.pipeline.convert_conversation_to_tickets(
            turns=[
                ConversationTurn(
                    "customer",
                    "Question about billing invoice ORD-3300. Email a@b.com",
                )
            ],
            customer_id="cust-rt",
            auth=self.cust,
        )
        tid = res.tickets[0].ticket_id
        self.assertEqual(res.tickets[0].priority, TicketPriority.P3)

        # Advance 50 business minutes (50 / 480 = 10.4% -> no warning)
        self.clock.advance(minutes=50)
        self.pipeline.evaluate_ticket_slas(self.ops)
        t0 = self.pipeline.tickets.get_ticket(tid)
        self.assertFalse(t0.sla_warning_triggered)
        self.assertFalse(t0.sla_breached)

        # Runtime SLA change: tighten P3 allowed time to 60 mins -> 50/60 = 83.3% >= 75% warning!
        self.pipeline.update_sla_conditions(
            self.admin,
            sla_policy=SLAPolicy(
                allowed_minutes_by_priority={"P1": 30, "P2": 45, "P3": 60, "P4": 120}
            ),
        )
        t_warn = self.pipeline.tickets.get_ticket(tid)
        self.assertTrue(t_warn.sla_warning_triggered)
        self.assertFalse(t_warn.sla_breached)

        # Runtime SLA change: tighten P3 further to 45 mins -> immediate breach & auto-escalation!
        self.pipeline.update_sla_conditions(
            self.admin,
            sla_policy=SLAPolicy(
                allowed_minutes_by_priority={"P1": 30, "P2": 40, "P3": 45, "P4": 90}
            ),
        )
        t_breach = self.pipeline.tickets.get_ticket(tid)
        self.assertTrue(t_breach.sla_breached)
        self.assertEqual(t_breach.status, TicketStatus.ESCALATED)

    def test_duplicate_tickets_grouping_related_and_separating_unrelated(self) -> None:
        # 1. Duplicate ticket detection for same customer
        r1 = self.pipeline.convert_conversation_to_tickets(
            turns=[
                ConversationTurn(
                    "customer",
                    "Order ORD-5000 was double charged $99.00. Email dup@example.com",
                )
            ],
            customer_id="cust-dup",
            auth=self.cust,
        )
        canonical_id = r1.tickets[0].ticket_id

        r2 = self.pipeline.convert_conversation_to_tickets(
            turns=[
                ConversationTurn(
                    "customer",
                    "Order ORD-5000 was double charged $99.00 please fix! Email dup@example.com",
                )
            ],
            customer_id="cust-dup",
            auth=self.cust,
        )
        self.assertEqual(len(r2.duplicate_ticket_ids), 1)
        self.assertEqual(r2.tickets[0].status, TicketStatus.DUPLICATE)
        self.assertEqual(r2.tickets[0].duplicate_of, canonical_id)
        self.assertIn(
            r2.tickets[0].ticket_id,
            self.pipeline.tickets.get_ticket(canonical_id).merged_duplicate_ids,
        )

        # 2. Group related issues across customers (same ERR_502)
        g1 = self.pipeline.convert_conversation_to_tickets(
            turns=[ConversationTurn("customer", "SKU-GW-9 failed with ERR_502. Email u1@example.com")],
            customer_id="cust-g1",
            auth=self.cust,
        )
        g2 = self.pipeline.convert_conversation_to_tickets(
            turns=[ConversationTurn("customer", "My SKU-GW-9 also shows ERR_502. Email u2@example.com")],
            customer_id="cust-g2",
            auth=self.cust,
        )
        self.assertEqual(g1.tickets[0].group_id, "GRP-ERR_502")
        self.assertEqual(g2.tickets[0].group_id, "GRP-ERR_502")

        # 3. Separate unrelated issues within a single unresolved conversation
        split_res = self.pipeline.convert_conversation_to_tickets(
            turns=[
                ConversationTurn(
                    "customer",
                    "I was double charged $120.00 on Order ORD-8100. "
                    "Additionally, my SKU-CAM-77 won't connect and shows ERR_909. "
                    "Contact me at split@example.com.",
                )
            ],
            customer_id="cust-split",
            auth=self.cust,
        )
        self.assertEqual(split_res.split_count, 2)
        self.assertEqual(len(split_res.tickets), 2)
        cats = {t.issue_category for t in split_res.tickets}
        self.assertEqual(cats, {"billing", "technical"})
        self.assertNotEqual(split_res.tickets[0].group_id, split_res.tickets[1].group_id)

    def test_cli_ticket_smoke(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "kb_pipeline",
                "--workspace",
                str(self.workspace),
                "create-ticket",
                "Order ORD-6060 failed with ERR_502",
                "--customer-id",
                "cli-cust",
                "--email",
                "cli@example.com",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(proc.stdout)
        self.assertEqual(len(payload["tickets"]), 1)
        self.assertEqual(payload["tickets"][0]["order_details"]["order_ids"], ["ORD-6060"])
        self.assertNotIn("cli@example.com", payload["tickets"][0]["handoff_summary_masked"])


if __name__ == "__main__":
    unittest.main()
