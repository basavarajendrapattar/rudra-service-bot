"""Tests for multilingual sentiment analysis, sarcasm, calm high-risk complaints, tone, after-hours queues, and 15m escalation."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from kb_pipeline import (
    AccessLevel,
    AuthContext,
    BusinessHoursConfig,
    ConversationTurn,
    KnowledgeBasePipeline,
    PipelineConfig,
    RAGDocType,
    RAGDocument,
    RAGDocumentMetadata,
    Role,
    SentimentLabel,
    SimulatedClock,
    analyze_message_sentiment,
)


class SentimentEscalationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.workspace = Path(self.tmp.name) / "sent_ws"
        # Friday May 1, 2026 at 10:00 UTC (inside business hours 09:00-17:00)
        self.clock = SimulatedClock(datetime(2026, 5, 1, 10, 0, tzinfo=timezone.utc))
        self.bh = BusinessHoursConfig(
            start_hhmm="09:00",
            end_hhmm="17:00",
            weekend_days=(5, 6),
            holidays=("2026-05-04",),
        )
        self.config = PipelineConfig(
            workspace_dir=self.workspace,
            require_auth_for_queries=True,
            require_tokens=True,
        )
        self.pipeline = KnowledgeBasePipeline(
            config=self.config,
            clock=self.clock,
            business_hours=self.bh,
        )
        self.pipeline.access.register_principal("admin", Role.ADMIN, "adm-tok")
        self.pipeline.access.register_principal("ops", Role.OPERATOR, "ops-tok")
        self.pipeline.access.register_principal("cust", Role.CHATBOT_USER, "cust-tok")
        self.admin = AuthContext("admin", Role.ADMIN, "adm-tok")
        self.ops = AuthContext("ops", Role.OPERATOR, "ops-tok")
        self.cust = AuthContext("cust", Role.CHATBOT_USER, "cust-tok")

        self.pipeline.add_rag_document(
            self.admin,
            RAGDocument(
                doc_id="policies/refund.md",
                title="Refund Policy",
                content="Standard refunds are processed within 30 days of purchase.",
                metadata=RAGDocumentMetadata(
                    doc_type=RAGDocType.POLICY,
                    doc_version="1.0",
                    product="all",
                    region="GLOBAL",
                    access_level=AccessLevel.PUBLIC,
                    effective_date="2026-01-01",
                ),
            ),
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_multilingual_sentiment_and_sarcasm_detection(self) -> None:
        cases = [
            ("Thank you so much, that was super helpful!", SentimentLabel.POSITIVE),
            ("Muchas gracias, perfecto!", SentimentLabel.POSITIVE),
            ("What are your support hours?", SentimentLabel.NEUTRAL),
            ("My product is broken and shows an error.", SentimentLabel.NEGATIVE),
            ("Mon appareil est cassé et il y a une erreur.", SentimentLabel.NEGATIVE),
            ("This is still not working, how many times must I ask?!", SentimentLabel.FRUSTRATED),
            ("Das funktioniert immer noch nicht, schon wieder inakzeptabel!", SentimentLabel.FRUSTRATED),
            ("URGENT: production system down right now!", SentimentLabel.URGENT),
            ("¡Urgente! Necesito ayuda inmediatamente.", SentimentLabel.URGENT),
            ("Oh great, another error! Just what I needed today.", SentimentLabel.SARCASTIC),
            ("Thanks so much for breaking my account again!", SentimentLabel.SARCASTIC),
            ("Your 'amazing' service lost my order.", SentimentLabel.SARCASTIC),
            ("Qué maravilla, otro error con mi cuenta!", SentimentLabel.SARCASTIC),
        ]
        for text, expected in cases:
            res = analyze_message_sentiment(text)
            self.assertEqual(res.label, expected, msg=f"Failed for: {text!r}")
            self.assertGreater(res.confidence, 0.60)

    def test_tone_adjusted_without_altering_business_policy(self) -> None:
        outcome = self.pipeline.chat_with_sentiment(
            conversation_id="conv-tone",
            message="Oh great, another refund delay! Just what I needed. What is the refund policy?",
            use_rag=True,
            auth=self.cust,
        )
        self.assertEqual(outcome.sentiment.label, SentimentLabel.SARCASTIC)
        # Empathetic non-defensive prefix added, while exact policy & source citation remain untouched
        self.assertIn("frustration", outcome.adjusted_response.lower())
        self.assertIn("30 days", outcome.adjusted_response)
        self.assertIn("[Source: policies/refund.md", outcome.adjusted_response)
        self.assertIn(outcome.policy_response_core, outcome.adjusted_response)

    def test_repeated_negative_messages_and_calm_high_risk_trigger_escalation(self) -> None:
        # 1. Single mild negative message does not escalate immediately
        o1 = self.pipeline.chat_with_sentiment(
            conversation_id="conv-rep",
            message="There is a small issue with my refund status.",
            use_rag=True,
            auth=self.cust,
        )
        self.assertEqual(o1.sentiment.label, SentimentLabel.NEGATIVE)
        self.assertFalse(o1.escalated)

        # 2. Second negative/frustrated message triggers repeated_negative_messages escalation
        o2 = self.pipeline.chat_with_sentiment(
            conversation_id="conv-rep",
            message="Still not working and my card 4532-0151-1283-0366 is waiting.",
            use_rag=True,
            auth=self.cust,
        )
        self.assertTrue(o2.escalated)
        self.assertEqual(o2.escalation.activated_condition, "repeated_negative_messages")
        self.assertIn("Repeated negative", o2.escalation.reason)
        self.assertNotIn("4532-0151-1283-0366", o2.escalation.conversation_summary)

        # 3. Calm high-risk complaints (polite tone, zero anger) MUST escalate immediately
        calm_compromise = self.pipeline.chat_with_sentiment(
            conversation_id="conv-calm-hack",
            message=(
                "Hello, I noticed a login from an unfamiliar IP and my email was changed "
                "without my permission. Thank you for checking."
            ),
            auth=self.cust,
        )
        self.assertTrue(calm_compromise.escalated)
        self.assertEqual(
            calm_compromise.escalation.activated_condition, "high_risk:account_compromise"
        )

        calm_dup = self.pipeline.chat_with_sentiment(
            conversation_id="conv-calm-dup",
            message="Hi there, it looks like my credit card was charged twice for order ORD-100.",
            auth=self.cust,
        )
        self.assertTrue(calm_dup.escalated)
        self.assertEqual(
            calm_dup.escalation.activated_condition, "high_risk:duplicate_payment"
        )

        calm_legal = self.pipeline.chat_with_sentiment(
            conversation_id="conv-calm-legal",
            message="Please be advised I am forwarding this matter to my attorney for legal action.",
            auth=self.cust,
        )
        self.assertTrue(calm_legal.escalated)
        self.assertEqual(
            calm_legal.escalation.activated_condition, "high_risk:legal_threat"
        )

    def test_after_hours_urgent_on_call_vs_normal_next_working_day(self) -> None:
        # Friday 19:00 UTC (outside 09:00-17:00; Sat/Sun weekend; Mon May 4 holiday)
        self.clock.set(datetime(2026, 5, 1, 19, 0, tzinfo=timezone.utc))

        urgent_out = self.pipeline.chat_with_sentiment(
            conversation_id="conv-ah-urg",
            message="URGENT: Production system is down right now!",
            auth=self.cust,
        )
        self.assertTrue(urgent_out.escalated)
        self.assertEqual(urgent_out.queue_type, "on_call_queue")
        self.assertEqual(urgent_out.escalation.queue_type, "on_call_queue")

        normal_out = self.pipeline.chat_with_sentiment(
            conversation_id="conv-ah-norm",
            message="My shipment has an issue and arrived broken.",
            auth=self.cust,
        )
        self.assertFalse(normal_out.escalated)
        self.assertEqual(normal_out.queue_type, "next_working_day_queue")
        # Skips Sat May 2, Sun May 3, Holiday Mon May 4 -> Tue May 5 09:00 UTC
        self.assertTrue(normal_out.scheduled_for.startswith("2026-05-05T09:00:00"))

        # Advance to Tuesday May 5 09:05 UTC -> scheduled next_working_day item transitions to live
        self.clock.set(datetime(2026, 5, 5, 9, 5, tzinfo=timezone.utc))
        self.pipeline.evaluate_sentiment_escalations(self.ops)
        conv = self.pipeline.sentiment_engine.get_conversation("conv-ah-norm")
        self.assertEqual(conv.queue_type, "immediate_live")

    def test_negative_conversation_unresolved_over_15_minutes_auto_escalates(self) -> None:
        self.clock.set(datetime(2026, 5, 1, 10, 0, tzinfo=timezone.utc))
        o1 = self.pipeline.chat_with_sentiment(
            conversation_id="conv-15m",
            message="My refund request failed with an error.",
            auth=self.cust,
        )
        self.assertFalse(o1.escalated)

        # Also create a resolved negative conversation to ensure resolved ones do NOT escalate
        self.pipeline.chat_with_sentiment(
            conversation_id="conv-resolved",
            message="There was a small error earlier, thanks.",
            resolved=True,
            auth=self.cust,
        )

        # At +15 minutes exactly (not > 15): no timeout escalation yet
        self.clock.advance(minutes=15)
        self.assertEqual(self.pipeline.evaluate_sentiment_escalations(self.ops), [])

        # At +16 minutes (> 15 minutes): unresolved negative auto-escalates!
        self.clock.advance(minutes=1)
        triggered = self.pipeline.evaluate_sentiment_escalations(self.ops)
        self.assertEqual(len(triggered), 1)
        esc = triggered[0]
        self.assertEqual(esc.conversation_id, "conv-15m")
        self.assertEqual(esc.activated_condition, "unresolved_negative_over_15m")
        self.assertIn("16.0 minutes", esc.reason)
        self.assertIn("conv-15m", esc.conversation_summary)

        # Resolved conversation was untouched
        self.assertFalse(
            self.pipeline.sentiment_engine.get_conversation("conv-resolved").escalated
        )

    def test_cli_sentiment_chat_and_escalations_smoke(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "kb_pipeline",
                "--workspace",
                str(self.workspace),
                "sentiment-chat",
                "My card was charged twice for order ORD-900",
                "--conv-id",
                "cli-conv-1",
                "--customer-id",
                "cli-cust",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(proc.stdout)
        self.assertTrue(payload["escalated"])
        self.assertEqual(
            payload["escalation"]["activated_condition"], "high_risk:duplicate_payment"
        )

        esc_proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "kb_pipeline",
                "--workspace",
                str(self.workspace),
                "escalations",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        escs = json.loads(esc_proc.stdout)
        self.assertEqual(len(escs), 1)


if __name__ == "__main__":
    unittest.main()
