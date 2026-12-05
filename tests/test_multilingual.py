"""Tests for multilingual chat, mixed languages, fuzzy/transliterated NLU, 10+ turn context, isolation, and 30m/24h sessions."""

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
    KnowledgeBasePipeline,
    PipelineConfig,
    Role,
    SimulatedClock,
)


class MultilingualSessionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.workspace = Path(self.tmp.name) / "ml_ws"
        self.clock = SimulatedClock(datetime(2026, 7, 1, 10, 0, tzinfo=timezone.utc))
        self.config = PipelineConfig(
            workspace_dir=self.workspace,
            maintenance_window_start_utc="00:00",
            maintenance_window_end_utc="00:00",
            supported_languages=("en", "es", "fr", "de"),
            max_session_context_messages=12,
            session_inactivity_timeout_minutes=30.0,
            session_summary_retention_hours=24.0,
            require_auth_for_queries=True,
            require_tokens=True,
        )
        self.pipeline = KnowledgeBasePipeline(config=self.config, clock=self.clock)
        self.pipeline.access.register_principal("ops", Role.OPERATOR, "ops-tok")
        self.pipeline.access.register_principal("custA", Role.CHATBOT_USER, "ca-tok")
        self.pipeline.access.register_principal("custB", Role.CHATBOT_USER, "cb-tok")
        self.ops = AuthContext("ops", Role.OPERATOR, "ops-tok")
        self.custA = AuthContext("custA", Role.CHATBOT_USER, "ca-tok")
        self.custB = AuthContext("custB", Role.CHATBOT_USER, "cb-tok")

        self.config.source_dir.mkdir(parents=True, exist_ok=True)
        (self.config.source_dir / "policies.md").write_text(
            "Refunds are processed within 30 days. "
            "Warranty coverage lasts 2 years for SKU-PRO-900. "
            "Order shipping tracking updates within 24 hours.",
            encoding="utf-8",
        )
        self.pipeline.run_update(self.ops)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_language_switching_mixed_language_and_entity_preservation(self) -> None:
        # Turn 1: English with name, order ID, date, product code
        r1 = self.pipeline.chat_multilingual(
            customer_id="custA",
            message="Hello, my name is Carlos Mendez. I need a refund for Order ORD-7788 on 2026-06-15 for SKU-PRO-900.",
            auth=self.custA,
        )
        self.assertEqual(r1.primary_language, "en")
        self.assertEqual(r1.intent, "refund")
        self.assertEqual(r1.preserved_entities["customer_name"], "Carlos Mendez")
        self.assertEqual(r1.preserved_entities["order_ids"], ["ORD-7788"])
        self.assertEqual(r1.preserved_entities["product_codes"], ["SKU-PRO-900"])
        self.assertEqual(r1.preserved_entities["dates"], ["2026-06-15"])

        # Turn 2: Mixed Spanish + English
        r2 = self.pipeline.chat_multilingual(
            customer_id="custA",
            message="Hola, mi pedido ORD-7788 llegó roto, quiero reembolso please!",
            auth=self.custA,
        )
        self.assertTrue(r2.is_mixed_language)
        self.assertIn("es", r2.detected_languages)
        self.assertIn("en", r2.detected_languages)
        self.assertEqual(r2.intent, "refund")
        self.assertIn("ORD-7788", r2.answer)

        # Turn 3: French switch
        r3 = self.pipeline.chat_multilingual(
            customer_id="custA",
            message="Bonjour, pouvez-vous vérifier le statut de livraison pour ORD-7788 ?",
            auth=self.custA,
        )
        self.assertEqual(r3.primary_language, "fr")
        self.assertEqual(r3.intent, "order_status")
        self.assertIn("Carlos Mendez", r3.answer)

        # Turn 4: German switch
        r4 = self.pipeline.chat_multilingual(
            customer_id="custA",
            message="Hallo, ich möchte bitte die Garantie für SKU-PRO-900 prüfen.",
            auth=self.custA,
        )
        self.assertEqual(r4.primary_language, "de")
        self.assertEqual(r4.intent, "warranty")
        self.assertIn("SKU-PRO-900", r4.answer)

    def test_retains_10_plus_messages_and_isolates_simultaneous_sessions(self) -> None:
        self.pipeline.chat_multilingual(
            customer_id="custA",
            message="Hi, my name is Alice and Order ORD-AAA-111 is for SKU-AAA-1.",
            auth=self.custA,
        )
        self.pipeline.chat_multilingual(
            customer_id="custB",
            message="Bonjour, je suis Bruno, commande ORD-BBB-222 pour SKU-BBB-2.",
            auth=self.custB,
        )

        # Send 11 more messages in custA interleaved with custB
        for i in range(11):
            r_a = self.pipeline.chat_multilingual(
                customer_id="custA",
                message=f"Turn {i}: checking shipping status for my order please.",
                auth=self.custA,
            )
            self.assertEqual(r_a.preserved_entities["order_ids"], ["ORD-AAA-111"])
            self.assertNotIn("ORD-BBB-222", r_a.answer)

        # Check retained turn count >= 10 messages (24 turn entries = 12 exchanges)
        sess_a = self.pipeline.get_multilingual_session("custA", auth=self.custA)
        sess_b = self.pipeline.get_multilingual_session("custB", auth=self.custB)
        self.assertGreaterEqual(len(sess_a.turns), 20)
        self.assertEqual(sess_a.customer_name, "Alice")
        self.assertEqual(sess_b.customer_name, "Bruno")
        self.assertEqual(sess_b.order_ids, ["ORD-BBB-222"])

        # Turn 13 follow-up using anaphora ("it") resolves custA's order cleanly
        follow_a = self.pipeline.chat_multilingual(
            customer_id="custA",
            message="Can you refund it?",
            auth=self.custA,
        )
        self.assertFalse(follow_a.needs_clarification)
        self.assertEqual(follow_a.intent, "refund")
        self.assertIn("ORD-AAA-111", follow_a.answer)

    def test_low_confidence_and_ambiguous_followup_request_clarification(self) -> None:
        # Unsupported script -> low language confidence
        r_unk = self.pipeline.chat_multilingual(
            customer_id="custA",
            message="Привет как дела заказ",
            auth=self.custA,
        )
        self.assertTrue(r_unk.needs_clarification)
        self.assertEqual(r_unk.clarification_reason, "low_language_confidence")

        # Valid language but unclear intent -> low intent confidence
        r_vague = self.pipeline.chat_multilingual(
            customer_id="custA",
            message="Hello can you please check?",
            auth=self.custA,
        )
        self.assertTrue(r_vague.needs_clarification)
        self.assertEqual(r_vague.clarification_reason, "low_intent_confidence")

        # Ambiguous follow-up when two orders exist in session
        self.pipeline.chat_multilingual(
            customer_id="custA",
            message="I have Order ORD-101 and Order ORD-102.",
            auth=self.custA,
        )
        r_amb = self.pipeline.chat_multilingual(
            customer_id="custA",
            message="Please cancel it!",
            auth=self.custA,
        )
        self.assertTrue(r_amb.needs_clarification)
        self.assertEqual(r_amb.clarification_reason, "ambiguous_followup")
        self.assertIn("ORD-101", r_amb.answer)
        self.assertIn("ORD-102", r_amb.answer)

    def test_spelling_errors_transliteration_multiple_requests_and_corrections(self) -> None:
        # 1. Spelling errors ("refnud", "warrnty", "brokn")
        r_spell = self.pipeline.chat_multilingual(
            customer_id="custA",
            message="Hello, I want a refnud for ORD-500 because it is brokn.",
            auth=self.custA,
        )
        self.assertFalse(r_spell.needs_clarification)
        self.assertEqual(r_spell.intent, "refund")

        # 2. Transliterated German (ue instead of ü)
        r_de = self.pipeline.chat_multilingual(
            customer_id="custA",
            message="Hallo, ich moechte eine Rueckerstattung fuer Bestellung ORD-500.",
            auth=self.custA,
        )
        self.assertEqual(r_de.primary_language, "de")
        self.assertEqual(r_de.intent, "refund")

        # 3. Multiple requests in one message
        r_multi = self.pipeline.chat_multilingual(
            customer_id="custA",
            message="I want a refund for ORD-500 and also check warranty for SKU-PRO-900",
            auth=self.custA,
        )
        self.assertEqual(len(r_multi.sub_requests), 2)
        self.assertEqual([s.intent for s in r_multi.sub_requests], ["refund", "warranty"])

        # 4. Correction replaces old order ID cleanly
        r_corr = self.pipeline.chat_multilingual(
            customer_id="custA",
            message="Sorry, I meant ORD-600, not ORD-500 for my refund.",
            auth=self.custA,
        )
        self.assertEqual(r_corr.corrected_fields["order_id"], {"old": "ORD-500", "new": "ORD-600"})
        self.assertEqual(r_corr.preserved_entities["order_ids"], ["ORD-600"])

        # 5. Configurable additional language (Hindi transliterated)
        hi_cfg = PipelineConfig(
            workspace_dir=self.workspace / "hi_ws",
            supported_languages=("en", "es", "fr", "hi"),
        )
        hi_pipe = KnowledgeBasePipeline(hi_cfg, clock=self.clock)
        r_hi = hi_pipe.chat_multilingual(
            customer_id="cust-hi",
            message="Namaste, mera order ORD-700 ka paisa wapas chahiye.",
        )
        self.assertEqual(r_hi.primary_language, "hi")
        self.assertEqual(r_hi.intent, "refund")

    def test_30min_inactivity_expiry_and_24h_summary_restoration(self) -> None:
        r1 = self.pipeline.chat_multilingual(
            customer_id="custA",
            message="Hola, me llamo Elena, pedido ORD-9000 para SKU-PRO-900 necesito reembolso.",
            auth=self.custA,
        )
        first_sess_id = r1.session_id

        # Advance 20 minutes (<= 30m): same session remains active
        self.clock.advance(minutes=20)
        r2 = self.pipeline.chat_multilingual(
            customer_id="custA",
            message="Gracias, estado de envío por favor.",
            auth=self.custA,
        )
        self.assertEqual(r2.session_id, first_sess_id)
        self.assertEqual(r2.session_status, "active")

        # Advance 35 minutes (> 30m inactivity): session ends via sweep
        self.clock.advance(minutes=35)
        swept = self.pipeline.sweep_multilingual_sessions(self.ops)
        self.assertIn(first_sess_id, swept["ended_sessions"])

        # Customer returns after +2 hours (within 24h): summary is restored into new session
        self.clock.advance(hours=2)
        r_ret = self.pipeline.chat_multilingual(
            customer_id="custA",
            message="Hola, necesito ayuda con mi reembolso.",
            auth=self.custA,
        )
        self.assertNotEqual(r_ret.session_id, first_sess_id)
        self.assertEqual(r_ret.session_status, "restored_from_summary")
        self.assertIsNotNone(r_ret.restored_summary)
        self.assertIn("ORD-9000", r_ret.restored_summary)
        self.assertIn("Elena", r_ret.restored_summary)
        self.assertEqual(r_ret.preserved_entities["order_ids"], ["ORD-9000"])

        # Advance +25 hours (> 24h retention): previous summary expires and new clean session starts
        self.clock.advance(hours=25)
        r_fresh = self.pipeline.chat_multilingual(
            customer_id="custA",
            message="Hello, I need a refund please.",
            auth=self.custA,
        )
        self.assertEqual(r_fresh.session_status, "new_session")
        self.assertIsNone(r_fresh.restored_summary)
        self.assertEqual(r_fresh.preserved_entities["order_ids"], [])
        self.assertIsNone(r_fresh.preserved_entities["customer_name"])

    def test_cli_multilingual_chat_smoke(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "kb_pipeline",
                "--workspace",
                str(self.workspace),
                "multilingual-chat",
                "Hola, quiero reembolso para ORD-4444",
                "--customer-id",
                "cli-ml-user",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["primary_language"], "es")
        self.assertEqual(payload["intent"], "refund")
        self.assertEqual(payload["preserved_entities"]["order_ids"], ["ORD-4444"])


if __name__ == "__main__":
    unittest.main()
