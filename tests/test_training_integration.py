"""Integration tests verifying continuity with the original training dataset (`dataset.csv`)."""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from kb_pipeline import (
    AuthContext,
    KnowledgeBasePipeline,
    PipelineConfig,
    Role,
    RudraBackendApp,
    SimulatedClock,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAINING_CSV = REPO_ROOT / "samples" / "training_dataset" / "dataset.csv"


class TrainingDatasetIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.workspace = Path(self.tmp.name) / "train_ws"
        self.clock = SimulatedClock(datetime(2026, 8, 1, 10, 0, tzinfo=timezone.utc))
        self.config = PipelineConfig(
            workspace_dir=self.workspace,
            maintenance_window_start_utc="00:00",
            maintenance_window_end_utc="00:00",
            require_auth_for_queries=False,
            require_tokens=False,
        )
        self.config.source_dir.mkdir(parents=True, exist_ok=True)
        (self.config.source_dir / "training_faq_dataset.csv").write_text(
            TRAINING_CSV.read_text(encoding="utf-8"), encoding="utf-8"
        )
        self.pipeline = KnowledgeBasePipeline(config=self.config, clock=self.clock)
        self.app = RudraBackendApp(self.pipeline, bootstrap_demo_users=True)
        self.adm = AuthContext("admin", Role.ADMIN, "rudra-admin")
        self.cust = AuthContext("customer", Role.CHATBOT_USER, "rudra-user")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_training_csv_ingestion_retrieval_and_enterprise_upgrades(self) -> None:
        # 1. Pipeline incrementally ingests, scans, and activates training dataset.csv
        outcome = self.pipeline.run_update(self.adm)
        self.assertEqual(outcome.status, "activated")
        self.assertIn("training_faq_dataset.csv", outcome.ingestion.processed_new)
        self.app._sync_rag_snapshot()

        # Verify all Q&A rows were indexed as individual FAQ docs
        faq_docs = [
            d for d in self.pipeline.rag.list_documents() if d.doc_id.startswith("training_faq_dataset.csv#row-")
        ]
        self.assertGreaterEqual(len(faq_docs), 70)

        # 2. Training sample questions from original customer_service_chatbot_LLM README
        cases = [
            ("Do you provide any virtual internship?", "Yes"),
            ("Do we have an EMI option?", "No"),
            ("Should I learn Power BI or Tableau?", "Power BI"),
            ("How can I use PowerBI on my Mac system?", "VirtualBox"),
            ("Why SUM() function not working in my Excel?", "https://discord.com/channels/"),
        ]
        for query, expected_fragment in cases:
            res = self.app.post_customer_message(self.cust, {"message": query})
            reply = res["conversation"]["turns"][-1]["text"]
            self.assertIn(expected_fragment, reply, msg=f"Failed query: {query!r}")
            self.assertIn("training_faq_dataset.csv#row-", reply)

        # 3. Everyday conversational questions never trigger false "could not determine language"
        for natural_q, expected_sub in [
            ("explain foreign key", "primary key"),
            ("difference between Business Analyst and Data Analyst", "business"),
            ("who are you", "Nullclass"),
            ("tell me about lifetime access", "Yes"),
            ("hi", "Nullclass"),
            ("hello", "Nullclass"),
            ("thank you", "welcome"),
        ]:
            res = self.app.post_customer_message(self.cust, {"message": natural_q})
            reply = res["conversation"]["turns"][-1]["text"]
            self.assertNotIn("determine the language", reply)
            self.assertIn(expected_sub.lower(), reply.lower(), msg=f"Failed: {natural_q!r}")

        # Verify greeting doesn't double-prefix "Thank you for reaching out!" before "You're welcome!"
        thx_res = self.app.post_customer_message(self.cust, {"message": "thank you"})
        self.assertTrue(
            thx_res["conversation"]["turns"][-1]["text"].startswith("You're welcome"),
            msg=f"Unexpected thank-you reply: {thx_res['conversation']['turns'][-1]['text']!r}",
        )

    def test_gemini_query_understanding_vision_ocr_and_config_masking(self) -> None:
        from kb_pipeline import AttachmentKind, BuiltinOCREngine, OptionalHTTPLLMGenerator, encode_png_grayscale

        # 1. Runtime Gemini configuration masks API secret cleanly
        llm = OptionalHTTPLLMGenerator()
        llm.configure(api_key="AIzaSyDummyTestKey123456", model="gemini-2.0-flash", provider="gemini")
        st = llm.status_dict()
        self.assertTrue(st["enabled"])
        self.assertEqual(st["key_hint"], "AIza...3456")
        self.assertNotIn("DummyTestKey", st["key_hint"])

        # 2. Gemini query understanding recovers indirect phrasing against KB
        self.pipeline.run_update(self.adm)
        self.app._sync_rag_snapshot()

        class _GeminiStub:
            enabled = True

            def understand_query(self, query: str, language: str = "en") -> str | None:
                if "apple machine" in query.lower() or "cupertino" in query.lower():
                    return "How can I use PowerBI on my Mac system?"
                return None

            def synthesize(self, query: str, snippets: list[str]) -> str | None:
                return None

            def extract_image_text(self, content: bytes, mime_type: str = "image/png") -> str | None:
                return "Order ID: ORD-8844 Date: 2026-11-10 Amount: $49.00"

        stub = _GeminiStub()
        self.pipeline.rag.llm_generator = stub
        ans = self.pipeline.ask_rag(
            "My Cupertino M3 notebook blocks the x86 installer, any workaround?",
            auth=self.cust,
        )
        self.assertEqual(ans.status, "answered")
        self.assertIn("VirtualBox", ans.answer)

        # 3. BuiltinOCREngine invokes Vision OCR when tesseract binary is absent
        sharp_png = encode_png_grayscale(
            [[240 if ((r // 4 + c // 4) % 2 == 0) else 15 for c in range(48)] for r in range(48)]
        )
        ocr = BuiltinOCREngine(use_system_binaries=False, llm_generator=stub)
        ocr_res = ocr.extract(
            content=sharp_png,
            filename="receipt.png",
            ext=".png",
            kind=AttachmentKind.INVOICE,
            config=self.config,
        )
        self.assertIn("ORD-8844", ocr_res.text)
        self.assertGreater(ocr_res.confidence, 0.80)


if __name__ == "__main__":
    unittest.main()
