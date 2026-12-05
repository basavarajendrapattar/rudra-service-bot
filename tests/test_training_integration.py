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


if __name__ == "__main__":
    unittest.main()
