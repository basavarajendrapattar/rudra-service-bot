"""Tests for Phase 3a: E-Commerce catalog, orders, shipments, access isolation, and policy-driven refunds/cancellations."""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from kb_pipeline import (
    AccessDeniedError,
    AuthContext,
    DEFAULT_ECOMMERCE_ORG_ID,
    KnowledgeBasePipeline,
    PipelineConfig,
    Role,
    SimulatedClock,
)


class CommerceServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.clock = SimulatedClock(datetime(2026, 9, 10, 12, 0, tzinfo=timezone.utc))
        self.cfg = PipelineConfig(
            workspace_dir=Path(self.tmp.name) / "ws",
            maintenance_window_start_utc="00:00",
            maintenance_window_end_utc="00:00",
            require_tokens=False,
        )
        self.pipeline = KnowledgeBasePipeline(config=self.cfg, clock=self.clock)
        self.pipeline.commerce.seed_ecommerce_demo(org_id=DEFAULT_ECOMMERCE_ORG_ID)
        self.cust = AuthContext("customer", Role.CHATBOT_USER, org_id=DEFAULT_ECOMMERCE_ORG_ID)
        self.other_cust = AuthContext("cust-alex", Role.CHATBOT_USER, org_id=DEFAULT_ECOMMERCE_ORG_ID)
        self.op = AuthContext("operator", Role.OPERATOR, org_id=DEFAULT_ECOMMERCE_ORG_ID)

    def tearDown(self) -> None:
        self.pipeline.db.close()
        self.tmp.cleanup()

    def test_product_search_filters_budget_stock_and_category(self) -> None:
        headphones = self.pipeline.commerce.search_products(
            org_id=DEFAULT_ECOMMERCE_ORG_ID, query="wireless noise cancelling headphones"
        )
        self.assertTrue(any(p.sku == "SKU-ANC-700" for p in headphones))

        budget_periph = self.pipeline.commerce.search_products(
            org_id=DEFAULT_ECOMMERCE_ORG_ID,
            category="Peripherals",
            max_price=100.0,
            in_stock_only=True,
        )
        self.assertTrue(all(p.price <= 100.0 and p.stock_qty > 0 for p in budget_periph))
        self.assertTrue(any(p.sku == "SKU-KEY-410" for p in budget_periph))

    def test_order_and_shipment_customer_isolation(self) -> None:
        # Customer sees own order and tracking timeline
        own = self.pipeline.commerce.get_order(
            org_id=DEFAULT_ECOMMERCE_ORG_ID, order_id="ORD-5001", auth=self.cust
        )
        self.assertIsNotNone(own)
        self.assertEqual(own.status, "shipped")
        ship = self.pipeline.commerce.get_shipment(
            org_id=DEFAULT_ECOMMERCE_ORG_ID, order_id="ORD-5001"
        )
        self.assertIsNotNone(ship)
        self.assertEqual(ship.tracking_number, "TRK-998811")

        # Customer cannot view another customer's order (ORD-6100 belongs to cust-alex)
        with self.assertRaises(AccessDeniedError):
            self.pipeline.commerce.get_order(
                org_id=DEFAULT_ECOMMERCE_ORG_ID, order_id="ORD-6100", auth=self.cust
            )

        # Operator in same org can view any customer's order
        op_view = self.pipeline.commerce.get_order(
            org_id=DEFAULT_ECOMMERCE_ORG_ID, order_id="ORD-6100", auth=self.op
        )
        self.assertIsNotNone(op_view)
        self.assertEqual(op_view.customer_id, "cust-alex")

    def test_return_and_cancellation_business_rules(self) -> None:
        # 1. Delivered within 30d & <= $150 -> auto-approved instant refund
        ret_ok = self.pipeline.commerce.request_return_or_refund(
            auth=self.cust, order_id="ORD-5002", reason="Does not fit wrist"
        )
        self.assertEqual(ret_ok.status, "approved")
        updated_5002 = self.pipeline.commerce.get_order(
            org_id=DEFAULT_ECOMMERCE_ORG_ID, order_id="ORD-5002", auth=self.cust
        )
        self.assertEqual(updated_5002.status, "refunded")

        # 2. Delivered > 30d ago (45 days) -> pending_exception_review
        ret_old = self.pipeline.commerce.request_return_or_refund(
            auth=self.cust, order_id="ORD-5004", reason="Changed mind late"
        )
        self.assertEqual(ret_old.status, "pending_exception_review")

        # 3. Over auto-refund limit ($169 > $150) -> pending_agent_review
        ret_high = self.pipeline.commerce.request_return_or_refund(
            auth=self.other_cust, order_id="ORD-6100", reason="Want refund for webcam"
        )
        self.assertEqual(ret_high.status, "pending_agent_review")

        # 4. Self-service cancellation succeeds for 'processing' ORD-5003, blocked for 'shipped' ORD-5001
        c_ok = self.pipeline.commerce.cancel_order(
            auth=self.cust, order_id="ORD-5003", reason="Ordered wrong adapter"
        )
        self.assertTrue(c_ok["cancelled"])
        c_shipped = self.pipeline.commerce.cancel_order(
            auth=self.cust, order_id="ORD-5001", reason="Cancel in transit"
        )
        self.assertFalse(c_shipped["cancelled"])

    def test_extended_multi_item_orders_and_rich_shipment_timelines(self) -> None:
        # Calling seed_ecommerce_demo again is idempotent
        self.pipeline.commerce.seed_ecommerce_demo(org_id=DEFAULT_ECOMMERCE_ORG_ID)

        o5 = self.pipeline.commerce.get_order(org_id=DEFAULT_ECOMMERCE_ORG_ID, order_id="ORD-5005", auth=self.cust)
        o6 = self.pipeline.commerce.get_order(org_id=DEFAULT_ECOMMERCE_ORG_ID, order_id="ORD-5006", auth=self.cust)
        o7 = self.pipeline.commerce.get_order(org_id=DEFAULT_ECOMMERCE_ORG_ID, order_id="ORD-5007", auth=self.cust)
        self.assertIsNotNone(o5)
        self.assertIsNotNone(o6)
        self.assertIsNotNone(o7)
        self.assertEqual(o5.status, "placed")
        self.assertEqual(len(o5.items), 2)
        self.assertEqual(o5.discount, 10.0)
        self.assertEqual(o5.total_amount, 108.5)

        s6 = self.pipeline.commerce.get_shipment(org_id=DEFAULT_ECOMMERCE_ORG_ID, tracking_number="TRK-999120")
        self.assertIsNotNone(s6)
        self.assertEqual(s6.order_id, "ORD-5006")
        self.assertEqual(s6.status, "out_for_delivery")
        self.assertGreaterEqual(len(s6.events), 4)

        self.assertEqual(o7.discount, 12.0)
        self.assertEqual(o7.total_amount, 120.0)
        s1 = self.pipeline.commerce.get_shipment(org_id=DEFAULT_ECOMMERCE_ORG_ID, tracking_number="TRK-998811")
        self.assertGreaterEqual(len(s1.events), 4)


if __name__ == "__main__":
    unittest.main()
