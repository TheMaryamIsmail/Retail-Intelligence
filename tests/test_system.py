"""
Automated test suite for the Retail Intelligence Multi-Agent AI System.
Compatible with both `pytest -v tests/` and `python3 -m unittest discover -s tests -v`.
"""

from __future__ import annotations

import os
import sys
import unittest

import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(BASE_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from analysis import compute_analytics, load_and_clean_data
from classifier import CATEGORIES, ReviewClassifier
from main import EXAMPLE_QUERIES, INSUFFICIENT_INFO_QUERY, build_system
from rag import RAGPipeline
from rl_router import RLAgentRouter
from train_ml_classifier import TrainedSoftmaxClassifier

DATA_DIR = os.path.join(BASE_DIR, "data")
KB_DIR = os.path.join(BASE_DIR, "Knowledge_Base")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
MODELS_DIR = os.path.join(OUT_DIR, "models")
VECTOR_DB_DIR = os.path.join(OUT_DIR, "vector_db")


class TestTask1DataAndML(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.orders_df, cls.products_df, cls.reviews_df, cls.cleaning = load_and_clean_data(DATA_DIR)
        cls.seed_clf = ReviewClassifier()
        cls.classified_df = cls.seed_clf.classify_dataframe(cls.reviews_df)
        cls.analytics = compute_analytics(cls.orders_df, cls.classified_df)

    def test_deduplication_and_cleanliness(self) -> None:
        self.assertEqual(self.cleaning["orders_raw_rows"], 5015)
        self.assertEqual(self.cleaning["orders_duplicates_removed"], 15)
        self.assertEqual(self.cleaning["orders_clean_rows"], 5000)
        self.assertEqual(self.cleaning["orders_null_values"], 0)
        self.assertEqual(self.cleaning["orphan_review_orders"], 0)

    def test_net_revenue_less_than_gross(self) -> None:
        ov = self.analytics["overall"]
        self.assertGreater(ov["completed_gross_revenue_pkr"], ov["completed_net_revenue_pkr"])
        self.assertAlmostEqual(
            ov["completed_gross_revenue_pkr"] - ov["completed_discount_pkr"],
            ov["completed_net_revenue_pkr"],
            places=2,
        )

    def test_top_product_and_defect_leader(self) -> None:
        ps = self.analytics["product_summary"]
        top_rev = ps.sort_values("net_revenue_pkr", ascending=False).iloc[0]
        top_def = ps.sort_values("defect_complaints", ascending=False).iloc[0]
        self.assertEqual(top_rev["product_name"], "Cooler")
        self.assertEqual(top_def["product_name"], "Earbuds")

    def test_review_classification_categories(self) -> None:
        self.assertEqual(len(self.classified_df), 1200)
        self.assertTrue(set(self.classified_df["predicted_category"].unique()).issubset(set(CATEGORIES)))

    def test_trained_ml_model_loads_and_predicts(self) -> None:
        ml_clf = TrainedSoftmaxClassifier.load(MODELS_DIR)
        label, conf = ml_clf.predict_one("The power button is broken.")
        self.assertEqual(label, "Product Defect")
        self.assertGreater(conf, 0.5)
        self.assertTrue(os.path.exists(os.path.join(MODELS_DIR, "model.pkl")))


class TestTask2RAG(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rag = RAGPipeline(persist_dir=VECTOR_DB_DIR, kb_dir=KB_DIR)

    def test_refund_policy_has_citations(self) -> None:
        res = self.rag.answer_query("What is the company's refund policy?")
        self.assertEqual(res["status"], "answered")
        self.assertTrue(any("Billing_Policy.txt" in c for c in res["citations"]))
        self.assertIn("5-7 business days", res["answer"])

    def test_defective_earbuds_5_days(self) -> None:
        res = self.rag.answer_query("Can a customer replace defective earbuds after five days?")
        self.assertEqual(res["status"], "answered")
        self.assertIn("yes", res["answer"].lower())
        self.assertTrue(len(res["citations"]) >= 1)

    def test_insufficient_information_abstains(self) -> None:
        res = self.rag.answer_query(INSUFFICIENT_INFO_QUERY)
        self.assertEqual(res["status"], "insufficient_information")
        self.assertEqual(res["citations"], [])


class TestTask3MultiAgentAndRL(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.manager, _, _, _, _ = build_system()

    def test_rl_router_loads_and_routes(self) -> None:
        router = RLAgentRouter.load(MODELS_DIR)
        self.assertIn("data_analyst", router.route("Which product generated the highest revenue?"))
        self.assertIn("knowledge", router.route("What is the company's refund policy?"))
        self.assertIn("classification", router.route("Which product received the most defect complaints?"))

    def test_all_six_example_queries_execute(self) -> None:
        for q in EXAMPLE_QUERIES:
            res = self.manager.handle_query(q)
            self.assertTrue(len(res["delegated_agents"]) >= 1)
            self.assertTrue(len(res["final_answer"]) > 20)

    def test_fastapi_endpoints_if_installed(self) -> None:
        try:
            from fastapi.testclient import TestClient
            import app as fastapi_app
        except ImportError:
            self.skipTest("fastapi/httpx not installed in this environment")
        with TestClient(fastapi_app.app) as client:
            r_health = client.get("/health")
            self.assertEqual(r_health.status_code, 200)
            r_home = client.get("/")
            self.assertEqual(r_home.status_code, 200)
            r_ask = client.post("/api/ask", json={"query": "What is the company's refund policy?"})
            self.assertEqual(r_ask.status_code, 200)
            self.assertIn("Billing_Policy.txt", " ".join(r_ask.json().get("citations", [])))


if __name__ == "__main__":
    unittest.main()
