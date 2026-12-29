"""
End-to-End Pipeline & Live Demonstration Runner
Runs Task 1 (Data Analysis + Review Classification + Charts),
Task 2 (RAG + Vector Database), and Task 3 (Multi-Agent System).

Usage:
    python3 src/main.py
    python3 src/main.py --query "Can a customer replace defective earbuds after five days?"
"""

from __future__ import annotations

import argparse
import json
import os
import sys

# Allow direct execution from project root or src/
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from agents import (
    ClassificationAgent,
    DataAnalystAgent,
    KnowledgeAgent,
    ManagerAgent,
    RecommendationAgent,
)
from analysis import compute_analytics, generate_visualizations, load_and_clean_data
from classifier import ReviewClassifier
from rag import RAGPipeline
from rl_router import RLAgentRouter, train_and_save_rl_router
from train_ml_classifier import train_and_save_classifier

BASE_DIR = os.path.dirname(SRC_DIR)
DATA_DIR = os.path.join(BASE_DIR, "data")
KB_DIR = os.path.join(BASE_DIR, "Knowledge_Base")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
CHARTS_DIR = os.path.join(OUT_DIR, "charts")
VECTOR_DB_DIR = os.path.join(OUT_DIR, "vector_db")

EXAMPLE_QUERIES = [
    "Which product generated the highest revenue?",
    "Which product received the most defect complaints?",
    "What is the company's refund policy?",
    "Which products should management investigate first?",
    "Can a customer replace defective earbuds after five days?",
    "Analyze customer complaints and recommend improvements based on company policies.",
]

INSUFFICIENT_INFO_QUERY = "What is the company's international customs and air-freight tariff policy for exports to Europe?"


def build_system(write_artifacts: bool = True):
    os.makedirs(OUT_DIR, exist_ok=True)

    # Task 1: Load & clean
    orders_df, products_df, reviews_df, cleaning_report = load_and_clean_data(DATA_DIR)

    # Task 1: Classify reviews (auto-loads examples.csv if present)
    examples_path = os.path.join(DATA_DIR, "examples.csv")
    clf = ReviewClassifier(examples_csv_path=examples_path if os.path.exists(examples_path) else None)
    classified_df = clf.classify_dataframe(reviews_df, text_col="review_text")

    # Enrich classified CSV with order/product context for easy grading & review
    classified_export = classified_df.merge(
        orders_df[["order_id", "order_date", "city", "channel", "status", "product_id", "product_name", "category"]],
        on="order_id",
        how="left",
    ).rename(columns={"category": "product_category"})
    classified_export["order_date"] = classified_export["order_date"].dt.strftime("%Y-%m-%d")
    classified_csv_path = os.path.join(OUT_DIR, "classified_reviews.csv")
    if write_artifacts:
        classified_export.to_csv(classified_csv_path, index=False)

    # Task 1: Compute analytics & charts
    analytics = compute_analytics(orders_df, classified_df)
    if write_artifacts:
        chart_paths = generate_visualizations(analytics, CHARTS_DIR)
    else:
        chart_paths = [
            os.path.join(CHARTS_DIR, name)
            for name in sorted(os.listdir(CHARTS_DIR))
            if name.endswith(".png")
        ] if os.path.exists(CHARTS_DIR) else []

    # Save structured analytics summary JSON
    summary_payload = {
        "cleaning_report": cleaning_report,
        "overall": analytics["overall"],
        "product_summary": analytics["product_summary"].to_dict(orient="records"),
        "monthly": analytics["monthly"].to_dict(orient="records"),
        "city_summary": analytics["city_summary"].to_dict(orient="records"),
        "category_summary": analytics["category_summary"].to_dict(orient="records"),
        "channel_summary": analytics["channel_summary"].to_dict(orient="records"),
        "review_dist": analytics["review_dist"].to_dict(orient="records"),
        "city_delivery": analytics["city_delivery"].to_dict(orient="records"),
        "charts_generated": [os.path.relpath(p, BASE_DIR) for p in chart_paths],
    }
    if write_artifacts:
        with open(os.path.join(OUT_DIR, "analytics_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary_payload, f, indent=2)

    # Task 2: Build RAG & persistent Vector DB
    rag = RAGPipeline(
        persist_dir=VECTOR_DB_DIR,
        kb_dir=KB_DIR if write_artifacts else None,
    )

    # Task 1 (ML): Train & save Multinomial Logistic Regression classifier
    models_dir = os.path.join(OUT_DIR, "models")
    if write_artifacts:
        train_and_save_classifier(
            classified_csv=classified_csv_path,
            model_dir=models_dir,
            chart_path=os.path.join(CHARTS_DIR, "06_ml_confusion_matrix_and_loss.png"),
        )

    # Task 3 (RL): Train & load Epsilon-Greedy Q-Learning Manager Agent Router
    if write_artifacts:
        train_and_save_rl_router(
            model_dir=models_dir,
            chart_path=os.path.join(CHARTS_DIR, "07_rl_router_learning_curve.png"),
        )
    rl_router = RLAgentRouter.load(models_dir)

    # Task 3: Assemble Multi-Agent System (powered by RL Q-Table router)
    manager = ManagerAgent(
        analyst=DataAnalystAgent(analytics),
        classifier_agent=ClassificationAgent(analytics, clf),
        knowledge=KnowledgeAgent(rag),
        recommender=RecommendationAgent(analytics),
        rl_router=rl_router,
    )
    return manager, analytics, cleaning_report, rag, chart_paths


def write_demo_report(manager: ManagerAgent, analytics: dict, cleaning_report: dict, rag: RAGPipeline) -> str:
    results = []
    for q in EXAMPLE_QUERIES:
        results.append(manager.handle_query(q))
    abstention_res = manager.handle_query(INSUFFICIENT_INFO_QUERY)

    with open(os.path.join(OUT_DIR, "agent_demo_results.json"), "w", encoding="utf-8") as f:
        json.dump({"example_queries": results, "insufficient_info_test": abstention_res}, f, indent=2)

    # Build readable Markdown report
    ov = analytics["overall"]
    ps = analytics["product_summary"]
    lines = [
        "# Retail Intelligence AI System — End-to-End Execution & Demo Report",
        "",
        "## Task 1 — Data Cleaning & Sales Overview",
        f"- **Orders cleaned:** {cleaning_report['orders_raw_rows']:,} raw → {cleaning_report['orders_duplicates_removed']} exact duplicates removed → **{cleaning_report['orders_clean_rows']:,}** unique orders ({cleaning_report['date_min']} to {cleaning_report['date_max']}).",
        f"- **Order statuses:** {cleaning_report['status_counts']}",
        f"- **Missing values:** {cleaning_report['orders_null_values']} in orders, {cleaning_report['reviews_null_values']} in reviews.",
        f"- **Completed gross revenue:** PKR {ov['completed_gross_revenue_pkr']:,.0f}",
        f"- **Discounts applied (completed):** PKR {ov['completed_discount_pkr']:,.0f} (avg {ov['avg_discount_pct_completed']:.2f}%)",
        f"- **Completed net revenue (after discounts):** **PKR {ov['completed_net_revenue_pkr']:,.0f}** across {ov['completed_orders_count']:,} completed orders ({ov['completed_units_sold']:,} units).",
        f"- **All-orders net order value (incl. returned/cancelled):** PKR {ov['all_orders_net_revenue_pkr']:,.0f}",
        f"- **Return rate:** {ov['return_rate_pct']}% | **Cancellation rate:** {ov['cancel_rate_pct']}%",
        "",
        "### Product Performance & Defect Rates",
        "| Product | Category | Units Sold | Net Revenue (PKR) | Reviews | Defect Count | Defect Rate (% of Reviews) | Return Rate (%) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in ps.iterrows():
        lines.append(
            f"| {r['product_name']} | {r['category']} | {int(r['units_sold']):,} | "
            f"{r['net_revenue_pkr']:,.0f} | {int(r['total_reviews'])} | {int(r['defect_complaints'])} | "
            f"{r['defect_rate_of_reviews_pct']:.1f}% | {r['return_rate_pct']:.1f}% |"
        )

    lines.extend([
        "",
        "## Task 2 — Vector Database Summary",
        f"- **Total indexed chunks:** {len(rag.db.chunks)}",
        f"- **Vocabulary size:** {len(rag.db.vocab)} normalized terms",
        f"- **Embedding store:** `outputs/vector_db/embeddings.npz` + `outputs/vector_db/metadata.json`",
        "",
        "## Task 3 — Multi-Agent Live Demo Transcript (All 6 Example Queries)",
    ])

    for i, res in enumerate(results, 1):
        lines.extend([
            "",
            f"### Q{i}: {res['query']}",
            f"**Delegated Agents:** {', '.join(res['delegated_agents'])}",
            "",
            res["final_answer"],
        ])
        if res["citations"]:
            lines.append("")
            lines.append("**Citations:** " + "; ".join(res["citations"]))

    lines.extend([
        "",
        "### Insufficient-Information Test (RAG Abstention Guard)",
        f"**Query:** {abstention_res['query']}",
        f"**Delegated Agents:** {', '.join(abstention_res['delegated_agents'])}",
        "",
        abstention_res["final_answer"],
    ])

    report_path = os.path.join(OUT_DIR, "demo_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return report_path


def main():
    parser = argparse.ArgumentParser(description="Run the Retail Intelligence Multi-Agent AI System.")
    parser.add_argument("--query", type=str, default=None, help="Run a single custom query through the Manager Agent.")
    args = parser.parse_args()

    manager, analytics, cleaning_report, rag, chart_paths = build_system()

    if args.query:
        res = manager.handle_query(args.query)
        print(f"\nQuery: {res['query']}")
        print(f"Delegated Agents: {', '.join(res['delegated_agents'])}")
        print("\nAnswer:\n" + res["final_answer"])
        if res["citations"]:
            print("\nCitations:")
            for c in res["citations"]:
                print(f"  - {c}")
    else:
        report_path = write_demo_report(manager, analytics, cleaning_report, rag)
        print("Pipeline completed successfully.")
        print(f"- Classified reviews: {os.path.join(OUT_DIR, 'classified_reviews.csv')}")
        print(f"- Charts ({len(chart_paths)}): {CHARTS_DIR}")
        print(f"- Vector DB: {VECTOR_DB_DIR}")
        print(f"- Demo report: {report_path}")


if __name__ == "__main__":
    main()
