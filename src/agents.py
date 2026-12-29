"""
Task 3: Multi-Agent AI System
Agents:
  1. ManagerAgent        - Understands user queries and delegates tasks
  2. DataAnalystAgent    - Analyzes sales and calculates business metrics (PKR)
  3. ClassificationAgent - Classifies reviews and identifies complaint patterns
  4. KnowledgeAgent      - Retrieves policy & catalog info via RAG with citations
  5. RecommendationAgent - Combines findings into policy-backed business actions
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

import pandas as pd

from classifier import ReviewClassifier
from rag import RAGPipeline


@dataclass
class AgentResult:
    agent_name: str
    summary: str
    data: Dict[str, Any] = field(default_factory=dict)
    citations: List[str] = field(default_factory=list)


class DataAnalystAgent:
    """Computes sales KPIs, revenue after discounts, trends, and product rankings."""

    name = "Data Analyst Agent"

    def __init__(self, analytics: Dict[str, Any]) -> None:
        self.analytics = analytics

    def run(self, query: str) -> AgentResult:
        q = query.lower()
        ps: pd.DataFrame = self.analytics["product_summary"]
        overall = self.analytics["overall"]
        monthly: pd.DataFrame = self.analytics["monthly"]
        city_df: pd.DataFrame = self.analytics["city_summary"]

        top_prod = ps.sort_values("net_revenue_pkr", ascending=False).iloc[0]
        top3 = ps.sort_values("net_revenue_pkr", ascending=False).head(3)

        if "highest revenue" in q or "top product" in q or "best selling" in q:
            summary = (
                f"The product with the highest net revenue (after discounts, Completed orders) is "
                f"**{top_prod['product_name']}** ({top_prod['category']}) generating "
                f"**PKR {top_prod['net_revenue_pkr']:,.0f}** across {int(top_prod['units_sold']):,} units "
                f"({int(top_prod['completed_orders']):,} completed orders; gross PKR {top_prod['gross_revenue_pkr']:,.0f}, "
                f"discounts PKR {top_prod['discount_amount_pkr']:,.0f}).\n"
                f"Top 3 products by net revenue: "
                + ", ".join(
                    f"{r.product_name} (PKR {r.net_revenue_pkr:,.0f})" for _, r in top3.iterrows()
                )
                + "."
            )
        elif "month" in q or "trend" in q:
            best_m = monthly.sort_values("net_revenue_pkr", ascending=False).iloc[0]
            worst_m = monthly.sort_values("net_revenue_pkr", ascending=True).iloc[0]
            summary = (
                f"Across Jan–Jun 2026, total Completed net revenue was "
                f"**PKR {overall['completed_net_revenue_pkr']:,.0f}** "
                f"(gross PKR {overall['completed_gross_revenue_pkr']:,.0f}, "
                f"discounts PKR {overall['completed_discount_pkr']:,.0f}). "
                f"Peak month: **{best_m['month_name']}** (PKR {best_m['net_revenue_pkr']:,.0f}); "
                f"lowest month: **{worst_m['month_name']}** (PKR {worst_m['net_revenue_pkr']:,.0f})."
            )
        elif "city" in q:
            top_c = city_df.iloc[0]
            summary = (
                f"Top city by Completed net revenue is **{top_c['city']}** "
                f"(PKR {top_c['net_revenue_pkr']:,.0f}, {int(top_c['orders'])} orders)."
            )
        else:
            # General business snapshot for multi-agent synthesis
            summary = (
                f"Completed net revenue: **PKR {overall['completed_net_revenue_pkr']:,.0f}** "
                f"({overall['completed_orders_count']:,} orders, return rate {overall['return_rate_pct']}%, "
                f"cancel rate {overall['cancel_rate_pct']}%). "
                f"Highest-revenue product: **{top_prod['product_name']}** "
                f"(PKR {top_prod['net_revenue_pkr']:,.0f}, {int(top_prod['units_sold']):,} units)."
            )

        return AgentResult(
            agent_name=self.name,
            summary=summary,
            data={
                "top_product": top_prod.to_dict(),
                "overall": overall,
                "top3_products": top3[["product_name", "category", "net_revenue_pkr", "units_sold"]].to_dict(orient="records"),
            },
        )


class ClassificationAgent:
    """Classifies customer reviews and identifies complaint hotspots."""

    name = "Classification Agent"

    def __init__(self, analytics: Dict[str, Any], classifier: ReviewClassifier) -> None:
        self.analytics = analytics
        self.classifier = classifier

    def run(self, query: str) -> AgentResult:
        ps: pd.DataFrame = self.analytics["product_summary"]
        rev_dist: pd.DataFrame = self.analytics["review_dist"]
        rev_full: pd.DataFrame = self.analytics["reviews_enriched"]

        by_defect_cnt = ps.sort_values(["defect_complaints", "defect_rate_of_reviews_pct"], ascending=False)
        by_defect_rate = ps.sort_values(["defect_rate_of_reviews_pct", "defect_complaints"], ascending=False)

        top_cnt = by_defect_cnt.iloc[0]
        top_rate = by_defect_rate.iloc[0]

        dist_str = ", ".join(
            f"{r.review_category}: {int(r['count'])} ({r.pct:.1f}%)" for _, r in rev_dist.iterrows()
        )
        top_defect_issues = (
            rev_full[rev_full["predicted_category"] == "Product Defect"]["review_text"]
            .value_counts()
            .head(3)
            .to_dict()
        )

        top3_cnt_str = ", ".join(
            f"{r.product_name} ({int(r.defect_complaints)} defects, {r.defect_rate_of_reviews_pct:.1f}% of reviews)"
            for _, r in by_defect_cnt.head(3).iterrows()
        )
        top3_rate_str = ", ".join(
            f"{r.product_name} ({r.defect_rate_of_reviews_pct:.1f}%, {int(r.defect_complaints)}/{int(r.total_reviews)} reviews)"
            for _, r in by_defect_rate.head(3).iterrows()
        )

        summary = (
            f"Most defect complaints (by count): **{top_cnt['product_name']}** "
            f"({int(top_cnt['defect_complaints'])} complaints, {top_cnt['defect_rate_of_reviews_pct']:.1f}% of its reviews, "
            f"return rate {top_cnt['return_rate_pct']:.1f}%). "
            f"Highest defect complaint rate (% of reviews): **{top_rate['product_name']}** "
            f"({top_rate['defect_rate_of_reviews_pct']:.1f}%, {int(top_rate['defect_complaints'])}/{int(top_rate['total_reviews'])} reviews).\n"
            f"- Top 3 by defect count: {top3_cnt_str}\n"
            f"- Top 3 by defect rate: {top3_rate_str}\n"
            f"- Overall review breakdown (n=1,200): {dist_str}"
        )

        return AgentResult(
            agent_name=self.name,
            summary=summary,
            data={
                "top_defect_by_count": top_cnt[["product_name", "defect_complaints", "defect_rate_of_reviews_pct", "total_reviews", "return_rate_pct"]].to_dict(),
                "top_defect_by_rate": top_rate[["product_name", "defect_complaints", "defect_rate_of_reviews_pct", "total_reviews", "return_rate_pct"]].to_dict(),
                "top3_by_count": by_defect_cnt.head(3)[["product_name", "defect_complaints", "defect_rate_of_reviews_pct", "return_rate_pct", "net_revenue_pkr"]].to_dict(orient="records"),
                "review_distribution": rev_dist.to_dict(orient="records"),
                "top_defect_texts": top_defect_issues,
            },
        )


class KnowledgeAgent:
    """Retrieves grounded policy and catalog information using the RAG pipeline."""

    name = "Knowledge Agent"

    def __init__(self, rag: RAGPipeline) -> None:
        self.rag = rag

    def run(self, query: str) -> AgentResult:
        res = self.rag.answer_query(query, top_k=4, min_score=0.22)
        return AgentResult(
            agent_name=self.name,
            summary=res["answer"],
            data={"status": res["status"], "retrieved_chunks": res["retrieved_chunks"]},
            citations=res["citations"],
        )


class RecommendationAgent:
    """Synthesizes quantitative metrics, complaint patterns, and policies into recommendations."""

    name = "Recommendation Agent"

    def __init__(self, analytics: Dict[str, Any]) -> None:
        self.analytics = analytics

    def run(
        self,
        query: str,
        analyst_res: AgentResult | None,
        cls_res: AgentResult | None,
        kb_res: AgentResult | None,
    ) -> AgentResult:
        ps: pd.DataFrame = self.analytics["product_summary"]
        rev_dist = {r["review_category"]: int(r["count"]) for r in self.analytics["review_dist"].to_dict(orient="records")}

        # Priority score combining defect rate, defect volume, and revenue exposure
        df = ps.copy()
        df["defect_rate_norm"] = df["defect_rate_of_reviews_pct"] / max(df["defect_rate_of_reviews_pct"].max(), 1)
        df["defect_cnt_norm"] = df["defect_complaints"] / max(df["defect_complaints"].max(), 1)
        df["rev_norm"] = df["net_revenue_pkr"] / max(df["net_revenue_pkr"].max(), 1)
        df["priority_score"] = (
            0.40 * df["defect_rate_norm"] + 0.35 * df["defect_cnt_norm"] + 0.25 * df["rev_norm"]
        ).round(3)
        priority = df.sort_values("priority_score", ascending=False).head(3)

        q = query.lower()
        recs = []

        if "investigate first" in q:
            lines = ["Management should investigate these products first (ranked by combined defect rate, defect count, and revenue at risk):"]
            for i, (_, r) in enumerate(priority.iterrows(), 1):
                lines.append(
                    f"{i}. **{r['product_name']}** ({r['category']}) — "
                    f"priority score {r['priority_score']:.3f} | "
                    f"{int(r['defect_complaints'])} defect complaints ({r['defect_rate_of_reviews_pct']:.1f}% of reviews), "
                    f"return rate {r['return_rate_pct']:.1f}%, net revenue PKR {r['net_revenue_pkr']:,.0f}."
                )
            lines.append(
                "\nRecommended action: Run QA batch audits on these SKUs first, because manufacturing defects "
                "reported within 7 days qualify for free replacement under Warranty_Policy.txt."
            )
            summary = "\n".join(lines)
        else:
            p_names = ", ".join(priority["product_name"].tolist())
            recs = [
                f"**Quality Assurance & Warranty Triage ({rev_dist.get('Product Defect', 0)} defect complaints):** "
                f"Prioritize batch inspection for **{p_names}**. Under `Warranty_Policy.txt`, confirmed manufacturing "
                f"defects reported within 7 days require free replacement (repair thereafter within the 6-month Audio / "
                f"12-month standard warranty per `Product_Catalog.txt`), directly driving replacement cost and return risk.",
                f"**Courier & Delivery SLA Enforcement ({rev_dist.get('Delivery', 0)} delivery complaints):** "
                f"Escalate delayed shipments and tracking gaps to courier partners immediately per `Delivery_Policy.txt` "
                f"(SLAs: 2–4 business days for Karachi/Lahore; 3–6 business days for Islamabad/Multan/Peshawar).",
                f"**Billing Reconciliation & Refund Speed ({rev_dist.get('Billing', 0)} billing complaints):** "
                f"Automate duplicate-charge detection using dual transaction references and track refund turnaround "
                f"against the 5–7 business day commitment in `Billing_Policy.txt` (refunds via original payment method).",
                f"**Warehouse Packing Verification ({rev_dist.get('Order Fulfillment', 0)} fulfillment complaints):** "
                f"Add barcode/photo verification before dispatch to prevent wrong items, missing accessories, or empty boxes; "
                f"standardize the 48-hour reporting intake (order ID + photos) per `Order_Fulfillment.txt`.",
            ]
            summary = "\n".join(f"{i}. {r}" for i, r in enumerate(recs, 1))

        citations = list(kb_res.citations) if kb_res else []
        return AgentResult(
            agent_name=self.name,
            summary=summary,
            data={"priority_products": priority[["product_name", "category", "priority_score", "defect_complaints", "defect_rate_of_reviews_pct", "return_rate_pct", "net_revenue_pkr"]].to_dict(orient="records")},
            citations=citations,
        )


class ManagerAgent:
    """Routes queries to appropriate specialist agents and synthesizes final responses."""

    name = "Manager Agent"

    def __init__(
        self,
        analyst: DataAnalystAgent,
        classifier_agent: ClassificationAgent,
        knowledge: KnowledgeAgent,
        recommender: RecommendationAgent,
        rl_router=None,
    ) -> None:
        self.analyst = analyst
        self.classifier_agent = classifier_agent
        self.knowledge = knowledge
        self.recommender = recommender
        self.rl_router = rl_router

    def route(self, query: str) -> List[str]:
        if self.rl_router is not None:
            return self.rl_router.route(query)
        q = query.lower()
        selected: List[str] = []

        needs_data = any(k in q for k in [
            "revenue", "sales", "top product", "highest", "month", "trend",
            "city", "discount", "units", "investigate", "orders",
        ])
        is_policy_eligibility = any(k in q for k in ["can a customer", "eligible", "qualify", "after five days", "after 5 days", "within"])
        needs_cls = (not is_policy_eligibility) and any(k in q for k in [
            "defect", "complaint", "review", "feedback", "classify",
            "investigate", "delivery complaint", "billing complaint",
        ])
        needs_kb = any(k in q for k in [
            "policy", "refund", "warranty", "return", "replace", "earbud",
            "days", "hours", "deliver", "sla", "catalog", "price", "accidental",
            "missing", "recommend", "policies",
        ])
        needs_rec = any(k in q for k in [
            "recommend", "investigate", "improve", "strategy", "action",
            "should management", "what should",
        ])

        if needs_data:
            selected.append("data_analyst")
        if needs_cls:
            selected.append("classification")
        if needs_kb:
            selected.append("knowledge")
        if needs_rec:
            selected.append("recommendation")

        # Fallback: ask Knowledge Agent first for general/unrecognized queries
        if not selected:
            selected.append("knowledge")

        return selected

    def handle_query(self, query: str) -> Dict[str, Any]:
        plan = self.route(query)
        trace: List[Dict[str, Any]] = []

        analyst_res = classifier_res = kb_res = rec_res = None

        if "data_analyst" in plan:
            analyst_res = self.analyst.run(query)
            trace.append({"agent": analyst_res.agent_name, "summary": analyst_res.summary, "citations": []})

        if "classification" in plan:
            classifier_res = self.classifier_agent.run(query)
            trace.append({"agent": classifier_res.agent_name, "summary": classifier_res.summary, "citations": []})

        if "knowledge" in plan:
            kb_res = self.knowledge.run(query)
            trace.append({"agent": kb_res.agent_name, "summary": kb_res.summary, "citations": kb_res.citations})

        if "recommendation" in plan:
            rec_res = self.recommender.run(query, analyst_res, classifier_res, kb_res)
            trace.append({"agent": rec_res.agent_name, "summary": rec_res.summary, "citations": rec_res.citations})

        # Compose unified answer
        sections = []
        if rec_res:
            sections.append(rec_res.summary)
            if analyst_res and "investigate" in query.lower():
                sections.append("\n**Supporting Sales Context:**\n" + analyst_res.summary)
            if classifier_res:
                sections.append("\n**Supporting Complaint Data:**\n" + classifier_res.summary)
            if kb_res and kb_res.data.get("status") == "answered":
                sections.append("\n**Relevant Policy Basis:**\n" + kb_res.summary)
        else:
            for step in trace:
                sections.append(step["summary"])

        all_citations = []
        for step in trace:
            for c in step["citations"]:
                if c not in all_citations:
                    all_citations.append(c)

        return {
            "query": query,
            "delegated_agents": [t["agent"] for t in trace],
            "final_answer": "\n\n".join(sections),
            "citations": all_citations,
            "agent_trace": trace,
        }
