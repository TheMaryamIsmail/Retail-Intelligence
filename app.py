"""
FastAPI + Jinja2 Web Application for the Retail Intelligence Multi-Agent AI System.
Serves a single-file frontend (templates/index.html) and exposes REST endpoints for:
  - Sales analytics & KPIs (Task 1)
  - Live review classification via trained Softmax LogReg + hybrid classifier (Task 1)
  - Grounded RAG policy Q&A with citations & abstention guard (Task 2)
  - RL-routed 5-Agent Multi-Agent AI System (Task 3)
  - Diagnostic charts served from /charts

Run locally:
    pip install -r requirements.txt
    uvicorn app:app --reload --port 8000
"""

from __future__ import annotations

import json
import os
import sys
from contextlib import asynccontextmanager
from typing import Any, Dict, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(BASE_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from classifier import ReviewClassifier
from main import EXAMPLE_QUERIES, INSUFFICIENT_INFO_QUERY, build_system
from train_ml_classifier import CATEGORIES as ML_CATEGORIES
from train_ml_classifier import TrainedSoftmaxClassifier

OUT_DIR = os.path.join(BASE_DIR, "outputs")
CHARTS_DIR = os.path.join(OUT_DIR, "charts")
MODELS_DIR = os.path.join(OUT_DIR, "models")
TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")

# Application state loaded on startup
STATE: Dict[str, Any] = {}


def _load_json(path: str) -> Dict[str, Any]:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    write_artifacts = not bool(os.getenv("VERCEL"))
    manager, analytics, cleaning_report, rag, chart_paths = build_system(
        write_artifacts=write_artifacts
    )
    seed_clf = ReviewClassifier(
        examples_csv_path=os.path.join(BASE_DIR, "data", "examples.csv")
        if os.path.exists(os.path.join(BASE_DIR, "data", "examples.csv"))
        else None
    )
    ml_clf = TrainedSoftmaxClassifier.load(MODELS_DIR)
    classified_df = pd.read_csv(os.path.join(OUT_DIR, "classified_reviews.csv"))

    STATE["manager"] = manager
    STATE["analytics"] = analytics
    STATE["cleaning_report"] = cleaning_report
    STATE["rag"] = rag
    STATE["seed_clf"] = seed_clf
    STATE["ml_clf"] = ml_clf
    STATE["classified_df"] = classified_df
    STATE["ml_metrics"] = _load_json(os.path.join(MODELS_DIR, "ml_training_metrics.json"))
    STATE["rl_metrics"] = _load_json(os.path.join(MODELS_DIR, "rl_training_metrics.json"))
    STATE["chart_files"] = sorted(
        os.path.basename(p) for p in os.listdir(CHARTS_DIR) if p.endswith(".png")
    ) if os.path.exists(CHARTS_DIR) else []
    yield
    STATE.clear()


app = FastAPI(
    title="Retail Intelligence Multi-Agent AI System",
    description="FastAPI + Jinja2 web interface for sales analytics, review ML classification, RAG, and RL-routed multi-agent AI.",
    version="1.0.0",
    lifespan=lifespan,
)

os.makedirs(CHARTS_DIR, exist_ok=True)
app.mount("/charts", StaticFiles(directory=CHARTS_DIR), name="charts")
templates = Jinja2Templates(directory=TEMPLATES_DIR)


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=600)


class ReviewRequest(BaseModel):
    review_text: str = Field(..., min_length=2, max_length=600)


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    analytics = STATE["analytics"]
    ov = analytics["overall"]
    ps = analytics["product_summary"]
    top_prod = ps.sort_values("net_revenue_pkr", ascending=False).iloc[0]
    top_defect = ps.sort_values("defect_complaints", ascending=False).iloc[0]
    ml_m = STATE["ml_metrics"]
    rl_m = STATE["rl_metrics"]

    chart_meta = [
        {"file": "01_top_products_revenue.png", "title": "Product Revenue (Gross vs Net)"},
        {"file": "02_monthly_sales_trends.png", "title": "Monthly Sales & Order Trends"},
        {"file": "03_review_classification_distribution.png", "title": "Review Categories & City Mix"},
        {"file": "04_product_defect_rates.png", "title": "Defect Rates & Return Risk"},
        {"file": "05_city_and_category_revenue.png", "title": "City & Category Revenue"},
        {"file": "06_ml_confusion_matrix_and_loss.png", "title": "ML Classifier Loss & Confusion Matrix"},
        {"file": "07_rl_router_learning_curve.png", "title": "RL Agent Router Reward Curve"},
    ]
    available_charts = [c for c in chart_meta if c["file"] in STATE.get("chart_files", [])]

    context = {
        "request": request,
        "kpis": {
            "net_revenue_pkr": f"PKR {ov['completed_net_revenue_pkr']:,.0f}",
            "completed_orders": f"{ov['completed_orders_count']:,}",
            "units_sold": f"{ov['completed_units_sold']:,}",
            "return_rate": f"{ov['return_rate_pct']}%",
            "top_product": f"{top_prod['product_name']}",
            "top_product_rev": f"PKR {top_prod['net_revenue_pkr']:,.0f}",
            "top_defect": f"{top_defect['product_name']}",
            "top_defect_info": f"{int(top_defect['defect_complaints'])} defects ({top_defect['defect_rate_of_reviews_pct']:.1f}%)",
            "ml_acc": f"{ml_m.get('test_metrics', {}).get('accuracy', 0) * 100:.1f}%",
            "ml_unseen": f"{ml_m.get('unseen_stress_test_accuracy', 0) * 100:.0f}%",
            "rl_acc": f"{rl_m.get('greedy_exact_match_rate', 0) * 100:.1f}%",
            "rl_reward": f"{rl_m.get('avg_reward_first_100', 0):.2f} → {rl_m.get('avg_reward_last_100', 0):.2f}",
        },
        "example_queries": EXAMPLE_QUERIES,
        "insufficient_query": INSUFFICIENT_INFO_QUERY,
        "products": ps.to_dict(orient="records"),
        "review_dist": analytics["review_dist"].to_dict(orient="records"),
        "charts": available_charts,
        "categories": ML_CATEGORIES,
    }
    return templates.TemplateResponse(request=request, name="index.html", context=context)


@app.get("/health")
async def health():
    return {"status": "ok", "models_loaded": bool(STATE.get("ml_clf") and STATE.get("manager"))}


@app.get("/api/overview")
async def api_overview():
    analytics = STATE["analytics"]
    return JSONResponse({
        "cleaning_report": STATE["cleaning_report"],
        "overall": analytics["overall"],
        "products": analytics["product_summary"].to_dict(orient="records"),
        "monthly": analytics["monthly"].to_dict(orient="records"),
        "cities": analytics["city_summary"].to_dict(orient="records"),
        "review_distribution": analytics["review_dist"].to_dict(orient="records"),
        "ml_metrics": STATE["ml_metrics"],
        "rl_metrics": STATE["rl_metrics"],
    })


@app.post("/api/ask")
async def api_ask(payload: QueryRequest):
    query = payload.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    result = STATE["manager"].handle_query(query)
    return JSONResponse(result)


@app.post("/api/rag")
async def api_rag(payload: QueryRequest):
    query = payload.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    result = STATE["rag"].answer_query(query, top_k=4, min_score=0.22)
    return JSONResponse(result)


@app.post("/api/classify")
async def api_classify(payload: ReviewRequest):
    text = payload.review_text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Review text cannot be empty.")

    ml_clf: TrainedSoftmaxClassifier = STATE["ml_clf"]
    seed_clf: ReviewClassifier = STATE["seed_clf"]

    probs = ml_clf.predict_proba([text])[0]
    ml_idx = int(probs.argmax())
    ml_label = ML_CATEGORIES[ml_idx]
    ml_conf = round(float(probs[ml_idx]), 4)
    prob_map = {cat: round(float(probs[i]), 4) for i, cat in enumerate(ML_CATEGORIES)}

    seed_label, seed_conf, _ = seed_clf.predict_one(text)

    return JSONResponse({
        "review_text": text,
        "ml_model": {
            "name": "Trained Softmax Logistic Regression",
            "predicted_category": ml_label,
            "confidence": ml_conf,
            "probabilities": prob_map,
        },
        "hybrid_seed_model": {
            "name": "Hybrid TF-IDF + Keyword Classifier",
            "predicted_category": seed_label,
            "confidence": seed_conf,
        },
    })


@app.get("/api/reviews")
async def api_reviews(
    category: Optional[str] = Query(default=None),
    product: Optional[str] = Query(default=None),
    limit: int = Query(default=25, ge=1, le=200),
):
    df: pd.DataFrame = STATE["classified_df"].copy()
    if category and category != "All":
        df = df[df["predicted_category"] == category]
    if product and product != "All":
        df = df[df["product_name"] == product]
    return JSONResponse({
        "total_matched": int(len(df)),
        "rows": df.head(limit).to_dict(orient="records"),
    })
