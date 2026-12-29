"""
Task 1: Data Cleaning, Exploratory Data Analysis & Visualizations
Handles:
  - Deduplication of orders.csv (5,015 -> 5,000 rows)
  - Revenue calculation after discounts (PKR)
  - Top-performing products (Completed net revenue & units)
  - Monthly sales trends (Jan - Jun 2026)
  - City & channel breakdown across 5 Pakistani cities
  - Product defect complaint counts and defect complaint rates
  - Meaningful publication-grade visualizations saved to outputs/charts/
"""

from __future__ import annotations

import os
from typing import Any, Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

# Clean modern palette
PALETTE = {
    "navy": "#1B365D",
    "teal": "#0D7377",
    "amber": "#D97706",
    "coral": "#DC2626",
    "slate": "#475569",
    "green": "#15803D",
    "blue": "#2563EB",
    "purple": "#7C3AED",
    "bg": "#F8FAFC",
}

CAT_COLORS = {
    "Positive Feedback": "#15803D",
    "Delivery": "#2563EB",
    "Product Defect": "#DC2626",
    "Billing": "#D97706",
    "Order Fulfillment": "#7C3AED",
}


def setup_plot_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
    })


def load_and_clean_data(data_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    orders_raw = pd.read_csv(os.path.join(data_dir, "orders.csv"))
    products = pd.read_csv(os.path.join(data_dir, "products.csv"))
    reviews = pd.read_csv(os.path.join(data_dir, "reviews.csv"))

    raw_count = len(orders_raw)
    exact_dupes = int(orders_raw.duplicated().sum())
    orders = orders_raw.drop_duplicates().copy()
    orders["order_date"] = pd.to_datetime(orders["order_date"])
    orders["month"] = orders["order_date"].dt.to_period("M").astype(str)
    orders["month_name"] = orders["order_date"].dt.strftime("%b %Y")

    # Join product metadata
    merged = orders.merge(products, on="product_id", how="left")
    merged["gross_revenue_pkr"] = merged["units"] * merged["price_pkr"]
    merged["discount_amount_pkr"] = merged["gross_revenue_pkr"] * (merged["discount_pct"] / 100.0)
    merged["net_revenue_pkr"] = merged["gross_revenue_pkr"] - merged["discount_amount_pkr"]

    cleaning_report = {
        "orders_raw_rows": raw_count,
        "orders_duplicates_removed": exact_dupes,
        "orders_clean_rows": len(merged),
        "orders_null_values": int(merged.isnull().sum().sum()),
        "products_rows": len(products),
        "reviews_rows": len(reviews),
        "reviews_null_values": int(reviews.isnull().sum().sum()),
        "reviews_duplicates": int(reviews.duplicated().sum()),
        "date_min": str(orders["order_date"].min().date()),
        "date_max": str(orders["order_date"].max().date()),
        "cities": sorted(merged["city"].unique().tolist()),
        "status_counts": merged["status"].value_counts().to_dict(),
        "channel_counts": merged["channel"].value_counts().to_dict(),
        "orphan_review_orders": int((~reviews["order_id"].isin(orders["order_id"])).sum()),
    }
    return merged, products, reviews, cleaning_report


def compute_analytics(orders_df: pd.DataFrame, classified_reviews_df: pd.DataFrame) -> Dict[str, Any]:
    completed = orders_df[orders_df["status"] == "Completed"].copy()

    # Overall revenue summary
    overall = {
        "all_orders_gross_revenue_pkr": float(orders_df["gross_revenue_pkr"].sum()),
        "all_orders_discount_pkr": float(orders_df["discount_amount_pkr"].sum()),
        "all_orders_net_revenue_pkr": float(orders_df["net_revenue_pkr"].sum()),
        "completed_orders_count": int(len(completed)),
        "completed_gross_revenue_pkr": float(completed["gross_revenue_pkr"].sum()),
        "completed_discount_pkr": float(completed["discount_amount_pkr"].sum()),
        "completed_net_revenue_pkr": float(completed["net_revenue_pkr"].sum()),
        "completed_units_sold": int(completed["units"].sum()),
        "avg_discount_pct_completed": float(completed["discount_pct"].mean()),
        "avg_order_value_net_completed": float(completed["net_revenue_pkr"].mean()),
        "return_rate_pct": round(100.0 * (orders_df["status"] == "Returned").mean(), 2),
        "cancel_rate_pct": round(100.0 * (orders_df["status"] == "Cancelled").mean(), 2),
    }

    # Product performance (Completed orders)
    prod_completed = (
        completed.groupby(["product_id", "product_name", "category", "price_pkr"], as_index=False)
        .agg(
            completed_orders=("order_id", "count"),
            units_sold=("units", "sum"),
            gross_revenue_pkr=("gross_revenue_pkr", "sum"),
            discount_amount_pkr=("discount_amount_pkr", "sum"),
            net_revenue_pkr=("net_revenue_pkr", "sum"),
            avg_discount_pct=("discount_pct", "mean"),
        )
    )
    prod_all = (
        orders_df.groupby(["product_id"], as_index=False)
        .agg(
            total_orders=("order_id", "count"),
            returned_orders=("status", lambda s: (s == "Returned").sum()),
            cancelled_orders=("status", lambda s: (s == "Cancelled").sum()),
        )
    )
    prod_all["return_rate_pct"] = (100.0 * prod_all["returned_orders"] / prod_all["total_orders"]).round(2)

    # Enrich reviews with order + product info
    rev_full = classified_reviews_df.merge(
        orders_df[["order_id", "city", "channel", "status", "month", "product_id", "product_name", "category"]],
        on="order_id",
        how="left",
    )

    rev_by_prod = (
        rev_full.groupby("product_id", as_index=False)
        .agg(
            total_reviews=("review_id", "count"),
            defect_complaints=("predicted_category", lambda s: (s == "Product Defect").sum()),
            delivery_complaints=("predicted_category", lambda s: (s == "Delivery").sum()),
            billing_complaints=("predicted_category", lambda s: (s == "Billing").sum()),
            fulfillment_complaints=("predicted_category", lambda s: (s == "Order Fulfillment").sum()),
            positive_reviews=("predicted_category", lambda s: (s == "Positive Feedback").sum()),
        )
    )

    product_summary = (
        prod_completed
        .merge(prod_all, on="product_id", how="left")
        .merge(rev_by_prod, on="product_id", how="left")
    )
    product_summary["defect_rate_of_reviews_pct"] = (
        100.0 * product_summary["defect_complaints"] / product_summary["total_reviews"]
    ).round(2)
    product_summary["defect_rate_of_orders_pct"] = (
        100.0 * product_summary["defect_complaints"] / product_summary["total_orders"]
    ).round(2)
    product_summary["total_complaints"] = (
        product_summary["defect_complaints"]
        + product_summary["delivery_complaints"]
        + product_summary["billing_complaints"]
        + product_summary["fulfillment_complaints"]
    )
    product_summary["complaint_rate_of_reviews_pct"] = (
        100.0 * product_summary["total_complaints"] / product_summary["total_reviews"]
    ).round(2)
    product_summary = product_summary.sort_values("net_revenue_pkr", ascending=False).reset_index(drop=True)

    # Monthly trend (Completed orders)
    monthly = (
        completed.groupby(["month", "month_name"], as_index=False)
        .agg(
            orders=("order_id", "count"),
            units=("units", "sum"),
            gross_revenue_pkr=("gross_revenue_pkr", "sum"),
            discount_amount_pkr=("discount_amount_pkr", "sum"),
            net_revenue_pkr=("net_revenue_pkr", "sum"),
        )
        .sort_values("month")
        .reset_index(drop=True)
    )
    monthly["mom_growth_pct"] = monthly["net_revenue_pkr"].pct_change().mul(100).round(2)

    # City performance (Completed orders)
    city_summary = (
        completed.groupby("city", as_index=False)
        .agg(
            orders=("order_id", "count"),
            units=("units", "sum"),
            gross_revenue_pkr=("gross_revenue_pkr", "sum"),
            net_revenue_pkr=("net_revenue_pkr", "sum"),
        )
        .sort_values("net_revenue_pkr", ascending=False)
        .reset_index(drop=True)
    )

    # Category sales summary
    category_summary = (
        completed.groupby("category", as_index=False)
        .agg(
            orders=("order_id", "count"),
            units=("units", "sum"),
            gross_revenue_pkr=("gross_revenue_pkr", "sum"),
            net_revenue_pkr=("net_revenue_pkr", "sum"),
        )
        .sort_values("net_revenue_pkr", ascending=False)
        .reset_index(drop=True)
    )

    # Channel summary
    channel_summary = (
        completed.groupby("channel", as_index=False)
        .agg(
            orders=("order_id", "count"),
            units=("units", "sum"),
            net_revenue_pkr=("net_revenue_pkr", "sum"),
        )
        .sort_values("net_revenue_pkr", ascending=False)
        .reset_index(drop=True)
    )

    # Review category distribution
    review_dist = (
        rev_full["predicted_category"].value_counts().rename_axis("review_category").reset_index(name="count")
    )
    review_dist["pct"] = (100.0 * review_dist["count"] / len(rev_full)).round(2)

    # Delivery complaints by city
    city_delivery = (
        rev_full.groupby("city", as_index=False)
        .agg(
            total_reviews=("review_id", "count"),
            delivery_complaints=("predicted_category", lambda s: (s == "Delivery").sum()),
            defect_complaints=("predicted_category", lambda s: (s == "Product Defect").sum()),
            billing_complaints=("predicted_category", lambda s: (s == "Billing").sum()),
            fulfillment_complaints=("predicted_category", lambda s: (s == "Order Fulfillment").sum()),
        )
    )
    city_delivery["delivery_complaint_rate_pct"] = (
        100.0 * city_delivery["delivery_complaints"] / city_delivery["total_reviews"]
    ).round(2)

    return {
        "overall": overall,
        "product_summary": product_summary,
        "monthly": monthly,
        "city_summary": city_summary,
        "category_summary": category_summary,
        "channel_summary": channel_summary,
        "review_dist": review_dist,
        "city_delivery": city_delivery,
        "reviews_enriched": rev_full,
    }


def generate_visualizations(analytics: Dict[str, Any], charts_dir: str) -> list[str]:
    os.makedirs(charts_dir, exist_ok=True)
    setup_plot_style()
    saved_paths: list[str] = []

    prod_df = analytics["product_summary"]
    monthly_df = analytics["monthly"]
    city_df = analytics["city_summary"]
    rev_dist = analytics["review_dist"]
    city_del = analytics["city_delivery"]

    # 1. Top Performing Products (Net Revenue vs Gross Revenue after Discounts)
    fig, ax = plt.subplots(figsize=(11, 6))
    p_sorted = prod_df.sort_values("net_revenue_pkr", ascending=True)
    y = np.arange(len(p_sorted))
    h = 0.38
    ax.barh(y + h/2, p_sorted["gross_revenue_pkr"] / 1e6, height=h, color="#94A3B8", label="Gross Revenue")
    bars = ax.barh(y - h/2, p_sorted["net_revenue_pkr"] / 1e6, height=h, color=PALETTE["teal"], label="Net Revenue (After Discounts)")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r.product_name} ({r.category})" for _, r in p_sorted.iterrows()])
    ax.set_xlabel("Revenue (Million PKR)")
    ax.set_title("Product Revenue Performance — Completed Orders (Jan–Jun 2026)")
    ax.legend(loc="lower right", frameon=True)
    for b in bars:
        val = b.get_width()
        ax.text(val + 0.15, b.get_y() + b.get_height()/2, f"PKR {val:.2f}M", va="center", fontsize=8.5, color="#0F172A", fontweight="bold")
    ax.set_xlim(0, p_sorted["gross_revenue_pkr"].max() / 1e6 * 1.18)
    plt.tight_layout()
    p1 = os.path.join(charts_dir, "01_top_products_revenue.png")
    fig.savefig(p1, dpi=180)
    plt.close(fig)
    saved_paths.append(p1)

    # 2. Monthly Sales Trends (Net Revenue + Orders Overlay)
    fig, ax1 = plt.subplots(figsize=(10.5, 5.5))
    x = np.arange(len(monthly_df))
    ax1.bar(x - 0.18, monthly_df["gross_revenue_pkr"] / 1e6, width=0.35, color="#CBD5E1", label="Gross Revenue (M PKR)")
    bars = ax1.bar(x + 0.18, monthly_df["net_revenue_pkr"] / 1e6, width=0.35, color=PALETTE["navy"], label="Net Revenue (M PKR)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(monthly_df["month_name"])
    ax1.set_ylabel("Revenue (Million PKR)", color=PALETTE["navy"])
    ax1.set_ylim(0, monthly_df["gross_revenue_pkr"].max() / 1e6 * 1.25)
    for b in bars:
        val = b.get_height()
        ax1.text(b.get_x() + b.get_width()/2, val + 0.25, f"{val:.2f}M", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=PALETTE["navy"])
    ax2 = ax1.twinx()
    ax2.plot(x, monthly_df["orders"], color=PALETTE["amber"], marker="o", linewidth=2.3, markersize=7, label="Completed Orders")
    ax2.set_ylabel("Completed Orders", color=PALETTE["amber"])
    ax2.set_ylim(0, monthly_df["orders"].max() * 1.35)
    ax2.grid(False)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", ncol=3, frameon=True, fontsize=8.5)
    ax1.set_title("Monthly Sales & Order Volume Trends (Completed Orders, Jan–Jun 2026)")
    plt.tight_layout()
    p2 = os.path.join(charts_dir, "02_monthly_sales_trends.png")
    fig.savefig(p2, dpi=180)
    plt.close(fig)
    saved_paths.append(p2)

    # 3. Customer Review Category Distribution
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.2))
    r_sorted = rev_dist.sort_values("count", ascending=True)
    colors = [CAT_COLORS.get(c, PALETTE["slate"]) for c in r_sorted["review_category"]]
    bars = ax1.barh(r_sorted["review_category"], r_sorted["count"], color=colors)
    for b, pct in zip(bars, r_sorted["pct"]):
        ax1.text(b.get_width() + 10, b.get_y() + b.get_height()/2, f"{int(b.get_width())} ({pct:.1f}%)", va="center", fontsize=9, fontweight="bold")
    ax1.set_xlim(0, r_sorted["count"].max() * 1.25)
    ax1.set_xlabel("Number of Reviews")
    ax1.set_title("Review Classification Counts (n = 1,200)")

    # Right: Stacked complaint mix by city
    cd_sorted = city_del.sort_values("city")
    bottom = np.zeros(len(cd_sorted))
    for col, label in [
        ("defect_complaints", "Product Defect"),
        ("delivery_complaints", "Delivery"),
        ("billing_complaints", "Billing"),
        ("fulfillment_complaints", "Order Fulfillment"),
    ]:
        vals = cd_sorted[col].values
        ax2.bar(cd_sorted["city"], vals, bottom=bottom, color=CAT_COLORS[label], label=label)
        bottom += vals
    ax2.set_ylabel("Number of Complaint Reviews")
    ax2.set_title("Complaint Categories by Pakistani City")
    ax2.legend(loc="upper right", fontsize=8.5, frameon=True)
    plt.tight_layout()
    p3 = os.path.join(charts_dir, "03_review_classification_distribution.png")
    fig.savefig(p3, dpi=180)
    plt.close(fig)
    saved_paths.append(p3)

    # 4. Product Defect Complaint Rate & Volume
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6))
    d_rate = prod_df.sort_values("defect_rate_of_reviews_pct", ascending=True)
    bars1 = ax1.barh(d_rate["product_name"], d_rate["defect_rate_of_reviews_pct"], color=PALETTE["coral"])
    for b, cnt, tot in zip(bars1, d_rate["defect_complaints"], d_rate["total_reviews"]):
        ax1.text(b.get_width() + 0.4, b.get_y() + b.get_height()/2, f"{b.get_width():.1f}% ({cnt}/{tot})", va="center", fontsize=8.5)
    ax1.set_xlim(0, d_rate["defect_rate_of_reviews_pct"].max() * 1.28)
    ax1.set_xlabel("Defect Complaint Rate (% of Product Reviews)")
    ax1.set_title("Product Defect Rate (% of Reviews)")

    d_cnt = prod_df.sort_values("defect_complaints", ascending=True)
    bars2 = ax2.barh(d_cnt["product_name"], d_cnt["defect_complaints"], color=PALETTE["amber"])
    for b, rr in zip(bars2, d_cnt["return_rate_pct"]):
        ax2.text(b.get_width() + 0.4, b.get_y() + b.get_height()/2, f"{int(b.get_width())} (ret: {rr:.1f}%)", va="center", fontsize=8.5)
    ax2.set_xlim(0, d_cnt["defect_complaints"].max() * 1.32)
    ax2.set_xlabel("Total Defect Complaints (Count)")
    ax2.set_title("Defect Complaint Count (w/ Order Return Rate)")
    plt.tight_layout()
    p4 = os.path.join(charts_dir, "04_product_defect_rates.png")
    fig.savefig(p4, dpi=180)
    plt.close(fig)
    saved_paths.append(p4)

    # 5. Revenue by City & Product Category
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.2))
    c_sorted = city_df.sort_values("net_revenue_pkr", ascending=True)
    bars_c = ax1.barh(c_sorted["city"], c_sorted["net_revenue_pkr"] / 1e6, color=PALETTE["teal"])
    for b, o in zip(bars_c, c_sorted["orders"]):
        ax1.text(b.get_width() + 0.2, b.get_y() + b.get_height()/2, f"PKR {b.get_width():.2f}M ({o} ord)", va="center", fontsize=8.5)
    ax1.set_xlim(0, c_sorted["net_revenue_pkr"].max() / 1e6 * 1.32)
    ax1.set_xlabel("Net Revenue (Million PKR)")
    ax1.set_title("Net Revenue by City (Completed Orders)")

    cat_df = analytics["category_summary"].sort_values("net_revenue_pkr", ascending=True)
    bars_cat = ax2.barh(cat_df["category"], cat_df["net_revenue_pkr"] / 1e6, color=PALETTE["navy"])
    for b, u in zip(bars_cat, cat_df["units"]):
        ax2.text(b.get_width() + 0.3, b.get_y() + b.get_height()/2, f"PKR {b.get_width():.2f}M ({u} units)", va="center", fontsize=8.5)
    ax2.set_xlim(0, cat_df["net_revenue_pkr"].max() / 1e6 * 1.34)
    ax2.set_xlabel("Net Revenue (Million PKR)")
    ax2.set_title("Net Revenue by Category (Completed Orders)")
    plt.tight_layout()
    p5 = os.path.join(charts_dir, "05_city_and_category_revenue.png")
    fig.savefig(p5, dpi=180)
    plt.close(fig)
    saved_paths.append(p5)

    return saved_paths
