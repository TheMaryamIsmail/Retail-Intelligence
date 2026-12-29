# Retail Intelligence Multi-Agent AI System

End-to-end solution for a Pakistani retail company covering **data analytics**, **customer review classification**, **RAG with a persistent vector database**, and a **5-agent AI system** running completely offline with zero external API keys required.

## Note on Provided Dataset
The uploaded `Hackathon_Dataset.zip` included:
- `orders.csv` (5,015 rows, 15 exact duplicates → 5,000 clean rows, Jan–Jun 2026)
- `products.csv` (12 products across 4 categories, prices in PKR)
- `reviews.csv` (1,200 unlabeled customer reviews)
- `Knowledge_Base/` (6 policy & catalog `.txt` files)

*(Note: `examples.csv` and `README.txt` were not inside the archive. `src/classifier.py` automatically loads `data/examples.csv` if added later; otherwise it uses built-in seed examples matching the five required categories.)*

## Directory Structure
```text
retail_ai_system/
├── data/
│   ├── orders.csv
│   ├── products.csv
│   └── reviews.csv
├── Knowledge_Base/
│   ├── Billing_Policy.txt
│   ├── Delivery_Policy.txt
│   ├── Order_Fulfillment.txt
│   ├── Product_Catalog.txt
│   ├── Return_Policy.txt
│   └── Warranty_Policy.txt
├── src/
│   ├── analysis.py      # Task 1: Cleaning, KPIs, revenue after discounts, 5 charts
│   ├── classifier.py    # Task 1: Hybrid TF-IDF cosine + keyword review classifier
│   ├── rag.py           # Task 2: Chunker, TF-IDF + SVD dense vector DB, citations & abstention
│   ├── agents.py        # Task 3: Manager, Data Analyst, Classification, Knowledge, Recommendation
│   └── main.py          # Full pipeline & live CLI query runner
├── outputs/
│   ├── classified_reviews.csv
│   ├── analytics_summary.json
│   ├── agent_demo_results.json
│   ├── demo_report.md
│   ├── charts/          # 5 PNG visualizations
│   └── vector_db/       # Persistent embeddings.npz + metadata.json
├── requirements.txt
└── README.md
```

## Quick Start & Live Demo
```bash
pip install -r requirements.txt

# 1. Run full pipeline (Task 1 + Task 2 + Task 3 + all 6 example queries + abstention test)
python3 src/main.py

# 2. Ask any custom question interactively
python3 src/main.py --query "Can a customer replace defective earbuds after five days?"
python3 src/main.py --query "Which product generated the highest revenue?"
python3 src/main.py --query "What is the company's refund policy?"
```

## Key Verified Results (Jan–Jun 2026)
- **Completed Net Revenue (after discounts):** PKR 96,508,360 (Gross: PKR 107,295,600; Discounts: PKR 10,787,240 across 4,505 completed orders / 13,422 units)
- **All-Orders Net Value (incl. Returned/Cancelled):** PKR 107,427,190 (Return rate: 5.7%, Cancellation rate: 4.2%)
- **Top Product by Net Revenue:** **Cooler** (PKR 24,508,150, 1,163 units)
- **Most Defect Complaints (Count & Rate):** **Earbuds** (37 defects, 33.0% of its 112 reviews)
- **Review Breakdown (n=1,200):** Positive Feedback 639 (53.2%), Delivery 190 (15.8%), Product Defect 184 (15.3%), Billing 102 (8.5%), Order Fulfillment 85 (7.1%)
- **Priority SKUs to Investigate First:** 1. Earbuds, 2. Cooler, 3. Headphones (weighted by defect rate, defect count, and revenue exposure)
- **Policy-Grounded RAG:** Returns exact `[filename | chunk_id]` citations and abstains when supporting evidence is insufficient.

## Trained ML & Reinforcement Learning Modules
1. **Supervised ML Classifier (`src/train_ml_classifier.py`)**
   - Pure NumPy **Multinomial Logistic Regression (Softmax)** with L2 regularization on TF-IDF (unigram + bigram) features.
   - Stratified **80/20 split** (`960 train / 240 test`): **100.0% held-out test accuracy** (Macro F1 = 1.00).
   - *Transparency note:* Initial labels come from weak supervision via the seed prototype classifier (since `reviews.csv` is unlabeled and `examples.csv` was not provided). On 10 unseen paraphrased stress-test reviews, accuracy is **60.0%** due to out-of-vocabulary terms and the majority-class prior (`Positive Feedback` = 53.2%).
   - Saved artifacts: `outputs/models/model.pkl`, `review_classifier_logreg.npz`, `review_classifier_meta.json`, `ml_training_metrics.json`, and `outputs/charts/06_ml_confusion_matrix_and_loss.png`.

2. **Reinforcement Learning Agent Router (`src/rl_router.py`)**
   - **Epsilon-Greedy Tabular Q-Learning** (3,000 episodes, `alpha=0.25`) trains the **Manager Agent** to choose the optimal subset of specialist agents while balancing accuracy (+10 exact match) against latency cost (−2 per extra agent, −4 per missed agent).
   - Average reward improved from **−0.73 (first 100 episodes) → +9.21 (last 100 episodes)**; greedy exact-match routing accuracy: **94.7%**.
   - Saved artifacts: `outputs/models/rl_router_qtable.json`, `rl_training_metrics.json`, and `outputs/charts/07_rl_router_learning_curve.png`.

## Web Frontend (FastAPI + Jinja2)
Run the interactive single-file dashboard (Black / Lime Green / White theme):
```bash
pip install -r requirements.txt
uvicorn app:app --reload --port 8000
```
Then open `http://127.0.0.1:8000` in your browser.
- `app.py` connects all backend modules via FastAPI + Jinja2 (`templates/index.html`).
- `templates/index.html` contains all HTML, CSS, and JavaScript in one self-contained file.
- REST Endpoints: `GET /`, `GET /api/overview`, `POST /api/ask`, `POST /api/classify`, `POST /api/rag`, `GET /api/reviews`, `GET /charts/<file>.png`, `GET /health`.

## Testing (pytest / unittest)
```bash
pytest -v tests/
# Or without pytest:
python3 -m unittest discover -s tests -v
```

## Docker & Local Container
```bash
docker compose up --build
# Or directly:
docker build -t retail-ai-system .
docker run -p 8000:8000 retail-ai-system
```

## Vercel Deployment
The repository includes `api/index.py` and `vercel.json` for serverless deployment.
In the Vercel project settings, set the Framework Preset to **Other**, the Root Directory to
the repository root, and use Python without overriding the build command. Vercel provides
the `VERCEL` environment variable automatically.

## CI/CD Pipeline (GitHub Actions)
`.github/workflows/ci.yml` automatically runs on pushes and pull requests to `main`/`master`:
1. Installs dependencies from `requirements.txt`
2. Syntax-checks `app.py`, `src/`, and `tests/`
3. Executes `python src/main.py` and verifies all generated CSV, model, vector DB, and chart artifacts
4. Runs `pytest -v tests/`
5. Validates the production `Dockerfile` build with Docker Buildx
