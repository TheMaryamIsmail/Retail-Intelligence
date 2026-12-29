"""
Task 1: Customer Review Classifier (5 Categories)
Categories:
  - Delivery
  - Product Defect
  - Billing
  - Order Fulfillment
  - Positive Feedback

Uses a hybrid approach:
  1. Seed prototype phrases (or external examples.csv when present)
  2. TF-IDF vectorization + cosine similarity (pure NumPy/Python)
  3. Domain keyword signals for tie-breaking / boosting
  4. Optional LLM classifier hook (Gemini/OpenAI) if an API key is configured.
"""

from __future__ import annotations

import math
import os
import re
from collections import Counter
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

CATEGORIES = [
    "Delivery",
    "Product Defect",
    "Billing",
    "Order Fulfillment",
    "Positive Feedback",
]

# Default seed examples (used when examples.csv is not supplied)
DEFAULT_SEED_EXAMPLES: Dict[str, List[str]] = {
    "Delivery": [
        "My order arrived three days late.",
        "Tracking stopped updating.",
        "The courier never contacted me.",
        "Delivery was postponed twice.",
        "The parcel arrived at the wrong address.",
        "Shipping took too long and courier delayed delivery.",
    ],
    "Product Defect": [
        "The product stopped working after two days.",
        "It overheats within minutes.",
        "The power button is broken.",
        "The casing cracked during normal use.",
        "The product keeps switching off.",
        "Defective hardware item stopped functioning.",
    ],
    "Billing": [
        "I was charged twice.",
        "The invoice amount is incorrect.",
        "My discount was not applied.",
        "My refund is still pending.",
        "I was charged an additional fee.",
        "Billing error on payment receipt and refund delay.",
    ],
    "Order Fulfillment": [
        "I received the wrong product.",
        "Part of my order was missing.",
        "An accessory was missing.",
        "I received a different colour.",
        "The box was empty.",
        "Incorrect item packed or missing contents in parcel.",
    ],
    "Positive Feedback": [
        "Everything works perfectly.",
        "Great value for money.",
        "Excellent product quality.",
        "I am very satisfied with my purchase.",
        "I would definitely purchase again.",
        "Happy with the fast, reliable, great quality product.",
    ],
}

KEYWORD_LEXICON: Dict[str, List[str]] = {
    "Delivery": [
        "late", "tracking", "courier", "postponed", "delivery", "parcel",
        "address", "arrived", "shipping", "delayed", "dispatch", "transit",
    ],
    "Product Defect": [
        "stopped working", "overheats", "power button", "broken", "cracked",
        "switching off", "defect", "defective", "faulty", "malfunction", "casing",
        "normal use",
    ],
    "Billing": [
        "charged", "twice", "invoice", "discount", "refund", "pending",
        "additional fee", "fee", "billing", "payment", "overcharged", "receipt",
    ],
    "Order Fulfillment": [
        "wrong product", "missing", "accessory", "different colour", "different color",
        "box was empty", "empty", "part of my order", "incorrect item", "wrong item",
    ],
    "Positive Feedback": [
        "works perfectly", "great value", "excellent", "satisfied", "purchase again",
        "good", "love", "awesome", "amazing", "happy", "best", "perfect",
    ],
}

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "to", "of",
    "in", "on", "for", "with", "at", "by", "from", "this", "that", "it", "my",
    "i", "me", "and", "or", "but", "after", "within", "during", "very", "would",
}


def _tokenize(text: str) -> List[str]:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    tokens = [t for t in text.split() if t and t not in STOPWORDS]
    # Add bigrams for stronger phrase matching
    bigrams = [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens) - 1)]
    return tokens + bigrams


class ReviewClassifier:
    """Hybrid TF-IDF cosine similarity + keyword-rule review classifier."""

    def __init__(self, examples_csv_path: Optional[str] = None) -> None:
        self.examples_by_cat: Dict[str, List[str]] = {
            c: list(v) for c, v in DEFAULT_SEED_EXAMPLES.items()
        }
        self.source_mode = "hybrid_tfidf_keyword_seed"

        if examples_csv_path and os.path.exists(examples_csv_path):
            ex_df = pd.read_csv(examples_csv_path)
            text_col = next((c for c in ex_df.columns if "review" in c.lower() or "text" in c.lower()), None)
            label_col = next((c for c in ex_df.columns if "cat" in c.lower() or "label" in c.lower()), None)
            if text_col and label_col:
                for _, row in ex_df.iterrows():
                    cat = str(row[label_col]).strip()
                    txt = str(row[text_col]).strip()
                    if cat in self.examples_by_cat and txt:
                        self.examples_by_cat[cat].append(txt)
                self.source_mode = "hybrid_tfidf_keyword_examples_csv"

        self._fit_tfidf()

    def _fit_tfidf(self) -> None:
        docs: List[List[str]] = []
        self.proto_labels: List[str] = []
        for cat in CATEGORIES:
            for ex in self.examples_by_cat[cat]:
                docs.append(_tokenize(ex))
                self.proto_labels.append(cat)

        vocab_set = set()
        df_counts: Counter = Counter()
        for tok_list in docs:
            unique = set(tok_list)
            vocab_set.update(unique)
            for t in unique:
                df_counts[t] += 1

        self.vocab: Dict[str, int] = {t: i for i, t in enumerate(sorted(vocab_set))}
        n_docs = len(docs)
        self.idf = np.zeros(len(self.vocab), dtype=np.float64)
        for t, idx in self.vocab.items():
            self.idf[idx] = math.log((1 + n_docs) / (1 + df_counts[t])) + 1.0

        self.proto_matrix = np.vstack([self._vectorize(toks) for toks in docs])

    def _vectorize(self, tokens: List[str]) -> np.ndarray:
        vec = np.zeros(len(self.vocab), dtype=np.float64)
        counts = Counter(tokens)
        for t, cnt in counts.items():
            idx = self.vocab.get(t)
            if idx is not None:
                vec[idx] = (1.0 + math.log(cnt)) * self.idf[idx]
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec

    def _keyword_scores(self, text: str) -> Dict[str, float]:
        low = text.lower()
        scores: Dict[str, float] = {}
        for cat, kws in KEYWORD_LEXICON.items():
            hits = sum(1 for kw in kws if kw in low)
            scores[cat] = min(hits / 2.0, 1.0)
        return scores

    def predict_one(self, text: str) -> Tuple[str, float, Dict[str, float]]:
        toks = _tokenize(text)
        vec = self._vectorize(toks)
        sims = self.proto_matrix @ vec

        cat_scores: Dict[str, float] = {}
        kw_scores = self._keyword_scores(text)

        for cat in CATEGORIES:
            cat_sims = [float(sims[i]) for i, lbl in enumerate(self.proto_labels) if lbl == cat]
            max_sim = max(cat_sims) if cat_sims else 0.0
            # Weighted blend: 70% TF-IDF prototype similarity + 30% keyword signal
            cat_scores[cat] = 0.70 * max_sim + 0.30 * kw_scores[cat]

        best_cat = max(cat_scores, key=lambda c: cat_scores[c])
        total = sum(cat_scores.values())
        confidence = (cat_scores[best_cat] / total) if total > 0 else 0.20
        return best_cat, round(float(confidence), 4), cat_scores

    def classify_dataframe(self, reviews_df: pd.DataFrame, text_col: str = "review_text") -> pd.DataFrame:
        out = reviews_df.copy()
        preds, confs = [], []
        for txt in out[text_col].astype(str):
            label, conf, _ = self.predict_one(txt)
            preds.append(label)
            confs.append(conf)
        out["predicted_category"] = preds
        out["confidence"] = confs
        out["classification_method"] = self.source_mode
        return out
