"""
Trained Machine Learning Model for Task 1: Multinomial Logistic Regression (Softmax)
Implemented in pure NumPy (zero sklearn dependency) with:
  - TF-IDF feature extraction (unigrams + bigrams)
  - Stratified 80/20 Train/Test split (n=1,200 reviews -> 960 train / 240 test)
  - L2-regularized mini-batch / full-batch gradient descent with cross-entropy loss
  - Evaluation on both held-out test split AND unseen paraphrased stress-test sentences
  - Saved trained weights: outputs/models/review_classifier_logreg.npz + metadata JSON
  - Diagnostic chart: outputs/charts/06_ml_confusion_matrix_and_loss.png

NOTE (for viva/transparency):
Because reviews.csv is unlabeled and examples.csv was not present in the uploaded archive,
initial labels are produced via weak supervision (seed prototype + keyword classifier).
"""

from __future__ import annotations

import json
import math
import os
import pickle
import re
from collections import Counter
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CATEGORIES = [
    "Billing",
    "Delivery",
    "Order Fulfillment",
    "Positive Feedback",
    "Product Defect",
]
CAT_TO_IDX = {c: i for i, c in enumerate(CATEGORIES)}

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "to", "of",
    "in", "on", "for", "with", "at", "by", "from", "this", "that", "it", "my",
    "i", "me", "and", "or", "but", "after", "within", "during", "very", "would",
}

# Unseen paraphrased sentences to test real generalization beyond exact dataset phrases
UNSEEN_STRESS_TEST = [
    ("Money got deducted twice from my card for one order.", "Billing"),
    ("Still waiting for my cashback refund after a week.", "Billing"),
    ("The delivery rider arrived four days behind schedule.", "Delivery"),
    ("Package tracking link is frozen and courier never called.", "Delivery"),
    ("Half of the items were missing inside the sealed parcel.", "Order Fulfillment"),
    ("I ordered black headphones but got a blue speaker instead.", "Order Fulfillment"),
    ("The device won't turn on and heats up dangerously.", "Product Defect"),
    ("Plastic body broke apart on the first day of usage.", "Product Defect"),
    ("Really happy with the build quality and performance.", "Positive Feedback"),
    ("Worth every rupee, works smoothly and will buy again.", "Positive Feedback"),
]


def tokenize(text: str) -> List[str]:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    toks = [t for t in text.split() if t and t not in STOPWORDS]
    bigrams = [f"{toks[i]}_{toks[i+1]}" for i in range(len(toks) - 1)]
    return toks + bigrams


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


class TrainedSoftmaxClassifier:
    """Pure NumPy L2-regularized Multinomial Logistic Regression (TF-IDF features)."""

    def __init__(self, lr: float = 0.8, reg: float = 1e-3, epochs: int = 350) -> None:
        self.lr = lr
        self.reg = reg
        self.epochs = epochs
        self.vocab: Dict[str, int] = {}
        self.idf: np.ndarray | None = None
        self.W: np.ndarray | None = None
        self.b: np.ndarray | None = None
        self.loss_history: List[float] = []
        self.val_acc_history: List[float] = []

    def fit_tfidf(self, texts: List[str]) -> np.ndarray:
        tok_docs = [tokenize(t) for t in texts]
        df_counts: Counter = Counter()
        for toks in tok_docs:
            for t in set(toks):
                df_counts[t] += 1
        self.vocab = {t: i for i, t in enumerate(sorted(df_counts.keys()))}
        n_docs = len(tok_docs)
        self.idf = np.zeros(len(self.vocab), dtype=np.float64)
        for t, idx in self.vocab.items():
            self.idf[idx] = math.log((1 + n_docs) / (1 + df_counts[t])) + 1.0
        return self.transform(texts)

    def transform(self, texts: List[str]) -> np.ndarray:
        X = np.zeros((len(texts), len(self.vocab)), dtype=np.float64)
        for row_i, text in enumerate(texts):
            counts = Counter(tokenize(text))
            for t, cnt in counts.items():
                idx = self.vocab.get(t)
                if idx is not None:
                    X[row_i, idx] = (1.0 + math.log(cnt)) * self.idf[idx]
            norm = np.linalg.norm(X[row_i])
            if norm > 0:
                X[row_i] /= norm
        return X

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray) -> None:
        n_samples, n_features = X_train.shape
        n_classes = len(CATEGORIES)
        rng = np.random.default_rng(42)
        self.W = rng.normal(0.0, 0.01, size=(n_features, n_classes))
        self.b = np.zeros(n_classes, dtype=np.float64)

        y_oh = np.eye(n_classes)[y_train]
        self.loss_history = []
        self.val_acc_history = []

        for _ in range(self.epochs):
            probs = softmax(X_train @ self.W + self.b)
            # Cross-entropy + L2 penalty
            loss = -np.mean(np.sum(y_oh * np.log(np.clip(probs, 1e-12, 1.0)), axis=1))
            loss += 0.5 * self.reg * float(np.sum(self.W * self.W))
            self.loss_history.append(float(loss))

            # Gradients
            grad_logits = (probs - y_oh) / n_samples
            grad_W = X_train.T @ grad_logits + self.reg * self.W
            grad_b = np.sum(grad_logits, axis=0)

            self.W -= self.lr * grad_W
            self.b -= self.lr * grad_b

            val_preds = np.argmax(softmax(X_val @ self.W + self.b), axis=1)
            self.val_acc_history.append(float(np.mean(val_preds == y_val)))

    def predict_proba(self, texts: List[str]) -> np.ndarray:
        X = self.transform(texts)
        return softmax(X @ self.W + self.b)

    def predict_one(self, text: str) -> Tuple[str, float]:
        probs = self.predict_proba([text])[0]
        idx = int(np.argmax(probs))
        return CATEGORIES[idx], round(float(probs[idx]), 4)

    def save(self, model_dir: str) -> str:
        os.makedirs(model_dir, exist_ok=True)
        weights_path = os.path.join(model_dir, "review_classifier_logreg.npz")
        np.savez_compressed(weights_path, W=self.W, b=self.b, idf=self.idf)
        meta_path = os.path.join(model_dir, "review_classifier_meta.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump({"categories": CATEGORIES, "vocab": self.vocab, "lr": self.lr, "reg": self.reg, "epochs": self.epochs}, f, indent=2)
        pkl_path = os.path.join(model_dir, "model.pkl")
        with open(pkl_path, "wb") as f:
            pickle.dump({
                "categories": CATEGORIES,
                "vocab": self.vocab,
                "lr": self.lr,
                "reg": self.reg,
                "epochs": self.epochs,
                "W": self.W,
                "b": self.b,
                "idf": self.idf,
            }, f, protocol=pickle.HIGHEST_PROTOCOL)
        return pkl_path

    @classmethod
    def load(cls, model_dir: str) -> "TrainedSoftmaxClassifier":
        pkl_path = os.path.join(model_dir, "model.pkl")
        if os.path.exists(pkl_path):
            with open(pkl_path, "rb") as f:
                state = pickle.load(f)
            if not isinstance(state, dict) or "W" not in state:
                raise TypeError("model.pkl does not contain a valid classifier state")
            obj = cls(
                lr=state["lr"],
                reg=state["reg"],
                epochs=state["epochs"],
            )
            obj.vocab = state["vocab"]
            obj.W = state["W"]
            obj.b = state["b"]
            obj.idf = state["idf"]
            return obj
        with open(os.path.join(model_dir, "review_classifier_meta.json"), "r", encoding="utf-8") as f:
            meta = json.load(f)
        obj = cls(lr=meta["lr"], reg=meta["reg"], epochs=meta["epochs"])
        obj.vocab = meta["vocab"]
        data = np.load(os.path.join(model_dir, "review_classifier_logreg.npz"))
        obj.W = data["W"]
        obj.b = data["b"]
        obj.idf = data["idf"]
        return obj


def stratified_split(y: np.ndarray, test_ratio: float = 0.2, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    train_idx, test_idx = [], []
    for cls_id in np.unique(y):
        cls_indices = np.where(y == cls_id)[0]
        rng.shuffle(cls_indices)
        n_test = max(1, int(round(len(cls_indices) * test_ratio)))
        test_idx.extend(cls_indices[:n_test].tolist())
        train_idx.extend(cls_indices[n_test:].tolist())
    return np.array(train_idx), np.array(test_idx)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[Dict, np.ndarray]:
    n_cls = len(CATEGORIES)
    cm = np.zeros((n_cls, n_cls), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1

    per_class = {}
    f1s, precs, recs = [], [], []
    for i, cat in enumerate(CATEGORIES):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[cat] = {
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1": round(float(f1), 4),
            "support": int(cm[i, :].sum()),
        }
        precs.append(prec)
        recs.append(rec)
        f1s.append(f1)

    metrics = {
        "accuracy": round(float(np.mean(y_true == y_pred)), 4),
        "macro_precision": round(float(np.mean(precs)), 4),
        "macro_recall": round(float(np.mean(recs)), 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "per_class": per_class,
    }
    return metrics, cm


def plot_training_diagnostics(loss_hist: List[float], val_acc_hist: List[float], cm: np.ndarray, out_path: str) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2))

    # Left: Training Cross-Entropy Loss & Validation Accuracy
    epochs = np.arange(1, len(loss_hist) + 1)
    ax1.plot(epochs, loss_hist, color="#1B365D", linewidth=2.2, label="Train Cross-Entropy Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss", color="#1B365D")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1_r = ax1.twinx()
    ax1_r.plot(epochs, np.array(val_acc_hist) * 100, color="#15803D", linewidth=2.0, linestyle="--", label="Val Accuracy (%)")
    ax1_r.set_ylabel("Validation Accuracy (%)", color="#15803D")
    ax1_r.set_ylim(0, 108)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_r.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right", fontsize=8.5, frameon=True)
    ax1.set_title("ML Classifier Training Curve (Softmax LogReg)")

    # Right: Confusion Matrix
    im = ax2.imshow(cm, cmap="Blues")
    short_labels = ["Billing", "Delivery", "Fulfill.", "Positive", "Defect"]
    ax2.set_xticks(np.arange(len(CATEGORIES)))
    ax2.set_yticks(np.arange(len(CATEGORIES)))
    ax2.set_xticklabels(short_labels, rotation=25, ha="right")
    ax2.set_yticklabels(short_labels)
    ax2.set_xlabel("Predicted Category")
    ax2.set_ylabel("True Category (Weak-Sup.)")
    ax2.set_title("Held-Out Test Confusion Matrix (n = 240)")
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax2.text(j, i, str(cm[i, j]), ha="center", va="center",
                     color="white" if cm[i, j] > thresh else "#0F172A", fontweight="bold")
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def train_and_save_classifier(classified_csv: str, model_dir: str, chart_path: str) -> Dict:
    df = pd.read_csv(classified_csv)
    texts = df["review_text"].astype(str).tolist()
    y = np.array([CAT_TO_IDX[c] for c in df["predicted_category"].astype(str)])

    train_idx, test_idx = stratified_split(y, test_ratio=0.20, seed=42)
    clf = TrainedSoftmaxClassifier(lr=0.8, reg=1e-3, epochs=350)
    X_train = clf.fit_tfidf([texts[i] for i in train_idx])
    X_test = clf.transform([texts[i] for i in test_idx])
    y_train, y_test = y[train_idx], y[test_idx]

    clf.fit(X_train, y_train, X_test, y_test)
    weights_path = clf.save(model_dir)

    test_preds = np.argmax(softmax(X_test @ clf.W + clf.b), axis=1)
    test_metrics, cm = compute_metrics(y_test, test_preds)

    # Unseen paraphrased stress test
    unseen_results = []
    unseen_correct = 0
    for txt, true_cat in UNSEEN_STRESS_TEST:
        pred_cat, conf = clf.predict_one(txt)
        ok = pred_cat == true_cat
        if ok:
            unseen_correct += 1
        unseen_results.append({"text": txt, "true": true_cat, "pred": pred_cat, "confidence": conf, "correct": ok})

    plot_training_diagnostics(clf.loss_history, clf.val_acc_history, cm, chart_path)

    report = {
        "model": "Multinomial Logistic Regression (Softmax, L2-regularized, pure NumPy)",
        "labeling_note": "Weak supervision from hybrid seed classifier (reviews.csv is unlabeled; examples.csv not provided).",
        "train_samples": int(len(train_idx)),
        "test_samples": int(len(test_idx)),
        "final_train_loss": round(clf.loss_history[-1], 5),
        "weights_path": weights_path,
        "test_metrics": test_metrics,
        "unseen_stress_test_accuracy": round(unseen_correct / len(UNSEEN_STRESS_TEST), 4),
        "unseen_stress_test_details": unseen_results,
    }
    with open(os.path.join(model_dir, "ml_training_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


if __name__ == "__main__":
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    res = train_and_save_classifier(
        classified_csv=os.path.join(base, "outputs", "classified_reviews.csv"),
        model_dir=os.path.join(base, "outputs", "models"),
        chart_path=os.path.join(base, "outputs", "charts", "06_ml_confusion_matrix_and_loss.png"),
    )
    print(f"Trained Softmax Classifier saved -> {res['weights_path']}")
    print(f"Held-out Test Accuracy: {res['test_metrics']['accuracy']*100:.2f}% | Macro F1: {res['test_metrics']['macro_f1']:.4f}")
    print(f"Unseen Paraphrase Stress-Test Accuracy: {res['unseen_stress_test_accuracy']*100:.1f}%")
