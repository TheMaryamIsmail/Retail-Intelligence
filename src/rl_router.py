"""
Reinforcement Learning Module for Task 3: Q-Learning Contextual Agent Router
Trains the Manager Agent via Epsilon-Greedy Q-Learning (single-step MDP / contextual bandit)
to select the optimal combination of specialist agents for any user query, balancing:
  + Task accuracy / completeness reward (calling every needed agent)
  - Latency / cost penalty (avoiding unnecessary extra agents)

Saved artifacts:
  - outputs/models/rl_router_qtable.json
  - outputs/models/rl_training_metrics.json
  - outputs/charts/07_rl_router_learning_curve.png
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Discrete action space (specialist agent plans)
ACTIONS: List[Tuple[str, ...]] = [
    ("data_analyst",),
    ("classification",),
    ("knowledge",),
    ("data_analyst", "classification"),
    ("data_analyst", "knowledge"),
    ("classification", "knowledge"),
    ("data_analyst", "classification", "recommendation"),
    ("classification", "knowledge", "recommendation"),
    ("data_analyst", "knowledge", "recommendation"),
    ("data_analyst", "classification", "knowledge", "recommendation"),
]

ACTION_LABELS = ["+".join(a) for a in ACTIONS]


def extract_state(query: str) -> str:
    """Maps a natural language query into a compact discrete RL state key."""
    q = query.lower()
    is_policy_elig = any(k in q for k in ["can a customer", "eligible", "qualify", "after five days", "after 5 days", "within"])

    has_sales = int(any(k in q for k in [
        "revenue", "sales", "top product", "highest", "month", "trend",
        "city", "discount", "units", "orders", "investigate",
    ]))
    has_cls = int((not is_policy_elig) and any(k in q for k in [
        "defect", "complaint", "review", "feedback", "classify", "investigate",
    ]))
    has_kb = int(any(k in q for k in [
        "policy", "refund", "warranty", "return", "replace", "earbud",
        "days", "hours", "deliver", "sla", "catalog", "price", "accidental",
        "policies", "tariffs", "export", "missing",
    ]))
    has_rec = int(any(k in q for k in [
        "recommend", "investigate", "improve", "strategy", "should management",
        "what should", "action plan", "audit",
    ]))
    return f"S={has_sales}|C={has_cls}|K={has_kb}|R={has_rec}"


# Curated training environment (query -> ideal agent set)
TRAINING_EPISODES: List[Tuple[str, Tuple[str, ...]]] = [
    ("Which product generated the highest revenue?", ("data_analyst",)),
    ("Show monthly sales trends and total discounts in PKR.", ("data_analyst",)),
    ("Which city produced the most completed orders?", ("data_analyst",)),
    ("What is the top selling product by units?", ("data_analyst",)),
    ("Which product received the most defect complaints?", ("classification",)),
    ("Classify customer reviews and count billing complaints.", ("classification",)),
    ("What is the defect complaint rate across products?", ("classification",)),
    ("What is the company's refund policy?", ("knowledge",)),
    ("Can a customer replace defective earbuds after five days?", ("knowledge",)),
    ("What are the delivery SLAs for Karachi and Peshawar?", ("knowledge",)),
    ("What is the warranty period for audio products?", ("knowledge",)),
    ("What is the policy for international exports to Europe?", ("knowledge",)),
    ("Compare sales revenue and defect complaints for Headphones.", ("data_analyst", "classification")),
    ("Which products have high sales and high complaint counts?", ("data_analyst", "classification")),
    ("Which products should management investigate first?", ("data_analyst", "classification", "recommendation")),
    ("What products should we audit first based on revenue and defects?", ("data_analyst", "classification", "recommendation")),
    ("Analyze customer complaints and recommend improvements based on company policies.", ("classification", "knowledge", "recommendation")),
    ("Review customer complaints and suggest policy-backed fixes.", ("classification", "knowledge", "recommendation")),
    ("Combine sales, complaints, and policies for an executive action plan.", ("data_analyst", "classification", "knowledge", "recommendation")),
]


def compute_reward(chosen: Tuple[str, ...], optimal: Tuple[str, ...]) -> float:
    chosen_s = set(chosen)
    opt_s = set(optimal)
    hits = len(chosen_s & opt_s)
    missed = len(opt_s - chosen_s)
    extra = len(chosen_s - opt_s)

    if chosen_s == opt_s:
        return 10.0
    return 2.5 * hits - 4.0 * missed - 2.0 * extra


class RLAgentRouter:
    """Tabular Q-Learning Manager Agent Router."""

    def __init__(self) -> None:
        self.q_table: Dict[str, List[float]] = {}

    def _ensure_state(self, state: str) -> List[float]:
        if state not in self.q_table:
            self.q_table[state] = [0.0] * len(ACTIONS)
        return self.q_table[state]

    def train(self, episodes: int = 1500, alpha: float = 0.20, seed: int = 42) -> Dict:
        rng = np.random.default_rng(seed)
        rewards_history: List[float] = []
        exact_match_history: List[int] = []

        for ep in range(episodes):
            # Exponential epsilon decay from 0.90 -> 0.05
            epsilon = max(0.05, 0.90 * (0.996 ** ep))
            query, opt_action = TRAINING_EPISODES[int(rng.integers(0, len(TRAINING_EPISODES)))]
            state = extract_state(query)
            q_vals = self._ensure_state(state)

            if rng.random() < epsilon:
                action_idx = int(rng.integers(0, len(ACTIONS)))
            else:
                action_idx = int(np.argmax(q_vals))

            chosen = ACTIONS[action_idx]
            reward = compute_reward(chosen, opt_action)

            # Single-step MDP / contextual bandit Q-learning update
            q_vals[action_idx] += alpha * (reward - q_vals[action_idx])

            rewards_history.append(reward)
            exact_match_history.append(1 if set(chosen) == set(opt_action) else 0)

        # Evaluate greedy learned policy across all training states
        eval_rows = []
        greedy_exact = 0
        for query, opt_action in TRAINING_EPISODES:
            pred_action = self.route(query)
            ok = set(pred_action) == set(opt_action)
            if ok:
                greedy_exact += 1
            eval_rows.append({
                "query": query,
                "state": extract_state(query),
                "optimal": list(opt_action),
                "learned_route": list(pred_action),
                "exact_match": ok,
            })

        return {
            "episodes": episodes,
            "alpha": alpha,
            "final_epsilon": round(max(0.05, 0.90 * (0.996 ** (episodes - 1))), 4),
            "num_states_learned": len(self.q_table),
            "greedy_exact_match_rate": round(greedy_exact / len(TRAINING_EPISODES), 4),
            "rewards_history": rewards_history,
            "exact_match_history": exact_match_history,
            "evaluation_details": eval_rows,
        }

    def route(self, query: str) -> List[str]:
        state = extract_state(query)
        if state in self.q_table:
            best_idx = int(np.argmax(self.q_table[state]))
            return list(ACTIONS[best_idx])
        # Fallback if completely unseen state combination
        out = []
        s_map = dict(part.split("=") for part in state.split("|"))
        if s_map.get("S") == "1":
            out.append("data_analyst")
        if s_map.get("C") == "1":
            out.append("classification")
        if s_map.get("K") == "1":
            out.append("knowledge")
        if s_map.get("R") == "1":
            out.append("recommendation")
        return out if out else ["knowledge"]

    def save(self, model_dir: str) -> str:
        os.makedirs(model_dir, exist_ok=True)
        path = os.path.join(model_dir, "rl_router_qtable.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"actions": [list(a) for a in ACTIONS], "q_table": self.q_table}, f, indent=2)
        return path

    @classmethod
    def load(cls, model_dir: str) -> "RLAgentRouter":
        path = os.path.join(model_dir, "rl_router_qtable.json")
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        obj = cls()
        obj.q_table = data["q_table"]
        return obj


def plot_rl_learning_curve(rewards: List[float], exact_hits: List[int], out_path: str, window: int = 50) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    eps = np.arange(1, len(rewards) + 1)

    r_ma = np.convolve(rewards, np.ones(window) / window, mode="valid")
    ax1.plot(eps[window - 1:], r_ma, color="#0D7377", linewidth=2.2, label=f"{window}-Episode Moving Avg Reward")
    ax1.axhline(10.0, color="#15803D", linestyle="--", linewidth=1.2, label="Optimal Reward (+10)")
    ax1.set_xlabel("Training Episode")
    ax1.set_ylabel("Reward")
    ax1.set_title("RL Router Reward Curve (Epsilon-Greedy Q-Learning)")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="lower right", fontsize=8.5, frameon=True)

    acc_ma = np.convolve(exact_hits, np.ones(window) / window, mode="valid") * 100.0
    ax2.plot(eps[window - 1:], acc_ma, color="#1B365D", linewidth=2.2, label=f"{window}-Episode Exact Match %")
    ax2.set_xlabel("Training Episode")
    ax2.set_ylabel("Exact Optimal Routing (%)")
    ax2.set_ylim(0, 108)
    ax2.set_title("Manager Agent Routing Accuracy Over Episodes")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="lower right", fontsize=8.5, frameon=True)

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def train_and_save_rl_router(model_dir: str, chart_path: str) -> Dict:
    router = RLAgentRouter()
    stats = router.train(episodes=3000, alpha=0.25, seed=42)
    q_path = router.save(model_dir)
    plot_rl_learning_curve(stats["rewards_history"], stats["exact_match_history"], chart_path)

    metrics = {
        "algorithm": "Epsilon-Greedy Tabular Q-Learning (Contextual Bandit / Single-Step MDP)",
        "episodes": stats["episodes"],
        "alpha": stats["alpha"],
        "final_epsilon": stats["final_epsilon"],
        "num_states_learned": stats["num_states_learned"],
        "greedy_exact_match_rate": stats["greedy_exact_match_rate"],
        "avg_reward_first_100": round(float(np.mean(stats["rewards_history"][:100])), 2),
        "avg_reward_last_100": round(float(np.mean(stats["rewards_history"][-100:])), 2),
        "q_table_path": q_path,
        "evaluation_details": stats["evaluation_details"],
    }
    with open(os.path.join(model_dir, "rl_training_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    return metrics


if __name__ == "__main__":
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    res = train_and_save_rl_router(
        model_dir=os.path.join(base, "outputs", "models"),
        chart_path=os.path.join(base, "outputs", "charts", "07_rl_router_learning_curve.png"),
    )
    print(f"Trained RL Q-Table saved -> {res['q_table_path']}")
    print(f"Avg Reward (first 100 eps -> last 100 eps): {res['avg_reward_first_100']} -> {res['avg_reward_last_100']}")
    print(f"Greedy Exact-Match Routing Accuracy: {res['greedy_exact_match_rate']*100:.1f}%")
