"""Score the live recommendations against the customer's held-out test events.

The deployed ShopSignal-ALS model was trained on the random split's training events only
(split random_event_seed226_tf80: 80% of each customer's Jan-Mar 2020 events by hash).
The other 20% is the customer's held-out data; the model never saw it.

data/demo_holdout_targets.csv  export of ml.als_random_event_seed226_tf80_v1_holdout_targets
data/demo_train_history.csv    export of ml.als_random_event_seed226_tf80_v1_train_history
data/model_metrics.json        ShopSignal-ALS averages over all held-out customers (same split, same K)
All three come from catalog russia_ecomm (exported 2026-12-09) for the 25 demo customers only.

user_metrics() is the project's evaluation logic (als_trial_lib.user_metrics), copied unchanged,
so a customer's numbers here are computed exactly as each customer's numbers behind the averages.
"""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

EVENTS = ("view", "cart", "purchase")


def user_metrics(recs, relevant, k):
    """Binary relevance. Precision = hits/K; recall = hits/|targets|; AP denominator min(K, |targets|)."""
    hits, ap, dcg, rr = 0, 0.0, 0.0, 0.0
    for rank, item in enumerate(recs[:k], 1):
        if item in relevant:
            hits += 1
            ap += hits / rank
            dcg += 1 / math.log2(rank + 1)
            if not rr:
                rr = 1 / rank
    ideal = math.fsum(1 / math.log2(r + 1) for r in range(1, min(k, len(relevant)) + 1))
    return {'precision': hits / k, 'recall': hits / len(relevant), 'hit_rate': float(hits > 0),
            'ndcg': dcg / ideal, 'map': ap / min(k, len(relevant)), 'mrr': rr}


class HoldoutEvaluator:
    def __init__(self, data_dir: Path):
        self.targets = defaultdict(lambda: defaultdict(set))   # user -> event_type -> {product}
        with open(data_dir / "demo_holdout_targets.csv", newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                self.targets[int(r["user_id"])][r["event_type"]].add(int(r["product_id"]))
        self.history = defaultdict(dict)                         # user -> product -> "purchased" | "seen"
        with open(data_dir / "demo_train_history.csv", newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                bought = r["purchased"].lower() == "true" or int(r["purchase_count"]) > 0
                self.history[int(r["user_id"])][int(r["product_id"])] = "purchased" if bought else "seen"
        self.model = json.loads((data_dir / "model_metrics.json").read_text(encoding="utf-8"))

    def outcome_targets(self, user_id: int) -> dict[str, set]:
        """{'any_interaction': union of all held-out products, 'purchase': held-out purchases}."""
        t = self.targets.get(user_id, {})
        return {"any_interaction": set().union(*(t.get(e, set()) for e in EVENTS)),
                "purchase": set(t.get("purchase", set()))}

    def evaluate(self, user_id: int, recs: list[int], k: int) -> dict:
        out = {}
        for outcome, relevant in self.outcome_targets(user_id).items():
            out[outcome] = None if not relevant else dict(user_metrics(recs, relevant, k),
                                                          hits=len(set(recs[:k]) & relevant),
                                                          targets=len(relevant))
        return out

    def heldout_types(self, user_id: int, product_id: int) -> list[str]:
        t = self.targets.get(user_id, {})
        return [e for e in EVENTS if product_id in t.get(e, set())]

    def history_label(self, user_id: int, product_id: int) -> str:
        return {"purchased": "bought in training data", "seen": "seen in training data, not bought"}.get(
            self.history.get(user_id, {}).get(product_id), "new to this customer")
