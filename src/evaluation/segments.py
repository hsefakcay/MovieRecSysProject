"""
Segment analysis: how quality depends on user activity and item popularity
==========================================================================
Used for the cold-start / sparsity analysis promised in the project topic.

* per_user_metrics      - NDCG@K, Recall@K, Precision@K for every user (arrays,
                          so systems can be compared on the same users).
* user_activity_buckets - users grouped by number of TRAIN ratings (quartiles).
* item_popularity_buckets - items grouped by number of TRAIN ratings:
                          cold (0), tail, mid, head.
* hits_by_item_bucket   - share of relevant test items in each popularity
                          bucket that a system puts into its top-K.
* recommendation_profile - where a system's recommendations come from
                          (head/mid/tail/cold share) and catalog coverage.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.metrics import ndcg_at_k, precision_at_k, recall_at_k


def per_user_metrics(recs: dict[int, list[int]], relevant: dict[int, set[int]],
                     users: list[int], k: int = 10) -> pd.DataFrame:
    rows = [(ndcg_at_k(recs[u], relevant[u], k), recall_at_k(recs[u], relevant[u], k),
             precision_at_k(recs[u], relevant[u], k)) for u in users]
    return pd.DataFrame(rows, index=pd.Index(users, name="user_idx"),
                        columns=[f"NDCG@{k}", f"Recall@{k}", f"Precision@{k}"])


def user_activity_buckets(train_df: pd.DataFrame, users: list[int], q: int = 4) -> pd.Series:
    """Quantile buckets of the number of training ratings, labelled with their range."""
    counts = train_df.groupby("user_idx").size().reindex(users, fill_value=0)
    codes = pd.qcut(counts, q=q, labels=False, duplicates="drop")
    labels = {c: f"{counts[codes == c].min()}–{counts[codes == c].max()}" for c in sorted(codes.unique())}
    return codes.map(labels).astype(pd.CategoricalDtype([labels[c] for c in sorted(labels)], ordered=True))


def item_popularity_buckets(train_df: pd.DataFrame, n_items: int,
                            head_share: float = 0.2, tail_share: float = 0.5) -> np.ndarray:
    """
    Label every item: 'cold' (no training ratings), then among the rest the
    most-rated `head_share` of items are 'head', the least-rated `tail_share`
    are 'tail', the rest 'mid'.
    """
    counts = np.bincount(train_df["item_idx"].to_numpy(), minlength=n_items)
    labels = np.full(n_items, "mid", dtype=object)
    warm = np.flatnonzero(counts > 0)
    order = warm[np.argsort(-counts[warm], kind="stable")]
    n_head, n_tail = int(round(head_share * len(warm))), int(round(tail_share * len(warm)))
    labels[order[:n_head]] = "head"
    labels[order[len(order) - n_tail:]] = "tail"
    labels[counts == 0] = "cold"
    return labels


ITEM_BUCKETS = ["head", "mid", "tail", "cold"]


def hits_by_item_bucket(recs: dict[int, list[int]], relevant: dict[int, set[int]],
                        item_bucket: np.ndarray, k: int = 10) -> pd.Series:
    """Fraction of relevant test items in each bucket that appear in the user's top-K."""
    found = {b: 0 for b in ITEM_BUCKETS}
    total = {b: 0 for b in ITEM_BUCKETS}
    for u, rel in relevant.items():
        top = set(recs[u][:k])
        for i in rel:
            b = item_bucket[i]
            total[b] += 1
            found[b] += i in top
    return pd.Series({b: found[b] / total[b] if total[b] else np.nan for b in ITEM_BUCKETS})


def recommendation_profile(recs: dict[int, list[int]], item_bucket: np.ndarray,
                           n_items: int, k: int = 10) -> pd.Series:
    """Share of recommended slots per item bucket, plus catalog coverage."""
    items = np.concatenate([np.asarray(r[:k]) for r in recs.values()])
    share = pd.Series(item_bucket[items]).value_counts(normalize=True).reindex(ITEM_BUCKETS, fill_value=0.0)
    share.index = [f"% {b}" for b in share.index]
    share["coverage"] = len(np.unique(items)) / n_items
    return share
