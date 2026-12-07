"""
Evaluation metrics for recommendation systems.

All metrics are implemented from scratch using NumPy.
Supports:
  - Precision@K
  - Recall@K
  - NDCG@K
  - Mean Average Precision at K (MAP@K)
  - AUC (exact Wilcoxon-Mann-Whitney over the ranking)
  - RMSE / MAE (for explicit rating prediction)
  - Logloss (for pointwise probability models such as NeuMF)
"""

import numpy as np
import pandas as pd
from typing import Union


# ---------------------------------------------------------------------------
# Core ranking metrics (single user)
# ---------------------------------------------------------------------------

def precision_at_k(recommended: list, relevant: set, k: int) -> float:
    """
    Precision@K: fraction of top-K recommended items that are relevant.

    Args:
        recommended: ordered list of recommended item indices
        relevant: set of ground-truth relevant item indices
        k: cut-off

    Returns:
        Precision@K in [0, 1]
    """
    if k == 0 or not relevant:
        return 0.0
    top_k = recommended[:k]
    n_hits = sum(1 for item in top_k if item in relevant)
    return n_hits / k


def recall_at_k(recommended: list, relevant: set, k: int) -> float:
    """
    Recall@K: fraction of relevant items that appear in the top-K list.

    Args:
        recommended: ordered list of recommended item indices
        relevant: set of ground-truth relevant item indices
        k: cut-off

    Returns:
        Recall@K in [0, 1]
    """
    if k == 0 or not relevant:
        return 0.0
    top_k = recommended[:k]
    n_hits = sum(1 for item in top_k if item in relevant)
    return n_hits / len(relevant)


def ndcg_at_k(recommended: list, relevant: set, k: int) -> float:
    """
    Normalized Discounted Cumulative Gain@K.

    Uses binary relevance: 1 if item in relevant, 0 otherwise.
    IDCG is the DCG of the perfect ranking (all relevant items ranked first).

    Args:
        recommended: ordered list of recommended item indices
        relevant: set of ground-truth relevant item indices
        k: cut-off

    Returns:
        NDCG@K in [0, 1]
    """
    if k == 0 or not relevant:
        return 0.0

    top_k = recommended[:k]
    dcg = sum(
        1.0 / np.log2(rank + 2)   # rank is 0-indexed → log2(rank+2)
        for rank, item in enumerate(top_k)
        if item in relevant
    )

    # Ideal DCG: place all relevant items first (up to K)
    ideal_len = min(len(relevant), k)
    idcg = sum(1.0 / np.log2(rank + 2) for rank in range(ideal_len))

    return dcg / idcg if idcg > 0 else 0.0


def average_precision(recommended: list, relevant: set, k: int | None = None) -> float:
    """
    Average Precision at K (AP@K).

    AP@K = (1 / min(|relevant|, K)) * Σ_{r=1..K} P@r * rel(r)

    Normalising by min(|relevant|, K) (instead of |relevant|) is the standard
    definition: a list of length K can contain at most K hits, so a perfect
    top-K list scores 1.0 even when the user has more than K relevant items.

    Args:
        recommended: ordered list of recommended item indices
        relevant: set of ground-truth relevant item indices
        k: cut-off (None = use the whole list)

    Returns:
        AP@K in [0, 1]
    """
    if not relevant:
        return 0.0

    top = recommended if k is None else recommended[:k]
    denom = len(relevant) if k is None else min(len(relevant), k)

    hits = 0
    precision_sum = 0.0
    for rank, item in enumerate(top):
        if item in relevant:
            hits += 1
            precision_sum += hits / (rank + 1)

    return precision_sum / denom


def auc_from_ranked_list(recommended: list, relevant: set, n_candidates: int) -> float:
    """
    AUC of a (possibly truncated) ranking, computed exactly via the
    Wilcoxon-Mann-Whitney statistic.

    AUC = P(score(random relevant item) > score(random non-relevant item))

    The ranking covers `n_candidates` items in total (normally: every item the
    user has NOT seen yet). Items that are not in `recommended` are treated as
    tied at the bottom of the ranking (each such pos/neg pair counts 0.5).
    So:
      * pass the FULL ranking  → exact AUC
      * pass a top-K list      → AUC of "top-K vs the rest" (lower bound-ish)

    Args:
        recommended:  ordered list of item indices (best first)
        relevant:     set of ground-truth relevant item indices
        n_candidates: number of items that could have been recommended

    Returns:
        AUC in [0, 1] (0.5 = random ranking)
    """
    n_pos = len(relevant)
    n_neg = n_candidates - n_pos
    if n_pos == 0 or n_neg <= 0:
        return 0.0

    correct = 0.0          # number of (pos, neg) pairs ranked correctly
    pos_seen = 0           # positives encountered so far in the list
    for rank, item in enumerate(recommended):
        if item in relevant:
            neg_above = rank - pos_seen          # negatives ranked above this positive
            correct += n_neg - neg_above         # all other negatives are below it
            pos_seen += 1

    # Positives missing from the list are tied with the negatives missing from it
    neg_in_list = len(recommended) - pos_seen
    neg_not_in_list = n_neg - neg_in_list
    pos_not_in_list = n_pos - pos_seen
    correct += 0.5 * pos_not_in_list * neg_not_in_list

    return float(np.clip(correct / (n_pos * n_neg), 0.0, 1.0))


# ---------------------------------------------------------------------------
# Rating prediction metrics
# ---------------------------------------------------------------------------

def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error."""
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error."""
    return float(np.mean(np.abs(y_true - y_pred)))


def log_loss(y_true: np.ndarray, y_prob: np.ndarray, eps: float = 1e-7) -> float:
    """
    Binary cross-entropy (Logloss) for pointwise click/like probabilities.

    Logloss = -mean( y*log(p) + (1-y)*log(1-p) )
    Lower is better; it measures how well-CALIBRATED the probabilities are,
    which ranking metrics (NDCG, Recall) do not capture.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), eps, 1 - eps)
    return float(-np.mean(y_true * np.log(p) + (1 - y_true) * np.log(1 - p)))


# ---------------------------------------------------------------------------
# Aggregate evaluation (all users)
# ---------------------------------------------------------------------------

def evaluate_ranking(
    recommendations: dict[int, list],
    test_items: dict[int, set],
    K_list: list[int] = [5, 10, 20],
    n_items: int = None,
    user_history: dict[int, set] = None,
) -> pd.DataFrame:
    """
    Evaluate a recommender system across all users.

    Args:
        recommendations: {user_idx: [ranked item_idx list]}. For a meaningful
                         AUC pass the full ranking, not only the top-K.
        test_items: {user_idx: set of RELEVANT item_idx} (users with an empty
                    set are skipped)
        K_list: list of K values to evaluate at
        n_items: total item count; if given, AUC is computed
        user_history: {user_idx: seen items}; used so that the AUC candidate
                      set is "all items the user has not seen" (n_items - |seen|)

    Returns:
        pd.DataFrame indexed by K with Precision@K, Recall@K, NDCG@K, MAP@K
        (and AUC, which does not depend on K, if n_items is given).
    """
    users = [u for u, rel in test_items.items() if rel]
    rows = []

    aucs = []
    if n_items is not None:
        for u in users:
            seen = user_history.get(u, set()) if user_history else set()
            aucs.append(auc_from_ranked_list(
                recommendations.get(u, []), test_items[u], n_items - len(seen)
            ))

    for k in K_list:
        precisions, recalls, ndcgs, aps = [], [], [], []

        for u in users:
            rec = recommendations.get(u, [])
            rel = test_items[u]
            precisions.append(precision_at_k(rec, rel, k))
            recalls.append(recall_at_k(rec, rel, k))
            ndcgs.append(ndcg_at_k(rec, rel, k))
            aps.append(average_precision(rec, rel, k))

        row = {
            "K": k,
            "Precision@K": np.mean(precisions) if precisions else 0.0,
            "Recall@K":    np.mean(recalls) if recalls else 0.0,
            "NDCG@K":      np.mean(ndcgs) if ndcgs else 0.0,
            "MAP@K":       np.mean(aps) if aps else 0.0,
        }
        if n_items is not None:
            row["AUC"] = np.mean(aucs) if aucs else 0.0

        rows.append(row)

    return pd.DataFrame(rows).set_index("K")


def evaluate_candidate_recall(
    candidates: dict[int, list],
    test_items: dict[int, set],
    N_list: list[int] = [50, 100, 200],
) -> pd.DataFrame:
    """
    Evaluate Stage 1 candidate generators: Recall@N.

    Args:
        candidates: dict of {user_idx: [candidate item_idx list]}
        test_items: dict of {user_idx: set of relevant item_idx}
        N_list: candidate pool sizes to evaluate

    Returns:
        pd.DataFrame with columns [N, Recall@N]
    """
    users = list(test_items.keys())
    rows = []

    for n in N_list:
        recalls = []
        for u in users:
            cands = candidates.get(u, [])[:n]
            rel = test_items.get(u, set())
            if rel:
                recalls.append(recall_at_k(cands, rel, n))

        rows.append({
            "N": n,
            "Recall@N": np.mean(recalls) if recalls else 0.0,
        })

    return pd.DataFrame(rows).set_index("N")
