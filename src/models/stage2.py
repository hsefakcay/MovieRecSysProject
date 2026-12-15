"""
Stage 2 training helpers: retriever-aware NeuMF
================================================
Notebook 07 showed that once Stage 1 is a Two-Tower retriever, re-ranking its
candidates with the original NeuMF *lowers* quality. The original NeuMF was
trained to separate liked movies from RANDOM catalog items, but in the funnel
it has to order the retriever's top-N, which all look plausible
(train/serve mismatch).

This module provides:

* HardNegativeSampler — per-epoch training data for NeuMF where part of the
  negatives come from the Two-Tower candidate list of the user ("hard"
  negatives) instead of the whole catalog. Only the TRAIN history is used to
  build the pool, so no validation/test information leaks into training.
* make_funnel_val_fn — early-stopping criterion that measures what the funnel
  actually does: NDCG@10 of NeuMF re-ranking the retriever's validation pool.
* fuse_rankings — score fusion alpha*z(retriever) + (1-alpha)*z(NeuMF logit),
  used as a cheap alternative / complement to retraining.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from src.evaluation.metrics import ndcg_at_k


class HardNegativeSampler:
    """
    Callable epoch -> labelled DataFrame (user_idx, item_idx, label) for
    NCFTrainer.train().

    Per positive (train rating >= threshold) it draws `n_hard` items from the
    user's retrieval pool at ranks [rank_lo, len(pool)) and `n_random`
    unobserved items from the whole catalog; train ratings below the threshold
    are kept as explicit negatives, as in the original setup.

    Skipping the first `rank_lo` ranks reduces false negatives: the very top of
    the retriever's list contains many movies the user would actually like but
    has not rated in the training period.
    """

    def __init__(
        self,
        loader,
        train_df: pd.DataFrame,
        pool: dict[int, list[int]],
        n_hard: int = 2,
        n_random: int = 2,
        rank_lo: int = 0,
        explicit_negatives: bool = True,
        seed: int = 42,
    ):
        self.loader = loader
        self.train_df = train_df
        self.n_hard, self.n_random = n_hard, n_random
        self.explicit = explicit_negatives
        self.seed = seed

        width = max(len(v) for v in pool.values())
        if rank_lo >= width:
            raise ValueError(f"rank_lo={rank_lo} must be < pool size {width}")
        self.rank_lo, self.width = rank_lo, width
        # Dense (n_users, width) pool matrix for vectorised sampling
        self.pool = np.zeros((loader.n_users, width), dtype=np.int64)
        for u, items in pool.items():
            row = np.asarray(items, dtype=np.int64)
            self.pool[u, :len(row)] = row
            if len(row) < width:                      # pad by repeating (rare)
                self.pool[u, len(row):] = row[-1]

    def __call__(self, epoch: int) -> pd.DataFrame:
        base = self.loader.generate_negatives(
            self.train_df, n_neg=self.n_random,
            explicit_negatives=self.explicit, seed=self.seed + epoch,
        )
        if self.n_hard == 0:
            return base
        rng = np.random.default_rng(10_000 + self.seed + epoch)
        pos_users = base.loc[base["label"] == 1, "user_idx"].to_numpy(np.int64)
        users = np.repeat(pos_users, self.n_hard)
        ranks = rng.integers(self.rank_lo, self.width, size=len(users))
        hard = pd.DataFrame({
            "user_idx": users,
            "item_idx": self.pool[users, ranks],
            "label": np.float32(0.0),
        })
        return pd.concat([base, hard], ignore_index=True)


def make_funnel_val_fn(
    trainer,
    val_pool: dict[int, list[int]],
    val_items: dict[int, set[int]],
    k: int = 10,
) -> Callable[[], float]:
    """Validation NDCG@k of NeuMF re-ranking the retriever's validation pool."""
    users = [u for u in val_pool if val_items.get(u)]
    pool = {u: val_pool[u] for u in users}

    def val_fn() -> float:
        recs = trainer.recommend_all(pool, k=k, verbose=False)
        return float(np.mean([ndcg_at_k(recs[u], val_items[u], k) for u in users]))

    return val_fn


def neumf_logits(trainer, pool: dict[int, list[int]]) -> dict[int, np.ndarray]:
    """NeuMF logit for every (user, candidate) in the pool, in pool order."""
    users = list(pool)
    lens = [len(pool[u]) for u in users]
    flat_u = np.repeat(np.asarray(users, dtype=np.int64), lens)
    flat_i = np.concatenate([np.asarray(pool[u], dtype=np.int64) for u in users])
    p = np.clip(trainer.score_pairs(flat_u, flat_i).astype(np.float64), 1e-7, 1 - 1e-7)
    logit = np.log(p) - np.log1p(-p)
    out, off = {}, 0
    for u, n in zip(users, lens):
        out[u] = logit[off: off + n]
        off += n
    return out


def _z(x: np.ndarray) -> np.ndarray:
    s = x.std()
    return (x - x.mean()) / s if s > 0 else x - x.mean()


def fuse_rankings(
    pool: dict[int, list[int]],
    retriever_scores: dict[int, np.ndarray],
    ranker_scores: dict[int, np.ndarray],
    alpha: float,
    k: int | None = None,
) -> dict[int, list[int]]:
    """
    Re-rank each user's pool by alpha * z(retriever) + (1 - alpha) * z(ranker).
    Scores are z-normalised within the user's list so the two scales match.
    alpha = 1 -> retriever order, alpha = 0 -> NeuMF order.
    """
    out = {}
    for u, items in pool.items():
        s = alpha * _z(retriever_scores[u]) + (1 - alpha) * _z(ranker_scores[u])
        order = np.argsort(-s, kind="stable")
        if k is not None:
            order = order[:k]
        out[u] = [items[j] for j in order]
    return out


def mean_ndcg(recs: dict[int, list[int]], relevant: dict[int, set[int]], k: int = 10) -> float:
    users = [u for u in recs if relevant.get(u)]
    return float(np.mean([ndcg_at_k(recs[u], relevant[u], k) for u in users]))
