"""
Popularity baseline (non-personalised).

Recommends the most frequently rated movies in the training period that the
user has not seen yet. Every user gets (almost) the same list.

Why it matters:
    On MovieLens, popularity is a surprisingly strong top-N baseline because
    the rating distribution is long-tailed (a few blockbusters collect most
    ratings). Any personalised model — SVD, NeuMF or the funnel — must beat it
    to show that personalisation actually helps. It can also be used as a
    Stage 1 candidate generator.
"""

import numpy as np
import pandas as pd


class PopularityRecommender:
    """
    Usage:
        pop = PopularityRecommender(n_items)
        pop.fit(train_df)
        recs = pop.get_all_candidates(user_history, top_n=100)
    """

    def __init__(self, n_items: int):
        self.n_items = n_items
        self.scores: np.ndarray | None = None   # (n_items,) popularity score
        self.ranking: np.ndarray | None = None  # item indices, most popular first

    def fit(self, train_df: pd.DataFrame, min_rating: float | None = None) -> None:
        """
        Count interactions per item.

        Args:
            train_df:   training ratings [user_idx, item_idx, rating]
            min_rating: if given, count only ratings >= min_rating
                        ("most liked" instead of "most watched")
        """
        df = train_df if min_rating is None else train_df[train_df["rating"] >= min_rating]
        self.scores = np.bincount(df["item_idx"].values, minlength=self.n_items).astype(np.float64)
        # stable sort → ties broken by item index (deterministic)
        self.ranking = np.argsort(-self.scores, kind="stable")
        print(f"[Popularity] Fitted on {len(df):,} interactions")

    def get_candidates(self, seen_items: set[int] | None = None, top_n: int | None = 100) -> list[int]:
        """Most popular unseen items. top_n=None returns the full ranking."""
        seen = seen_items or set()
        out = []
        for item in self.ranking:
            if item not in seen:
                out.append(int(item))
                if top_n is not None and len(out) >= top_n:
                    break
        return out

    def get_all_candidates(
        self,
        user_history: dict[int, set[int]],
        top_n: int | None = 100,
        verbose: bool = False,
    ) -> dict[int, list[int]]:
        """{user_idx: [top_n most popular unseen items]} — same interface as SVD/CBF."""
        return {u: self.get_candidates(seen, top_n) for u, seen in user_history.items()}
