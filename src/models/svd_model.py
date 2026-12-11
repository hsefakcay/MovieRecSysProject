"""
Stage 1A — SVD-based Candidate Generator.

Uses scikit-surprise's SVD (Simon Funk SVD with biases).
Role: produce a Top-N candidate pool per user for Stage 2 scoring.
Key metric: Recall@N — fraction of test items that appear in the candidate pool.
"""

import numpy as np
import pandas as pd
from tqdm import tqdm

try:
    from surprise import SVD, Dataset, Reader
    from surprise import accuracy as surprise_accuracy
    SURPRISE_AVAILABLE = True
except ImportError:
    SURPRISE_AVAILABLE = False
    print("[SVDModel] scikit-surprise not found. Install with: pip install scikit-surprise")


class SVDCandidateGenerator:
    """
    Matrix Factorization via SVD (scikit-surprise).

    Usage:
        gen = SVDCandidateGenerator(n_factors=100, n_epochs=20)
        gen.fit(train_df)
        candidates = gen.get_candidates(user_idx=0, top_n=100)
    """

    def __init__(
        self,
        n_factors: int = 100,
        n_epochs: int  = 20,
        lr_all: float  = 0.005,
        reg_all: float = 0.02,
        random_seed: int = 42,
    ):
        if not SURPRISE_AVAILABLE:
            raise ImportError("scikit-surprise is required. Run: pip install scikit-surprise")

        self.n_factors   = n_factors
        self.n_epochs    = n_epochs
        self.lr_all      = lr_all
        self.reg_all     = reg_all
        self.random_seed = random_seed

        self.model = SVD(
            n_factors=n_factors,
            n_epochs=n_epochs,
            lr_all=lr_all,
            reg_all=reg_all,
            random_state=random_seed,
            verbose=False,
        )

        # Maps from 0-indexed back to original IDs (set during fit)
        self.idx2user: dict[int, int] = {}
        self.idx2item: dict[int, int] = {}
        self._n_items: int = 0
        self._all_items: np.ndarray = np.array([])
        self._trainset = None

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def fit(
        self,
        train_df: pd.DataFrame,
        idx2user: dict[int, int] = None,
        idx2item: dict[int, int] = None,
    ) -> None:
        """
        Train SVD on the training ratings.

        Args:
            train_df: DataFrame with columns [user_idx, item_idx, rating]
            idx2user: mapping from 0-idx → original user_id (optional)
            idx2item: mapping from 0-idx → original item_id (optional)
        """
        self.idx2user = idx2user or {}
        self.idx2item = idx2item or {}
        self._n_items = train_df["item_idx"].nunique()
        self._all_items = train_df["item_idx"].unique()

        # surprise requires (user, item, rating) with original IDs or string IDs
        # We use 0-indexed integers directly — surprise handles them fine
        reader = Reader(rating_scale=(1, 5))
        data = Dataset.load_from_df(
            train_df[["user_idx", "item_idx", "rating"]],
            reader,
        )
        self._trainset = data.build_full_trainset()
        self.model.fit(self._trainset)

        # Map our 0-indexed item ids → surprise's internal ids so that we can
        # score ALL items for a user with one vectorised dot product.
        ts = self._trainset
        self._item_inner = np.array([ts.to_inner_iid(i) for i in self._all_items])
        self._user_inner = {u: ts.to_inner_uid(u) for u in train_df["user_idx"].unique()}
        print(f"[SVD] Trained — {self._n_items} items, {train_df['user_idx'].nunique()} users")

    # ------------------------------------------------------------------
    # Candidate generation
    # ------------------------------------------------------------------

    def score_all_items(self, user_idx: int) -> tuple[np.ndarray, np.ndarray]:
        """
        Predicted rating for every training item, vectorised:
            r_hat(u, i) = mu + b_u + b_i + p_u . q_i
        (the same formula surprise uses, but without clipping to [1, 5] —
        clipping creates many ties at 5.0 which makes the top-N order arbitrary).

        Returns:
            (item_idx array, score array)
        """
        m = self.model
        mu = self._trainset.global_mean
        inner_i = self._item_inner
        if user_idx in self._user_inner:
            iu = self._user_inner[user_idx]
            scores = mu + m.bu[iu] + m.bi[inner_i] + m.qi[inner_i] @ m.pu[iu]
        else:  # unknown user → item bias only
            scores = mu + m.bi[inner_i]
        return self._all_items, scores

    def get_candidates(
        self,
        user_idx: int,
        seen_items: set[int] = None,
        top_n: int | None = 100,
    ) -> list[int]:
        """
        Score all unseen items and return the top-N as candidates.

        Args:
            user_idx:   0-indexed user
            seen_items: items already seen by the user (excluded from candidates)
            top_n:      candidate pool size (None = full ranking)

        Returns:
            List of item_idx values sorted by predicted rating (descending)
        """
        items, scores = self.score_all_items(user_idx)
        if seen_items:
            mask = np.isin(items, np.fromiter(seen_items, dtype=np.int64))
            items, scores = items[~mask], scores[~mask]
        order = np.argsort(-scores, kind="stable")
        if top_n is not None:
            order = order[:top_n]
        return items[order].tolist()

    def get_all_candidates(
        self,
        user_history: dict[int, set[int]],
        top_n: int = 100,
        verbose: bool = True,
    ) -> dict[int, list[int]]:
        """
        Generate candidate lists for all users.

        Args:
            user_history: {user_idx: set of seen item_idx}
            top_n: pool size per user
            verbose: show progress bar

        Returns:
            {user_idx: [candidate item_idx]}
        """
        all_users = list(user_history.keys())
        candidates = {}
        iterator = tqdm(all_users, desc=f"[SVD] Generating candidates (top-{top_n})") \
                   if verbose else all_users

        for u in iterator:
            candidates[u] = self.get_candidates(u, seen_items=user_history[u], top_n=top_n)

        return candidates

    # ------------------------------------------------------------------
    # Rating prediction (for RMSE / MAE)
    # ------------------------------------------------------------------

    def predict_ratings(self, test_df: pd.DataFrame) -> np.ndarray:
        """Return predicted ratings for every row in test_df."""
        preds = [self.model.predict(int(r["user_idx"]), int(r["item_idx"])).est
                 for _, r in test_df.iterrows()]
        return np.array(preds, dtype=np.float32)
