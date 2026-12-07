"""
Data loader for MovieLens 1M dataset.

Handles:
  - Parsing ratings.dat, movies.dat, users.dat
  - Temporal train/validation/test split (per user, by timestamp)
  - Relevance definition (rating >= relevance_threshold, default 4)
  - Fast, vectorised negative sampling for NCF training
  - 0-indexed user/item ID remapping
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path


class MovieLensLoader:
    """
    Loads and splits the MovieLens 1M dataset.

    Temporal split strategy (per user):
        - Sort each user's ratings by timestamp.
        - Last `test_ratio` fraction  → test set
        - Previous `val_ratio` fraction → validation set
        - Remaining → training set
    This prevents data leakage and simulates a realistic evaluation scenario.
    """

    RATINGS_COLS = ["user_id", "item_id", "rating", "timestamp"]
    MOVIES_COLS  = ["item_id", "title", "genres"]
    USERS_COLS   = ["user_id", "gender", "age", "occupation", "zip"]

    def __init__(
        self,
        data_path: str,
        test_ratio: float = 0.1,
        val_ratio: float  = 0.1,
        min_interactions: int = 5,
        random_seed: int = 42,
        relevance_threshold: float = 4.0,
    ):
        self.data_path = Path(data_path)
        self.test_ratio = test_ratio
        self.val_ratio  = val_ratio
        self.min_interactions = min_interactions
        self.random_seed = random_seed
        # A rating >= this value means "the user LIKED the item" (y = 1).
        # As stated in the project proposal: y_ui = 1 if r_ui >= 4 else 0.
        self.relevance_threshold = relevance_threshold

        # Populated after load
        self.ratings: pd.DataFrame | None = None
        self.movies:  pd.DataFrame | None = None
        self.users:   pd.DataFrame | None = None

        # ID → 0-indexed maps (populated after load_ratings)
        self.user2idx: dict[int, int] = {}
        self.item2idx: dict[int, int] = {}
        self.idx2user: dict[int, int] = {}
        self.idx2item: dict[int, int] = {}

        self.n_users: int = 0
        self.n_items: int = 0

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def load_ratings(self) -> pd.DataFrame:
        """Parse ratings.dat and remap IDs to 0-indexed integers."""
        path = self.data_path / "ratings.dat"
        df = pd.read_csv(
            path,
            sep="::",
            names=self.RATINGS_COLS,
            engine="python",
            encoding="latin-1",
        )
        # Filter users with too few interactions
        counts = df.groupby("user_id")["item_id"].count()
        valid_users = counts[counts >= self.min_interactions].index
        df = df[df["user_id"].isin(valid_users)].copy()

        # Build 0-indexed mappings
        unique_users = sorted(df["user_id"].unique())
        unique_items = sorted(df["item_id"].unique())
        self.user2idx = {u: i for i, u in enumerate(unique_users)}
        self.item2idx = {it: i for i, it in enumerate(unique_items)}
        self.idx2user = {i: u for u, i in self.user2idx.items()}
        self.idx2item = {i: it for it, i in self.item2idx.items()}
        self.n_users  = len(unique_users)
        self.n_items  = len(unique_items)

        df["user_idx"] = df["user_id"].map(self.user2idx)
        df["item_idx"] = df["item_id"].map(self.item2idx)

        self.ratings = df.reset_index(drop=True)
        return self.ratings

    def load_movies(self) -> pd.DataFrame:
        """Parse movies.dat with genre list as a Python list."""
        path = self.data_path / "movies.dat"
        df = pd.read_csv(
            path,
            sep="::",
            names=self.MOVIES_COLS,
            engine="python",
            encoding="latin-1",
        )
        df["genre_list"] = df["genres"].str.split("|")
        self.movies = df
        return self.movies

    def load_users(self) -> pd.DataFrame:
        """Parse users.dat."""
        path = self.data_path / "users.dat"
        df = pd.read_csv(
            path,
            sep="::",
            names=self.USERS_COLS,
            engine="python",
            encoding="latin-1",
        )
        self.users = df
        return self.users

    def load_all(self) -> tuple:
        """Convenience wrapper — load ratings, movies, and users."""
        self.load_ratings()
        self.load_movies()
        self.load_users()
        return self.ratings, self.movies, self.users

    # ------------------------------------------------------------------
    # Splitting
    # ------------------------------------------------------------------

    def temporal_split(
        self,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Temporal train / val / test split **per user**.

        Returns:
            train_df, val_df, test_df  (all with user_idx / item_idx columns)
        """
        if self.ratings is None:
            self.load_ratings()

        df = self.ratings.sort_values(["user_idx", "timestamp"])

        train_rows, val_rows, test_rows = [], [], []

        for _, group in df.groupby("user_idx"):
            n = len(group)
            n_test = max(1, int(np.floor(n * self.test_ratio)))
            n_val  = max(1, int(np.floor(n * self.val_ratio)))
            n_train = n - n_test - n_val

            if n_train < 1:
                # Too few ratings — put everything in train
                train_rows.append(group)
                continue

            train_rows.append(group.iloc[:n_train])
            val_rows.append(group.iloc[n_train: n_train + n_val])
            test_rows.append(group.iloc[n_train + n_val:])

        train_df = pd.concat(train_rows).reset_index(drop=True)
        val_df   = pd.concat(val_rows).reset_index(drop=True)
        test_df  = pd.concat(test_rows).reset_index(drop=True)

        return train_df, val_df, test_df

    # ------------------------------------------------------------------
    # Negative sampling (for NCF)
    # ------------------------------------------------------------------

    @staticmethod
    def _pair_keys(users: np.ndarray, items: np.ndarray, n_items: int) -> np.ndarray:
        """Encode (user, item) pairs as a single int64 key: user * n_items + item."""
        return users.astype(np.int64) * n_items + items.astype(np.int64)

    def sample_unobserved(
        self,
        users: np.ndarray,
        seen_keys: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """
        For every entry in `users`, draw one random item the user has NOT
        interacted with (rejection sampling, fully vectorised).

        Args:
            users:     array of user indices (one negative is drawn per entry)
            seen_keys: SORTED int64 array of observed pair keys (see _pair_keys)
            rng:       numpy random generator

        Returns:
            array of item indices, same length as `users`
        """
        items = rng.integers(0, self.n_items, size=len(users))
        bad = np.isin(self._pair_keys(users, items, self.n_items), seen_keys)
        # Re-draw only the collisions until none are left (few rounds: ~4.5% density)
        while bad.any():
            idx = np.flatnonzero(bad)
            items[idx] = rng.integers(0, self.n_items, size=len(idx))
            bad[idx] = np.isin(
                self._pair_keys(users[idx], items[idx], self.n_items), seen_keys
            )
        return items

    def generate_negatives(
        self,
        train_df: pd.DataFrame,
        n_neg: int = 4,
        explicit_negatives: bool = True,
        seed: int | None = None,
    ) -> pd.DataFrame:
        """
        Build a labelled pointwise training set for NeuMF.

        Labels follow the proposal (y = 1 iff rating >= relevance_threshold):
          * positives          : train ratings >= threshold           → label 1
          * explicit negatives : train ratings <  threshold (optional) → label 0
            (the user watched the movie and did NOT like it)
          * sampled negatives  : `n_neg` random UNOBSERVED items per positive → label 0

        Call it once per epoch with a different `seed` to get fresh negatives
        every epoch (as in the original NCF paper).

        Returns:
            DataFrame with columns: user_idx, item_idx, label (0/1)
        """
        rng = np.random.default_rng(self.random_seed if seed is None else seed)

        liked = train_df["rating"].values >= self.relevance_threshold
        pos = train_df.loc[liked, ["user_idx", "item_idx"]]

        seen_keys = np.sort(self._pair_keys(
            train_df["user_idx"].values, train_df["item_idx"].values, self.n_items
        ))

        neg_users = np.repeat(pos["user_idx"].values, n_neg)
        neg_items = self.sample_unobserved(neg_users, seen_keys, rng)

        parts = [
            pd.DataFrame({"user_idx": pos["user_idx"].values,
                          "item_idx": pos["item_idx"].values, "label": 1}),
            pd.DataFrame({"user_idx": neg_users, "item_idx": neg_items, "label": 0}),
        ]
        if explicit_negatives:
            low = train_df.loc[~liked, ["user_idx", "item_idx"]]
            parts.append(pd.DataFrame({"user_idx": low["user_idx"].values,
                                       "item_idx": low["item_idx"].values, "label": 0}))

        out = pd.concat(parts, ignore_index=True)
        out["label"] = out["label"].astype(np.float32)
        return out

    def build_pointwise_eval_set(
        self,
        eval_df: pd.DataFrame,
        seen_df: pd.DataFrame,
        n_neg: int = 4,
    ) -> pd.DataFrame:
        """
        Labelled set for Logloss evaluation on val/test:
        every eval rating (label = rating >= threshold) + `n_neg` random
        unobserved items per row (label 0). Fixed seed → identical for all models.
        """
        rng = np.random.default_rng(self.random_seed + 1)
        all_seen = pd.concat([seen_df, eval_df])
        seen_keys = np.sort(self._pair_keys(
            all_seen["user_idx"].values, all_seen["item_idx"].values, self.n_items
        ))
        neg_users = np.repeat(eval_df["user_idx"].values, n_neg)
        neg_items = self.sample_unobserved(neg_users, seen_keys, rng)
        return pd.concat([
            pd.DataFrame({
                "user_idx": eval_df["user_idx"].values,
                "item_idx": eval_df["item_idx"].values,
                "label": (eval_df["rating"].values >= self.relevance_threshold).astype(np.float32),
            }),
            pd.DataFrame({"user_idx": neg_users, "item_idx": neg_items, "label": 0.0}),
        ], ignore_index=True)

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def get_user_history(self, *dfs: pd.DataFrame) -> dict[int, set[int]]:
        """
        Return dict: user_idx → set of item_idx the user has already rated
        in ANY of the given DataFrames (any rating value).

        These items are excluded from recommendations. At test time pass
        BOTH train and validation: get_user_history(train_df, val_df),
        otherwise already-rated validation movies waste top-K slots.
        """
        df = pd.concat(dfs) if len(dfs) > 1 else dfs[0]
        return df.groupby("user_idx")["item_idx"].apply(set).to_dict()

    def get_test_items(
        self,
        test_df: pd.DataFrame,
        only_relevant: bool = True,
    ) -> dict[int, set[int]]:
        """
        Ground truth for ranking evaluation: user_idx → set of RELEVANT items,
        i.e. test ratings >= relevance_threshold (the movies the user liked).
        A 1-star movie in the test period is NOT a correct recommendation.
        Users without any liked test item are dropped from evaluation.
        """
        df = test_df
        if only_relevant:
            df = test_df[test_df["rating"] >= self.relevance_threshold]
        return df.groupby("user_idx")["item_idx"].apply(set).to_dict()

    def summary(self) -> None:
        """Print dataset statistics."""
        if self.ratings is None:
            print("Ratings not loaded yet. Call load_ratings() first.")
            return
        n_ratings = len(self.ratings)
        sparsity = 1 - n_ratings / (self.n_users * self.n_items)
        print(f"{'='*45}")
        print(f"  MovieLens 1M — Dataset Summary")
        print(f"{'='*45}")
        print(f"  Users  : {self.n_users:>8,}")
        print(f"  Items  : {self.n_items:>8,}")
        print(f"  Ratings: {n_ratings:>8,}")
        print(f"  Sparsity: {sparsity:.2%}")
        print(f"{'='*45}")
