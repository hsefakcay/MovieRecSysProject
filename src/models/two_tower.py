"""
Two-Tower Retrieval Model (Stage 1 improvement)
================================================
Based on: Yi et al., "Sampling-Bias-Corrected Neural Modeling for Large Corpus
Item Recommendations," RecSys 2019, and Covington et al., RecSys 2016.

Why: the intermediate report showed that Stage 1 (SVD + genre CBF) keeps only
~13% of the relevant test items at N=100, so NeuMF never sees most of them.
SVD is trained to predict rating values (RMSE), not to retrieve the items a
user will interact with. A Two-Tower model is trained directly for retrieval.

    user tower:  user ID + gender + age group + occupation   -> 64-d, L2-normalised
    item tower:  item ID + genres (multi-hot) + release year  -> 64-d, L2-normalised
    score(u, i) = <user_emb(u), item_emb(i)>

Training (in-batch softmax): for a batch of B positive (user, item) pairs the
other B-1 items of the batch act as negatives:

    logit[a, b] = <u_a, v_b> / tau - log Q(b)
    loss        = cross_entropy(logit, diag)

Q(b) is the probability that item b appears in a batch (its share of the
positives). Popular items are negatives far more often than rare ones; the
log-Q correction removes that sampling bias. It is used only during training.

Because the item embeddings do not depend on the user, they can be computed
once and searched with (approximate) nearest-neighbour search at serving time.
"""

from __future__ import annotations

import re
from typing import Callable, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.preprocessor import ALL_GENRES

# Release-year bucket edges (MovieLens 1M: 1919-2000, most movies in the 1990s)
YEAR_EDGES = [1950, 1960, 1970, 1980, 1990, 1995, 1998]


# ---------------------------------------------------------------------------
# Feature construction
# ---------------------------------------------------------------------------

def build_item_features(
    movies: pd.DataFrame, item2idx: dict[int, int], n_items: int
) -> dict[str, np.ndarray]:
    """
    Item side features ordered by item_idx.

    Returns:
        genres: float32 (n_items, n_genres) multi-hot
        year:   int64   (n_items,) year-bucket index in [0, len(YEAR_EDGES)]
    """
    genres = np.zeros((n_items, len(ALL_GENRES)), dtype=np.float32)
    year = np.zeros(n_items, dtype=np.int64)
    g_index = {g: k for k, g in enumerate(ALL_GENRES)}

    for row in movies.itertuples(index=False):
        idx = item2idx.get(row.item_id)
        if idx is None:          # movie without ratings
            continue
        for g in str(row.genres).split("|"):
            if g in g_index:
                genres[idx, g_index[g]] = 1.0
        m = re.search(r"\((\d{4})\)\s*$", str(row.title))
        if m:
            year[idx] = np.digitize(int(m.group(1)), YEAR_EDGES)
    return {"genres": genres, "year": year}


def build_user_features(
    users: pd.DataFrame, user2idx: dict[int, int], n_users: int
) -> dict[str, np.ndarray]:
    """
    User side features ordered by user_idx (categorical indices).

    Returns:
        gender:     int64 (n_users,) 0 = F, 1 = M
        age:        int64 (n_users,) index of the 7 MovieLens age groups
        occupation: int64 (n_users,) 0..20
    """
    age_codes = {a: k for k, a in enumerate([1, 18, 25, 35, 45, 50, 56])}
    gender = np.zeros(n_users, dtype=np.int64)
    age = np.zeros(n_users, dtype=np.int64)
    occ = np.zeros(n_users, dtype=np.int64)
    for row in users.itertuples(index=False):
        idx = user2idx.get(row.user_id)
        if idx is None:
            continue
        gender[idx] = 1 if row.gender == "M" else 0
        age[idx] = age_codes.get(int(row.age), 0)
        occ[idx] = int(row.occupation)
    return {"gender": gender, "age": age, "occupation": occ}


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class TwoTowerModel(nn.Module):
    """User and item towers that map into the same L2-normalised space."""

    def __init__(
        self,
        n_users: int,
        n_items: int,
        n_genres: int = len(ALL_GENRES),
        n_year_buckets: int = len(YEAR_EDGES) + 1,
        id_dim: int = 64,
        feat_dim: int = 16,
        hidden_dim: int = 128,
        out_dim: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        # User tower
        self.user_id = nn.Embedding(n_users, id_dim)
        self.gender = nn.Embedding(2, feat_dim)
        self.age = nn.Embedding(7, feat_dim)
        self.occ = nn.Embedding(21, feat_dim)
        self.user_mlp = nn.Sequential(
            nn.Linear(id_dim + 3 * feat_dim, hidden_dim), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim, out_dim),
        )
        # Item tower
        self.item_id = nn.Embedding(n_items, id_dim)
        self.genre_proj = nn.Linear(n_genres, feat_dim)
        self.year = nn.Embedding(n_year_buckets, feat_dim)
        self.item_mlp = nn.Sequential(
            nn.Linear(id_dim + 2 * feat_dim, hidden_dim), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim, out_dim),
        )
        for emb in (self.user_id, self.item_id):
            nn.init.normal_(emb.weight, std=0.05)

    def user_embed(self, u, gender, age, occ) -> torch.Tensor:
        x = torch.cat([self.user_id(u), self.gender(gender), self.age(age), self.occ(occ)], dim=-1)
        return F.normalize(self.user_mlp(x), dim=-1)

    def item_embed(self, i, genres, year) -> torch.Tensor:
        x = torch.cat([self.item_id(i), self.genre_proj(genres), self.year(year)], dim=-1)
        return F.normalize(self.item_mlp(x), dim=-1)


# ---------------------------------------------------------------------------
# Trainer / retriever
# ---------------------------------------------------------------------------

class TwoTowerRetriever:
    """
    Trains a TwoTowerModel with in-batch softmax + log-Q correction and serves
    Top-N candidates with the same interface as the other Stage 1 generators
    (`get_all_candidates(user_history, top_n)`).
    """

    def __init__(
        self,
        model: TwoTowerModel,
        user_feats: dict[str, np.ndarray],
        item_feats: dict[str, np.ndarray],
        temperature: float = 0.05,
        lr: float = 1e-3,
        weight_decay: float = 1e-6,
        device: torch.device | None = None,
        seed: int = 42,
    ):
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available() else "cpu"
        )
        self.model = model.to(self.device)
        self.tau = temperature
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)

        t = lambda a: torch.as_tensor(a, device=self.device)
        self.uf = {k: t(v) for k, v in user_feats.items()}
        self.itf = {k: t(v) for k, v in item_feats.items()}
        self.n_users = len(user_feats["gender"])
        self.n_items = len(item_feats["year"])

        self.log_q: torch.Tensor | None = None
        self.train_losses: list[float] = []
        self.val_scores: list[float] = []
        self.best_epoch: int = 0

    # -- embeddings ---------------------------------------------------------
    def _users(self, u: torch.Tensor) -> torch.Tensor:
        return self.model.user_embed(u, self.uf["gender"][u], self.uf["age"][u], self.uf["occupation"][u])

    def _items(self, i: torch.Tensor) -> torch.Tensor:
        return self.model.item_embed(i, self.itf["genres"][i], self.itf["year"][i])

    @torch.no_grad()
    def all_item_embeddings(self) -> torch.Tensor:
        self.model.eval()
        return self._items(torch.arange(self.n_items, device=self.device))

    # -- training -----------------------------------------------------------
    def _run_epoch(self, users: np.ndarray, items: np.ndarray, batch_size: int) -> float:
        self.model.train()
        order = self.rng.permutation(len(users))
        u_all = torch.as_tensor(users[order], device=self.device)
        i_all = torch.as_tensor(items[order], device=self.device)
        total, n_batches = 0.0, 0
        for s in range(0, len(order), batch_size):
            u, i = u_all[s:s + batch_size], i_all[s:s + batch_size]
            if len(u) < 2:
                continue
            logits = self._users(u) @ self._items(i).T / self.tau - self.log_q[i][None, :]
            # The same item can appear twice in a batch: do not treat it as a negative.
            dup = (i[:, None] == i[None, :]) & ~torch.eye(len(i), dtype=torch.bool, device=self.device)
            logits = logits.masked_fill(dup, float("-inf"))
            loss = F.cross_entropy(logits, torch.arange(len(i), device=self.device))
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            total += loss.item()
            n_batches += 1
        return total / max(n_batches, 1)

    def fit(
        self,
        positives: pd.DataFrame,
        n_epochs: int = 30,
        batch_size: int = 1024,
        val_fn: Optional[Callable[[], float]] = None,
        patience: int = 3,
        verbose: bool = True,
    ) -> None:
        """
        Args:
            positives: (user_idx, item_idx) pairs to learn from — the training
                       ratings with rating >= relevance threshold.
            val_fn:    returns a validation score (higher is better), e.g.
                       Recall@100 from `make_recall_val_fn`; enables early
                       stopping and restores the best epoch.
        """
        users = positives["user_idx"].to_numpy(np.int64)
        items = positives["item_idx"].to_numpy(np.int64)
        freq = np.bincount(items, minlength=self.n_items).astype(np.float64)
        q = (freq + 1.0) / (freq.sum() + self.n_items)     # smoothed item sampling prob.
        self.log_q = torch.as_tensor(np.log(q), dtype=torch.float32, device=self.device)

        best, best_state, bad = -np.inf, None, 0
        for epoch in range(1, n_epochs + 1):
            loss = self._run_epoch(users, items, batch_size)
            self.train_losses.append(loss)
            msg = f"  Epoch {epoch:3d}/{n_epochs} | Loss: {loss:.4f}"
            if val_fn is not None:
                score = val_fn()
                self.val_scores.append(score)
                improved = score > best
                msg += f" | Val Recall@100: {score:.4f}" + ("  *" if improved else "")
                if improved:
                    best, bad, self.best_epoch = score, 0, epoch
                    best_state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
                else:
                    bad += 1
            if verbose:
                print(msg)
            if val_fn is not None and bad >= patience:
                if verbose:
                    print(f"  Early stopping — best epoch {self.best_epoch} (Recall@100 {best:.4f})")
                break
        if best_state is not None:
            self.model.load_state_dict(best_state)
        elif val_fn is None:
            self.best_epoch = len(self.train_losses)

    # -- retrieval ------------------------------------------------------------
    @torch.no_grad()
    def get_all_candidates(
        self,
        user_history: dict[int, set[int]],
        top_n: int = 100,
        users: list[int] | None = None,
        batch_users: int = 1024,
        verbose: bool = False,
    ) -> dict[int, list[int]]:
        """
        Top-N unseen items for each user by inner product (exact search; at this
        catalog size a full matrix product is faster than an ANN index).

        Args:
            user_history: {user_idx: items to exclude (train / train+val)}
            users:        users to serve (default: keys of user_history)
        """
        self.model.eval()
        users = list(user_history) if users is None else list(users)
        item_emb = self.all_item_embeddings()
        out: dict[int, list[int]] = {}
        for s in range(0, len(users), batch_users):
            ub = users[s:s + batch_users]
            u = torch.as_tensor(ub, device=self.device)
            scores = (self._users(u) @ item_emb.T).cpu().numpy()
            for row, uid in enumerate(ub):
                seen = user_history.get(uid)
                if seen:
                    scores[row, list(seen)] = -np.inf
            k = min(top_n, self.n_items)
            top = np.argpartition(-scores, k - 1, axis=1)[:, :k]
            part = np.take_along_axis(scores, top, axis=1)
            order = np.argsort(-part, axis=1)
            ranked = np.take_along_axis(top, order, axis=1)
            for row, uid in enumerate(ub):
                out[uid] = ranked[row].tolist()
        if verbose:
            print(f"[TwoTower] Candidates for {len(out):,} users (top_n={top_n})")
        return out

    @torch.no_grad()
    def score_candidates(self, pool: dict[int, list[int]]) -> dict[int, np.ndarray]:
        """Retrieval score <u, v> for every (user, candidate) in the pool, in pool order."""
        self.model.eval()
        item_emb = self.all_item_embeddings()
        users = list(pool)
        out: dict[int, np.ndarray] = {}
        for s in range(0, len(users), 1024):
            ub = users[s:s + 1024]
            ue = self._users(torch.as_tensor(ub, device=self.device))
            for row, uid in enumerate(ub):
                idx = torch.as_tensor(pool[uid], device=self.device)
                out[uid] = (item_emb[idx] @ ue[row]).cpu().numpy()
        return out

    def save(self, path: str) -> None:
        from pathlib import Path
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path)

    def load(self, path: str) -> None:
        self.model.load_state_dict(torch.load(path, map_location=self.device))


def make_recall_val_fn(
    retriever: TwoTowerRetriever,
    val_items: dict[int, set[int]],
    user_history: dict[int, set[int]],
    n: int = 100,
    n_users: int = 1000,
    seed: int = 42,
) -> Callable[[], float]:
    """
    Validation Recall@n on a fixed random sample of users (relevant validation
    items, training items excluded). The test split is never used.
    """
    from src.evaluation.metrics import recall_at_k

    rng = np.random.default_rng(seed)
    pool = [u for u, rel in val_items.items() if rel]
    sample = rng.choice(pool, size=min(n_users, len(pool)), replace=False).tolist()
    hist = {u: user_history.get(u, set()) for u in sample}

    def val_fn() -> float:
        cands = retriever.get_all_candidates(hist, top_n=n)
        return float(np.mean([recall_at_k(cands[u], val_items[u], n) for u in sample]))

    return val_fn
