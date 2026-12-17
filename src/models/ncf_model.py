"""
Stage 2 — Neural Collaborative Filtering (NeuMF).

Based on:
    He et al., "Neural Collaborative Filtering," WWW 2017.
    https://dl.acm.org/doi/10.1145/3038912.3052569

Architecture:
    Two parallel branches:
      • GMF (Generalized Matrix Factorization) — element-wise product of embeddings
      • MLP — concatenated embeddings through fully-connected layers
    Final layer: concatenate GMF output + MLP output → FC(1) → Sigmoid

Training:
    - Binary Cross-Entropy loss; label y = 1 iff rating >= 4 (proposal, Eq. 1)
    - Negatives: n_neg random unobserved items per positive, RE-SAMPLED every
      epoch (as in He et al.), plus watched-but-disliked items (rating < 4)
    - Adam optimizer
    - Early stopping on validation NDCG@10 (best weights are restored)
    - Device: MPS (Apple Silicon) > CUDA > CPU

Usage:
    model = NeuMF(n_users, n_items)
    trainer = NCFTrainer(model, device="mps")
    trainer.train(lambda epoch: loader.generate_negatives(train_df, 4, seed=epoch),
                  n_epochs=20, val_fn=make_ranking_val_fn(trainer, val_items, history))
    recs = trainer.recommend_all(candidates_per_user, k=10)
"""

import copy
from typing import Callable

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Device selection (MPS → CUDA → CPU)
# ---------------------------------------------------------------------------

def get_device() -> torch.device:
    """Select the best available device: MPS > CUDA > CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# PyTorch Dataset
# ---------------------------------------------------------------------------

class NCFDataset(Dataset):
    """Dataset wrapping (user_idx, item_idx, label) triples."""

    def __init__(self, df: pd.DataFrame):
        """
        Args:
            df: DataFrame with columns [user_idx, item_idx, label]
        """
        self.users  = torch.LongTensor(df["user_idx"].values)
        self.items  = torch.LongTensor(df["item_idx"].values)
        self.labels = torch.FloatTensor(df["label"].values)

    def __len__(self) -> int:
        return len(self.users)

    def __getitem__(self, idx):
        return self.users[idx], self.items[idx], self.labels[idx]


# ---------------------------------------------------------------------------
# NeuMF Model
# ---------------------------------------------------------------------------

class NeuMF(nn.Module):
    """
    Neural Matrix Factorization model (NeuMF / NCF).

    Combines:
      - GMF: element-wise product of MF embeddings (linear interactions)
      - MLP: concatenated MLP embeddings through non-linear layers

    Args:
        n_users:    total number of users
        n_items:    total number of items
        mf_dim:     embedding dimension for the GMF branch
        mlp_layers: hidden sizes for the MLP branch [input → … → output]
                    The MLP embedding dim = mlp_layers[0] // 2
        dropout:    dropout probability applied after each MLP hidden layer
    """

    def __init__(
        self,
        n_users: int,
        n_items: int,
        mf_dim: int = 64,
        mlp_layers: list[int] = [256, 128, 64, 32],
        dropout: float = 0.2,
    ):
        super().__init__()

        # GMF branch embeddings
        self.mf_user_emb = nn.Embedding(n_users, mf_dim)
        self.mf_item_emb = nn.Embedding(n_items, mf_dim)

        # MLP branch embeddings (input dim = mlp_layers[0])
        mlp_emb_dim = mlp_layers[0] // 2
        self.mlp_user_emb = nn.Embedding(n_users, mlp_emb_dim)
        self.mlp_item_emb = nn.Embedding(n_items, mlp_emb_dim)

        # MLP layers
        mlp_modules = []
        input_size = mlp_layers[0]
        for output_size in mlp_layers[1:]:
            mlp_modules.append(nn.Linear(input_size, output_size))
            mlp_modules.append(nn.ReLU())
            mlp_modules.append(nn.Dropout(dropout))
            input_size = output_size
        self.mlp = nn.Sequential(*mlp_modules)

        # Final prediction layer: GMF (mf_dim) + MLP last hidden (mlp_layers[-1]) → 1
        self.predict_layer = nn.Linear(mf_dim + mlp_layers[-1], 1)
        self.sigmoid = nn.Sigmoid()

        self._init_weights()

    def _init_weights(self):
        """Xavier uniform init for embeddings and linear layers."""
        for m in self.modules():
            if isinstance(m, nn.Embedding):
                nn.init.xavier_uniform_(m.weight)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        user_ids: torch.LongTensor,
        item_ids: torch.LongTensor,
    ) -> torch.Tensor:
        """
        Args:
            user_ids: (batch_size,) user indices
            item_ids: (batch_size,) item indices

        Returns:
            (batch_size,) click probability in [0, 1]
        """
        # GMF branch
        gmf_u = self.mf_user_emb(user_ids)   # (B, mf_dim)
        gmf_i = self.mf_item_emb(item_ids)   # (B, mf_dim)
        gmf_out = gmf_u * gmf_i              # element-wise product

        # MLP branch
        mlp_u = self.mlp_user_emb(user_ids)  # (B, mlp_emb_dim)
        mlp_i = self.mlp_item_emb(item_ids)  # (B, mlp_emb_dim)
        mlp_input = torch.cat([mlp_u, mlp_i], dim=-1)  # (B, mlp_emb_dim*2)
        mlp_out = self.mlp(mlp_input)        # (B, mlp_layers[-1])

        # Fusion
        fusion = torch.cat([gmf_out, mlp_out], dim=-1)  # (B, mf_dim + mlp_layers[-1])
        logit = self.predict_layer(fusion).squeeze(-1)   # (B,)
        return self.sigmoid(logit)


class NeuMFWithFeatures(NeuMF):
    """
    NeuMF whose MLP branch also sees side information:
      user: gender, age group, occupation   (MovieLens users.dat)
      item: genre multi-hot, release-year bucket (movies.dat)

    Motivation (notebooks 07/08): Two-Tower uses these features, plain NeuMF
    only sees IDs, so it cannot exploit "this user likes 90s dramas"-type
    signals and learns nothing useful for sparse users/items.

    The feature tables are stored as buffers and looked up by ID inside
    forward(), so the call signature stays forward(user_ids, item_ids) and
    NCFTrainer works unchanged. The GMF branch is kept ID-only (as in He et al.).

    Args:
        user_feats: dict from build_user_features() -> gender, age, occupation
        item_feats: dict from build_item_features() -> genres, year
        feat_dim:   embedding size per categorical field (and for the genre
                    projection)
    """

    def __init__(
        self,
        n_users: int,
        n_items: int,
        user_feats: dict,
        item_feats: dict,
        feat_dim: int = 8,
        mf_dim: int = 64,
        mlp_layers: list[int] = [256, 128, 64, 32],
        dropout: float = 0.2,
    ):
        super().__init__(n_users, n_items, mf_dim, mlp_layers, dropout)
        as_long = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.long)
        self.register_buffer("u_gender", as_long(user_feats["gender"]))
        self.register_buffer("u_age", as_long(user_feats["age"]))
        self.register_buffer("u_occ", as_long(user_feats["occupation"]))
        self.register_buffer("i_year", as_long(item_feats["year"]))
        self.register_buffer("i_genres", torch.as_tensor(item_feats["genres"], dtype=torch.float32))

        n = lambda t: int(t.max().item()) + 1
        self.gender_emb = nn.Embedding(n(self.u_gender), feat_dim)
        self.age_emb = nn.Embedding(n(self.u_age), feat_dim)
        self.occ_emb = nn.Embedding(n(self.u_occ), feat_dim)
        self.year_emb = nn.Embedding(n(self.i_year), feat_dim)
        self.genre_proj = nn.Linear(self.i_genres.shape[1], feat_dim, bias=False)

        # First MLP layer now takes IDs + 5 feature blocks
        first = self.mlp[0]
        self.mlp[0] = nn.Linear(first.in_features + 5 * feat_dim, first.out_features)
        self._init_weights()

    def forward(self, user_ids: torch.LongTensor, item_ids: torch.LongTensor) -> torch.Tensor:
        gmf_out = self.mf_user_emb(user_ids) * self.mf_item_emb(item_ids)

        genres = self.i_genres[item_ids]
        genres = genres / genres.sum(-1, keepdim=True).clamp(min=1.0)   # mean over genres
        mlp_input = torch.cat([
            self.mlp_user_emb(user_ids), self.mlp_item_emb(item_ids),
            self.gender_emb(self.u_gender[user_ids]), self.age_emb(self.u_age[user_ids]),
            self.occ_emb(self.u_occ[user_ids]),
            self.genre_proj(genres), self.year_emb(self.i_year[item_ids]),
        ], dim=-1)
        mlp_out = self.mlp(mlp_input)

        logit = self.predict_layer(torch.cat([gmf_out, mlp_out], dim=-1)).squeeze(-1)
        return self.sigmoid(logit)


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class NCFTrainer:
    """
    Training and inference wrapper for NeuMF.

    Usage:
        trainer = NCFTrainer(model)
        trainer.train(epoch_data_fn, n_epochs=20, batch_size=2048, val_fn=val_fn)
        recs = trainer.recommend_all(candidates_per_user, k=10)
        full = trainer.recommend_full_catalog(users, user_history, n_items, k=None)
    """

    def __init__(
        self,
        model: NeuMF,
        lr: float = 1e-3,
        weight_decay: float = 1e-5,
        device: torch.device = None,
    ):
        self.device = device or get_device()
        self.model  = model.to(self.device)
        self.optimizer = torch.optim.Adam(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )
        self.criterion = nn.BCELoss()
        self.train_losses: list[float] = []
        self.val_scores: list[float] = []
        self.best_epoch: int | None = None

        print(f"[NeuMF] Device: {self.device}")
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"[NeuMF] Trainable parameters: {n_params:,}")

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def _run_epoch(self, df: pd.DataFrame, batch_size: int) -> float:
        """One pass over a labelled DataFrame. Batches are sliced from tensors
        directly (much faster than a per-sample Dataset/DataLoader)."""
        users  = torch.tensor(df["user_idx"].to_numpy(), dtype=torch.long)
        items  = torch.tensor(df["item_idx"].to_numpy(), dtype=torch.long)
        labels = torch.tensor(df["label"].to_numpy(), dtype=torch.float32)
        perm = torch.randperm(len(users))

        self.model.train()
        total, n_batches = 0.0, 0
        for start in range(0, len(perm), batch_size):
            idx = perm[start: start + batch_size]
            u = users[idx].to(self.device)
            i = items[idx].to(self.device)
            y = labels[idx].to(self.device)

            self.optimizer.zero_grad()
            loss = self.criterion(self.model(u, i), y)
            loss.backward()
            self.optimizer.step()
            total += loss.item()
            n_batches += 1
        return total / max(n_batches, 1)

    def train(
        self,
        epoch_data: pd.DataFrame | Callable[[int], pd.DataFrame],
        n_epochs: int = 20,
        batch_size: int = 2048,
        val_fn: Callable[[], float] | None = None,
        patience: int = 3,
    ) -> None:
        """
        Train NeuMF.

        Args:
            epoch_data: either a fixed labelled DataFrame [user_idx, item_idx, label]
                        or a function epoch -> DataFrame (fresh negatives every epoch)
            n_epochs:   maximum number of epochs
            batch_size: mini-batch size
            val_fn:     function returning a validation score (higher = better),
                        e.g. NDCG@10 on the validation split. Enables early stopping.
            patience:   stop after this many epochs without validation improvement
        """
        best_score, best_state, bad_epochs = -np.inf, None, 0

        for epoch in range(1, n_epochs + 1):
            df = epoch_data(epoch) if callable(epoch_data) else epoch_data
            avg_loss = self._run_epoch(df, batch_size)
            self.train_losses.append(avg_loss)

            msg = f"  Epoch {epoch:>3}/{n_epochs} | Loss: {avg_loss:.4f}"
            if val_fn is not None:
                score = val_fn()
                self.val_scores.append(score)
                msg += f" | Val NDCG@10: {score:.4f}"
                if score > best_score:
                    best_score, bad_epochs, self.best_epoch = score, 0, epoch
                    best_state = copy.deepcopy(self.model.state_dict())
                    msg += "  *"
                else:
                    bad_epochs += 1
            print(msg)

            if val_fn is not None and bad_epochs >= patience:
                print(f"  Early stopping — best epoch {self.best_epoch} (Val NDCG@10 = {best_score:.4f})")
                break

        if best_state is not None:
            self.model.load_state_dict(best_state)

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    @torch.no_grad()
    def score_pairs(
        self,
        users: np.ndarray,
        items: np.ndarray,
        batch_size: int = 65536,
    ) -> np.ndarray:
        """Predicted probability for arbitrary (user, item) pairs."""
        self.model.eval()
        out = []
        for start in range(0, len(users), batch_size):
            u = torch.tensor(np.asarray(users[start: start + batch_size]), dtype=torch.long, device=self.device)
            i = torch.tensor(np.asarray(items[start: start + batch_size]), dtype=torch.long, device=self.device)
            out.append(self.model(u, i).float().cpu().numpy())
        return np.concatenate(out) if out else np.array([], dtype=np.float32)

    def score_candidates(self, user_idx: int, candidates: list[int]) -> np.ndarray:
        """Score a list of candidate items for a single user."""
        items = np.asarray(candidates, dtype=np.int64)
        return self.score_pairs(np.full(len(items), user_idx), items)

    def recommend_from_candidates(self, user_idx: int, candidates: list[int], k: int | None = 10) -> list[int]:
        """Re-rank one user's candidates and return the top-K (k=None → all, re-ranked)."""
        if not candidates:
            return []
        scores = self.score_candidates(user_idx, candidates)
        order = np.argsort(-scores, kind="stable")
        if k is not None:
            order = order[:k]
        return [candidates[j] for j in order]

    def recommend_all(
        self,
        candidates_per_user: dict[int, list[int]],
        k: int | None = 10,
        verbose: bool = True,
    ) -> dict[int, list[int]]:
        """
        Re-rank pre-generated candidates for all users in one batched pass.

        Args:
            candidates_per_user: {user_idx: [candidate item_idx]}
            k: final list size (None = return the whole candidate list re-ranked)

        Returns:
            {user_idx: [top-K item_idx]}
        """
        users = list(candidates_per_user.keys())
        lens = np.array([len(candidates_per_user[u]) for u in users])
        flat_u = np.repeat(np.array(users, dtype=np.int64), lens)
        flat_i = np.concatenate([np.asarray(candidates_per_user[u], dtype=np.int64) for u in users]) \
                 if users else np.array([], dtype=np.int64)
        if verbose:
            print(f"[NeuMF] Scoring {len(flat_u):,} (user, candidate) pairs ...")
        scores = self.score_pairs(flat_u, flat_i)

        recs, offset = {}, 0
        for u, n in zip(users, lens):
            sc, it = scores[offset: offset + n], flat_i[offset: offset + n]
            order = np.argsort(-sc, kind="stable")
            if k is not None:
                order = order[:k]
            recs[u] = it[order].tolist()
            offset += n
        return recs

    @torch.no_grad()
    def recommend_full_catalog(
        self,
        users: list[int],
        user_history: dict[int, set[int]],
        n_items: int,
        k: int | None = 20,
        user_batch: int = 256,
    ) -> dict[int, list[int]]:
        """
        Score EVERY item for every user (NCF-only baseline), exclude seen items.

        Returns:
            {user_idx: ranked unseen items} (top-K, or the full ranking if k=None)
        """
        self.model.eval()
        recs = {}
        all_items = torch.arange(n_items, device=self.device)
        for start in range(0, len(users), user_batch):
            batch = users[start: start + user_batch]
            u = torch.as_tensor(batch, device=self.device).repeat_interleave(n_items)
            i = all_items.repeat(len(batch))
            scores = self.model(u, i).view(len(batch), n_items).float().cpu().numpy()
            for row, user in zip(scores, batch):
                seen = user_history.get(user)
                if seen:
                    row[list(seen)] = -np.inf
                n_valid = n_items - (len(seen) if seen else 0)
                kk = n_valid if k is None else min(k, n_valid)
                top = np.argpartition(-row, kk - 1)[:kk]
                recs[user] = top[np.argsort(-row[top], kind="stable")].tolist()
        return recs

    def evaluate_logloss(self, labelled_df: pd.DataFrame) -> float:
        """Logloss on a labelled pointwise set (see MovieLensLoader.build_pointwise_eval_set)."""
        from src.evaluation.metrics import log_loss
        p = self.score_pairs(labelled_df["user_idx"].values, labelled_df["item_idx"].values)
        return log_loss(labelled_df["label"].values, p)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        """Save model weights to disk."""
        from pathlib import Path
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path)
        print(f"[NeuMF] Model saved → {path}")

    def load(self, path: str) -> None:
        """Load model weights from disk."""
        self.model.load_state_dict(torch.load(path, map_location=self.device))
        self.model.to(self.device)
        print(f"[NeuMF] Model loaded ← {path}")


# ---------------------------------------------------------------------------
# Validation helper (early stopping)
# ---------------------------------------------------------------------------

def make_ranking_val_fn(
    trainer: NCFTrainer,
    val_items: dict[int, set[int]],
    user_history: dict[int, set[int]],
    n_items: int,
    n_users: int = 1000,
    k: int = 10,
    seed: int = 42,
) -> Callable[[], float]:
    """
    Build a function that returns NDCG@k on the VALIDATION split for a fixed
    random sample of users (full-catalog ranking, train items excluded).
    Used for early stopping, so that the TEST split is never looked at
    while choosing the number of epochs.
    """
    from src.evaluation.metrics import ndcg_at_k

    rng = np.random.default_rng(seed)
    users = [u for u, rel in val_items.items() if rel]
    if len(users) > n_users:
        users = rng.choice(users, size=n_users, replace=False).tolist()

    def val_fn() -> float:
        recs = trainer.recommend_full_catalog(users, user_history, n_items, k=k)
        return float(np.mean([ndcg_at_k(recs[u], val_items[u], k) for u in users]))

    return val_fn
