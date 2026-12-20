"""
Prepare everything the Streamlit demo needs (run once before `streamlit run`).

    python -m demo.prepare

Reuses the checkpoints written by the notebooks when they exist and trains the
missing ones with exactly the notebook settings:

    experiments/results/two_tower_checkpoint.pt   Two-Tower retriever      (nb 07)
    experiments/results/neumf_checkpoint.pt       original NeuMF           (nb 04)
    experiments/results/neumf_features_hardneg.pt NeuMF + features, hard negatives (nb 09)
    experiments/results/demo_svd.pkl              SVD for the original funnel
    experiments/results/demo_meta.json            fusion alpha chosen on validation

None of these files are tracked by git (*.pt, *.pkl, results/*.json).
"""

from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

import numpy as np

from src.data.loader import MovieLensLoader
from src.models.ncf_model import NeuMF, NeuMFWithFeatures, NCFTrainer, get_device, make_ranking_val_fn
from src.models.stage2 import HardNegativeSampler, fuse_rankings, make_funnel_val_fn, mean_ndcg, neumf_logits
from src.models.svd_model import SVDCandidateGenerator
from src.models.two_tower import (TwoTowerModel, TwoTowerRetriever, build_item_features,
                                  build_user_features, make_recall_val_fn)
from src.utils.helpers import load_config, set_seed

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "experiments" / "results"
PATHS = {
    "tt": RES / "two_tower_checkpoint.pt",
    "ncf": RES / "neumf_checkpoint.pt",
    "s2": RES / "neumf_features_hardneg.pt",
    "svd": RES / "demo_svd.pkl",
    "meta": RES / "demo_meta.json",
}
SEED = 42


def load_data(config):
    d = config["data"]
    loader = MovieLensLoader(
        data_path=str(ROOT / "data" / "raw" / "ml-1m"), test_ratio=d["test_ratio"], val_ratio=d["val_ratio"],
        min_interactions=d["min_interactions"], random_seed=d["random_seed"],
        relevance_threshold=d["relevance_threshold"],
    )
    ratings, movies, users = loader.load_all()
    train_df, val_df, test_df = loader.temporal_split()
    return loader, movies, users, train_df, val_df, test_df


def build_models(config, loader, movies, users, device):
    """Construct the three neural models (untrained) with the configured sizes."""
    tt_cfg, ncf_cfg = config["stage1"]["two_tower"], config["stage2"]["ncf"]
    user_feats = build_user_features(users, loader.user2idx, loader.n_users)
    item_feats = build_item_features(movies, loader.item2idx, loader.n_items)
    tt = TwoTowerRetriever(
        TwoTowerModel(loader.n_users, loader.n_items, id_dim=tt_cfg["id_dim"], feat_dim=tt_cfg["feat_dim"],
                      hidden_dim=tt_cfg["hidden_dim"], out_dim=tt_cfg["out_dim"], dropout=tt_cfg["dropout"]),
        user_feats, item_feats, temperature=tt_cfg["temperature"], lr=tt_cfg["lr"], device=device, seed=SEED)
    common = dict(mf_dim=ncf_cfg["mf_dim"], mlp_layers=ncf_cfg["mlp_layers"], dropout=ncf_cfg["dropout"])
    ncf = NCFTrainer(NeuMF(loader.n_users, loader.n_items, **common),
                     lr=ncf_cfg["lr"], weight_decay=ncf_cfg["weight_decay"], device=device)
    s2 = NCFTrainer(NeuMFWithFeatures(loader.n_users, loader.n_items, user_feats, item_feats,
                                      feat_dim=ncf_cfg["feat_dim"], **common),
                    lr=ncf_cfg["lr"], weight_decay=ncf_cfg["weight_decay"], device=device)
    return tt, ncf, s2


def main() -> None:
    t0 = time.time()
    config = load_config(str(ROOT / "experiments" / "config.yaml"))
    device = get_device()
    loader, movies, users, train_df, val_df, test_df = load_data(config)
    ncf_cfg, tt_cfg = config["stage2"]["ncf"], config["stage1"]["two_tower"]
    train_history = loader.get_user_history(train_df)
    val_items = loader.get_test_items(val_df)
    N = config["stage1"]["top_n_candidates"]

    set_seed(SEED)
    tt, ncf, s2 = build_models(config, loader, movies, users, device)

    # --- Two-Tower ---
    if PATHS["tt"].exists():
        tt.load(str(PATHS["tt"]))
    else:
        tt.fit(train_df[train_df["rating"] >= config["data"]["relevance_threshold"]],
               n_epochs=tt_cfg["n_epochs"], batch_size=tt_cfg["batch_size"], patience=tt_cfg["patience"],
               val_fn=make_recall_val_fn(tt, val_items, train_history, n=100, seed=SEED))
        tt.save(str(PATHS["tt"]))
    train_pool = tt.get_all_candidates({u: train_history.get(u, set()) for u in range(loader.n_users)}, top_n=200)
    val_pool = {u: train_pool[u][:N] for u in val_items}

    # --- Original NeuMF ---
    if PATHS["ncf"].exists():
        ncf.load(str(PATHS["ncf"]))
    else:
        set_seed(SEED)
        ncf.train(lambda e: loader.generate_negatives(train_df, ncf_cfg["n_negatives"],
                                                      ncf_cfg["explicit_negatives"], seed=SEED + e),
                  n_epochs=ncf_cfg["n_epochs"], batch_size=ncf_cfg["batch_size"], patience=ncf_cfg["patience"],
                  val_fn=make_ranking_val_fn(ncf, val_items, train_history, loader.n_items,
                                             n_users=ncf_cfg["val_users"], seed=SEED))
        ncf.save(str(PATHS["ncf"]))

    # --- NeuMF + features, hard negatives ---
    if PATHS["s2"].exists():
        s2.load(str(PATHS["s2"]))
    else:
        set_seed(SEED)
        s2.train(HardNegativeSampler(loader, train_df, train_pool, n_hard=2, n_random=2, rank_lo=20, seed=SEED,
                                     explicit_negatives=ncf_cfg["explicit_negatives"]),
                 n_epochs=ncf_cfg["n_epochs"], batch_size=ncf_cfg["batch_size"], patience=ncf_cfg["patience"],
                 val_fn=make_funnel_val_fn(s2, val_pool, val_items))
        s2.save(str(PATHS["s2"]))

    # --- SVD (scikit-surprise, pickled) ---
    if not PATHS["svd"].exists():
        svd = SVDCandidateGenerator(**config["stage1"]["svd"], random_seed=config["data"]["random_seed"])
        svd.fit(train_df, loader.idx2user, loader.idx2item)
        with open(PATHS["svd"], "wb") as f:
            pickle.dump(svd, f)

    # --- Fusion alpha on validation (for these exact checkpoints) ---
    alphas = np.round(np.linspace(0, 1, 11), 2)
    tt_val, lg_val = tt.score_candidates(val_pool), neumf_logits(s2, val_pool)
    curve = [mean_ndcg(fuse_rankings(val_pool, tt_val, lg_val, a, k=10), val_items) for a in alphas]
    alpha = float(alphas[int(np.argmax(curve))])
    PATHS["meta"].write_text(json.dumps({
        "alpha": alpha, "alpha_grid": alphas.tolist(), "val_ndcg10": curve, "N": N,
    }, indent=2))
    print(f"\nDemo ready in {time.time() - t0:.0f}s — fusion alpha (validation) = {alpha}")


if __name__ == "__main__":
    main()
