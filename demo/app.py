"""
Streamlit demo — Two-Stage Funnel Recommender on MovieLens 1M

    python -m demo.prepare            # once: checks / trains models, picks alpha
    streamlit run demo/app.py

Pick a test user, see what they liked in the training period, and compare the
top-10 lists of the different systems side by side. ✅ marks movies the user
actually rated >= 4 in the (unseen) test period.
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import streamlit as st

from demo.prepare import PATHS, build_models, load_data
from src.evaluation.metrics import ndcg_at_k
from src.evaluation.segments import user_activity_buckets
from src.models.cbf_model import ContentBasedCandidateGenerator
from src.data.preprocessor import MovieLensPreprocessor
from src.models.ncf_model import get_device
from src.models.popularity_model import PopularityRecommender
from src.models.stage2 import fuse_rankings, neumf_logits
from src.utils.helpers import load_config

K = 10
AGE = {1: "<18", 18: "18–24", 25: "25–34", 35: "35–44", 45: "45–49", 50: "50–55", 56: "56+"}
OCCUPATION = ["other", "academic/educator", "artist", "clerical/admin", "college/grad student",
              "customer service", "doctor/health care", "executive/managerial", "farmer", "homemaker",
              "K-12 student", "lawyer", "programmer", "retired", "sales/marketing", "scientist",
              "self-employed", "technician/engineer", "tradesman/craftsman", "unemployed", "writer"]
SYSTEMS = {
    "Popularity": "Most-rated movies, same list for everyone",
    "NCF-only": "NeuMF scores the whole catalog (single stage)",
    "Original funnel": "SVD + CBF → top-N → NeuMF (intermediate report)",
    "Two-Tower only": "Two-Tower retriever's own ranking",
    "Improved funnel": "Two-Tower → top-N → NeuMF (+features, hard negatives)",
    "Fusion ⭐": "α·Two-Tower + (1−α)·NeuMF on the Two-Tower top-N",
}
DEFAULT_SYSTEMS = ["Original funnel", "Two-Tower only", "Fusion ⭐"]

st.set_page_config(page_title="Two-Stage Funnel Recommender", page_icon="🎬", layout="wide")


# ---------------------------------------------------------------------------
# Loading (cached across reruns)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading data and models…")
def load_everything():
    missing = [p.name for k, p in PATHS.items() if not p.exists()]
    if missing:
        return None, missing
    config = load_config(str(ROOT / "experiments" / "config.yaml"))
    loader, movies, users, train_df, val_df, test_df = load_data(config)
    device = get_device()
    tt, ncf, s2 = build_models(config, loader, movies, users, device)
    tt.load(str(PATHS["tt"])); ncf.load(str(PATHS["ncf"])); s2.load(str(PATHS["s2"]))
    with open(PATHS["svd"], "rb") as f:
        svd = pickle.load(f)
    pop = PopularityRecommender(loader.n_items); pop.fit(train_df)
    cbf = ContentBasedCandidateGenerator()
    cbf.fit(MovieLensPreprocessor().genre_one_hot_indexed(movies, loader.item2idx))
    cbf.build_user_profiles(train_df, n_users=loader.n_users)

    test_items = loader.get_test_items(test_df)
    test_users = sorted(test_items)
    movie_info = movies.assign(item_idx=movies["item_id"].map(loader.item2idx)).dropna(subset=["item_idx"])
    movie_info = movie_info.astype({"item_idx": int}).set_index("item_idx")
    user_info = users.assign(user_idx=users["user_id"].map(loader.user2idx)).dropna(subset=["user_idx"])
    user_info = user_info.astype({"user_idx": int}).set_index("user_idx")

    return dict(
        loader=loader, train_df=train_df, movie_info=movie_info, user_info=user_info,
        user_history=loader.get_user_history(train_df, val_df), test_items=test_items, test_users=test_users,
        buckets=user_activity_buckets(train_df, test_users, q=4),
        train_counts=train_df.groupby("user_idx").size(),
        tt=tt, ncf=ncf, s2=s2, svd=svd, pop=pop, cbf=cbf,
        meta=json.loads(PATHS["meta"].read_text()),
    ), []


def recommend(D, u: int, N: int, alpha: float) -> tuple[dict[str, list[int]], dict]:
    """Top-K list of every system for user u (train + validation movies excluded)."""
    seen = D["user_history"].get(u, set())
    recs = {"Popularity": D["pop"].get_candidates(seen, top_n=K)}
    recs["NCF-only"] = D["ncf"].recommend_full_catalog([u], {u: seen}, D["loader"].n_items, k=K)[u]

    orig_pool = ContentBasedCandidateGenerator.union_candidates(
        {u: D["svd"].get_candidates(u, seen, top_n=N)}, {u: D["cbf"].get_candidates(u, seen, top_n=N)},
        max_candidates=N)
    recs["Original funnel"] = D["ncf"].recommend_all(orig_pool, k=K, verbose=False)[u]

    tt_pool = D["tt"].get_all_candidates({u: seen}, top_n=N)
    tt_scores, s2_logits = D["tt"].score_candidates(tt_pool), neumf_logits(D["s2"], tt_pool)
    recs["Two-Tower only"] = tt_pool[u][:K]
    recs["Improved funnel"] = D["s2"].recommend_all(tt_pool, k=K, verbose=False)[u]
    recs["Fusion ⭐"] = fuse_rankings(tt_pool, tt_scores, s2_logits, alpha, k=K)[u]
    detail = dict(tt_pool=tt_pool[u], tt_scores=tt_scores[u], s2_logits=s2_logits[u],
                  orig_pool=orig_pool[u], n_unseen=D["loader"].n_items - len(seen))
    return recs, detail


def movie_line(D, i: int, relevant: set[int], rank: int | None = None) -> str:
    m = D["movie_info"].loc[i]
    genres = m["genres"].replace("|", ", ")
    prefix = f"**{rank}.** " if rank is not None else ""
    if i in relevant:
        return f"{prefix}✅ :green[**{m['title']}**]  \n<small>{genres}</small>"
    return f"{prefix}{m['title']}  \n<small style='color:gray'>{genres}</small>"


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
D, missing = load_everything()
if D is None:
    st.error("Demo files are missing: " + ", ".join(missing) + ".  \nRun `python -m demo.prepare` first.")
    st.stop()

st.title("🎬 Two-Stage Funnel Recommender")
st.caption("MovieLens 1M · Stage 1 candidate generation → Stage 2 deep scoring · "
           "temporal split, relevance = rating ≥ 4")

# ---- Sidebar ----
with st.sidebar:
    st.header("User")
    groups = ["All users"] + [f"{b} training ratings" for b in D["buckets"].cat.categories]
    group = st.selectbox("Activity group", groups,
                         help="Users split into quartiles by how many movies they rated in the training period. "
                              "The first group are the sparse (cold-start-like) users.")
    pool_users = D["test_users"] if group == "All users" else \
        D["buckets"].index[D["buckets"].astype(str) == group.split(" ")[0]].tolist()
    pool_users = [int(x) for x in pool_users]
    to_uid = lambda u: int(D["user_info"].loc[u, "user_id"])

    if "user" not in st.session_state or st.session_state.user not in pool_users:
        st.session_state.user = pool_users[0]
    if st.button("🎲 Random user", use_container_width=True):
        st.session_state.user = int(np.random.choice(pool_users))
    u = st.selectbox("MovieLens user ID", pool_users, index=pool_users.index(st.session_state.user),
                     format_func=lambda x: str(to_uid(x)))
    st.session_state.user = u

    st.header("Funnel settings")
    N = st.select_slider("Candidate pool size N (Stage 1)", options=[50, 100, 200], value=D["meta"]["N"])
    alpha = st.slider("Fusion weight α", 0.0, 1.0, float(D["meta"]["alpha"]), 0.1,
                      help="α = 1 → Two-Tower order only, α = 0 → NeuMF order only. "
                           f"Value chosen on the validation split: {D['meta']['alpha']}")
    shown = st.multiselect("Systems to compare", list(SYSTEMS), default=DEFAULT_SYSTEMS, max_selections=4)

recs, detail = recommend(D, u, N, alpha)
relevant = D["test_items"][u]
info = D["user_info"].loc[u]

tab_recs, tab_funnel, tab_results = st.tabs(["🎯 Recommendations", "🔍 How the funnel works", "📊 Results"])

# ---- Tab 1: recommendations ----
with tab_recs:
    n_train = int(D["train_counts"].get(u, 0))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("User", f"#{to_uid(u)}")
    c2.metric("Profile", f"{'F' if info['gender'] == 'F' else 'M'} · {AGE.get(int(info['age']), '?')}")
    c3.metric("Training ratings", n_train, help=f"Activity group: {D['buckets'][u]}")
    c4.metric("Liked in test period", len(relevant), help="Movies rated ≥ 4 after the training period")
    st.caption(f"Occupation: {OCCUPATION[int(info['occupation'])]}")

    hist = D["train_df"][(D["train_df"]["user_idx"] == u) & (D["train_df"]["rating"] >= 4)]
    hist = hist.sort_values("timestamp", ascending=False).head(12)
    with st.expander(f"❤️ What this user liked in the training period (latest {len(hist)})", expanded=True):
        cols = st.columns(3)
        for j, (_, r) in enumerate(hist.iterrows()):
            m = D["movie_info"].loc[r["item_idx"]]
            cols[j % 3].markdown(f"{'★' * int(r['rating'])} {m['title']}  \n<small style='color:gray'>"
                                 f"{m['genres'].replace('|', ', ')}</small>", unsafe_allow_html=True)

    if not shown:
        st.info("Select at least one system in the sidebar.")
    else:
        st.subheader("Top-10 recommendations")
        st.caption("✅ = the user really watched this movie later and rated it ≥ 4 (the models never saw it).")
        cols = st.columns(len(shown))
        for col, name in zip(cols, shown):
            lst = recs[name]
            hits = sum(i in relevant for i in lst)
            with col:
                st.markdown(f"#### {name}")
                st.caption(SYSTEMS[name])
                m1, m2 = st.columns(2)
                m1.metric("Hits", f"{hits}/10")
                m2.metric("NDCG@10", f"{ndcg_at_k(lst, relevant, K):.3f}")
                for rank, i in enumerate(lst, 1):
                    st.markdown(movie_line(D, i, relevant, rank), unsafe_allow_html=True)

    with st.expander(f"🎯 Movies the user liked in the test period ({len(relevant)}) — who found them?"):
        rows = [{"Movie": D["movie_info"].loc[i, "title"],
                 **{name: "✅" if i in recs[name] else "" for name in SYSTEMS}} for i in relevant]
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

# ---- Tab 2: funnel walk-through ----
with tab_funnel:
    pool = detail["tt_pool"]
    in_pool = [i for i in relevant if i in set(pool)]
    st.subheader("From 3,706 movies to 10 recommendations (improved funnel)")
    f1, f2, f3, f4 = st.columns(4)
    f1.metric("Catalog", f"{D['loader'].n_items:,}")
    f2.metric("Not yet seen", f"{detail['n_unseen']:,}", help="Training and validation movies removed")
    f3.metric(f"Stage 1: Two-Tower top-{N}", N,
              f"{len(in_pool)}/{len(relevant)} liked movies kept", delta_color="off")
    f4.metric("Stage 2: final list", K, f"{sum(i in relevant for i in recs['Fusion ⭐'])} hits", delta_color="off")
    st.caption("Stage 1 must keep the liked movies in the pool — anything it drops can never be recommended. "
               "Stage 2 only re-orders the pool.")

    z = lambda x: (x - x.mean()) / (x.std() or 1.0)
    fused = alpha * z(detail["tt_scores"]) + (1 - alpha) * z(detail["s2_logits"])
    rank_of = lambda s: pd.Series(s).rank(ascending=False, method="first").astype(int).to_numpy()
    table = pd.DataFrame({
        "Movie": [D["movie_info"].loc[i, "title"] for i in pool],
        "Liked later": ["✅" if i in relevant else "" for i in pool],
        "Two-Tower rank": rank_of(detail["tt_scores"]),
        "NeuMF rank": rank_of(detail["s2_logits"]),
        f"Fusion rank (α={alpha:.1f})": rank_of(fused),
    }).sort_values(f"Fusion rank (α={alpha:.1f})")
    st.markdown(f"**The {N} Stage 1 candidates, re-ranked** — sorted by the fused score; "
                "compare how each model ranks the same movie.")
    st.dataframe(table, hide_index=True, use_container_width=True, height=380)

    st.markdown("**Effect of α for this user** (NDCG@10 of the fused list)")
    tt_pool = {u: pool}
    grid = np.round(np.linspace(0, 1, 11), 2)
    curve = [ndcg_at_k(fuse_rankings(tt_pool, {u: detail["tt_scores"]}, {u: detail["s2_logits"]}, a, k=K)[u],
                       relevant, K) for a in grid]
    st.line_chart(pd.DataFrame({"NDCG@10": curve}, index=pd.Index(grid, name="α")), height=220)
    st.caption(f"α chosen on the validation split for all users: {D['meta']['alpha']}. "
               "Single users vary a lot; the validation choice is the best on average.")

# ---- Tab 3: offline results ----
with tab_results:
    res = ROOT / "experiments" / "results" / "seeds_coldstart_metrics.json"
    fig_dir = ROOT / "reports" / "final_report"
    st.subheader("Offline evaluation on all 5,741 test users (3 seeds, mean ± std)")
    if res.exists():
        o = pd.DataFrame(json.loads(res.read_text())["overall"]).set_index("index")
        o = pd.DataFrame({m: o[f"{m} mean"].map("{:.4f}".format) + " ± " + o[f"{m} std"].map("{:.4f}".format)
                          for m in ["NDCG@10", "Recall@10", "Precision@10"]})
        st.dataframe(o, use_container_width=True)
    else:
        st.info("Run notebooks/10_seeds_coldstart.ipynb to produce this table.")
    for name, caption in [("fig_seeds_overall.png", "All systems, 3 seeds"),
                          ("fig_coldstart_users.png", "Quality by user activity — sparse users on the left"),
                          ("fig_coldstart_items.png", "Popular vs long-tail movies, catalog coverage")]:
        if (fig_dir / name).exists():
            st.image(str(fig_dir / name), caption=caption, use_container_width=True)
