# 🎬 A Two-Stage Funnel Recommendation Architecture

> **Integrating Candidate Generation with Deep Learning Scoring on the MovieLens Dataset**

**Course:** Recommendation Systems — MSc Computer Engineering, Atatürk University  
**Student:** Hüseyin Sefa Akçay (26040201005)  
**Instructor:** Asst. Prof. Resul Tugay  

---

## 📌 Table of Contents

1. [Project Overview](#-project-overview)
2. [Architecture](#-architecture)
3. [Dataset](#-dataset)
4. [Methods](#-methods)
5. [Evaluation](#-evaluation)
6. [Project Structure](#-project-structure)
7. [Installation & Setup](#-installation--setup)
8. [Usage](#-usage)
9. [Results](#-results)
10. [Timeline & Deliverables](#-timeline--deliverables)
11. [References](#-references)

---

## 🎯 Project Overview

Modern industrial recommendation systems face a fundamental trade-off between **computational latency** and **ranking expressiveness** when dealing with large item catalogs. Platforms such as YouTube, Netflix, and Amazon resolve this using a **Funnel Architecture** — a multi-stage pipeline that progressively narrows the item space from millions of candidates to a small, personalized ranked list.

This project implements a small-scale academic simulation of such a two-stage funnel on the **MovieLens 1M** dataset and rigorously evaluates whether this architecture preserves the accuracy of single-stage deep learning models.

### Problem Statement

> *Given a user's historical rating interactions, generate a personalized Top-K list of movies that maximizes recommendation quality (Precision, Recall, NDCG), while simulating the retrieval-then-rank paradigm used in production recommender systems.*

### Goals

| Goal | Description |
|------|-------------|
| **Stage 1** | Narrow the full 3,706-movie catalog to a Top-N candidate pool per user using fast retrieval models (SVD + CBF) |
| **Stage 2** | Re-rank the candidate pool using a deep Neural Collaborative Filtering (NeuMF) model |
| **Comparison** | Rigorously compare 3 configurations: SVD-only, NCF-only, and the full two-stage funnel |
| **Improvement** | Replace Stage 1 with a feature-aware Two-Tower retriever, then adapt Stage 2 to it (hard negatives, side features, score fusion) |
| **Analysis** | Study the effect of candidate pool size, data sparsity, and cold-start behavior on funnel performance |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    USER INTERACTION HISTORY                     │
│               (MovieLens 1M — Temporal Train Split)             │
└──────────────────────────┬──────────────────────────────────────┘
                           │
           ┌───────────────▼───────────────┐
           │     STAGE 1: CANDIDATE        │
           │        GENERATION             │
           │  ┌─────────────────────────┐  │
           │  │  SVD (Matrix Factorize) │  │
           │  │  Recall@N per user      │  │
           │  └────────────┬────────────┘  │
           │               │  UNION        │
           │  ┌────────────▼────────────┐  │
           │  │   CBF (Genre Profiles)  │  │
           │  │   Cosine Similarity     │  │
           │  └────────────┬────────────┘  │
           │               │               │
           │      Top-N Candidate Pool     │
           │      (N = 50 / 100 / 200)     │
           └───────────────┬───────────────┘
                           │
           ┌───────────────▼───────────────┐
           │    STAGE 2: SCORING &         │
           │        RANKING                │
           │  ┌─────────────────────────┐  │
           │  │  NeuMF (Neural MF)      │  │
           │  │  GMF + MLP branches     │  │
           │  │  BCE Loss, Adam, neg.   │  │
           │  │  sampling               │  │
           │  └────────────┬────────────┘  │
           └───────────────┬───────────────┘
                           │
           ┌───────────────▼───────────────┐
           │      FINAL TOP-K LIST         │
           │   (K = 5 / 10 / 20)           │
           └───────────────────────────────┘
```

**Improved funnel (notebooks 07–09):** Stage 1 becomes a **Two-Tower retriever** (user / movie towers
with IDs + demographics / genres / year), and Stage 2 becomes a NeuMF trained on **hard negatives**
from the retriever, with the same side features, whose score is **fused** with the retriever score:
`score = α · z(Two-Tower) + (1 − α) · z(NeuMF)`.

### NeuMF Model Architecture

```
User ID ──► User Embedding (MF dim=64) ──┐
Item ID ──► Item Embedding (MF dim=64) ──┤──► Element-wise Product ──► GMF Output ─┐
                                          │                                           ├──► FC → Sigmoid
User ID ──► User Embedding (MLP dim=64) ─┤──► Concat ──► [256→128→64→32] ─────────►┘
Item ID ──► Item Embedding (MLP dim=64) ─┘
```

---

## 📊 Dataset

**MovieLens 1M** — a classic benchmark for recommender systems research.

| Attribute | Value |
|-----------|-------|
| Source | [grouplens.org/datasets/movielens/1m/](https://grouplens.org/datasets/movielens/1m/) |
| Users | 6,040 |
| Movies | 3,706 |
| Ratings | 1,000,209 |
| Rating Scale | 1–5 stars |
| Sparsity | ~95.5% |
| Time Range | 2000–2003 |

**Files:**
- `ratings.dat` — `UserID::MovieID::Rating::Timestamp`
- `movies.dat` — `MovieID::Title::Genres`
- `users.dat` — `UserID::Gender::Age::Occupation::Zip`

**Train / Validation / Test Split:**  
Temporal split per user: last 10% of ratings → test, previous 10% → validation, remaining 80% → train. This prevents data leakage and simulates a realistic evaluation scenario.

**Relevance:** a test movie counts as a hit only if the user rated it **≥ 4** (y = 1 iff r ≥ 4, as in the proposal).
Movies rated in train *or* validation are excluded from recommendations; validation is used for early stopping only.

---

## 🔬 Methods

### Stage 1A — SVD (Matrix Factorization)

- **Library:** `scikit-surprise` (SVD implementation)
- **Latent Factors:** 100
- **Learning:** Stochastic Gradient Descent
- **Role:** Generate Top-N candidates ranked by predicted rating score
- **Key Metric:** `Recall@N` — what fraction of test items appear in the candidate pool?

### Stage 1B — Content-Based Filtering (CBF)

- **Features:** Genre one-hot encoding (18 genres in MovieLens 1M)
- **Similarity:** Cosine similarity between user genre profile and item genre vectors
- **Role:** Supplement SVD candidates, especially for cold-start items
- **Combination:** Union of SVD and CBF candidates

### Stage 2 — NeuMF (Neural Collaborative Filtering)

Based on: *He et al., "Neural Collaborative Filtering," WWW 2017*

- **Architecture:** Fusion of GMF (Generalized Matrix Factorization) and MLP branches
- **Training:** Binary Cross-Entropy loss with negative sampling (4 negatives per positive)
- **Optimizer:** Adam (lr=0.001)
- **Framework:** PyTorch
- **Explicit negatives:** watched-but-disliked movies (rating < 4) are also used as negatives
- **Early stopping:** on validation NDCG@10 (patience 3), best weights restored
- **Serving:** scores only the Stage 1 candidates (not the full catalog)
- **Output:** probability that the user likes the movie (rating ≥ 4), used for ranking

### Improvement — Two-Tower Retriever (Stage 1)

Based on: *Yi et al., RecSys 2019; Covington et al., RecSys 2016*

- **User tower:** user ID + gender, age group, occupation → MLP → 64-d (L2-normalised)
- **Item tower:** movie ID + genre multi-hot + release-year bucket → MLP → 64-d (L2-normalised)
- **Loss:** in-batch sampled softmax (τ = 0.05) with log-Q popularity correction
- **Retrieval:** exact dot-product search over all 3,706 movies (fast enough; no ANN index needed)
- **Early stopping:** validation Recall@100

### Improvement — Retriever-aware Stage 2

- **Hard negatives:** per positive, 2 movies sampled from the user's Two-Tower ranks 21–200
  (training history only) + 2 random movies. The top 20 are skipped because they often contain
  movies the user would like (false negatives).
- **Side features:** `NeuMFWithFeatures` adds the same demographics / genres / year to the MLP branch.
- **Score fusion:** z-normalised Two-Tower and NeuMF scores combined, α chosen on validation.
- All choices (negative setting, epochs, α) are made on the **validation** split only.

### Comparison Matrix

| Configuration | Stage 1 | Stage 2 | Role |
|---------------|---------|---------|------|
| **Baseline 0** | Popularity (full catalog) | — | Non-personalised sanity check |
| **Baseline A** | SVD (full catalog) | — | Traditional MF baseline |
| **Baseline B** | Full catalog | NCF | Deep learning upper bound |
| **Proposed** | SVD + CBF (Top-N) | NCF | Two-stage funnel |
| **Improvement** | Two-Tower (Top-N) | NeuMF (hard negatives + features), fused with Stage 1 score | Improved funnel |

---

## 📏 Evaluation

All models are evaluated on the same temporal test split with the following metrics:

| Metric | Symbol | Description |
|--------|--------|-------------|
| Precision at K | P@K | Fraction of recommended items that are relevant |
| Recall at K | R@K | Fraction of relevant items that are recommended |
| Normalized DCG | NDCG@K | Ranking quality weighted by position |
| Mean Avg. Precision | MAP@K | Average precision of the top-K list |
| Logloss | — | Calibration of NeuMF's probabilities (pointwise) |
| Area Under ROC | AUC | Binary classification performance |
| Root Mean Squared Error | RMSE | Rating prediction error (SVD baseline) |
| Mean Absolute Error | MAE | Average absolute rating error (SVD baseline) |

**K values:** {5, 10, 20}  
**Candidate pool sizes (N):** {50, 100, 200}

---

## 📁 Project Structure

```
MovieRecSysProject/
├── README.md                    ← This file
├── requirements.txt             ← Python dependencies
├── .gitignore
│
├── data/
│   ├── raw/                     ← MovieLens 1M raw files (not tracked by git)
│   │   ├── movies.dat
│   │   ├── ratings.dat
│   │   └── users.dat
│   └── processed/               ← Preprocessed splits (auto-generated)
│
├── notebooks/
│   ├── 01_EDA.ipynb             ← Exploratory Data Analysis
│   ├── 02_stage1_svd.ipynb      ← SVD Candidate Generation
│   ├── 03_stage1_cbf.ipynb      ← Content-Based Filtering
│   ├── 04_stage2_ncf.ipynb      ← Neural Collaborative Filtering
│   ├── 05_funnel_pipeline.ipynb ← End-to-end Two-Stage Funnel
│   ├── 06_evaluation.ipynb      ← Comparative Evaluation
│   ├── 07_improvement_two_tower.ipynb ← Two-Tower retriever as Stage 1
│   ├── 08_stage2_hard_negatives.ipynb ← NeuMF retrained on hard negatives + score fusion
│   ├── 09_neumf_features.ipynb  ← NeuMF with side features (2×2 study)
│   └── 10_seeds_coldstart.ipynb ← 3-seed robustness + cold-start / sparsity analysis
│
├── src/
│   ├── data/
│   │   ├── loader.py            ← Data loading + temporal split
│   │   └── preprocessor.py     ← Feature engineering + encoding
│   ├── models/
│   │   ├── popularity_model.py  ← Popularity baseline
│   │   ├── svd_model.py         ← SVD candidate generator
│   │   ├── cbf_model.py         ← Content-based filtering
│   │   ├── two_tower.py         ← Two-Tower retriever (improvement)
│   │   ├── ncf_model.py         ← NeuMF / NeuMFWithFeatures + trainer
│   │   ├── stage2.py            ← Hard-negative sampler, funnel validation, score fusion
│   │   └── funnel_pipeline.py   ← Two-stage orchestrator
│   ├── evaluation/
│   │   ├── metrics.py           ← All evaluation metrics (from scratch)
│   │   └── segments.py          ← Per-user metrics, user/item buckets (cold-start analysis)
│   └── utils/
│       └── helpers.py           ← Common utilities, seed setting, logging
│
├── experiments/
│   ├── config.yaml              ← All hyperparameters (single source of truth)
│   └── results/                 ← JSON/CSV experiment results
│
├── reports/
│   ├── intermediate_report/     ← IEEE 5-6 page report (main.tex + PDF, 11 Dec)
│   └── final_report/            ← IEEE final report (02 Jan deadline)
│
└── demo/
    ├── prepare.py               ← loads / trains the demo models, picks fusion α on validation
    └── app.py                   ← Streamlit interactive demo
```

---

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/hsefakcay/MovieRecSysProject.git
cd MovieRecSysProject
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
source venv/bin/activate      # macOS/Linux
# venv\Scripts\activate       # Windows
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

Versions are pinned to the exact environment used for the reported results (Python 3.12). Results were produced on an Apple Silicon Mac with the MPS backend; GPU kernels are not bit-for-bit deterministic, so re-training can shift scores slightly (see the 3-seed table for the expected spread).

### 4. Download MovieLens 1M Dataset

```bash
# Option A — Manual
# Download from: https://grouplens.org/datasets/movielens/1m/
# Unzip ml-1m.zip and place the ml-1m/ folder under data/raw/

```

Expected structure after setup:
```
data/raw/ml-1m/
├── movies.dat
├── ratings.dat
└── users.dat
```

---

## 🚀 Usage

### Run All Notebooks (Recommended)

Open JupyterLab and run notebooks in order:

```bash
jupyter lab
```

| Step | Notebook | Output |
|------|----------|--------|
| 1 | `01_EDA.ipynb` | Dataset statistics, distribution plots |
| 2 | `02_stage1_svd.ipynb` | SVD model, Recall@N curves |
| 3 | `03_stage1_cbf.ipynb` | Genre similarity matrix, CBF candidates |
| 4 | `04_stage2_ncf.ipynb` | NeuMF training curves, ranking metrics |
| 5 | `05_funnel_pipeline.ipynb` | End-to-end funnel evaluation |
| 6 | `06_evaluation.ipynb` | Side-by-side comparison tables & plots |
| 7 | `07_improvement_two_tower.ipynb` | Two-Tower training, Stage 1 recall, funnel comparison |
| 8 | `08_stage2_hard_negatives.ipynb` | Hard-negative NeuMF variants, score fusion |
| 9 | `09_neumf_features.ipynb` | Negatives × side features study |
| 10 | `10_seeds_coldstart.ipynb` | 3-seed results, quality by user activity and movie popularity |

### Interactive Demo (Streamlit)

```bash
python -m demo.prepare          # once: reuses notebook checkpoints, trains missing ones (~10 s if present)
streamlit run demo/app.py       # opens http://localhost:8501
```

| Tab | What it shows |
|-----|---------------|
| 🎯 Recommendations | Pick a test user (or a random one, optionally from an activity group): profile, movies liked in the training period, and the top-10 lists of up to 4 systems side by side. ✅ marks movies the user really rated ≥ 4 in the unseen test period; hits and NDCG@10 per list. |
| 🔍 How the funnel works | 3,706 → unseen movies → Top-N candidates → 10, how many liked movies survive Stage 1, the candidates ranked by Two-Tower vs NeuMF vs fusion, and NDCG@10 as a function of α for this user. |
| 📊 Results | 3-seed offline results and the cold-start figures. |

Sidebar controls: candidate pool size N (50 / 100 / 200) and fusion weight α (default = value chosen
on validation). Everything runs locally; model files are not tracked by git.

Notebooks 07–09 reuse `experiments/results/two_tower_checkpoint.pt` if it exists and retrain it
otherwise. All code lives in `src/` and is imported by the notebooks; hyperparameters come from
`experiments/config.yaml`.

---

## 📈 Results

### Stage 1 — Candidate Coverage (Recall@N, relevant = rating ≥ 4)

| Method | Recall@50 | Recall@100 | Recall@200 |
|--------|-----------|------------|------------|
| SVD | 0.0885 | 0.1405 | 0.2222 |
| CBF | 0.0442 | 0.0809 | 0.1374 |
| SVD + CBF (round-robin, same N) | 0.0775 | 0.1303 | 0.2140 |
| Popularity | **0.1692** | **0.2609** | **0.3872** |

### Stage 2 — Ranking Quality (K = 10, 5,741 test users)

| Model | P@10 | R@10 | NDCG@10 | MAP@10 | AUC |
|-------|------|------|---------|--------|-----|
| Popularity (Baseline 0) | 0.0424 | 0.0489 | 0.0560 | 0.0265 | 0.8455 |
| SVD-only (Baseline A) | 0.0250 | 0.0283 | 0.0335 | 0.0151 | 0.7066 |
| NCF-only (Baseline B) | **0.0522** | **0.0678** | **0.0730** | **0.0363** | **0.8951** |
| Two-Stage Funnel (N=100) | 0.0446 | 0.0552 | 0.0624 | 0.0304 | 0.5514* |

\* Funnel AUC is computed over the whole catalog: movies not retrieved in Stage 1 are tied at the bottom,
so it mainly reflects the Stage 1 recall ceiling. NeuMF test Logloss: 0.2394 (best epoch 10, early stopping).
Funnel NDCG@10 vs N: 0.0572 (N=50), 0.0623 (N=100), 0.0671 (N=200).

### Improvement 1 — Two-Tower as Stage 1 (notebook 07)

| Method | Recall@50 | Recall@100 | Recall@200 |
|--------|-----------|------------|------------|
| SVD + CBF | 0.0775 | 0.1303 | 0.2140 |
| Popularity | 0.1692 | 0.2609 | 0.3872 |
| **Two-Tower** | **0.2591** | **0.3962** | **0.5634** |

Two-Tower retrieves about **3× more** relevant movies than SVD + CBF at every N. With it, the funnel
(NDCG@10 0.0742) catches up with NCF over the full catalog while scoring 100 instead of ~3,550 movies
per user. However, Two-Tower's own ranking is already better than the same list re-ranked by NeuMF:
**the bottleneck moved to Stage 2.**

### Improvement 2 — Adapting Stage 2 (notebooks 08–09)

Test NDCG@10, Two-Tower top-100 candidates (epochs and α chosen on validation):

| Stage 2 | Funnel (TT → NeuMF) | Fusion (TT + NeuMF) |
|---------|---------------------|---------------------|
| NeuMF, IDs, random negatives (original) | 0.0712 | 0.0801 |
| NeuMF, IDs, hard negatives | 0.0740 | 0.0802 |
| NeuMF, IDs + features, random negatives | 0.0727 | 0.0807 |
| NeuMF, IDs + features, hard negatives | **0.0747** | **0.0807** |
| *Two-Tower only (reference)* | *0.0781* | |

- **Hard negatives** fix the train/serve mismatch (NeuMF had learned to reject random movies, not to
  order plausible ones): +4% for the funnel. Taking hard negatives from the very top of the list
  hurts (false negatives), so ranks 1–20 are skipped.
- **Side features** help in every setting, but only slightly (+0.0006 to +0.0022).
- **Score fusion** is the best system overall (**0.0807**, vs 0.0781 for Two-Tower alone and 0.0730
  for NCF-only): the ranker adds most value when it *complements* the retriever's score.
- Same-seed reruns on the Apple GPU differ by ~0.0007 NDCG@10, so small gaps are within noise;
  see the 3-seed results below.

### Robustness and cold-start analysis (notebook 10, 3 seeds)

Every learned model retrained with seeds 42 / 43 / 44, NDCG@10 mean ± std:

| System | NDCG@10 | Recall@10 | Catalog coverage |
|--------|---------|-----------|------------------|
| Popularity | 0.0560 ± 0.0000 | 0.0489 | 4.0% |
| SVD-only | 0.0325 ± 0.0015 | 0.0276 | 22.5% |
| NCF-only | 0.0709 ± 0.0015 | 0.0661 | 31.4% |
| Original funnel (SVD+CBF → NeuMF) | 0.0619 ± 0.0007 | 0.0539 | 36.0% |
| Two-Tower only | 0.0753 ± 0.0005 | 0.0802 | 52.5% |
| Improved funnel (TT → NeuMF+features, hard negatives) | 0.0753 ± 0.0004 | 0.0764 | 34.4% |
| **Improved funnel + fusion** | **0.0797 ± 0.0008** | **0.0833** | 44.9% |

NDCG@10 by user activity (training ratings per user, quartiles):

| System | 16–39 | 40–81 | 82–172 | 173+ |
|--------|-------|-------|--------|------|
| NCF-only | 0.0507 | 0.0525 | 0.0598 | **0.1209** |
| Two-Tower only | 0.0759 | 0.0573 | 0.0559 | 0.1121 |
| Improved funnel + fusion | **0.0771** | **0.0614** | **0.0615** | 0.1186 |

- Fusion beats Two-Tower alone and NCF-only in **3/3 seeds**; the improved funnel beats the original
  one by 22 %.
- The gain is largest for **sparse users** (+50 % over NCF-only for the least active quarter): side
  features help when there is little history. Heavy users are served best by the ID-only NCF.
- Two-Tower is the only model that recommends relevant **cold movies** (no training ratings) and it
  covers the most of the catalog; ID-based NeuMF recommends 96 % popular (head) movies.

> **Why are the numbers below 0.1?** Every model ranks ~3,550 unseen movies per user and must hit
> the few (median 5) movies the user later rated ≥ 4. A random recommender scores NDCG@10 = 0.003,
> and even a perfect one is capped at Precision@10 ≈ 0.57. Papers reporting 0.6–0.7 on MovieLens use
> sampled evaluation (1 relevant + 99 random movies), which is much easier and can mislead
> (Krichene & Rendle, KDD 2020).

---

## 📅 Timeline & Deliverables

| Date | Deliverable | Status |
|------|-------------|--------|
| 29 Oct 2026 | Project Topic | ✅ Accepted |
| 04 Nov 2026 | Project Proposal (IEEE 1-2 pages) | ✅ Submitted |
| 11 Dec 2026 | Intermediate Report (IEEE 5-6 pages) — postponed from 02 Dec ([PDF](reports/intermediate_report/26040201005_HuseyinSefaAkcay_MovieRecSysIntermediateReport.pdf)) | ✅ Completed |
| 20 Dec 2026 | All code: improvements, 3-seed / cold-start analysis, Streamlit demo | ✅ Completed |
| 29 Dec 2026 | Presentation slides uploaded to OBS — moved from 23 Dec ([PDF](reports/presentation/26040201005_HuseyinSefaAkcay_MovieRecSysPresentation.pdf)) | ✅ Submitted |
| 31 Dec 2026 | Final Report (IEEE) via OBS — moved from 02 Jan | 🔜 In progress |
| 06 Jan 2027 | Live Demo/Presentation in class (second presentation week) | 🔜 Upcoming |
---

## 📚 References

1. He, X., Liao, L., Zhang, H., Nie, L., Hu, X., & Chua, T. S. (2017). **Neural collaborative filtering.** *Proceedings of the 26th International Conference on World Wide Web (WWW 2017)*, 173–182.

2. Koren, Y., Bell, R., & Volinsky, C. (2009). **Matrix factorization techniques for recommender systems.** *Computer*, 42(8), 30–37.

3. Harper, F. M., & Konstan, J. A. (2015). **The MovieLens datasets: History and context.** *ACM Transactions on Interactive Intelligent Systems (TiiS)*, 5(4), 1–19.

4. Yi, X., Yang, J., Hong, L., Cheng, D. Z., Heldt, L., Kumthekar, A., ... & Chi, E. (2019). **Sampling-bias-corrected neural modeling for large corpus item recommendations.** *Proceedings of RecSys 2019*.

5. Covington, P., Adams, J., & Sargin, E. (2016). **Deep neural networks for YouTube recommendations.** *Proceedings of RecSys 2016*, 191–198.

6. Rendle, S., Freudenthaler, C., Gantner, Z., & Schmidt-Thieme, L. (2009). **BPR: Bayesian personalized ranking from implicit feedback.** *Proceedings of UAI 2009*.

7. Krichene, W., & Rendle, S. (2020). **On sampled metrics for item recommendation.** *Proceedings of KDD 2020*, 1748–1757.

---

## 🔧 Configuration

All hyperparameters are centralized in [`experiments/config.yaml`](experiments/config.yaml):

```yaml
stage1:
  svd:
    n_factors: 100
    n_epochs: 20
  top_n_candidates: 100
  two_tower:
    out_dim: 64
    temperature: 0.05
    patience: 3

stage2:
  ncf:
    mf_dim: 64
    mlp_layers: [256, 128, 64, 32]
    lr: 0.001
    n_negatives: 4
    n_epochs: 20
    feat_dim: 8

evaluation:
  K_values: [5, 10, 20]
```

---

## 📝 Version Control

This project uses Git for version control as required by the course.

**Workflow (GitHub Flow):** `main` is always runnable. Every piece of work lives on a
short-lived branch created from `main`, is committed in small steps (at least one commit per
working day), pushed the same day, and merged back through a Pull Request.

```
main                              ← stable, always runnable
├── fix/relevance-protocol        ← one topic per branch, lives 1–3 days
├── feat/popularity-baseline
├── exp/funnel-n-sweep
└── docs/intermediate-report
```

| Prefix | Use for |
|--------|---------|
| `feat/` | new model / feature |
| `fix/`  | bug fix |
| `exp/`  | running an experiment, recording results |
| `docs/` | README, reports |
| `refactor/`, `chore/` | restructuring, housekeeping |

Commits follow [Conventional Commits](https://www.conventionalcommits.org/):
`feat(ncf): re-sample negatives every epoch`, `fix(metrics): correct AUC`, `exp(funnel): N=100 results`.

---

<p align="center">
  <i>Recommendation Systems Course — MSc Computer Engineering — Atatürk University — 2026</i>
</p>
