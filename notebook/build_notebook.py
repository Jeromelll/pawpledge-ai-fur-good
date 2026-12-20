"""Build the self-contained Kaggle Notebook for PawPledge and execute it.

Usage:
    python3 notebook/build_notebook.py            # build + execute
    python3 notebook/build_notebook.py --no-exec  # build only

The notebook is self-contained (no local imports) so it runs on Kaggle with the
two official starter datasets attached:
  - petfinder-pawpularity-score/train.csv + train/*.jpg
  - petfinder-adoption-prediction/train/train.csv
It also finds the local copies under ../data/raw when run in this repo.
"""
from __future__ import annotations

import argparse
import os
import sys

import nbformat as nbf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "notebook", "pawpledge_ml_notebook.ipynb")

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# PawPledge — Data Science & Modeling Notebook
### PetFinder.my · AI Fur Good (2026-27)

PawPledge is a working digital fundraising system for PetFinder.my, shelters and rescuers. This notebook is the reproducible data-science layer behind the live app: it trains, validates and stress-tests four small models that each do a real job in the product.

| # | Model | What it does in PawPledge | Data | Method |
|---|---|---|---|---|
| 1 | Photo appeal | 1–100 Charm score + photo coach + campaign priority | **Official** PetFinder.my Pawpularity (9,912 photos) | EfficientNet-B0 (frozen ImageNet) embeddings + Ridge |
| 2 | Adoption speed | Long-stay risk / urgency badge + expected wait days | **Official** PetFinder.my Adoption Prediction (14,993 profiles) | HistGradientBoostingClassifier |
| 3 | Donor propensity | Picks the smart ask (RM 10/25/50/100) per visitor context | **Synthetic** impression logs (documented) | LogisticRegression |
| 4 | Bot / abuse risk | Allow / review / block before a simulated payment | **Synthetic** session logs (documented) | LogisticRegression + hard rules |

**Honesty rules we follow here**
- Every model is compared against a sensible baseline with 5-fold CV or a held-out split.
- The two synthetic-log models are labelled synthetic everywhere and are never presented as real donor/abuse evidence.
- The 12 Pawpularity composition flags alone have R² ≈ 0 on the target; we show that explicitly and let the photo embedding do the real work.
- We report residual/error slices and limits instead of only headline accuracy.
- No data was scraped from the live PetFinder.my website or endpoints. Only the two official starter datasets are used, plus documented synthetic simulations.
""")

md("""
## 0. Setup & data discovery
The notebook auto-detects the local repo layout (`../data/raw`) or the Kaggle competition input paths (`/kaggle/input/competitions/...`). No paid APIs and no GPU required (a GPU/MPS speeds up the embedding extraction cell; on Kaggle the 9,912 JPEGs are read from network storage with 4 loader threads, which can take a few minutes).
""")

code("""
import os, sys, json, math, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.decomposition import PCA
from sklearn.metrics import (mean_squared_error, mean_absolute_error, r2_score,
                             accuracy_score, f1_score, log_loss, roc_auc_score,
                             cohen_kappa_score, confusion_matrix, brier_score_loss)
from scipy.stats import spearmanr

BASE = Path.cwd()

def find_path(candidates):
    for c in candidates:
        p = Path(c)
        if p.exists():
            return p
    raise FileNotFoundError("Not found in: " + ", ".join(map(str, candidates)))

LOCAL_PAW = [BASE / "data/raw/pawpularity_train.csv", BASE / "../data/raw/pawpularity_train.csv"]
LOCAL_IMG = [BASE / "data/raw/pawpularity/train", BASE / "../data/raw/pawpularity/train"]
LOCAL_ADOPT = [BASE / "data/raw/adoption_train.csv", BASE / "../data/raw/adoption_train.csv"]

def _first_existing(cands):
    for c in cands:
        if Path(c).exists():
            return Path(c)
    return None

# Fast, explicit Kaggle layouts (avoid recursive walks over ~70k metadata/image files on FUSE).
PAW_CSV = _first_existing(LOCAL_PAW + [
    Path("/kaggle/input/competitions/petfinder-pawpularity-score/train.csv"),
    Path("/kaggle/input/petfinder-pawpularity-score/train.csv"),
])
ADOPTION_CSV = _first_existing(LOCAL_ADOPT + [
    Path("/kaggle/input/competitions/petfinder-adoption-prediction/train/train.csv"),
    Path("/kaggle/input/competitions/petfinder-adoption-prediction/train.csv"),
    Path("/kaggle/input/petfinder-adoption-prediction/train/train.csv"),
])
PAW_IMG_DIR = _first_existing(LOCAL_IMG + [
    Path("/kaggle/input/competitions/petfinder-pawpularity-score/train"),
    Path("/kaggle/input/petfinder-pawpularity-score/train"),
])

# Shallow fallback: inspect only a few likely dirs (never recurse into train_metadata/test_metadata).
if Path("/kaggle/input").exists() and (PAW_CSV is None or ADOPTION_CSV is None or PAW_IMG_DIR is None):
    probes = [Path("/kaggle/input"), Path("/kaggle/input/competitions")]
    for base in list(probes):
        if base.is_dir():
            for child in sorted(base.iterdir()):
                if child.is_dir():
                    probes.append(child)
                    for sub in ("train", "images", "train_images"):
                        if (child / sub).is_dir():
                            probes.append(child / sub)
    for d in probes:
        if not d.is_dir():
            continue
        for f in d.iterdir():
            if f.is_file() and f.suffix.lower() == ".csv":
                try:
                    cols = pd.read_csv(f, nrows=1).columns
                except Exception:
                    continue
                if "Pawpularity" in cols and PAW_CSV is None:
                    PAW_CSV = f
                if "AdoptionSpeed" in cols and ADOPTION_CSV is None:
                    ADOPTION_CSV = f
            elif f.is_dir() and f.name in ("train", "train_images", "images") and PAW_IMG_DIR is None:
                if any(x.suffix.lower() == ".jpg" for x in list(f.iterdir())[:5]):
                    PAW_IMG_DIR = f
    if PAW_CSV is None or ADOPTION_CSV is None or PAW_IMG_DIR is None:
        listing = sorted(str(p) for p in Path("/kaggle/input").iterdir())
        raise FileNotFoundError(f"Could not locate starter data. Top-level /kaggle/input: {listing}")

def _short(p):
    try:
        return os.path.relpath(str(Path(p).resolve()), str(BASE.resolve()))
    except Exception:
        return Path(p).name
print("Pawpularity CSV :", _short(PAW_CSV))
print("Pawpularity imgs:", _short(PAW_IMG_DIR))
print("Adoption CSV    :", _short(ADOPTION_CSV))

import torch
print("torch", torch.__version__, "| mps:", torch.backends.mps.is_available(), "| cuda:", torch.cuda.is_available())
""")

md("""
## 1. Photo appeal model (Pawpularity, 9,912 photos)

**Why this matters in the product:** a rescuer uploads a photo and gets a Charm score (1–100), a percentile against the 9,912 starter pets, and photo-coach suggestions. The same score feeds the smart-priority queue.

**What we validated:**
1. Mean baseline (predicting the training mean).
2. The 12 composition flags alone with Ridge — an honest check that metadata alone cannot solve this target.
3. A frozen ImageNet EfficientNet-B0 embedding (1280-d) + Ridge, tuning the regularisation strength with 5-fold CV.
4. A nonlinear HistGradientBoosting on PCA-128 as a sanity comparison.

The photo embedding is what makes the model useful: Ridge on frozen embeddings is cheap (20 MB backbone, milliseconds on CPU), deterministic, and beats the mean baseline while remaining honest about how noisy Pawpularity is (R² ≈ 0.21).
""")

code("""
paw = pd.read_csv(PAW_CSV)
FLAGS = ["Subject Focus","Eyes","Face","Near","Action","Accessory","Group","Collage","Human","Occlusion","Info","Blur"]
y = paw["Pawpularity"].values.astype(float)
print("rows:", len(paw), "| target mean:", round(y.mean(), 2), "| std:", round(y.std(), 2))
print("quantiles:", np.percentile(y, [1, 25, 50, 75, 99]).round(1))

# EDA: are the 12 flags predictive on their own?
eda = []
for f in FLAGS:
    v = paw[f].values.astype(int)
    m1 = v == 1
    eda.append({"flag": f, "n_on": int(m1.sum()), "share_on": round(float(m1.mean()), 3),
                "mean_y_on": round(float(y[m1].mean()), 1) if m1.any() else None,
                "mean_y_off": round(float(y[~m1].mean()), 1),
                "delta": round(float(y[m1].mean() - y[~m1].mean()), 1) if m1.any() else None})
eda_df = pd.DataFrame(eda).sort_values("delta", ascending=False)
display(eda_df)

corr_flags = np.corrcoef(paw[FLAGS].values.T, y)[-1, :-1]
print("\\nMax |corr(flag, Pawpularity)| =", round(float(np.abs(corr_flags).max()), 3),
      "| flags-only linear R2 ~", round(float(np.corrcoef(paw[FLAGS].values @ np.linalg.lstsq(np.c_[paw[FLAGS].values, np.ones(len(paw))], y, rcond=None)[0][:-1], y)[0,1]**2), 3))
""")

code("""
# Frozen EfficientNet-B0 embeddings. On Kaggle this extracts from 9,912 photos (~2 min);
# locally we reuse a cache if present so re-runs are fast.
CACHE_CANDIDATES = [BASE / "data/processed/effnetb0_emb.npy", BASE / "../data/processed/effnetb0_emb.npy"]
cache_path = next((p for p in CACHE_CANDIDATES if p.exists()), None)

if cache_path is not None:
    emb = np.load(cache_path)
    assert emb.shape[0] == len(paw), "embedding cache row count mismatch"
    print("Reusing cached embeddings:", emb.shape)
else:
    from PIL import Image
    from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1
    model = efficientnet_b0(weights=weights).eval().to(device)
    tf = weights.transforms()
    paths = [PAW_IMG_DIR / f"{pid}.jpg" for pid in paw["Id"]]
    out, bs, t0 = [], 128, time.time()
    with torch.no_grad():
        for s in range(0, len(paths), bs):
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=4) as ex:
                batch = list(ex.map(lambda p: tf(Image.open(p).convert("RGB")), paths[s:s+bs]))
            x = torch.stack(batch).to(device)
            f = model.avgpool(model.features(x)).flatten(1)
            out.append(f.cpu().numpy())
            if s % (bs * 15) == 0:
                print(f"  embedded {s}/{len(paths)} ({time.time()-t0:.0f}s)", flush=True)
    emb = np.concatenate(out).astype(np.float32)
    print("Embeddings:", emb.shape, "in", round(time.time()-t0, 1), "s on", device)
""")

code("""
kf = KFold(n_splits=5, shuffle=True, random_state=42)
flags_X = paw[FLAGS].values.astype(np.float32)
results = []

# 1) Mean baseline
base_pred = np.full_like(y, y.mean())
results.append({"model": "Mean baseline", "rmse": np.sqrt(mean_squared_error(y, base_pred)),
                "mae": mean_absolute_error(y, base_pred), "r2": 0.0, "spearman": 0.0})

# 2) 12 flags only
oof = np.zeros(len(y))
for tr, va in kf.split(flags_X):
    m = make_pipeline(StandardScaler(), Ridge(alpha=10)).fit(flags_X[tr], y[tr])
    oof[va] = m.predict(flags_X[va])
results.append({"model": "Ridge on 12 flags only", "rmse": np.sqrt(mean_squared_error(y, oof)),
                "mae": mean_absolute_error(y, oof), "r2": r2_score(y, oof),
                "spearman": spearmanr(y, oof).statistic})

# 3) EfficientNet-B0 embeddings + Ridge, alpha tuned by 5-fold CV
best = None
for alpha in [2000, 4000, 8000, 16000]:
    oof = np.zeros(len(y))
    for tr, va in kf.split(emb):
        m = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(emb[tr], y[tr])
        oof[va] = m.predict(emb[va])
    row = {"model": f"EffNet-B0 emb + Ridge (alpha={alpha})", "rmse": np.sqrt(mean_squared_error(y, oof)),
           "mae": mean_absolute_error(y, oof), "r2": r2_score(y, oof),
           "spearman": spearmanr(y, oof).statistic}
    results.append(row)
    if best is None or row["rmse"] < best[0]["rmse"]:
        best = (row, alpha, oof.copy())

# 4) Nonlinear comparison on PCA-128
pca = PCA(n_components=128, random_state=42).fit_transform(emb)
oof_hgb = np.zeros(len(y))
for tr, va in kf.split(pca):
    h = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.03, max_leaf_nodes=15,
                                      min_samples_leaf=30, l2_regularization=5.0, random_state=42)
    h.fit(pca[tr], y[tr]); oof_hgb[va] = h.predict(pca[va])
results.append({"model": "HistGB on PCA-128", "rmse": np.sqrt(mean_squared_error(y, oof_hgb)),
                "mae": mean_absolute_error(y, oof_hgb), "r2": r2_score(y, oof_hgb),
                "spearman": spearmanr(y, oof_hgb).statistic})

res_df = pd.DataFrame(results).sort_values("rmse")
res_df["rmse"] = res_df["rmse"].round(3); res_df["mae"] = res_df["mae"].round(3)
res_df["r2"] = res_df["r2"].round(3); res_df["spearman"] = res_df["spearman"].round(3)
display(res_df)
best_row, best_alpha, best_oof = best
print(f"Chosen: EffNet-B0 + Ridge alpha={best_alpha} | CV RMSE={best_row['rmse']:.3f} "
      f"(vs mean baseline {results[0]['rmse']:.3f}) | R2={best_row['r2']:.3f}")
""")

md("""
### 1.1 Error analysis (Pawpularity)
We report the residual spread by actual-score bucket, the worst individual errors, and the descriptive flag associations that power the **Photo Coach**. Note that these associations are descriptive, not causal — the product labels them accordingly.
""")

code("""
resid = y - best_oof
print("Residual std (OOF RMSE):", round(float(np.sqrt(np.mean(resid**2))), 2), "points")
bins = pd.qcut(y, 5, labels=False, duplicates="drop")
err_tbl = []
for b in sorted(np.unique(bins)):
    mask = bins == b
    err_tbl.append({"actual_bin": int(b), "n": int(mask.sum()), "actual_mean": round(float(y[mask].mean()), 1),
                    "pred_mean": round(float(best_oof[mask].mean()), 1),
                    "rmse": round(float(np.sqrt(np.mean((y[mask]-best_oof[mask])**2))), 1)})
display(pd.DataFrame(err_tbl))

worst = np.argsort(np.abs(resid))[-8:][::-1]
print("Worst absolute errors (Id, actual, predicted):")
for i in worst:
    print(" ", paw.iloc[i]["Id"], int(y[i]), round(float(best_oof[i]), 1))

# What the Photo Coach uses: flag associations from the 9,912 photos
print("\\nPhoto Coach associations (descriptive):")
display(eda_df[["flag", "n_on", "mean_y_on", "mean_y_off", "delta"]].head(6))
print("\\nNote: R2 ~0.21 means photo appeal is noisy and partly subjective. We use it for relative")
print("prioritisation and coaching, never as a verdict on a pet's worth or a guarantee of gifts.")
""")

code("""
# Photo Coach example: the app turns these descriptive associations into plain-language tips.
# (No causal claim: the associations are computed from the 9,912 starter photos.)
flag_lookup = eda_df.set_index("flag")
example_flags = {"Eyes": 0, "Face": 1, "Near": 1, "Blur": 1, "Occlusion": 0}
tips = []
for f in FLAGS:
    row = flag_lookup.loc[f]
    if example_flags.get(f, 0) == 0 and row["delta"] is not None and row["delta"] >= 1.5 and row["n_on"] >= 250:
        tips.append(f"{f}: photos with this flag averaged {row['delta']:+.1f} pts "
                    f"({row['mean_y_on']} vs {row['mean_y_off']}) in the starter data.")
    elif example_flags.get(f, 0) == 1 and row["delta"] is not None and row["delta"] <= -1.5 and row["n_on"] >= 250:
        tips.append(f"{f}: flagged photos averaged {row['delta']:+.1f} pts; a cleaner shot may help.")
for t in tips[:5]:
    print("-", t)
print("\\nThe live app also checks simple image-quality stats (brightness / sharpness / subject contrast)")
print("and shows the model prediction with a ±RMSE error band instead of a false sense of precision.")
""")

md("""
## 2. Adoption speed model (14,993 profiles)

**Why this matters in the product:** predicted `AdoptionSpeed` (0 = same day … 4 = 90+ days) becomes the **long-stay risk** badge and expected wait days, which drives urgency and campaign priority.

**Validation:** 5-fold stratified CV against a majority-class baseline and a logistic-regression baseline. We report accuracy, macro-F1, quadratic weighted kappa (QWK), log-loss, and AUC for the binary "long stay" (speed ≥ 3) task, plus per-class recall and calibration.
""")

code("""
adopt = pd.read_csv(ADOPTION_CSV)
print("rows:", len(adopt), "| classes:", adopt["AdoptionSpeed"].value_counts().sort_index().to_dict())
print("missing descriptions:", int(adopt["Description"].isna().sum()), "| rescuers:", adopt["RescuerID"].nunique())
adopt["AdoptionSpeed"].value_counts(normalize=True).sort_index().round(3).rename("share").to_frame().T
""")

code("""
POS = ["love","cute","playful","friendly","sweet","gentle","healthy","happy","affectionate","loyal","calm","good","adorable","active","clever","social","trained","vaccinated"]
NEG = ["shy","scared","aggressive","sick","injury","urgent","abandoned","malnourished","skin","tick","flea","disabled","wound","ill"]
CAT_COLS = ["type","breed1","gender","color1","maturity","fur","vaccinated","dewormed","sterilized","health","state"]
NUM_COLS = ["has_breed2","age_log","age_zero","fee_log","fee_zero","photo","video","qty","desc_len","desc_words","excl","upper_ratio","pos_words","neg_words","no_desc"]

def build_adoption_features(df):
    out = pd.DataFrame(index=df.index)
    feats = pd.DataFrame(index=df.index)
    feats["type"] = df["Type"].astype(str)
    feats["breed1"] = df["Breed1"].astype(str)
    feats["gender"] = df["Gender"].astype(str)
    feats["color1"] = df["Color1"].astype(str)
    feats["maturity"] = df["MaturitySize"].astype(str)
    feats["fur"] = df["FurLength"].astype(str)
    feats["vaccinated"] = df["Vaccinated"].astype(str)
    feats["dewormed"] = df["Dewormed"].astype(str)
    feats["sterilized"] = df["Sterilized"].astype(str)
    feats["health"] = df["Health"].astype(str)
    feats["state"] = df["State"].astype(str)
    feats["has_breed2"] = (df["Breed2"] > 0).astype(int)
    feats["age_log"] = np.log1p(df["Age"].clip(0, 120))
    feats["age_zero"] = (df["Age"] == 0).astype(int)
    feats["fee_log"] = np.log1p(df["Fee"].clip(0, 500))
    feats["fee_zero"] = (df["Fee"] == 0).astype(int)
    feats["photo"] = np.log1p(df["PhotoAmt"])
    feats["video"] = (df["VideoAmt"] > 0).astype(int)
    feats["qty"] = df["Quantity"].clip(0, 10)
    d = df["Description"].fillna("").astype(str)
    feats["desc_len"] = np.log1p(d.str.len())
    feats["desc_words"] = np.log1p(d.str.split().str.len().fillna(0))
    feats["excl"] = d.str.count("!")
    feats["upper_ratio"] = d.apply(lambda s: sum(c.isupper() for c in s) / max(len(s), 1))
    low = d.str.lower()
    feats["pos_words"] = low.apply(lambda s: sum(w in s for w in POS))
    feats["neg_words"] = low.apply(lambda s: sum(w in s for w in NEG))
    feats["no_desc"] = (d.str.len() == 0).astype(int)
    return feats[CAT_COLS + NUM_COLS]

X = build_adoption_features(adopt)
y_ad = adopt["AdoptionSpeed"].values.astype(int)
print("feature matrix:", X.shape, "| categorical:", len(CAT_COLS), "| numeric:", len(NUM_COLS))
display(X.head(3))
""")

code("""
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
rows = []
maj = int(np.bincount(y_ad).argmax())
maj_pred = np.full_like(y_ad, maj)
rows.append({"model": "Majority class", "accuracy": accuracy_score(y_ad, maj_pred),
             "macro_f1": f1_score(y_ad, maj_pred, average="macro"), "qwk": 0.0,
             "log_loss": np.nan, "long_stay_auc": 0.5})

pre_lr = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), CAT_COLS),
    ("num", StandardScaler(), NUM_COLS)])
lr_pipe = make_pipeline(pre_lr, LogisticRegression(max_iter=2000, C=0.5))
lr_oof = np.zeros((len(y_ad), 5))
for tr, va in skf.split(X, y_ad):
    lr_pipe.fit(X.iloc[tr], y_ad[tr]); lr_oof[va] = lr_pipe.predict_proba(X.iloc[va])
lp = lr_oof.argmax(axis=1)
rows.append({"model": "LogisticRegression", "accuracy": accuracy_score(y_ad, lp),
             "macro_f1": f1_score(y_ad, lp, average="macro"),
             "qwk": cohen_kappa_score(y_ad, lp, weights="quadratic"),
             "log_loss": log_loss(y_ad, lr_oof),
             "long_stay_auc": roc_auc_score((y_ad >= 3).astype(int), lr_oof[:, 3:].sum(axis=1))})

pre_hgb = ColumnTransformer([
    ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1), CAT_COLS),
    ("num", "passthrough", NUM_COLS)])
hgb_pipe = make_pipeline(pre_hgb, HistGradientBoostingClassifier(
    max_iter=250, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40,
    l2_regularization=1.0, random_state=42))
oof = np.zeros((len(y_ad), 5))
for tr, va in skf.split(X, y_ad):
    hgb_pipe.fit(X.iloc[tr], y_ad[tr]); oof[va] = hgb_pipe.predict_proba(X.iloc[va])
pred = oof.argmax(axis=1)
rows.append({"model": "HistGradientBoosting (chosen)", "accuracy": accuracy_score(y_ad, pred),
             "macro_f1": f1_score(y_ad, pred, average="macro"),
             "qwk": cohen_kappa_score(y_ad, pred, weights="quadratic"),
             "log_loss": log_loss(y_ad, oof),
             "long_stay_auc": roc_auc_score((y_ad >= 3).astype(int), oof[:, 3:].sum(axis=1))})
metrics_df = pd.DataFrame(rows)
for c in ["accuracy","macro_f1","qwk","log_loss","long_stay_auc"]:
    metrics_df[c] = metrics_df[c].round(3)
display(metrics_df)
""")

code("""
LABELS = ["Same day", "1-7 days", "8-30 days", "31-90 days", "90+ days"]
cm = confusion_matrix(y_ad, pred)
cm_df = pd.DataFrame(cm, index=[f"true {l}" for l in LABELS], columns=[f"pred {l}" for l in LABELS])
display(cm_df)
print("Per-class recall:", dict(zip(LABELS, np.round(cm.diagonal() / cm.sum(axis=1), 3))))

# Calibration of long-stay probability (speed >= 3)
long_p = oof[:, 3:].sum(axis=1)
long_y = (y_ad >= 3).astype(int)
cal = pd.DataFrame({"p": long_p, "y": long_y})
cal["bin"] = pd.qcut(cal["p"], 5, labels=False, duplicates="drop")
display(cal.groupby("bin").agg(n=("y", "size"), mean_pred=("p", "mean"), actual_rate=("y", "mean")).round(3))

# Permutation importance on a validation fold (interpretability check)
from sklearn.inspection import permutation_importance
tr, va = next(skf.split(X, y_ad))
hgb_pipe.fit(X.iloc[tr], y_ad[tr])
perm = permutation_importance(hgb_pipe, X.iloc[va], y_ad[va], scoring="neg_log_loss", n_repeats=5, random_state=42, n_jobs=1)
imp = pd.DataFrame({"feature": X.columns, "importance": perm.importances_mean}).sort_values("importance", ascending=False).head(10)
display(imp.round(4))
""")

md("""
**Adoption model — honest reading**
- The HGB model clearly beats the majority baseline (accuracy ~0.41 vs 0.28; QWK ~0.35; long-stay AUC ~0.71), but the task is genuinely noisy: many unobserved factors (rescuer network, locality, luck, photo quality) drive adoption.
- Class 0 (same-day adoption) is rare (2.7% of rows) and almost never recalled. The model is most reliable at separating long stays (class 4 recall ~0.66), which is exactly what the urgency badge needs.
- Trained on 2019 listings; behaviour drift is a real risk. Predictions are associational — lowering a fee in the UI does not prove a causal speed-up.
""")

md("""
## 3. Donor propensity / smart-ask model (synthetic logs)

**Why this matters in the product:** the pet page and checkout must choose a suggested gift (RM 10 / 25 / 50 / 100). A context-aware ask raises expected revenue per 1,000 card views compared with a flat RM 25 ask.

**Data:** no real donor logs exist for a hackathon, so we generate a documented synthetic log of impression→donation events. The generator is calibrated to plausible small-donor behaviour (average conversion ≈1.3%, gifts RM 10–100). It is an assumption-based sandbox, not evidence about PetFinder.my donors. When the product is live, the same model code re-fits on real logs.
""")

code("""
ASK_GRID = [10, 25, 50, 100]

def simulate_donor_logs(n=80000, seed=11):
    rng = np.random.default_rng(seed)
    appeal = rng.beta(2, 2, n)
    urgency = rng.beta(2, 2, n)
    returning = rng.binomial(1, 0.22, n)
    match = rng.binomial(1, 0.30, n)
    channel = rng.choice(["social", "direct", "email"], n, p=[0.55, 0.30, 0.15])
    ask = rng.choice(ASK_GRID, n, p=[0.15, 0.55, 0.15, 0.15])
    ch_eff = np.where(channel == "direct", 0.35, np.where(channel == "email", 0.20, 0.0))
    ask_eff = np.where(ask == 10, 0.12, np.where(ask == 25, 0.0, np.where(ask == 50, -1.0, -2.9)))
    inter = 1.1 * (appeal - 0.5) * ((ask / 25.0) - 1.0)
    logit = (-4.75 + 1.4*(appeal-0.5) + 1.0*(urgency-0.5) + 0.65*returning
             + 0.75*match + ch_eff + ask_eff + inter)
    p = 1.0 / (1.0 + np.exp(-logit))
    y = rng.binomial(1, p)
    return pd.DataFrame({"appeal": appeal, "urgency": urgency, "returning": returning,
                         "match": match, "channel": channel, "ask": ask, "y": y})

def donor_features(df):
    d = df.copy()
    a = d["appeal"].astype(float); u = d["urgency"].astype(float)
    ask = d["ask"].astype(float); ret = d["returning"].astype(float); mat = d["match"].astype(float)
    ch = d["channel"].astype(str)
    x = pd.DataFrame(index=d.index)
    x["appeal"] = a; x["urgency"] = u; x["returning"] = ret; x["match"] = mat; x["ask"] = ask
    x["ask_x_appeal"] = (ask/25.0 - 1.0) * (a - 0.5)
    x["ask_sq"] = (ask/25.0 - 1.0) ** 2
    x["channel_direct"] = (ch == "direct").astype(float)
    x["channel_email"] = (ch == "email").astype(float)
    x["channel_social"] = (ch == "social").astype(float)
    return x[["appeal","urgency","returning","match","ask","ask_x_appeal","ask_sq",
              "channel_direct","channel_email","channel_social"]]

donor_df = simulate_donor_logs()
X_d = donor_features(donor_df); y_d = donor_df["y"].values
print("simulated impressions:", len(donor_df), "| average conversion:", round(y_d.mean(), 4))
print("observed conversion by ask:", donor_df.groupby("ask")["y"].mean().round(4).to_dict())

Xd_tr, Xd_te, yd_tr, yd_te = train_test_split(X_d, y_d, test_size=0.25, random_state=42, stratify=y_d)
donor_pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
donor_pipe.fit(Xd_tr, yd_tr)
pr = donor_pipe.predict_proba(Xd_te)[:, 1]
print(f"AUC={roc_auc_score(yd_te, pr):.4f} | Brier={brier_score_loss(yd_te, pr):.5f} | "
      f"logloss={log_loss(yd_te, pr):.4f} | mean_pred={pr.mean():.4f} vs actual={yd_te.mean():.4f}")

cal = pd.DataFrame({"p": pr, "y": yd_te})
cal["bin"] = pd.qcut(cal["p"], 5, labels=False, duplicates="drop")
display(cal.groupby("bin").agg(n=("y","size"), mean_pred=("p","mean"), actual=("y","mean")).round(4))
""")

code("""
# Policy evaluation on the held-out 25%: fixed RM25 vs smart ask from the model
completion = 0.92
exp_matrix = []
for a in ASK_GRID:
    g = Xd_te.copy()
    g["ask"] = a
    g["ask_x_appeal"] = (a/25.0 - 1.0) * (g["appeal"] - 0.5)
    g["ask_sq"] = (a/25.0 - 1.0) ** 2
    p_a = donor_pipe.predict_proba(g)[:, 1]
    exp_matrix.append(p_a * a * completion)
exp_matrix = np.stack(exp_matrix, axis=1)
best_idx = exp_matrix.argmax(axis=1)
chosen = np.array(ASK_GRID)[best_idx]
policy = pd.DataFrame({
    "policy": ["flat RM10", "flat RM25", "flat RM50", "flat RM100", "SMART ASK (chosen)"],
    "expected_rm_per_1000_impressions": [round(float(exp_matrix[:, i].mean()*1000), 1) for i in range(4)]
        + [round(float(exp_matrix.max(axis=1).mean()*1000), 1)],
})
policy["uplift_vs_flat25"] = (policy["expected_rm_per_1000_impressions"] / policy.loc[1, "expected_rm_per_1000_impressions"] - 1).round(3)
display(policy)
print("Chosen ask distribution:", pd.Series(chosen).value_counts(normalize=True).round(3).to_dict())
print("Mean chosen ask by appeal quartile:",
      pd.DataFrame({"appeal": donor_df.loc[Xd_te.index, "appeal"].values, "ask": chosen})
        .assign(q=lambda d: pd.qcut(d["appeal"], 4, labels=False))
        .groupby("q")["ask"].mean().round(1).to_dict())
print("\\nCaveat: synthetic log; the ~6% uplift vs flat RM25 is a planning assumption, not a real donor forecast.")
""")

md("""
## 4. Bot / abuse risk model (synthetic sessions)

**Why this matters in the product:** before writing a simulated payment, PawPledge checks hard rules (honeypot, caps, velocity, rate limit) and a risk model trained on session telemetry. `allow` proceeds; `review` triggers a step-up check; `block` stops the request and writes an audit record.
""")

code("""
BOT_COLS = ["log_req","log_don","log_age","honeypot","ua_bot","log_dwell","entropy","fail_rate","log_amt"]

def simulate_bot_logs(n=40000, seed=2026):
    rng = np.random.default_rng(seed)
    bot = rng.binomial(1, 0.12, n)
    lognorm = lambda mean, sigma: rng.lognormal(np.log(mean), sigma, n)
    req = np.where(bot, lognorm(6.5, 0.9), lognorm(1.8, 0.9)).clip(0, 200)
    don = np.where(bot, rng.poisson(1.2, n), rng.poisson(0.10, n)).clip(0, 20)
    age = np.where(bot, lognorm(70, 1.1), lognorm(180, 1.1)).clip(0, 1e6)
    honey = np.where(bot, rng.binomial(1, 0.22, n), rng.binomial(1, 0.01, n))
    ua = np.where(bot, rng.binomial(1, 0.25, n), rng.binomial(1, 0.02, n))
    dwell = np.where(bot, lognorm(14, 1.0), lognorm(30, 1.0)).clip(0, 1e4)
    ent = np.where(bot, rng.beta(3, 3, n), rng.beta(5, 2, n))
    fail = np.where(bot, rng.beta(2, 8, n), rng.beta(1, 15, n))
    amt = np.where(bot, lognorm(1.4, 0.5), lognorm(1.0, 0.4)).clip(0.1, 20)
    X = np.column_stack([np.log1p(req), np.log1p(don), np.log1p(age), honey, ua,
                         np.log1p(dwell), ent, fail, np.log(amt)])
    X[:, :3] += rng.normal(0, 0.25, X[:, :3].shape)
    X[:, 5] += rng.normal(0, 0.25, X[:, 5].shape)
    X[:, 8] += rng.normal(0, 0.15, X[:, 8].shape)
    flip = rng.binomial(1, 0.03, n).astype(bool)
    y = bot.copy(); y[flip] = 1 - y[flip]
    df = pd.DataFrame(X, columns=BOT_COLS); df["y"] = y
    return df

bot_df = simulate_bot_logs()
Xb = bot_df[BOT_COLS]; yb = bot_df["y"].values
Xb_tr, Xb_te, yb_tr, yb_te = train_test_split(Xb, yb, test_size=0.25, random_state=42, stratify=yb)
bot_pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
bot_pipe.fit(Xb_tr, yb_tr)
pb = bot_pipe.predict_proba(Xb_te)[:, 1]
print(f"AUC={roc_auc_score(yb_te, pb):.4f} | Brier={brier_score_loss(yb_te, pb):.4f} | logloss={log_loss(yb_te, pb):.4f}")
rows = []
for th in [0.4, 0.5, 0.6, 0.7, 0.8]:
    pred = (pb >= th).astype(int)
    tn, fp, fn, tp = confusion_matrix(yb_te, pred).ravel()
    rows.append({"threshold": th, "precision": round(tp/max(tp+fp,1),3), "recall": round(tp/max(tp+fn,1),3),
                 "false_positive_rate": round(fp/max(tn+fp,1),4)})
display(pd.DataFrame(rows))
print("Product thresholds: review >= 0.60, block >= 0.85 (plus deterministic hard rules).")
""")

code("""
# Score the six demo scenarios from the app's guard simulator
def bot_feature_row(feat):
    return pd.DataFrame([{
        "log_req": math.log1p(feat["requests_per_min"]),
        "log_don": math.log1p(feat["donations_last_10min"]),
        "log_age": math.log1p(feat["session_age_sec"]),
        "honeypot": 1.0 if feat["honeypot_filled"] else 0.0,
        "ua_bot": 1.0 if feat["ua_is_bot"] else 0.0,
        "log_dwell": math.log1p(feat["dwell_sec"]),
        "entropy": feat["click_entropy"],
        "fail_rate": feat["failed_pay_rate"],
        "log_amt": math.log(feat["amount_vs_typical"]),
    }])[BOT_COLS]

scenarios = [
    ("Normal donor", dict(requests_per_min=1.5, donations_last_10min=0, session_age_sec=90,
        honeypot_filled=False, ua_is_bot=False, dwell_sec=30, click_entropy=0.75,
        failed_pay_rate=0.03, amount_vs_typical=1.0)),
    ("Fast human (10 req/min)", dict(requests_per_min=10, donations_last_10min=1, session_age_sec=20,
        honeypot_filled=False, ua_is_bot=False, dwell_sec=8, click_entropy=0.6,
        failed_pay_rate=0.05, amount_vs_typical=1.0)),
    ("Scripted bot", dict(requests_per_min=30, donations_last_10min=4, session_age_sec=5,
        honeypot_filled=False, ua_is_bot=True, dwell_sec=2, click_entropy=0.15,
        failed_pay_rate=0.4, amount_vs_typical=3.0)),
    ("Honeypot filled", dict(requests_per_min=2, donations_last_10min=0, session_age_sec=60,
        honeypot_filled=True, ua_is_bot=False, dwell_sec=20, click_entropy=0.7,
        failed_pay_rate=0.02, amount_vs_typical=1.0)),
]
out = []
for name, feat in scenarios:
    score = float(bot_pipe.predict_proba(bot_feature_row(feat))[0, 1])
    decision = "block" if (feat["honeypot_filled"] or score >= 0.85) else ("review" if score >= 0.60 else "allow")
    out.append({"scenario": name, "risk_score": round(score, 3), "decision": decision})
display(pd.DataFrame(out))
""")

md("""
## 5. Operating cost per 1,000 active users

The app runs four small local models: a 20 MB EfficientNet-B0 backbone plus three scikit-learn models, served by a single Python process and SQLite. There is **no per-request LLM call** — campaign stories are deterministic templates. The dominant cost is a small always-on host; inference is effectively free at this scale.
""")

code("""
# Unit economics assumption check using the synthetic donor policy output
smart_per_1000 = float(policy.loc[4, "expected_rm_per_1000_impressions"])
mau = 1000
cards_per_user = 2.5
match_ratio = 0.30
hosting_usd = 6.0        # US$5 VPS + US$1/mo domain amortised; Cloudflare free tier can lower this
inference_usd = 0.25     # CPU inference budget (a few ms per request)
llm_usd = 0.0
fx = 4.5
impressions = mau * cards_per_user
gifts_rm = impressions / 1000 * smart_per_1000
match_rm = gifts_rm * match_ratio
funds_rm = gifts_rm + match_rm
cost_usd = hosting_usd + inference_usd + llm_usd
cost_rm = cost_usd * fx
print(f"Expected donor gifts : RM {gifts_rm:,.0f} (from {impressions:,.0f} views at RM {smart_per_1000:.0f}/1,000)")
print(f"Expected sponsor match: RM {match_rm:,.0f}")
print(f"Total expected funds  : RM {funds_rm:,.0f} (~US$ {funds_rm/fx:,.0f})")
print(f"Hosting + inference   : US$ {cost_usd:.2f}/mo (~RM {cost_rm:.2f})")
print(f"Cost per 1,000 active users: US$ {cost_usd:.2f}/mo")
print(f"Cost as % of funds    : {cost_rm/funds_rm*100:.2f}%")
print(f"Funds per US$ of cost : {funds_rm/fx/cost_usd:,.0f}x")
print("\\nAssumptions: 1,000 active users/mo, 2.5 pet cards per user, 30% sponsor match,")
print("US$6 hosting + US$0.25 inference, US$1 = RM4.50. Payment fees (2.9% + RM1) are pass-through.")
""")

md("""
## 6. Summary, limitations and rubric mapping

**What the notebook establishes**
- Photo appeal: frozen EfficientNet-B0 + Ridge reaches CV RMSE ≈ 18.33 vs 20.59 mean baseline (R² ≈ 0.21, Spearman ρ ≈ 0.40); the 12 flags alone have R² ≈ 0. This is a modest but real signal and is used only for relative prioritisation + coaching.
- Adoption speed: HistGradientBoosting reaches accuracy ≈ 0.41 vs 0.28 majority, QWK ≈ 0.35, long-stay AUC ≈ 0.71. Same-day adoption is poorly recalled; long-stay risk is the reliable output.
- Donor ask: on 80,000 synthetic impressions, the model reaches AUC ≈ 0.75 and the smart-ask policy improves expected revenue per 1,000 views by ~6% over flat RM25 (synthetic assumption; re-fit on live logs).
- Bot risk: on 40,000 synthetic sessions, AUC ≈ 0.90 with ~0.8% false-positive rate at the 0.60 review threshold; combined with deterministic honeypot/caps/rate limits.
- Cost: ≈ US$6.25/month per 1,000 active users vs ≈ RM 1,160 (~US$258) expected monthly funds, i.e. ~2.4% of funds raised.

**Honest limitations**
- Pawpularity is noisy and partly subjective; the model should not be treated as a verdict on a pet's worth.
- Adoption data is from 2019; behaviour and platform dynamics shift.
- Donor and bot models are trained on synthetic logs, clearly labelled; they validate the pipeline but not real-world lift.
- Payments, payouts, sponsors and premium tiers are simulated/mock in the live demo.
- Demo pet profiles are synthetic; photos are from the official Pawpularity starter dataset for competition judging only. No live PetFinder.my scraping.

**How this maps to the rubric**
- Data Science & Modeling (30%): four models doing real product work, baselines, 5-fold CV, honest error analysis, calibration, limitations.
- Impact & Viability (30%): smart-ask + sponsor match + verified payouts + bot safeguards, all exercised in the live app.
- Functionality & UX (20%): the live app runs end to end on new photos and form inputs, including the same model logic as this notebook.
- Operating Cost & Margin (10%): local CPU inference, 20 MB vision backbone, no per-request LLM, cost calculator in the app.
- Writeup & Demo Video (10%): this notebook, the README, the writeup draft and the 3-minute walkthrough script.
""")

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.9"},
}
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print("Wrote", OUT, "with", len(cells), "cells")

if "--no-exec" not in sys.argv:
    import nbformat
    from nbclient import NotebookClient
    nbfmt = nbformat.read(OUT, as_version=4)
    t0 = __import__("time").time()
    client = NotebookClient(nbfmt, timeout=1200, kernel_name="python3", resources={"metadata": {"path": os.path.dirname(OUT)}})
    client.execute()
    with open(OUT, "w", encoding="utf-8") as f:
        nbformat.write(nbfmt, f)
    print("Executed notebook in %.0fs" % (__import__("time").time() - t0))
