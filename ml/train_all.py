"""Train all PawPledge models and write artifacts + metrics for the app.

Usage:
    python3 ml/train_all.py

Data (official PetFinder.my starter datasets, downloaded from Kaggle):
    data/raw/pawpularity_train.csv + data/raw/pawpularity/train/*.jpg
    data/raw/adoption_train.csv
    data/raw/BreedLabels.csv, ColorLabels.csv, StateLabels.csv (optional labels)

Artifacts land in app/model_store/.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
import warnings
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app.features import (  # noqa: E402
    ADOPTION_CAT_COLS, ADOPTION_CLASS_LABELS, ADOPTION_CLASS_MIDPOINTS,
    ADOPTION_NUM_COLS, BOT_FEATURE_COLS, DONOR_ASK_GRID, FLAGS,
    build_adoption_features, build_bot_features, build_donor_features,
)

from scipy.stats import spearmanr  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor  # noqa: E402
from sklearn.linear_model import LogisticRegression, Ridge  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score, brier_score_loss, cohen_kappa_score, confusion_matrix,
    f1_score, log_loss, mean_absolute_error, mean_squared_error,
    precision_score, recall_score, r2_score, roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import (  # noqa: E402
    OneHotEncoder, OrdinalEncoder, StandardScaler,
)

RAW = os.path.join(ROOT, "data", "raw")
PROC = os.path.join(ROOT, "data", "processed")
STORE = os.path.join(ROOT, "app", "model_store")
os.makedirs(PROC, exist_ok=True)
os.makedirs(STORE, exist_ok=True)


def _dump(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=_json_default)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


# ---------------------------------------------------------------------------
# 1. Pawpularity (photo appeal) model
# ---------------------------------------------------------------------------
def extract_effnet_embeddings(df: pd.DataFrame, img_dir: str) -> np.ndarray:
    """Frozen ImageNet EfficientNet-B0 embeddings (1280-d). Cached to disk."""
    cache = os.path.join(PROC, "effnetb0_emb.npy")
    if os.path.exists(cache):
        arr = np.load(cache)
        if arr.shape[0] == len(df):
            print(f"[pawpularity] reusing cached embeddings {arr.shape}")
            return arr
    import torch
    from PIL import Image
    from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1
    model = efficientnet_b0(weights=weights).eval().to(device)
    tf = weights.transforms()
    t0 = time.time()
    out = []
    paths = [os.path.join(img_dir, f"{pid}.jpg") for pid in df["Id"]]
    bs = 128
    with torch.no_grad():
        for s in range(0, len(paths), bs):
            batch = [tf(Image.open(p).convert("RGB")) for p in paths[s:s + bs]]
            x = torch.stack(batch).to(device)
            f = model.avgpool(model.features(x)).flatten(1)
            out.append(f.cpu().numpy())
            if s % (bs * 10) == 0:
                print(f"  embedded {s}/{len(paths)} ({time.time() - t0:.0f}s)", flush=True)
    emb = np.concatenate(out).astype(np.float32)
    np.save(cache, emb)
    print(f"[pawpularity] embeddings {emb.shape} in {time.time() - t0:.0f}s")
    return emb


def handcrafted_stats():
    cache = os.path.join(PROC, "handcrafted.npy")
    if not os.path.exists(cache):
        return {}
    hand = np.load(cache)
    df = pd.read_csv(os.path.join(RAW, "pawpularity_train.csv"))
    y = df["Pawpularity"].values.astype(float)
    names = [
        "brightness", "contrast", "sharpness", "saturation", "value",
        "center_contrast", "edge_density", "dynamic_range", "center_std",
        "log_sharpness",
    ]
    stats = {}
    for i, name in enumerate(names):
        col = hand[:, i].astype(float)
        q25, med, q75 = np.percentile(col, [25, 50, 75])
        corr = float(np.corrcoef(col, y)[0, 1])
        lo = col <= q25
        hi = col >= q75
        stats[name] = {
            "median": float(med), "q25": float(q25), "q75": float(q75),
            "corr_with_pawpularity": corr,
            "mean_y_bottom_quartile": float(y[lo].mean()),
            "mean_y_top_quartile": float(y[hi].mean()),
        }
    return stats


def train_pawpularity():
    print("\n=== 1. Pawpularity regressor ===")
    df = pd.read_csv(os.path.join(RAW, "pawpularity_train.csv"))
    y = df["Pawpularity"].values.astype(float)
    flags = df[FLAGS].values.astype(np.float32)
    img_dir = os.path.join(RAW, "pawpularity", "train")
    emb = extract_effnet_embeddings(df, img_dir)

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    baseline_pred = np.full_like(y, y.mean())
    baseline = {
        "rmse": float(np.sqrt(mean_squared_error(y, baseline_pred))),
        "mae": float(mean_absolute_error(y, baseline_pred)),
        "r2": 0.0, "spearman": 0.0,
    }

    # Flags-only baseline: important honest check (the 12 metadata flags alone
    # are almost uncorrelated with Pawpularity; the photo embedding does the work).
    flags_oof = np.zeros(len(y))
    for tr, va in kf.split(flags):
        m = make_pipeline(StandardScaler(), Ridge(alpha=10)).fit(flags[tr], y[tr])
        flags_oof[va] = m.predict(flags[va])
    flags_only = {
        "rmse": float(np.sqrt(mean_squared_error(y, flags_oof))),
        "mae": float(mean_absolute_error(y, flags_oof)),
        "r2": float(r2_score(y, flags_oof)),
        "spearman": float(spearmanr(y, flags_oof).statistic),
    }

    # Tune Ridge alpha on embeddings with 5-fold CV.
    alpha_grid = [2000, 4000, 8000, 16000]
    cv_rows = []
    best_alpha, best_rmse, best_oof = None, 1e9, None
    for alpha in alpha_grid:
        oof = np.zeros(len(y))
        for tr, va in kf.split(emb):
            m = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(emb[tr], y[tr])
            oof[va] = m.predict(emb[va])
        rmse = float(np.sqrt(mean_squared_error(y, oof)))
        row = {
            "alpha": alpha,
            "rmse": rmse,
            "mae": float(mean_absolute_error(y, oof)),
            "r2": float(r2_score(y, oof)),
            "spearman": float(spearmanr(y, oof).statistic),
        }
        cv_rows.append(row)
        print(f"  ridge alpha={alpha:<6} RMSE={row['rmse']:.3f} MAE={row['mae']:.3f} "
              f"R2={row['r2']:.3f} rho={row['spearman']:.3f}")
        if rmse < best_rmse:
            best_alpha, best_rmse, best_oof = alpha, rmse, oof

    # Nonlinear comparison on PCA-128 features (for the notebook's error analysis)
    pca = PCA(n_components=128, random_state=42).fit(emb)
    emb_pca = pca.transform(emb)
    hgb_oof = np.zeros(len(y))
    for tr, va in kf.split(emb_pca):
        hgb = HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.03, max_leaf_nodes=15,
            min_samples_leaf=30, l2_regularization=5.0, random_state=42,
        ).fit(emb_pca[tr], y[tr])
        hgb_oof[va] = hgb.predict(emb_pca[va])
    hgb_metrics = {
        "rmse": float(np.sqrt(mean_squared_error(y, hgb_oof))),
        "mae": float(mean_absolute_error(y, hgb_oof)),
        "r2": float(r2_score(y, hgb_oof)),
        "spearman": float(spearmanr(y, hgb_oof).statistic),
    }
    print(f"  HGB on PCA128     RMSE={hgb_metrics['rmse']:.3f} R2={hgb_metrics['r2']:.3f}")

    final_metrics = next(r for r in cv_rows if r["alpha"] == best_alpha)
    final_pipe = make_pipeline(StandardScaler(), Ridge(alpha=best_alpha)).fit(emb, y)
    joblib.dump({"pipeline": final_pipe, "alpha": best_alpha, "embedding_dim": emb.shape[1]},
                os.path.join(STORE, "pawpularity_ridge.joblib"))

    # Save the EfficientNet-B0 backbone weights so the app runs offline.
    import torch
    from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0
    backbone = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
    torch.save(backbone.state_dict(), os.path.join(STORE, "effnetb0_state.pt"))

    # Error analysis slices
    resid = y - best_oof
    worst_idx = np.argsort(np.abs(resid))[-5:][::-1]
    worst = [
        {"id": str(df.iloc[i]["Id"]), "actual": int(y[i]), "predicted": round(float(best_oof[i]), 1)}
        for i in worst_idx
    ]
    # residual by actual-score bin
    bins = pd.qcut(y, 5, labels=False, duplicates="drop")
    by_bin = []
    for b in sorted(np.unique(bins)):
        mask = bins == b
        by_bin.append({
            "bin": int(b), "n": int(mask.sum()),
            "actual_mean": float(y[mask].mean()),
            "pred_mean": float(best_oof[mask].mean()),
            "rmse": float(np.sqrt(mean_squared_error(y[mask], best_oof[mask]))),
        })

    flag_stats = {}
    for f in FLAGS:
        v = df[f].values.astype(int)
        m1 = v == 1
        flag_stats[f] = {
            "n1": int(m1.sum()),
            "mean_y1": float(y[m1].mean()) if m1.any() else None,
            "mean_y0": float(y[~m1].mean()),
            "delta": float(y[m1].mean() - y[~m1].mean()) if m1.any() else None,
        }

    meta = {
        "model": "EfficientNet-B0 (frozen ImageNet) + Ridge",
        "target": "Pawpularity score (1-100)",
        "n_train": int(len(y)),
        "y_mean": float(y.mean()),
        "y_std": float(y.std()),
        "y_sorted": [int(v) for v in np.sort(y)],
        "baseline_mean": baseline,
        "flags_only_ridge": flags_only,
        "cv_folds": 5,
        "cv": cv_rows,
        "chosen_alpha": best_alpha,
        "chosen_metrics": final_metrics,
        "hgb_pca128": hgb_metrics,
        "residual_std": float(np.sqrt(mean_squared_error(y, best_oof))),
        "residual_by_actual_bin": by_bin,
        "worst_errors": worst,
        "flag_stats": flag_stats,
        "handcrafted_stats": handcrafted_stats(),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "caveats": [
            "Pawpularity is a noisy, partly subjective target; frozen embeddings explain ~21% of variance.",
            "The 12 composition flags alone are nearly uncorrelated with Pawpularity (R2 ~ 0).",
            "Use the score as a relative prioritisation signal, not as a promise of donations or adoption.",
        ],
    }
    _dump(os.path.join(STORE, "pawpularity_meta.json"), meta)
    return meta


# ---------------------------------------------------------------------------
# 2. Adoption speed model
# ---------------------------------------------------------------------------
def train_adoption():
    print("\n=== 2. Adoption-speed classifier ===")
    df = pd.read_csv(os.path.join(RAW, "adoption_train.csv"))
    y = df["AdoptionSpeed"].values.astype(int)
    X = build_adoption_features(df)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    majority = {
        "accuracy": float((y == np.bincount(y).argmax()).mean()),
        "macro_f1": float(f1_score(y, np.full_like(y, np.bincount(y).argmax()), average="macro")),
    }
    print(f"  majority baseline acc={majority['accuracy']:.4f}")

    # Logistic regression baseline with one-hot categoricals
    pre_lr = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), ADOPTION_CAT_COLS),
        ("num", StandardScaler(), ADOPTION_NUM_COLS),
    ])
    lr_pipe = make_pipeline(pre_lr, LogisticRegression(max_iter=2000, C=0.5))
    lr_oof = np.zeros((len(y), 5))
    for tr, va in skf.split(X, y):
        lr_pipe.fit(X.iloc[tr], y[tr])
        lr_oof[va] = lr_pipe.predict_proba(X.iloc[va])
    lr_pred = lr_oof.argmax(axis=1)
    lr_metrics = {
        "accuracy": float(accuracy_score(y, lr_pred)),
        "macro_f1": float(f1_score(y, lr_pred, average="macro")),
        "qwk": float(cohen_kappa_score(y, lr_pred, weights="quadratic")),
        "log_loss": float(log_loss(y, lr_oof)),
        "long_stay_auc": float(roc_auc_score((y >= 3).astype(int), lr_oof[:, 3:].sum(axis=1))),
    }
    print(f"  logreg  acc={lr_metrics['accuracy']:.4f} macroF1={lr_metrics['macro_f1']:.4f} "
          f"QWK={lr_metrics['qwk']:.4f} longAUC={lr_metrics['long_stay_auc']:.4f}")

    # HistGradientBoosting with ordinal-encoded categoricals (chosen model)
    pre_hgb = ColumnTransformer([
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                               encoded_missing_value=-1), ADOPTION_CAT_COLS),
        ("num", "passthrough", ADOPTION_NUM_COLS),
    ])
    hgb_pipe = make_pipeline(
        pre_hgb,
        HistGradientBoostingClassifier(
            max_iter=250, learning_rate=0.05, max_leaf_nodes=31,
            min_samples_leaf=40, l2_regularization=1.0, random_state=42,
        ),
    )
    oof = np.zeros((len(y), 5))
    for tr, va in skf.split(X, y):
        hgb_pipe.fit(X.iloc[tr], y[tr])
        oof[va] = hgb_pipe.predict_proba(X.iloc[va])
    pred = oof.argmax(axis=1)
    metrics = {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "qwk": float(cohen_kappa_score(y, pred, weights="quadratic")),
        "log_loss": float(log_loss(y, oof)),
        "long_stay_auc": float(roc_auc_score((y >= 3).astype(int), oof[:, 3:].sum(axis=1))),
    }
    cm = confusion_matrix(y, pred)
    per_class_recall = (cm.diagonal() / cm.sum(axis=1)).round(4).tolist()
    print(f"  HGB     acc={metrics['accuracy']:.4f} macroF1={metrics['macro_f1']:.4f} "
          f"QWK={metrics['qwk']:.4f} longAUC={metrics['long_stay_auc']:.4f}")
    print(f"  per-class recall {per_class_recall}")

    # Calibration of long-stay probability
    long_p = oof[:, 3:].sum(axis=1)
    long_y = (y >= 3).astype(int)
    cal = []
    qs = pd.qcut(long_p, 5, labels=False, duplicates="drop")
    for b in sorted(np.unique(qs)):
        mask = qs == b
        cal.append({
            "bin": int(b), "n": int(mask.sum()),
            "mean_pred": float(long_p[mask].mean()),
            "actual_rate": float(long_y[mask].mean()),
        })

    final_pipe = hgb_pipe.fit(X, y)
    joblib.dump(final_pipe, os.path.join(STORE, "adoption_hgb.joblib"))

    labels = {"breeds": {}, "colors": {}, "states": {}}
    for fname, key, idcol, namecol in [
        ("BreedLabels.csv", "breeds", "BreedID", "BreedName"),
        ("ColorLabels.csv", "colors", "ColorID", "ColorName"),
        ("StateLabels.csv", "states", "StateID", "StateName"),
    ]:
        p = os.path.join(RAW, fname)
        if os.path.exists(p):
            lab = pd.read_csv(p)
            labels[key] = {str(int(r[idcol])): str(r[namecol]) for _, r in lab.iterrows()}

    meta = {
        "model": "HistGradientBoostingClassifier (ordinal-encoded categoricals)",
        "target": "AdoptionSpeed 0-4",
        "n_train": int(len(y)),
        "class_counts": {str(k): int(v) for k, v in pd.Series(y).value_counts().sort_index().items()},
        "class_labels": ADOPTION_CLASS_LABELS,
        "class_midpoints_days": ADOPTION_CLASS_MIDPOINTS,
        "majority_baseline": majority,
        "logistic_regression": lr_metrics,
        "chosen_metrics": metrics,
        "confusion_matrix": cm.tolist(),
        "per_class_recall": per_class_recall,
        "long_stay_calibration": cal,
        "cat_cols": ADOPTION_CAT_COLS,
        "num_cols": ADOPTION_NUM_COLS,
        "labels": labels,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "caveats": [
            "Trained on 2019 PetFinder.my listings; adoption dynamics and user behaviour shift over time.",
            "Same-day adoptions (class 0) are rare and poorly recalled; the model is strongest at separating 90+ day stays.",
            "Predictions are associational: changing a field does not prove a causal change in waiting time.",
        ],
    }
    _dump(os.path.join(STORE, "adoption_meta.json"), meta)
    return meta


# ---------------------------------------------------------------------------
# 3. Donor response / smart-ask model (documented synthetic logs)
# ---------------------------------------------------------------------------
def simulate_donor_logs(n: int = 80000, seed: int = 11) -> pd.DataFrame:
    """Synthetic impression -> donation log, clearly documented as simulated.

    The functional form is an assumption-based calibration to typical small-donor
    behaviour (avg conversion ~1.3%, gifts RM 10-100). Replace with real logs
    when the product is live; the model code stays the same.
    """
    rng = np.random.default_rng(seed)
    appeal = rng.beta(2, 2, n)
    urgency = rng.beta(2, 2, n)
    returning = rng.binomial(1, 0.22, n)
    match = rng.binomial(1, 0.30, n)
    channel = rng.choice(["social", "direct", "email"], n, p=[0.55, 0.30, 0.15])
    ask = rng.choice(DONOR_ASK_GRID, n, p=[0.15, 0.55, 0.15, 0.15])
    ch_eff = np.where(channel == "direct", 0.35, np.where(channel == "email", 0.20, 0.0))
    ask_eff = np.where(ask == 10, 0.12, np.where(ask == 25, 0.0, np.where(ask == 50, -1.0, -2.9)))
    inter = 1.1 * (appeal - 0.5) * ((ask / 25.0) - 1.0)
    logit = (-4.75 + 1.4 * (appeal - 0.5) + 1.0 * (urgency - 0.5)
             + 0.65 * returning + 0.75 * match + ch_eff + ask_eff + inter)
    p = 1.0 / (1.0 + np.exp(-logit))
    y = rng.binomial(1, p)
    return pd.DataFrame({
        "appeal": appeal, "urgency": urgency, "returning": returning,
        "match": match, "channel": channel, "ask": ask, "y": y,
    })


def train_donor():
    print("\n=== 3. Donor response / smart-ask model (synthetic) ===")
    df = simulate_donor_logs()
    X = build_donor_features(df)
    y = df["y"].values
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    pipe.fit(Xtr, ytr)
    pr = pipe.predict_proba(Xte)[:, 1]
    metrics = {
        "auc": float(roc_auc_score(yte, pr)),
        "brier": float(brier_score_loss(yte, pr)),
        "log_loss": float(log_loss(yte, pr)),
        "mean_predicted": float(pr.mean()),
        "mean_actual": float(yte.mean()),
    }
    print(f"  AUC={metrics['auc']:.4f} Brier={metrics['brier']:.5f} "
          f"logloss={metrics['log_loss']:.4f} mean_pred={metrics['mean_predicted']:.4f}")

    # Policy comparison on holdout: fixed RM25 vs smart ask grid.
    completion = 0.92  # 8% simulated drop-off after clicking "donate"
    te = df.loc[Xte.index].copy()
    grid_cols = []
    expected_matrix = []
    for a in DONOR_ASK_GRID:
        g = Xte.copy()
        g["ask"] = a
        g["ask_x_appeal"] = (a / 25.0 - 1.0) * (g["appeal"] - 0.5)
        g["ask_sq"] = (a / 25.0 - 1.0) ** 2
        p_a = pipe.predict_proba(g)[:, 1]
        grid_cols.append(p_a)
        expected_matrix.append(p_a * a * completion)
    expected_matrix = np.stack(expected_matrix, axis=1)
    best_idx = expected_matrix.argmax(axis=1)
    chosen_ask = np.array(DONOR_ASK_GRID)[best_idx]
    exp_smart = float(expected_matrix.max(axis=1).mean() * 1000)
    fixed = {}
    for i, a in enumerate(DONOR_ASK_GRID):
        fixed[str(a)] = float(expected_matrix[:, i].mean() * 1000)
    exp_fixed25 = fixed["25"]
    uplift = (exp_smart / exp_fixed25 - 1.0) * 100 if exp_fixed25 else 0.0
    policy = {
        "completion_rate": completion,
        "expected_rm_per_1000_impressions": {
            "fixed_25": round(exp_fixed25, 1),
            "smart_ask": round(exp_smart, 1),
            "fixed_grid": {k: round(v, 1) for k, v in fixed.items()},
        },
        "uplift_vs_fixed25_pct": round(uplift, 1),
        "chosen_ask_distribution": {
            str(k): round(float(v), 3) for k, v in pd.Series(chosen_ask).value_counts(normalize=True).items()
        },
        "chosen_ask_by_appeal_quartile": {
            str(k): round(float(v), 1) for k, v in
            pd.DataFrame({"appeal": te["appeal"].values, "ask": chosen_ask})
            .assign(q=lambda d: pd.qcut(d["appeal"], 4, labels=False))
            .groupby("q")["ask"].mean().items()
        },
        "conversion_by_ask_observed": {
            str(k): round(float(v), 4) for k, v in df.groupby("ask")["y"].mean().items()
        },
    }
    print(f"  expected RM/1000 impressions: fixed RM25={exp_fixed25:.1f} -> "
          f"smart={exp_smart:.1f} (+{uplift:.1f}%)")
    print(f"  chosen asks: {policy['chosen_ask_distribution']}")

    final_pipe = pipe.fit(X, y)
    joblib.dump(final_pipe, os.path.join(STORE, "donor_logreg.joblib"))
    meta = {
        "model": "LogisticRegression on synthetic impression logs",
        "synthetic": True,
        "n_simulated": int(len(df)),
        "generator": {
            "seed": 11,
            "avg_conversion": float(y.mean()),
            "features": ["appeal", "urgency", "returning", "match", "channel", "ask"],
            "note": "Assumption-based calibration (avg conversion ~1.3%, gifts RM10-100). "
                    "Not real donor data; re-fit on live logs before drawing financial conclusions.",
        },
        "metrics": metrics,
        "policy_evaluation": policy,
        "ask_grid": DONOR_ASK_GRID,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    _dump(os.path.join(STORE, "donor_meta.json"), meta)
    return meta


# ---------------------------------------------------------------------------
# 4. Bot / abuse risk model (documented synthetic logs)
# ---------------------------------------------------------------------------
def simulate_bot_logs(n: int = 40000, seed: int = 2026) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    bot = rng.binomial(1, 0.12, n)

    def lognorm(mean, sigma):
        return rng.lognormal(np.log(mean), sigma, n)

    req = np.where(bot, lognorm(6.5, 0.9), lognorm(1.8, 0.9)).clip(0, 200)
    don = np.where(bot, rng.poisson(1.2, n), rng.poisson(0.10, n)).clip(0, 20)
    age = np.where(bot, lognorm(70, 1.1), lognorm(180, 1.1)).clip(0, 1e6)
    honey = np.where(bot, rng.binomial(1, 0.22, n), rng.binomial(1, 0.01, n))
    ua = np.where(bot, rng.binomial(1, 0.25, n), rng.binomial(1, 0.02, n))
    dwell = np.where(bot, lognorm(14, 1.0), lognorm(30, 1.0)).clip(0, 1e4)
    ent = np.where(bot, rng.beta(3, 3, n), rng.beta(5, 2, n))
    fail = np.where(bot, rng.beta(2, 8, n), rng.beta(1, 15, n))
    amt = np.where(bot, lognorm(1.4, 0.5), lognorm(1.0, 0.4)).clip(0.1, 20)

    X = np.column_stack([
        np.log1p(req), np.log1p(don), np.log1p(age), honey, ua,
        np.log1p(dwell), ent, fail, np.log(amt),
    ])
    # Measurement noise + 3% label noise each class so metrics are not cartoonishly perfect.
    X[:, :3] += rng.normal(0, 0.25, X[:, :3].shape)
    X[:, 5] += rng.normal(0, 0.25, X[:, 5].shape)
    X[:, 8] += rng.normal(0, 0.15, X[:, 8].shape)
    flip = rng.binomial(1, 0.03, n).astype(bool)
    y = bot.copy()
    y[flip] = 1 - y[flip]
    df = pd.DataFrame(X, columns=BOT_FEATURE_COLS)
    df["y"] = y
    return df


def train_bot():
    print("\n=== 4. Bot / abuse risk model (synthetic) ===")
    df = simulate_bot_logs()
    X = df[BOT_FEATURE_COLS]
    y = df["y"].values
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    pipe.fit(Xtr, ytr)
    pr = pipe.predict_proba(Xte)[:, 1]
    metrics = {
        "auc": float(roc_auc_score(yte, pr)),
        "brier": float(brier_score_loss(yte, pr)),
        "log_loss": float(log_loss(yte, pr)),
    }
    thresholds = {}
    for th in [0.4, 0.5, 0.6, 0.7, 0.8]:
        pred = (pr >= th).astype(int)
        tn, fp, fn, tp = confusion_matrix(yte, pred).ravel()
        thresholds[str(th)] = {
            "precision": round(float(tp / max(tp + fp, 1)), 3),
            "recall": round(float(tp / max(tp + fn, 1)), 3),
            "false_positive_rate": round(float(fp / max(tn + fp, 1)), 4),
        }
    print(f"  AUC={metrics['auc']:.4f} Brier={metrics['brier']:.4f} "
          f"FPR@0.6={thresholds['0.6']['false_positive_rate']} "
          f"recall@0.6={thresholds['0.6']['recall']}")

    final_pipe = pipe.fit(X, y)
    joblib.dump(final_pipe, os.path.join(STORE, "bot_logreg.joblib"))
    meta = {
        "model": "LogisticRegression on synthetic session logs",
        "synthetic": True,
        "n_simulated": int(len(df)),
        "generator": {
            "seed": 2026, "bot_share": 0.12, "label_noise_each_class": 0.03,
            "features": BOT_FEATURE_COLS,
            "note": "Synthetic abuse sessions with measurement and label noise; "
                    "re-fit on live logs before production tuning.",
        },
        "metrics": metrics,
        "thresholds": thresholds,
        "decision_thresholds": {"review": 0.60, "block": 0.85},
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    _dump(os.path.join(STORE, "bot_meta.json"), meta)
    return meta


def main():
    t0 = time.time()
    p = train_pawpularity()
    a = train_adoption()
    d = train_donor()
    b = train_bot()
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "pawpularity": {
            "chosen": p["chosen_metrics"], "baseline_mean": p["baseline_mean"],
            "flags_only": p["flags_only_ridge"], "n_train": p["n_train"],
            "model": p["model"], "chosen_alpha": p["chosen_alpha"],
        },
        "adoption": {
            "chosen": a["chosen_metrics"], "majority": a["majority_baseline"],
            "logistic": a["logistic_regression"], "n_train": a["n_train"],
            "model": a["model"], "per_class_recall": a["per_class_recall"],
        },
        "donor": {
            "metrics": d["metrics"], "policy": d["policy_evaluation"],
            "synthetic": True, "model": d["model"],
        },
        "bot": {
            "metrics": b["metrics"], "thresholds": b["thresholds"],
            "synthetic": True, "model": b["model"],
        },
    }
    _dump(os.path.join(STORE, "metrics.json"), summary)
    print(f"\nAll models trained and saved in {time.time() - t0:.0f}s -> {STORE}")


if __name__ == "__main__":
    main()
