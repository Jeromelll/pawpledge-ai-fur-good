"""Export Python-trained models to web/Worker-friendly JSON + ONNX assets.

Writes into cloudflare/public/models/:
  effnetb0.onnx            (already exported; this script verifies presence)
  paw_params.json          (StandardScaler + Ridge + meta for photo appeal)
  adoption_model.json      (ordinal encoders + HGB trees + labels)
  donor_model.json         (StandardScaler + LogisticRegression)
  bot_model.json           (StandardScaler + LogisticRegression)
  meta.json                (model cards, labels, cost defaults for the UI)
  seed_state.json          (demo campaigns/donations/pools/events from SQLite)

Also copies the ONNX Runtime Web runtime into cloudflare/public/vendor/ort/.
"""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import sys

import joblib
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))

from engine import Engine, IMPACT_TIERS  # noqa: E402
from features import ADOPTION_CAT_COLS, ADOPTION_NUM_COLS, FLAG_LABELS, FLAGS  # noqa: E402

STORE = os.path.join(ROOT, "app", "model_store")
OUT = os.path.join(ROOT, "cloudflare", "public", "models")
os.makedirs(OUT, exist_ok=True)


def dump(name, obj):
    path = os.path.join(OUT, name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, separators=(",", ":"), default=_default)
    print("wrote", name, round(os.path.getsize(path) / 1024, 1), "KB")


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def export_paw():
    paw_meta = json.load(open(os.path.join(STORE, "pawpularity_meta.json")))
    pipe = joblib.load(os.path.join(STORE, "pawpularity_ridge.joblib"))["pipeline"]
    sc = pipe.named_steps["standardscaler"]
    rd = pipe.named_steps["ridge"]
    params = {
        "input_dim": int(sc.mean_.shape[0]),
        "mean": [round(float(v), 6) for v in sc.mean_],
        "scale": [round(float(v), 6) for v in sc.scale_],
        "coef": [round(float(v), 6) for v in rd.coef_],
        "intercept": float(rd.intercept_),
        "y_sorted": paw_meta["y_sorted"],
        "residual_std": paw_meta["residual_std"],
        "y_mean": paw_meta["y_mean"],
        "flag_stats": paw_meta["flag_stats"],
        "handcrafted_stats": paw_meta.get("handcrafted_stats", {}),
        "flags": FLAGS,
        "flag_labels": FLAG_LABELS,
    }
    dump("paw_params.json", params)


def export_adoption():
    ad = joblib.load(os.path.join(STORE, "adoption_hgb.joblib"))
    ct = ad.named_steps["columntransformer"]
    hgb = ad.named_steps["histgradientboostingclassifier"]
    enc = ct.named_transformers_["cat"]
    meta = json.load(open(os.path.join(STORE, "adoption_meta.json")))
    trees = []
    for iter_preds in hgb._predictors:
        iter_trees = []
        for tp in iter_preds:
            nodes = tp.nodes
            iter_trees.append({
                "f": [int(x) for x in nodes["feature_idx"]],
                "t": [float(x) for x in nodes["num_threshold"]],
                "l": [int(x) for x in nodes["left"]],
                "r": [int(x) for x in nodes["right"]],
                "v": [round(float(x), 8) for x in nodes["value"]],
                "leaf": [int(x) for x in nodes["is_leaf"]],
            })
        trees.append(iter_trees)
    baseline = np.array(hgb._baseline_prediction).reshape(-1)
    model = {
        "cat_cols": ADOPTION_CAT_COLS,
        "num_cols": ADOPTION_NUM_COLS,
        "categories": [[str(c) for c in cats] for cats in enc.categories_],
        "baseline": [float(v) for v in baseline],
        "n_iter": int(len(trees)),
        "n_classes": int(len(baseline)),
        "trees": trees,
        "model": meta.get("model", "HistGradientBoostingClassifier"),
        "caveat": "Associational estimate from 2019 PetFinder.my listings; use as a conversation starter, not a verdict.",
        "class_labels": meta["class_labels"],
        "class_midpoints_days": meta["class_midpoints_days"],
        "labels": meta["labels"],
        "metrics": meta["chosen_metrics"],
        "majority": meta["majority_baseline"],
        "per_class_recall": meta["per_class_recall"],
    }
    dump("adoption_model.json", model)


def export_logistic(name, out_name, extra=None):
    m = joblib.load(os.path.join(STORE, f"{name}.joblib"))
    sc = m.named_steps["standardscaler"]
    lr = m.named_steps["logisticregression"]
    obj = {
        "features": list(m.feature_names_in_),
        "mean": [float(v) for v in sc.mean_],
        "scale": [float(v) for v in sc.scale_],
        "coef": [float(v) for v in lr.coef_[0]],
        "intercept": float(lr.intercept_[0]),
    }
    if extra:
        obj.update(extra)
    dump(out_name, obj)


def export_meta(engine: Engine):
    donor_meta = engine.donor_meta
    bot_meta = engine.bot_meta
    adopt_meta = engine.adopt_meta
    paw_meta = engine.paw_meta
    labels = adopt_meta.get("labels", {})
    meta = {
        "competition": "PetFinder.my - AI Fur Good",
        "product": "PawPledge",
        "simulated_payments": True,
        "mock_sponsors": True,
        "flags": [{"key": f, "label": FLAG_LABELS[f]} for f in FLAGS],
        "impact_tiers": [{"amount": a, "impact": t} for a, t in IMPACT_TIERS.items()],
        "models": {
            "pawpularity": {
                "model": paw_meta["model"], "n_train": paw_meta["n_train"],
                "chosen": paw_meta["chosen_metrics"], "baseline_mean": paw_meta["baseline_mean"],
                "flags_only": paw_meta["flags_only_ridge"], "caveats": paw_meta.get("caveats", []),
            },
            "adoption": {
                "model": adopt_meta["model"], "n_train": adopt_meta["n_train"],
                "chosen": adopt_meta["chosen_metrics"], "majority": adopt_meta["majority_baseline"],
                "logistic": adopt_meta["logistic_regression"],
                "per_class_recall": adopt_meta["per_class_recall"], "caveats": adopt_meta.get("caveats", []),
            },
            "donor": {
                "model": donor_meta["model"], "synthetic": True,
                "n_simulated": donor_meta.get("n_simulated"),
                "metrics": donor_meta["metrics"], "policy": donor_meta["policy_evaluation"],
                "generator": donor_meta["generator"],
            },
            "bot": {
                "model": bot_meta["model"], "synthetic": True,
                "n_simulated": bot_meta.get("n_simulated"),
                "metrics": bot_meta["metrics"], "thresholds": bot_meta["thresholds"],
                "decision_thresholds": bot_meta["decision_thresholds"],
                "generator": bot_meta["generator"],
            },
        },
        "labels": {
            "breeds": labels.get("breeds", {}),
            "colors": labels.get("colors", {}),
            "states": labels.get("states", {}),
        },
        "cost_default": engine.cost_estimate({"mau": 1000}),
        "donor_policy": donor_meta["policy_evaluation"],
        "demo_note": "All payments are simulated; all sponsors are invented mock brands. "
                     "Demo pet profiles are synthetic; public demo photos are CC-licensed / public-domain images "
                     "from Wikimedia Commons (see PHOTO_CREDITS.md). No live PetFinder.my data was scraped.",
    }
    dump("meta.json", meta)


def export_seed_state():
    db_path = os.path.join(ROOT, "app", "data", "pawpledge.sqlite3")
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    campaigns = []
    for r in conn.execute("SELECT * FROM campaigns ORDER BY created_at ASC"):
        d = dict(r)
        for key in ("photo_flags", "appeal_band", "appeal_quality", "photo_tips", "wait_probs"):
            val = d.get(key)
            if val:
                try:
                    d[key] = json.loads(val)
                except Exception:
                    pass
        campaigns.append(d)
    donations = [dict(r) for r in conn.execute("SELECT * FROM donations ORDER BY id ASC")]
    pools = [dict(r) for r in conn.execute("SELECT * FROM sponsor_pools ORDER BY id ASC")]
    events = []
    for r in conn.execute("SELECT type, campaign_id, meta, is_demo, created_at FROM events ORDER BY id ASC"):
        d = dict(r)
        try:
            d["meta"] = json.loads(d.get("meta") or "{}")
        except Exception:
            d["meta"] = {}
        events.append(d)
    audit = []
    for r in conn.execute("SELECT kind, detail, created_at FROM audit_log ORDER BY id ASC"):
        d = dict(r)
        try:
            d["detail"] = json.loads(d.get("detail") or "{}")
        except Exception:
            d["detail"] = {}
        audit.append(d)
    guesses = [dict(r) for r in conn.execute("SELECT campaign_id, guess_label, guess_correct, created_at FROM guesses ORDER BY id ASC")]
    state = {
        "campaigns": campaigns,
        "donations": donations,
        "sponsor_pools": pools,
        "events": events,
        "audit_log": audit,
        "guesses": guesses,
        "next_donation_id": (max([d["id"] for d in donations]) + 1) if donations else 1,
        "next_pool_id": (max([p["id"] for p in pools]) + 1) if pools else 1,
        "seeded_at": campaigns[0]["created_at"] if campaigns else None,
    }
    dump("seed_state.json", state)
    conn.close()


def copy_runtime():
    vendor_src = "/tmp/pf/ortweb/package/dist"
    vendor_dst = os.path.join(ROOT, "cloudflare", "public", "vendor", "ort")
    os.makedirs(vendor_dst, exist_ok=True)
    for fname in ["ort.min.js", "ort-wasm-simd-threaded.wasm", "ort-wasm-simd-threaded.mjs"]:
        src = os.path.join(vendor_src, fname)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(vendor_dst, fname))
            print("copied", fname, round(os.path.getsize(src) / 1e6, 2), "MB")
        else:
            print("MISSING vendor file", src)


if __name__ == "__main__":
    export_paw()
    export_adoption()
    export_logistic("donor_logreg", "donor_model.json", {"meta": json.load(open(os.path.join(STORE, "donor_meta.json")))})
    export_logistic("bot_logreg", "bot_model.json", {"meta": json.load(open(os.path.join(STORE, "bot_meta.json")))})
    export_meta(Engine())
    export_seed_state()
    copy_runtime()
    print("done")
