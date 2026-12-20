"""Shared feature engineering for PawPledge models (training + serving).

Keeping this in one place guarantees the Kaggle Notebook / training script and
the live app compute features in exactly the same order and encoding.
"""
from __future__ import annotations

import math
import re
from typing import Any, Dict, Iterable, List

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Pawpularity (photo appeal) feature schema
# ---------------------------------------------------------------------------
FLAGS: List[str] = [
    "Subject Focus", "Eyes", "Face", "Near", "Action", "Accessory",
    "Group", "Collage", "Human", "Occlusion", "Info", "Blur",
]

FLAG_LABELS: Dict[str, str] = {
    "Subject Focus": "Subject in focus",
    "Eyes": "Eyes visible",
    "Face": "Face in frame",
    "Near": "Close to camera",
    "Action": "Action shot",
    "Accessory": "Wearing an accessory",
    "Group": "Group / littermates",
    "Collage": "Collage",
    "Human": "Human in photo",
    "Occlusion": "Partially occluded",
    "Info": "Text / info overlay",
    "Blur": "Blur / motion blur",
}

# ---------------------------------------------------------------------------
# Adoption-speed feature schema (PetFinder.my Adoption Prediction starter set)
# ---------------------------------------------------------------------------
ADOPTION_CAT_COLS: List[str] = [
    "type", "breed1", "gender", "color1", "maturity", "fur",
    "vaccinated", "dewormed", "sterilized", "health", "state",
]
ADOPTION_NUM_COLS: List[str] = [
    "has_breed2", "age_log", "age_zero", "fee_log", "fee_zero", "photo",
    "video", "qty", "desc_len", "desc_words", "excl", "upper_ratio",
    "pos_words", "neg_words", "no_desc",
]
ADOPTION_CLASS_LABELS = [
    "Same day",
    "1-7 days",
    "8-30 days",
    "31-90 days",
    "90+ days",
]
# Mid-point of each AdoptionSpeed bucket, used to turn class probabilities into
# an expected waiting time in days. Bucket 4 is open-ended; 135 is a conservative
# working midpoint (91-180 days) and is documented in the model card.
ADOPTION_CLASS_MIDPOINTS = [0.5, 4.0, 19.0, 60.0, 135.0]

_POS_WORDS = [
    "love", "cute", "playful", "friendly", "sweet", "gentle", "healthy",
    "happy", "affectionate", "loyal", "calm", "good", "adorable", "active",
    "clever", "social", "trained", "vaccinated",
]
_NEG_WORDS = [
    "shy", "scared", "aggressive", "sick", "injury", "urgent", "abandoned",
    "malnourished", "skin", "tick", "flea", "disabled", "wound", "ill",
]


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return default
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def build_adoption_features(rows: Iterable[Dict[str, Any]] | pd.DataFrame) -> pd.DataFrame:
    """Build the 26 adoption-speed features from raw API rows or a DataFrame.

    Accepted input keys follow the PetFinder.my Adoption Prediction schema, with
    a few friendly aliases used by the web form. Missing values fall back to the
    dataset's most common values so the endpoint never breaks on partial input.
    """
    if isinstance(rows, pd.DataFrame):
        df = rows.copy()
    else:
        df = pd.DataFrame(list(rows))

    defaults = {
        "Type": 1, "Breed1": 307, "Breed2": 0, "Gender": 1,
        "Color1": 1, "Color2": 0, "Color3": 0, "MaturitySize": 2,
        "FurLength": 2, "Vaccinated": 3, "Dewormed": 3, "Sterilized": 3,
        "Health": 1, "Quantity": 1, "Fee": 0, "State": 41326,
        "VideoAmt": 0, "PhotoAmt": 3, "Age": 6, "Description": "",
    }
    aliases = {
        "Type": ["type", "species_id"], "Breed1": ["breed1", "breed_id"],
        "Breed2": ["breed2"], "Gender": ["gender_id"],
        "Color1": ["color1"], "Color2": ["color2"], "Color3": ["color3"],
        "MaturitySize": ["maturity_size", "maturity"], "FurLength": ["fur_length", "fur"],
        "Vaccinated": ["vaccinated"], "Dewormed": ["dewormed"],
        "Sterilized": ["sterilized"], "Health": ["health"],
        "Quantity": ["quantity", "qty"], "Fee": ["fee", "fee_rm"],
        "State": ["state", "state_id"], "VideoAmt": ["video_amt", "video"],
        "PhotoAmt": ["photo_amt", "photo_count"], "Age": ["age", "age_months"],
        "Description": ["description", "story", "desc"],
    }
    out = pd.DataFrame(index=df.index)
    for canonical, alts in aliases.items():
        series = None
        for alt in [canonical] + alts:
            if alt in df.columns:
                series = df[alt]
                break
        if series is None:
            series = pd.Series([defaults.get(canonical, 0)] * len(df), index=df.index)
        out[canonical] = series

    # Numeric coercion + sensible clipping for web form inputs
    for col, default in defaults.items():
        if col == "Description":
            continue
        out[col] = out[col].map(lambda v, d=default: _safe_int(v, d))
    out["Age"] = out["Age"].clip(0, 255)
    out["Fee"] = out["Fee"].clip(0, 3000)
    out["PhotoAmt"] = out["PhotoAmt"].clip(0, 60)
    out["VideoAmt"] = out["VideoAmt"].clip(0, 30)
    out["Quantity"] = out["Quantity"].clip(0, 30)
    desc = out["Description"].fillna("").astype(str)

    feats = pd.DataFrame(index=df.index)
    feats["type"] = out["Type"].astype(str)
    feats["breed1"] = out["Breed1"].astype(str)
    feats["gender"] = out["Gender"].astype(str)
    feats["color1"] = out["Color1"].astype(str)
    feats["maturity"] = out["MaturitySize"].astype(str)
    feats["fur"] = out["FurLength"].astype(str)
    feats["vaccinated"] = out["Vaccinated"].astype(str)
    feats["dewormed"] = out["Dewormed"].astype(str)
    feats["sterilized"] = out["Sterilized"].astype(str)
    feats["health"] = out["Health"].astype(str)
    feats["state"] = out["State"].astype(str)
    feats["has_breed2"] = (out["Breed2"] > 0).astype(int)
    feats["age_log"] = np.log1p(out["Age"].clip(0, 120))
    feats["age_zero"] = (out["Age"] == 0).astype(int)
    feats["fee_log"] = np.log1p(out["Fee"].clip(0, 500))
    feats["fee_zero"] = (out["Fee"] == 0).astype(int)
    feats["photo"] = np.log1p(out["PhotoAmt"])
    feats["video"] = (out["VideoAmt"] > 0).astype(int)
    feats["qty"] = out["Quantity"].clip(0, 10)
    feats["desc_len"] = np.log1p(desc.str.len())
    feats["desc_words"] = np.log1p(desc.str.split().str.len().fillna(0))
    feats["excl"] = desc.str.count("!")
    feats["upper_ratio"] = desc.apply(lambda s: sum(c.isupper() for c in s) / max(len(s), 1))
    low = desc.str.lower()
    feats["pos_words"] = low.apply(lambda s: sum(w in s for w in _POS_WORDS))
    feats["neg_words"] = low.apply(lambda s: sum(w in s for w in _NEG_WORDS))
    feats["no_desc"] = (desc.str.len() == 0).astype(int)

    return feats[ADOPTION_CAT_COLS + ADOPTION_NUM_COLS]


# ---------------------------------------------------------------------------
# Donor ask-propensity feature schema (synthetic-log model)
# ---------------------------------------------------------------------------
DONOR_ASK_GRID = [10, 25, 50, 100]
DONOR_CHANNELS = ["social", "direct", "email"]


def build_donor_features(df: pd.DataFrame) -> pd.DataFrame:
    """Feature frame for the donor conversion model.

    Required columns: appeal, urgency, returning, match, channel, ask.
    """
    d = df.copy()
    appeal = d["appeal"].astype(float).clip(0, 1)
    urgency = d["urgency"].astype(float).clip(0, 1)
    ask = d["ask"].astype(float).clip(1, 500)
    returning = d["returning"].astype(float).clip(0, 1)
    match = d["match"].astype(float).clip(0, 1)
    channel = d.get("channel", pd.Series(["social"] * len(d), index=d.index)).astype(str)
    x = pd.DataFrame(index=d.index)
    x["appeal"] = appeal
    x["urgency"] = urgency
    x["returning"] = returning
    x["match"] = match
    x["ask"] = ask
    x["ask_x_appeal"] = (ask / 25.0 - 1.0) * (appeal - 0.5)
    x["ask_sq"] = (ask / 25.0 - 1.0) ** 2
    x["channel_direct"] = (channel == "direct").astype(float)
    x["channel_email"] = (channel == "email").astype(float)
    x["channel_social"] = (channel == "social").astype(float)
    return x[[
        "appeal", "urgency", "returning", "match", "ask", "ask_x_appeal",
        "ask_sq", "channel_direct", "channel_email", "channel_social",
    ]]


# ---------------------------------------------------------------------------
# Bot / abuse risk feature schema (synthetic-log model)
# ---------------------------------------------------------------------------
BOT_FEATURE_COLS = [
    "log_req", "log_don", "log_age", "honeypot", "ua_bot", "log_dwell",
    "entropy", "fail_rate", "log_amt",
]


def build_bot_features(features: Dict[str, Any]) -> pd.DataFrame:
    """Convert raw session telemetry into the model's feature frame."""
    req = max(_safe_float(features.get("requests_per_min"), 1.5), 0)
    don = max(_safe_float(features.get("donations_last_10min"), 0), 0)
    age = max(_safe_float(features.get("session_age_sec"), 60), 0)
    honey = 1.0 if features.get("honeypot_filled") else 0.0
    ua = 1.0 if features.get("ua_is_bot") else 0.0
    dwell = max(_safe_float(features.get("dwell_sec"), 25), 0)
    entropy = min(max(_safe_float(features.get("click_entropy"), 0.7), 0), 1)
    fail = min(max(_safe_float(features.get("failed_pay_rate"), 0.03), 0), 1)
    amt = max(_safe_float(features.get("amount_vs_typical"), 1.0), 0.05)
    row = {
        "log_req": math.log1p(req),
        "log_don": math.log1p(don),
        "log_age": math.log1p(age),
        "honeypot": honey,
        "ua_bot": ua,
        "log_dwell": math.log1p(dwell),
        "entropy": entropy,
        "fail_rate": fail,
        "log_amt": math.log(amt),
    }
    return pd.DataFrame([row])[BOT_FEATURE_COLS]


def parse_bool_flag(value: Any) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return int(value != 0)
    if isinstance(value, str):
        return 1 if value.strip().lower() in {"1", "true", "yes", "on"} else 0
    return 0


def sanitize_text(value: Any, max_len: int = 600) -> str:
    """Trim user text to a safe length; HTML escaping happens at render time."""
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    return text[:max_len]
