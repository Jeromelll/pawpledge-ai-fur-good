"""Model loading + inference for PawPledge.

Everything here is local, CPU-only and free: one small vision backbone
(EfficientNet-B0, 20 MB) for appeal scoring, two scikit-learn models for
adoption speed and donor ask propensity, and one logistic model for bot risk.
"""
from __future__ import annotations

import base64
import bisect
import io
import json
import math
import os
import re
import threading
import warnings
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from PIL import Image

from features import (
    ADOPTION_CLASS_LABELS, ADOPTION_CLASS_MIDPOINTS, BOT_FEATURE_COLS,
    DONOR_ASK_GRID, DONOR_CHANNELS, FLAGS, FLAG_LABELS,
    build_adoption_features, build_bot_features, build_donor_features,
    parse_bool_flag, sanitize_text,
)

warnings.filterwarnings("ignore", message=".*encountered in matmul.*")

STORE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_store")

IMPACT_TIERS = {
    10: "2 days of meals",
    25: "1 week of food",
    50: "Vaccination set",
    100: "Sterilisation + vet check",
}

DEFAULT_ADOPTION = {
    "Type": 1, "Breed1": 307, "Breed2": 0, "Gender": 1,
    "Color1": 1, "Color2": 0, "Color3": 0, "MaturitySize": 2,
    "FurLength": 2, "Vaccinated": 3, "Dewormed": 3, "Sterilized": 3,
    "Health": 1, "Quantity": 1, "Fee": 0, "State": 41326,
    "VideoAmt": 0, "PhotoAmt": 3, "Age": 6, "Description": "",
}


def _load_json(name: str) -> Dict[str, Any]:
    with open(os.path.join(STORE, name), "r", encoding="utf-8") as f:
        return json.load(f)


class Engine:
    def __init__(self, store_dir: str = STORE):
        self.store_dir = store_dir
        self.metrics = _load_json("metrics.json")
        self.paw_meta = _load_json("pawpularity_meta.json")
        self.adopt_meta = _load_json("adoption_meta.json")
        self.donor_meta = _load_json("donor_meta.json")
        self.bot_meta = _load_json("bot_meta.json")
        self.paw_model = joblib.load(os.path.join(store_dir, "pawpularity_ridge.joblib"))["pipeline"]
        self.adopt_model = joblib.load(os.path.join(store_dir, "adoption_hgb.joblib"))
        self.donor_model = joblib.load(os.path.join(store_dir, "donor_logreg.joblib"))
        self.bot_model = joblib.load(os.path.join(store_dir, "bot_logreg.joblib"))
        self._y_sorted = list(self.paw_meta.get("y_sorted", []))
        self._torch = None
        self._vision = None
        self._vision_lock = threading.Lock()

    # ------------------------------------------------------------------ vision
    def _get_vision(self):
        if self._vision is not None:
            return self._vision
        with self._vision_lock:
            if self._vision is not None:
                return self._vision
            import torch
            from torchvision import transforms
            from torchvision.models import efficientnet_b0

            model = efficientnet_b0(weights=None)
            state = torch.load(os.path.join(self.store_dir, "effnetb0_state.pt"),
                               map_location="cpu", weights_only=True)
            model.load_state_dict(state)
            model.eval()
            tf = transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
            self._torch = torch
            self._vision = (model, tf)
            return self._vision

    def decode_image(self, data_url: str) -> Image.Image:
        """Decode a base64 data URL or raw base64 string into an RGB PIL image."""
        if not data_url or not isinstance(data_url, str):
            raise ValueError("missing photo")
        raw = data_url.strip()
        m = re.match(r"^data:image/[a-zA-Z0-9.+-]+;base64,(.*)$", raw, flags=re.S)
        if m:
            raw = m.group(1)
        try:
            blob = base64.b64decode(raw, validate=True)
        except Exception as exc:  # noqa: BLE001
            raise ValueError("invalid base64 image") from exc
        if len(blob) > 3_000_000:
            raise ValueError("photo too large (max 3 MB)")
        img = Image.open(io.BytesIO(blob))
        img = img.convert("RGB")
        if img.width < 32 or img.height < 32:
            raise ValueError("photo too small")
        return img

    def encode_image(self, img: Image.Image) -> np.ndarray:
        self._get_vision()
        torch = self._torch
        model, tf = self._vision
        x = tf(img).unsqueeze(0)
        with torch.no_grad():
            emb = model.avgpool(model.features(x)).flatten(1).numpy()[0]
        return emb.astype(np.float32)

    def _image_quality(self, img: Image.Image) -> Dict[str, float]:
        """Cheap PIL/numpy quality metrics for the photo coach (no extra model)."""
        small = img.resize((224, 224))
        arr = np.asarray(small, dtype=np.float32) / 255.0
        gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        mx = arr.max(axis=2)
        mn = arr.min(axis=2)
        sat = np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
        lap = (4.0 * gray[1:-1, 1:-1] - gray[:-2, 1:-1] - gray[2:, 1:-1]
               - gray[1:-1, :-2] - gray[1:-1, 2:])
        gx = np.abs(gray[:, 1:] - gray[:, :-1]).mean()
        gy = np.abs(gray[1:, :] - gray[:-1, :]).mean()
        h, w = gray.shape
        center = gray[h // 4:3 * h // 4, w // 4:3 * w // 4]
        border = (gray.sum() - center.sum()) / (gray.size - center.size)
        return {
            "brightness": float(gray.mean()),
            "contrast": float(gray.std()),
            "saturation": float(sat.mean()),
            "sharpness": float(lap.var() * 150000.0),
            "center_contrast": float(center.mean() - border),
            "edge_density": float((gx + gy) / 2.0),
        }

    def score_appeal(self, img: Image.Image, flags: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        emb = self.encode_image(img)
        raw = float(self.paw_model.predict(emb.reshape(1, -1))[0])
        score = float(np.clip(raw, 1.0, 100.0))
        percentile = float(bisect.bisect_right(self._y_sorted, score) / max(len(self._y_sorted), 1))
        residual_std = float(self.paw_meta.get("residual_std", 18.3))
        band = [round(max(1.0, score - residual_std), 1), round(min(100.0, score + residual_std), 1)]
        quality = self._image_quality(img)
        tips = self._photo_tips(flags or {}, quality)
        return {
            "available": True,
            "score": round(score, 1),
            "percentile": round(percentile, 3),
            "band": band,
            "typical_error_pts": round(residual_std, 1),
            "quality": {k: round(v, 3) for k, v in quality.items()},
            "photo_tips": tips,
            "model": self.paw_meta.get("model"),
        }

    def _photo_tips(self, flags: Dict[str, Any], quality: Dict[str, float]) -> List[Dict[str, Any]]:
        tips: List[Dict[str, Any]] = []
        flag_stats = self.paw_meta.get("flag_stats", {})
        # Dataset-level associations (descriptive, not causal)
        for f in FLAGS:
            st = flag_stats.get(f)
            if not st or st.get("delta") is None:
                continue
            on = parse_bool_flag(flags.get(f))
            delta = float(st["delta"])
            if on == 0 and delta >= 1.5 and st.get("n1", 0) >= 250:
                tips.append({
                    "kind": "flag", "flag": f, "direction": "add",
                    "text": f"{FLAG_LABELS[f]} was associated with {delta:+.1f} pts in the starter data "
                            f"({st['mean_y1']:.1f} vs {st['mean_y0']:.1f}).",
                    "strength": round(delta, 1),
                })
            elif on == 1 and delta <= -1.5 and st.get("n1", 0) >= 250:
                tips.append({
                    "kind": "flag", "flag": f, "direction": "avoid",
                    "text": f"{FLAG_LABELS[f]} was associated with {delta:+.1f} pts in the starter data; "
                            f"a cleaner shot may help.",
                    "strength": round(delta, 1),
                })
        tips.sort(key=lambda t: abs(t["strength"]), reverse=True)
        tips = tips[:3]

        hstats = self.paw_meta.get("handcrafted_stats", {})
        b = quality.get("brightness", 0.5)
        s = quality.get("sharpness", 0.0)
        c = quality.get("center_contrast", 0.0)
        bright_med = hstats.get("brightness", {}).get("median", 0.45)
        sharp_q25 = hstats.get("sharpness", {}).get("q25", 2.0)
        if b < max(0.32, bright_med - 0.12):
            tips.append({
                "kind": "quality", "direction": "brightness",
                "text": f"Photo is dark (brightness {b:.2f} vs starter median {bright_med:.2f}). "
                        f"Shoot near a window or brighten slightly.",
                "strength": 1.0,
            })
        if s < sharp_q25:
            tips.append({
                "kind": "quality", "direction": "sharpness",
                "text": "Low detail/sharpness — hold steady, tap to focus on the face, and avoid motion blur.",
                "strength": 1.0,
            })
        if c < -0.08:
            tips.append({
                "kind": "quality", "direction": "subject",
                "text": "The pet is darker than the background — get closer or fill more of the frame.",
                "strength": 1.0,
            })
        if not tips:
            tips.append({
                "kind": "quality", "direction": "ok",
                "text": "Photo looks clear and well lit. Try a close-up with both eyes visible for maximum charm.",
                "strength": 0.0,
            })
        return tips[:5]

    # ---------------------------------------------------------------- adoption
    def score_adoption(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        row = self._adoption_row(payload)
        feats = build_adoption_features([row])
        proba = self.adopt_model.predict_proba(feats)[0]
        classes = list(self.adopt_model.classes_)
        probs = {int(c): float(p) for c, p in zip(classes, proba)}
        full = [probs.get(k, 0.0) for k in range(5)]
        long_stay_prob = float(full[3] + full[4])
        expected_days = float(sum(p * m for p, m in zip(full, ADOPTION_CLASS_MIDPOINTS)))
        predicted_speed = int(np.argmax(full))
        if long_stay_prob < 0.35:
            tier = "low"
        elif long_stay_prob < 0.6:
            tier = "medium"
        else:
            tier = "high"
        return {
            "available": True,
            "predicted_speed": predicted_speed,
            "predicted_label": ADOPTION_CLASS_LABELS[predicted_speed],
            "long_stay_prob": round(long_stay_prob, 3),
            "long_stay_tier": tier,
            "expected_wait_days": round(expected_days, 1),
            "probabilities": [
                {"speed": k, "label": ADOPTION_CLASS_LABELS[k], "prob": round(full[k], 4)}
                for k in range(5)
            ],
            "model": self.adopt_meta.get("model"),
            "caveat": "Associational estimate from 2019 PetFinder.my listings; use as a conversation starter, not a verdict.",
        }

    def _adoption_row(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        species = str(payload.get("species", "dog")).lower()
        type_id = 2 if species in ("cat", "2") else 1
        def pick_int(*keys, default):
            for k in keys:
                if k in payload and payload[k] not in (None, ""):
                    try:
                        return int(float(payload[k]))
                    except (TypeError, ValueError):
                        continue
            return default
        return {
            "Type": pick_int("type_id", default=type_id),
            "Breed1": pick_int("breed_id", default=307 if type_id == 1 else 266),
            "Breed2": pick_int("breed2_id", default=0),
            "Gender": pick_int("gender_id", default=1),
            "Color1": pick_int("color_id", default=1),
            "Color2": 0, "Color3": 0,
            "MaturitySize": pick_int("maturity_id", default=2),
            "FurLength": pick_int("fur_id", default=2),
            "Vaccinated": pick_int("vaccinated", default=3),
            "Dewormed": pick_int("dewormed", default=3),
            "Sterilized": pick_int("sterilized", default=3),
            "Health": pick_int("health", default=1),
            "Quantity": pick_int("quantity", default=1),
            "Fee": pick_int("fee_rm", "fee", default=0),
            "State": pick_int("state_id", default=41326),
            "VideoAmt": pick_int("video_count", default=0),
            "PhotoAmt": pick_int("photo_count", default=3),
            "Age": pick_int("age_months", "age", default=6),
            "Description": sanitize_text(payload.get("description") or payload.get("story") or "", 1200),
        }

    # ------------------------------------------------------------------- donor
    def _donor_probs(self, rows: List[Dict[str, Any]]) -> np.ndarray:
        df = build_donor_features(pd.DataFrame(rows))
        return self.donor_model.predict_proba(df)[:, 1]

    def recommend_ask(self, appeal_pct: float = 0.5, urgency: float = 0.5,
                      returning: int = 0, channel: str = "social",
                      match: int = 0) -> Dict[str, Any]:
        appeal_pct = float(np.clip(appeal_pct, 0.0, 1.0))
        urgency = float(np.clip(urgency, 0.0, 1.0))
        channel = channel if channel in DONOR_CHANNELS else "social"
        completion = 0.92
        rows = [{
            "appeal": appeal_pct, "urgency": urgency, "returning": int(returning),
            "match": int(match), "channel": channel, "ask": a,
        } for a in DONOR_ASK_GRID]
        probs = self._donor_probs(rows)
        tiers = []
        for a, p in zip(DONOR_ASK_GRID, probs):
            tiers.append({
                "ask": a,
                "impact": IMPACT_TIERS[a],
                "conversion_prob": round(float(p), 4),
                "expected_rm_per_1000_impressions": round(float(p * a * completion * 1000), 1),
            })
        best = max(tiers, key=lambda t: t["expected_rm_per_1000_impressions"])
        return {
            "recommended_ask": best["ask"],
            "recommended_impact": best["impact"],
            "expected_conversion": best["conversion_prob"],
            "expected_rm_per_1000_impressions": best["expected_rm_per_1000_impressions"],
            "tiers": tiers,
            "context": {
                "appeal_pct": round(appeal_pct, 3), "urgency": round(urgency, 3),
                "returning": int(returning), "channel": channel, "match": int(match),
            },
            "model": "Donor propensity (logistic, synthetic-log calibrated)",
        }

    # --------------------------------------------------------------------- bot
    def assess_risk(self, features: Dict[str, Any]) -> Dict[str, Any]:
        row = build_bot_features(features)
        score = float(self.bot_model.predict_proba(row)[0, 1])
        thresholds = self.bot_meta.get("decision_thresholds", {"review": 0.60, "block": 0.85})
        reasons: List[str] = []
        decision = "allow"
        if features.get("honeypot_filled"):
            decision = "block"
            reasons.append("honeypot_filled")
        if float(features.get("requests_per_min", 0) or 0) > 120:
            decision = "block"
            reasons.append("rate_limit_120_per_min")
        if float(features.get("donations_last_10min", 0) or 0) > 8:
            decision = "block"
            reasons.append("donation_velocity_8_per_10min")
        if float(features.get("amount_rm", 0) or 0) > 500:
            decision = "block"
            reasons.append("single_donation_cap_rm500")
        if features.get("ua_is_bot") and float(features.get("requests_per_min", 0) or 0) > 30:
            decision = "block"
            reasons.append("bot_user_agent_with_traffic")
        if score >= thresholds.get("block", 0.85):
            decision = "block"
            reasons.append("model_score_block")
        elif score >= thresholds.get("review", 0.60):
            if decision == "allow":
                decision = "review"
            reasons.append("model_score_review")
        if features.get("step_up_verified") and decision == "review":
            decision = "allow"
            reasons.append("step_up_passed")
        return {
            "risk_score": round(score, 3),
            "decision": decision,
            "reasons": reasons or ["within_normal_limits"],
            "model": "Bot/abuse risk (logistic, synthetic-log calibrated)",
        }

    def simulate_guard_scenarios(self) -> List[Dict[str, Any]]:
        scenarios = [
            ("Normal donor", {"requests_per_min": 1.5, "donations_last_10min": 0,
                              "session_age_sec": 90, "honeypot_filled": False, "ua_is_bot": False,
                              "dwell_sec": 30, "click_entropy": 0.75, "failed_pay_rate": 0.03,
                              "amount_vs_typical": 1.0, "amount_rm": 25}),
            ("Fast human (10 req/min)", {"requests_per_min": 10, "donations_last_10min": 1,
                                         "session_age_sec": 20, "honeypot_filled": False, "ua_is_bot": False,
                                         "dwell_sec": 8, "click_entropy": 0.6, "failed_pay_rate": 0.05,
                                         "amount_vs_typical": 1.0, "amount_rm": 25}),
            ("Scripted bot", {"requests_per_min": 30, "donations_last_10min": 4,
                              "session_age_sec": 5, "honeypot_filled": False, "ua_is_bot": True,
                              "dwell_sec": 2, "click_entropy": 0.15, "failed_pay_rate": 0.4,
                              "amount_vs_typical": 3.0, "amount_rm": 75}),
            ("Honeypot filled", {"requests_per_min": 2, "donations_last_10min": 0,
                                 "session_age_sec": 60, "honeypot_filled": True, "ua_is_bot": False,
                                 "dwell_sec": 20, "click_entropy": 0.7, "failed_pay_rate": 0.02,
                                 "amount_vs_typical": 1.0, "amount_rm": 25}),
            ("Shared-IP power donor", {"requests_per_min": 8, "donations_last_10min": 2,
                                       "session_age_sec": 60, "honeypot_filled": False, "ua_is_bot": False,
                                       "dwell_sec": 25, "click_entropy": 0.7, "failed_pay_rate": 0.08,
                                       "amount_vs_typical": 1.5, "amount_rm": 50}),
            ("Oversized donation (RM 800)", {"requests_per_min": 2, "donations_last_10min": 0,
                                             "session_age_sec": 60, "honeypot_filled": False, "ua_is_bot": False,
                                             "dwell_sec": 25, "click_entropy": 0.7, "failed_pay_rate": 0.02,
                                             "amount_vs_typical": 25.0, "amount_rm": 800}),
        ]
        out = []
        for name, feats in scenarios:
            res = self.assess_risk(feats)
            out.append({"scenario": name, **res})
        return out

    # -------------------------------------------------------------------- cost
    def _default_expected_rm_per_1000(self) -> float:
        """Expected donor revenue per 1,000 impressions under a realistic mix."""
        try:
            policy = self.donor_meta.get("policy_evaluation", {})
            val = policy.get("expected_rm_per_1000_impressions", {}).get("smart_ask")
            if val:
                return float(val)
        except Exception:
            pass
        rows = []
        for appeal in (0.25, 0.5, 0.75):
            for urgency in (0.4, 0.55):
                for channel, weight in (("social", 0.55), ("direct", 0.30), ("email", 0.15)):
                    for returning in (0, 1):
                        for match in (0, 1):
                            for ask in DONOR_ASK_GRID:
                                rows.append({
                                    "appeal": appeal, "urgency": urgency,
                                    "returning": returning, "match": match,
                                    "channel": channel, "ask": ask,
                                    "_weight": weight * (0.22 if returning else 0.78)
                                    * (0.30 if match else 0.70),
                                })
        df = pd.DataFrame(rows)
        p = self.donor_model.predict_proba(build_donor_features(df))[:, 1]
        exp = p * df["ask"].values * 0.92
        # smart-ask: choose best ask per context group
        df["p"] = p
        df["exp"] = exp
        groups = df.groupby(["appeal", "urgency", "channel", "returning", "match"])
        total = 0.0
        weight_total = 0.0
        for _, g in groups:
            best = g.groupby("ask")["exp"].mean().max()
            w = float(g["_weight"].iloc[0])
            total += best * w
            weight_total += w
        return float(total / weight_total * 1000) if weight_total else 0.0

    def cost_estimate(self, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        p = params or {}
        mau = max(int(float(p.get("mau", 1000))), 1)
        cards_per_user = max(float(p.get("cards_per_user", 2.5)), 0)
        match_ratio = min(max(float(p.get("match_ratio", 0.30)), 0), 1)
        hosting_usd = max(float(p.get("hosting_usd", 6.0)), 0)
        inference_buffer_usd = max(float(p.get("inference_buffer_usd", 0.25)), 0)
        llm_usd = max(float(p.get("llm_usd", 0.0)), 0)
        fx = max(float(p.get("fx_usd_myr", 4.5)), 0.1)
        exp_per_1000 = float(p.get("expected_rm_per_1000_impressions") or self._default_expected_rm_per_1000())
        impressions = mau * cards_per_user
        donor_gifts_rm = impressions / 1000.0 * exp_per_1000
        match_funds_rm = donor_gifts_rm * match_ratio
        total_funds_rm = donor_gifts_rm + match_funds_rm
        cost_usd = hosting_usd + inference_buffer_usd + llm_usd
        cost_rm = cost_usd * fx
        # Payment processing is pass-through on donor gifts (2.9% + RM1 per gift)
        avg_gift = float(p.get("avg_gift_rm", 35.0))
        est_donations = donor_gifts_rm / avg_gift if avg_gift > 0 else 0
        payment_fees_rm = max(est_donations, 0) * (avg_gift * 0.029 + 1.0)
        return {
            "inputs": {
                "mau": mau, "cards_per_user": cards_per_user, "match_ratio": match_ratio,
                "hosting_usd": hosting_usd, "inference_buffer_usd": inference_buffer_usd,
                "llm_usd": llm_usd, "fx_usd_myr": fx,
                "expected_rm_per_1000_impressions": round(exp_per_1000, 1),
                "avg_gift_rm": avg_gift,
            },
            "cost": {
                "hosting_usd": round(hosting_usd, 2),
                "inference_buffer_usd": round(inference_buffer_usd, 2),
                "llm_usd": round(llm_usd, 2),
                "total_usd_per_month": round(cost_usd, 2),
                "total_rm_per_month": round(cost_rm, 2),
                "per_active_user_usd": round(cost_usd / mau, 5),
                "per_1000_active_users_usd": round(cost_usd / mau * 1000, 2),
            },
            "funds": {
                "impressions": round(impressions, 0),
                "donor_gifts_rm": round(donor_gifts_rm, 1),
                "sponsor_match_rm": round(match_funds_rm, 1),
                "total_funds_rm": round(total_funds_rm, 1),
                "total_funds_usd": round(total_funds_rm / fx, 1),
                "estimated_donations": round(est_donations, 1),
                "payment_fees_passthrough_rm": round(payment_fees_rm, 1),
            },
            "ratios": {
                "cost_as_pct_of_funds": round((cost_rm / total_funds_rm * 100) if total_funds_rm > 0 else 0, 2),
                "funds_per_usd_of_cost": round((total_funds_rm / fx) / cost_usd, 1) if cost_usd > 0 else 0,
            },
            "assumptions": [
                "Hosting = US$5/mo small VPS + US$1/mo domain amortised; Cloudflare free tier can lower this.",
                "Inference = classical models on CPU; budget US$0.25/mo covers ~1M requests of a few ms each.",
                "LLM cost = US$0 by default: campaign copy uses deterministic templates, no per-request LLM calls.",
                "Expected revenue per 1,000 impressions comes from the donor-propensity model on synthetic logs (~1.3% conversion, RM10-100 gifts); treat as a planning assumption, not a forecast.",
                "Payment processing (2.9% + RM1 per gift) is a pass-through fee deducted from donations, shown separately.",
                "FX assumption: US$1 = RM4.50.",
            ],
            "model_basis": {
                "pawpularity": self.metrics["pawpularity"]["chosen"],
                "adoption": self.metrics["adoption"]["chosen"],
                "donor": self.metrics["donor"]["metrics"],
                "bot": self.metrics["bot"]["metrics"],
            },
        }

    # ------------------------------------------------------------------ helper
    def campaign_priority(self, appeal_pct: float, long_stay_prob: float,
                          goal_rm: float, raised_rm: float, has_match: bool) -> Dict[str, Any]:
        remaining = max(float(goal_rm) - float(raised_rm), 0.0)
        if remaining <= 0:
            return {"expected_rm_per_1000_impressions": 0.0, "suggested_ask": 25,
                    "expected_conversion": 0.0, "remaining_rm": 0.0, "reason": "goal_met"}
        ask = self.recommend_ask(
            appeal_pct=appeal_pct, urgency=long_stay_prob, returning=0,
            channel="social", match=1 if has_match else 0,
        )
        return {
            "expected_rm_per_1000_impressions": ask["expected_rm_per_1000_impressions"],
            "suggested_ask": ask["recommended_ask"],
            "expected_conversion": ask["expected_conversion"],
            "remaining_rm": round(remaining, 1),
            "reason": "goal_open",
        }


def generate_story(payload: Dict[str, Any], appeal: Optional[Dict[str, Any]] = None) -> str:
    """Deterministic, zero-cost campaign story (no LLM call)."""
    name = sanitize_text(payload.get("name") or "This rescue", 40)
    species = "cat" if str(payload.get("species", "dog")).lower() == "cat" else "dog"
    breed = sanitize_text(payload.get("breed") or ("mixed-breed " + species), 60)
    age = payload.get("age_months", 6)
    try:
        age_n = int(float(age))
    except (TypeError, ValueError):
        age_n = 6
    age_txt = f"{age_n} month{'s' if age_n != 1 else ''}" if age_n < 24 else f"{age_n // 12} year{'s' if age_n // 12 != 1 else ''}"
    shelter = sanitize_text(payload.get("shelter_name") or "our rescue", 80)
    desc = sanitize_text(payload.get("description") or "", 400)
    goal = payload.get("goal_rm", 400)
    try:
        goal_n = int(float(goal))
    except (TypeError, ValueError):
        goal_n = 400
    wait_line = ""
    if appeal and appeal.get("available"):
        pct = int(round(appeal.get("percentile", 0.5) * 100))
        wait_line = f" {name} scores {appeal['score']:.0f}/100 on our photo-appeal model (top {max(100 - pct, 1)}% of 9,912 starter pets)."
    base = f"{name} is a {age_txt} {breed} in the care of {shelter}."
    if desc:
        base += " " + desc.rstrip(".") + "."
    else:
        base += f" Every day of care costs food, litter or vet checks, and {name} needs a little help while waiting for a forever home."
    return (base + wait_line +
            f" Your gift goes straight to {name}'s care; our sponsor match doubles the first part of the goal until RM{goal_n} is reached.")


def impact_for_amount(amount: float) -> str:
    if amount <= 10:
        return "2 days of meals"
    if amount <= 25:
        return "1 week of food"
    if amount <= 50:
        return "Vaccination set"
    return "Sterilisation + vet check"
