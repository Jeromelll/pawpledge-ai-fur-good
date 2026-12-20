"""Application logic shared by the HTTP server, seed script and tests."""
from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from PIL import Image

from db import DATA_DIR, DB_PATH, connect, log_audit, now_iso, rows_to_dicts
from engine import Engine, IMPACT_TIERS, generate_story, impact_for_amount
from features import FLAGS, parse_bool_flag, sanitize_text

UPLOAD_DIR = os.path.join(DATA_DIR, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)


def _hash_ip(ip: str) -> str:
    return hashlib.sha256((ip or "unknown").encode("utf-8")).hexdigest()[:16]


def _slugify(name: str) -> str:
    base = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "pet"
    return f"{base[:24]}-{secrets.token_hex(2)}"


def save_upload(img: Image.Image, slug: str) -> str:
    """Save a resized JPEG for a newly created campaign; returns relative URL."""
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    img = img.copy()
    img.thumbnail((720, 720))
    fname = f"{slug}.jpg"
    path = os.path.join(UPLOAD_DIR, fname)
    img.save(path, format="JPEG", quality=85, optimize=True)
    return f"/uploads/{fname}"


def _photo_abs_path(photo_url: Optional[str]) -> Optional[str]:
    if not photo_url:
        return None
    if photo_url.startswith("/uploads/"):
        return os.path.join(UPLOAD_DIR, os.path.basename(photo_url))
    if photo_url.startswith("photos/"):
        return os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", photo_url)
    return None


def build_campaign_record(engine: Engine, payload: Dict[str, Any],
                          img: Optional[Image.Image] = None,
                          photo_url: Optional[str] = None,
                          is_demo: bool = False) -> Dict[str, Any]:
    name = sanitize_text(payload.get("name"), 40)
    if not name:
        raise ValueError("name is required")
    species = "cat" if str(payload.get("species", "dog")).lower() == "cat" else "dog"
    try:
        goal = float(payload.get("goal_rm", 400))
    except (TypeError, ValueError):
        raise ValueError("goal_rm must be a number")
    if not (50 <= goal <= 20000):
        raise ValueError("goal_rm must be between 50 and 20,000")
    try:
        age = int(float(payload.get("age_months", 6)))
    except (TypeError, ValueError):
        raise ValueError("age_months must be a number")
    age = max(0, min(age, 300))

    flags_in = payload.get("photo_flags") or {}
    flags = {f: parse_bool_flag(flags_in.get(f)) for f in FLAGS}

    if img is not None:
        appeal = engine.score_appeal(img, flags)
    else:
        appeal = {
            "available": False, "score": None, "percentile": 0.5,
            "band": None, "photo_tips": [],
            "note": "No photo uploaded — appeal score not computed; using population median for ranking.",
        }

    wait = engine.score_adoption(payload)
    appeal_pct = float(appeal.get("percentile", 0.5)) if appeal.get("available") else 0.5
    ask = engine.recommend_ask(
        appeal_pct=appeal_pct, urgency=wait["long_stay_prob"], returning=0,
        channel="social", match=1,
    )

    description = sanitize_text(payload.get("description"), 600)
    story = sanitize_text(payload.get("story"), 900) or generate_story(
        {**payload, "name": name, "species": species, "description": description, "goal_rm": goal},
        appeal,
    )
    slug = payload.get("id") or _slugify(name)
    if photo_url is None and img is not None:
        photo_url = save_upload(img, slug)

    return {
        "id": slug,
        "name": name,
        "species": species,
        "breed": sanitize_text(payload.get("breed") or ("Mixed Breed" if species == "dog" else "Domestic Short Hair"), 60),
        "age_months": age,
        "gender_id": int(float(payload.get("gender_id", 1) or 1)),
        "health_id": int(float(payload.get("health_id", 1) or 1)),
        "vaccinated": int(float(payload.get("vaccinated", 3) or 3)),
        "sterilized": int(float(payload.get("sterilized", 3) or 3)),
        "fee_rm": int(float(payload.get("fee_rm", 0) or 0)),
        "description": description,
        "story": story,
        "goal_rm": round(goal, 2),
        "shelter_name": sanitize_text(payload.get("shelter_name") or "Independent rescuer", 80),
        "photo_url": photo_url,
        "photo_flags": json.dumps(flags),
        "appeal_score": appeal.get("score"),
        "appeal_percentile": appeal_pct,
        "appeal_band": json.dumps(appeal.get("band")),
        "appeal_quality": json.dumps(appeal.get("quality")),
        "photo_tips": json.dumps(appeal.get("photo_tips") or []),
        "wait_speed": wait["predicted_speed"],
        "wait_label": wait["predicted_label"],
        "long_stay_prob": wait["long_stay_prob"],
        "wait_tier": wait["long_stay_tier"],
        "expected_wait_days": wait["expected_wait_days"],
        "wait_probs": json.dumps(wait["probabilities"]),
        "suggested_ask": ask["recommended_ask"],
        "expected_rev_per_1000": ask["expected_rm_per_1000_impressions"],
        "expected_conversion": ask["expected_conversion"],
        "raised_rm": 0.0,
        "donor_gifts_rm": 0.0,
        "match_rm": 0.0,
        "is_demo": 1 if is_demo else 0,
        "created_at": now_iso(),
    }


def insert_campaign(conn: sqlite3.Connection, rec: Dict[str, Any]) -> None:
    cols = list(rec.keys())
    placeholders = ",".join(["?"] * len(cols))
    conn.execute(
        f"INSERT INTO campaigns ({','.join(cols)}) VALUES ({placeholders})",
        [rec[c] for c in cols],
    )


def _active_match_pool(conn: sqlite3.Connection) -> Optional[sqlite3.Row]:
    row = conn.execute(
        "SELECT * FROM sponsor_pools WHERE pool_remaining_rm > 0.009 ORDER BY id ASC LIMIT 1"
    ).fetchone()
    return row


def serialize_campaign(conn: sqlite3.Connection, row: sqlite3.Row, include_donations: bool = False) -> Dict[str, Any]:
    d = dict(row)
    d["appeal_band"] = json.loads(row["appeal_band"]) if row["appeal_band"] else None
    d["appeal_quality"] = json.loads(row["appeal_quality"]) if row["appeal_quality"] else None
    d["photo_tips"] = json.loads(row["photo_tips"] or "[]")
    d["wait_probs"] = json.loads(row["wait_probs"] or "[]")
    d["photo_flags"] = json.loads(row["photo_flags"] or "{}")
    pool = _active_match_pool(conn)
    d["has_match"] = pool is not None and d["raised_rm"] < d["goal_rm"]
    d["match_sponsor"] = pool["sponsor_name"] if pool is not None else None
    d["match_remaining_pool_rm"] = round(pool["pool_remaining_rm"], 2) if pool is not None else 0
    d["goal_met"] = d["raised_rm"] >= d["goal_rm"]
    d["progress_pct"] = round(min(d["raised_rm"] / d["goal_rm"] * 100, 100), 1) if d["goal_rm"] else 0
    d["remaining_rm"] = round(max(d["goal_rm"] - d["raised_rm"], 0), 2)
    d["impact_tiers"] = [
        {"amount": a, "impact": IMPACT_TIERS[a]} for a in (10, 25, 50, 100)
    ]
    d["impact_tiers"].append({"amount": 250, "impact": "Full vet course + 1 month care"})
    count = conn.execute(
        "SELECT COUNT(*) AS n FROM donations WHERE campaign_id = ?", (d["id"],)
    ).fetchone()["n"]
    d["donor_count"] = int(count)
    d["simulated"] = True
    if include_donations:
        don = conn.execute(
            "SELECT id, amount_rm, match_applied_rm, donor_name, message, created_at "
            "FROM donations WHERE campaign_id = ? ORDER BY id DESC LIMIT 12", (d["id"],)
        ).fetchall()
        d["donations"] = rows_to_dicts(don)
    return d


def get_campaign(conn: sqlite3.Connection, campaign_id: str, include_donations: bool = False) -> Optional[Dict[str, Any]]:
    row = conn.execute("SELECT * FROM campaigns WHERE id = ?", (campaign_id,)).fetchone()
    if not row:
        return None
    return serialize_campaign(conn, row, include_donations=include_donations)


def list_campaigns(engine: Engine, conn: sqlite3.Connection, sort: str = "smart") -> List[Dict[str, Any]]:
    rows = conn.execute("SELECT * FROM campaigns ORDER BY created_at ASC").fetchall()
    pool = _active_match_pool(conn)
    out = []
    for row in rows:
        d = serialize_campaign(conn, row)
        if d["goal_met"]:
            d["smart_score"] = 0.0
            d["smart_components"] = {"reason": "goal_met"}
        else:
            prio = engine.campaign_priority(
                appeal_pct=float(d["appeal_percentile"] or 0.5),
                long_stay_prob=float(d["long_stay_prob"] or 0.5),
                goal_rm=float(d["goal_rm"]),
                raised_rm=float(d["raised_rm"]),
                has_match=pool is not None,
            )
            d["smart_score"] = prio["expected_rm_per_1000_impressions"]
            d["smart_components"] = {
                "expected_rev_per_1000_impressions": prio["expected_rm_per_1000_impressions"],
                "suggested_ask": prio["suggested_ask"],
                "expected_conversion": prio["expected_conversion"],
                "appeal_percentile": d["appeal_percentile"],
                "long_stay_prob": d["long_stay_prob"],
                "remaining_rm": prio["remaining_rm"],
            }
            d["suggested_ask"] = prio["suggested_ask"]
            d["expected_rev_per_1000"] = prio["expected_rm_per_1000_impressions"]
            d["expected_conversion"] = prio["expected_conversion"]
        out.append(d)
    if sort == "smart":
        out.sort(key=lambda c: (-c["smart_score"], -c["long_stay_prob"]))
    elif sort == "new":
        out.sort(key=lambda c: c["created_at"], reverse=True)
    elif sort == "urgent":
        out.sort(key=lambda c: -c["long_stay_prob"])
    return out


def _existing_idempotent(conn: sqlite3.Connection, key: Optional[str]) -> Optional[Dict[str, Any]]:
    if not key:
        return None
    row = conn.execute("SELECT * FROM donations WHERE idempotency_key = ?", (key,)).fetchone()
    if not row:
        return None
    camp = conn.execute("SELECT * FROM campaigns WHERE id = ?", (row["campaign_id"],)).fetchone()
    return {
        "duplicate": True,
        "receipt": _receipt_from_row(row, camp),
    }


def _receipt_from_row(row: sqlite3.Row, camp: Optional[sqlite3.Row]) -> Dict[str, Any]:
    d = dict(row)
    return {
        "donation_id": d["id"],
        "campaign_id": d["campaign_id"],
        "amount_rm": round(d["amount_rm"], 2),
        "processing_fee_rm": round(d["fee_rm"], 2),
        "match_applied_rm": round(d["match_applied_rm"], 2),
        "net_to_shelter_rm": round(d["net_rm"], 2),
        "total_to_campaign_rm": round(d["amount_rm"] + d["match_applied_rm"], 2),
        "impact": impact_for_amount(d["amount_rm"]),
        "donor_name": d["donor_name"],
        "simulated": True,
        "created_at": d["created_at"],
        "campaign": {
            "id": camp["id"], "name": camp["name"], "raised_rm": round(camp["raised_rm"], 2),
            "goal_rm": round(camp["goal_rm"], 2), "goal_met": camp["raised_rm"] >= camp["goal_rm"],
        } if camp else None,
        "notice": "Simulated demo payment — no real money moved and no card details stored.",
    }


class GuardBlocked(Exception):
    def __init__(self, decision: str, payload: Dict[str, Any]):
        super().__init__(decision)
        self.decision = decision
        self.payload = payload


def create_donation(engine: Engine, conn: sqlite3.Connection, campaign_id: str,
                    payload: Dict[str, Any], client_ip: str,
                    extra_context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    extra_context = extra_context or {}
    camp = conn.execute("SELECT * FROM campaigns WHERE id = ?", (campaign_id,)).fetchone()
    if not camp:
        raise ValueError("campaign not found")
    if camp["raised_rm"] >= camp["goal_rm"]:
        raise ValueError("this campaign has reached its goal")

    try:
        amount = round(float(payload.get("amount_rm")), 2)
    except (TypeError, ValueError):
        raise ValueError("amount_rm must be a number")
    if amount < 5:
        raise ValueError("minimum simulated donation is RM 5")
    if amount > 500:
        raise ValueError("single donation cap is RM 500 in this demo")

    idem = sanitize_text(payload.get("idempotency_key") or "", 80) or None
    existing = _existing_idempotent(conn, idem)
    if existing:
        return existing

    ip_hash = _hash_ip(client_ip)
    cutoff = (datetime.now(timezone.utc) - timedelta(minutes=10)).isoformat(timespec="seconds")
    recent_don = conn.execute(
        "SELECT COUNT(*) AS n FROM donations WHERE ip_hash = ? AND created_at >= ?",
        (ip_hash, cutoff),
    ).fetchone()["n"]
    features = {
        "requests_per_min": extra_context.get("requests_per_min", 1.5),
        "donations_last_10min": int(recent_don),
        "session_age_sec": payload.get("session_age_sec", 60),
        "honeypot_filled": bool(payload.get("honeypot_filled") or payload.get("website")),
        "ua_is_bot": bool(extra_context.get("ua_is_bot")),
        "dwell_sec": payload.get("dwell_sec", 25),
        "click_entropy": payload.get("click_entropy", 0.7),
        "failed_pay_rate": payload.get("failed_pay_rate", 0.03),
        "amount_vs_typical": amount / 35.0,
        "amount_rm": amount,
        "step_up_verified": bool(payload.get("step_up_verified")),
    }
    risk = engine.assess_risk(features)
    log_audit(conn, "donation_risk_check", {
        "campaign_id": campaign_id, "amount_rm": amount,
        "risk_score": risk["risk_score"], "decision": risk["decision"],
        "reasons": risk["reasons"],
    })
    if risk["decision"] == "block":
        conn.commit()
        raise GuardBlocked("blocked", risk)
    if risk["decision"] == "review" and not payload.get("step_up_verified"):
        conn.commit()
        raise GuardBlocked("verification_required", risk)

    fee = round(min(amount * 0.029 + 1.0, amount), 2)
    remaining_goal = max(float(camp["goal_rm"]) - float(camp["raised_rm"]), 0.0)
    pool = _active_match_pool(conn)
    match_applied = 0.0
    sponsor_name = None
    if pool is not None and remaining_goal > 0:
        match_applied = round(min(float(pool["pool_remaining_rm"]), amount, max(remaining_goal - amount, 0.0)), 2)
        if match_applied > 0:
            sponsor_name = pool["sponsor_name"]
            conn.execute(
                "UPDATE sponsor_pools SET pool_remaining_rm = ROUND(pool_remaining_rm - ?, 2), "
                "matched_rm = ROUND(matched_rm + ?, 2) WHERE id = ?",
                (match_applied, match_applied, pool["id"]),
            )
    net = round(amount - fee + match_applied, 2)
    donor_name = sanitize_text(payload.get("donor_name") or "Anonymous", 40)
    message = sanitize_text(payload.get("message") or "", 160)
    channel = sanitize_text(payload.get("channel") or "social", 20)
    returning = 1 if payload.get("returning") else 0
    cur = conn.execute(
        "INSERT INTO donations(campaign_id, amount_rm, match_applied_rm, fee_rm, net_rm, donor_name, "
        "message, channel, is_returning, risk_score, risk_decision, simulated, is_demo, idempotency_key, "
        "ip_hash, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,1,0,?,?,?)",
        (campaign_id, amount, match_applied, fee, net, donor_name, message, channel, returning,
         risk["risk_score"], risk["decision"], idem, ip_hash, now_iso()),
    )
    donation_id = cur.lastrowid
    conn.execute(
        "UPDATE campaigns SET raised_rm = ROUND(raised_rm + ?, 2), donor_gifts_rm = ROUND(donor_gifts_rm + ?, 2), "
        "match_rm = ROUND(match_rm + ?, 2) WHERE id = ?",
        (amount + match_applied, amount, match_applied, campaign_id),
    )
    conn.execute(
        "INSERT INTO events(type, campaign_id, meta, is_demo, created_at) VALUES (?,?,?,?,?)",
        ("donate", campaign_id, json.dumps({"amount_rm": amount, "matched": match_applied, "simulated": True}),
         0, now_iso()),
    )
    log_audit(conn, "donation_simulated_success", {
        "campaign_id": campaign_id, "donation_id": donation_id, "amount_rm": amount,
        "match_applied_rm": match_applied, "fee_rm": fee, "net_rm": net,
        "risk_score": risk["risk_score"], "sponsor": sponsor_name,
    })
    conn.commit()
    row = conn.execute("SELECT * FROM donations WHERE id = ?", (donation_id,)).fetchone()
    camp2 = conn.execute("SELECT * FROM campaigns WHERE id = ?", (campaign_id,)).fetchone()
    receipt = _receipt_from_row(row, camp2)
    receipt["sponsor_name"] = sponsor_name
    receipt["duplicate"] = False
    return receipt


def record_event(conn: sqlite3.Connection, event_type: str, campaign_id: Optional[str],
                 meta: Optional[Dict[str, Any]] = None) -> None:
    allowed = {"impression", "click", "guess", "share", "checkout_open"}
    if event_type not in allowed:
        raise ValueError("unknown event type")
    conn.execute(
        "INSERT INTO events(type, campaign_id, meta, is_demo, created_at) VALUES (?,?,?,0,?)",
        (event_type, campaign_id, json.dumps(meta or {}, ensure_ascii=False), now_iso()),
    )
    conn.commit()


def get_sponsors(conn: sqlite3.Connection) -> Dict[str, Any]:
    rows = conn.execute("SELECT * FROM sponsor_pools ORDER BY id ASC").fetchall()
    pools = []
    for r in rows:
        d = dict(r)
        d["matched_pct"] = round(d["matched_rm"] / d["pool_total_rm"] * 100, 1) if d["pool_total_rm"] else 0
        d["is_mock"] = True
        pools.append(d)
    total_pool = sum(p["pool_total_rm"] for p in pools)
    total_matched = sum(p["matched_rm"] for p in pools)
    return {
        "pools": pools,
        "summary": {
            "total_pool_rm": round(total_pool, 2),
            "total_matched_rm": round(total_matched, 2),
            "total_remaining_rm": round(total_pool - total_matched, 2),
            "mock_sponsors": True,
        },
        "note": "All sponsors and match pools are invented mock brands for the demo; no real brand logos or money are involved.",
    }


def create_sponsor_pool(conn: sqlite3.Connection, payload: Dict[str, Any]) -> Dict[str, Any]:
    name = sanitize_text(payload.get("sponsor_name"), 60)
    if not name:
        raise ValueError("sponsor_name is required")
    try:
        amount = round(float(payload.get("pool_total_rm")), 2)
    except (TypeError, ValueError):
        raise ValueError("pool_total_rm must be a number")
    if not (50 <= amount <= 20000):
        raise ValueError("pool_total_rm must be between 50 and 20,000")
    blurb = sanitize_text(payload.get("blurb") or "Mock sponsor match pool", 160)
    color = payload.get("color") if payload.get("color") in ("amber", "green", "blue", "rose") else "amber"
    cur = conn.execute(
        "INSERT INTO sponsor_pools(sponsor_name, blurb, pool_total_rm, pool_remaining_rm, matched_rm, is_mock, color, created_at) "
        "VALUES (?,?,?,?,0,1,?,?)",
        (name, blurb, amount, amount, color, now_iso()),
    )
    conn.commit()
    log_audit(conn, "mock_sponsor_pool_created", {"id": cur.lastrowid, "sponsor_name": name, "amount": amount})
    return get_sponsors(conn)


def get_dashboard(engine: Engine, conn: sqlite3.Connection) -> Dict[str, Any]:
    camp_rows = conn.execute("SELECT * FROM campaigns").fetchall()
    campaigns = [serialize_campaign(conn, r) for r in camp_rows]
    total_raised = sum(c["raised_rm"] for c in campaigns)
    donor_gifts = sum(c["donor_gifts_rm"] for c in campaigns)
    matched = sum(c["match_rm"] for c in campaigns)
    don_count = conn.execute("SELECT COUNT(*) AS n FROM donations").fetchone()["n"]
    impressions = conn.execute("SELECT COUNT(*) AS n FROM events WHERE type='impression'").fetchone()["n"]
    clicks = conn.execute("SELECT COUNT(*) AS n FROM events WHERE type='click'").fetchone()["n"]
    guesses = conn.execute("SELECT COUNT(*) AS n FROM events WHERE type='guess'").fetchone()["n"]
    shares = conn.execute("SELECT COUNT(*) AS n FROM events WHERE type='share'").fetchone()["n"]
    avg_gift = donor_gifts / don_count if don_count else 0.0
    conversion = don_count / impressions if impressions else 0.0
    blocked = conn.execute(
        "SELECT COUNT(*) AS n FROM audit_log WHERE kind='donation_risk_check' AND detail LIKE '%\"decision\": \"block\"%'"
    ).fetchone()["n"]
    review = conn.execute(
        "SELECT COUNT(*) AS n FROM audit_log WHERE kind='donation_risk_check' AND detail LIKE '%\"decision\": \"review\"%'"
    ).fetchone()["n"]
    recent_audit = rows_to_dicts(conn.execute(
        "SELECT id, kind, detail, created_at FROM audit_log ORDER BY id DESC LIMIT 12"
    ).fetchall())
    for a in recent_audit:
        try:
            a["detail"] = json.loads(a["detail"] or "{}")
        except Exception:
            pass
    sponsors = get_sponsors(conn)
    return {
        "funds": {
            "total_raised_rm": round(total_raised, 2),
            "donor_gifts_rm": round(donor_gifts, 2),
            "sponsor_match_rm": round(matched, 2),
            "donations": int(don_count),
            "avg_gift_rm": round(avg_gift, 2),
        },
        "funnel": {
            "impressions": int(impressions),
            "clicks": int(clicks),
            "guesses": int(guesses),
            "shares": int(shares),
            "donations": int(don_count),
            "conversion_rate": round(conversion, 4),
        },
        "campaigns": {
            "active": len([c for c in campaigns if not c["goal_met"]]),
            "goal_met": len([c for c in campaigns if c["goal_met"]]),
            "total": len(campaigns),
        },
        "guard": {
            "blocked_attempts": int(blocked),
            "review_attempts": int(review),
            "recent_audit": recent_audit,
        },
        "sponsors": sponsors["summary"],
        "cost": engine.cost_estimate({"mau": 1000}),
        "simulated": True,
        "notice": "Demo ledger: payments are simulated and sponsors are invented mock brands.",
    }
