#!/usr/bin/env python3
"""PawPledge local HTTP server (Python standard library + local models).

Run:
    cd petfinder/app && python3 server.py
    open http://127.0.0.1:8000

Environment:
    PAWPLEDGE_HOST (default 127.0.0.1)
    PAWPLEDGE_PORT (default 8000)
    PAWPLEDGE_DB   (default app/data/pawpledge.sqlite3)
    PAWPLEDGE_ALLOW_RESET=1 to enable POST /api/admin/reset
"""
from __future__ import annotations

import json
import mimetypes
import os
import re
import sys
import threading
import time
import traceback
from collections import defaultdict, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from db import DB_PATH, connect, init_db, now_iso, rows_to_dicts  # noqa: E402
from engine import Engine, IMPACT_TIERS, generate_story  # noqa: E402
from features import FLAG_LABELS, FLAGS, sanitize_text  # noqa: E402
from seed import reset_and_seed, seed_if_empty  # noqa: E402
from service import (  # noqa: E402
    GuardBlocked, build_campaign_record, create_donation, create_sponsor_pool,
    get_campaign, get_dashboard, get_sponsors, insert_campaign, list_campaigns,
    record_event, serialize_campaign,
)

APP_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(APP_DIR, "static")
UPLOAD_DIR = os.path.join(APP_DIR, "data", "uploads")
MAX_BODY = 5 * 1024 * 1024

BOT_UA_RE = re.compile(r"bot|crawl|spider|scrapy|curl/|python-requests|wget|headless|playwright|selenium", re.I)


class RateLimiter:
    def __init__(self, limits=None):
        self.limits = limits or {"default": 240, "donate": 20, "score": 60}
        self.events = defaultdict(deque)
        self.lock = threading.Lock()

    def hit(self, ip: str, bucket: str) -> tuple[bool, int, int]:
        limit = self.limits.get(bucket, self.limits["default"])
        now = time.time()
        with self.lock:
            dq = self.events[(ip, bucket)]
            while dq and now - dq[0] > 60:
                dq.popleft()
            dq.append(now)
            count = len(dq)
            return count <= limit, count, limit

    def count(self, ip: str, bucket: str = "default") -> int:
        now = time.time()
        with self.lock:
            dq = self.events[(ip, bucket)]
            while dq and now - dq[0] > 60:
                dq.popleft()
            return len(dq)


class PawPledgeServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, addr, handler, db_path=DB_PATH, engine=None, seed=True,
                 rate_limits=None, allow_reset=False):
        super().__init__(addr, handler)
        self.db_path = db_path
        self.engine = engine or Engine()
        self.limiter = RateLimiter(rate_limits)
        self.allow_reset = allow_reset
        self.started_at = now_iso()
        if seed:
            seed_if_empty(self.engine, db_path)
        else:
            init_db(db_path)


class Handler(BaseHTTPRequestHandler):
    server_version = "PawPledge/0.1"

    # ------------------------------------------------------------ utilities
    def log_message(self, fmt, *args):
        if os.environ.get("PAWPLEDGE_QUIET"):
            return
        sys.stderr.write("[%s] %s\n" % (self.log_date_time_string(), fmt % args))

    def _client_ip(self) -> str:
        return self.client_address[0] if self.client_address else "unknown"

    def _send(self, status: int, body: bytes, content_type: str, extra=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "same-origin")
        self.send_header("Cache-Control", "no-store" if content_type.startswith("application/json") else "no-cache")
        if extra:
            for k, v in extra.items():
                self.send_header(k, v)
        self.end_headers()
        try:
            self.wfile.write(body)
        except BrokenPipeError:
            pass

    def _json(self, status: int, obj, extra=None):
        body = json.dumps(obj, ensure_ascii=False, default=str).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8", extra)

    def _error(self, status: int, message: str, code: str = "error", extra=None):
        payload = {"error": message, "code": code}
        if extra:
            payload.update(extra)
        self._json(status, payload)

    def _read_json(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BODY:
            raise ValueError("request body too large")
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            data = json.loads(raw.decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            raise ValueError("invalid JSON body") from exc
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        return data

    def _serve_file(self, path: str, base_dir: str):
        try:
            real = os.path.realpath(path)
            base = os.path.realpath(base_dir)
            if not real.startswith(base + os.sep) and real != base:
                self._error(403, "forbidden", "forbidden")
                return
            if not os.path.isfile(real):
                self._error(404, "not found", "not_found")
                return
            with open(real, "rb") as f:
                data = f.read()
            ctype = mimetypes.guess_type(real)[0] or "application/octet-stream"
            if ctype.startswith("text/") or ctype in ("application/javascript", "image/svg+xml"):
                ctype += "; charset=utf-8"
            self._send(200, data, ctype)
        except Exception:
            self._error(404, "not found", "not_found")

    def _guard_rate(self, bucket: str):
        ok, count, limit = self.server.limiter.hit(self._client_ip(), bucket)
        if not ok:
            self._json(429, {
                "error": f"Too many requests ({count}/{limit} per minute). Please slow down.",
                "code": "rate_limited", "retry_after_sec": 30,
            }, extra={"Retry-After": "30"})
            return None
        return count

    # ------------------------------------------------------------------ GET
    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)
        try:
            if path.startswith("/api/"):
                self._handle_api_get(path, query)
                return
            if path == "/" or path == "/index.html":
                self._serve_file(os.path.join(STATIC_DIR, "index.html"), STATIC_DIR)
                return
            if path.startswith("/uploads/"):
                self._serve_file(os.path.join(UPLOAD_DIR, os.path.basename(path)), UPLOAD_DIR)
                return
            # static assets (app.js, styles.css, photos/...)
            rel = path.lstrip("/")
            self._serve_file(os.path.join(STATIC_DIR, rel), STATIC_DIR)
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            self._error(500, f"server error: {exc}", "internal_error")

    def _handle_api_get(self, path: str, query):
        eng: Engine = self.server.engine
        db_path = self.server.db_path
        if path == "/api/health":
            self._json(200, {
                "status": "ok",
                "service": "PawPledge",
                "started_at": self.server.started_at,
                "time": now_iso(),
                "models": ["pawpularity_ridge", "adoption_hgb", "donor_logreg", "bot_logreg"],
                "simulated_payments": True,
                "mock_sponsors": True,
            })
            return
        if path == "/api/meta":
            labels = eng.adopt_meta.get("labels", {})
            self._json(200, {
                "competition": "PetFinder.my - AI Fur Good",
                "product": "PawPledge",
                "simulated_payments": True,
                "mock_sponsors": True,
                "flags": [{"key": f, "label": FLAG_LABELS[f]} for f in FLAGS],
                "impact_tiers": [{"amount": a, "impact": t} for a, t in IMPACT_TIERS.items()],
                "models": {
                    "pawpularity": {
                        "model": eng.paw_meta["model"],
                        "n_train": eng.paw_meta["n_train"],
                        "chosen": eng.paw_meta["chosen_metrics"],
                        "baseline_mean": eng.paw_meta["baseline_mean"],
                        "flags_only": eng.paw_meta["flags_only_ridge"],
                        "caveats": eng.paw_meta.get("caveats", []),
                    },
                    "adoption": {
                        "model": eng.adopt_meta["model"],
                        "n_train": eng.adopt_meta["n_train"],
                        "chosen": eng.adopt_meta["chosen_metrics"],
                        "majority": eng.adopt_meta["majority_baseline"],
                        "logistic": eng.adopt_meta["logistic_regression"],
                        "per_class_recall": eng.adopt_meta["per_class_recall"],
                        "caveats": eng.adopt_meta.get("caveats", []),
                    },
                    "donor": {
                        "model": eng.donor_meta["model"],
                        "synthetic": True,
                        "n_simulated": eng.donor_meta.get("n_simulated"),
                        "metrics": eng.donor_meta["metrics"],
                        "policy": eng.donor_meta["policy_evaluation"],
                        "generator": eng.donor_meta["generator"],
                    },
                    "bot": {
                        "model": eng.bot_meta["model"],
                        "synthetic": True,
                        "n_simulated": eng.bot_meta.get("n_simulated"),
                        "metrics": eng.bot_meta["metrics"],
                        "thresholds": eng.bot_meta["thresholds"],
                        "decision_thresholds": eng.bot_meta["decision_thresholds"],
                        "generator": eng.bot_meta["generator"],
                    },
                },
                "labels": {
                    "breeds": labels.get("breeds", {}),
                    "colors": labels.get("colors", {}),
                    "states": labels.get("states", {}),
                },
                "cost_default": eng.cost_estimate({"mau": 1000}),
                "demo_note": "All payments are simulated; all sponsors are invented mock brands. "
                             "Demo pet profiles are synthetic; demo photos come from the official "
                             "PetFinder.my Pawpularity starter dataset for competition judging only.",
            })
            return
        if path == "/api/campaigns":
            sort = (query.get("sort") or ["smart"])[0]
            with connect(db_path) as conn:
                camps = list_campaigns(eng, conn, sort=sort)
            self._json(200, {"campaigns": camps, "count": len(camps)})
            return
        if path == "/api/queue":
            with connect(db_path) as conn:
                camps = list_campaigns(eng, conn, sort="smart")
            queue = []
            for i, c in enumerate(camps, start=1):
                queue.append({
                    "rank": i, "id": c["id"], "name": c["name"], "species": c["species"],
                    "photo_url": c["photo_url"], "appeal_score": c["appeal_score"],
                    "appeal_percentile": c["appeal_percentile"],
                    "long_stay_prob": c["long_stay_prob"], "wait_label": c["wait_label"],
                    "wait_tier": c["wait_tier"], "goal_rm": c["goal_rm"],
                    "raised_rm": c["raised_rm"], "remaining_rm": c["remaining_rm"],
                    "suggested_ask": c["suggested_ask"],
                    "expected_rev_per_1000": c["expected_rev_per_1000"],
                    "expected_conversion": c["expected_conversion"],
                    "smart_score": c["smart_score"], "smart_components": c["smart_components"],
                    "has_match": c["has_match"], "goal_met": c["goal_met"],
                })
            self._json(200, {"queue": queue, "count": len(queue)})
            return
        if path.startswith("/api/campaigns/") and path.endswith("/ask"):
            parts = path.split("/")
            cid = parts[3] if len(parts) > 3 else ""
            with connect(db_path) as conn:
                camp = get_campaign(conn, cid)
            if not camp:
                self._error(404, "campaign not found", "not_found")
                return
            returning = 1 if (query.get("returning") or ["0"])[0] in ("1", "true") else 0
            channel = (query.get("channel") or ["social"])[0]
            ask = eng.recommend_ask(
                appeal_pct=float(camp["appeal_percentile"] or 0.5),
                urgency=float(camp["long_stay_prob"] or 0.5),
                returning=returning, channel=channel, match=1 if camp["has_match"] else 0,
            )
            self._json(200, {"ask": ask, "campaign_id": cid})
            return
        if path.startswith("/api/campaigns/"):
            cid = path.split("/")[3] if len(path.split("/")) > 3 else ""
            with connect(db_path) as conn:
                camp = get_campaign(conn, cid, include_donations=True)
            if not camp:
                self._error(404, "campaign not found", "not_found")
                return
            self._json(200, {"campaign": camp})
            return
        if path == "/api/sponsors":
            with connect(db_path) as conn:
                self._json(200, get_sponsors(conn))
            return
        if path == "/api/dashboard":
            with connect(db_path) as conn:
                self._json(200, get_dashboard(eng, conn))
            return
        if path == "/api/guard/simulate":
            self._json(200, {"scenarios": eng.simulate_guard_scenarios(),
                             "note": "Scenarios are synthetic; model is calibrated on synthetic logs."})
            return
        if path == "/api/cost":
            self._json(200, eng.cost_estimate({"mau": 1000}))
            return
        self._error(404, "unknown API endpoint", "not_found")

    # ----------------------------------------------------------------- POST
    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path
        ip = self._client_ip()
        try:
            if path == "/api/score":
                if self._guard_rate("score") is None:
                    return
                body = self._read_json()
                eng: Engine = self.server.engine
                img = None
                if body.get("photo_base64"):
                    try:
                        img = eng.decode_image(body["photo_base64"])
                    except ValueError as exc:
                        self._error(400, str(exc), "invalid_photo")
                        return
                flags = body.get("photo_flags") or {}
                if img is not None:
                    appeal = eng.score_appeal(img, flags)
                else:
                    appeal = {
                        "available": False, "score": None, "percentile": 0.5,
                        "band": None, "photo_tips": [],
                        "note": "Upload a photo to compute the Appeal Score.",
                    }
                wait = eng.score_adoption(body)
                appeal_pct = float(appeal.get("percentile", 0.5)) if appeal.get("available") else 0.5
                ask = eng.recommend_ask(appeal_pct=appeal_pct, urgency=wait["long_stay_prob"],
                                        returning=0, channel="social", match=1)
                story = generate_story(body, appeal if appeal.get("available") else None)
                self._json(200, {
                    "appeal": appeal, "wait": wait, "ask": ask, "story": story,
                    "impact_tiers": [{"amount": a, "impact": t} for a, t in IMPACT_TIERS.items()],
                    "simulated": True,
                })
                return
            if path == "/api/campaigns":
                if self._guard_rate("default") is None:
                    return
                body = self._read_json()
                eng = self.server.engine
                img = None
                if body.get("photo_base64"):
                    try:
                        img = eng.decode_image(body["photo_base64"])
                    except ValueError as exc:
                        self._error(400, str(exc), "invalid_photo")
                        return
                try:
                    rec = build_campaign_record(eng, body, img=img, is_demo=False)
                except ValueError as exc:
                    self._error(400, str(exc), "validation_error")
                    return
                with connect(self.server.db_path) as conn:
                    # ensure unique id
                    base_id = rec["id"]
                    n = 1
                    while conn.execute("SELECT 1 FROM campaigns WHERE id = ?", (rec["id"],)).fetchone():
                        n += 1
                        rec["id"] = f"{base_id}-{n}"
                    insert_campaign(conn, rec)
                    conn.commit()
                    camp = get_campaign(conn, rec["id"], include_donations=True)
                self._json(201, {"campaign": camp})
                return
            if path.startswith("/api/campaigns/") and path.endswith("/guess"):
                parts = path.split("/")
                cid = parts[3] if len(parts) > 3 else ""
                body = self._read_json()
                with connect(self.server.db_path) as conn:
                    camp = get_campaign(conn, cid)
                    if not camp:
                        self._error(404, "campaign not found", "not_found")
                        return
                    try:
                        guess = int(float(body.get("guess_speed")))
                    except (TypeError, ValueError):
                        self._error(400, "guess_speed must be an integer 0-4", "validation_error")
                        return
                    if not (0 <= guess <= 4):
                        self._error(400, "guess_speed must be 0-4", "validation_error")
                        return
                    predicted = int(camp["wait_speed"])
                    conn.execute(
                        "INSERT INTO guesses(campaign_id, guess_label, guess_correct, created_at) VALUES (?,?,?,?)",
                        (cid, str(guess), 1 if guess == predicted else 0, now_iso()),
                    )
                    conn.commit()
                with connect(self.server.db_path) as conn:
                    record_event(conn, "guess", cid, {"guess": guess})
                returning = 1 if body.get("returning") else 0
                channel = sanitize_text(body.get("channel") or "social", 20)
                eng = self.server.engine
                ask = eng.recommend_ask(
                    appeal_pct=float(camp["appeal_percentile"] or 0.5),
                    urgency=float(camp["long_stay_prob"] or 0.5),
                    returning=returning, channel=channel, match=1 if camp["has_match"] else 0,
                )
                self._json(200, {
                    "campaign_id": cid,
                    "guess_speed": guess,
                    "predicted_speed": predicted,
                    "predicted_label": camp["wait_label"],
                    "long_stay_prob": camp["long_stay_prob"],
                    "probabilities": camp["wait_probs"],
                    "guess_matched_model": guess == predicted,
                    "message": (
                        "Nice read — you matched the model's most likely bucket."
                        if guess == predicted else
                        "Interesting guess! Here is what the model sees for a pet like this."
                    ),
                    "ask": ask,
                    "note": "Demo pets are synthetic profiles; reveal shows the model prediction, not a real adoption outcome.",
                })
                return
            if path.startswith("/api/campaigns/") and path.endswith("/ask"):
                parts = path.split("/")
                cid = parts[3] if len(parts) > 3 else ""
                body = self._read_json()
                with connect(self.server.db_path) as conn:
                    camp = get_campaign(conn, cid)
                if not camp:
                    self._error(404, "campaign not found", "not_found")
                    return
                eng = self.server.engine
                ask = eng.recommend_ask(
                    appeal_pct=float(camp["appeal_percentile"] or 0.5),
                    urgency=float(camp["long_stay_prob"] or 0.5),
                    returning=1 if body.get("returning") else 0,
                    channel=sanitize_text(body.get("channel") or "social", 20),
                    match=1 if camp["has_match"] else 0,
                )
                self._json(200, {"ask": ask, "campaign_id": cid})
                return
            if path.startswith("/api/campaigns/") and path.endswith("/donate"):
                if self._guard_rate("donate") is None:
                    return
                parts = path.split("/")
                cid = parts[3] if len(parts) > 3 else ""
                body = self._read_json()
                req_per_min = self.server.limiter.count(ip, "default")
                ua = self.headers.get("User-Agent", "")
                extra = {
                    "requests_per_min": max(req_per_min, 1),
                    "ua_is_bot": bool(BOT_UA_RE.search(ua)),
                }
                eng = self.server.engine
                with connect(self.server.db_path) as conn:
                    try:
                        receipt = create_donation(eng, conn, cid, body, ip, extra_context=extra)
                    except GuardBlocked as gb:
                        self._json(403, {
                            "error": "verification_required" if gb.decision == "verification_required" else "blocked",
                            "code": gb.decision,
                            "risk": gb.payload,
                            "message": (
                                "Extra verification required for this request."
                                if gb.decision == "verification_required" else
                                "This request was blocked by the trust & safety guard."
                            ),
                        })
                        return
                    except ValueError as exc:
                        self._error(400, str(exc), "validation_error")
                        return
                self._json(200, receipt)
                return
            if path == "/api/events":
                if self._guard_rate("default") is None:
                    return
                body = self._read_json()
                try:
                    with connect(self.server.db_path) as conn:
                        record_event(conn, str(body.get("type")), body.get("campaign_id"),
                                     body.get("meta") if isinstance(body.get("meta"), dict) else {})
                except ValueError as exc:
                    self._error(400, str(exc), "validation_error")
                    return
                self._json(200, {"ok": True})
                return
            if path == "/api/sponsors/pools":
                if self._guard_rate("default") is None:
                    return
                body = self._read_json()
                try:
                    with connect(self.server.db_path) as conn:
                        data = create_sponsor_pool(conn, body)
                except ValueError as exc:
                    self._error(400, str(exc), "validation_error")
                    return
                self._json(201, data)
                return
            if path == "/api/guard/check":
                body = self._read_json()
                res = self.server.engine.assess_risk(body)
                self._json(200, res)
                return
            if path == "/api/cost/estimate":
                body = self._read_json()
                self._json(200, self.server.engine.cost_estimate(body))
                return
            if path == "/api/admin/reset":
                if not self.server.allow_reset:
                    self._error(403, "reset disabled", "forbidden")
                    return
                created = reset_and_seed(self.server.engine, self.server.db_path)
                self._json(200, {"ok": True, "seeded": created})
                return
            self._error(404, "unknown API endpoint", "not_found")
        except ValueError as exc:
            self._error(400, str(exc), "bad_request")
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            self._error(500, f"server error: {exc}", "internal_error")


def create_server(host="127.0.0.1", port=8000, db_path=DB_PATH, seed=True,
                  rate_limits=None, allow_reset=False):
    return PawPledgeServer((host, port), Handler, db_path=db_path, seed=seed,
                           rate_limits=rate_limits, allow_reset=allow_reset)


def main():
    host = os.environ.get("PAWPLEDGE_HOST", "127.0.0.1")
    port = int(os.environ.get("PAWPLEDGE_PORT", "8000"))
    db_path = os.environ.get("PAWPLEDGE_DB", DB_PATH)
    allow_reset = os.environ.get("PAWPLEDGE_ALLOW_RESET", "0") == "1"
    server = create_server(host, port, db_path=db_path, seed=True,
                           allow_reset=allow_reset)
    print(f"PawPledge running on http://{host}:{port}  (db: {db_path})")
    print("Demo only: payments are simulated, sponsors are mock brands.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping PawPledge.")
        server.server_close()


if __name__ == "__main__":
    main()
