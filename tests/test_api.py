"""API smoke tests for PawPledge (run: python3 -m unittest tests.test_api -v)."""
from __future__ import annotations

import base64
import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))

import server as server_mod  # noqa: E402
import service as service_mod  # noqa: E402
from engine import Engine  # noqa: E402


class ApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.db_path = os.path.join(cls.tmp.name, "test.sqlite3")
        cls.uploads = os.path.join(cls.tmp.name, "uploads")
        os.makedirs(cls.uploads, exist_ok=True)
        cls._orig_upload = service_mod.UPLOAD_DIR
        service_mod.UPLOAD_DIR = cls.uploads
        server_mod.UPLOAD_DIR = cls.uploads
        cls.engine = Engine()
        cls.httpd = server_mod.PawPledgeServer(
            ("127.0.0.1", 0), server_mod.Handler, db_path=cls.db_path,
            engine=cls.engine, seed=True, rate_limits={"default": 400, "donate": 50, "score": 100},
        )
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.port}"
        with open(os.path.join(ROOT, "app", "static", "photos", "biscuit.jpg"), "rb") as f:
            cls.photo_b64 = "data:image/jpeg;base64," + base64.b64encode(f.read()).decode()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        service_mod.UPLOAD_DIR = cls._orig_upload
        cls.tmp.cleanup()

    def request(self, path, method="GET", body=None, headers=None):
        data = json.dumps(body).encode() if body is not None else None
        hdrs = {"Content-Type": "application/json", "User-Agent": "Mozilla/5.0 pawpledge-test"}
        if headers:
            hdrs.update(headers)
        req = urllib.request.Request(self.base + path, data=data, method=method, headers=hdrs)
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return resp.status, json.loads(resp.read().decode())
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode())

    def test_health_and_meta(self):
        st, body = self.request("/api/health")
        self.assertEqual(st, 200)
        self.assertEqual(body["status"], "ok")
        self.assertTrue(body["simulated_payments"])
        st, meta = self.request("/api/meta")
        self.assertEqual(st, 200)
        self.assertEqual(meta["models"]["pawpularity"]["n_train"], 9912)
        self.assertEqual(meta["models"]["adoption"]["n_train"], 14993)
        self.assertTrue(meta["models"]["donor"]["synthetic"])
        self.assertTrue(meta["models"]["bot"]["synthetic"])
        self.assertGreater(meta["models"]["pawpularity"]["chosen"]["rmse"], 10)
        self.assertLess(meta["models"]["pawpularity"]["chosen"]["rmse"], 20.6)
        self.assertGreater(meta["labels"]["states"].get("41326", ""), "")

    def test_seeded_campaigns_and_detail(self):
        st, body = self.request("/api/campaigns?sort=smart")
        self.assertEqual(st, 200)
        self.assertGreaterEqual(body["count"], 6)
        scores = [c["smart_score"] for c in body["campaigns"]]
        self.assertEqual(scores, sorted(scores, reverse=True))
        luna = next(c for c in body["campaigns"] if c["id"] == "luna")
        self.assertIsNotNone(luna["appeal_score"])
        self.assertTrue(0 <= luna["appeal_percentile"] <= 1)
        self.assertTrue(luna["has_match"])
        self.assertGreater(luna["raised_rm"], 0)
        st, detail = self.request("/api/campaigns/luna")
        self.assertEqual(st, 200)
        self.assertGreaterEqual(len(detail["campaign"]["donations"]), 1)
        self.assertEqual(len(detail["campaign"]["wait_probs"]), 5)

    def test_score_with_photo(self):
        st, body = self.request("/api/score", "POST", {
            "name": "Testy", "species": "dog", "age_months": 6, "goal_rm": 400,
            "description": "A sweet test pup.", "photo_flags": {"Eyes": 1, "Face": 1, "Near": 1},
            "photo_base64": self.photo_b64,
        })
        self.assertEqual(st, 200)
        self.assertTrue(body["appeal"]["available"])
        self.assertAlmostEqual(body["appeal"]["score"], 47.7, delta=0.3)
        self.assertTrue(0 <= body["appeal"]["percentile"] <= 1)
        self.assertEqual(len(body["appeal"]["band"]), 2)
        self.assertEqual(len(body["wait"]["probabilities"]), 5)
        self.assertAlmostEqual(sum(p["prob"] for p in body["wait"]["probabilities"]), 1.0, places=2)
        self.assertIn(body["ask"]["recommended_ask"], [10, 25, 50, 100])
        self.assertIn("Testy", body["story"])
        self.assertGreaterEqual(len(body["appeal"]["photo_tips"]), 1)

    def test_score_without_photo_and_invalid_photo(self):
        st, body = self.request("/api/score", "POST", {"name": "NoPhoto", "species": "cat", "goal_rm": 300})
        self.assertEqual(st, 200)
        self.assertFalse(body["appeal"]["available"])
        self.assertEqual(body["wait"]["probabilities"][0]["speed"], 0)
        st, err = self.request("/api/score", "POST", {"name": "Bad", "photo_base64": "not-a-photo"})
        self.assertEqual(st, 400)
        self.assertEqual(err["code"], "invalid_photo")

    def test_create_campaign_and_full_donation_flow(self):
        st, created = self.request("/api/campaigns", "POST", {
            "name": "Integration Pup", "species": "dog", "breed": "Mixed Breed", "age_months": 8,
            "gender_id": 1, "goal_rm": 300, "shelter_name": "Test Shelter",
            "description": "Friendly pup looking for a home.", "photo_flags": {"Eyes": 1, "Face": 1},
            "photo_base64": self.photo_b64,
        })
        self.assertEqual(st, 201)
        camp = created["campaign"]
        cid = camp["id"]
        self.assertTrue(camp["photo_url"].startswith("/uploads/"))
        self.assertGreater(camp["goal_rm"], 0)

        st, g = self.request(f"/api/campaigns/{cid}/guess", "POST", {"guess_speed": 2})
        self.assertEqual(st, 200)
        self.assertEqual(len(g["probabilities"]), 5)
        self.assertIn("ask", g)

        st, ask = self.request(f"/api/campaigns/{cid}/ask?returning=1&channel=email")
        self.assertEqual(st, 200)
        self.assertTrue(ask["ask"]["context"]["returning"] == 1)
        self.assertEqual(ask["ask"]["context"]["channel"], "email")

        idem = "integration-test-idem-1"
        st, receipt = self.request(f"/api/campaigns/{cid}/donate", "POST", {
            "amount_rm": 25, "donor_name": "Tester", "message": "Go pup!",
            "idempotency_key": idem, "dwell_sec": 30, "channel": "social",
        })
        self.assertEqual(st, 200)
        self.assertFalse(receipt["duplicate"])
        self.assertEqual(receipt["amount_rm"], 25.0)
        self.assertAlmostEqual(receipt["processing_fee_rm"], 1.73, places=2)
        self.assertEqual(receipt["match_applied_rm"], 25.0)
        self.assertAlmostEqual(receipt["net_to_shelter_rm"], 48.27, places=2)
        self.assertEqual(receipt["total_to_campaign_rm"], 50.0)
        self.assertTrue(receipt["simulated"])
        self.assertIn("Simulated demo payment", receipt["notice"])

        # Idempotent replay returns the same receipt without double-counting
        st, replay = self.request(f"/api/campaigns/{cid}/donate", "POST", {
            "amount_rm": 25, "donor_name": "Tester", "idempotency_key": idem,
        })
        self.assertEqual(st, 200)
        self.assertTrue(replay["duplicate"])
        self.assertEqual(replay["receipt"]["donation_id"], receipt["donation_id"])

        st, after = self.request(f"/api/campaigns/{cid}")
        self.assertEqual(st, 200)
        self.assertEqual(after["campaign"]["raised_rm"], 50.0)
        self.assertEqual(after["campaign"]["donor_gifts_rm"], 25.0)
        self.assertEqual(after["campaign"]["match_rm"], 25.0)

    def test_validation_and_guard_blocks(self):
        st, err = self.request("/api/campaigns", "POST", {"goal_rm": 400})
        self.assertEqual(st, 400)
        st, err = self.request("/api/campaigns", "POST", {"name": "Bad Goal", "goal_rm": 10})
        self.assertEqual(st, 400)

        st, err = self.request("/api/campaigns/luna/donate", "POST", {"amount_rm": 25, "honeypot_filled": True})
        self.assertEqual(st, 403)
        self.assertEqual(err["code"], "blocked")
        self.assertIn("honeypot_filled", err["risk"]["reasons"])

        st, err = self.request("/api/campaigns/luna/donate", "POST", {"amount_rm": 800})
        self.assertEqual(st, 400)
        st, err = self.request("/api/campaigns/luna/donate", "POST", {"amount_rm": 1})
        self.assertEqual(st, 400)
        st, err = self.request("/api/campaigns/does-not-exist/donate", "POST", {"amount_rm": 25})
        self.assertEqual(st, 400)

        st, err = self.request("/api/campaigns/nope")
        self.assertEqual(st, 404)

    def test_sponsor_pool_cost_and_guard(self):
        st, sp = self.request("/api/sponsors")
        self.assertEqual(st, 200)
        self.assertTrue(sp["summary"]["mock_sponsors"])
        self.assertGreaterEqual(len(sp["pools"]), 3)
        st, sp2 = self.request("/api/sponsors/pools", "POST", {
            "sponsor_name": "Unit Test Mock Vet", "pool_total_rm": 200, "blurb": "Test pool", "color": "rose",
        })
        self.assertEqual(st, 201)
        self.assertEqual(sp2["summary"]["total_pool_rm"], sp["summary"]["total_pool_rm"] + 200)

        st, cost = self.request("/api/cost/estimate", "POST", {"mau": 1000, "cards_per_user": 2.5, "match_ratio": 0.3})
        self.assertEqual(st, 200)
        self.assertGreater(cost["funds"]["total_funds_rm"], 0)
        self.assertGreater(cost["cost"]["per_1000_active_users_usd"], 0)
        self.assertLess(cost["ratios"]["cost_as_pct_of_funds"], 10)

        st, guard = self.request("/api/guard/simulate")
        self.assertEqual(st, 200)
        decisions = {s["scenario"]: s["decision"] for s in guard["scenarios"]}
        self.assertEqual(decisions["Normal donor"], "allow")
        self.assertEqual(decisions["Scripted bot"], "block")
        self.assertEqual(decisions["Honeypot filled"], "block")
        self.assertEqual(decisions["Oversized donation (RM 800)"], "block")

    def test_dashboard_events_and_static(self):
        st, _ = self.request("/api/events", "POST", {"type": "share", "campaign_id": "luna", "meta": {}})
        self.assertEqual(st, 200)
        st, err = self.request("/api/events", "POST", {"type": "bogus"})
        self.assertEqual(st, 400)
        st, dash = self.request("/api/dashboard")
        self.assertEqual(st, 200)
        self.assertGreater(dash["funds"]["total_raised_rm"], 0)
        self.assertTrue(dash["simulated"])
        with urllib.request.urlopen(self.base + "/", timeout=20) as resp:
            html = resp.read().decode()
            self.assertIn("PawPledge", html)
        with urllib.request.urlopen(self.base + "/photos/luna.jpg", timeout=20) as resp:
            self.assertEqual(resp.status, 200)


class RateLimitTest(unittest.TestCase):
    def test_donate_rate_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "r.sqlite3")
            orig = service_mod.UPLOAD_DIR
            service_mod.UPLOAD_DIR = os.path.join(tmp, "uploads")
            os.makedirs(service_mod.UPLOAD_DIR, exist_ok=True)
            engine = Engine()
            httpd = server_mod.PawPledgeServer(
                ("127.0.0.1", 0), server_mod.Handler, db_path=db, engine=engine, seed=True,
                rate_limits={"default": 10, "donate": 1, "score": 10},
            )
            port = httpd.server_address[1]
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            try:
                def call(body):
                    req = urllib.request.Request(
                        f"http://127.0.0.1:{port}/api/campaigns/luna/donate",
                        data=json.dumps(body).encode(), method="POST",
                        headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0 test"},
                    )
                    try:
                        with urllib.request.urlopen(req, timeout=30) as r:
                            return r.status, json.loads(r.read())
                    except urllib.error.HTTPError as e:
                        return e.code, json.loads(e.read())
                st1, _ = call({"amount_rm": 10, "idempotency_key": "rl-1"})
                st2, body2 = call({"amount_rm": 10, "idempotency_key": "rl-2"})
                self.assertEqual(st1, 200)
                self.assertEqual(st2, 429)
                self.assertEqual(body2["code"], "rate_limited")
            finally:
                httpd.shutdown()
                httpd.server_close()
                service_mod.UPLOAD_DIR = orig


if __name__ == "__main__":
    unittest.main()
