"""Seed the SQLite demo database with 6 synthetic profiles + mock sponsors."""
from __future__ import annotations

import json
import os
import sys

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from db import DB_PATH, connect, init_db, now_iso  # noqa: E402
from engine import Engine  # noqa: E402
from features import FLAGS  # noqa: E402
from service import (  # noqa: E402
    build_campaign_record, create_donation, insert_campaign, record_event,
)

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")

# Synthetic demo profiles. Photos are from the official PetFinder.my Pawpularity
# starter dataset and are used only inside this competition demo (as permitted by
# the host); names/stories/medical details are invented for demonstration.
DEMO_PETS = [
    {
        "id": "luna", "name": "Luna", "species": "dog", "breed": "Mixed Breed",
        "age_months": 3, "gender_id": 2, "health_id": 1, "vaccinated": 2,
        "sterilized": 2, "fee_rm": 0, "goal_rm": 450,
        "shelter_name": "Kopitiam Paws Rescue", "photo": "photos/luna.jpg",
        "description": "Luna was born in a drain behind a wet market with four siblings. "
                       "She is the first to climb into laps and loves chasing shadows.",
        "photo_flags": {"Eyes": 1, "Face": 1, "Near": 1, "Group": 1, "Occlusion": 1},
    },
    {
        "id": "milo", "name": "Milo", "species": "dog", "breed": "Mixed Breed",
        "age_months": 5, "gender_id": 1, "health_id": 2, "vaccinated": 1,
        "sterilized": 2, "fee_rm": 0, "goal_rm": 620,
        "shelter_name": "Paws of Shah Alam", "photo": "photos/milo.jpg",
        "description": "Milo was rescued from a construction site with a skin infection. "
                       "He is on medicated baths and is already wagging his way through recovery.",
        "photo_flags": {"Eyes": 1, "Face": 1, "Near": 1, "Human": 1, "Group": 1, "Action": 1},
    },
    {
        "id": "coco", "name": "Coco", "species": "dog", "breed": "Mixed Breed",
        "age_months": 4, "gender_id": 2, "health_id": 1, "vaccinated": 1,
        "sterilized": 2, "fee_rm": 0, "goal_rm": 520,
        "shelter_name": "Happy Tails Shelter", "photo": "photos/coco.jpg",
        "description": "Coco sits politely for every visitor and leans into chin scratches. "
                       "She is ready for her first vaccinations and a forever sofa.",
        "photo_flags": {"Eyes": 1, "Face": 1, "Near": 1, "Human": 1, "Accessory": 1, "Subject Focus": 1},
    },
    {
        "id": "oreo", "name": "Oreo", "species": "dog", "breed": "Mixed Breed",
        "age_months": 18, "gender_id": 1, "health_id": 1, "vaccinated": 1,
        "sterilized": 1, "fee_rm": 0, "goal_rm": 360,
        "shelter_name": "Lembah Rescue", "photo": "photos/oreo.jpg",
        "description": "Oreo waited at a factory compound for months before a feeder called us. "
                       "He walks well on a leash and knows 'sit' and 'paw'.",
        "photo_flags": {"Eyes": 1, "Face": 1, "Subject Focus": 1, "Accessory": 1},
    },
    {
        "id": "biscuit", "name": "Biscuit", "species": "dog", "breed": "Mixed Breed",
        "age_months": 4, "gender_id": 1, "health_id": 1, "vaccinated": 2,
        "sterilized": 2, "fee_rm": 0, "goal_rm": 420,
        "shelter_name": "Paws of Shah Alam", "photo": "photos/biscuit.jpg",
        "description": "Biscuit follows his foster mum everywhere and falls asleep in slippers. "
                       "He needs deworming, vaccinations and a patient first family.",
        "photo_flags": {"Eyes": 1, "Face": 1, "Near": 1, "Subject Focus": 1},
    },
    {
        "id": "mochi", "name": "Mochi", "species": "cat", "breed": "Domestic Short Hair",
        "age_months": 24, "gender_id": 2, "health_id": 1, "vaccinated": 1,
        "sterilized": 1, "fee_rm": 0, "goal_rm": 300,
        "shelter_name": "Purrfect Nook", "photo": "photos/mochi.jpg",
        "description": "Mochi was surrendered when her elderly owner moved into care. "
                       "She is a quiet lap cat who loves sunbeams and slow blinks.",
        "photo_flags": {"Eyes": 1, "Face": 1, "Near": 1, "Subject Focus": 1},
    },
]

DEMO_SPONSORS = [
    ("Kopitiam Paws Match Fund", "A neighbourhood kopitiam matching the first RM500 of gifts this month.",
     500.0, "amber"),
    ("Happy Tails Vet Clinic", "Covers vaccinations and health checks for puppies in rescue.",
     300.0, "green"),
    ("Lembah Pet Supplies", "Matches food, litter and flea-treatment gifts for cats and dogs.",
     250.0, "blue"),
]


def seed_if_empty(engine: Engine, path: str = DB_PATH) -> bool:
    init_db(path)
    with connect(path) as conn:
        n = conn.execute("SELECT COUNT(*) AS n FROM campaigns").fetchone()["n"]
        if n > 0:
            return False

        for name, blurb, amount, color in DEMO_SPONSORS:
            conn.execute(
                "INSERT INTO sponsor_pools(sponsor_name, blurb, pool_total_rm, pool_remaining_rm, matched_rm, is_mock, color, created_at) "
                "VALUES (?,?,?,?,0,1,?,?)",
                (name, blurb, amount, amount, color, now_iso()),
            )
        conn.commit()

        for pet in DEMO_PETS:
            payload = dict(pet)
            photo_url = payload.pop("photo")
            img = Image.open(os.path.join(STATIC, photo_url)).convert("RGB")
            rec = build_campaign_record(engine, payload, img=img, photo_url=photo_url, is_demo=True)
            rec["id"] = pet["id"]
            # photo_url was passed in, so no upload copy is made
            insert_campaign(conn, rec)
            # fix photo path if build_campaign_record generated a slug-based copy
            if rec["photo_url"] != photo_url:
                conn.execute("UPDATE campaigns SET photo_url = ? WHERE id = ?", (photo_url, rec["id"]))
        conn.commit()

        # A few clearly-labelled demo donations to show progress + sponsor matching
        demo_donations = [
            ("luna", 25, "Aisyah (demo)", "Get well soon, little one!", "social", "demo-seed-1"),
            ("luna", 50, "Daniel (demo)", "For Luna's food fund.", "direct", "demo-seed-2"),
            ("milo", 25, "Mei Ling (demo)", "Thank you for rescuing him.", "social", "demo-seed-3"),
            ("mochi", 50, "Anonymous (demo)", "From one cat person to another.", "email", "demo-seed-4"),
        ]
        for cid, amount, donor, msg, channel, idem in demo_donations:
            try:
                create_donation(
                    engine, conn, cid,
                    {"amount_rm": amount, "donor_name": donor, "message": msg,
                     "channel": channel, "idempotency_key": idem, "dwell_sec": 40},
                    client_ip="127.0.0.1-seed", extra_context={"requests_per_min": 1.0},
                )
            except Exception as exc:  # pragma: no cover - seed must not crash
                print("seed donation skipped:", exc)
        conn.execute("UPDATE donations SET is_demo = 1 WHERE idempotency_key LIKE 'demo-seed-%'")

        # Demo funnel events so the dashboard has a conversion baseline
        demo_events = {
            "luna": {"impression": 34, "click": 12, "guess": 5, "share": 2},
            "milo": {"impression": 28, "click": 9, "guess": 4, "share": 1},
            "coco": {"impression": 21, "click": 6, "guess": 2, "share": 1},
            "oreo": {"impression": 17, "click": 4, "guess": 1, "share": 0},
            "biscuit": {"impression": 19, "click": 5, "guess": 2, "share": 1},
            "mochi": {"impression": 24, "click": 8, "guess": 3, "share": 1},
        }
        for cid, counts in demo_events.items():
            for etype, count in counts.items():
                for _ in range(count):
                    conn.execute(
                        "INSERT INTO events(type, campaign_id, meta, is_demo, created_at) VALUES (?,?,?,1,?)",
                        (etype, cid, json.dumps({"seeded": True}), now_iso()),
                    )
        conn.commit()
        return True


def reset_and_seed(engine: Engine, path: str = DB_PATH) -> bool:
    if os.path.exists(path):
        for suffix in ("", "-wal", "-shm"):
            try:
                os.remove(path + suffix)
            except FileNotFoundError:
                pass
    uploads = os.path.join(os.path.dirname(path), "uploads")
    if os.path.isdir(uploads):
        for f in os.listdir(uploads):
            try:
                os.remove(os.path.join(uploads, f))
            except OSError:
                pass
    return seed_if_empty(engine, path)


if __name__ == "__main__":
    engine = Engine()
    created = seed_if_empty(engine)
    print("seeded" if created else "already seeded")
