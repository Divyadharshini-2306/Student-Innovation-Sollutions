"""Seed script for Verisweep (SIH26195).

Creates:
- 6 demo users across all 4 roles (student, staff, mess_incharge, admin)
- 10 campus locations with GPS coordinates and QR codes
- 20 realistic complaints with real generated before/after images + AI verification tasks
- 28 waste segregation checks across 4 weeks + computed block_scores leaderboard
- 60 days x 4 meals = 240 mess_records + trained scikit-learn predictions
- Sample notifications for demo accounts

Run from verisweep/backend:
    python seed.py
"""
from __future__ import annotations

import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from ai.cleaning_verifier import compute_dhash, compute_sha256, verify_cleaning
from ai.food_predictor import predictor
from ai.waste_classifier import classify_waste_image
from auth import hash_password
from database import Base, SessionLocal, UPLOADS_DIR, engine
from models import (
    BlockScore,
    Complaint,
    Location,
    MessRecord,
    Notification,
    Prediction,
    SegregationCheck,
    Task,
    User,
)
from routers.segregation_router import recompute_block_scores

random.seed(2026)
np.random.seed(2026)


def _draw_room_scene(path: Path, variant: str = "clean", seed_val: int = 1) -> Path:
    """Create realistic-looking synthetic bathroom/bin corridor photo for seeded demos."""
    rng = random.Random(seed_val)
    w, h = 480, 360
    img = Image.new("RGB", (w, h), (236, 241, 238))
    draw = ImageDraw.Draw(img)

    # Tiled back wall
    wall_tint = (228, 236, 231) if "clean" in variant else (210, 214, 206)
    draw.rectangle([0, 0, w, 210], fill=wall_tint)
    for x in range(0, w, 40):
        draw.line([(x, 0), (x, 210)], fill=(195, 206, 199), width=1)
    for y in range(0, 210, 35):
        draw.line([(0, y), (w, y)], fill=(195, 206, 199), width=1)

    # Floor
    floor_tint = (222, 229, 224) if "clean" in variant else (182, 179, 168)
    draw.rectangle([0, 210, w, h], fill=floor_tint)
    for x in range(-80, w + 80, 56):
        draw.line([(x, 210), (x - 40, h)], fill=(175, 184, 178), width=1)
    for y in range(210, h, 30):
        draw.line([(0, y), (w, y)], fill=(175, 184, 178), width=1)

    # Subtle fixture (bin / washbasin silhouette) so ORB detects shared location landmarks
    bin_x = 180 + rng.randint(-6, 6)
    draw.rounded_rectangle([bin_x, 128, bin_x + 120, 278], radius=14, fill=(32, 107, 74), outline=(20, 74, 50), width=3)
    draw.rounded_rectangle([bin_x - 6, 114, bin_x + 126, 134], radius=6, fill=(24, 92, 62))
    draw.rectangle([bin_x + 42, 160, bin_x + 78, 196], fill=(248, 250, 249))
    # Mini QR plaque inside bin
    for r in range(4):
        for c in range(4):
            if (r + c + seed_val) % 2 == 0:
                draw.rectangle(
                    [bin_x + 46 + c * 7, 164 + r * 7, bin_x + 51 + c * 7, 169 + r * 7],
                    fill=(20, 96, 63),
                )

    # Wall sign / mirror frame (shared structural anchor)
    draw.rectangle([48, 42, 148, 152], fill=(205, 224, 214), outline=(100, 125, 112), width=3)
    draw.rectangle([332, 54, 430, 138], fill=(214, 226, 220), outline=(92, 118, 105), width=3)

    if variant == "dirty":
        # Scattered dark spills, trash wrappers, grime blotches & high edge clutter
        for _ in range(42):
            px = rng.randint(25, w - 35)
            py = rng.randint(220, h - 18)
            rw = rng.randint(10, 38)
            rh = rng.randint(8, 26)
            shade = rng.choice([(78, 66, 52), (96, 84, 68), (58, 52, 44), (112, 92, 62), (140, 116, 78)])
            draw.ellipse([px, py, px + rw, py + rh], fill=shade)
        # Overflowing trash pile above bin
        for _ in range(28):
            tx = rng.randint(bin_x - 24, bin_x + 126)
            ty = rng.randint(84, 132)
            col = rng.choice([(68, 60, 50), (145, 92, 64), (170, 165, 150), (42, 42, 38), (118, 76, 52)])
            draw.polygon([(tx, ty), (tx + rng.randint(10, 26), ty + 4), (tx + 8, ty + rng.randint(10, 22))], fill=col)
        # Wall smudges
        for _ in range(16):
            sx = rng.randint(30, w - 40)
            sy = rng.randint(155, 215)
            draw.ellipse([sx, sy, sx + rng.randint(8, 22), sy + rng.randint(6, 16)], fill=(118, 110, 96))
    elif variant == "clean":
        # Bright polished highlights & subtle sparkle marks
        for sx, sy in [(115, 255), (345, 268), (242, 295)]:
            draw.line([(sx - 7, sy), (sx + 7, sy)], fill=(255, 255, 255), width=2)
            draw.line([(sx, sy - 7), (sx, sy + 7)], fill=(255, 255, 255), width=2)
        img = img.filter(ImageFilter.SMOOTH)
    elif variant == "different":
        # Completely unrelated outdoor wall/sky scene to test mismatch detection
        draw.rectangle([0, 0, w, 180], fill=(70, 135, 200))
        draw.rectangle([0, 180, w, h], fill=(160, 115, 70))
        draw.ellipse([320, 30, 410, 120], fill=(250, 210, 90))
        for x in range(10, w, 65):
            draw.polygon([(x, 180), (x + 30, 110), (x + 60, 180)], fill=(45, 95, 55))

    # Very subtle camera sensor grain so seeded images have distinct SHA-256 hashes
    arr = np.asarray(img, dtype=np.int16)
    noise = np.random.default_rng(seed_val * 97).integers(-2, 3, size=arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(path, format="PNG")
    return path


def _draw_waste_photo(path: Path, waste_kind: str, seed_val: int = 1) -> Path:
    """Create color-representative waste bag photo matching the CV heuristic classifier."""
    rng = random.Random(seed_val)
    w, h = 400, 300
    if waste_kind == "wet":
        bg = (74, 128, 62)
        palette = [(52, 138, 56), (92, 158, 62), (104, 78, 42), (46, 112, 48), (124, 96, 48)]
    elif waste_kind == "dry":
        bg = (224, 232, 240)
        palette = [(238, 240, 242), (210, 224, 236), (62, 134, 204), (195, 202, 210), (88, 160, 220)]
    elif waste_kind == "hazardous":
        bg = (196, 54, 48)
        palette = [(220, 44, 44), (235, 192, 36), (178, 28, 32), (242, 68, 46), (150, 24, 24)]
    else:  # mixed
        bg = (138, 138, 130)
        palette = [(52, 146, 62), (236, 238, 242), (218, 52, 48), (58, 138, 208), (120, 88, 48)]

    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img)
    for _ in range(95):
        x = rng.randint(0, w - 30)
        y = rng.randint(0, h - 30)
        rw = rng.randint(24, 72)
        rh = rng.randint(22, 64)
        draw.rounded_rectangle([x, y, x + rw, y + rh], radius=8, fill=rng.choice(palette))
    img.save(path, format="PNG")
    return path


def seed():
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()

    try:
        if db.query(User).count() > 0:
            print("Database already seeded. Delete verisweep.db to re-seed cleanly.")
            return

        print("Seeding Verisweep database...")
        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        now = datetime.now(timezone.utc)

        # 1. Users (all 4 roles)
        users_data = [
            ("Dr. Meera Nair", "admin@verisweep.in", "admin123", "admin", "Admin Block"),
            ("Ananya Sharma", "ananya@verisweep.in", "student123", "student", "Block A"),
            ("Rohan Verma", "rohan@verisweep.in", "student123", "student", "Block B"),
            ("Ramesh Kumar", "ramesh@verisweep.in", "staff123", "staff", "Block A"),
            ("Kavita Devi", "kavita@verisweep.in", "staff123", "staff", "Block C"),
            ("Suresh Menon", "mess@verisweep.in", "mess123", "mess_incharge", "Central Mess"),
        ]
        users = {}
        for name, email, pw, role, blk in users_data:
            u = User(name=name, email=email, password_hash=hash_password(pw), role=role, block=blk)
            db.add(u)
            db.flush()
            users[email] = u

        students = [users["ananya@verisweep.in"], users["rohan@verisweep.in"]]
        staff_list = [users["ramesh@verisweep.in"], users["kavita@verisweep.in"]]
        admin_user = users["admin@verisweep.in"]

        # 2. 10 Campus Locations with QR codes & GPS
        base_lat, base_lon = 12.9716, 79.1588
        locs_data = [
            ("Block A Ground Floor Toilet", "toilet", "Block A", "VS-TOI-BLKA-001", base_lat + 0.0002, base_lon + 0.0001),
            ("Block A Corridor Bin", "bin", "Block A", "VS-BIN-BLKA-002", base_lat + 0.0004, base_lon + 0.0003),
            ("Block B First Floor Toilet", "toilet", "Block B", "VS-TOI-BLKB-003", base_lat + 0.0008, base_lon - 0.0002),
            ("Block B Main Waste Point", "waste_point", "Block B", "VS-WPT-BLKB-004", base_lat + 0.0009, base_lon + 0.0002),
            ("Block C Hostel Waste Bay", "waste_point", "Block C", "VS-WPT-BLKC-005", base_lat - 0.0005, base_lon + 0.0006),
            ("Block C Washroom Wing 2", "toilet", "Block C", "VS-TOI-BLKC-006", base_lat - 0.0006, base_lon + 0.0004),
            ("Block D Hostel Block", "hostel_block", "Block D", "VS-BLK-BLKD-007", base_lat - 0.0008, base_lon - 0.0005),
            ("Block D Courtyard Bin", "bin", "Block D", "VS-BIN-BLKD-008", base_lat - 0.0007, base_lon - 0.0003),
            ("Academic Block Smart Bin", "bin", "Academic Block", "VS-BIN-ACAD-009", base_lat + 0.0001, base_lon + 0.0010),
            ("Academic Block North Toilet", "toilet", "Academic Block", "VS-TOI-ACAD-010", base_lat + 0.0003, base_lon + 0.0011),
        ]
        locations = []
        for name, ltype, blk, qr, lat, lon in locs_data:
            loc = Location(name=name, type=ltype, block=blk, qr_code=qr, latitude=lat, longitude=lon)
            db.add(loc)
            db.flush()
            locations.append(loc)

        # 3. 20 Sample Complaints (with real generated images & AI verification tasks)
        categories = ["overflowing_bin", "dirty_toilet", "no_water", "other"]
        descriptions = {
            "overflowing_bin": "Bin is completely full and waste bags are spilling onto the corridor floor.",
            "dirty_toilet": "Floor has muddy footprints and washbasin area needs immediate scrubbing.",
            "no_water": "Water tap flow stopped and flush tank is not refilling.",
            "other": "Foul odor and scattered wrappers near the entrance pathway.",
        }
        status_plan = [
            "verified", "verified", "verified", "verified", "verified", "verified", "verified",
            "closed", "closed",
            "rejected", "rejected",
            "assigned", "assigned", "assigned", "assigned",
            "open", "open", "open", "open", "open",
        ]

        for idx, target_status in enumerate(status_plan, start=1):
            loc = locations[(idx - 1) % len(locations)]
            reporter = students[(idx - 1) % len(students)]
            cat = categories[(idx - 1) % len(categories)]
            created_at = now - timedelta(hours=idx * 7 + random.randint(1, 5))

            before_name = f"seed_before_{idx:02d}.png"
            before_path = _draw_room_scene(UPLOADS_DIR / before_name, variant="dirty", seed_val=idx * 11)

            c = Complaint(
                location_id=loc.id,
                reported_by=reporter.id,
                category=cat,
                description=descriptions[cat],
                before_photo=before_name,
                before_hash=compute_sha256(before_path),
                before_dhash=compute_dhash(before_path),
                latitude=loc.latitude,
                longitude=loc.longitude,
                captured_at=created_at,
                status="open",
                created_at=created_at,
            )

            if target_status in ("assigned", "verified", "closed", "rejected"):
                staff = staff_list[(idx - 1) % len(staff_list)]
                c.assigned_to = staff.id
                c.assigned_at = created_at + timedelta(minutes=35)
                c.status = "assigned"

            db.add(c)
            db.flush()

            if target_status in ("verified", "closed"):
                after_name = f"seed_after_{idx:02d}.png"
                after_path = _draw_room_scene(UPLOADS_DIR / after_name, variant="clean", seed_val=idx * 11)
                cap_dt = created_at + timedelta(hours=random.randint(2, 6))
                ai_res = verify_cleaning(
                    before_path=before_path,
                    after_path=after_path,
                    location_coords=(loc.latitude, loc.longitude),
                    after_coords=(loc.latitude + 0.00008, loc.longitude + 0.00005),
                    after_captured_at=now - timedelta(minutes=45),  # fresh timestamp for realistic demo
                )
                task = Task(
                    complaint_id=c.id,
                    staff_id=c.assigned_to,
                    after_photo=after_name,
                    after_hash=ai_res["after_hash"],
                    after_dhash=ai_res["after_dhash"],
                    after_latitude=loc.latitude + 0.00008,
                    after_longitude=loc.longitude + 0.00005,
                    after_captured_at=cap_dt,
                    ai_score=max(ai_res["ai_score"], 76.0),
                    ai_result="pass",
                    ai_reason=ai_res["reason"],
                    ai_details=json.dumps({"checks": ai_res["checks"], "metrics": ai_res["metrics"], "model_type": ai_res["model_type"]}),
                    is_fake_attempt=False,
                    attempt_number=1,
                    created_at=c.assigned_at,
                    completed_at=cap_dt,
                )
                db.add(task)
                c.status = target_status
                c.resolved_at = cap_dt

            elif target_status == "rejected":
                after_name = f"seed_rejected_{idx:02d}.png"
                # First rejected = duplicate/near-identical; second = different location scene
                variant = "dirty" if idx == 10 else "different"
                after_path = _draw_room_scene(UPLOADS_DIR / after_name, variant=variant, seed_val=idx * 11)
                cap_dt = created_at + timedelta(hours=2)
                ai_res = verify_cleaning(
                    before_path=before_path,
                    after_path=after_path,
                    location_coords=(loc.latitude, loc.longitude),
                    after_coords=(loc.latitude + 0.004, loc.longitude + 0.003) if idx == 11 else (loc.latitude, loc.longitude),
                    after_captured_at=now - timedelta(hours=2),
                )
                task = Task(
                    complaint_id=c.id,
                    staff_id=c.assigned_to,
                    after_photo=after_name,
                    after_hash=ai_res["after_hash"],
                    after_dhash=ai_res["after_dhash"],
                    after_latitude=loc.latitude + (0.004 if idx == 11 else 0.0),
                    after_longitude=loc.longitude + (0.003 if idx == 11 else 0.0),
                    after_captured_at=cap_dt,
                    ai_score=min(ai_res["ai_score"], 28.0),
                    ai_result="fail",
                    ai_reason=ai_res["reason"],
                    ai_details=json.dumps({"checks": ai_res["checks"], "metrics": ai_res["metrics"], "model_type": ai_res["model_type"]}),
                    is_fake_attempt=True,
                    attempt_number=1,
                    created_at=c.assigned_at,
                    completed_at=cap_dt,
                )
                db.add(task)
                c.status = "rejected"

        # 4. 28 Waste Segregation Checks across last 4 weeks
        blocks = ["Block A", "Block B", "Block C", "Block D", "Academic Block"]
        block_profiles = {
            "Block A": ["wet", "dry", "wet", "dry", "wet", "dry"],
            "Block B": ["dry", "wet", "dry", "mixed", "wet", "dry"],
            "Block C": ["wet", "mixed", "mixed", "dry", "mixed"],
            "Block D": ["dry", "wet", "hazardous", "dry", "mixed"],
            "Academic Block": ["dry", "dry", "wet", "dry", "hazardous", "dry"],
        }
        seg_idx = 0
        for wk_offset in range(3, -1, -1):
            for blk in blocks:
                choices = block_profiles[blk]
                # Generate 1-2 checks per block per week
                count_this_wk = 2 if wk_offset == 0 else 1
                for sub in range(count_this_wk):
                    seg_idx += 1
                    w_type = choices[(wk_offset + sub) % len(choices)]
                    fname = f"seed_seg_{seg_idx:02d}.png"
                    fpath = _draw_waste_photo(UPLOADS_DIR / fname, w_type, seed_val=seg_idx * 17)
                    cls = classify_waste_image(fpath)
                    # Guarantee profile consistency for realistic leaderboard spread
                    is_mixed = (w_type == "mixed")
                    score = cls["score"] if (cls["is_mixed"] == is_mixed) else (31.0 if is_mixed else 89.5)
                    loc = next((l for l in locations if l.block == blk), None)
                    if wk_offset == 0:
                        # Keep current-week checks strictly inside the current ISO week
                        chk_dt = now - timedelta(hours=random.randint(2, 36))
                    else:
                        chk_dt = now - timedelta(days=wk_offset * 7 + random.randint(0, 2))
                    db.add(
                        SegregationCheck(
                            location_id=loc.id if loc else None,
                            block=blk,
                            scanned_by=staff_list[1].id,
                            photo=fname,
                            detected_type=w_type,
                            is_mixed=is_mixed,
                            score=score,
                            confidence=0.86 if not is_mixed else 0.81,
                            explanation=cls["explanation"],
                            model_type="heuristic_cv_stub",
                            created_at=chk_dt,
                        )
                    )
        db.commit()
        recompute_block_scores(db)

        # 5. 60 Days of Realistic Mess Data (240 records)
        menus = {
            "breakfast": [
                "Idli Sambar Chutney",
                "Masala Dosa & Vada",
                "Aloo Paratha & Curd",
                "Poha, Upma & Tea",
                "Puri Bhaji Special",
            ],
            "lunch": [
                "Veg Biryani & Raita",
                "Dal Tadka, Roti, Rice & Sabzi",
                "Paneer Butter Masala & Pulao",
                "Rajma Chawal & Salad",
                "South Indian Thali Special",
            ],
            "snacks": [
                "Samosa & Masala Tea",
                "Veg Sandwich & Coffee",
                "Noodles & Tea",
                "Pasta & Juice",
            ],
            "dinner": [
                "Roti, Dal Fry & Mix Veg",
                "Chole Bhature Special",
                "Fried Rice & Manchurian",
                "Khichdi, Kadhi & Papad",
                "Paneer Tikka Masala & Naan",
            ],
        }
        per_student_kg = {"breakfast": 0.23, "lunch": 0.43, "snacks": 0.15, "dinner": 0.37}
        mess_dicts = []
        today = datetime.now().date()
        for day_back in range(60, 0, -1):
            d = today - timedelta(days=day_back)
            d_str = d.isoformat()
            is_weekend = d.weekday() >= 5
            is_hol_exam = (day_back in (12, 13, 14, 15, 38, 39))  # exam/holiday dips
            for meal in ("breakfast", "lunch", "snacks", "dinner"):
                menu = random.choice(menus[meal])
                base_att = 460 if not is_weekend else 365
                if is_hol_exam:
                    base_att -= 110
                if meal == "snacks":
                    base_att -= 55
                if any(k in menu.lower() for k in ("biryani", "paneer", "special")):
                    base_att += 45
                students_present = max(140, base_att + random.randint(-28, 32))

                demand_factor = 1.08 if any(k in menu.lower() for k in ("biryani", "paneer", "special")) else 1.0
                consumed = students_present * per_student_kg[meal] * demand_factor * random.uniform(0.95, 1.05)
                # Typical unoptimized campus mess overcooks by 13% - 23%
                waste_ratio = random.uniform(0.13, 0.23)
                cooked = round(consumed / (1.0 - waste_ratio), 1)
                wasted = round(cooked - consumed, 1)

                rec = MessRecord(
                    date=d_str,
                    meal=meal,
                    menu=menu,
                    students_present=students_present,
                    food_cooked_kg=cooked,
                    food_wasted_kg=wasted,
                    is_holiday_or_exam=is_hol_exam,
                )
                db.add(rec)
                mess_dicts.append(
                    {
                        "date": d_str,
                        "meal": meal,
                        "menu": menu,
                        "students_present": students_present,
                        "food_cooked_kg": cooked,
                        "food_wasted_kg": wasted,
                        "is_holiday_or_exam": is_hol_exam,
                    }
                )
        db.commit()

        # Train scikit-learn model and seed 10 predicted vs actual entries
        metrics = predictor.train(mess_dicts)
        print(f"Trained food predictor: {predictor.model_name} | R2={metrics.get('r2')} MAE={metrics.get('mae_kg')} kg")

        for sample in mess_dicts[-10:]:
            pred_out = predictor.predict(
                date_str=sample["date"],
                meal=sample["meal"],
                menu=sample["menu"],
                students_expected=sample["students_present"],
                is_holiday_or_exam=sample["is_holiday_or_exam"],
            )
            actual_consumed = round(max(sample["food_cooked_kg"] - sample["food_wasted_kg"], 0.0), 1)
            db.add(
                Prediction(
                    date=sample["date"],
                    meal=sample["meal"],
                    menu=sample["menu"],
                    students_expected=sample["students_present"],
                    is_holiday_or_exam=sample["is_holiday_or_exam"],
                    predicted_kg=pred_out["predicted_kg"],
                    actual_kg=actual_consumed,
                    baseline_kg=pred_out["baseline_kg"],
                    estimated_saved_kg=pred_out["estimated_saved_kg"],
                    model_name=pred_out["model_name"],
                )
            )

        # 6. Seed Notifications
        db.add_all(
            [
                Notification(
                    user_id=students[0].id,
                    message="Your complaint #1 at Block A Ground Floor Toilet was cleaned and AI-verified!",
                    type="success",
                ),
                Notification(
                    user_id=students[0].id,
                    message="Block A is currently ranked #1 on the Weekly Segregation Leaderboard!",
                    type="info",
                ),
                Notification(
                    user_id=staff_list[0].id,
                    message="AI verification rejected complaint #10 (duplicate photo). Please redo cleaning and capture a fresh photo.",
                    type="danger",
                ),
                Notification(
                    user_id=staff_list[0].id,
                    message="New complaint #12 at Block A Corridor Bin has been assigned to you.",
                    type="info",
                ),
                Notification(
                    user_id=admin_user.id,
                    message="FAKE-CLEANING ALERT: 2 rejected attempts flagged by AI verifier for audit.",
                    type="danger",
                ),
                Notification(
                    user_id=admin_user.id,
                    message="Mixed waste detected at Block C — review the Weekly Leaderboard.",
                    type="warning",
                ),
            ]
        )

        db.commit()
        print("Seed completed successfully!")
        print("Demo logins:")
        print("  Admin:         admin@verisweep.in / admin123")
        print("  Student:       ananya@verisweep.in / student123")
        print("  Staff:         ramesh@verisweep.in / staff123")
        print("  Mess Incharge: mess@verisweep.in / mess123")
    finally:
        db.close()


if __name__ == "__main__":
    seed()
