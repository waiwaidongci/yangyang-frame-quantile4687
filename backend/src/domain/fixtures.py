"""Create a reproducible shot ledger with nonlinear work and asymmetric delays."""

from random import Random

from .settings import COLUMNS


def demo_rows() -> list[dict]:
    rng = Random(20261125)
    rows = []
    for split, prefix, scenes, shots in (("train", "H", 18, 14), ("holdout", "V", 5, 14), ("pending", "P", 2, 6)):
        for scene_index in range(1, scenes + 1):
            scene = f"RA-{prefix}{scene_index:02d}"
            scene_shift = rng.uniform(-3, 3)
            for number in range(1, shots + 1):
                frames = rng.randint(20, 195)
                occlusion = rng.randint(3, 86)
                overlap = rng.randint(0, 4)
                marks = rng.randint(1, 7)
                due = actual = None
                if split == "pending":
                    due = (60, 95, 130, 170, 210, 260)[(number + scene_index - 2) % 6]
                else:
                    delay = rng.expovariate(1 / (2 + occlusion / 16))
                    intersection = 0.0028 * frames * occlusion if occlusion >= 40 else 0
                    total = 8 + 0.29 * frames + 2 * marks + 3 * overlap**2 + intersection + scene_shift + delay
                    actual = round(total, 2)
                values = (f"{scene}-{number:02d}", scene, split, frames, occlusion, overlap, marks, due, actual)
                rows.append(dict(zip(COLUMNS, values)))
    return rows


#: Demo outsourced groups and the pace each works at relative to the in-house group.
DEMO_GROUP_FACTORS = {"外包甲": 1.07, "外包乙": 0.94}


def demo_trials() -> list[dict]:
    """Deterministic trial-shot comparisons for the demo ledger.

    ``外包甲`` works about 7% slower and ``外包乙`` about 6% faster than the
    in-house group; both are directly compared on many shots.  ``外包丙`` only
    compares against ``外包甲``, so it joins the in-house component indirectly.
    ``外包丁`` and ``外包戊`` only ever compare with each other on a shot the
    in-house group never touched, so they never connect and stay out of fitting.
    """
    rng = Random(20261126)
    home_minutes = {row["id"]: row["actual_minutes"] for row in demo_rows() if row["actual_minutes"]}
    chosen = [row["id"] for row in demo_rows() if row["split"] != "pending"][::7][:24]
    trials = []
    for shot in chosen:
        home = round(home_minutes[shot], 2)
        trials.append({"shot_id": shot, "group_id": "内组", "minutes": home,
                       "submitted_at": "2026-11-25T09:00:00"})
        for group in ("外包甲", "外包乙"):
            jitter = 1 + rng.uniform(-0.02, 0.02)
            trials.append({
                "shot_id": shot, "group_id": group,
                "minutes": round(home * DEMO_GROUP_FACTORS[group] * jitter, 2),
                "submitted_at": "2026-11-25T09:30:00",
            })
    bridge = chosen[0]
    trials.append({"shot_id": bridge, "group_id": "外包丙",
                   "minutes": round(home_minutes[bridge] * DEMO_GROUP_FACTORS["外包甲"] * 1.01, 2),
                   "submitted_at": "2026-11-25T10:00:00"})
    # An isolated pair of groups that never touches the in-house ledger.
    trials.append({"shot_id": "TRIAL-X1", "group_id": "外包丁", "minutes": 41.0,
                   "submitted_at": "2026-11-25T10:05:00"})
    trials.append({"shot_id": "TRIAL-X1", "group_id": "外包戊", "minutes": 39.5,
                   "submitted_at": "2026-11-25T10:05:00"})
    # Two people submit for 外包甲 at the same moment with slightly different
    # minutes; both observations are kept and checked together.
    contested = chosen[1]
    trials.append({"shot_id": contested, "group_id": "外包甲",
                   "minutes": round(home_minutes[contested] * 1.05, 2),
                   "submitted_at": "2026-11-25T11:00:00"})
    trials.append({"shot_id": contested, "group_id": "外包甲",
                   "minutes": round(home_minutes[contested] * 1.09, 2),
                   "submitted_at": "2026-11-25T11:00:00"})
    return sorted(trials, key=lambda trial: (trial["shot_id"], trial["group_id"], trial["minutes"]))


def demo_conflicting_trials() -> list[dict]:
    """Trial records that connect to the in-house group but cannot meet 1.1.

    ``外包己`` is compared on two shots at very different paces (1.02 and 1.35),
    so no single multiplier can bring both inside the band and the run must fall
    back to in-house minutes only.
    """
    trials = demo_trials()
    rng = Random(20261127)
    chosen = [row["id"] for row in demo_rows() if row["split"] != "pending"][::11][:6]
    home_minutes = {row["id"]: row["actual_minutes"] for row in demo_rows() if row["actual_minutes"]}
    for number, shot in enumerate(chosen):
        home = home_minutes[shot]
        trials.append({"shot_id": shot, "group_id": "内组", "minutes": round(home, 2),
                       "submitted_at": "2026-11-25T12:00:00"})
        factor = 1.02 if number % 2 == 0 else 1.35
        trials.append({"shot_id": shot, "group_id": "外包己",
                       "minutes": round(home * factor * (1 + rng.uniform(-0.01, 0.01)), 2),
                       "submitted_at": "2026-11-25T12:00:00"})
    return sorted(trials, key=lambda trial: (trial["shot_id"], trial["group_id"], trial["minutes"]))


def demo_grouped_rows() -> list[dict]:
    """Demo ledger with timing groups filled in for two outsourced groups.

    ``外包甲`` rows record ``内组 equivalent / 1.07`` and ``外包乙`` rows record
    ``equivalent / 0.94``, so converting with the demo multipliers recovers the
    in-house minutes.  Rows without a group stay blank and count as in-house.
    """
    rows = []
    for index, row in enumerate(demo_rows()):
        copy = dict(row)
        if copy["split"] != "pending" and index % 5 in (1, 3):
            group = "外包甲" if index % 10 == 1 else "外包乙"
            copy["timing_group"] = group
            if copy["actual_minutes"] is not None:
                copy["actual_minutes"] = round(copy["actual_minutes"] / DEMO_GROUP_FACTORS[group], 2)
        else:
            copy["timing_group"] = ""
        rows.append(copy)
    return rows
