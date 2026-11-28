"""Stdlib regression tests for cross-group timing standards and trial fitting.

Run from the backend directory:

    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=backend python3 backend/tests/test_groups.py
"""

import json

from src.domain.fixtures import (demo_conflicting_trials, demo_grouped_rows, demo_rows,
                                 demo_trials)
from src.domain.groups import (HOME_GROUP, connected_to_home, converted_minutes, fit_multipliers,
                               normalize_trials, trial_graph)
from src.domain.project import analyze
from src.domain.records import normalize_rows

PASSED = []


def check(name, condition):
    assert condition, name
    PASSED.append(name)


def trial(shot, group, minutes, submitted="2026-11-25T09:00:00"):
    return {"shot_id": shot, "group_id": group, "minutes": minutes, "submitted_at": submitted}


def test_baseline_unchanged():
    result = analyze(demo_rows(), {})
    metrics = result["metrics"]
    check("无试擦记录时原指标不变",
          (metrics["P50 留出 Pinball"], metrics["P90 留出 Pinball"]) == (2.95042, 1.996761))
    check("无试擦记录只用内组", result["groups"]["used_groups"] == [HOME_GROUP])
    check("无试擦记录排班不变",
          (metrics["已分配镜头数"], metrics["待顺延镜头数"], metrics["本班已预留分钟"]) == (2, 10, 166))
    group_table = next(t for t in result["tables"] if t["key"] == "group_multipliers")
    check("无试擦记录倍率表含内组一行", group_table["rows"][0]["group_id"] == HOME_GROUP)
    json.dumps(result, ensure_ascii=False, allow_nan=False)


def test_single_pair_multiplier():
    records = [trial("S1", "内组", 100.0), trial("S1", "外包甲", 105.0)]
    calibration = fit_multipliers(records)
    check("单对外包组接上内组", calibration["used_groups"] == ["内组", "外包甲"])
    check("单对倍率约为工时的倒数", abs(calibration["multipliers"]["外包甲"] - 1 / 1.05) < 1e-5)
    check("折算后同镜头相等",
          abs(converted_minutes(105.0, "外包甲", calibration["multipliers"]) - 100.0) < 1e-3)


def test_1_1_band_boundary():
    # A single pair is always satisfiable: one multiplier absorbs the whole gap.
    single = fit_multipliers([trial("S", "内组", 100.0), trial("S", "甲", 180.0)])
    check("单条试擦记录总能由倍率吸收", single["feasible"] and "甲" in single["multipliers"])
    # The band binds when the same pair is observed on shots that disagree.
    near = [trial("S1", "内组", 100.0), trial("S1", "乙", 105.0),
            trial("S2", "内组", 100.0), trial("S2", "乙", 115.0)]
    check("同一组两次相差不超过 1.1 倍可行", fit_multipliers(near)["feasible"])
    far = [trial("S1", "内组", 100.0), trial("S1", "乙", 105.0),
           trial("S2", "内组", 100.0), trial("S2", "乙", 130.0)]
    outside = fit_multipliers(far)
    check("同一组两次折算超出 1.1 倍不可行",
          not outside["feasible"] and outside["used_groups"] == [HOME_GROUP])
    check("不可行时给出原因", outside["reason"].startswith("试擦记录折算后无法同时满足"))


def test_conflicts_and_simultaneous_submissions_kept():
    normal = [trial("S", "内组", 100.0)]
    # Two people, same moment, different minutes for the same group: both kept.
    both = normal + [trial("S", "甲", 104.0, "2026-11-25T09:00:00"),
                     trial("S", "甲", 108.0, "2026-11-25T09:00:00")]
    calibration = fit_multipliers(both)
    check("同时提交的两条都保留", calibration["trial_count"] == 3)
    # The same group can only take one multiplier; 100 vs [104,108] still fits.
    check("同时提交后仍可行", calibration["feasible"] and "甲" in calibration["multipliers"])
    # Conflicting records across two shots for one group that cannot both hold.
    conflict = [trial("S1", "内组", 100.0), trial("S1", "乙", 101.0),
                trial("S2", "内组", 100.0), trial("S2", "乙", 140.0)]
    calibration = fit_multipliers(conflict)
    check("冲突记录照收并导致不可行", not calibration["feasible"])
    check("冲突记录未被丢弃", calibration["trial_count"] == 4)


def test_unlinked_group_excluded():
    records = [trial("S1", "内组", 100.0), trial("S1", "甲", 103.0),
               trial("S2", "乙", 50.0), trial("S2", "丙", 52.0)]
    graph = trial_graph(records)
    check("乙丙自成一团", graph["乙"] == {"丙"} and graph["丙"] == {"乙"})
    check("连通只到接上内组的组", set(connected_to_home(records)) == {"内组", "甲"})
    calibration = fit_multipliers(records, known_groups={"内组", "甲", "乙", "丙"})
    check("接不上的组不参加拟合", calibration["used_groups"] == ["内组", "甲"])
    check("接不上的组记入未用", set(calibration["unused_groups"]) == {"乙", "丙"})


def test_transitive_link():
    records = [trial("S1", "内组", 100.0), trial("S1", "甲", 104.0),
               trial("S1", "乙", 106.0)]
    calibration = fit_multipliers(records)
    check("经同一镜头传递也接上", set(calibration["used_groups"]) == {"内组", "甲", "乙"})


def test_legacy_rows_count_as_home():
    rows = demo_rows()
    normalized = normalize_rows(rows)
    check("旧台账无组别按内组", all(row["group_id"] == HOME_GROUP for row in normalized))
    with_group = [{**row, "timing_group": ""} for row in demo_grouped_rows()]
    normalized = normalize_rows(with_group)
    check("空组别列按内组", all(row["group_id"] == HOME_GROUP for row in normalized))


def test_demo_grouped_ledger_converts_back():
    result = analyze(demo_grouped_rows(), {}, demo_trials())
    groups = result["groups"]
    check("演示分组台账折算回内组", set(groups["used_groups"]) >= {"内组", "外包甲", "外包乙"})
    check("演示未接上的组记入", set(groups["unused_groups"]) == {"外包丁", "外包戊"})
    # Metrics should stay close to the un-grouped baseline: same underlying minutes.
    baseline = analyze(demo_rows(), {})
    check("折算后排班镜头数一致",
          result["metrics"]["已分配镜头数"] == baseline["metrics"]["已分配镜头数"])


def test_infeasible_falls_back_to_home_only():
    result = analyze(demo_grouped_rows(), {}, demo_conflicting_trials())
    check("冲突时只用内组", result["groups"]["used_groups"] == [HOME_GROUP])
    check("冲突时未用组记录", len(result["groups"]["unused_groups"]) >= 1)
    check("冲突时警示说明", any("无法同时满足" in warning for warning in result["warnings"]))


def test_trial_normalization_rejects_bad_rows():
    for bad, name in [
        ([{"shot_id": "", "group_id": "甲", "minutes": 1.0}], "空镜头号拒绝"),
        ([{"shot_id": "S", "group_id": "甲", "minutes": 0}], "零工时拒绝"),
        ([{"shot_id": "S", "group_id": "甲", "minutes": 2000}], "超出上限拒绝"),
    ]:
        try:
            normalize_trials(bad)
        except ValueError:
            check(name, True)
        else:
            raise AssertionError(name)


if __name__ == "__main__":
    for test in (
        test_baseline_unchanged,
        test_single_pair_multiplier,
        test_1_1_band_boundary,
        test_conflicts_and_simultaneous_submissions_kept,
        test_unlinked_group_excluded,
        test_transitive_link,
        test_legacy_rows_count_as_home,
        test_demo_grouped_ledger_converts_back,
        test_infeasible_falls_back_to_home_only,
        test_trial_normalization_rejects_bad_rows,
    ):
        test()
    print(f"{len(PASSED)} checks passed")
