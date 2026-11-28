"""Application entry points for the shot ledger and the background worker."""

from .boosting import QUANTILES, fit_quantile, predict_shot, shot_features
from .evaluation import holdout_comparison
from .fixtures import demo_grouped_rows, demo_rows, demo_trials
from .groups import fit_multipliers, trial_revision
from .records import normalize_rows
from .reports import (group_multipliers, holdout_shots, model_profile, pinball_table,
                      scene_manifest, shift_queue)
from .settings import SPEC, parse_settings

__all__ = ["SPEC", "demo_rows", "demo_grouped_rows", "demo_trials", "normalize_rows", "analyze"]


def analyze(rows: list[dict], settings: dict, trials: list[dict] | None = None,
            trial_records: list[dict] | None = None) -> dict:
    """Fit P50/P90 on in-house-equivalent minutes and build the handoff sheet.

    Trial records are frozen before fitting: only the records submitted with the
    queued request take part, later arrivals wait for a later run.  Every
    recorded duration is converted with its group's multiplier; when the trial
    records cannot support a joint multiplier set, the outsourced groups are
    dropped and only in-house minutes are fitted.
    """
    if trials is None:
        trials = trial_records
    options = parse_settings(settings)
    records = sorted(normalize_rows(rows), key=lambda row: (row["scene_id"], row["id"]))
    train = [row for row in records if row["split"] == "train"]
    holdout = [row for row in records if row["split"] == "holdout"]
    pending = [row for row in records if row["split"] == "pending"]

    calibration = fit_multipliers(trials or [], known_groups={
        row["group_id"] for row in records})
    multipliers = calibration["multipliers"]

    def equivalent(row: dict) -> dict:
        converted = round(row["actual_minutes"] * multipliers.get(row["group_id"], 1.0), 6) \
            if row["actual_minutes"] is not None else None
        return {**row, "equivalent_minutes": converted}

    fitted = [equivalent(row) for row in train if row["group_id"] in multipliers]
    unscored_holdout = [row for row in holdout if row["group_id"] not in multipliers]
    features = [shot_features(row) for row in fitted]
    actual = [row["equivalent_minutes"] for row in fitted]
    p50, p90 = (fit_quantile(features, actual, quantile, options) for quantile in QUANTILES)
    models = (p50, p90)
    baselines = {50: p50.constant, 90: p90.constant}
    scored = [predict_shot(equivalent(row), models) for row in holdout if row["group_id"] in multipliers]
    queue_shots = [predict_shot(equivalent(row), models) for row in pending]
    comparison = holdout_comparison(scored, baselines)
    queue, scheduled, reserved = shift_queue(queue_shots, options["shift_minutes"])

    crossings = sum(row["crossing_adjusted"] for row in scored + queue_shots)
    warnings = []
    if crossings:
        warnings.append(f"{crossings} 个镜头出现分位交叉，已保留 P50 并将 P90 提至同值。")
    if len(scored) < 20:
        warnings.append("留出镜头少于 20 个，覆盖率容易受个别镜头影响。")
    if calibration["unused_groups"]:
        names = "、".join(calibration["unused_groups"])
        prefix = calibration["reason"] or "部分组别未参加折算。"
        warnings.append(f"{prefix}未参加折算的组别：{names}。")
    if unscored_holdout:
        warnings.append(f"{len(unscored_holdout)} 个留出镜头所属组别未参加折算，未计入评分。")
    if len(fitted) < 2 * options["min_leaf"]:
        warnings.append("历史镜头不足以分裂回归树，本次模型输出历史常量分位。")
    if not pending:
        warnings.append("本次台账没有待排镜头，交接工时单为空。")
    overall = comparison[0]
    train_scenes = len({row["scene_id"] for row in fitted})
    deferred = len(pending) - scheduled
    used = "、".join(calibration["used_groups"])
    unused = "、".join(calibration["unused_groups"]) or "无"
    return {
        "summary": (
            f"用 {train_scenes} 个历史场次的 {len(fitted)} 个已折算镜头训练 P50 和 P90。"
            f"按 {calibration['trial_count']} 条试擦记录折算，参与组别 {used}，未参与 {unused}。"
            f"在 {len(comparison) - 1} 个独立留出场次的 {len(scored)} 个镜头上对照常量分位。"
            f"本班可排 {scheduled} 个镜头，共预留 {reserved} 分钟，{deferred} 个需顺延复核。"
        ),
        "metrics": {
            "P50 留出 Pinball": overall["p50_pinball"],
            "P90 留出 Pinball": overall["p90_pinball"],
            "P50 常量 Pinball": overall["p50_baseline_pinball"],
            "P90 常量 Pinball": overall["p90_baseline_pinball"],
            "P50 留出覆盖率": overall["p50_coverage"],
            "P90 留出覆盖率": overall["p90_coverage"],
            "已分配镜头数": scheduled,
            "待顺延镜头数": deferred,
            "本班已预留分钟": reserved,
            "参与折算组数": len(calibration["used_groups"]),
            "未参与折算组数": len(calibration["unused_groups"]),
        },
        "tables": [queue, pinball_table(comparison), holdout_shots(scored), scene_manifest(records),
                   group_multipliers(calibration), model_profile(options, baselines)],
        "warnings": warnings,
        "groups": {
            "home_group": calibration["home_group"],
            "multipliers": calibration["multipliers"],
            "used_groups": calibration["used_groups"],
            "unused_groups": calibration["unused_groups"],
            "feasible": calibration["feasible"],
            "reason": calibration["reason"],
            "trial_revision": trial_revision(trials or []),
            "trial_count": calibration["trial_count"],
        },
    }
