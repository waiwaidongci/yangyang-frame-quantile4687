"""Cross-group timing standards and trial-shot calibration.

The studio records cleaning minutes under different timing standards: the
in-house group (``内组``) is the reference, and every other (outsourced) group may
work at a different pace.  A run therefore estimates one multiplier per group so
that all recorded minutes can be converted to the in-house standard before the
quantile models are fitted.

Trial (``试擦``) records are paired observations: for the same trial shot two
groups both recorded how long the pass took.  With one multiplier per group, the
converted minutes of any two groups on the same trial shot must differ by at
most ``MAX_RATIO`` (1.1).  The business rules implemented here:

* A group only takes part in fitting when trial records connect it to the
  in-house group; groups with no such connection are excluded.
* Conflicting trial records are still accepted, and records submitted at the
  same moment by different people are all taken into account.
* When the connected groups cannot *simultaneously* satisfy the 1.1 band, the
  outsourced groups are dropped and only in-house minutes are used.
* Ledger rows with no group recorded are legacy rows and count as in-house.

Everything is deterministic and uses only the standard library.
"""

from collections import defaultdict, deque
from hashlib import sha256
from json import dumps
from math import exp, isfinite, log
import re

HOME_GROUP = "内组"
DEFAULT_GROUP = HOME_GROUP
INHOUSE_GROUP = HOME_GROUP

#: Converted trial minutes of the same shot may differ by at most this factor.
MAX_RATIO = 1.1
TOLERANCE = MAX_RATIO
MAX_MULTIPLIER_RATIO = MAX_RATIO
LOG_TOLERANCE = log(MAX_RATIO)

MULTIPLIER_DECIMALS = 6
MAX_TRIALS = 5000
MIN_MINUTES = 0.01
MAX_MINUTES = 1440.0

SHOT_CODE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")

HOME_ALIASES = frozenset({
    "内组", "内部", "内部组", "自家",
    "inhouse", "in-house", "in_house", "home", "internal",
})

#: Accepted input key aliases, so callers may use English or project wording.
SHOT_KEYS = ("shot_id", "id", "shot")
GROUP_KEYS = ("group_id", "group", "team", "group_name")
MINUTE_KEYS = ("minutes", "actual_minutes", "trial_minutes", "work_minutes")
SUBMITTED_KEYS = ("submitted_at", "submitted", "recorded_at")

STATUS_HOME = "内组基准"
STATUS_USED = "参与折算"
STATUS_UNLINKED = "未接上内组"
STATUS_INFEASIBLE = "无法同时达标"


def is_blank(value) -> bool:
    return value is None or isinstance(value, str) and not value.strip()


def normalize_group(value) -> str:
    """Return a canonical group label; legacy blank values mean in-house."""
    if value is None:
        return HOME_GROUP
    text = str(value).strip()
    if not text:
        return HOME_GROUP
    if len(text) > 64 or any(character in text for character in "\r\n\t"):
        raise ValueError("计时组别须为 1 至 64 位的单行文本。")
    if text.lower() in HOME_ALIASES:
        return HOME_GROUP
    return text


def _first(raw: dict, keys: tuple[str, ...]):
    for key in keys:
        if key in raw and not is_blank(raw[key]):
            return raw[key]
    return None


def _parse_minutes(value, line: int) -> float:
    message = f"第 {line} 条试擦记录的工时须为 {MIN_MINUTES} 至 {MAX_MINUTES} 之间的数值。"
    if type(value) not in (int, float, str):
        raise ValueError(message)
    try:
        parsed = float(value)
    except (ValueError, OverflowError) as error:
        raise ValueError(message) from error
    if not isfinite(parsed) or not MIN_MINUTES <= parsed <= MAX_MINUTES:
        raise ValueError(message)
    return parsed


def _parse_shot(value, line: int) -> str:
    if isinstance(value, str) and SHOT_CODE.fullmatch(value.strip()):
        return value.strip()
    raise ValueError(f"第 {line} 条试擦记录的镜头编号须为 1 至 64 位编号，以英文字母或数字开头。")


def normalize_trials(rows) -> list[dict]:
    """Validate trial records while keeping every submitted row.

    Duplicate shots, repeated groups and mutually conflicting minutes are all
    kept: conflicting evidence must still take part in the joint check, and two
    people submitting at the same moment are simply two observations.
    """
    if rows is None:
        return []
    if not isinstance(rows, list):
        raise ValueError("试擦记录须为记录列表。")
    if len(rows) > MAX_TRIALS:
        raise ValueError(f"试擦记录最多 {MAX_TRIALS} 条。")
    normalized = []
    for line, raw in enumerate(rows, start=1):
        if not isinstance(raw, dict):
            raise ValueError(f"第 {line} 条试擦记录须为包含镜头、组别和工时的对象。")
        shot = _parse_shot(_first(raw, SHOT_KEYS), line)
        group = normalize_group(_first(raw, GROUP_KEYS))
        minutes = _parse_minutes(_first(raw, MINUTE_KEYS), line)
        submitted = _first(raw, SUBMITTED_KEYS)
        normalized.append({
            "shot_id": shot,
            "group_id": group,
            "minutes": minutes,
            "submitted_at": None if is_blank(submitted) else str(submitted).strip(),
        })
    return normalized


def trial_groups(trials: list[dict]) -> list[str]:
    return sorted({trial["group_id"] for trial in trials})


def trial_pairs(trials: list[dict]) -> list[tuple[str, str, float, str]]:
    """Every ordered cross-group pair observed on the same trial shot.

    Returns ``(left, right, log_ratio, shot_id)`` where ``log_ratio`` is
    ``log(right.minutes) - log(left.minutes)``.  A feasible calibration requires
    ``log c_left - log c_right`` to stay within ``log_ratio ± log(1.1)``.
    """
    shots = defaultdict(list)
    for trial in trials:
        shots[trial["shot_id"]].append(trial)
    pairs = []
    for shot in sorted(shots):
        observations = shots[shot]
        for first in range(len(observations)):
            left = observations[first]
            for second in range(first + 1, len(observations)):
                right = observations[second]
                if left["group_id"] == right["group_id"]:
                    continue
                ratio = log(right["minutes"]) - log(left["minutes"])
                pairs.append((left["group_id"], right["group_id"], ratio, shot))
    return pairs


def trial_graph(trials: list[dict]) -> dict[str, set[str]]:
    """Undirected connectivity between groups that share a trial shot."""
    graph = defaultdict(set)
    for group in trial_groups(trials):
        graph[group]
    for left, right, _ratio, _shot in trial_pairs(trials):
        graph[left].add(right)
        graph[right].add(left)
    return dict(graph)


def connected_to_home(trials: list[dict], home: str = HOME_GROUP) -> list[str]:
    """Groups reachable from the in-house group through trial records."""
    graph = trial_graph(trials)
    if home not in graph:
        return []
    seen = {home}
    queue = deque([home])
    while queue:
        group = queue.popleft()
        for neighbour in sorted(graph[group]):
            if neighbour not in seen:
                seen.add(neighbour)
                queue.append(neighbour)
    return sorted(seen)


def _shortest_paths(nodes: list[str], edges: list[tuple[str, str, float]], source: str):
    """Bellman-Ford shortest paths; returns ``(distance, negative_cycle)``."""
    distance = {node: float("inf") for node in nodes}
    distance[source] = 0.0
    for _ in range(len(nodes) - 1):
        changed = False
        for start, end, weight in edges:
            if distance[start] + weight < distance[end] - 1e-12:
                distance[end] = distance[start] + weight
                changed = True
        if not changed:
            break
    for start, end, weight in edges:
        if distance[start] + weight < distance[end] - 1e-9:
            return distance, True
    return distance, False


def _violations(pairs, multipliers: dict[str, float]) -> list[str]:
    bad = []
    for left, right, ratio, shot in pairs:
        if left not in multipliers or right not in multipliers:
            continue
        difference = log(multipliers[left]) - log(multipliers[right])
        if abs(difference - ratio) > LOG_TOLERANCE + 1e-6:
            bad.append(shot)
    return sorted(set(bad))


def _quantize(value: float) -> float:
    return round(value, MULTIPLIER_DECIMALS)


def fit_multipliers(trials, home: str = HOME_GROUP, known_groups=()) -> dict:
    """Estimate one multiplier per group, converting everything to in-house pace.

    A difference-constraint system is built in log space.  When the in-house
    component is feasible, the centre of each group's feasible interval is used
    (falling back to the maximal feasible solution if a centre misses a
    cross-group bound); otherwise only the in-house group remains usable.
    """
    records = normalize_trials(trials)
    groups = sorted(set(trial_groups(records)) | {normalize_group(group) for group in known_groups})
    pairs = trial_pairs(records)
    reachable = connected_to_home(records, home)
    linked = [group for group in reachable if group != home]

    result = {
        "home_group": home,
        "multipliers": {home: 1.0},
        "known_groups": groups,
        "used_groups": [home],
        "unused_groups": [group for group in groups if group != home],
        "linked_groups": linked,
        "unreachable_groups": [group for group in groups if group not in reachable and group != home],
        "feasible": True,
        "reason": "",
        "status": "ok",
        "trial_count": len(records),
        "shot_count": len({trial["shot_id"] for trial in records}),
        "constraint_count": len(pairs),
    }
    if not linked:
        if any(group != home for group in groups):
            result["reason"] = "外包组没有接上内组的试擦记录，本次只用内组折算。"
            result["status"] = "unlinked"
        return result

    nodes = sorted(reachable)
    edges = []
    for left, right, ratio, _shot in pairs:
        if left not in nodes or right not in nodes:
            continue
        # log c_left - log c_right <= ratio + L  ->  edge right -> left
        edges.append((right, left, ratio + LOG_TOLERANCE))
        # log c_right - log c_left <= L - ratio  ->  edge left -> right
        edges.append((left, right, LOG_TOLERANCE - ratio))

    upper, upper_cycle = _shortest_paths(nodes, edges, home)
    reverse_edges = [(end, start, weight) for start, end, weight in edges]
    reverse, reverse_cycle = _shortest_paths(nodes, reverse_edges, home)
    infeasible = (upper_cycle or reverse_cycle
                  or any(upper[group] + reverse[group] < -1e-7 for group in nodes))
    if not infeasible:
        candidate = {}
        for group in nodes:
            low = -reverse[group]
            high = upper[group]
            candidate[group] = _quantize(exp(min(max((low + high) / 2, -700.0), 700.0)))
        candidate[home] = 1.0
        if _violations(pairs, candidate):
            candidate = {group: _quantize(exp(min(max(upper[group], -700.0), 700.0)))
                         for group in nodes}
            candidate[home] = 1.0
        if _violations(pairs, candidate):
            infeasible = True
    if infeasible:
        result.update(
            feasible=False,
            status="infeasible",
            multipliers={home: 1.0},
            used_groups=[home],
            unused_groups=[group for group in groups if group != home],
            reason="试擦记录折算后无法同时满足 1.1 倍上限，本次只用内组。",
        )
        return result

    multipliers = {home: 1.0}
    for group in linked:
        multipliers[group] = candidate[group]
    result.update(
        multipliers=multipliers,
        used_groups=[home, *linked],
        unused_groups=[group for group in groups if group not in multipliers],
        reason="",
    )
    return result


fit_group_multipliers = fit_multipliers
calibrate_groups = fit_multipliers
calibrate = fit_multipliers


def converted_minutes(minutes: float, group: str, multipliers: dict[str, float]) -> float:
    """Convert one recorded duration to the in-house standard (six decimals)."""
    return round(minutes * multipliers.get(group, 1.0), 6)


convert_minutes = converted_minutes
to_inhouse_minutes = converted_minutes


def group_is_usable(group: str, calibration: dict) -> bool:
    return group in calibration["multipliers"]


def usable(group: str, calibration: dict) -> bool:
    return group_is_usable(group, calibration)


def group_rows(groups, calibration: dict) -> list[dict]:
    """One calibration row per known group, ordered in-house first."""
    ordered = sorted({normalize_group(group) for group in groups} | {calibration["home_group"]})
    home = calibration["home_group"]
    ordered.sort(key=lambda group: (group != home, group))
    used = set(calibration["used_groups"])
    unreachable = set(calibration.get("unreachable_groups", ()))
    rows = []
    for group in ordered:
        if group == home:
            status, reason = STATUS_HOME, "内组口径为基准，不做折算。"
        elif group in used:
            status, reason = STATUS_USED, "试擦记录接上内组且倍率可同时达标。"
        elif group in unreachable:
            status, reason = STATUS_UNLINKED, "试擦记录无法接上内组，未参加拟合。"
        else:
            status, reason = STATUS_INFEASIBLE, "接上内组但折算后无法同时满足 1.1 倍上限。"
        multiplier = calibration["multipliers"].get(group)
        rows.append({
            "group_id": group,
            "multiplier": multiplier,
            "status": status,
            "reason": reason,
        })
    return rows


def trial_revision(trials: list[dict]) -> str:
    """Order-preserving fingerprint of a frozen trial snapshot."""
    payload = dumps(
        [{key: trial[key] for key in ("shot_id", "group_id", "minutes", "submitted_at")}
         for trial in normalize_trials(trials)],
        ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return sha256(payload).hexdigest()


def format_multiplier(value: float | None) -> str:
    return "" if value is None else f"{value:.{MULTIPLIER_DECIMALS}f}"


#: Kept for callers that want to describe the band in reports.
BAND_DESCRIPTION = f"折到内组口径后同一试擦镜头两组工时相差不超过 {MAX_RATIO:g} 倍"


__all__ = [
    "HOME_GROUP", "DEFAULT_GROUP", "INHOUSE_GROUP", "MAX_RATIO", "TOLERANCE",
    "MAX_MULTIPLIER_RATIO", "MULTIPLIER_DECIMALS", "STATUS_HOME", "STATUS_USED",
    "STATUS_UNLINKED", "STATUS_INFEASIBLE", "BAND_DESCRIPTION",
    "normalize_group", "normalize_trials", "trial_groups", "trial_pairs", "trial_graph",
    "connected_to_home", "fit_multipliers", "fit_group_multipliers", "calibrate_groups",
    "calibrate", "converted_minutes", "convert_minutes", "to_inhouse_minutes",
    "group_is_usable", "usable", "group_rows", "trial_revision", "format_multiplier",
]
