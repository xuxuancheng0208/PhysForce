from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

FORCE_KEYS = (
    "direction_cosine",
    "direction_accuracy_30",
    "direction_accuracy_45",
    "motion_response",
    "roi_motion_magnitude",
)
QUALITY_KEYS = (
    "CLIP_T",
    "PickScore",
    "MotionSmoothness",
    "AestheticQuality",
    "ImagingQuality",
)
PHYSICS_KEYS = (
    "spatial_iou",
    "spatiotemporal_iou",
    "weighted_spatial_iou",
    "mse",
    "physics_pair_score",
)

_LABELS = {
    "direction_cosine": "DCS ↑",
    "direction_accuracy_30": "DA@30° ↑",
    "direction_accuracy_45": "DA@45° ↑",
    "motion_response": "MRR ↑",
    "roi_motion_magnitude": "RMM ↑",
    "CLIP_T": "CLIP-T ↑",
    "PickScore": "PickScore ↑",
    "MotionSmoothness": "Motion Smoothness ↑",
    "AestheticQuality": "Aesthetic Quality ↑",
    "ImagingQuality": "Imaging Quality ↑",
    "spatial_iou": "Spatial IoU ↑",
    "spatiotemporal_iou": "ST-IoU ↑",
    "weighted_spatial_iou": "Weighted IoU ↑",
    "mse": "MSE ↓",
    "physics_pair_score": "Pair Score ↑",
}
_ORACLE_NOTE = (
    "All best-of-N protocols are evaluation-time oracle selections using the "
    "reported metrics, not deployment policies. Metric-wise best-of-N can select "
    "different videos for different metrics and is an optimistic upper bound, "
    "not the performance of any single generated video."
)


def _metric_keys(kind: str, metric_keys: Sequence[str] | None) -> tuple[str, ...]:
    if kind not in ("ood", "id"):
        raise ValueError(f"kind must be 'ood' or 'id', got {kind!r}")
    available = FORCE_KEYS + (QUALITY_KEYS if kind == "ood" else PHYSICS_KEYS)
    keys = tuple(available if metric_keys is None else metric_keys)
    if not keys or len(keys) != len(set(keys)):
        raise ValueError("metric_keys must be a nonempty sequence without duplicates")
    unknown = set(keys) - set(available)
    if unknown:
        raise ValueError(f"Unsupported {kind} metrics: {sorted(unknown)}")
    return keys


def _validated_rows(
    rows: Iterable[Mapping[str, Any]], keys: Sequence[str]
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]], int]:
    normalized: list[dict[str, Any]] = []
    cases: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_candidates: set[str] = set()
    seen_case_seeds: set[tuple[str, int]] = set()
    for index, original in enumerate(rows):
        if not isinstance(original, Mapping):
            raise ValueError(f"Candidate row {index} is not a mapping")
        row = dict(original)
        for field in ("candidate_id", "base_case_id", "subset", "video_path"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"Candidate row {index} requires a nonempty {field}")
        cid, case = row["candidate_id"], row["base_case_id"]
        seed = row.get("seed")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError(f"Candidate {cid}: seed must be an integer, got {seed!r}")
        case_index = row.get("case_index")
        if isinstance(case_index, bool) or not isinstance(case_index, int):
            raise ValueError(f"Candidate {cid}: case_index must be an integer")
        if cid in seen_candidates:
            raise ValueError(f"Duplicate candidate_id: {cid}")
        if (case, seed) in seen_case_seeds:
            raise ValueError(f"Duplicate case+seed: {case}, seed={seed}")
        seen_candidates.add(cid)
        seen_case_seeds.add((case, seed))
        if cases[case] and any(
            row[field] != cases[case][0][field] for field in ("case_index", "subset")
        ):
            raise ValueError(f"Inconsistent subset/case_index for base_case_id {case}")
        source_metrics = row.get("metrics", row)
        if not isinstance(source_metrics, Mapping):
            raise ValueError(f"Candidate {cid}: metrics must be a mapping")
        metrics = {}
        for key in keys:
            value = source_metrics.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"Candidate {cid}: missing or nonnumeric metric {key}: {value!r}")
            value = float(value)
            if not math.isfinite(value):
                raise ValueError(f"Candidate {cid}: nonfinite metric {key}: {value!r}")
            metrics[key] = value
        row["metrics"] = metrics
        normalized.append(row)
        cases[case].append(row)
    if not normalized:
        raise ValueError("No candidate records supplied")
    counts = {case: len(items) for case, items in cases.items()}
    if len(set(counts.values())) != 1:
        raise ValueError(
            "Unequal seeds_per_case; refusing a partial/unbalanced evaluation: "
            + ", ".join(f"{case}={count}" for case, count in sorted(counts.items()))
        )
    for candidates in cases.values():
        candidates.sort(key=lambda row: row["seed"])
    normalized.sort(key=lambda row: (row["subset"], row["case_index"], row["base_case_id"], row["seed"]))
    ordered_cases = dict(sorted(cases.items(), key=lambda pair: (
        pair[1][0]["subset"], pair[1][0]["case_index"], pair[0]
    )))
    return normalized, ordered_cases, next(iter(counts.values()))


def _mean(values: Iterable[float]) -> float:
    items = list(values)
    return math.fsum(items) / len(items)


def _aggregate(case_rows: Sequence[Mapping[str, Any]], keys: Sequence[str]) -> dict[str, Any]:
    def scores(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        return {"num_cases": len(items), **{
            key: _mean(item["metrics"][key] for item in items) for key in keys
        }}

    subsets: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in case_rows:
        subsets[row["subset"]].append(row)
    return {
        "overall": scores(case_rows),
        "by_subset": {subset: scores(items) for subset, items in sorted(subsets.items())},
    }


def _selected_case(row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "base_case_id": row["base_case_id"], "case_index": row["case_index"],
        "subset": row["subset"], "metrics": dict(row["metrics"]),
    }


def summarize(
    rows: Iterable[Mapping[str, Any]], kind: str = "ood",
    metric_keys: Sequence[str] | None = None,
) -> dict[str, Any]:
    keys = _metric_keys(kind, metric_keys)
    records, cases, count = _validated_rows(rows, keys)
    protocols: dict[str, Any] = {}
    definitions: dict[str, str] = {}
    selections: dict[str, list[dict[str, Any]]] = {}
    if count == 1:
        name = "single_seed"
        protocols[name] = {**_aggregate([_selected_case(items[0]) for items in cases.values()], keys), "oracle": False}
        selections[name] = [dict(items[0]) for items in cases.values()]
        definitions[name] = "One generated video per case; each case has equal weight."
    else:
        name = f"mean_of_{count}"
        means = [{
            **_selected_case(items[0]),
            "metrics": {key: _mean(row["metrics"][key] for row in items) for key in keys},
        } for items in cases.values()]
        protocols[name] = {**_aggregate(means, keys), "oracle": False}
        definitions[name] = f"Average {count} candidates within each case, then average cases with equal weight."

        def add_selection(name: str, ranker: Any, definition: str) -> None:
            selected = [max(items, key=ranker) for items in cases.values()]
            protocols[name] = {**_aggregate([_selected_case(row) for row in selected], keys), "oracle": True}
            selections[name] = [dict(row) for row in selected]
            definitions[name] = definition

        have = set(keys)
        force_tie = "ImagingQuality" if kind == "ood" else "physics_pair_score"
        if set(FORCE_KEYS).issubset(have):
            add_selection(
                f"force_best_of_{count}",
                lambda row: (
                    row["metrics"]["motion_response"] >= 0.5,
                    row["metrics"]["direction_cosine"],
                    row["metrics"]["roi_motion_magnitude"],
                    row["metrics"].get(force_tie, 0.0), -row["seed"],
                ),
                "Oracle: prioritize motion_response >= 0.5, then DCS, RMM, "
                + (force_tie + ", " if force_tie in have else "")
                + "then smaller seed. One selected video supplies all metrics.",
            )
        quality_rank = ("PickScore", "ImagingQuality", "AestheticQuality", "MotionSmoothness")
        if kind == "ood" and set(QUALITY_KEYS).issubset(have):
            add_selection(
                f"video_quality_best_of_{count}",
                lambda row: tuple(row["metrics"][key] for key in quality_rank) + (-row["seed"],),
                "Oracle: maximize PickScore, ImagingQuality, AestheticQuality, "
                "MotionSmoothness, then smaller seed. One selected video supplies all metrics.",
            )
        if kind == "id" and set(PHYSICS_KEYS).issubset(have):
            add_selection(
                f"physics_best_of_{count}",
                lambda row: (row["metrics"]["physics_pair_score"], -row["seed"]),
                "Oracle: maximize Pair Score, then smaller seed. One selected video supplies all metrics.",
            )

        name = f"metricwise_best_of_{count}"
        metricwise_rows = []
        metricwise_selections = []
        for case, items in cases.items():
            winners = {
                key: max(items, key=lambda row: (
                    -row["metrics"][key] if key == "mse" else row["metrics"][key], -row["seed"]
                )) for key in keys
            }
            metricwise = {
                **_selected_case(items[0]),
                "metrics": {key: row["metrics"][key] for key, row in winners.items()},
            }
            metricwise_rows.append(metricwise)
            metricwise_selections.append({
                "base_case_id": case, "case_index": items[0]["case_index"],
                "subset": items[0]["subset"],
                "selected_seeds": {key: row["seed"] for key, row in winners.items()},
                "selected_candidate_ids": {key: row["candidate_id"] for key, row in winners.items()},
                "selected_video_paths": {key: row["video_path"] for key, row in winners.items()},
                "metrics": metricwise["metrics"],
            })
        protocols[name] = {**_aggregate(metricwise_rows, keys), "oracle": True, "single_video_per_case": False}
        selections[name] = metricwise_selections
        definitions[name] = (
            "Oracle upper bound: independently maximize every metric within each case "
            "(minimize MSE); break ties by smaller seed. Metrics may come from different videos."
        )

    return {
        "kind": kind, "metric_keys": list(keys),
        "protocol": {
            "num_cases": len(cases), "seeds_per_case": count,
            "num_candidates": len(records), "reported": list(protocols),
            "definitions": definitions, "oracle_note": _ORACLE_NOTE,
            "case_weighting": "Equal weight per case, also within each subset; overall is not a mean of subset means.",
        },
        "protocols": protocols, "selections": selections,
    }


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def write_report(
    output_dir: str | Path, rows: Iterable[Mapping[str, Any]], kind: str,
    metric_keys: Sequence[str] | None = None,
) -> dict[str, Any]:
    keys = _metric_keys(kind, metric_keys)
    records, _, _ = _validated_rows(rows, keys)
    result = summarize(records, kind=kind, metric_keys=keys)
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    _write_jsonl(root / "per_video.jsonl", records)
    metadata = ["candidate_id", "base_case_id", "case_index", "subset", "seed", "video_path"]
    with (root / "per_video.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=metadata + list(keys))
        writer.writeheader()
        writer.writerows({**{key: row[key] for key in metadata}, **row["metrics"]} for row in records)
    selection_dir = root / "selections"
    selection_dir.mkdir(exist_ok=True)
    selection_files = {}
    for name, selected in result["selections"].items():
        relative = f"selections/{name}.jsonl"
        _write_jsonl(root / relative, selected)
        selection_files[name] = relative
    serializable = {key: value for key, value in result.items() if key != "selections"}
    serializable["selection_files"] = selection_files
    (root / "summary.json").write_text(
        json.dumps(serializable, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    lines = [
        f"# PhysForce {kind.upper()} evaluation", "",
        f"Cases: {result['protocol']['num_cases']}; candidates per case: {result['protocol']['seeds_per_case']}; "
        f"videos: {result['protocol']['num_candidates']}.", "", _ORACLE_NOTE, "",
        "Each case has equal weight. JSON and CSV retain full precision; values below are rounded to three decimals.", "",
    ]
    for scope in ["Overall"] + sorted(next(iter(result["protocols"].values()))["by_subset"]):
        lines.extend([f"## {scope}", "", "| Protocol | Cases | " + " | ".join(_LABELS[key] for key in keys) + " |",
                      "|---|---:|" + "---:|" * len(keys)])
        for name, values in result["protocols"].items():
            scores = values["overall"] if scope == "Overall" else values["by_subset"][scope]
            lines.append(f"| {name} | {scores['num_cases']} | " + " | ".join(f"{scores[key]:.3f}" for key in keys) + " |")
        lines.append("")
    lines.extend(["## Protocol definitions", ""])
    lines.extend(f"- `{name}`: {definition}" for name, definition in result["protocol"]["definitions"].items())
    lines.extend(["", "Pair Score is a paired proxy, not the official variance-normalized Physics-IQ Total Score."
                  if kind == "id" else "Motion Smoothness is not Temporal Consistency.", ""])
    (root / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    return result
