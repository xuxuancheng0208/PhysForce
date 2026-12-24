from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .inputs import check_candidates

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
_PROTOCOL = "single_seed"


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
) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for index, original in enumerate(rows):
        if not isinstance(original, Mapping):
            raise ValueError(f"Candidate row {index} is not a mapping")
        row = dict(original)
        for field in ("candidate_id", "base_case_id", "subset", "video_path"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"Candidate row {index} requires a nonempty {field}")
        cid = row["candidate_id"]
        seed = row.get("seed")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError(f"Candidate {cid}: seed must be an integer, got {seed!r}")
        case_index = row.get("case_index")
        if isinstance(case_index, bool) or not isinstance(case_index, int):
            raise ValueError(f"Candidate {cid}: case_index must be an integer")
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
    check_candidates(normalized)
    normalized.sort(key=lambda row: (row["subset"], row["case_index"]))
    return normalized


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


def summarize(
    rows: Iterable[Mapping[str, Any]], kind: str = "ood",
    metric_keys: Sequence[str] | None = None,
) -> dict[str, Any]:
    keys = _metric_keys(kind, metric_keys)
    records = _validated_rows(rows, keys)
    return {
        "kind": kind, "metric_keys": list(keys),
        "protocol": {
            "num_cases": len(records), "seeds_per_case": 1,
            "num_candidates": len(records), "reported": [_PROTOCOL],
            "definitions": {_PROTOCOL: "One generated video per case; each case has equal weight."},
            "case_weighting": "Equal weight per case, also within each subset; overall is not a mean of subset means.",
        },
        "protocols": {_PROTOCOL: {**_aggregate(records, keys), "oracle": False}},
        "selections": {_PROTOCOL: records},
    }


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def write_report(
    output_dir: str | Path, rows: Iterable[Mapping[str, Any]], kind: str,
    metric_keys: Sequence[str] | None = None,
) -> dict[str, Any]:
    result = summarize(rows, kind=kind, metric_keys=metric_keys)
    keys = result["metric_keys"]
    records = result["selections"][_PROTOCOL]
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    _write_jsonl(root / "per_video.jsonl", records)
    metadata = ["candidate_id", "base_case_id", "case_index", "subset", "seed", "video_path"]
    with (root / "per_video.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=metadata + list(keys))
        writer.writeheader()
        writer.writerows({**{key: row[key] for key in metadata}, **row["metrics"]} for row in records)
    relative = f"selections/{_PROTOCOL}.jsonl"
    (root / "selections").mkdir(exist_ok=True)
    _write_jsonl(root / relative, records)
    serializable = {key: value for key, value in result.items() if key != "selections"}
    serializable["selection_files"] = {_PROTOCOL: relative}
    (root / "summary.json").write_text(
        json.dumps(serializable, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    lines = [
        f"# PhysForce {kind.upper()} evaluation", "",
        f"Cases: {result['protocol']['num_cases']}; candidates per case: {result['protocol']['seeds_per_case']}; "
        f"videos: {result['protocol']['num_candidates']}.", "",
        "Each case has equal weight. JSON and CSV retain full precision; values below are rounded to three decimals.", "",
    ]
    scores = result["protocols"][_PROTOCOL]
    for scope, values in [("Overall", scores["overall"]), *scores["by_subset"].items()]:
        lines.extend([f"## {scope}", "", "| Protocol | Cases | " + " | ".join(_LABELS[key] for key in keys) + " |",
                      "|---|---:|" + "---:|" * len(keys)])
        lines.append(f"| {_PROTOCOL} | {values['num_cases']} | " + " | ".join(f"{values[key]:.3f}" for key in keys) + " |")
        lines.append("")
    lines.extend(["## Protocol definitions", "", f"- `{_PROTOCOL}`: {result['protocol']['definitions'][_PROTOCOL]}"])
    lines.extend(["", "Pair Score is a paired proxy, not the official variance-normalized Physics-IQ Total Score."
                  if kind == "id" else "Motion Smoothness is not Temporal Consistency.", ""])
    (root / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    return result
