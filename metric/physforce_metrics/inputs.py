from __future__ import annotations

import json
import os
from pathlib import Path
import pickle
import re

DEFAULT_EVAL = Path(os.environ.get("PHYSFORCE_EVAL_ROOT", "data/PhysForce_dataset/eval"))
PATH_FIELDS = ("video_path", "gt_path", "control_npz", "roi_mask_path", "first_frame_path", "prompt_path")


def read_jsonl(path):
    path = Path(path).expanduser().resolve()
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{number}: expected an object")
        rows.append(row)
    if not rows:
        raise ValueError(f"Empty JSONL: {path}")
    return rows


def resolve_file(root, value):
    path = Path(value).expanduser()
    path = (path if path.is_absolute() else Path(root) / path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return str(path)


def prompt_from_row(row):
    for group, field in (("short-prompt", "description"), ("long-prompt", "caption")):
        values = row.get(group, {})
        if isinstance(values, str) and values.strip():
            return values
        for value in values.values() if isinstance(values, dict) else []:
            if isinstance(value, dict) and value.get(field):
                return str(value[field])
    raise ValueError(f"No text annotation for {row.get('episode_name')}; provide an explicit manifest")


def case_key(value):
    # Older manifests sometimes append the generation seed to the case name.
    case = re.sub(r"_seed[_-]-?\d+$", "", str(value).strip(), flags=re.IGNORECASE)
    if not case:
        raise ValueError("A nonempty case ID is required")
    return case


def normalize(rows, base_dir, kind, need_force=True, need_quality=True):
    result = []
    for index, source in enumerate(rows):
        row = dict(source)
        if not isinstance(row.get("video_path"), (str, Path)) or not row["video_path"]:
            raise ValueError(f"Row {index}: provide exactly one video_path")
        for key in PATH_FIELDS:
            if row.get(key):
                row[key] = resolve_file(base_dir, row[key])
        case = row.get("base_case_id", row.get("case_id"))
        if case is None:
            raise ValueError(f"Row {index}: case_id or base_case_id is required")
        case = case_key(case)
        row["base_case_id"] = case
        row["case_id"] = case_key(row.get("case_id", case))
        if isinstance(row.get("seed", 0), bool):
            raise ValueError(f"{case}: seed must be an integer, not boolean")
        row["seed"] = int(row.get("seed", 0))
        row["candidate_id"] = str(row.get("candidate_id", f"{case}_seed_{row['seed']:010d}"))
        row["subset"] = str(row.get("subset", row.get("category", "unspecified")))
        row["case_index"] = int(row.get("case_index", index))
        if kind == "id" and not row.get("gt_path"):
            raise ValueError(f"{case}: gt_path is required for ID evaluation")
        if need_force and not row.get("control_npz") and not any(
            row.get(k) is not None for k in ("force_vector", "force_dx", "force_angle_deg")
        ):
            raise ValueError(f"{case}: provide control_npz or an explicit image-coordinate force vector")
        if need_quality:
            if not row.get("prompt") and row.get("prompt_path"):
                row["prompt"] = Path(row["prompt_path"]).read_text(encoding="utf-8").strip()
            if not isinstance(row.get("prompt"), str) or not row["prompt"].strip():
                raise ValueError(f"{case}: nonempty prompt is required for OOD quality")
        result.append(row)
    check_candidates(result)
    return sorted(result, key=lambda r: r["base_case_id"])


def check_candidates(rows):
    if not rows:
        raise ValueError("No generated videos found")
    ids, cases, names, positions = set(), set(), set(), set()
    for row in rows:
        case = case_key(row["base_case_id"])
        name = (row["subset"], case_key(row.get("case_id", case)))
        position = (row["subset"], row["case_index"])
        if case in cases or name in names or position in positions:
            raise ValueError(f"{case}: expected exactly one generated video per case")
        if row["candidate_id"] in ids:
            raise ValueError(f"Duplicate candidate ID: {row['candidate_id']}")
        cases.add(case)
        names.add(name)
        positions.add(position)
        ids.add(row["candidate_id"])


def single_mp4(folder):
    folder = Path(folder)
    paths = [p for p in folder.glob("*") if p.is_file() and p.suffix.lower() == ".mp4"]
    if len(paths) != 1:
        raise ValueError(f"Expected exactly one generated mp4 in {folder}, got {len(paths)}")
    return str(paths[0].resolve())


def case_directories(root):
    root = Path(root)
    result = {}
    for path in sorted(root.iterdir()) if root.is_dir() else []:
        match = re.fullmatch(r"case[_-](\d+)", path.name)
        if path.is_dir() and match:
            index = int(match[1])
            if index in result:
                raise ValueError(f"Duplicate case index {index} below {root}")
            result[index] = path
    return result


def generated_video(case_dir):
    dirs = []
    if (case_dir / "gen").is_dir():
        dirs.append((0, case_dir))
    for path in case_dir.iterdir():
        match = re.fullmatch(r"seed[_-](-?\d+)", path.name, re.IGNORECASE)
        if path.is_dir() and match:
            dirs.append((int(match[1]), path))
    if len(dirs) != 1:
        raise ValueError(f"{case_dir}: expected exactly one generated video per case, found {len(dirs)} result directories")
    seed, path = dirs[0]
    return seed, single_mp4(path / "gen")


def load_labels(root):
    with (root / "labels/data.pkl").open("rb") as stream:
        rows = pickle.load(stream)
    if not isinstance(rows, list):
        raise ValueError(f"Expected a list in {root}/labels/data.pkl")
    return rows


def unique_existing_dir(root, names):
    found = [root / name for name in names if (root / name).is_dir()]
    if len(found) > 1:
        raise ValueError(f"Ambiguous result folders: {found}; provide a manifest")
    return found[0] if found else None


def discover(kind, inference_root, eval_root=DEFAULT_EVAL, point_dataset=None, wind_dataset=None,
             id_dataset=None, allow_partial=False):
    inference_root, eval_root = Path(inference_root).resolve(), Path(eval_root).resolve()
    if kind == "ood":
        specs = [("point", Path(point_dataset or eval_root / "ood/force_prompting/point_force"),
                  unique_existing_dir(inference_root, ("force_prompting_point", "point", "point_force"))),
                 ("wind", Path(wind_dataset or eval_root / "ood/force_prompting/wind_force"),
                  unique_existing_dir(inference_root, ("force_prompting_wind", "wind", "wind_force")))]
    else:
        dataset = Path(id_dataset or eval_root / "id/PhysIQ_GT_80")
        cases_root = inference_root / "cases"
        if not cases_root.is_dir():
            cases_root = inference_root
        elif case_directories(inference_root):
            raise ValueError(f"Ambiguous ID results: case folders in both {inference_root} and {cases_root}")
        specs = [("id", dataset, cases_root)]
    output = []
    for subset, dataset_root, result_root in specs:
        dataset_root = dataset_root.expanduser().resolve()
        labels = load_labels(dataset_root)
        if result_root is None:
            if allow_partial:
                continue
            raise ValueError(f"Missing result directory for {subset} below {inference_root}")
        cases = case_directories(result_root)
        if not allow_partial and set(cases) != set(range(len(labels))):
            missing = sorted(set(range(len(labels))) - set(cases))
            extra = sorted(set(cases) - set(range(len(labels))))
            raise ValueError(f"{subset}: case indices do not match labels; missing={missing[:12]}, extra={extra[:12]}")
        for index, case_dir in sorted(cases.items()):
            if not 0 <= index < len(labels):
                raise ValueError(f"Case index outside dataset: {case_dir}")
            label = labels[index]
            category = str(label.get("physiq_category", label.get("category", subset)))
            control = next((label.get(k) for k in ("force_map_rgba_path", "sketch_rgba_path", "force_map_path") if label.get(k)), None)
            if not control:
                raise ValueError(f"No factorized control path for {case_dir}")
            base_id = f"{subset}_case_{index:05d}" if kind == "ood" else f"case_{index:05d}"
            seed, generated = generated_video(case_dir)
            row = {"case_id": base_id, "base_case_id": base_id, "case_index": index,
                   "subset": subset if kind == "ood" else category, "category": category,
                   "seed": seed, "video_path": generated,
                   "control_npz": resolve_file(dataset_root, control),
                   "episode_name": str(label.get("episode_name", "")),
                   "force_type": subset if kind == "ood" else category}
            if kind == "ood":
                row["prompt"] = prompt_from_row(label)
                if subset == "point":
                    row["roi_radius"] = 48
                    if label.get("force_coord_x") is not None and label.get("force_coord_y") is not None:
                        row["force_point_xy"] = [float(label["force_coord_x"]), float(label["force_coord_y"])]
            else:
                row["gt_path"] = resolve_file(dataset_root, label["cam_high_video_path"])
            if label.get("force_norm") is not None:
                row["force_magnitude"] = float(label["force_norm"])
            output.append(row)
    return output
