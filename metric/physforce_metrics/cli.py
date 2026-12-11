from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import hashlib
import json
import math
import multiprocessing
from pathlib import Path
import sys
import time

from .aggregation import FORCE_KEYS, PHYSICS_KEYS, QUALITY_KEYS, write_report
from .inputs import DEFAULT_EVAL, check_candidates, discover, normalize, read_jsonl

ROOT = Path(__file__).resolve().parents[1]


def jsonable(value):
    if isinstance(value, Path):
        return str(value.expanduser().resolve())
    if isinstance(value, dict):
        return {key: jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


def json_hash(value):
    return hashlib.sha256(json.dumps(jsonable(value), sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def save_json(path, value):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(jsonable(value), indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def save_rows(path, rows):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text("".join(json.dumps(jsonable(row), ensure_ascii=False, allow_nan=False) + "\n" for row in rows), encoding="utf-8")
    temp.replace(path)


def source_hashes():
    paths = list((ROOT / "physforce_metrics").glob("*.py"))
    paths += [ROOT / "evaluate_ood.py", ROOT / "evaluate_id.py"]
    paths += list((ROOT / "third_party/physics-IQ-benchmark/physiq").glob("*.py"))
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def media_fingerprints(rows):
    paths = {row[key] for row in rows for key in ("video_path", "control_npz", "gt_path", "roi_mask_path", "prompt_path") if row.get(key)}
    return {name: {"bytes": Path(name).stat().st_size, "mtime_ns": Path(name).stat().st_mtime_ns} for name in sorted(paths)}


def parse_args(kind):
    parser = argparse.ArgumentParser(description=f"PhysForce {kind.upper()} benchmark evaluation.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--inference-root", type=Path, help="Canonical case_*/seed_*/gen/*.mp4 result tree")
    source.add_argument("--manifest", type=Path, help="JSONL; relative paths are relative to this file")
    source.add_argument("--merge-results", nargs="+", type=Path, help="Merge complete shard output directories; do not recompute")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--eval-root", type=Path, default=DEFAULT_EVAL)
    parser.add_argument("--point-dataset", type=Path)
    parser.add_argument("--wind-dataset", type=Path)
    parser.add_argument("--id-dataset", type=Path)
    parser.add_argument("--allow-partial", action="store_true", help="Explicitly allow incomplete benchmark case sets")
    parser.add_argument("--seed", type=int, help="Use this one seed in every case; otherwise evaluate all available seeds")
    parser.add_argument("--expected-seeds", type=int)
    parser.add_argument("--limit-cases", type=int, help="Explicit small test run, not a full benchmark")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--prepare-only", action="store_true", help="Validate paths and write normalized inputs without loading models")
    parser.add_argument("--resume", action="store_true", help="Reuse results only if input/configuration fingerprints match")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--flow-backend", choices=("farneback", "dis"), default="farneback")
    parser.add_argument("--flow-threshold", type=float, default=0.25)
    parser.add_argument("--response-threshold", type=float, default=0.35)
    parser.add_argument("--direction-window", type=int, default=16)
    parser.add_argument("--roi-dilation", type=int, default=24)
    parser.add_argument("--physics-threshold", type=int, default=10)
    if kind == "ood":
        from .quality_backend import QualityConfig

        defaults = QualityConfig()
        parser.add_argument("--metrics", choices=("all", "force", "quality"), default="all")
        parser.add_argument("--device", default="cuda:0")
        parser.add_argument("--batch-size", type=int, default=32)
        parser.add_argument("--clip-checkpoint", type=Path, default=defaults.clip_checkpoint)
        parser.add_argument("--clip-l-checkpoint", type=Path, default=defaults.clip_l_checkpoint)
        parser.add_argument("--pick-model-path", type=Path, default=defaults.pick_model_path)
        parser.add_argument("--pick-processor-path", type=Path, default=defaults.pick_processor_path)
        parser.add_argument("--vbench-cache", type=Path, default=defaults.vbench_cache)
        parser.add_argument("--vbench-root", type=Path, default=defaults.vbench_root)
    args = parser.parse_args()
    if args.workers < 1 or args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        parser.error("workers/num-shards must be positive and 0 <= shard-index < num-shards")
    if args.expected_seeds is not None and args.expected_seeds < 1:
        parser.error("expected-seeds must be positive")
    if args.limit_cases is not None and args.limit_cases < 1:
        parser.error("limit-cases must be positive")
    return args


def evaluate_cpu(task):
    row, kind, config = task
    import cv2
    cv2.setNumThreads(1)
    physics = {}
    if kind == "id":
        from .physics_backend import GT80_FPS, GT80_FRAMES, paired_physics_metrics

        physics = paired_physics_metrics(
            Path(row["gt_path"]), Path(row["video_path"]), config["physics_threshold"],
            expected_frames=GT80_FRAMES, expected_fps=GT80_FPS,
        )
    from .force_control import evaluate_record
    force = evaluate_record({**row, "case_id": row["candidate_id"]}, Path("/"), **config["flow"])
    return {**row, **{key: float(force[key]) for key in FORCE_KEYS}, **physics,
            "force_diagnostics": {key: force[key] for key in (
                "fps", "evaluated_frame_pairs", "direction_frame_pairs", "force_vector_xy", "predicted_motion_vector_xy")}}


def complete(row, keys):
    return all(key in row and isinstance(row[key], (float, int)) and math.isfinite(float(row[key])) for key in keys)


def merge_results(args, kind):
    all_rows, configs = [], []
    for path in args.merge_results:
        path = path.expanduser().resolve()
        if not (path / "RUN_COMPLETE.json").is_file():
            raise ValueError(f"Shard is not complete: {path}")
        configs.append(json.loads((path / "run_config.json").read_text()))
        all_rows.extend(read_jsonl(path / "per_video.jsonl"))
    first = configs[0]
    if first["shared"]["kind"] != kind or any(c["shared"] != first["shared"] for c in configs):
        raise ValueError("Shard input/configuration versions differ; refusing to merge")
    expected = {r["candidate_id"] for r in read_jsonl(args.merge_results[0] / "all_candidates.jsonl")}
    actual = [r["candidate_id"] for r in all_rows]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError("Shard merge has missing or duplicate candidates")
    out = args.output_dir.expanduser().resolve()
    if any(out == p.expanduser().resolve() for p in args.merge_results):
        raise ValueError("Merge output must differ from every input shard directory")
    out.mkdir(parents=True, exist_ok=True)
    save_json(out / "run_config.json", {"shared": first["shared"], "merged_from": [str(p.resolve()) for p in args.merge_results]})
    write_report(out, all_rows, kind, first["shared"]["metric_keys"])
    save_json(out / "RUN_COMPLETE.json", {"status": "complete", "kind": kind, "candidates": len(all_rows), "merged": True})
    print(f"Merged {len(all_rows)} candidates -> {out}", flush=True)


def main(kind):
    args = parse_args(kind)
    if args.merge_results:
        merge_results(args, kind)
        return
    need_force = kind == "id" or args.metrics != "quality"
    need_quality = kind == "ood" and args.metrics != "force"
    keys = tuple(FORCE_KEYS if need_force else ()) + tuple(PHYSICS_KEYS if kind == "id" else QUALITY_KEYS if need_quality else ())
    if args.manifest:
        raw = read_jsonl(args.manifest)
        if args.seed is not None:
            raw = [row for row in raw if int(row.get("seed", 0)) == args.seed]
        records = normalize(raw, args.manifest.expanduser().resolve().parent, kind, need_force, need_quality)
    else:
        raw = discover(kind, args.inference_root, args.eval_root, args.point_dataset, args.wind_dataset,
                       args.id_dataset, args.allow_partial, args.seed)
        records = normalize(raw, Path("/"), kind, need_force, need_quality)
    check_candidates(records, args.expected_seeds)
    cases = sorted({row["base_case_id"] for row in records})
    if args.limit_cases:
        cases = cases[:args.limit_cases]
        records = [row for row in records if row["base_case_id"] in set(cases)]
    if args.num_shards > len(cases):
        raise ValueError("num-shards exceeds the number of cases; empty shards are not supported")
    selected_cases = set(cases[args.shard_index::args.num_shards])
    selected = [row for row in records if row["base_case_id"] in selected_cases]
    out = args.output_dir.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.prepare_only:
        save_rows(out / "all_candidates.jsonl", records)
        save_rows(out / "prepared_manifest.jsonl", selected)
        info = {"kind": kind, "full_cases": len(cases), "shard_cases": len(selected_cases),
                "candidates": len(selected), "seeds_per_case": check_candidates(selected)[1],
                "metric_keys": keys, "models_loaded": False}
        save_json(out / "preparation.json", info)
        print(json.dumps(jsonable(info), indent=2), flush=True)
        return
    flow = {"flow_backend": args.flow_backend, "flow_threshold": args.flow_threshold,
            "response_threshold": args.response_threshold, "direction_window": args.direction_window,
            "roi_dilation": args.roi_dilation, "max_side": 0}
    config = {"flow": flow, "physics_threshold": args.physics_threshold}
    quality_config = None
    if need_quality:
        from .quality_backend import QualityConfig, validate_quality_config
        quality_config = QualityConfig(**{name: getattr(args, name) for name in (
            "device", "batch_size", "clip_checkpoint", "clip_l_checkpoint", "pick_model_path",
            "pick_processor_path", "vbench_cache", "vbench_root")})
        config["quality"] = validate_quality_config(quality_config)
    shared = {"kind": kind, "metric_keys": list(keys), "configuration": jsonable(config),
              "input_manifest_sha256": json_hash(records), "media": media_fingerprints(records),
              "source_sha256": source_hashes()}
    identity = {"shared": shared, "num_shards": args.num_shards, "shard_index": args.shard_index,
                "candidates": [r["candidate_id"] for r in selected]}
    cfg_path = out / "run_config.json"
    if cfg_path.exists():
        previous = json.loads(cfg_path.read_text())
        if not args.resume:
            raise ValueError("Output has a run_config.json; use --resume or a new output directory")
        if previous != identity:
            raise ValueError("Resume refused: inputs, media fingerprints, source or metric configuration changed")
    elif args.resume and any((out / n).exists() for n in ("cpu.partial.jsonl", "quality.partial.jsonl", "per_video.jsonl")):
        raise ValueError("Cannot trust old results without their run_config.json")
    save_json(cfg_path, identity)
    save_rows(out / "all_candidates.jsonl", records)
    save_rows(out / "prepared_manifest.jsonl", selected)
    cpu_path = out / "cpu.partial.jsonl"
    cpu_keys = tuple(FORCE_KEYS) + (tuple(PHYSICS_KEYS) if kind == "id" else ())
    cached = {row["candidate_id"]: row for row in read_jsonl(cpu_path)} if args.resume and cpu_path.is_file() else {}
    results = {row["candidate_id"]: {**row, **cached.get(row["candidate_id"], {})} for row in selected}
    pending = [r for r in selected if need_force and not complete(results[r["candidate_id"]], cpu_keys)]
    if pending:
        print(f"[CPU] {len(pending)} candidates, {args.workers} worker(s)", flush=True)
        tasks = [(row, kind, config) for row in pending]
        done = 0
        try:
            if args.workers == 1:
                iterator = map(evaluate_cpu, tasks)
                for result in iterator:
                    results[result["candidate_id"]] = result
                    done += 1
                    print(f"[CPU {done}/{len(pending)}] {result['candidate_id']}", flush=True)
                    if done % 8 == 0:
                        save_rows(cpu_path, list(results.values()))
            else:
                with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
                    futures = [pool.submit(evaluate_cpu, task) for task in tasks]
                    for future in as_completed(futures):
                        result = future.result()
                        results[result["candidate_id"]] = result
                        done += 1
                        print(f"[CPU {done}/{len(pending)}] {result['candidate_id']}", flush=True)
                        if done % 8 == 0:
                            save_rows(cpu_path, list(results.values()))
        finally:
            save_rows(cpu_path, list(results.values()))
    if need_quality:
        from .quality_backend import evaluate_quality
        quality_path = out / "quality.partial.jsonl"
        prior = {row["candidate_id"]: row for row in read_jsonl(quality_path)} if args.resume and quality_path.is_file() else {}
        quality_inputs = []
        for row in results.values():
            quality_inputs.append({**row, **{k: prior[row["candidate_id"]][k] for k in QUALITY_KEYS
                                            if row["candidate_id"] in prior and k in prior[row["candidate_id"]]}})
        last_save = [0.0]
        def progress(current):
            if time.monotonic() - last_save[0] >= 5:
                save_rows(quality_path, current)
                last_save[0] = time.monotonic()
        final = evaluate_quality(quality_inputs, quality_config, progress=progress)
        save_rows(quality_path, final)
        results = {r["candidate_id"]: r for r in final}
    final = sorted(results.values(), key=lambda r: (r["base_case_id"], r["seed"]))
    if len(final) != len(selected) or not all(complete(row, keys) for row in final):
        raise ValueError("Incomplete or nonfinite metric results; no completion marker will be written")
    write_report(out, final, kind, keys)
    save_json(out / "RUN_COMPLETE.json", {"status": "complete", "kind": kind,
              "cases": len(selected_cases), "candidates": len(final), "input_signature": json_hash(identity)})
    print(f"Completed {len(final)} candidates -> {out / 'summary.md'}", flush=True)
