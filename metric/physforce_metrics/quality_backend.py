from __future__ import annotations

from dataclasses import dataclass
import gc
import importlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile


QUALITY_KEYS = (
    "CLIP_T", "PickScore", "MotionSmoothness", "AestheticQuality", "ImagingQuality"
)
_METRIC_ROOT = Path(__file__).resolve().parents[1]
_PROJECT_ROOT = _METRIC_ROOT.parent
_ASSET_ROOT = Path(os.environ.get("PHYSFORCE_METRIC_ASSET_ROOT", "cache/metric_assets")).expanduser()


@dataclass(frozen=True)
class QualityConfig:
    device: str = "cuda:0"
    batch_size: int = 32
    clip_checkpoint: str | Path = _ASSET_ROOT / "clip/ViT-B-32.pt"
    clip_l_checkpoint: str | Path = _ASSET_ROOT / "clip/ViT-L-14.pt"
    pick_model_path: str | Path = Path(os.environ.get("PHYSFORCE_PICK_MODEL", _ASSET_ROOT / "PickScore_v1"))
    pick_processor_path: str | Path = Path(os.environ.get("PHYSFORCE_PICK_PROCESSOR", _ASSET_ROOT / "CLIP-ViT-H-14-laion2B-s32B-b79K"))
    vbench_cache: str | Path = _ASSET_ROOT / "vbench_cache"
    vbench_root: str | Path = _PROJECT_ROOT / "third_party" / "VBench"


def validate_quality_config(config: QualityConfig) -> dict:
    if config.batch_size < 1:
        raise ValueError("Quality batch_size must be positive")
    paths = {
        name: Path(getattr(config, name)).expanduser().resolve()
        for name in (
            "clip_checkpoint", "clip_l_checkpoint", "pick_model_path",
            "pick_processor_path", "vbench_cache", "vbench_root"
        )
    }
    files = {
        "CLIP ViT-B/32": paths["clip_checkpoint"],
        "CLIP ViT-L/14": paths["clip_l_checkpoint"],
        "PickScore config": paths["pick_model_path"] / "config.json",
        "PickScore processor config": paths["pick_processor_path"] / "preprocessor_config.json",
        "AMT config": paths["vbench_root"] / "vbench/third_party/amt/cfgs/AMT-S.yaml",
        "AMT checkpoint": paths["vbench_cache"] / "amt_model/amt-s.pth",
        "Aesthetic checkpoint": paths["vbench_cache"] / "aesthetic_model/emb_reader/sa_0_4_vit_l_14_linear.pth",
        "MUSIQ checkpoint": paths["vbench_cache"] / "pyiqa_model/musiq_spaq_ckpt-358bb6af.pth",
        "vendored CLIP": _METRIC_ROOT / "third_party/clip/clip.py",
        "CLIP vocabulary": _METRIC_ROOT / "third_party/clip/bpe_simple_vocab_16e6.txt.gz",
    }
    for dimension in ("motion_smoothness", "aesthetic_quality", "imaging_quality"):
        files[f"VBench {dimension}"] = paths["vbench_root"] / f"vbench/{dimension}.py"
    for label, path in files.items():
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Offline quality dependency missing ({label}): {path}")
    if not any(paths["pick_model_path"].glob("*.safetensors")) and not any(paths["pick_model_path"].glob("*.bin")):
        raise FileNotFoundError(f"No local PickScore model weights: {paths['pick_model_path']}")
    tracked = set(files.values())
    for directory in (paths["pick_model_path"], paths["pick_processor_path"]):
        tracked.update(p for p in directory.iterdir() if p.is_file() and p.suffix in {".safetensors", ".bin", ".json", ".txt", ".model"})
    return {
        "device": str(config.device), "batch_size": int(config.batch_size),
        **{name: str(path) for name, path in paths.items()},
        "assets": {label: str(path) for label, path in files.items()},
        "asset_fingerprints": {str(p): {"bytes": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns} for p in sorted(tracked)},
        "all_frames": True, "offline_only": True,
        "quality_keys": list(QUALITY_KEYS),
    }


def _has_score(row: dict, key: str) -> bool:
    try:
        return math.isfinite(float(row[key]))
    except (KeyError, TypeError, ValueError):
        return False


def _pickscore_features(output):
    return getattr(output, "pooler_output", output).float()


def evaluate_quality(records: list[dict], config: QualityConfig, progress=None) -> list[dict]:
    rows = [dict(record) for record in records]
    if not rows or all(all(_has_score(row, key) for key in QUALITY_KEYS) for row in rows):
        return rows
    paths = validate_quality_config(config)
    import cv2
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from transformers import AutoModel, AutoProcessor

    device = torch.device(config.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable on this server. Install/restore a GPU before "
            "running quality metrics, or select --device cpu. No driver changes "
            "are performed by this evaluator."
        )
    for source in (str(_METRIC_ROOT / "third_party"), paths["vbench_root"]):
        if source not in sys.path:
            sys.path.insert(0, source)
    clip = importlib.import_module("clip")

    def notify():
        if progress is not None:
            progress(rows)

    def release():
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    need_clip = any(not _has_score(row, "CLIP_T") for row in rows)
    need_pick = any(not _has_score(row, "PickScore") for row in rows)
    clip_model = clip_preprocess = pick_model = pick_processor = None
    try:
        if need_clip:
            clip_model, clip_preprocess = clip.load(paths["clip_checkpoint"], device=device, jit=False)
            clip_model.eval()
        if need_pick:
            pick_processor = AutoProcessor.from_pretrained(paths["pick_processor_path"], local_files_only=True)
            pick_model = AutoModel.from_pretrained(paths["pick_model_path"], local_files_only=True).eval().to(device)
        for index, row in enumerate(rows):
            if _has_score(row, "CLIP_T") and _has_score(row, "PickScore"):
                continue
            video = Path(row["video_path"]).expanduser().resolve()
            capture = cv2.VideoCapture(str(video))
            if not capture.isOpened():
                raise RuntimeError(f"Cannot open video: {video}")
            frames = []
            try:
                while True:
                    ok, frame = capture.read()
                    if not ok or frame is None:
                        break
                    frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            finally:
                capture.release()
            if len(frames) < 2:
                raise ValueError(f"At least two decodable frames are required: {video}")
            prompt = str(row["prompt"])
            if not prompt.strip():
                raise ValueError(f"Empty prompt: {row.get('candidate_id', video)}")
            with torch.inference_mode():
                if not _has_score(row, "CLIP_T"):
                    text_tokens = clip.tokenize([prompt], truncate=True).to(device)
                    text = F.normalize(clip_model.encode_text(text_tokens).float(), dim=-1).cpu()
                    features = []
                    for start in range(0, len(frames), config.batch_size):
                        batch = torch.stack([clip_preprocess(frame) for frame in frames[start:start + config.batch_size]]).to(device)
                        features.append(F.normalize(clip_model.encode_image(batch).float(), dim=-1).cpu())
                    row["CLIP_T"] = float((torch.cat(features) @ text.T).mean())
                if not _has_score(row, "PickScore"):
                    inputs = pick_processor(text=prompt, padding=True, truncation=True, max_length=77, return_tensors="pt").to(device)
                    text = F.normalize(_pickscore_features(pick_model.get_text_features(**inputs)), dim=-1)
                    scores = []
                    for start in range(0, len(frames), config.batch_size):
                        inputs = pick_processor(images=frames[start:start + config.batch_size], return_tensors="pt").to(device)
                        features = F.normalize(_pickscore_features(pick_model.get_image_features(**inputs)), dim=-1)
                        scores.append((pick_model.logit_scale.exp().float() * (text @ features.T)[0]).cpu())
                    row["PickScore"] = float(torch.cat(scores).mean())
            print(f"[quality features {index + 1}/{len(rows)}] {row.get('candidate_id', video.name)}", flush=True)
            notify()
    finally:
        del clip_model, clip_preprocess, pick_model, pick_processor
        release()

    dimensions = (
        ("motion_smoothness", "MotionSmoothness", {
            "config": str(Path(paths["vbench_root"]) / "vbench/third_party/amt/cfgs/AMT-S.yaml"),
            "ckpt": str(Path(paths["vbench_cache"]) / "amt_model/amt-s.pth"),
        }),
        ("aesthetic_quality", "AestheticQuality", [
            paths["clip_l_checkpoint"], str(Path(paths["vbench_cache"]) / "aesthetic_model/emb_reader")
        ]),
        ("imaging_quality", "ImagingQuality", {
            "model_path": str(Path(paths["vbench_cache"]) / "pyiqa_model/musiq_spaq_ckpt-358bb6af.pth")
        }),
    )
    for dimension, key, submodules in dimensions:
        pending = [row for row in rows if not _has_score(row, key)]
        if not pending:
            continue
        by_path = {}
        for row in pending:
            by_path.setdefault(str(Path(row["video_path"]).expanduser().resolve()), []).append(row)
        metadata = [{"prompt_en": items[0]["prompt"], "dimension": [dimension], "video_list": [path]}
                    for path, items in by_path.items()]
        with tempfile.NamedTemporaryFile(mode="w", suffix="_physforce_vbench.json", encoding="utf-8", delete=False) as handle:
            json.dump(metadata, handle, ensure_ascii=False)
            metadata_path = Path(handle.name)
        try:
            print(f"[VBench] {dimension}: {len(by_path)} video(s)", flush=True)
            module = importlib.import_module(f"vbench.{dimension}")
            compute = getattr(module, f"compute_{dimension}")
            _, details = compute(str(metadata_path), device, submodules)
            completed = set()
            for detail in details:
                path = str(Path(detail["video_path"]).resolve())
                value = detail["video_results"]
                value = float(value.detach().cpu().item()) if torch.is_tensor(value) else float(value)
                value = value * 100.0 if dimension == "aesthetic_quality" else value
                if not np.isfinite(value):
                    raise ValueError(f"Nonfinite {key} for {path}: {value}")
                for row in by_path[path]:
                    row[key] = value
                completed.add(path)
            if completed != set(by_path):
                raise RuntimeError(f"VBench {dimension} omitted {len(set(by_path) - completed)} video(s)")
            notify()
        finally:
            metadata_path.unlink(missing_ok=True)
            release()
    if not all(all(_has_score(row, key) for key in QUALITY_KEYS) for row in rows):
        raise RuntimeError("Quality evaluation finished with missing/nonfinite scores")
    return rows
