#!/usr/bin/env python3

from __future__ import annotations

import argparse
import importlib
import json
import os
import pickle
import sys
import tempfile
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
VERSIONS = {
    "localized_force_rgba_signed_v6_exact_resize",
    "localized_force_rgba_signed_v7_early_acceleration",
}


class Checks:
    def __init__(self):
        self.errors = 0
        self.warnings = 0

    def require(self, condition, message):
        if condition:
            print(f"[OK] {message}")
        else:
            self.errors += 1
            print(f"[ERROR] {message}")
        return bool(condition)

    def warn(self, message):
        self.warnings += 1
        print(f"[WARN] {message}")

    def path(self, value, label, required=True):
        if value is None or str(value).strip().lower() in {"", "none", "null"}:
            if required:
                self.require(False, f"{label}: path is not configured")
            return None
        path = Path(os.path.expandvars(str(value))).expanduser()
        if not path.is_absolute():
            path = ROOT / path
        self.require(path.exists(), f"{label}: {path}")
        if path.is_file():
            self.require(path.stat().st_size > 0, f"{label}: file is nonempty")
        return path


def mapping(value):
    return json.loads(value) if isinstance(value, str) else (value or {})


def probabilities(checks, cfg, key):
    values = mapping(cfg.get(key))
    checks.require(bool(values), f"{key} is configured")
    if not values:
        return {}
    values = {str(k): float(v) for k, v in values.items()}
    checks.require(all(v >= 0 for v in values.values()), f"{key}: nonnegative probabilities")
    checks.require(abs(sum(values.values()) - 1.0) < 1e-6, f"{key}: probabilities sum to one")
    return values


def common(checks, cfg):
    paths = cfg.get("model_paths")
    if isinstance(paths, str):
        paths = json.loads(paths)
    checks.require(isinstance(paths, list) and bool(paths), "model_paths lists local model files")
    for index, entry in enumerate(paths or []):
        if isinstance(entry, list):
            for shard in entry:
                checks.path(shard, f"model_paths[{index}]")
        elif isinstance(entry, dict):
            checks.path(entry.get("path"), f"model_paths[{index}]")
        else:
            checks.path(entry, f"model_paths[{index}]")
    tokenizer = checks.path(cfg.get("tokenizer_path"), "tokenizer_path")
    if tokenizer and tokenizer.is_dir():
        checks.require((tokenizer / "tokenizer_config.json").exists(), "tokenizer_config.json exists")
        checks.require(any((tokenizer / name).exists() for name in ("spiece.model", "tokenizer.json")), "tokenizer vocabulary exists")
    for key in ("main_dit_resume_path", "lora_checkpoint", "rgba_control_adapter_resume_path", "force_attr_resume_path"):
        checks.path(cfg.get(key), key, required=False)
    lengths = probabilities(checks, cfg, "video_len_prob")
    controls = probabilities(checks, cfg, "force_control_length_prob")
    if lengths and controls:
        max_clip = max(int(k) for k, value in lengths.items() if value > 0)
        full = cfg.get("extend_force_control_to_end", False) or all(int(k) >= max_clip for k, value in controls.items() if value > 0)
        checks.require(full, f"control covers every sampled frame, including maximum clip={max_clip}")
    probabilities(checks, cfg, "video_res_prob")
    probabilities(checks, cfg, "video_fps_downsample_prob")


def resolve_data_path(root, value):
    path = Path(str(value)).expanduser()
    if path.is_absolute():
        return path
    for base in (root, root.parent, root.parent.parent, root.parent.parent / "processing_code"):
        candidate = (base / path).resolve()
        if candidate.exists():
            return candidate
    return root / path


def control_sample(checks, path, max_clip):
    import numpy as np

    if not checks.require(path.name.endswith(".rgba.npz"), f"four-channel control file: {path.name}"):
        return
    with np.load(path, allow_pickle=False) as payload:
        version = str(payload["encoding_version"])
        checks.require(version in VERSIONS, f"control uses corrected RGBA v6/v7: {version}")
        array = payload["rgba"]
        if not checks.require(array.ndim == 4 and array.shape[-1] == 4, f"control shape [T,H,W,4]: {array.shape}"):
            return
        checks.require(array.dtype == np.float16, f"control dtype: {array.dtype} (expected float16)")
        checks.require(array.shape[0] >= max_clip, f"control frames {array.shape[0]} >= {max_clip}")
        checks.require(array.shape[1:3] == (480, 832), "control spatial size is 832x480")
        checks.require(bool(np.isfinite(array).all()), "control contains no NaN/Inf")
        valid = (array[..., 0].min() >= 0 and array[..., 0].max() <= 1
                 and array[..., 1:3].min() >= -1 and array[..., 1:3].max() <= 1
                 and array[..., 3].min() >= 0 and array[..., 3].max() <= 1)
        checks.require(bool(valid), "M/S in [0,1]; signed cos/sin in [-1,1]")


def datasets(checks, cfg, sample_data):
    roots = cfg.get("data_root", [])
    roots = [roots] if isinstance(roots, str) else roots
    checks.require(bool(roots), "data_root is configured")
    lengths = mapping(cfg.get("video_len_prob"))
    max_clip = max((int(k) for k, v in lengths.items() if float(v) > 0), default=49)
    for root_value in roots:
        root = Path(root_value).expanduser()
        checks.require(root.is_absolute(), f"dataset path resolved relative to YAML: {root}")
        metadata = checks.path(root / "labels" / "data.pkl", "dataset metadata")
        if not metadata or not metadata.is_file():
            continue
        try:
            with metadata.open("rb") as stream:
                rows = pickle.load(stream)
            checks.require(isinstance(rows, list), "metadata is a list")
            valid = [r for r in rows if isinstance(r, dict)
                     and int(r.get("video_length") or 0) >= max_clip
                     and r.get("cam_high_video_path")]
            if not checks.require(bool(valid), f"{root.name}: {len(valid)} clips can supply {max_clip} frames"):
                continue
            row = valid[0]
            checks.path(resolve_data_path(root, row["cam_high_video_path"]), "first eligible video")
            value = next((row.get(key) for key in ("force_map_six_path", "sketch_six_path", "force_map_rgba_path", "sketch_rgba_path", "force_map_path", "sketch_video_path") if row.get(key)), None)
            if value:
                control = checks.path(resolve_data_path(root, value), "first eligible control")
                if control and control.is_file():
                    control_sample(checks, control, max_clip)
            else:
                checks.require(False, "metadata has no saved RGBA control; force-free roots must contain zero controls")
            if sample_data:
                decode_sample(checks, cfg, root)
        except Exception as exc:
            checks.require(False, f"{root.name}: {type(exc).__name__}: {exc}")


def decode_sample(checks, cfg, root):
    from diffsynth.core.data.giga_basemodel_dataset_ctrl import GigaBaseModelDatasetCtrl

    with tempfile.TemporaryDirectory(prefix="physforce-preflight-") as temporary:
        dataset = GigaBaseModelDatasetCtrl(
            data_root=[str(root)], video_len_prob=mapping(cfg["video_len_prob"]),
            video_res_prob=mapping(cfg["video_res_prob"]),
            video_fps_downsample_prob=mapping(cfg["video_fps_downsample_prob"]),
            force_control_length_prob=mapping(cfg["force_control_length_prob"]),
            extend_force_control_to_end=cfg.get("extend_force_control_to_end", False),
            multi_view_prob=cfg.get("multi_view_prob", 0), long_prompt_prob=cfg.get("long_prompt_prob", 0),
            random_start=cfg.get("random_start", False), shuffle=False,
            repeat=1, max_retry=1, log_folder=temporary + os.sep,
        )
        sample = dataset[0]
        checks.require(bool(sample), f"{root.name}: real loader decoded first eligible sample")
        shapes = {key: tuple(value.shape) for key, value in sample.items() if hasattr(value, "shape")}
        print(f"[INFO] decoded tensor shapes: {shapes}")


def stage1(checks, cfg):
    checks.require(cfg.get("finetune_mode") == "lora", "Stage 1 trains LoRA only in DiT")
    checks.require(not cfg.get("trainable_models"), "Stage 1 has no full DiT trainable_models")
    checks.require(cfg.get("lora_base_model") == "dit" and int(cfg.get("lora_rank", 0)) > 0, "Stage 1 DiT LoRA is configured")
    checks.require(cfg.get("enable_rgba_control") is True and int(cfg.get("rgba_control_input_channels", 0)) == 4, "Stage 1 enables four-channel LFIE adapter")
    if "lfie_representation" in cfg:
        checks.require(cfg.get("enable_force_attr") is False, "LFIE-only ablation disables PAN uniformly")
        checks.require(cfg.get("lfie_representation") in {"factorized", "vector"}, "LFIE representation is valid")
        checks.require(cfg.get("lfie_branch") in {"dual", "adapter_only"}, "LFIE branch is valid")
        checks.require(cfg.get("lfie_injection") in {"concat", "cross_attention"}, "LFIE injection is valid")
    else:
        checks.require(cfg.get("enable_force_attr") is True and not cfg.get("force_attr_only_control", False), "Stage 1 jointly enables PAN")
    checks.require(float(cfg.get("force_attr_lambda", 0)) > 0 and cfg.get("force_attr_loss_type", "l1") == "l1", "Stage 1 PAN uses positive-weight L1 loss")
    checks.require(float(cfg.get("force_attr_direction_lambda", 0)) == 0, "PAN direction loss is disabled")
    checks.require(int(cfg.get("rgba_control_latent_channels", 0)) == 48 and int(cfg.get("force_attr_in_channels", 0)) == 48, "Wan2.2 LFIE and PAN use 48 latent channels")


def stage2(checks, cfg):
    nc = cfg.get("nft", {})
    gpus = os.environ.get("TRAIN_GPUS")
    ranks = int(os.environ.get("NUM_PROCESSES", len(gpus.split(",")) if gpus else cfg.get("training_processes", cfg.get("distributed", {}).get("num_processes", 6))))
    candidates = int(nc.get("candidates_per_rank", 1))
    groups = int(nc.get("groups_per_iteration", 0))
    checks.require((ranks, candidates, groups) == (6, 1, 2), f"Stage 2: {ranks} training ranks x {candidates} candidate = {ranks * candidates}/group; {groups} groups = {ranks * candidates * groups}/update")
    checks.path(cfg.get("main_dit_resume_path"), "Stage 2 supervised Control checkpoint")
    checks.path(cfg.get("lora_checkpoint"), "Stage 2 supervised LoRA checkpoint")
    checks.path(cfg.get("rgba_control_adapter_resume_path"), "Stage 2 LFIE adapter checkpoint")
    source = nc.get("region_mask_source", "force_attribution")
    if nc.get("use_region_reweight", False) and source == "force_attribution":
        checks.path(nc.get("force_attr_checkpoint"), "Stage 2 PAN region checkpoint")
    elif source == "ground_truth_motion":
        print("[INFO] Stage 2 GT-motion region mask does not load a PAN checkpoint")
    checks.require(source in {"ground_truth_motion", "force_attribution"}, f"region_mask_source={source}")
    checks.require(int(nc.get("num_inference_steps", 0)) == 30, "Stage 2 rollout uses 30 denoising steps")
    checks.require(float(nc.get("cfg_scale", 1.0)) == 5.0, "Stage 2 rollout CFG=5")
    local = cfg.get("reward_local_paths", {})
    checkpoints = {
        "V-JEPA 2.1": os.environ.get("WMREWARD_CHECKPOINT", local.get("vjepa_checkpoint", "models/VJEPA2.1/vjepa2_1_vitg_384.pt")),
        "V-JEPA source": os.environ.get("VJEPA_ROOT", str(ROOT / "third_party/vjepa2")),
        "VBench source": os.environ.get("VBENCH_ROOT", str(ROOT / "third_party/VBench")),
    }
    cache = Path(local.get("vbench_cache", os.environ.get("PHYSFORCE_VBENCH_CACHE", "cache/vbench")))
    dino = Path(os.environ.get("PHYSFORCE_DINO_MODEL_ROOT", cache / "dino_model"))
    raft = Path(os.environ.get("PHYSFORCE_RAFT_MODEL_ROOT", cache / "raft_model/models"))
    checkpoints.update({
        "AMT config": Path(checkpoints["VBench source"]) / "vbench/third_party/amt/cfgs/AMT-S.yaml",
        "AMT checkpoint": cache / "amt_model/amt-s.pth",
        "Aesthetic checkpoint": cache / "aesthetic_model/emb_reader/sa_0_4_vit_l_14_linear.pth",
        "CLIP-L checkpoint": local.get("clip_l_checkpoint", os.environ.get("PHYSFORCE_CLIP_L_CHECKPOINT", "cache/clip/ViT-L-14.pt")),
        "CLIP-B checkpoint": os.environ.get("PHYSFORCE_CLIP_B_CHECKPOINT", cache / "clip_model/ViT-B-32.pt"),
        "DINO source": dino / "facebookresearch_dino_main" / "hubconf.py",
        "DINO checkpoint": dino / "dino_vitbase16_pretrain.pth",
        "RAFT checkpoint": raft / "raft-things.pth",
        "MUSIQ checkpoint": cache / "pyiqa_model/musiq_spaq_ckpt-358bb6af.pth",
    })
    for label, path in checkpoints.items():
        checks.path(path, label)
    print("[INFO] Reward dependency files checked locally; no HTTP service or GPU was started")


def import_check(checks, stage):
    modules = ["diffsynth"]
    modules += [f"physforce.training.stage{n}" for n in (1, 2) if stage in (str(n), "all")]
    for name in modules:
        try:
            module = importlib.import_module(name)
            source = Path(module.__file__).resolve()
            checks.require(source.is_relative_to(ROOT), f"import {name} resolves inside PhysForce: {source}")
        except Exception as exc:
            checks.require(False, f"import {name}: {type(exc).__name__}: {exc}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("1", "2", "all"), default="all")
    parser.add_argument("--config", type=Path, help="Override one stage config (requires --stage 1 or 2)")
    parser.add_argument("--import-check", action="store_true", help="Import training modules using this Python environment, without constructing models")
    parser.add_argument("--sample-data", action="store_true", help="Decode the real loader's first eligible sample of every dataset root")
    args = parser.parse_args()
    if args.config and args.stage == "all":
        parser.error("--config requires --stage 1 or --stage 2")
    checks = Checks()
    try:
        import yaml
    except ImportError:
        print("[ERROR] PyYAML is unavailable; run this script in the training environment")
        return 1
    for number, filename in (("1", "stage1_lfie_pan_lora.yaml"), ("2", "stage2_parl.yaml")):
        if args.stage not in (number, "all"):
            continue
        config = args.config or ROOT / "configs" / filename
        print(f"\nStage {number}: {config}")
        try:
            from physforce.config import load_training_config
            cfg = load_training_config(config)
            common(checks, cfg)
            (stage1 if number == "1" else stage2)(checks, cfg)
            datasets(checks, cfg, args.sample_data)
        except Exception as exc:
            checks.require(False, f"config check failed: {type(exc).__name__}: {exc}")
    if args.import_check:
        import_check(checks, args.stage)
    print(f"\nPreflight: {checks.errors} error(s), {checks.warnings} warning(s)")
    return 1 if checks.errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
