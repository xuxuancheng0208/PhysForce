#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import pickle
from pathlib import Path

from physforce.checkpoints import resolve_nft_checkpoint


def arguments():
    default_base = os.environ.get("PHYSFORCE_MODEL_ROOT")
    default_base_dir = (
        Path(default_base) / "Wan2.2-Fun-5B-Control" if default_base else None
    )
    p = argparse.ArgumentParser()
    p.add_argument("--base-model-dir", type=Path, default=default_base_dir)
    p.add_argument("--force-base-checkpoint", type=Path)
    p.add_argument("--stage1-dir", type=Path, default=None)
    p.add_argument("--sft-lora", type=Path)
    p.add_argument("--lfie-adapter", type=Path)
    p.add_argument("--pan-head", type=Path)
    nft = p.add_mutually_exclusive_group()
    nft.add_argument("--stage2-dir", type=Path, default=None)
    nft.add_argument("--nft-checkpoint", type=Path, default=None)
    p.add_argument("--image", type=Path, default=None)
    p.add_argument("--prompt", type=str, default=None)
    p.add_argument("--control-rgba", type=Path, default=None)
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--pan-output", type=Path, default=None)
    p.add_argument("--dataset-root", type=Path, default=None)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--seeds", type=int, nargs="+", default=None)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--limit-cases", type=int, default=None)
    p.add_argument("--negative-prompt", default="")
    p.add_argument("--frames", type=int, help="Default 81 for GT80, 49 otherwise")
    p.add_argument("--width", type=int, default=832)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--cfg", type=float, default=5.0)
    p.add_argument("--flow-shift", type=float, default=5.0)
    p.add_argument("--fps", type=float, help="Override output FPS; default 24 for GT80")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda")
    p.add_argument("--pan-k", type=int, default=1)
    p.add_argument("--preserve-control-length", action="store_true")
    p.add_argument("--check-only", action="store_true", help="Validate checkpoint files and selected force controls without generation")
    args = p.parse_args()
    if args.base_model_dir is None:
        p.error("--base-model-dir (or PHYSFORCE_MODEL_ROOT) is required")
    is_batch = args.dataset_root is not None
    is_single = args.image is not None or args.output is not None
    if is_batch == is_single:
        p.error("Specify either single-case (--image, --prompt, --output) or batch (--dataset-root, --output-dir)")
    if is_single and (args.image is None or args.prompt is None or args.output is None):
        p.error("Single-case inference requires --image, --prompt, and --output")
    if is_batch and args.output_dir is None:
        p.error("Batch dataset inference requires --output-dir")
    is_gt80 = is_batch and args.dataset_root.expanduser().resolve().name.lower() == "physiq_gt_80"
    if args.frames is None:
        args.frames = 81 if is_gt80 else 49
    if args.fps is None:
        args.fps = 24.0 if is_gt80 else 16.0 if is_single else None
    return args


def find_file(root, names):
    if root is None:
        raise FileNotFoundError(f"Checkpoint path is not configured for {names}")
    if root.is_file():
        return root
    for name in names:
        path = root / name
        if path.is_file():
            return path
    raise FileNotFoundError(f"None of {names} exists below {root}")


def find_optional_file(root, names):
    if root is None or root.is_file():
        return None
    for name in names:
        path = root / name
        if path.is_file():
            return path
    return None


def resolve_files(a):
    def stage1_file(override, env, names):
        if override is not None:
            return override
        if a.stage1_dir is not None:
            return find_file(a.stage1_dir, names)
        if os.environ.get(env):
            return Path(os.environ[env]).expanduser()
        raise FileNotFoundError(f"Set {env} or provide --stage1-dir with one of {names}")

    sft_path = stage1_file(
        a.sft_lora,
        "PHYSFORCE_SFT_LORA",
        [
            "dit_lora_step4600.safetensors",
            "step-4600.safetensors",
            "sft_lora.safetensors",
        ],
    )
    lfie_path = stage1_file(
        a.lfie_adapter,
        "PHYSFORCE_SFT_ADAPTER",
        [
            "rgba_control_adapter.pt",
            "rgba_control_adapter_step4600.pt",
            "extra_modules/rgba_control_adapter/step-4600.pt",
        ],
    )
    pan_path = None
    if a.pan_output:
        pan_path = stage1_file(
            a.pan_head,
            "PHYSFORCE_PAN_HEAD",
            [
                "force_attr_head.pt",
                "force_attr_head_step4600.pt",
                "extra_modules/force_attr_head/step-4600.pt",
            ],
        )
    nft_source = a.nft_checkpoint or a.stage2_dir
    nft_path = resolve_nft_checkpoint(nft_source) if nft_source else None
    dit_path = a.force_base_checkpoint or find_optional_file(
        a.stage1_dir,
        ["main_dit_step4600.safetensors", "main_dit.safetensors"],
    )
    if dit_path is None and os.environ.get("PHYSFORCE_INIT_DIT"):
        dit_path = Path(os.environ["PHYSFORCE_INIT_DIT"]).expanduser()
    if dit_path is None:
        if nft_path is not None:
            raise ValueError(
                "Stage 2 requires the DiT used for Stage 1. Set "
                "--force-base-checkpoint or include main_dit_step4600.safetensors in --stage1-dir."
            )
        dit_path = find_file(a.base_model_dir, ["diffusion_pytorch_model.safetensors"])
    return {
        "dit": dit_path,
        "t5": find_file(a.base_model_dir, ["models_t5_umt5-xxl-enc-bf16.pth"]),
        "vae": find_file(a.base_model_dir, ["Wan2.2_VAE.pth"]),
        "tokenizer": a.base_model_dir / "google" / "umt5-xxl",
        "sft": sft_path,
        "lfie": lfie_path,
        "pan": pan_path,
        "nft": nft_path,
    }


def strip_prefix(state, name):
    out = {}
    for key, value in state.items():
        for prefix in (f"module.{name}.", f"{name}.", "module."):
            if key.startswith(prefix):
                key = key[len(prefix):]
                break
        out[key] = value
    return out


def inspect_weights(files):
    import torch
    from safetensors import safe_open

    for key, path in files.items():
        if path is not None and not path.exists():
            raise FileNotFoundError(f"{key}: {path}")
    with safe_open(str(files["dit"]), framework="pt", device="cpu") as f:
        keys = f.keys()
        if "blocks.0.self_attn.q.weight" not in keys:
            raise ValueError(f"Invalid Wan2.2 Control DiT checkpoint: {files['dit']}")
    with safe_open(str(files["sft"]), framework="pt", device="cpu") as f:
        lora_keys = [k for k in f.keys() if ".lora_A." in k or ".lora_B." in k]
        if len(lora_keys) != 360:
            raise ValueError(f"Stage 1 requires 360 LoRA tensors, got {len(lora_keys)}")
        for key in lora_keys:
            shape = f.get_slice(key).get_shape()
            rank = shape[0] if ".lora_A." in key else shape[1]
            if rank != 64:
                raise ValueError(f"Stage 1 requires rank 64: {key} {shape}")
    if files["nft"]:
        with safe_open(str(files["nft"]), framework="pt", device="cpu") as f:
            keys = f.keys()
            current = [k for k in keys if ".current_A." in k or ".current_B." in k]
            if len(current) != 480:
                raise ValueError("Stage 2 NFT checkpoint lacks complete current-policy weights")
    state = torch.load(files["lfie"], map_location="cpu", weights_only=True)
    if "state_dict" in state:
        state = state["state_dict"]
    state = strip_prefix(state, "rgba_control_adapter")
    if tuple(state["proj_in.weight"].shape) != (32, 4, 3, 3, 3):
        raise ValueError("LFIE adapter must have 4 input channels and hidden dim 32")
    if tuple(state["proj_out.weight"].shape) != (48, 32, 1, 1, 1):
        raise ValueError("LFIE adapter must output 48 Wan2.2 latent channels")
    return state


def write_video(frames, path, fps):
    import imageio.v2 as imageio
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(
        str(path),
        fps=fps,
        codec="libx264",
        quality=8,
        macro_block_size=1,
        pixelformat="yuv420p",
    ) as writer:
        for frame in frames:
            writer.append_data(np.asarray(frame.convert("RGB")))


def resolve_dataset_path(root: Path, value: str) -> Path:
    candidate = Path(str(value)).expanduser()
    if candidate.is_absolute():
        return candidate
    for base in (root, root.parent, root.parent.parent, root.parent.parent / "processing_code"):
        resolved = (base / candidate).resolve()
        if resolved.exists():
            return resolved
    return (root / candidate).resolve()


def resolve_batch_control_path(root, row, case_idx):
    fields = (
        "force_map_rgba_path",
        "sketch_rgba_path",
        "force_map_path",
        "force_map_six_path",
        "sketch_six_path",
        "sketch_video_path",
    )
    tried = []
    for key in fields:
        value = row.get(key)
        if not value:
            continue
        path = resolve_dataset_path(root, value)
        if path.suffix.lower() == ".npz" and path.is_file():
            return path
        tried.append(f"{key}={path}")
    if not tried:
        raise ValueError(
            f"Case {case_idx:05d} has no force control path in {root / 'labels/data.pkl'}. "
            "Provide a canonical RGBA .npz, including an explicit zero control for force-free cases."
        )
    raise FileNotFoundError(
        f"Case {case_idx:05d} has no existing RGBA .npz force control. Tried: {', '.join(tried)}"
    )


def extract_prompt(row: dict) -> str:
    for key in ("short-prompt", "long-prompt", "prompt"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
        if isinstance(val, dict):
            for sub in ("description", "caption", "prompt"):
                text = val.get(sub)
                if isinstance(text, str) and text.strip():
                    return text.strip()
            for item in val.values():
                if isinstance(item, dict):
                    for sub in ("description", "caption", "prompt"):
                        text = item.get(sub)
                        if isinstance(text, str) and text.strip():
                            return text.strip()
    return ""


def load_first_frame(media_path: Path, width: int, height: int):
    import cv2
    from PIL import Image

    if media_path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
        img = Image.open(media_path).convert("RGB")
    else:
        cap = cv2.VideoCapture(str(media_path))
        ok, frame_bgr = cap.read()
        cap.release()
        if not ok or frame_bgr is None:
            raise RuntimeError(f"Unable to read first frame from {media_path}")
        img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    if img.size != (width, height):
        img = img.resize((width, height), Image.Resampling.BICUBIC)
    return img


def build_pipeline(a, files, lfie_state):
    import torch
    from peft import LoraConfig, inject_adapter_in_model
    from safetensors.torch import load_file
    from diffsynth.core.loader.file import load_state_dict
    from diffsynth.pipelines.wan_video import (
        ModelConfig,
        RGBAControlLatentAdapter,
        WanVideoPipeline,
    )
    from diffsynth.utils.lora.general import GeneralLoRALoader
    from physforce.nft import inject_and_load_current_policy

    if a.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("Generation requires a CUDA GPU with BF16 support")
    dtype = torch.bfloat16
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=dtype,
        device=a.device,
        model_configs=[
            ModelConfig(path=str(files[k]), skip_download=True)
            for k in ("dit", "t5", "vae")
        ],
        tokenizer_config=ModelConfig(path=str(files["tokenizer"]), skip_download=True),
        redirect_common_files=False,
    )
    sft = load_state_dict(str(files["sft"]))
    converted = GeneralLoRALoader().convert_state_dict(sft)
    modules = dict(pipe.dit.named_modules())
    targets = [
        key.removesuffix(".lora_A.weight")
        for key in converted
        if key.endswith(".lora_A.weight")
    ]
    for name in targets:
        if name not in modules or not isinstance(modules[name], torch.nn.Linear):
            raise RuntimeError(f"Unmatched Stage 1 LoRA target: {name}")
    if len(targets) != 180:
        raise RuntimeError(f"Expected 180 Stage 1 target layers, got {len(targets)}")
    pipe.dit = inject_adapter_in_model(
        LoraConfig(r=64, lora_alpha=64, target_modules=targets),
        pipe.dit,
    )
    mapped_sft = {}
    for key, value in converted.items():
        peft_key = key.replace(".lora_A.weight", ".lora_A.default.weight").replace(
            ".lora_B.weight", ".lora_B.default.weight"
        )
        mapped_sft[peft_key] = value
    load_res = pipe.dit.load_state_dict(mapped_sft, strict=False)
    if load_res.unexpected_keys:
        raise RuntimeError(f"Unexpected Stage 1 LoRA keys: {load_res.unexpected_keys[:5]}")
    missing_lora = [k for k in load_res.missing_keys if ".lora_" in k]
    if missing_lora:
        raise RuntimeError(f"Missing Stage 1 LoRA keys: {missing_lora[:5]}")
    for name, param in pipe.dit.named_parameters():
        if ".lora_" in name:
            param.data = param.data.to(dtype=dtype)
    pipe.dit.requires_grad_(False)
    del sft, converted, mapped_sft
    if files["nft"]:
        count = inject_and_load_current_policy(
            pipe.dit, load_file(str(files["nft"])), rank=32, alpha=64.0
        )
        print(f"Loaded Stage 2 current policy into {count} layers: {files['nft']}", flush=True)
    adapter = RGBAControlLatentAdapter(latent_channels=48, hidden_dim=32, input_channels=4)
    adapter.load_state_dict(lfie_state, strict=True)
    pipe.rgba_control_adapter = adapter.to(device=a.device, dtype=dtype).eval()
    pipe.rgba_control_enabled = True
    pipe.dit.eval()
    return pipe


def generate_clip(pipe, a, image, prompt, control, seed):
    import torch

    with torch.inference_mode():
        frames = pipe(
            prompt=prompt,
            negative_prompt=a.negative_prompt,
            reference_image=image,
            control_video=control,
            num_frames=a.frames,
            width=a.width,
            height=a.height,
            num_inference_steps=a.steps,
            cfg_scale=a.cfg,
            sigma_shift=a.flow_shift,
            seed=int(seed),
            tiled=True,
        )
    if isinstance(frames, tuple):
        frames = frames[0]
    if isinstance(frames[0], list):
        frames = frames[0]
    if len(frames) != a.frames:
        raise RuntimeError(f"Expected {a.frames} output frames, got {len(frames)}")
    return frames


def run_single(a, files, lfie_state):
    from PIL import Image
    from physforce.control_io import load_control

    image = Image.open(a.image).convert("RGB").resize(
        (a.width, a.height), Image.Resampling.BICUBIC
    )
    control, control_info = load_control(
        a.control_rgba,
        a.frames,
        a.height,
        a.width,
        extend=not a.preserve_control_length,
    )
    print(
        json.dumps(
            {
                "files": {k: str(v) if v else None for k, v in files.items()},
                "control": control_info,
                "steps": a.steps,
                "cfg": a.cfg,
            },
            indent=2,
        )
    )
    if a.check_only:
        return
    pipe = build_pipeline(a, files, lfie_state)
    frames = generate_clip(pipe, a, image, a.prompt, control, a.seed)
    write_video(frames, a.output, a.fps)
    if a.pan_output:
        import numpy as np
        from physforce.pan_visualization import predict_pan_frames

        pan_frames, raw = predict_pan_frames(pipe, files["pan"], frames, k=a.pan_k)
        write_video(pan_frames, a.pan_output, a.fps)
        np.savez_compressed(a.pan_output.with_suffix(".npz"), **raw)
    metadata = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    metadata["control_alignment"] = control_info
    metadata["stage2_policy_branch"] = "current" if files["nft"] else None
    metadata["stage2_checkpoint"] = str(files["nft"]) if files["nft"] else None
    a.output.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Saved {a.output}")


def run_dataset(a, files, lfie_state):
    from physforce.control_io import load_control

    root = a.dataset_root.expanduser().resolve()
    rows = pickle.loads((root / "labels" / "data.pkl").read_bytes())
    if a.limit_cases is not None:
        rows = rows[: a.limit_cases]
    seeds = a.seeds if a.seeds else [a.seed]
    selected = [
        (idx, row, resolve_batch_control_path(root, row, idx))
        for idx, row in enumerate(rows)
        if idx % a.num_shards == a.shard_index
    ]
    print(
        json.dumps(
            {
                "dataset_root": str(root),
                "cases_selected": len(selected),
                "seeds": seeds,
                "steps": a.steps,
                "cfg": a.cfg,
            },
            indent=2,
        )
    )
    pipe = None if a.check_only else build_pipeline(a, files, lfie_state)
    for case_idx, row, ctrl_path in selected:
        try:
            control, info = load_control(
                ctrl_path,
                a.frames,
                a.height,
                a.width,
                extend=not a.preserve_control_length,
            )
        except Exception as error:
            raise ValueError(f"Case {case_idx:05d} could not load force control {ctrl_path}: {error}") from error
        print(
            f"Case {case_idx:05d} loaded {ctrl_path} "
            f"({info['active_frames_after']}/{a.frames} active control frames)",
            flush=True,
        )
        if a.check_only:
            continue
        media_rel = row.get("first_frame_path") or row.get("cam_high_video_path")
        if not media_rel:
            raise KeyError(f"Case {case_idx} is missing first_frame_path/cam_high_video_path")
        image = load_first_frame(resolve_dataset_path(root, media_rel), a.width, a.height)
        prompt = extract_prompt(row)
        fps = a.fps if a.fps is not None else float(row.get("fps") or 16.0)
        for s in seeds:
            out_mp4 = (
                a.output_dir
                / f"case_{case_idx:05d}"
                / f"seed_{int(s):010d}"
                / "gen"
                / "ep.mp4"
            )
            frames = generate_clip(pipe, a, image, prompt, control, s)
            write_video(frames, out_mp4, fps)
            print(f"Saved {out_mp4}", flush=True)


def main():
    a = arguments()
    if a.width % 32 or a.height % 32 or a.frames < 5 or (a.frames - 1) % 4:
        raise ValueError("Wan2.2 requires width/height divisible by 32 and frames = 4n + 1")
    if a.steps < 1 or (a.fps is not None and a.fps <= 0):
        raise ValueError("--steps and --fps must be positive")
    if a.num_shards < 1 or not 0 <= a.shard_index < a.num_shards:
        raise ValueError("0 <= --shard-index < --num-shards is required")
    if a.pan_output and a.output and a.pan_output.resolve() == a.output.resolve():
        raise ValueError("--pan-output must not overwrite --output")
    files = resolve_files(a)
    lfie_state = inspect_weights(files)
    if a.dataset_root is not None:
        run_dataset(a, files, lfie_state)
    else:
        run_single(a, files, lfie_state)


if __name__ == "__main__":
    main()
