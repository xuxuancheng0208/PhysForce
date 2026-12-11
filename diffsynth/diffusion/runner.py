import os
import torch
import io
import contextlib
import json
import pickle
import csv
import cv2
import numpy as np
import imageio.v2 as imageio
from tqdm import tqdm
from accelerate import Accelerator
from .training_module import DiffusionTrainingModule
from .logger import ModelLogger
from PIL import Image
import wandb
from datetime import datetime
from .came_8bit import CAME8Bit
from prettytable import PrettyTable
from safetensors.torch import save_file
from transformers import get_cosine_schedule_with_warmup

class CPUEMA:
    def __init__(self, params, decay=0.999):
        self.decay = decay
        self.shadow_params = [
            p.detach().cpu().clone()
            for p in params
            if p.requires_grad
        ]

    @torch.no_grad()
    def step(self, params):
        params = [p for p in params if p.requires_grad]
        for s, p in zip(self.shadow_params, params):
            p_cpu = p.detach().cpu()
            s.mul_(self.decay).add_(p_cpu, alpha=1.0 - self.decay)

    def state_dict(self):
        return {
            "decay": self.decay,
            "shadow_params": self.shadow_params,
        }

    def load_state_dict(self, state_dict):
        self.decay = state_dict["decay"]
        self.shadow_params = state_dict["shadow_params"]


class LocalLossLogger:
    def __init__(self, output_path: str, ema_alpha: float = 0.9, save_every: int = 20):
        self.ema_alpha = float(ema_alpha)
        self.save_every = int(max(1, save_every))
        self.steps = []
        self.loss_raw = []
        self.loss_ema = []

        self.save_dir = os.path.join(output_path, "local_metrics")
        os.makedirs(self.save_dir, exist_ok=True)
        self.csv_path = os.path.join(self.save_dir, "train_loss.csv")
        self.png_path = os.path.join(self.save_dir, "train_loss_curve.png")

        with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["step", "loss_raw", "loss_ema_0p9"])

    def update(self, step: int, loss_value: float):
        loss_value = float(loss_value)
        if len(self.loss_ema) == 0:
            ema = loss_value
        else:
            ema = self.ema_alpha * self.loss_ema[-1] + (1.0 - self.ema_alpha) * loss_value

        self.steps.append(int(step))
        self.loss_raw.append(loss_value)
        self.loss_ema.append(float(ema))

        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([int(step), loss_value, float(ema)])

        if len(self.steps) % self.save_every == 0:
            self._save_plot()

    def _save_plot(self):
        if len(self.steps) == 0:
            return
        try:
            import matplotlib.pyplot as plt
        except Exception as e:
            print(f"⚠️ skip local loss plot (matplotlib unavailable): {repr(e)}", flush=True)
            return

        plt.figure(figsize=(10, 5))
        plt.plot(self.steps, self.loss_raw, label="loss_raw", alpha=0.35, linewidth=1.0)
        plt.plot(self.steps, self.loss_ema, label=f"loss_ema_{self.ema_alpha:.1f}", linewidth=2.0)
        plt.xlabel("global_step")
        plt.ylabel("loss")
        plt.title("Training Loss Curve")
        plt.grid(True, alpha=0.2)
        plt.legend()
        plt.tight_layout()
        plt.savefig(self.png_path, dpi=150)
        plt.close()

    def finalize(self):
        self._save_plot()
        print(
            f"📉 local loss logs saved: csv={self.csv_path}, plot={self.png_path}",
            flush=True,
        )

def _get_trainable_params(model,accelerator):
    with contextlib.redirect_stdout(io.StringIO()):
        trainable = model.trainable_modules()

    params = []

    if isinstance(trainable, torch.nn.Module):
        params = list(trainable.parameters())

    elif isinstance(trainable, (list, tuple)):
        for x in trainable:
            if isinstance(x, torch.nn.Parameter):
                params.append(x)
            elif isinstance(x, torch.nn.Module):
                params.extend(list(x.parameters()))
            else:
                try:
                    params.extend(list(x.parameters()))
                except Exception:
                    pass

    else:
        try:
            params = list(trainable)
        except Exception:
            params = list(model.parameters())

    table = PrettyTable()
    table.field_names = ["Module Name", "Shape", "Trainable", "Dtype", "Device"]
    table.align["Module Name"] = "l"
    table.align["Shape"] = "c"
    table.align["Trainable"] = "c"

    total_train = 0
    total_all = 0

    for name, param in model.named_parameters():
        total_all += param.numel()
        if param.requires_grad:
            total_train += param.numel()
            table.add_row([
                name[:60],
                str(tuple(param.shape)),
                "✅ YES",
                str(param.dtype).split(".")[-1],
                str(param.device),
            ])
    
    if accelerator.is_main_process:
        info_table = PrettyTable()
        info_table.field_names = ["Total Parameters", "Trainable Parameters", "Ratio"]
        info_table.add_row([
            f"{total_all:,}",
            f"{total_train:,}",
            f"{total_train / total_all * 100:.4f}%" if total_all > 0 else "0.0000%",
        ])

        print("\n" + "=" * 80)
        print("📦  TRAINABLE PARAMETERS LIST")
        print("=" * 80)
        print(table)
        print("\n📊  SUMMARY")
        print(info_table)
        print("=" * 80 + "\n")

    return params


def _pick_prompt_from_meta(meta: dict) -> str:
    def _extract(prompt_dict, key):
        if prompt_dict is None:
            return ""
        if isinstance(prompt_dict, str):
            return prompt_dict
        if isinstance(prompt_dict, dict):
            for _, item in prompt_dict.items():
                if isinstance(item, str):
                    return item
                if isinstance(item, dict):
                    if key in item and isinstance(item.get(key), str):
                        return item.get(key, "")
                    if "caption" in item and isinstance(item.get("caption"), str):
                        return item.get("caption", "")
                    if "description" in item and isinstance(item.get("description"), str):
                        return item.get("description", "")
        return ""

    long_prompt = meta.get("long_prompt", None)
    if long_prompt is None:
        long_prompt = meta.get("long-prompt", {})
    short_prompt = meta.get("short_prompt", None)
    if short_prompt is None:
        short_prompt = meta.get("short-prompt", {})

    return (
        _extract(long_prompt, "caption")
        or _extract(short_prompt, "description")
        or str(meta.get("prompt", "") or "")
    )


def _read_video_pil_frames(video_path: str, max_frames: int):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    frames = []
    while len(frames) < max_frames:
        ok, bgr = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        frames.append(Image.fromarray(rgb))
    cap.release()
    if len(frames) == 0:
        raise RuntimeError(f"No frames read from: {video_path}")
    return frames


def _read_control_input(
    control_path: str,
    max_frames: int,
    target_height: int,
    target_width: int,
):
    if not control_path.endswith(".npz"):
        frames = _read_video_pil_frames(control_path, max_frames=max_frames)
        frames = [frame.resize((target_width, target_height)) for frame in frames]
        return frames, frames

    with np.load(control_path, allow_pickle=False) as payload:
        version = str(payload["encoding_version"])
        supported = {
            "localized_force_rgba_signed_v4",
            "localized_force_rgba_signed_v5_image_y",
            "localized_force_rgba_signed_v6_exact_resize",
            "localized_force_rgba_signed_v7_early_acceleration",
        }
        if version not in supported:
            raise ValueError(
                "Unexpected RGBA force version: "
                f"{version!r}, supported={tuple(sorted(supported))}, "
                f"path={control_path}"
            )
        rgba = np.ascontiguousarray(payload["rgba"][:max_frames])
        if version == "localized_force_rgba_signed_v4":
            rgba[..., 2] *= -1
    if rgba.ndim != 4 or rgba.shape[-1] != 4:
        raise ValueError(f"Expected [T,H,W,4], got {rgba.shape}: {control_path}")
    source_height, source_width = rgba.shape[1:3]
    if source_width * target_height != source_height * target_width:
        raise ValueError(
            "RGBA control can only be resized with a uniform scale after its "
            "canonical exact-resize projection: "
            f"source={source_width}x{source_height}, "
            f"target={target_width}x{target_height}, path={control_path}"
        )
    if rgba.shape[1:3] != (target_height, target_width):
        resized = np.empty(
            (rgba.shape[0], target_height, target_width, 4), dtype=np.float16
        )
        for i, frame in enumerate(rgba):
            resized[i] = cv2.resize(
                frame.astype(np.float32),
                (target_width, target_height),
                interpolation=cv2.INTER_AREA,
            ).astype(np.float16)
        rgba = resized

    previews = []
    for frame in rgba:
        valid = frame[..., 0] > 0
        rgb = np.zeros((target_height, target_width, 3), dtype=np.uint8)
        rgb[..., 0] = np.rint(np.clip(frame[..., 0], 0, 1) * 255).astype(np.uint8)
        cos_vis = np.rint((np.clip(frame[..., 1], -1, 1) + 1) * 127.5).astype(np.uint8)
        sin_vis = np.rint((np.clip(frame[..., 2], -1, 1) + 1) * 127.5).astype(np.uint8)
        rgb[..., 1][valid] = cos_vis[valid]
        rgb[..., 2][valid] = sin_vis[valid]
        previews.append(Image.fromarray(rgb))
    tensor = torch.from_numpy(rgba).permute(3, 0, 1, 2).contiguous()
    return tensor, previews


def _control_length(control) -> int:
    if torch.is_tensor(control):
        return int(control.shape[1])
    return len(control)


def _slice_control(control, num_frames: int):
    if torch.is_tensor(control):
        return control[:, :num_frames].contiguous()
    return control[:num_frames]


def _save_pil_video(frames: list[Image.Image], save_path: str, fps: int = 10):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    arr = [np.array(f.convert("RGB")) for f in frames]
    imageio.mimsave(save_path, arr, fps=fps)


def _normalize_pipe_output_to_pil_list(video_gen):
    if isinstance(video_gen, tuple):
        frames = video_gen[0]
    else:
        frames = video_gen

    if isinstance(frames, list) and len(frames) > 0 and isinstance(frames[0], list):
        frames = frames[0]

    if isinstance(frames, tuple):
        frames = list(frames)
    if not isinstance(frames, list):
        frames = [frames]

    out = []
    for x in frames:
        if isinstance(x, Image.Image):
            out.append(x.convert("RGB"))
        else:
            arr = np.asarray(x)
            if arr.ndim != 3:
                continue
            out.append(Image.fromarray(arr.astype(np.uint8)).convert("RGB"))
    return out


def _build_force_test_cases(dataset):
    if not hasattr(dataset, "meta_list"):
        return []
    target_types = {
        "balls_6k": None,
        "dominos_3k": None,
        "plants_3k": None,
    }
    for meta in dataset.meta_list:
        cam_path = str(meta.get("cam_high_video_path", ""))
        for k in list(target_types.keys()):
            if target_types[k] is None and k in cam_path:
                ctrl_path = meta.get("force_map_path", "") or meta.get("sketch_video_path", "")
                if not ctrl_path:
                    continue
                target_types[k] = {
                    "case_type": k,
                    "cam_high_video_path": cam_path,
                    "control_video_path": ctrl_path,
                    "prompt": _pick_prompt_from_meta(meta),
                }
                break
        if all(v is not None for v in target_types.values()):
            break
    return [v for v in target_types.values() if v is not None]


def _build_val_case_from_root(case_root: str):
    pkl_path = os.path.join(case_root, "labels", "data.pkl")
    if not os.path.exists(pkl_path):
        return None
    with open(pkl_path, "rb") as f:
        meta_list = pickle.load(f)
    if not isinstance(meta_list, list) or len(meta_list) == 0:
        return None
    meta = meta_list[0]
    gt_path = str(meta.get("cam_high_video_path", "") or "")
    ctrl_path = (
        str(meta.get("force_map_path", "") or "")
        or str(meta.get("sketch_video_path", "") or "")
        or str(meta.get("sketch_overlay_video_path", "") or "")
    )
    if not gt_path or not ctrl_path:
        return None
    return {
        "case_name": os.path.basename(case_root.rstrip("/")),
        "cam_high_video_path": gt_path,
        "control_video_path": ctrl_path,
        "prompt": _pick_prompt_from_meta(meta),
    }


@torch.no_grad()
def _run_sync_valset_inference_on_rank(accelerator: Accelerator, model, output_path: str, step: int, args):
    val_root = str(getattr(args, "sync_valset_root", "") or "")
    if not os.path.isdir(val_root):
        raise RuntimeError(f"sync_valset_root not found: {val_root}")

    case_roots = sorted(
        p for p in [os.path.join(val_root, name) for name in os.listdir(val_root)]
        if os.path.isdir(p) and os.path.basename(p).startswith("case_")
    )
    if len(case_roots) == 0:
        raise RuntimeError(f"No case_* found under sync_valset_root={val_root}")

    rank = int(accelerator.process_index)
    world = int(accelerator.num_processes)
    case_root = case_roots[rank % len(case_roots)]
    case = _build_val_case_from_root(case_root)
    if case is None:
        raise RuntimeError(f"Invalid case metadata under: {case_root}")

    num_frames = int(getattr(args, "sync_val_num_frames", 49))
    num_inference_steps = int(getattr(args, "sync_val_infer_steps", 15))
    save_fps = int(getattr(args, "sync_val_save_fps", 10))
    seed = int(getattr(args, "sync_val_seed", 1))

    unwrapped_model = accelerator.unwrap_model(model)
    pipe = getattr(unwrapped_model, "pipe", None)
    if pipe is None:
        raise RuntimeError("Model has no pipe for sync val inference.")

    gt_frames = _read_video_pil_frames(case["cam_high_video_path"], max_frames=num_frames)
    h, w = gt_frames[0].size[1], gt_frames[0].size[0]
    ctrl_frames, ctrl_preview = _read_control_input(
        case["control_video_path"], num_frames, h, w
    )
    nf = min(len(gt_frames), _control_length(ctrl_frames), num_frames)
    gt_frames = gt_frames[:nf]
    ctrl_frames = _slice_control(ctrl_frames, nf)
    ctrl_preview = ctrl_preview[:nf]
    prompt = case.get("prompt", "") or f"{case['case_name']} physics scene"

    video_gen = pipe(
        prompt=prompt,
        negative_prompt="",
        reference_image=gt_frames[0],
        control_video=ctrl_frames,
        num_frames=nf,
        height=h,
        width=w,
        seed=seed,
        tiled=True,
        num_inference_steps=num_inference_steps,
    )
    gen_frames = _normalize_pipe_output_to_pil_list(video_gen)[:nf]
    if len(gen_frames) == 0:
        raise RuntimeError(f"No valid generated frames for rank={rank}, case={case['case_name']}")

    base_dir = os.path.join(output_path, "periodic_eval_sync", f"step-{step:06d}", f"rank-{rank:02d}_{case['case_name']}")
    os.makedirs(base_dir, exist_ok=True)
    gt_path = os.path.join(base_dir, "gt.mp4")
    ctrl_path = os.path.join(base_dir, "ctrl.mp4")
    gen_path = os.path.join(base_dir, "gen.mp4")
    _save_pil_video(gt_frames, gt_path, fps=save_fps)
    _save_pil_video(ctrl_preview, ctrl_path, fps=save_fps)
    _save_pil_video(gen_frames, gen_path, fps=save_fps)
    with open(os.path.join(base_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "rank": rank,
                "world_size": world,
                "case_root": case_root,
                "case_name": case["case_name"],
                "prompt": prompt,
                "gt_path": gt_path,
                "control_path": ctrl_path,
                "gen_path": gen_path,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(
        f"🎬 sync val infer done | step={step} rank={rank}/{world} case={case['case_name']}",
        flush=True,
    )

    try:
        pipe.scheduler.set_timesteps(1000, training=True)
    except Exception:
        pass


def _save_attr_visualization(model, output_path: str, step: int):
    pipe = getattr(model, "pipe", None)
    debug = getattr(pipe, "_last_attr_debug", None) if pipe is not None else None
    if not isinstance(debug, dict):
        return

    attr_feat = debug.get("mask1_feat", None)
    target_delta = debug.get("target_delta", None)
    if not (torch.is_tensor(attr_feat) and torch.is_tensor(target_delta)):
        return
    if attr_feat.ndim != 5 or target_delta.ndim != 5:
        return

    pred_energy = torch.linalg.vector_norm(attr_feat[0].float(), ord=2, dim=1).numpy()
    target_energy = torch.linalg.vector_norm(target_delta[0].float(), ord=2, dim=1).numpy()
    n = min(pred_energy.shape[0], target_energy.shape[0], 8)
    if n <= 0:
        return
    pred_energy = pred_energy[:n]
    target_energy = target_energy[:n]

    joint = np.concatenate([pred_energy.reshape(-1), target_energy.reshape(-1)])
    finite = joint[np.isfinite(joint)]
    if finite.size == 0:
        return
    scale_low = float(np.percentile(finite, 2.0))
    scale_high = float(np.percentile(finite, 98.0))
    if scale_high <= scale_low + 1e-12:
        scale_high = scale_low + 1e-12

    def normalize_energy(energy):
        normalized = (energy - scale_low) / (scale_high - scale_low)
        return np.clip(normalized, 0.0, 1.0)

    pred_norm = normalize_energy(pred_energy)
    target_norm = normalize_energy(target_energy)
    color_map = getattr(cv2, "COLORMAP_TURBO", cv2.COLORMAP_JET)
    h, w = pred_norm.shape[-2:]
    display_scale = max(2, min(8, 320 // max(w, 1)))
    display_size = (w * display_scale, h * display_scale)
    header_h = 30
    gap_w = 12
    colorbar_w = 42
    rows = []
    attr_k = int(getattr(pipe, "force_attr_k", 2)) if pipe is not None else 2

    for i in range(n):
        pred_gray = np.rint(pred_norm[i] * 255.0).astype(np.uint8)
        target_gray = np.rint(target_norm[i] * 255.0).astype(np.uint8)
        pred_gray = cv2.GaussianBlur(pred_gray, (0, 0), sigmaX=0.8)
        target_gray = cv2.GaussianBlur(target_gray, (0, 0), sigmaX=0.8)
        pred_color = cv2.applyColorMap(pred_gray, color_map)
        target_color = cv2.applyColorMap(target_gray, color_map)
        pred_color = cv2.resize(pred_color, display_size, interpolation=cv2.INTER_CUBIC)
        target_color = cv2.resize(target_color, display_size, interpolation=cv2.INTER_CUBIC)

        header = np.full(
            (header_h, display_size[0] * 2 + gap_w + colorbar_w, 3),
            24,
            dtype=np.uint8,
        )
        cv2.putText(header, f"Predicted response  t={i}->{i + attr_k}", (8, 21),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 240, 240), 1, cv2.LINE_AA)
        cv2.putText(header, "GT state change", (display_size[0] + gap_w + 8, 21),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 240, 240), 1, cv2.LINE_AA)

        gap = np.full((display_size[1], gap_w, 3), 24, dtype=np.uint8)
        gradient = np.linspace(255, 0, display_size[1], dtype=np.uint8)[:, None]
        colorbar = cv2.applyColorMap(gradient, color_map)
        colorbar = cv2.resize(colorbar, (colorbar_w, display_size[1]), interpolation=cv2.INTER_NEAREST)
        cv2.putText(colorbar, "high", (3, 14), cv2.FONT_HERSHEY_SIMPLEX,
                    0.34, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(colorbar, "low", (5, display_size[1] - 6), cv2.FONT_HERSHEY_SIMPLEX,
                    0.34, (255, 255, 255), 1, cv2.LINE_AA)
        row = np.concatenate([pred_color, gap, target_color, colorbar], axis=1)
        rows.extend([header, row])

    canvas_bgr = np.concatenate(rows, axis=0)
    canvas_rgb = cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2RGB)
    save_dir = os.path.join(output_path, "periodic_eval", "attr_heatmaps")
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"step-{step:06d}.png")
    imageio.imwrite(save_path, canvas_rgb)
    print(
        f"🌈 saved continuous attribution heatmap: {save_path} | "
        f"shared_scale(p02={scale_low:.6f}, p98={scale_high:.6f}) "
        f"pred(mean={pred_energy.mean():.6f}, std={pred_energy.std():.6f}) "
        f"target(mean={target_energy.mean():.6f}, std={target_energy.std():.6f})",
        flush=True,
    )


def _save_attr_field_tensors(model, output_path: str, step: int):
    pipe = getattr(model, "pipe", None)
    debug = getattr(pipe, "_last_attr_debug", None) if pipe is not None else None
    if not isinstance(debug, dict):
        return
    attr_feat = debug.get("mask1_feat", None)
    target_delta = debug.get("target_delta", None)
    if not (torch.is_tensor(attr_feat) and torch.is_tensor(target_delta)):
        return

    pred_energy = torch.linalg.vector_norm(attr_feat.detach().float(), ord=2, dim=2, keepdim=True).cpu()
    target_energy = torch.linalg.vector_norm(target_delta.detach().float(), ord=2, dim=2, keepdim=True).cpu()
    save_dir = os.path.join(output_path, "periodic_eval", "attr_fields")
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"step-{step:06d}.pt")
    payload = {
        "step": int(step),
        "predicted_attr_feature": attr_feat.detach().float().cpu(),
        "target_delta": target_delta.detach().float().cpu(),
        "predicted_energy": pred_energy,
        "target_energy": target_energy,
    }
    torch.save(payload, save_path)
    print(f"💾 saved continuous attribution fields: {save_path}", flush=True)


@torch.no_grad()
def _run_periodic_force_inference(model, test_cases: list, output_path: str, step: int, args):
    if len(test_cases) == 0:
        return
    pipe = getattr(model, "pipe", None)
    if pipe is None:
        return

    num_frames = int(getattr(args, "periodic_eval_num_frames", 17))
    num_inference_steps = int(getattr(args, "periodic_eval_infer_steps", 10))
    save_fps = int(getattr(args, "periodic_eval_save_fps", 10))
    seed = int(getattr(args, "periodic_eval_seed", 1))

    base_dir = os.path.join(output_path, "periodic_eval", f"step-{step:06d}")
    os.makedirs(base_dir, exist_ok=True)
    summary = []

    try:
        for case in test_cases:
            gt_frames = _read_video_pil_frames(case["cam_high_video_path"], max_frames=num_frames)
            h, w = gt_frames[0].size[1], gt_frames[0].size[0]
            ctrl_frames, ctrl_preview = _read_control_input(
                case["control_video_path"], num_frames, h, w
            )
            nf = min(len(gt_frames), _control_length(ctrl_frames), num_frames)
            gt_frames = gt_frames[:nf]
            ctrl_frames = _slice_control(ctrl_frames, nf)
            ctrl_preview = ctrl_preview[:nf]
            prompt = case.get("prompt", "") or f"{case['case_type']} physics scene"

            video_gen = pipe(
                prompt=prompt,
                negative_prompt="",
                reference_image=gt_frames[0],
                control_video=ctrl_frames,
                num_frames=nf,
                height=h,
                width=w,
                seed=seed,
                tiled=True,
                num_inference_steps=num_inference_steps,
            )
            gen_frames = _normalize_pipe_output_to_pil_list(video_gen)[:nf]
            if len(gen_frames) == 0:
                raise RuntimeError(f"No valid generated frames for case={case['case_type']}")

            gt_path = os.path.join(base_dir, f"{case['case_type']}_gt.mp4")
            ctrl_path = os.path.join(base_dir, f"{case['case_type']}_ctrl.mp4")
            gen_path = os.path.join(base_dir, f"{case['case_type']}_gen.mp4")
            _save_pil_video(gt_frames, gt_path, fps=save_fps)
            _save_pil_video(ctrl_preview, ctrl_path, fps=save_fps)
            _save_pil_video(gen_frames, gen_path, fps=save_fps)

            summary.append(
                {
                    "case_type": case["case_type"],
                    "prompt": prompt,
                    "gt_path": gt_path,
                    "control_path": ctrl_path,
                    "gen_path": gen_path,
                }
            )
    finally:
        try:
            pipe.scheduler.set_timesteps(1000, training=True)
        except Exception:
            pass

    with open(os.path.join(base_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"🎬 periodic inference saved: {base_dir}", flush=True)


def launch_training_task(
    accelerator: Accelerator,
    dataset: torch.utils.data.Dataset,
    model: DiffusionTrainingModule,
    model_logger: ModelLogger,
    learning_rate: float = 1e-5,
    weight_decay: float = 1e-2,
    num_workers: int = 8,
    save_steps: int = None,
    num_epochs: int = 1,
    args=None,
):
    if args is not None:
        learning_rate = args.learning_rate
        weight_decay = args.weight_decay
        num_workers = args.dataset_num_workers
        save_steps = args.save_steps
        num_epochs = args.num_epochs
        use_ema = getattr(args, "use_ema", False)
        ema_decay = getattr(args, "ema_decay", 0.999)
    else:
        use_ema = False
        ema_decay = 0.999

    trainable_params = _get_trainable_params(model, accelerator)

    if args.optimizer == "CAME8Bit":
        print("Using CAME8Bit optimizer with 8-bit precision for training.")
        optimizer = CAME8Bit(
            trainable_params,
            lr=learning_rate,
            weight_decay=weight_decay,
        )

    elif args.optimizer == "AdamW":
        print("Using AdamW optimizer with full precision for training.")
        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=learning_rate,
            weight_decay=weight_decay,
            foreach=False,
        )
    
    elif args.optimizer == "PagedAdamW8bit":
        print("Using bitsandbytes PagedAdamW8bit optimizer.")
        import bitsandbytes as bnb

        optimizer = bnb.optim.PagedAdamW8bit(
            trainable_params,
            lr=learning_rate,
            weight_decay=weight_decay,
            betas=(0.9, 0.999),
            eps=1e-8,
        )

    else:
        raise ValueError(f"Unsupported optimizer: {args.optimizer}")
    
    if args.lr_scheduler == "cosine":
        total_steps = len(dataset) * num_epochs // accelerator.num_processes
        max_train_steps = int(getattr(args, "max_train_steps", -1))
        if max_train_steps > 0:
            total_steps = min(total_steps, max_train_steps)
        warmup_steps = getattr(args, "warmup_steps", 100)
        scheduler_process_factor = (
            1 if bool(getattr(accelerator, "split_batches", False))
            else int(accelerator.num_processes)
        )
        scheduler_total_steps = total_steps * scheduler_process_factor
        scheduler_warmup_steps = warmup_steps * scheduler_process_factor
        if accelerator.is_main_process:
            print(
                "LR scheduler: "
                f"optimizer_steps={total_steps}, warmup_optimizer_steps={warmup_steps}, "
                f"process_factor={scheduler_process_factor}, "
                f"internal_steps={scheduler_total_steps}, "
                f"internal_warmup={scheduler_warmup_steps}",
                flush=True,
            )
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=scheduler_warmup_steps,
            num_training_steps=scheduler_total_steps,
        )
    else:
        scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer)

    dataloader = torch.utils.data.DataLoader(
        dataset,
        shuffle=True,
        collate_fn=lambda x: x[0],
        num_workers=num_workers,
    )

    model.to(device=accelerator.device)

    model, optimizer, dataloader, scheduler = accelerator.prepare(
        model,
        optimizer,
        dataloader,
        scheduler,
    )

    ema = None
    ema_params = None

    if use_ema:
        unwrapped_model = accelerator.unwrap_model(model)
        ema_params = list(_get_trainable_params(unwrapped_model, accelerator))
        ema = CPUEMA(ema_params, decay=ema_decay)

    initialize_deepspeed_gradient_checkpointing(accelerator)

    use_wandb = bool(getattr(args, "enable_wandb", True))
    local_loss_logger = None
    if accelerator.is_main_process:
        local_loss_logger = LocalLossLogger(model_logger.output_path, ema_alpha=0.9, save_every=20)
        if use_wandb:
            try:
                wandb.init(
                    project=args.project_name,
                    dir=args.output_path if getattr(args, "output_path", None) is not None else None,
                    name=f"run-{datetime.now().strftime('%m-%d-%H')}",
                )
            except Exception as e:
                use_wandb = False
                print(
                    f"⚠️ wandb init failed, fallback to local-only loss logging: {repr(e)}",
                    flush=True,
                )
        else:
            print("ℹ️ wandb is disabled (enable_wandb=false). Use local metrics only.", flush=True)

    total_steps = len(dataloader) * num_epochs
    max_train_steps = int(getattr(args, "max_train_steps", -1))
    if max_train_steps > 0:
        total_steps = min(total_steps, max_train_steps)
    global_step = 0
    periodic_eval_every = int(getattr(args, "periodic_eval_every", save_steps or 100))
    enable_periodic_eval = bool(getattr(args, "enable_periodic_eval", True))
    enable_periodic_infer = bool(getattr(args, "enable_periodic_infer", False))
    enable_force_attr_eval_on_save = bool(getattr(args, "enable_force_attr_eval_on_save", True))
    enable_force_attr_infer_on_save = bool(getattr(args, "enable_force_attr_infer_on_save", True))
    enable_sync_valset_infer = bool(getattr(args, "enable_sync_valset_infer", False))
    sync_val_every = int(getattr(args, "sync_val_every", -1))
    if sync_val_every <= 0:
        sync_val_every = int(save_steps or 100)
    test_cases = _build_force_test_cases(dataset) if enable_periodic_eval else []
    if accelerator.is_main_process and enable_periodic_eval:
        print(
            f"🧪 periodic eval enabled, every={periodic_eval_every}, "
            f"infer={enable_periodic_infer}, test_cases={len(test_cases)}",
            flush=True,
        )
    if accelerator.is_main_process and getattr(args, "enable_force_attr", False):
        print(
            f"🧪 force-attr save hook: on_save={enable_force_attr_eval_on_save}, "
            f"infer_on_save={enable_force_attr_infer_on_save}, save_steps={save_steps}",
            flush=True,
        )
    if accelerator.is_main_process and enable_sync_valset_infer:
        print(
            f"🧪 sync val infer enabled, every={sync_val_every}, "
            f"val_root={getattr(args, 'sync_valset_root', '')}",
            flush=True,
        )

    for epoch_id in range(num_epochs):
        pbar = tqdm(
            dataloader,
            desc=f"Epoch {epoch_id + 1}/{num_epochs}",
            disable=not accelerator.is_main_process,
            dynamic_ncols=True,
        )

        for data in pbar:
            with accelerator.accumulate(model):
                model_out = model(data)
                loss_dict = None

                if isinstance(model_out, tuple):
                    loss = model_out[0]
                    if len(model_out) >= 3 and isinstance(model_out[2], dict):
                        loss_dict = model_out[2]
                else:
                    loss = model_out

                accelerator.backward(loss)

                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

                if accelerator.sync_gradients:
                    if ema is not None:
                        ema.step(ema_params)

                    global_step += 1

                    loss_value = loss.detach().float().item()
                    lr_value = optimizer.param_groups[0]["lr"]

                    if accelerator.is_main_process:
                        pbar.set_postfix(
                            {
                                "loss": f"{loss_value:.4f}",
                                "lr": f"{lr_value:.1e}",
                                "step": global_step,
                            }
                        )

                        log_data = {
                            "train/loss": loss_value,
                            "train/lr": lr_value,
                            "train/epoch": epoch_id,
                        }
                        if isinstance(loss_dict, dict):
                            for k, v in loss_dict.items():
                                try:
                                    val = v.detach().float().item() if torch.is_tensor(v) else float(v)
                                except Exception:
                                    continue
                                log_data[f"train/{k}"] = val

                        if ema is not None:
                            log_data["train/ema_decay"] = ema_decay

                        if local_loss_logger is not None:
                            local_loss_logger.update(global_step, loss_value)

                        if use_wandb:
                            try:
                                wandb.log(log_data, step=global_step)
                            except Exception as e:
                                use_wandb = False
                                print(
                                    f"⚠️ wandb log failed, disable wandb and continue locally: {repr(e)}",
                                    flush=True,
                                )
                                try:
                                    wandb.finish(quiet=True)
                                except Exception:
                                    pass
                    
                    model_logger.on_step_end(
                        accelerator,
                        model,
                        save_steps,
                        optimizer=optimizer,
                        total_steps=total_steps,
                        loss=loss.detach(),
                        loss_dict=loss_dict,
                        max_ckpt_num=getattr(args, "max_ckpt_num", None),
                        en_debug=getattr(args, "en_debug", False),
                    )

                    if (
                        getattr(args, "enable_force_attr", False)
                        and enable_force_attr_eval_on_save
                        and save_steps is not None
                        and save_steps > 0
                        and global_step % save_steps == 0
                    ):
                        if accelerator.is_main_process:
                            unwrapped_model = accelerator.unwrap_model(model)
                            try:
                                _save_attr_visualization(
                                    unwrapped_model,
                                    model_logger.output_path,
                                    global_step,
                                )
                                _save_attr_field_tensors(
                                    unwrapped_model,
                                    model_logger.output_path,
                                    global_step,
                                )
                                if enable_force_attr_infer_on_save:
                                    _run_periodic_force_inference(
                                        unwrapped_model,
                                        test_cases=test_cases,
                                        output_path=model_logger.output_path,
                                        step=global_step,
                                        args=args,
                                    )
                            except Exception as e:
                                print(
                                    f"⚠️ force-attr save-hook eval failed at step={global_step}: {repr(e)}",
                                    flush=True,
                                )
                        accelerator.wait_for_everyone()

                    if (
                        enable_periodic_eval
                        and periodic_eval_every > 0
                        and global_step % periodic_eval_every == 0
                    ):
                        if accelerator.is_main_process:
                            unwrapped_model = accelerator.unwrap_model(model)
                            try:
                                _save_attr_visualization(unwrapped_model, model_logger.output_path, global_step)
                                if enable_periodic_infer:
                                    _run_periodic_force_inference(
                                        unwrapped_model,
                                        test_cases=test_cases,
                                        output_path=model_logger.output_path,
                                        step=global_step,
                                        args=args,
                                    )
                            except Exception as e:
                                print(f"⚠️ periodic eval failed at step={global_step}: {repr(e)}", flush=True)
                        accelerator.wait_for_everyone()

                    if (
                        enable_sync_valset_infer
                        and sync_val_every > 0
                        and global_step % sync_val_every == 0
                    ):
                        accelerator.wait_for_everyone()
                        try:
                            _run_sync_valset_inference_on_rank(
                                accelerator=accelerator,
                                model=model,
                                output_path=model_logger.output_path,
                                step=global_step,
                                args=args,
                            )
                        except Exception as e:
                            print(
                                f"⚠️ sync val infer failed at step={global_step}, rank={accelerator.process_index}: {repr(e)}",
                                flush=True,
                            )
                        accelerator.wait_for_everyone()

                    if max_train_steps > 0 and global_step >= max_train_steps:
                        break

        if save_steps is None:
            model_logger.on_epoch_end(
                accelerator,
                model,
                epoch_id,
                ema,
            )
        if max_train_steps > 0 and global_step >= max_train_steps:
            break

    model_logger.on_training_end(
        accelerator,
        model,
        save_steps,
    )
    if accelerator.is_main_process and local_loss_logger is not None:
        local_loss_logger.finalize()
    if accelerator.is_main_process and use_wandb:
        try:
            wandb.finish(quiet=True)
        except Exception:
            pass

def launch_data_process_task(
    accelerator: Accelerator,
    dataset: torch.utils.data.Dataset,
    model: DiffusionTrainingModule,
    model_logger: ModelLogger,
    num_workers: int = 8,
    args=None,
):
    if args is not None:
        num_workers = args.dataset_num_workers

    dataloader = torch.utils.data.DataLoader(
        dataset,
        shuffle=False,
        collate_fn=lambda x: x[0],
        num_workers=num_workers,
    )

    model.to(device=accelerator.device)
    model, dataloader = accelerator.prepare(model, dataloader)

    for data_id, data in enumerate(tqdm(dataloader)):
        with accelerator.accumulate(model):
            with torch.no_grad():
                folder = os.path.join(
                    model_logger.output_path,
                    str(accelerator.process_index),
                )
                os.makedirs(folder, exist_ok=True)

                save_path = os.path.join(
                    model_logger.output_path,
                    str(accelerator.process_index),
                    f"{data_id}.pth",
                )

                data = model(data)
                torch.save(data, save_path)


def initialize_deepspeed_gradient_checkpointing(accelerator: Accelerator):
    if getattr(accelerator.state, "deepspeed_plugin", None) is not None:
        ds_config = accelerator.state.deepspeed_plugin.deepspeed_config

        if "activation_checkpointing" in ds_config:
            import deepspeed

            act_config = ds_config["activation_checkpointing"]

            deepspeed.checkpointing.configure(
                mpu_=None,
                partition_activations=act_config.get(
                    "partition_activations",
                    False,
                ),
                checkpoint_in_cpu=act_config.get(
                    "cpu_checkpointing",
                    False,
                ),
                contiguous_checkpointing=act_config.get(
                    "contiguous_memory_optimization",
                    False,
                ),
            )

        else:
            print(
                "Do not find activation_checkpointing config in deepspeed config, "
                "skip initializing deepspeed gradient checkpointing."
            )
