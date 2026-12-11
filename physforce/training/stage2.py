#!/usr/bin/env python3

from __future__ import annotations

import argparse
import functools
import inspect
import json
import os
import pickle
import random
import time
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path

import accelerate
import imageio.v2 as imageio
import numpy as np
import requests
import torch
import torch.distributed as dist
import yaml
from PIL import Image, ImageDraw
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader, Sampler
from tqdm.auto import tqdm
from transformers import get_scheduler

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
import sys
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(HERE))

from diffsynth.core.data.giga_basemodel_dataset_ctrl import GigaBaseModelDatasetCtrl
from physforce.checkpoints import (
    resolve_nft_checkpoint,
    resolve_stage2_resume,
    validate_stage2_step,
)
from physforce.config import load_training_config
from physforce.training.stage1 import (
    ForceAttributeHead,
    WanTrainingModule,
)
from physforce.training.diffusion_nft import (
    adapter_mode,
    adapter_state_dict,
    combine_standardized_reward_axes,
    compute_nft_loss,
    current_parameters,
    inject_dual_lora,
    iter_dual_lora,
    load_adapter_state_dict,
    map_nft_advantage,
    old_policy_decay,
    reset_reference_adapter,
    suppress_positive_advantages_below_floor,
    update_old_adapter,
    wan_forward_noising,
)


class SafeWandbRun:

    def __init__(self, run, output_dir):
        self._run = run
        self._error_path = Path(output_dir) / "wandb_nonfatal_errors.log"
        self._reported = False

    def _call(self, action, *args, **kwargs):
        try:
            return getattr(self._run, action)(*args, **kwargs)
        except Exception as exc:
            message = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {action}: {exc!r}\n"
            try:
                with open(self._error_path, "a", encoding="utf-8") as stream:
                    stream.write(message)
            except OSError:
                pass
            if not self._reported:
                print(
                    "W&B logging unavailable; continuing with local JSONL/PNG "
                    f"metrics under {self._error_path.parent}",
                    flush=True,
                )
                self._reported = True
            return None

    def define_metric(self, *args, **kwargs):
        return self._call("define_metric", *args, **kwargs)

    def log(self, *args, **kwargs):
        return self._call("log", *args, **kwargs)


class KRepeatRankSampler(Sampler):
    def __init__(
        self, dataset, rank, world_size, seed=42, shuffle=True, indices=None
    ):
        self.dataset = dataset
        self.rank = rank
        self.world_size = world_size
        self.seed = seed
        self.shuffle = shuffle
        self.indices = None if indices is None else [int(index) for index in indices]
        if self.indices is not None:
            invalid = [
                index for index in self.indices
                if not 0 <= index < len(self.dataset)
            ]
            if invalid:
                raise IndexError(
                    f"Configured NFT sample indices outside [0,{len(self.dataset)}): "
                    f"{invalid}"
                )
            if len(set(self.indices)) != len(self.indices):
                raise ValueError("Configured NFT sample indices must be unique")
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed + self.epoch)
        if self.indices is not None:
            indices = list(self.indices)
        elif self.shuffle:
            indices = torch.randperm(len(self.dataset), generator=g).tolist()
        else:
            indices = list(range(len(self.dataset)))
        return iter(indices)

    def __len__(self):
        return len(self.indices) if self.indices is not None else len(self.dataset)


def seed_dataset_worker(worker_id, base_seed):
    worker_seed = int(base_seed) + int(worker_id)
    random.seed(worker_seed)
    np.random.seed(worker_seed % (2**32))
    torch.manual_seed(worker_seed)


def region_reweight_for_group(base_seed, rollout_step, probability):
    probability = float(probability)
    if probability <= 0.0:
        return False
    if probability >= 1.0:
        return True
    group_seed = (
        int(base_seed) * 0x9E3779B1
        + int(rollout_step) * 0x85EBCA77
        + 0xC2B2AE3D
    ) & ((1 << 64) - 1)
    return random.Random(group_seed).random() < probability


def dynamic_gate_for_group(base_seed, rollout_step, probability):
    probability = float(probability)
    if probability <= 0.0:
        return False
    if probability >= 1.0:
        return True
    group_seed = (
        int(base_seed) * 0xD1B54A32D192ED03
        + int(rollout_step) * 0x94D049BB133111EB
        + 0x8538ECB5BD456EA3
    ) & ((1 << 64) - 1)
    return random.Random(group_seed).random() < probability


def rollout_eligibility(diagnostics, filter_quality, filter_dynamic):
    eligible = diagnostics["constraint_region_pass"] >= 0.5
    if filter_quality:
        eligible &= diagnostics["constraint_motion_smoothness_pass"] >= 0.5
        eligible &= diagnostics["constraint_temporal_flickering_pass"] >= 0.5
        eligible &= diagnostics["constraint_imaging_quality_pass"] >= 0.5
    if filter_dynamic:
        eligible &= diagnostics["constraint_dynamic_pass"] >= 0.5
    return eligible


def rank_normalized_advantages(values):
    values = values.reshape(-1)
    if values.numel() < 2:
        raise ValueError("rank advantages require at least two values")
    sorted_values, order = torch.sort(values, stable=True)
    rank_scores = torch.linspace(
        -1.0, 1.0, values.numel(), device=values.device, dtype=torch.float32
    )
    rank_scores = rank_scores / rank_scores.std(unbiased=False).clamp_min(1e-6)
    _, tie_group, counts = torch.unique_consecutive(
        sorted_values, return_inverse=True, return_counts=True
    )
    last = counts.cumsum(0) - 1
    first = last - counts + 1
    average_scores = (rank_scores[first] + rank_scores[last]) * 0.5
    advantages = torch.empty_like(rank_scores)
    advantages[order] = average_scores[tie_group]
    return advantages


def first_item_collate(batch):
    if len(batch) != 1:
        raise ValueError(f"NFT expects per-rank batch size 1, got {len(batch)}")
    return batch[0]


class PhysForceNFTModule(WanTrainingModule):
    def prepare_sample(
        self,
        data,
        *,
        negative_prompt="",
        cfg_scale=1.0,
        use_input_video=False,
        tiled=True,
        tile_size=(30, 52),
        tile_stride=(15, 26),
    ):
        inputs_shared, inputs_posi, inputs_nega = self.get_pipeline_inputs(data)
        if inputs_posi.get("prompt") is None:
            inputs_posi["prompt"] = ""
        if not use_input_video:
            inputs_shared["input_video"] = None
        inputs_shared["cfg_scale"] = float(cfg_scale)
        inputs_shared["tiled"] = bool(tiled)
        inputs_shared["tile_size"] = tuple(tile_size)
        inputs_shared["tile_stride"] = tuple(tile_stride)
        inputs_nega["negative_prompt"] = str(negative_prompt or "")
        inputs = (inputs_shared, inputs_posi, inputs_nega)
        inputs = self.transfer_data_to_device(
            inputs, self.pipe.device, self.pipe.torch_dtype
        )
        for unit in self.pipe.units:
            inputs = self.pipe.unit_runner(unit, self.pipe, *inputs)
        return inputs

    def forward(self, shared, positive, timestep, latents, mode="current"):
        call = dict(shared)
        call.pop("first_frame_latents", None)
        call["latents"] = latents
        models = {name: getattr(self.pipe, name) for name in self.pipe.in_iteration_models}
        with adapter_mode(self.pipe.dit, mode):
            return self.pipe.model_fn(
                **models, **call, **positive, timestep=timestep
            )


def guided_model_prediction(
    model,
    shared,
    positive,
    negative,
    timestep,
    latents,
    mode,
    cfg_scale,
):
    positive_prediction = model(
        shared, positive, timestep, latents, mode
    )
    cfg_scale = float(cfg_scale)
    if cfg_scale == 1.0:
        return positive_prediction
    negative_prediction = model(
        shared, negative, timestep, latents, mode
    )
    return negative_prediction + cfg_scale * (
        positive_prediction - negative_prediction
    )


def load_force_attr_head(path, device, dtype):
    path = str(path or "").strip()
    if path.lower() in {"", "none", "null"}:
        return None
    if not Path(path).is_file():
        raise FileNotFoundError(f"force attribution checkpoint not found: {path}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    for key in ("state_dict", "model", "force_attr_head"):
        if isinstance(state, dict) and key in state and isinstance(state[key], dict):
            state = state[key]
            break
    cleaned = {}
    for key, value in state.items():
        for prefix in ("module.force_attr_head.", "force_attr_head.", "module."):
            if key.startswith(prefix):
                key = key[len(prefix):]
                break
        cleaned[key] = value
    if "proj_in.weight" not in cleaned:
        raise KeyError("invalid force attribution checkpoint: proj_in.weight missing")
    in_channels = int(cleaned["proj_in.weight"].shape[1])
    hidden_dim = int(cleaned["proj_in.weight"].shape[0])
    use_force = any(key.startswith("force_gate.") for key in cleaned)
    head = ForceAttributeHead(in_channels, hidden_dim, use_force)
    incompatible = head.load_state_dict(cleaned, strict=False)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            "force attribution state mismatch: "
            f"missing={incompatible.missing_keys}, "
            f"unexpected={incompatible.unexpected_keys}"
        )
    head.requires_grad_(False)
    return head.to(device=device, dtype=dtype).eval()


@torch.no_grad()
def force_attribution_energy(head, generated_latent, control_latent, k):
    if head is None:
        return None
    if generated_latent.shape[1] != head.in_channels:
        raise ValueError(
            f"force attribution checkpoint C={head.in_channels}, "
            f"generated latent C={generated_latent.shape[1]}"
        )
    head_dtype = next(head.parameters()).dtype
    generated_latent = generated_latent.to(dtype=head_dtype)
    force = (
        control_latent.to(dtype=head_dtype)
        if control_latent is not None
        else torch.zeros_like(generated_latent, dtype=head_dtype)
    )
    if head.use_force_condition:
        if force.shape[2:] != generated_latent.shape[2:]:
            force = torch.nn.functional.interpolate(
                force.float(), size=generated_latent.shape[2:],
                mode="trilinear", align_corners=False,
            ).to(dtype=head_dtype)
    attr = head(
        generated_latent.permute(0, 2, 1, 3, 4).contiguous(),
        k=k,
        force_bfchw=(
            force.permute(0, 2, 1, 3, 4).contiguous()
            if head.use_force_condition else None
        ),
    )
    return torch.linalg.vector_norm(attr[0].float(), ord=2, dim=1)


WMREWARD_PROTOCOL = "gt_vjepa_region_negative_l1_v31"


class RemoteWMReward:
    def __init__(
        self,
        url,
        timeout=600,
        region_attribution_threshold=0.65,
        region_weight_power=1.0,
        region_reward_metric="negative_l1",
        vjepa_motion_threshold=0.02,
        vjepa_motion_scale=0.10,
        self_predictor_reward_weight=1.0,
        gt_encoder_reward_weight=0.0,
        vbench_temporal_reward_weight=0.15,
        vbench_visual_reward_weight=0.65,
        vbench_consistency_reward_weight=0.10,
        vbench_dynamic_reward_weight=0.10,
        physforce_vlm_quality_reward_weight=0.30,
        motion_smoothness_mix=0.08,
        temporal_flickering_mix=0.07,
        aesthetic_quality_mix=0.25,
        imaging_quality_mix=0.40,
        background_consistency_mix=0.05,
        subject_consistency_mix=0.05,
        dynamic_soft_temperature=0.25,
        motion_smoothness_floor=0.975,
        temporal_flickering_floor=0.950,
        aesthetic_quality_floor=0.380,
        imaging_quality_floor=0.530,
        motion_smoothness_temperature=0.005,
        temporal_flickering_temperature=0.010,
        aesthetic_quality_temperature=0.030,
        imaging_quality_temperature=0.030,
        vbench_only=False,
        apply_quality_gate=True,
        constraint_metric="",
        constraint_threshold=0.0,
        constraint_scale=1.0,
        constraint_penalty_base=-1.0,
        constraint_mode="hard_penalty",
        constraint_motion_smoothness_floor=0.0,
        constraint_temporal_flickering_floor=0.0,
        constraint_upper_threshold=1.0e9,
        constraint_imaging_quality_floor=0.0,
        constraint_metric_center=1.0,
    ):
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.region_attribution_threshold = (
            None
            if region_attribution_threshold is None
            else float(region_attribution_threshold)
        )
        self.region_weight_power = float(region_weight_power)
        self.region_reward_metric = str(region_reward_metric).strip().lower()
        if self.region_reward_metric != "negative_l1":
            raise ValueError("region_reward_metric must be 'negative_l1'")
        self.vjepa_motion_threshold = float(vjepa_motion_threshold)
        self.vjepa_motion_scale = float(vjepa_motion_scale)
        self.self_predictor_reward_weight = float(
            self_predictor_reward_weight
        )
        self.gt_encoder_reward_weight = float(gt_encoder_reward_weight)
        self.vbench_temporal_reward_weight = float(vbench_temporal_reward_weight)
        self.vbench_visual_reward_weight = float(vbench_visual_reward_weight)
        self.vbench_consistency_reward_weight = float(
            vbench_consistency_reward_weight
        )
        self.vbench_dynamic_reward_weight = float(vbench_dynamic_reward_weight)
        self.physforce_vlm_quality_reward_weight = float(
            physforce_vlm_quality_reward_weight
        )
        self.vbench_only = bool(vbench_only)
        self.apply_quality_gate = bool(apply_quality_gate)
        self.constraint_metric = str(constraint_metric or "")
        self.constraint_threshold = float(constraint_threshold)
        self.constraint_scale = float(constraint_scale)
        self.constraint_penalty_base = float(constraint_penalty_base)
        self.constraint_mode = str(constraint_mode)
        self.constraint_motion_smoothness_floor = float(
            constraint_motion_smoothness_floor
        )
        self.constraint_temporal_flickering_floor = float(
            constraint_temporal_flickering_floor
        )
        self.constraint_upper_threshold = float(constraint_upper_threshold)
        self.constraint_imaging_quality_floor = float(
            constraint_imaging_quality_floor
        )
        self.constraint_metric_center = float(constraint_metric_center)
        self.motion_smoothness_mix = float(motion_smoothness_mix)
        self.temporal_flickering_mix = float(temporal_flickering_mix)
        self.aesthetic_quality_mix = float(aesthetic_quality_mix)
        self.imaging_quality_mix = float(imaging_quality_mix)
        self.background_consistency_mix = float(background_consistency_mix)
        self.subject_consistency_mix = float(subject_consistency_mix)
        self.dynamic_soft_temperature = float(dynamic_soft_temperature)
        self.vbench_quality_gate = {
            "motion_smoothness_floor": float(motion_smoothness_floor),
            "temporal_flickering_floor": float(temporal_flickering_floor),
            "aesthetic_quality_floor": float(aesthetic_quality_floor),
            "imaging_quality_floor": float(imaging_quality_floor),
            "motion_smoothness_temperature": float(motion_smoothness_temperature),
            "temporal_flickering_temperature": float(temporal_flickering_temperature),
            "aesthetic_quality_temperature": float(aesthetic_quality_temperature),
            "imaging_quality_temperature": float(imaging_quality_temperature),
        }

    @torch.no_grad()
    def __call__(
        self,
        generated,
        ground_truth,
        attribution=None,
        prompt="",
        vjepa_visualization_path=None,
        vjepa_visualization_fps=4,
        constraint_metric_center=None,
        dynamic_only=False,
    ):
        payload = {
            "generated_videos": [generated.detach().cpu().half()],
            "reward_protocol": WMREWARD_PROTOCOL,
            "region_attribution_threshold": self.region_attribution_threshold,
            "region_weight_power": self.region_weight_power,
            "region_reward_metric": self.region_reward_metric,
            "vjepa_motion_threshold": self.vjepa_motion_threshold,
            "vjepa_motion_scale": self.vjepa_motion_scale,
            "self_predictor_reward_weight": self.self_predictor_reward_weight,
            "gt_encoder_reward_weight": self.gt_encoder_reward_weight,
            "vbench_temporal_reward_weight": self.vbench_temporal_reward_weight,
            "vbench_visual_reward_weight": self.vbench_visual_reward_weight,
            "vbench_consistency_reward_weight": (
                self.vbench_consistency_reward_weight
            ),
            "vbench_dynamic_reward_weight": self.vbench_dynamic_reward_weight,
            "physforce_vlm_quality_reward_weight": (
                self.physforce_vlm_quality_reward_weight
            ),
            "prompts": [str(prompt or "")],
            "vbench_only": self.vbench_only,
            "apply_quality_gate": self.apply_quality_gate,
            "constraint_metric": self.constraint_metric,
            "constraint_threshold": self.constraint_threshold,
            "constraint_upper_threshold": self.constraint_upper_threshold,
            "constraint_metric_center": self.constraint_metric_center,
            "dynamic_only": bool(dynamic_only),
            "constraint_scale": self.constraint_scale,
            "constraint_penalty_base": self.constraint_penalty_base,
            "constraint_mode": self.constraint_mode,
            "constraint_motion_smoothness_floor": (
                self.constraint_motion_smoothness_floor
            ),
            "constraint_temporal_flickering_floor": (
                self.constraint_temporal_flickering_floor
            ),
            "constraint_imaging_quality_floor": (
                self.constraint_imaging_quality_floor
            ),
            "motion_smoothness_mix": self.motion_smoothness_mix,
            "temporal_flickering_mix": self.temporal_flickering_mix,
            "aesthetic_quality_mix": self.aesthetic_quality_mix,
            "imaging_quality_mix": self.imaging_quality_mix,
            "background_consistency_mix": self.background_consistency_mix,
            "subject_consistency_mix": self.subject_consistency_mix,
            "dynamic_soft_temperature": self.dynamic_soft_temperature,
            **self.vbench_quality_gate,
        }
        if constraint_metric_center is not None:
            payload["constraint_metric_center"] = float(
                constraint_metric_center
            )
        if self.gt_encoder_reward_weight > 0:
            payload["ground_truth_videos"] = [
                ground_truth.detach().cpu().half()
            ]
        if attribution is not None:
            payload["attribution_maps"] = [
                attribution.detach().cpu().half()
            ]
        if vjepa_visualization_path is not None:
            payload["vjepa_visualization_paths"] = [
                str(vjepa_visualization_path)
            ]
            payload["vjepa_visualization_fps"] = int(
                vjepa_visualization_fps
            )
        response = requests.post(
            f"{self.url}/score",
            data=pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL),
            headers={"Content-Type": "application/octet-stream"},
            timeout=self.timeout,
        )
        response.raise_for_status()
        result = pickle.loads(response.content)
        if result.get("reward_protocol") != WMREWARD_PROTOCOL:
            raise RuntimeError(
                "WMReward server is running an incompatible reward protocol; "
                "restart it with scripts/start_reward_servers.sh"
            )
        diagnostics = result.get("diagnostics")
        if not diagnostics or len(diagnostics) != 1:
            raise RuntimeError("WMReward response is missing per-video diagnostics")
        return float(result["scores"][0]), {
            str(key): float(value)
            for key, value in diagnostics[0].items()
        }


def tensor_video_to_tchw(video):
    if video.ndim == 5:
        video = video[0]
    return ((video.float().clamp(-1, 1) + 1) / 2).permute(1, 0, 2, 3).cpu()


def pil_video_to_tchw(frames):
    if not frames:
        raise ValueError("ground-truth video has no frames")
    arrays = [
        torch.from_numpy(np.asarray(frame.convert("RGB")).copy())
        for frame in frames
    ]
    return torch.stack(arrays).permute(0, 3, 1, 2).float().div_(255.0)


@torch.no_grad()
def ground_truth_motion_mask(video_tchw, target_shape, top_fraction=0.2):
    if video_tchw.ndim != 4 or video_tchw.shape[0] < 2:
        raise ValueError("motion mask needs a [T,C,H,W] video with T >= 2")
    top_fraction = float(top_fraction)
    if not 0.0 < top_fraction <= 1.0:
        raise ValueError("region_motion_top_fraction must be in (0, 1]")
    target_shape = tuple(int(value) for value in target_shape)
    if len(target_shape) != 3 or any(value < 1 for value in target_shape):
        raise ValueError(f"invalid motion-mask target shape: {target_shape}")
    frame_delta = (
        video_tchw[1:].float() - video_tchw[:-1].float()
    ).abs().mean(dim=1)
    saliency = torch.cat([frame_delta[:1], frame_delta], dim=0)
    saliency = torch.nn.functional.interpolate(
        saliency[None, None], size=target_shape, mode="trilinear",
        align_corners=False,
    )[0, 0]
    saliency = torch.nn.functional.avg_pool3d(
        saliency[None, None], kernel_size=(3, 5, 5), stride=1,
        padding=(1, 2, 2),
    )[0, 0]
    flat = saliency.reshape(-1)
    keep = max(1, int(np.ceil(flat.numel() * top_fraction)))
    indices = torch.topk(flat, keep, largest=True, sorted=False).indices
    mask = torch.zeros_like(flat)
    mask[indices] = 1.0
    return mask.reshape(target_shape)


@torch.no_grad()
def encode_pil_video_latent(pipe, frames, tiled, tile_size, tile_stride):
    pixels = pipe.preprocess_video(
        [frame.convert("RGB") for frame in frames],
        torch_dtype=pipe.torch_dtype,
        device="cpu",
    )
    return pipe.vae.encode(
        pixels,
        device=pipe.device,
        tiled=bool(tiled),
        tile_size=tuple(tile_size),
        tile_stride=tuple(tile_stride),
    ).to(device=pipe.device, dtype=pipe.torch_dtype)


def save_rollout_video(video_tchw, save_path, fps):
    if video_tchw is None or video_tchw.ndim != 4:
        raise ValueError(
            "rollout video must be [T,C,H,W], got "
            f"{None if video_tchw is None else tuple(video_tchw.shape)}"
        )
    if video_tchw.shape[1] != 3:
        raise ValueError(
            f"rollout video must have three RGB channels, got {video_tchw.shape[1]}"
        )
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    frames = (
        video_tchw.detach().float().clamp(0, 1)
        .permute(0, 2, 3, 1).mul(255).round().byte().cpu().numpy()
    )
    writer = imageio.get_writer(str(save_path), fps=int(fps), quality=8)
    try:
        for frame in frames:
            writer.append_data(frame)
    finally:
        writer.close()
    return str(save_path)


def update_fixed_reward_curve(output_root, record):
    result_dir = Path(output_root) / "post_update_fixed_reward"
    result_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = result_dir / "rewards.jsonl"
    records_by_step = {}
    if jsonl_path.is_file():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                previous = json.loads(line)
                records_by_step[int(previous["step"])] = previous
    records_by_step[int(record["step"])] = record
    records = [records_by_step[step] for step in sorted(records_by_step)]
    jsonl_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records),
        encoding="utf-8",
    )

    width, height = 1400, 1280
    left, right, top, bottom = 105, 45, 72, 72
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    steps = [int(row["step"]) for row in records]
    x_min, x_max = min(steps), max(steps)
    plot_w = width - left - right
    panel_gap = 54
    panel_h = (height - top - bottom - 2 * panel_gap) // 3

    def draw_panel(panel_index, values, title, color, reference=None):
        panel_top = top + panel_index * (panel_h + panel_gap)
        panel_bottom = panel_top + panel_h
        all_values = list(values)
        if reference is not None:
            all_values.append(float(reference))
        y_min, y_max = min(all_values), max(all_values)
        y_pad = max((y_max - y_min) * 0.10, 0.005)
        y_min -= y_pad
        y_max += y_pad

        def xy(step, value):
            x = left + (step - x_min) / max(x_max - x_min, 1) * plot_w
            y = panel_top + (y_max - value) / max(y_max - y_min, 1e-8) * panel_h
            return int(round(x)), int(round(y))

        for index in range(5):
            value = y_min + (y_max - y_min) * index / 4
            y = xy(x_min, value)[1]
            draw.line(
                (left, y, width - right, y), fill=(224, 228, 234), width=1
            )
            draw.text((10, y - 7), f"{value:.4f}", fill=(55, 65, 81))
        for index in range(6):
            step = int(round(x_min + (x_max - x_min) * index / 5))
            x = xy(step, y_min)[0]
            draw.line(
                (x, panel_top, x, panel_bottom), fill=(235, 238, 242), width=1
            )
            if panel_index == 2:
                draw.text((x - 12, panel_bottom + 12), str(step), fill=(55, 65, 81))
        if reference is not None:
            ref_y = xy(x_min, float(reference))[1]
            dash = 14
            for x in range(left, width - right, dash * 2):
                draw.line(
                    (x, ref_y, min(x + dash, width - right), ref_y),
                    fill=(220, 38, 38),
                    width=2,
                )
            draw.text(
                (width - right - 150, ref_y - 18),
                f"floor={float(reference):.2f}",
                fill=(185, 28, 28),
            )
        points = [xy(step, value) for step, value in zip(steps, values)]
        if len(points) > 1:
            draw.line(points, fill=color, width=4)
        if points:
            x, y = points[-1]
            draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=color)
        draw.rectangle(
            (left, panel_top, width - right, panel_bottom),
            outline=(55, 65, 81),
            width=2,
        )
        draw.text((left, panel_top - 26), title, fill=(17, 24, 39))

    vjepa_means = [
        float(row.get("vjepa_mean", row["reward_mean"])) for row in records
    ]
    dynamic_means = [
        float(row.get("dynamic_motion_ratio_mean", 0.0)) for row in records
    ]
    motion_quality_means = [
        float(row.get("motion_quality_mean", 0.0)) for row in records
    ]
    motion_floor = record.get("positive_advantage_motion_floor")
    draw.text(
        (left, 22),
        "DiffusionNFT: mean metrics on 6 fixed validation cases",
        fill=(17, 24, 39),
    )
    draw_panel(0, vjepa_means, "V-JEPA physics reward", (37, 99, 235))
    draw_panel(
        1,
        dynamic_means,
        "Dynamic motion ratio (absolute feasibility)",
        (234, 88, 12),
        reference=motion_floor,
    )
    draw_panel(
        2,
        motion_quality_means,
        "Motion-quality monitor / hard-gate pass rate",
        (22, 163, 74),
    )
    draw.text(
        (width // 2 - 50, height - 28),
        "RL optimizer step",
        fill=(17, 24, 39),
    )
    curve_path = result_dir / "reward_curve.png"
    canvas.save(curve_path)
    return jsonl_path, curve_path


def fixed_monitor_metrics(reward, diagnostics, nft_config, monitor_config):
    vjepa = float(diagnostics.get("self_predictor_reward", reward))
    dynamic = float(diagnostics["dynamic_motion_ratio"])
    axis_name = str(monitor_config.get("motion_axis_name", "motion_quality"))
    axis_spec = (nft_config.get("standardized_reward_axes") or {}).get(axis_name)
    if axis_spec and axis_spec.get("transform") == "motion_conjunction":
        center = float(axis_spec["center"])
        sigma = float(axis_spec["sigma"])
        if sigma <= 0:
            raise ValueError("fixed monitor motion-conjunction sigma must be > 0")
        smoothness_source = str(
            axis_spec.get("smoothness_source", "motion_smoothness")
        )
        flicker_source = str(
            axis_spec.get("flicker_source", "temporal_flickering")
        )
        smoothness = max(float(diagnostics[smoothness_source]), 0.0)
        flicker = max(float(diagnostics[flicker_source]), 0.0)
        gaussian_motion = float(
            torch.exp(
                torch.tensor(-0.5 * ((dynamic - center) / sigma) ** 2)
            ).item()
        )
        motion_quality = gaussian_motion * (smoothness * flicker) ** 0.5
    else:
        if "constraint_pass" not in diagnostics:
            raise KeyError(
                "hard-gate fixed monitoring requires constraint_pass diagnostics"
            )
        motion_quality = float(diagnostics["constraint_pass"])
    return {
        "vjepa": vjepa,
        "dynamic_motion_ratio": dynamic,
        "motion_quality": motion_quality,
        "dynamic_lower_pass": float(
            diagnostics.get("constraint_dynamic_lower_pass", 1.0)
        ),
        "dynamic_upper_pass": float(
            diagnostics.get("constraint_dynamic_upper_pass", 1.0)
        ),
        "imaging_quality_pass": float(
            diagnostics.get("constraint_imaging_quality_pass", 1.0)
        ),
        "temporal_flickering_pass": float(
            diagnostics.get("constraint_temporal_flickering_pass", 1.0)
        ),
        "gate_pass": float(diagnostics.get("constraint_pass", 1.0)),
    }


def rollout_artifact_paths(
    artifact_root,
    optimizer_step,
    rollout_step,
    rank,
    local_candidate_id,
    candidates_per_rank,
):
    group_dir = (
        Path(artifact_root)
        / f"step-{int(optimizer_step):08d}"
        / f"group-{int(rollout_step):08d}"
    )
    group_dir.mkdir(parents=True, exist_ok=True)
    global_candidate_id = int(rank) * int(candidates_per_rank) + int(
        local_candidate_id
    )
    stem = (
        f"candidate-{global_candidate_id:03d}"
        f"-rank-{int(rank):02d}-local-{int(local_candidate_id):02d}"
    )
    return (
        group_dir / f"{stem}-rollout.mp4",
        group_dir / f"{stem}-vjepa-features.mp4",
    )


@torch.no_grad()
def rollout(
    model,
    shared,
    positive,
    negative,
    latent_template,
    steps,
    deterministic,
    decode,
    cfg_scale=1.0,
    sigma_shift=5.0,
    seed=None,
    anchor_first_frame_latent=False,
    tiled=True,
    tile_size=(30, 52),
    tile_stride=(15, 26),
    policy_mode="old",
):
    raw = model.module if hasattr(model, "module") else model
    pipe = raw.pipe
    latent = pipe.generate_noise(
        tuple(latent_template.shape),
        seed=seed,
        rand_device="cpu",
        device=latent_template.device,
        torch_dtype=latent_template.dtype,
    )
    first_frame_latents = None
    if anchor_first_frame_latent:
        first_frame_latents = shared.get("first_frame_latents")
        if first_frame_latents is None:
            raise ValueError(
                "anchor_first_frame_latent requires first_frame_latents"
            )
        expected_shape = (
            latent.shape[0], latent.shape[1], 1,
            latent.shape[3], latent.shape[4],
        )
        if tuple(first_frame_latents.shape) != expected_shape:
            raise ValueError(
                "first_frame_latents shape mismatch: "
                f"expected={expected_shape}, "
                f"got={tuple(first_frame_latents.shape)}"
            )
        first_frame_latents = first_frame_latents.to(
            device=latent.device, dtype=latent.dtype
        )
        latent[:, :, :1].copy_(first_frame_latents)
    pipe.scheduler.set_timesteps(steps, shift=float(sigma_shift))
    timesteps = pipe.scheduler.timesteps.to(pipe.device)
    for idx, t in enumerate(timesteps):
        timestep = t.reshape(1).to(dtype=pipe.torch_dtype, device=pipe.device)
        velocity = guided_model_prediction(
            model, shared, positive, negative, timestep, latent,
            policy_mode, cfg_scale,
        )
        if deterministic:
            latent = pipe.scheduler.step(velocity, t, latent)
        else:
            sigma = pipe.scheduler.sigmas[idx].to(latent.device)
            next_sigma = (
                pipe.scheduler.sigmas[idx + 1].to(latent.device)
                if idx + 1 < len(pipe.scheduler.sigmas) else sigma.new_zeros(())
            )
            mean = pipe.scheduler.step(velocity, t, latent)
            latent = mean + torch.randn_like(mean) * (sigma - next_sigma).abs().sqrt()
        if first_frame_latents is not None:
            latent[:, :, :1].copy_(first_frame_latents)
    video = None
    if decode:
        vae_dtype = next(pipe.vae.model.parameters()).dtype
        video = tensor_video_to_tchw(
            pipe.vae.decode(
                latent.to(dtype=vae_dtype),
                device=pipe.device,
                tiled=bool(tiled),
                tile_size=tuple(tile_size),
                tile_stride=tuple(tile_stride),
            )
        )
    return latent.detach(), video


def inference_only_sample(data):
    sample = dict(data)
    frames = data["video"]
    if not frames:
        raise ValueError("Dataset sample has no input frames")
    sample["video"] = [frames[0]] * len(frames)
    return sample


@torch.no_grad()
def run_rollout_only(
    model,
    dataset,
    cfg,
    output_path,
    sample_index=0,
    seed=None,
    steps=50,
    policy_mode="current",
):
    nc = cfg["nft"]
    sample_index = int(sample_index)
    if sample_index < 0 or sample_index >= len(dataset):
        raise IndexError(
            f"rollout sample index {sample_index} is outside [0, {len(dataset)})"
        )
    raw = model.module if hasattr(model, "module") else model
    raw.eval()
    raw.pipe.dit.eval()
    for layer in iter_dual_lora(raw.pipe.dit):
        for branch in (
            layer.current_A, layer.current_B, layer.old_A, layer.old_B,
            layer.reference_A, layer.reference_B,
        ):
            branch.to(device=raw.pipe.device, dtype=raw.pipe.torch_dtype)
    data = inference_only_sample(dataset[sample_index])
    cfg_scale = float(nc.get("cfg_scale", 1.0))
    infer_steps = int(50 if steps is None else steps)
    raw.pipe.scheduler.set_timesteps(1000, training=True)
    shared, positive, negative = raw.prepare_sample(
        data,
        negative_prompt=str(nc.get("negative_prompt", "")),
        cfg_scale=cfg_scale,
        use_input_video=bool(nc.get("use_input_video", False)),
        tiled=bool(nc.get("tiled", True)),
        tile_size=tuple(nc.get("tile_size", [30, 52])),
        tile_stride=tuple(nc.get("tile_stride", [15, 26])),
    )
    latent_template = shared.pop("latents").detach()
    shared = model_shared_inputs(raw.pipe, shared)
    rollout_seed = int(cfg.get("seed", 42) if seed is None else seed)
    _, video = rollout(
        model,
        shared,
        positive,
        negative,
        latent_template,
        infer_steps,
        bool(nc.get("deterministic_rollout", True)),
        True,
        policy_mode=policy_mode,
        cfg_scale=cfg_scale,
        sigma_shift=float(nc.get("sigma_shift", 5.0)),
        seed=rollout_seed,
        anchor_first_frame_latent=bool(
            nc.get("anchor_first_frame_latent", False)
        ),
        tiled=bool(nc.get("tiled", True)),
        tile_size=tuple(nc.get("tile_size", [30, 52])),
        tile_stride=tuple(nc.get("tile_stride", [15, 26])),
    )
    saved = save_rollout_video(
        video, output_path, int(nc.get("rollout_video_fps", 16))
    )
    print(
        "Configured-policy rollout saved: "
        f"path={saved}, sample_index={sample_index}, seed={rollout_seed}, "
        f"policy={policy_mode}, cfg_scale={cfg_scale}, "
        f"steps={infer_steps}, "
        f"shape={tuple(latent_template.shape)}"
    )
    return saved


@torch.no_grad()
def run_post_update_monitor(
    model,
    dataset,
    cfg,
    output_root,
    optimizer_step,
    process_index,
    world_size,
    reward_backend,
    reward_runner,
    force_attr_head,
    force_attr_k,
    reward_cache,
    monitor_motion_centers=None,
):
    monitor = cfg.get("post_update_eval", {})
    if not monitor.get("enabled", False):
        return None
    if dataset is None or len(dataset) < 1:
        raise ValueError("post-update monitor dataset is empty")
    raw = model.module if hasattr(model, "module") else model
    raw.eval()
    raw.pipe.dit.eval()
    fixed_across_steps = bool(monitor.get("fixed_across_steps", False))
    configured_indices = monitor.get("sample_indices")
    if configured_indices is not None:
        if (
            not isinstance(configured_indices, (list, tuple))
            or not configured_indices
        ):
            raise ValueError(
                "post_update_eval.sample_indices must be a non-empty list"
            )
        if len(configured_indices) != int(world_size):
            raise ValueError(
                "post_update_eval.sample_indices length must equal world size: "
                f"{len(configured_indices)} != {world_size}"
            )
        sample_index = int(configured_indices[int(process_index)])
    elif fixed_across_steps:
        sample_index = (
            int(monitor.get("sample_index_start", 0)) + int(process_index)
        ) % len(dataset)
    else:
        sample_index = (
            (int(optimizer_step) - 1) * int(world_size) + int(process_index)
        ) % len(dataset)
    if sample_index < 0 or sample_index >= len(dataset):
        raise IndexError(
            "post-update monitor sample index "
            f"{sample_index} is outside [0, {len(dataset)})"
        )
    source_data = dataset[sample_index]
    gt_frames = list(source_data["video"])
    data = inference_only_sample(source_data)
    raw.pipe.scheduler.set_timesteps(1000, training=True)
    shared, positive, negative = raw.prepare_sample(
        data,
        negative_prompt=str(monitor.get("negative_prompt", "")),
        cfg_scale=float(monitor.get("cfg_scale", 5.0)),
        use_input_video=False,
        tiled=bool(monitor.get("tiled", True)),
        tile_size=tuple(monitor.get("tile_size", [30, 52])),
        tile_stride=tuple(monitor.get("tile_stride", [15, 26])),
    )
    control_latent = raw.pipe._force_attr_control_latents
    if control_latent is not None:
        control_latent = control_latent.detach()
    latent_template = shared.pop("latents").detach()
    shared = model_shared_inputs(raw.pipe, shared)
    configured_seeds = monitor.get("seeds")
    if configured_seeds is not None:
        if (
            not isinstance(configured_seeds, (list, tuple))
            or not configured_seeds
        ):
            raise ValueError("post_update_eval.seeds must be a non-empty list")
        if len(configured_seeds) != int(world_size):
            raise ValueError(
                "post_update_eval.seeds length must equal world size: "
                f"{len(configured_seeds)} != {world_size}"
            )
        monitor_seed = int(configured_seeds[int(process_index)])
    elif fixed_across_steps:
        monitor_seed = int(monitor.get("seed", 20260817)) + int(process_index)
    else:
        monitor_seed = (
            int(monitor.get("seed", 20260817))
            + int(optimizer_step) * int(world_size)
            + int(process_index)
        )
    generated_latent, video = rollout(
        raw,
        shared,
        positive,
        negative,
        latent_template,
        int(monitor.get("num_inference_steps", 30)),
        bool(monitor.get("deterministic", True)),
        True,
        cfg_scale=float(monitor.get("cfg_scale", 5.0)),
        sigma_shift=float(monitor.get("sigma_shift", 5.0)),
        seed=monitor_seed,
        anchor_first_frame_latent=False,
        tiled=bool(monitor.get("tiled", True)),
        tile_size=tuple(monitor.get("tile_size", [30, 52])),
        tile_stride=tuple(monitor.get("tile_stride", [15, 26])),
        policy_mode="current",
    )
    monitor_use_region_reweight = bool(
        monitor.get(
            "use_region_reweight",
            cfg.get("nft", {}).get("use_region_reweight", True),
        )
    )
    attribution = None
    if monitor_use_region_reweight and force_attr_head is not None:
        attribution = force_attribution_energy(
            force_attr_head,
            generated_latent,
            control_latent,
            int(force_attr_k),
        ).detach().cpu()
    cache_key = int(sample_index)
    if cache_key not in reward_cache:
        ground_truth_video = pil_video_to_tchw(gt_frames)
        reward_cache[cache_key] = {
            "ground_truth_video": ground_truth_video,
        }
    cached_reward_inputs = reward_cache[cache_key]
    reward, reward_diagnostics = reward_value(
        reward_backend,
        reward_runner,
        generated_latent,
        video,
        cached_reward_inputs["ground_truth_video"],
        attribution,
        prompt=str(source_data.get("prompt") or ""),
        constraint_metric_center=(
            monitor_motion_centers[int(sample_index)]
            if monitor_motion_centers is not None else None
        ),
    )
    reward_diagnostics["constraint_case_index"] = float(
        source_data["dataset_idx"]
    )
    reward_diagnostics["region_reweight_active"] = float(
        monitor_use_region_reweight
    )
    monitor_metrics = fixed_monitor_metrics(
        float(reward.item()),
        reward_diagnostics,
        cfg.get("nft", {}),
        monitor,
    )
    save_path = (
        Path(output_root)
        / "post_update_forceprompting"
        / f"step-{int(optimizer_step):08d}"
        / (
            f"rank-{int(process_index):02d}"
            f"-case-{int(sample_index):05d}"
            f"-seed-{int(monitor_seed):010d}.mp4"
        )
    )
    return {
        "path": save_rollout_video(
            video, save_path, int(monitor.get("save_fps", 10))
        ),
        "sample_index": int(sample_index),
        "seed": int(monitor_seed),
        "reward": float(reward.item()),
        "monitor_metrics": monitor_metrics,
        "reward_diagnostics": reward_diagnostics,
    }


def validate_fixed_monitor_config(monitor, dataset_length, world_size):
    if not monitor.get("enabled", False):
        return
    indices = monitor.get("sample_indices")
    seeds = monitor.get("seeds")
    names = monitor.get("case_names")
    if indices is None or seeds is None or names is None:
        raise ValueError(
            "post_update_eval requires sample_indices, seeds, and case_names "
            "for fixed reward monitoring"
        )
    if len(indices) != int(world_size):
        raise ValueError(
            "post_update_eval.sample_indices must contain exactly one case per "
            f"rank: {len(indices)} != {world_size}"
        )
    if len(seeds) != len(indices) or len(names) != len(indices):
        raise ValueError(
            "post_update_eval sample_indices, seeds, and case_names must have "
            "the same length"
        )
    invalid = [int(index) for index in indices if not 0 <= int(index) < dataset_length]
    if invalid:
        raise IndexError(
            f"post_update_eval contains dataset indices outside [0,{dataset_length}): "
            f"{invalid}"
        )
    if len(set(str(name) for name in names)) != len(names):
        raise ValueError("post_update_eval.case_names must be unique")


def resolve_reward(config, accelerator):
    rc = config["nft"]
    backend = rc.get("reward_backend", "wmreward_remote")
    if backend == "wmreward_remote":
        urls = rc.get("wmreward_server_urls", [])
        if not urls:
            raise ValueError(
                "wmreward_remote requires nft.wmreward_server_urls"
            )
        return backend, RemoteWMReward(
            urls[accelerator.process_index % len(urls)],
            rc.get("wmreward_server_timeout", 1200),
            rc.get("region_attribution_threshold", 0.65),
            rc.get("region_weight_power", 1.0),
            rc.get("region_reward_metric", "negative_l1"),
            rc.get("vjepa_motion_threshold", 0.02),
            rc.get("vjepa_motion_scale", 0.10),
            rc.get("self_predictor_reward_weight", 1.0),
            rc.get("gt_encoder_reward_weight", 0.0),
            rc.get("vbench_temporal_reward_weight", 0.15),
            rc.get("vbench_visual_reward_weight", 0.65),
            rc.get("vbench_consistency_reward_weight", 0.10),
            rc.get("vbench_dynamic_reward_weight", 0.10),
            rc.get("physforce_vlm_quality_reward_weight", 0.30),
            rc.get("motion_smoothness_mix", 0.08),
            rc.get("temporal_flickering_mix", 0.07),
            rc.get("aesthetic_quality_mix", 0.25),
            rc.get("imaging_quality_mix", 0.40),
            rc.get("background_consistency_mix", 0.05),
            rc.get("subject_consistency_mix", 0.05),
            rc.get("dynamic_soft_temperature", 0.25),
            rc.get("motion_smoothness_floor", 0.975),
            rc.get("temporal_flickering_floor", 0.950),
            rc.get("aesthetic_quality_floor", 0.380),
            rc.get("imaging_quality_floor", 0.530),
            rc.get("motion_smoothness_temperature", 0.005),
            rc.get("temporal_flickering_temperature", 0.010),
            rc.get("aesthetic_quality_temperature", 0.030),
            rc.get("imaging_quality_temperature", 0.030),
            rc.get("vbench_only", False),
            rc.get("apply_quality_gate", True),
            rc.get("constraint_metric", ""),
            rc.get("constraint_threshold", 0.0),
            rc.get("constraint_scale", 1.0),
            rc.get("constraint_penalty_base", -1.0),
            rc.get("constraint_mode", "hard_penalty"),
            rc.get("constraint_motion_smoothness_floor", 0.0),
            rc.get("constraint_temporal_flickering_floor", 0.0),
            rc.get("constraint_upper_threshold", 1.0e9),
            rc.get("constraint_imaging_quality_floor", 0.0),
            rc.get("constraint_metric_center", 1.0),
        )
    raise ValueError(f"Unsupported reward backend: {backend}")


def reward_value(
    backend,
    runner,
    generated_latent,
    generated_video,
    ground_truth_video,
    attribution,
    prompt="",
    vjepa_visualization_path=None,
    vjepa_visualization_fps=4,
    constraint_metric_center=None,
):
    if backend != "wmreward_remote":
        raise ValueError(f"Unsupported reward backend: {backend}")
    score, diagnostics = runner(
        generated_video,
        ground_truth_video,
        attribution,
        prompt=prompt,
        vjepa_visualization_path=vjepa_visualization_path,
        vjepa_visualization_fps=vjepa_visualization_fps,
        constraint_metric_center=constraint_metric_center,
    )
    return torch.tensor(score, device=generated_latent.device), diagnostics


@torch.no_grad()
def load_or_calibrate_base_motion_centers(
    model,
    dataset,
    cfg,
    accelerator,
    reward_runner,
):
    nc = cfg["nft"]
    if str(nc.get("constraint_metric_center_mode", "scalar")) != "per_case_base":
        return None
    cache_path = Path(str(nc["constraint_case_center_cache"]))
    case_count = len(dataset.meta_list)
    calibration_steps = int(
        nc.get("constraint_case_center_num_inference_steps", 30)
    )
    calibration_seed = int(nc.get("constraint_case_center_seed", 20260826))
    minimum_center = float(nc.get("constraint_case_center_min", 0.02))
    if calibration_steps < 1:
        raise ValueError(
            "nft.constraint_case_center_num_inference_steps must be positive"
        )
    if minimum_center <= 0:
        raise ValueError("nft.constraint_case_center_min must be positive")

    def read_cache():
        if not cache_path.is_file():
            return None
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        if (
            int(payload.get("version", 0)) != 1
            or int(payload.get("num_cases", -1)) != case_count
            or int(payload.get("num_inference_steps", -1)) != calibration_steps
            or int(payload.get("seed", -1)) != calibration_seed
        ):
            return None
        centers = {
            int(key): float(value)
            for key, value in payload.get("centers", {}).items()
        }
        if set(centers) != set(range(case_count)):
            return None
        if any(
            not np.isfinite(value) or value < minimum_center
            for value in centers.values()
        ):
            return None
        return centers

    cached = read_cache()
    cache_ready = torch.tensor(
        int(cached is not None), device=accelerator.device, dtype=torch.int32
    )
    if accelerator.num_processes > 1:
        dist.all_reduce(cache_ready, op=dist.ReduceOp.MIN)
    if int(cache_ready.item()) == 1:
        if accelerator.is_main_process:
            print(
                "Loaded per-case base motion centers: "
                f"cases={case_count}, cache={cache_path}",
                flush=True,
            )
        return cached

    raw = accelerator.unwrap_model(model)
    raw.pipe.dit.eval()
    local_centers = {}
    local_indices = list(
        range(accelerator.process_index, case_count, accelerator.num_processes)
    )
    for position, sample_index in enumerate(local_indices, start=1):
        data = dataset[sample_index]
        ground_truth_video = pil_video_to_tchw(list(data["video"]))
        raw.pipe.scheduler.set_timesteps(1000, training=True)
        shared, positive, negative = raw.prepare_sample(
            inference_only_sample(data),
            negative_prompt=str(nc.get("negative_prompt", "")),
            cfg_scale=float(nc.get("cfg_scale", 5.0)),
            use_input_video=bool(nc.get("use_input_video", False)),
            tiled=bool(nc.get("tiled", True)),
            tile_size=tuple(nc.get("tile_size", [30, 52])),
            tile_stride=tuple(nc.get("tile_stride", [15, 26])),
        )
        latent_template = shared.pop("latents").detach()
        shared = model_shared_inputs(raw.pipe, shared)
        _, video = rollout(
            model,
            shared,
            positive,
            negative,
            latent_template,
            calibration_steps,
            bool(nc.get("deterministic_rollout", True)),
            True,
            cfg_scale=float(nc.get("cfg_scale", 5.0)),
            sigma_shift=float(nc.get("sigma_shift", 5.0)),
            seed=calibration_seed + sample_index,
            anchor_first_frame_latent=False,
            tiled=bool(nc.get("tiled", True)),
            tile_size=tuple(nc.get("tile_size", [30, 52])),
            tile_stride=tuple(nc.get("tile_stride", [15, 26])),
            policy_mode="old",
        )
        _, diagnostic = reward_runner(
            video,
            ground_truth_video,
            None,
            prompt=str(data.get("prompt") or ""),
            dynamic_only=True,
        )
        raw_center = float(diagnostic["dynamic_motion_ratio"])
        local_centers[int(sample_index)] = max(raw_center, minimum_center)
        print(
            "BASE_MOTION_CALIBRATION "
            f"rank={accelerator.process_index} "
            f"progress={position}/{len(local_indices)} "
            f"case={sample_index} raw={raw_center:.6f} "
            f"center={local_centers[int(sample_index)]:.6f}",
            flush=True,
        )
        del data, shared, positive, negative, latent_template, video
        torch.cuda.empty_cache()

    if accelerator.num_processes > 1:
        gathered = [None] * accelerator.num_processes
        dist.all_gather_object(gathered, local_centers)
    else:
        gathered = [local_centers]
    centers = {}
    for shard in gathered:
        centers.update({int(key): float(value) for key, value in shard.items()})
    if set(centers) != set(range(case_count)):
        raise RuntimeError(
            "base-motion calibration did not cover every case: "
            f"got={len(centers)}, expected={case_count}"
        )
    if accelerator.is_main_process:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "num_cases": case_count,
            "num_inference_steps": calibration_steps,
            "seed": calibration_seed,
            "minimum_center": minimum_center,
            "centers": {
                str(key): centers[key] for key in sorted(centers)
            },
        }
        cache_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(
            "Saved per-case base motion centers: "
            f"cases={case_count}, cache={cache_path}",
            flush=True,
        )
    accelerator.wait_for_everyone()
    return centers


@torch.no_grad()
def load_or_calibrate_monitor_motion_centers(
    model,
    dataset,
    cfg,
    accelerator,
    reward_runner,
):
    monitor = cfg.get("post_update_eval", {})
    nc = cfg["nft"]
    if (
        dataset is None
        or not monitor.get("enabled", False)
        or str(nc.get("constraint_metric_center_mode", "scalar"))
        != "per_case_base"
    ):
        return None
    configured_indices = [int(value) for value in monitor["sample_indices"]]
    configured_seeds = [int(value) for value in monitor["seeds"]]
    if len(configured_indices) != accelerator.num_processes:
        raise ValueError(
            "fixed monitor base-motion calibration requires exactly one case "
            "per rank"
        )
    cache_path = Path(str(monitor["constraint_case_center_cache"]))
    calibration_steps = int(
        monitor.get(
            "constraint_case_center_num_inference_steps",
            monitor.get("num_inference_steps", 40),
        )
    )
    minimum_center = float(
        monitor.get(
            "constraint_case_center_min",
            nc.get("constraint_case_center_min", 0.02),
        )
    )
    if calibration_steps < 1:
        raise ValueError(
            "post_update_eval.constraint_case_center_num_inference_steps "
            "must be positive"
        )
    if minimum_center <= 0:
        raise ValueError(
            "post_update_eval.constraint_case_center_min must be positive"
        )

    def read_cache():
        if not cache_path.is_file():
            return None
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        if (
            int(payload.get("version", 0)) != 1
            or [int(v) for v in payload.get("sample_indices", [])]
            != configured_indices
            or [int(v) for v in payload.get("seeds", [])]
            != configured_seeds
            or int(payload.get("num_inference_steps", -1))
            != calibration_steps
        ):
            return None
        centers = {
            int(key): float(value)
            for key, value in payload.get("centers", {}).items()
        }
        if set(centers) != set(configured_indices):
            return None
        if any(
            not np.isfinite(value) or value < minimum_center
            for value in centers.values()
        ):
            return None
        return centers

    cached = read_cache()
    cache_ready = torch.tensor(
        int(cached is not None), device=accelerator.device, dtype=torch.int32
    )
    if accelerator.num_processes > 1:
        dist.all_reduce(cache_ready, op=dist.ReduceOp.MIN)
    if int(cache_ready.item()) == 1:
        if accelerator.is_main_process:
            print(
                "Loaded fixed-monitor base motion centers: "
                f"cases={len(configured_indices)}, cache={cache_path}",
                flush=True,
            )
        return cached

    process_index = int(accelerator.process_index)
    sample_index = configured_indices[process_index]
    monitor_seed = configured_seeds[process_index]
    data = dataset[sample_index]
    ground_truth_video = pil_video_to_tchw(list(data["video"]))
    raw = accelerator.unwrap_model(model)
    raw.pipe.dit.eval()
    raw.pipe.scheduler.set_timesteps(1000, training=True)
    shared, positive, negative = raw.prepare_sample(
        inference_only_sample(data),
        negative_prompt=str(monitor.get("negative_prompt", "")),
        cfg_scale=float(monitor.get("cfg_scale", 5.0)),
        use_input_video=False,
        tiled=bool(monitor.get("tiled", True)),
        tile_size=tuple(monitor.get("tile_size", [30, 52])),
        tile_stride=tuple(monitor.get("tile_stride", [15, 26])),
    )
    latent_template = shared.pop("latents").detach()
    shared = model_shared_inputs(raw.pipe, shared)
    _, video = rollout(
        model,
        shared,
        positive,
        negative,
        latent_template,
        calibration_steps,
        bool(monitor.get("deterministic", True)),
        True,
        cfg_scale=float(monitor.get("cfg_scale", 5.0)),
        sigma_shift=float(monitor.get("sigma_shift", 5.0)),
        seed=monitor_seed,
        anchor_first_frame_latent=False,
        tiled=bool(monitor.get("tiled", True)),
        tile_size=tuple(monitor.get("tile_size", [30, 52])),
        tile_stride=tuple(monitor.get("tile_stride", [15, 26])),
        policy_mode="old",
    )
    _, diagnostic = reward_runner(
        video,
        ground_truth_video,
        None,
        prompt=str(data.get("prompt") or ""),
        dynamic_only=True,
    )
    raw_center = float(diagnostic["dynamic_motion_ratio"])
    local_centers = {sample_index: max(raw_center, minimum_center)}
    print(
        "MONITOR_BASE_MOTION_CALIBRATION "
        f"rank={process_index} case={sample_index} seed={monitor_seed} "
        f"raw={raw_center:.6f} center={local_centers[sample_index]:.6f}",
        flush=True,
    )
    del data, shared, positive, negative, latent_template, video
    torch.cuda.empty_cache()

    if accelerator.num_processes > 1:
        gathered = [None] * accelerator.num_processes
        dist.all_gather_object(gathered, local_centers)
    else:
        gathered = [local_centers]
    centers = {}
    for shard in gathered:
        centers.update({int(key): float(value) for key, value in shard.items()})
    if set(centers) != set(configured_indices):
        raise RuntimeError(
            "fixed-monitor base-motion calibration did not cover every case: "
            f"got={sorted(centers)}, expected={sorted(configured_indices)}"
        )
    if accelerator.is_main_process:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "sample_indices": configured_indices,
            "seeds": configured_seeds,
            "num_inference_steps": calibration_steps,
            "minimum_center": minimum_center,
            "centers": {
                str(key): centers[key] for key in sorted(centers)
            },
        }
        cache_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(
            "Saved fixed-monitor base motion centers: "
            f"cases={len(centers)}, cache={cache_path}",
            flush=True,
        )
    accelerator.wait_for_everyone()
    return centers


def model_shared_inputs(pipe, shared):
    accepted = set(inspect.signature(pipe.model_fn).parameters)
    accepted.add("first_frame_latents")
    return {
        k: v for k, v in shared.items()
        if k in accepted and not k.startswith("_")
    }


def move_nested(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device=device, non_blocking=True)
    if isinstance(value, dict):
        return {k: move_nested(v, device) for k, v in value.items()}
    if isinstance(value, list):
        return [move_nested(v, device) for v in value]
    if isinstance(value, tuple):
        return tuple(move_nested(v, device) for v in value)
    return value


def synchronized_time(device):
    device = torch.device(device)
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
    return time.perf_counter()


def save_checkpoint(accelerator, model, optimizer, scheduler, output, step):
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        raw = accelerator.unwrap_model(model)
        folder = Path(output) / f"checkpoint-{step:08d}"
        folder.mkdir(parents=True, exist_ok=True)
        save_file(adapter_state_dict(raw.pipe.dit), str(folder / "nft_adapters.safetensors"))
        torch.save(
            {
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "step": step,
            },
            folder / "trainer_state.pt",
        )
        latest = Path(output) / "latest"
        if latest.is_symlink() or latest.exists():
            latest.unlink()
        latest.symlink_to(folder.name)
    accelerator.wait_for_everyone()


def load_checkpoint(model, optimizer, scheduler, adapters, state):
    raw = model.module if hasattr(model, "module") else model
    load_adapter_state_dict(
        raw.pipe.dit, load_file(str(adapters))
    )
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    return state["step"]


def prepare_resume(checkpoint, output_template, accelerator, *, training):
    paths_and_error = [None, None]
    if accelerator.is_main_process:
        try:
            paths_and_error[0] = resolve_stage2_resume(
                checkpoint, output_template, training=training
            )
        except (OSError, ValueError) as exc:
            paths_and_error[1] = str(exc)
    if accelerator.num_processes > 1:
        dist.broadcast_object_list(paths_and_error, src=0)
    paths, error = paths_and_error
    if error is not None:
        raise RuntimeError(f"Cannot use Stage 2 checkpoint {checkpoint!r}: {error}")
    adapters, state_path = paths
    with safe_open(str(adapters), framework="pt", device="cpu") as tensors:
        keys = tensors.keys()
        if not any(".current_A." in key for key in keys):
            raise ValueError(f"Stage 2 checkpoint has no current-policy adapters: {adapters}")
    state = None
    if state_path is not None:
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        optimizer_state = state.get("optimizer") if isinstance(state, dict) else None
        if (
            not isinstance(optimizer_state, dict)
            or not isinstance(optimizer_state.get("state"), dict)
            or not isinstance(optimizer_state.get("param_groups"), list)
            or not optimizer_state["param_groups"]
            or not isinstance(state.get("scheduler"), dict)
        ):
            raise ValueError(f"Invalid Stage 2 optimizer or scheduler state: {state_path}")
        validate_stage2_step(adapters, state.get("step"))
    return adapters, state


def build_model(args, cfg, accelerator):
    model = PhysForceNFTModule(
        model_paths=cfg.get("model_paths"),
        model_id_with_origin_paths=cfg.get("model_id_with_origin_paths"),
        resume_from_path=cfg.get("resume_from_path"),
        tokenizer_path=cfg.get("tokenizer_path"),
        trainable_models=None,
        finetune_mode=cfg.get("finetune_mode", "full"),
        lora_base_model=cfg.get("lora_base_model"),
        lora_target_modules=cfg.get("lora_target_modules", ""),
        lora_rank=cfg.get("lora_rank", 32),
        lora_checkpoint=cfg.get("lora_checkpoint"),
        use_gradient_checkpointing=cfg.get("use_gradient_checkpointing", True),
        use_gradient_checkpointing_offload=cfg.get(
            "use_gradient_checkpointing_offload", False
        ),
        extra_inputs=cfg.get("extra_inputs", "control_video,reference_image"),
        task="sft",
        device=accelerator.device,
        no_control_prob=cfg.get("no_control_prob", 0.0),
        no_image_prob=cfg.get("no_image_prob", 0.0),
        no_prompt_prob=cfg.get("no_prompt_prob", 0.0),
        main_dit_resume_path=cfg.get("main_dit_resume_path"),
        enable_rgba_control=cfg.get("enable_rgba_control", False),
        rgba_control_hidden_dim=cfg.get("rgba_control_hidden_dim", 32),
        rgba_control_latent_channels=cfg.get(
            "rgba_control_latent_channels", 16
        ),
        rgba_control_input_channels=cfg.get("rgba_control_input_channels", 4),
        rgba_control_adapter_resume_path=cfg.get(
            "rgba_control_adapter_resume_path"
        ),
    )
    nc = cfg["nft"]
    model.requires_grad_(False)
    count = inject_dual_lora(
        model.pipe.dit,
        rank=nc.get("lora_rank", 32),
        alpha=nc.get("lora_alpha", 64.0),
        dropout=nc.get("lora_dropout", 0.0),
    )
    update_old_adapter(model.pipe.dit, 0.0)
    reset_reference_adapter(model.pipe.dit)
    if accelerator.is_main_process:
        trainable = sum(p.numel() for p in current_parameters(model.pipe.dit))
        print(f"Injected dual NFT LoRA into {count} native Wan Linear layers")
        print(f"Trainable current-policy parameters: {trainable:,}")
    return model


def load_nft_adapters_for_inference(model, checkpoint_path):
    raw = model.module if hasattr(model, "module") else model
    target = resolve_nft_checkpoint(checkpoint_path)
    load_adapter_state_dict(raw.pipe.dit, load_file(str(target)))
    return target


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--sanity-check-only", action="store_true")
    parser.add_argument("--rollout-only", action="store_true")
    parser.add_argument("--rollout-index", type=int, default=0)
    parser.add_argument("--rollout-seed", type=int, default=None)
    parser.add_argument("--rollout-output", type=str, default=None)
    parser.add_argument("--rollout-checkpoint", type=str, default=None)
    parser.add_argument("--rollout-data-root", nargs="+", default=None)
    parser.add_argument("--rollout-steps", type=int, default=50)
    parser.add_argument(
        "--rollout-policy",
        choices=("current", "old", "reference", "base"),
        default="current",
    )
    args = parser.parse_args()
    cfg = load_training_config(args.config)
    if args.rollout_only and args.rollout_data_root:
        cfg["data_root"] = [str(Path(p).expanduser().resolve()) for p in args.rollout_data_root]
        cfg["dataset_repeat"] = 1
    wandb_cfg = cfg.get("wandb", {})
    wandb_enabled = bool(wandb_cfg.get("enabled", True)) and not args.rollout_only
    wandb_mode = str(
        os.environ.get(
            "PHYSFORCE_WANDB_MODE_OVERRIDE",
            os.environ.get("PHYSFORCE_WANDB_MODE_OVERRIDE", wandb_cfg.get("mode", "online")),
        )
    ).strip().lower()
    if wandb_mode not in {"online", "offline"}:
        raise ValueError(
            "W&B mode must be 'online' or 'offline', got "
            f"{wandb_mode!r}"
        )
    if wandb_enabled:
        os.environ["WANDB_MODE"] = wandb_mode
        os.environ.setdefault("WANDB_INIT_TIMEOUT", "30")
        os.environ.setdefault("WANDB_HTTP_TIMEOUT", "15")
        wandb_cfg["resolved_mode"] = wandb_mode
    timeout = timedelta(seconds=int(cfg.get("ddp_timeout_seconds", 7200)))
    accelerator = accelerate.Accelerator(
        gradient_accumulation_steps=1,
        mixed_precision=cfg.get("mixed_precision", "bf16"),
        log_with="wandb" if wandb_enabled else None,
        kwargs_handlers=[
            accelerate.DistributedDataParallelKwargs(find_unused_parameters=False),
            accelerate.InitProcessGroupKwargs(timeout=timeout),
        ],
    )
    if args.rollout_only and accelerator.num_processes != 1:
        raise ValueError("--rollout-only must be launched with one process")
    checkpoint = (
        args.rollout_checkpoint
        if args.rollout_only and args.rollout_checkpoint is not None
        else cfg.get("resume_from_checkpoint")
    )
    checkpoint_path = trainer_state = None
    if checkpoint is not None:
        checkpoint_path, trainer_state = prepare_resume(
            checkpoint, cfg["output_path"], accelerator, training=not args.rollout_only
        )
    if not args.rollout_only:
        max_steps = int(cfg.get("max_train_steps", 20000))
        sanity_check_only = args.sanity_check_only or cfg["nft"].get("sanity_check_only", False)
        if (
            trainer_state is not None
            and not sanity_check_only
            and trainer_state["step"] >= max_steps
        ):
            if accelerator.is_main_process:
                print(
                    f"Stage 2 checkpoint {checkpoint_path} is already at step "
                    f"{trainer_state['step']}; requested maximum is {max_steps}."
                )
            return
    seed = int(cfg.get("seed", 42))
    accelerate.utils.set_seed(seed, device_specific=True)
    if bool(cfg.get("allow_tf32", False)) and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    timestamp_holder = [
        time.strftime("%Y%m%d%H%M%S") if accelerator.is_main_process else None
    ]
    if accelerator.num_processes > 1:
        dist.broadcast_object_list(timestamp_holder, src=0)
    timestamp_token = timestamp_holder[0]
    display_timestamp = f"{timestamp_token[:8]}-{timestamp_token[8:]}"
    wandb_name_template = str(
        wandb_cfg.get("name") or "PhysForce-DiffusionNFT"
    )
    if "yyyymmddtime" in wandb_name_template:
        wandb_run_name = wandb_name_template.replace(
            "yyyymmddtime", display_timestamp
        )
    else:
        wandb_run_name = f"{wandb_name_template}-{display_timestamp}"
    if wandb_enabled:
        wandb_cfg["resolved_name"] = wandb_run_name
    output = cfg["output_path"].replace(
        "yyyymmddtime", timestamp_token
    )
    if accelerator.is_main_process:
        Path(output).mkdir(parents=True, exist_ok=True)
        with open(Path(output) / "resolved_config.yaml", "w") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)

    accelerator.wait_for_everyone()
    wandb_run = None
    if wandb_enabled:
        init_kwargs = {
            "wandb": {
                "name": wandb_run_name,
                "dir": output,
                "mode": wandb_mode,
                "resume": "allow",
            }
        }
        if wandb_cfg.get("entity"):
            init_kwargs["wandb"]["entity"] = str(wandb_cfg["entity"])
        if wandb_cfg.get("tags"):
            init_kwargs["wandb"]["tags"] = list(wandb_cfg["tags"])
        tracker_error = [None]
        try:
            accelerator.init_trackers(
                project_name=str(wandb_cfg.get("project", "PhysForce-DiffusionNFT")),
                config=cfg,
                init_kwargs=init_kwargs,
            )
            if accelerator.is_main_process:
                wandb_run = SafeWandbRun(
                    accelerator.get_tracker("wandb", unwrap=True), output
                )
                wandb_run.define_metric("rollout/step")
                wandb_run.define_metric("reward/*", step_metric="rollout/step")
                wandb_run.define_metric("advantage/*", step_metric="rollout/step")
                wandb_run.define_metric("train/step")
                wandb_run.define_metric("reward_update/*", step_metric="train/step")
                wandb_run.define_metric("reward_components/*", step_metric="rollout/step")
                wandb_run.define_metric("constraint/*", step_metric="rollout/step")
                wandb_run.define_metric("reward_components_update/*", step_metric="train/step")
                wandb_run.define_metric("constraint_update/*", step_metric="train/step")
                wandb_run.define_metric("advantage_update/*", step_metric="train/step")
                wandb_run.define_metric("loss/*", step_metric="train/step")
                wandb_run.define_metric("nft/*", step_metric="train/step")
                wandb_run.define_metric("nft_weight/*", step_metric="train/step")
                wandb_run.define_metric("train/*", step_metric="train/step")
                wandb_run.define_metric("timing/*", step_metric="train/step")
                wandb_run.define_metric("post_update_eval/*", step_metric="train/step")
        except Exception as exc:
            if accelerator.is_main_process:
                tracker_error[0] = repr(exc)
        if accelerator.num_processes > 1:
            dist.broadcast_object_list(tracker_error, src=0)
        if tracker_error[0] is not None:
            wandb_run = None
            wandb_enabled = False
            if accelerator.is_main_process:
                print(
                    "W&B initialization failed; continuing with local JSONL/PNG "
                    f"metrics under {output}: {tracker_error[0]}",
                    flush=True,
                )

    dataset = GigaBaseModelDatasetCtrl(
        data_root=cfg["data_root"],
        video_len_prob=cfg["video_len_prob"],
        video_res_prob=cfg["video_res_prob"],
        video_fps_downsample_prob=cfg["video_fps_downsample_prob"],
        multi_view_prob=cfg.get("multi_view_prob", 0),
        long_prompt_prob=cfg.get("long_prompt_prob", 0),
        repeat=cfg.get("dataset_repeat", 1),
        random_start=cfg.get("random_start", True),
        shuffle=False,
        force_control_length_prob=cfg.get(
            "force_control_length_prob", {"5": 0.6, "9": 0.3, "1": 0.1}
        ),
        extend_force_control_to_end=cfg.get(
            "extend_force_control_to_end", False
        ),
        log_folder=str(Path(output) / "data_config"),
    )
    monitor_cfg = cfg.get("post_update_eval", {})
    monitor_dataset = None
    if monitor_cfg.get("enabled", False):
        monitor_roots = monitor_cfg.get("data_root", [])
        if not monitor_roots:
            raise ValueError(
                "post_update_eval.data_root is required when monitoring is enabled"
            )
        monitor_dataset = GigaBaseModelDatasetCtrl(
            data_root=monitor_roots,
            video_len_prob=monitor_cfg.get("video_len_prob", {"49": 1.0}),
            video_res_prob=monitor_cfg.get(
                "video_res_prob", {"832x480": 1.0}
            ),
            video_fps_downsample_prob=monitor_cfg.get(
                "video_fps_downsample_prob", {"1": 1.0}
            ),
            multi_view_prob=0,
            long_prompt_prob=0,
            repeat=1,
            random_start=False,
            shuffle=False,
            force_control_length_prob=monitor_cfg.get(
                "force_control_length_prob", {"49": 1.0}
            ),
            extend_force_control_to_end=monitor_cfg.get(
                "extend_force_control_to_end", True
            ),
            log_folder=str(Path(output) / "post_update_data_config"),
        )
        validate_fixed_monitor_config(
            monitor_cfg, len(monitor_dataset), accelerator.num_processes
        )
    validation_sample_indices = cfg.get("nft", {}).get(
        "validation_sample_indices"
    )
    sampler = KRepeatRankSampler(
        dataset, accelerator.process_index, accelerator.num_processes, seed,
        cfg.get("shuffle", True),
        indices=validation_sample_indices,
    )
    loader = DataLoader(
        dataset, batch_size=1, sampler=sampler,
        collate_fn=first_item_collate,
        num_workers=int(cfg.get("dataset_num_workers", 4)),
        pin_memory=True,
        persistent_workers=int(cfg.get("dataset_num_workers", 4)) > 0,
        worker_init_fn=functools.partial(seed_dataset_worker, base_seed=seed),
        generator=torch.Generator().manual_seed(seed),
    )
    model = build_model(args, cfg, accelerator)
    nc = cfg["nft"]
    if args.rollout_only:
        if checkpoint_path is not None:
            loaded_ckpt = load_nft_adapters_for_inference(model, checkpoint_path)
            print(f"Loaded Stage 2 NFT adapter checkpoint: {loaded_ckpt}")
        model = accelerator.prepare(model)
        rollout_output = args.rollout_output or str(
            Path(output) / "rollout-only-case000.mp4"
        )
        run_rollout_only(
            model,
            dataset,
            cfg,
            rollout_output,
            sample_index=args.rollout_index,
            seed=args.rollout_seed,
            steps=args.rollout_steps,
            policy_mode=args.rollout_policy,
        )
        return
    use_region_reweight = bool(nc.get("use_region_reweight", True)) and not bool(
        nc.get("vbench_only", False)
    )
    region_reweight_probability = float(
        nc.get("region_reweight_probability", 1.0)
    )
    if not 0.0 <= region_reweight_probability <= 1.0:
        raise ValueError(
            "nft.region_reweight_probability must be in [0, 1]"
        )
    region_mask_source = str(
        nc.get("region_mask_source", "force_attribution")
    ).strip()
    if region_mask_source not in ("force_attribution", "ground_truth_motion"):
        raise ValueError(
            "nft.region_mask_source must be 'force_attribution' or "
            "'ground_truth_motion'"
        )
    region_motion_top_fraction = float(
        nc.get("region_motion_top_fraction", 0.2)
    )
    if not 0.0 < region_motion_top_fraction <= 1.0:
        raise ValueError("nft.region_motion_top_fraction must be in (0, 1]")
    force_attr_head = None
    force_attr_k = int(nc.get("force_attr_k", 2))
    if use_region_reweight and region_mask_source == "force_attribution":
        force_attr_head = load_force_attr_head(
            nc.get("force_attr_checkpoint"),
            accelerator.device,
            model.pipe.torch_dtype,
        )
        if force_attr_head is None:
            raise ValueError(
                "nft.force_attr_checkpoint is required when "
                "nft.use_region_reweight=true"
            )
    if accelerator.is_main_process:
        if use_region_reweight:
            if region_mask_source == "force_attribution":
                detail = (
                    f"checkpoint={nc['force_attr_checkpoint']}, "
                    f"C={force_attr_head.in_channels}, k={force_attr_k}, "
                    f"force_condition={force_attr_head.use_force_condition}"
                )
            else:
                detail = (
                    "fixed_source_video_motion, "
                    f"top_fraction={region_motion_top_fraction:.3f}"
                )
            print(
                "Using group-synchronized regional V-JEPA reward: "
                f"source={region_mask_source}, {detail}, "
                f"threshold={nc.get('region_attribution_threshold')}, "
                f"group_probability={region_reweight_probability:.3f}, "
                f"global_probability={1.0 - region_reweight_probability:.3f}"
            )
        elif bool(nc.get("vbench_only", False)):
            print("Using strict VBench-only reward (no V-JEPA or attribution)")
        else:
            print("Using pure V-JEPA reward without attribution-region reweighting")
    params = list(current_parameters(model.pipe.dit))
    optimizer = torch.optim.AdamW(
        params,
        lr=float(cfg.get("learning_rate", 3e-5)),
        betas=tuple(cfg.get("adam_betas", [0.9, 0.999])),
        weight_decay=float(cfg.get("weight_decay", 1e-4)),
        eps=float(cfg.get("adam_epsilon", 1e-8)),
    )
    save_steps = int(cfg.get("save_steps", 100))
    dense_save_start = cfg.get("save_steps_after")
    dense_save_steps = int(cfg.get("save_steps_after_interval", save_steps))
    if save_steps < 1 or dense_save_steps < 1:
        raise ValueError("save step intervals must be positive")
    lr_scheduler = get_scheduler(
        cfg.get("lr_scheduler", "constant"),
        optimizer,
        num_warmup_steps=int(cfg.get("warmup_steps", 100)),
        num_training_steps=max_steps,
    )
    model, optimizer, lr_scheduler = accelerator.prepare(
        model, optimizer, lr_scheduler
    )
    raw = accelerator.unwrap_model(model)
    backend, reward_runner = resolve_reward(cfg, accelerator)
    monitor_reward_cache = {}
    if sanity_check_only:
        if accelerator.is_main_process:
            print("NFT sanity check passed: model, dual adapters, dataset and reward backend loaded.")
        if wandb_enabled:
            accelerator.end_training()
        return

    case_motion_centers = load_or_calibrate_base_motion_centers(
        model,
        dataset,
        cfg,
        accelerator,
        reward_runner,
    )
    monitor_motion_centers = load_or_calibrate_monitor_motion_centers(
        model,
        monitor_dataset,
        cfg,
        accelerator,
        reward_runner,
    )

    global_step = 0
    if checkpoint_path is not None:
        global_step = load_checkpoint(
            raw, optimizer, lr_scheduler, checkpoint_path, trainer_state
        )
        del trainer_state
        if accelerator.is_main_process:
            print(
                f"Resumed Stage 2 at optimizer step {global_step} from {checkpoint_path}",
                flush=True,
            )

    progress = tqdm(
        total=max_steps, initial=global_step,
        disable=not accelerator.is_local_main_process, desc="DiffusionNFT"
    )
    nc = cfg["nft"]
    metrics_file = Path(output) / f"metrics-rank{accelerator.process_index}.jsonl"
    rollout_buffer = []
    groups_per_iteration = int(nc.get("groups_per_iteration", 8))
    candidates_per_rank = int(nc.get("candidates_per_rank", 1))
    group_size = accelerator.num_processes * candidates_per_rank
    constraint_mode = str(nc.get("constraint_mode", "hard_penalty"))
    eligibility_filter = constraint_mode == "eligibility_filter"
    dynamic_gate_probability = float(
        nc.get("dynamic_gate_probability", 1.0)
    )
    if not 0.0 <= dynamic_gate_probability <= 1.0:
        raise ValueError("nft.dynamic_gate_probability must be in [0, 1]")
    eligibility_advantage_mode = str(
        nc.get("eligibility_advantage_mode", "zscore")
    ).strip()
    reward_axis_specs = nc.get("standardized_reward_axes") or {}
    use_standardized_reward_axes = bool(reward_axis_specs)
    positive_advantage_motion_floor = nc.get(
        "positive_advantage_motion_floor"
    )
    if positive_advantage_motion_floor is not None:
        positive_advantage_motion_floor = float(
            positive_advantage_motion_floor
        )
    positive_advantage_motion_source = str(
        nc.get("positive_advantage_motion_source", "dynamic_motion_ratio")
    )
    constraint_min_eligible = int(nc.get("constraint_min_eligible", 2))
    skipped_constraint_groups = 0
    kl_reset_enabled = bool(nc.get("kl_reference_reset_enabled", False))
    kl_reset_threshold = float(nc.get("kl_reference_reset_threshold", 0.0))
    kl_reset_max_interval = int(
        nc.get("kl_reference_reset_max_interval", 0)
    )
    kl_reset_min_interval = int(
        nc.get("kl_reference_reset_min_interval", 0)
    )
    last_reference_reset_step = int(global_step)
    reference_reset_count = 0
    save_rollout_videos = bool(nc.get("save_rollout_videos", True))
    visualize_vjepa_features = bool(
        nc.get("visualize_vjepa_features", False)
    )
    rollout_video_fps = int(nc.get("rollout_video_fps", 16))
    vjepa_visualization_fps = int(nc.get("vjepa_visualization_fps", 4))
    rollout_cfg_scale = float(nc.get("cfg_scale", 1.0))
    rollout_sigma_shift = float(nc.get("sigma_shift", 5.0))
    rollout_negative_prompt = str(nc.get("negative_prompt", ""))
    rollout_use_input_video = bool(nc.get("use_input_video", False))
    anchor_first_frame_latent = bool(
        nc.get("anchor_first_frame_latent", False)
    )
    rollout_tiled = bool(nc.get("tiled", True))
    rollout_tile_size = tuple(nc.get("tile_size", [30, 52]))
    rollout_tile_stride = tuple(nc.get("tile_stride", [15, 26]))
    configured_artifact_root = nc.get("rollout_artifact_dir")
    artifact_root = (
        Path(configured_artifact_root)
        if configured_artifact_root
        else Path(output) / "rollout_artifacts"
    )
    rollout_step = global_step * groups_per_iteration
    if groups_per_iteration < 1:
        raise ValueError("nft.groups_per_iteration must be >= 1")
    if candidates_per_rank < 1:
        raise ValueError("nft.candidates_per_rank must be >= 1")
    if constraint_mode not in ("none", "hard_penalty", "eligibility_filter"):
        raise ValueError(
            "nft.constraint_mode must be 'none', 'hard_penalty' or "
            "'eligibility_filter'"
        )
    if eligibility_advantage_mode not in ("zscore", "rank"):
        raise ValueError(
            "nft.eligibility_advantage_mode must be 'zscore' or 'rank'"
        )
    if (
        eligibility_filter
        and eligibility_advantage_mode == "rank"
        and bool(nc.get("global_advantage_std", False))
    ):
        raise ValueError(
            "rank eligibility advantages require nft.global_advantage_std=false"
        )
    if use_standardized_reward_axes and eligibility_filter:
        raise ValueError(
            "standardized reward axes are incompatible with eligibility_filter; "
            "use nft.constraint_mode='none'"
        )
    if (
        positive_advantage_motion_floor is not None
        and positive_advantage_motion_floor < 0
    ):
        raise ValueError("nft.positive_advantage_motion_floor must be >= 0")
    if (
        positive_advantage_motion_floor is not None
        and bool(nc.get("global_advantage_std", False))
    ):
        raise ValueError(
            "positive-advantage motion suppression requires "
            "nft.global_advantage_std=false"
        )
    if kl_reset_enabled:
        if kl_reset_threshold <= 0:
            raise ValueError(
                "nft.kl_reference_reset_threshold must be > 0 when reset is enabled"
            )
        if kl_reset_min_interval < 0 or kl_reset_max_interval < 0:
            raise ValueError("KL reference-reset intervals must be non-negative")
        if (
            kl_reset_max_interval > 0
            and kl_reset_max_interval < kl_reset_min_interval
        ):
            raise ValueError(
                "nft.kl_reference_reset_max_interval must be >= min_interval"
            )
    if (
        (eligibility_filter or (use_region_reweight and region_reweight_probability > 0))
        and not 2 <= constraint_min_eligible <= group_size
    ):
        raise ValueError(
            "nft.constraint_min_eligible must be in [2, group_size]"
        )
    if rollout_video_fps < 1 or vjepa_visualization_fps < 1:
        raise ValueError("rollout and V-JEPA visualization FPS must be >= 1")
    if rollout_cfg_scale <= 0:
        raise ValueError("nft.cfg_scale must be > 0")
    if save_rollout_videos or visualize_vjepa_features:
        artifact_root.mkdir(parents=True, exist_ok=True)
    if accelerator.is_main_process:
        print(
            "Rollout artifacts: "
            f"root={artifact_root}, save_video={save_rollout_videos}, "
            f"visualize_vjepa={visualize_vjepa_features}"
        )
        if eligibility_filter:
            print(
                "Using feasibility-filtered NFT: scalar reward stays unchanged; "
                f"rejected rollout losses are masked; groups require at least "
                f"{constraint_min_eligible}/{group_size} eligible candidates; "
                f"advantage_mode={eligibility_advantage_mode}; "
                f"dynamic_gate_probability={dynamic_gate_probability:.3f}"
            )
    raw.pipe.dit.eval()
    iteration_timing = None
    iteration_started_at = None
    for epoch in range(int(cfg.get("num_epochs", 100000))):
        sampler.set_epoch(epoch)
        for data in loader:
            if global_step >= max_steps:
                break
            if not rollout_buffer:
                iteration_timing = {
                    "data_prepare_sec": 0.0,
                    "rollout_sec": 0.0,
                    "artifact_io_sec": 0.0,
                    "reward_sec": 0.0,
                    "group_postprocess_sec": 0.0,
                    "nft_update_sec": 0.0,
                    "metrics_sec": 0.0,
                    "post_update_infer_sec": 0.0,
                    "checkpoint_sec": 0.0,
                }
                iteration_started_at = synchronized_time(accelerator.device)
            with torch.no_grad():
                group_use_region_reweight = (
                    use_region_reweight
                    and region_reweight_for_group(
                        seed, rollout_step, region_reweight_probability
                    )
                )
                group_use_dynamic_gate = (
                    eligibility_filter
                    and bool(str(nc.get("constraint_metric", "")).strip())
                    and dynamic_gate_for_group(
                        seed, rollout_step, dynamic_gate_probability
                    )
                )
                stage_started_at = synchronized_time(accelerator.device)
                gt_frames = list(data["video"])
                case_index = int(data["dataset_idx"])
                case_motion_center = (
                    case_motion_centers[case_index]
                    if case_motion_centers is not None
                    else None
                )
                ground_truth_video = pil_video_to_tchw(gt_frames)
                rollout_data = inference_only_sample(data)
                raw.pipe.scheduler.set_timesteps(1000, training=True)
                shared, positive, negative = raw.prepare_sample(
                    rollout_data,
                    negative_prompt=rollout_negative_prompt,
                    cfg_scale=rollout_cfg_scale,
                    use_input_video=rollout_use_input_video,
                    tiled=rollout_tiled,
                    tile_size=rollout_tile_size,
                    tile_stride=rollout_tile_stride,
                )
                control_latent = None
                if (
                    group_use_region_reweight
                    and region_mask_source == "force_attribution"
                ):
                    control_latent = raw.pipe._force_attr_control_latents
                    if control_latent is not None:
                        control_latent = control_latent.detach()
                latent_template = shared.pop("latents").detach()
                if latent_template.ndim != 5 or latent_template.shape[2] < 1:
                    raise ValueError(
                        "rollout latents must be [B,C,T,H,W] with T >= 1, got "
                        f"{tuple(latent_template.shape)}"
                    )
                group_region_attribution = None
                if (
                    group_use_region_reweight
                    and region_mask_source == "ground_truth_motion"
                ):
                    group_region_attribution = ground_truth_motion_mask(
                        ground_truth_video,
                        latent_template.shape[2:],
                        region_motion_top_fraction,
                    )
                if anchor_first_frame_latent:
                    reference_latents = shared.get("reference_latents")
                    if reference_latents is None:
                        raise ValueError(
                            "first-frame anchoring requires reference_latents"
                        )
                    shared["first_frame_latents"] = (
                        reference_latents[:, :, :1].detach().clone()
                    )
                shared = model_shared_inputs(raw.pipe, shared)
                iteration_timing["data_prepare_sec"] += (
                    synchronized_time(accelerator.device) - stage_started_at
                )
                local_candidates = []
                local_rewards = []
                for local_candidate_id in range(candidates_per_rank):
                    candidate_seed = (
                        seed
                        + rollout_step * group_size
                        + accelerator.process_index * candidates_per_rank
                        + local_candidate_id
                    )
                    stage_started_at = synchronized_time(accelerator.device)
                    generated, generated_video = rollout(
                        model, shared, positive, negative, latent_template,
                        int(nc.get("num_inference_steps", 15)),
                        bool(nc.get("deterministic_rollout", True)),
                        True,
                        cfg_scale=rollout_cfg_scale,
                        sigma_shift=rollout_sigma_shift,
                        seed=candidate_seed,
                        anchor_first_frame_latent=anchor_first_frame_latent,
                        tiled=rollout_tiled,
                        tile_size=rollout_tile_size,
                        tile_stride=rollout_tile_stride,
                    )
                    iteration_timing["rollout_sec"] += (
                        synchronized_time(accelerator.device) - stage_started_at
                    )
                    rollout_video_path = vjepa_feature_path = None
                    if save_rollout_videos or visualize_vjepa_features:
                        rollout_video_path, vjepa_feature_path = (
                            rollout_artifact_paths(
                                artifact_root=artifact_root,
                                optimizer_step=global_step,
                                rollout_step=rollout_step,
                                rank=accelerator.process_index,
                                local_candidate_id=local_candidate_id,
                                candidates_per_rank=candidates_per_rank,
                            )
                        )
                    saved_rollout_path = None
                    stage_started_at = synchronized_time(accelerator.device)
                    if save_rollout_videos:
                        saved_rollout_path = save_rollout_video(
                            generated_video,
                            rollout_video_path,
                            rollout_video_fps,
                        )
                    iteration_timing["artifact_io_sec"] += (
                        synchronized_time(accelerator.device) - stage_started_at
                    )
                    requested_vjepa_path = (
                        str(vjepa_feature_path)
                        if visualize_vjepa_features else None
                    )
                    stage_started_at = synchronized_time(accelerator.device)
                    attribution = None
                    if group_use_region_reweight:
                        if region_mask_source == "ground_truth_motion":
                            attribution = group_region_attribution
                        else:
                            attribution = force_attribution_energy(
                                force_attr_head,
                                generated,
                                control_latent,
                                force_attr_k,
                            )
                    reward, reward_diagnostics = reward_value(
                        backend,
                        reward_runner,
                        generated,
                        generated_video,
                        ground_truth_video,
                        attribution,
                        prompt=str(data.get("prompt") or ""),
                        vjepa_visualization_path=requested_vjepa_path,
                        vjepa_visualization_fps=vjepa_visualization_fps,
                        constraint_metric_center=case_motion_center,
                    )
                    reward_diagnostics["constraint_case_index"] = float(
                        case_index
                    )
                    reward_diagnostics["region_reweight_active"] = float(
                        group_use_region_reweight
                    )
                    reward_diagnostics["constraint_region_pass"] = float(
                        not group_use_region_reweight
                        or (
                            attribution is not None
                            and reward_diagnostics.get(
                                "region_fallback_to_global", 1.0
                            ) < 0.5
                        )
                    )
                    reward_diagnostics["dynamic_gate_active"] = float(
                        group_use_dynamic_gate
                    )
                    reward_diagnostics["region_mask_source_gt_motion"] = float(
                        region_mask_source == "ground_truth_motion"
                    )
                    iteration_timing["reward_sec"] += (
                        synchronized_time(accelerator.device) - stage_started_at
                    )
                    reward = reward.reshape(1).to(accelerator.device)
                    reward = reward.clamp(
                        float(nc.get("reward_clip_min", -5)),
                        float(nc.get("reward_clip_max", 5)),
                    )
                    reward_diagnostics["pixel_motion_mean"] = float(
                        (generated_video[1:].float() - generated_video[:-1].float())
                        .abs().mean().item()
                    )
                    local_candidates.append({
                        "clean": move_nested(generated.detach(), "cpu"),
                        "reward": reward.detach().cpu(),
                        "local_candidate_id": local_candidate_id,
                        "rollout_video_path": saved_rollout_path,
                        "vjepa_feature_path": requested_vjepa_path,
                        "reward_diagnostics": reward_diagnostics,
                        "seed": int(candidate_seed),
                    })
                    local_rewards.append(reward)
                stage_started_at = synchronized_time(accelerator.device)
                local_rewards_tensor = torch.cat(local_rewards)
                diagnostic_keys = sorted(local_candidates[0]["reward_diagnostics"])
                if any(
                    sorted(candidate["reward_diagnostics"]) != diagnostic_keys
                    for candidate in local_candidates
                ):
                    raise RuntimeError("Inconsistent WMReward diagnostic keys")
                global_reward_diagnostics = {
                    key: accelerator.gather(torch.tensor(
                        [
                            candidate["reward_diagnostics"][key]
                            for candidate in local_candidates
                        ],
                        device=accelerator.device,
                        dtype=torch.float32,
                    ))
                    for key in diagnostic_keys
                }
                advantage_eps = float(nc.get("adv_eps", 1e-6))
                raw_global_rewards = accelerator.gather(
                    local_rewards_tensor.float().reshape(-1)
                )
                global_eligibility = rollout_eligibility(
                    global_reward_diagnostics, eligibility_filter, group_use_dynamic_gate
                )
                eligible_count = int(global_eligibility.sum().item())
                if (
                    (eligibility_filter or group_use_region_reweight)
                    and eligible_count < constraint_min_eligible
                ):
                    skipped_constraint_groups += 1
                    rejected_gate_stats = {}
                    gate_debug_parts = []
                    for metric_key, pass_key in (
                        ("constraint_region_pass", "constraint_region_pass"),
                        ("dynamic_motion_ratio", "constraint_dynamic_pass"),
                        ("imaging_quality", "constraint_imaging_quality_pass"),
                        (
                            "temporal_flickering",
                            "constraint_temporal_flickering_pass",
                        ),
                    ):
                        values = global_reward_diagnostics[metric_key].float()
                        pass_count = int(
                            (global_reward_diagnostics[pass_key] >= 0.5)
                            .sum().item()
                        )
                        rejected_gate_stats.update({
                            f"constraint/rejected_{metric_key}_mean": (
                                values.mean().item()
                            ),
                            f"constraint/rejected_{metric_key}_min": (
                                values.min().item()
                            ),
                            f"constraint/rejected_{metric_key}_max": (
                                values.max().item()
                            ),
                            f"constraint/rejected_{metric_key}_pass_count": (
                                pass_count
                            ),
                        })
                        gate_debug_parts.append(
                            f"{metric_key}={values.mean().item():.4f}"
                            f"[{values.min().item():.4f},"
                            f"{values.max().item():.4f}]"
                            f" pass={pass_count}/{group_size}"
                        )
                    if wandb_run is not None:
                        wandb_run.log({
                            "rollout/step": rollout_step,
                            "rollout/optimizer_step": global_step,
                            "reward/region_reweight_active": float(
                                group_use_region_reweight
                            ),
                            "constraint/dynamic_gate_active": float(
                                group_use_dynamic_gate
                            ),
                            "constraint/group_accepted": 0.0,
                            "constraint/eligible_count": eligible_count,
                            "constraint/eligible_fraction": (
                                eligible_count / group_size
                            ),
                            "constraint/skipped_groups_total": (
                                skipped_constraint_groups
                            ),
                            **rejected_gate_stats,
                        })
                    if accelerator.is_main_process:
                        print(
                            "CONSTRAINT_GROUP_SKIPPED "
                            f"rollout_step={rollout_step} "
                            f"eligible={eligible_count}/{group_size} "
                            f"minimum={constraint_min_eligible} "
                            + " ".join(gate_debug_parts),
                            flush=True,
                        )
                    rollout_step += 1
                    continue
                local_start = accelerator.process_index * candidates_per_rank
                local_stop = local_start + candidates_per_rank
                if use_standardized_reward_axes:
                    global_rewards, axis_values, axis_zscores, axis_stats = (
                        combine_standardized_reward_axes(
                            global_reward_diagnostics,
                            reward_axis_specs,
                            eps=advantage_eps,
                            eligible=global_eligibility,
                        )
                    )
                    for axis_name in axis_values:
                        global_reward_diagnostics[
                            f"reward_axis_{axis_name}_raw"
                        ] = axis_values[axis_name]
                        global_reward_diagnostics[
                            f"reward_axis_{axis_name}_z"
                        ] = axis_zscores[axis_name]
                        global_reward_diagnostics[
                            f"reward_axis_{axis_name}_std_floor_active"
                        ] = torch.full_like(
                            axis_values[axis_name],
                            float((
                                axis_stats[axis_name]["denominator"]
                                > axis_stats[axis_name]["std"]
                            ).item()),
                        )
                    global_reward_diagnostics[
                        "reward_primary_raw"
                    ] = raw_global_rewards
                    local_rewards_tensor = global_rewards[
                        local_start:local_stop
                    ].to(accelerator.device)
                    for candidate, raw_reward, combined_reward in zip(
                        local_candidates,
                        [candidate["reward"] for candidate in local_candidates],
                        local_rewards_tensor,
                    ):
                        candidate["raw_reward"] = raw_reward.clone()
                        candidate["reward"] = (
                            combined_reward.reshape(1).detach().cpu()
                        )
                else:
                    global_rewards = raw_global_rewards
                eligible_rewards = global_rewards[global_eligibility]
                eligible_mean = eligible_rewards.mean()
                group_advantages = torch.zeros_like(global_rewards.float())
                if use_standardized_reward_axes:
                    group_advantages[global_eligibility] = (
                        eligible_rewards - eligible_mean
                    )
                elif eligibility_filter and eligibility_advantage_mode == "rank":
                    group_advantages[global_eligibility] = rank_normalized_advantages(
                        eligible_rewards
                    )
                else:
                    eligible_std = eligible_rewards.std(unbiased=False)
                    group_advantages[global_eligibility] = (
                        eligible_rewards - eligible_mean
                    ) / (eligible_std + advantage_eps)
                advantages = group_advantages[local_start:local_stop]
                if positive_advantage_motion_floor is not None:
                    if (
                        positive_advantage_motion_source
                        not in global_reward_diagnostics
                    ):
                        raise KeyError(
                            "positive-advantage motion suppression requires "
                            f"diagnostic {positive_advantage_motion_source!r}"
                        )
                    global_motion_values = global_reward_diagnostics[
                        positive_advantage_motion_source
                    ].float().reshape(-1)
                    group_advantages, suppressed_positive = (
                        suppress_positive_advantages_below_floor(
                            group_advantages,
                            global_motion_values,
                            positive_advantage_motion_floor,
                        )
                    )
                    advantages = group_advantages[local_start:local_stop]
                    global_reward_diagnostics[
                        "positive_advantage_motion_floor_pass"
                    ] = (
                        global_motion_values
                        >= positive_advantage_motion_floor
                    ).float()
                    global_reward_diagnostics[
                        "positive_advantage_motion_suppressed"
                    ] = suppressed_positive.float()
                if advantages.numel() != len(local_candidates):
                    raise RuntimeError(
                        "Normalized local advantage count does not match "
                        "the number of locally generated candidates"
                    )
                local_eligibility = global_eligibility[local_start:local_stop].tolist()
                for candidate, advantage, eligible in zip(
                    local_candidates, advantages, local_eligibility
                ):
                    candidate["advantage"] = advantage.reshape(1).detach().cpu()
                    candidate["eligible"] = eligible
                group_motion = global_reward_diagnostics["pixel_motion_mean"]
                if (
                    group_motion.std(unbiased=False).item() > 1e-12
                    and global_rewards.float().std(unbiased=False).item() > 1e-12
                ):
                    group_motion_reward_correlation = float(torch.corrcoef(
                        torch.stack([group_motion.float(), global_rewards.float()])
                    )[0, 1])
                else:
                    group_motion_reward_correlation = 0.0
                if wandb_run is not None:
                    group_reward_values = global_rewards.detach().float()
                    group_advantage_values = group_advantages.detach().float()
                    reward_log = {
                        "rollout/step": rollout_step,
                        "rollout/optimizer_step": global_step,
                        "rollout/group_in_iteration": len(rollout_buffer),
                        "reward/region_reweight_active": float(
                            group_use_region_reweight
                        ),
                        "constraint/dynamic_gate_active": float(
                            group_use_dynamic_gate
                        ),
                        "constraint/group_accepted": 1.0,
                        "constraint/eligible_count": eligible_count,
                        "constraint/eligible_fraction": (
                            eligible_count / group_size
                        ),
                        "constraint/skipped_groups_total": (
                            skipped_constraint_groups
                        ),
                        "reward/group_mean": group_reward_values.mean().item(),
                        "reward/group_std": group_reward_values.std(unbiased=False).item(),
                        "reward/group_min": group_reward_values.min().item(),
                        "reward/group_max": group_reward_values.max().item(),
                        "advantage/group_mean": group_advantage_values.mean().item(),
                        "advantage/group_std": group_advantage_values.std(unbiased=False).item(),
                        "advantage/group_min": group_advantage_values.min().item(),
                        "advantage/group_max": group_advantage_values.max().item(),
                        "advantage/positive_fraction": (
                            (group_advantage_values > 0).float().mean().item()
                        ),
                        "reward_components/motion_reward_correlation": (
                            group_motion_reward_correlation
                        ),
                    }
                    reward_log.update({
                        f"reward_components/{key}": values.mean().item()
                        for key, values in global_reward_diagnostics.items()
                    })
                    reward_log.update({
                        f"reward/candidate_{candidate_id}": candidate_reward
                        for candidate_id, candidate_reward in enumerate(
                            global_rewards.detach().float().cpu().tolist()
                        )
                    })
                    reward_log.update({
                        f"advantage/candidate_{candidate_id}": candidate_advantage
                        for candidate_id, candidate_advantage in enumerate(
                            group_advantages.detach().float().cpu().tolist()
                        )
                    })
                    wandb_run.log(reward_log)
                group_position = len(rollout_buffer)
                configured_case_names = nc.get("validation_case_names", [])
                case_index = (
                    int(validation_sample_indices[group_position])
                    if validation_sample_indices is not None
                    else None
                )
                case_name = (
                    str(configured_case_names[group_position])
                    if group_position < len(configured_case_names)
                    else f"dataset_index_{case_index}"
                )
                rollout_step += 1
                rollout_buffer.append({
                    "shared": move_nested(shared, "cpu"),
                    "positive": move_nested(positive, "cpu"),
                    "negative": move_nested(negative, "cpu"),
                    "candidates": local_candidates,
                    "global_rewards": global_rewards.detach().cpu(),
                    "global_eligibility": global_eligibility.detach().cpu(),
                    "global_advantages": group_advantages.detach().cpu(),
                    "global_reward_diagnostics": {
                        key: values.detach().cpu()
                        for key, values in global_reward_diagnostics.items()
                    },
                    "motion_reward_correlation": group_motion_reward_correlation,
                    "case_index": case_index,
                    "case_name": case_name,
                })
                iteration_timing["group_postprocess_sec"] += (
                    synchronized_time(accelerator.device) - stage_started_at
                )
            if len(rollout_buffer) < groups_per_iteration:
                continue

            if bool(nc.get("rollout_evaluation_only", False)):
                evaluation = {
                    "rank": int(accelerator.process_index),
                    "world_size": int(accelerator.num_processes),
                    "group_size": int(group_size),
                    "groups": [],
                }
                for group_id, group in enumerate(rollout_buffer):
                    evaluation["groups"].append({
                        "group_id": int(group_id),
                        "case_index": group["case_index"],
                        "case_name": group["case_name"],
                        "global_rewards": group["global_rewards"].float().tolist(),
                        "global_reward_diagnostics": {
                            key: values.float().tolist()
                            for key, values in group[
                                "global_reward_diagnostics"
                            ].items()
                        },
                        "local_candidates": [
                            {
                                "rank": int(accelerator.process_index),
                                "local_candidate_id": int(
                                    candidate["local_candidate_id"]
                                ),
                                "seed": int(candidate["seed"]),
                                "reward": float(candidate["reward"].item()),
                                "rollout_video": candidate[
                                    "rollout_video_path"
                                ],
                                "reward_diagnostics": {
                                    key: float(value)
                                    for key, value in candidate[
                                        "reward_diagnostics"
                                    ].items()
                                },
                            }
                            for candidate in group["candidates"]
                        ],
                    })
                evaluation_path = Path(output) / (
                    f"rollout-evaluation-rank{accelerator.process_index}.json"
                )
                evaluation_path.write_text(
                    json.dumps(evaluation, indent=2) + "\n", encoding="utf-8"
                )
                accelerator.wait_for_everyone()
                if accelerator.is_main_process:
                    print(
                        "Rollout-only reward evaluation complete: "
                        f"groups={len(rollout_buffer)}, group_size={group_size}, "
                        f"output={output}"
                    )
                accelerator.end_training()
                return

            if bool(nc.get("global_advantage_std", False)):
                advantage_eps = float(nc.get("adv_eps", 1e-4))
                buffered_rewards = torch.cat([
                    group["global_rewards"].float().reshape(-1)[
                        group["global_eligibility"].bool().reshape(-1)
                    ]
                    for group in rollout_buffer
                ])
                buffered_std = buffered_rewards.std(unbiased=False)
                for group in rollout_buffer:
                    group_rewards = group["global_rewards"].float().reshape(-1)
                    group_eligibility = (
                        group["global_eligibility"].bool().reshape(-1)
                    )
                    group_mean = group_rewards[group_eligibility].mean()
                    group_advantages = torch.zeros_like(group_rewards)
                    group_advantages[group_eligibility] = (
                        group_rewards[group_eligibility] - group_mean
                    ) / (buffered_std + advantage_eps)
                    group["global_advantages"] = group_advantages
                    for candidate in group["candidates"]:
                        if candidate["eligible"]:
                            candidate["advantage"] = (
                                (candidate["reward"].float() - group_mean)
                                / (buffered_std + advantage_eps)
                            ).reshape(1)
                        else:
                            candidate["advantage"] = torch.zeros_like(
                                candidate["reward"].float()
                            ).reshape(1)

            stage_started_at = synchronized_time(accelerator.device)
            pipe = raw.pipe
            raw.pipe.dit.train()
            pipe.scheduler.set_timesteps(
                int(nc.get("num_inference_steps", 15)),
                shift=rollout_sigma_shift,
            )
            available = len(pipe.scheduler.timesteps)
            count = max(1, int(available * float(nc.get("timestep_fraction", 0.49))))
            eligible_terms = count * sum(
                int(group["global_eligibility"].sum().item())
                for group in rollout_buffer
            )
            if eligible_terms == 0:
                raise RuntimeError("NFT update has no eligible candidate timesteps")
            loss_scale = accelerator.num_processes / eligible_terms
            optimizer.zero_grad(set_to_none=True)
            info_lists = {}
            loss_values = []
            for cached in rollout_buffer:
                shared = move_nested(cached["shared"], pipe.device)
                positive = move_nested(cached["positive"], pipe.device)
                negative = move_nested(cached["negative"], pipe.device)
                for candidate in cached["candidates"]:
                    clean = move_nested(candidate["clean"], pipe.device)
                    advantage = move_nested(candidate["advantage"], pipe.device)
                    indices = torch.randperm(available)[:count]
                    for idx in indices:
                        t = pipe.scheduler.timesteps[idx].reshape(1).to(
                            device=pipe.device, dtype=pipe.torch_dtype
                        )
                        sigma = pipe.scheduler.sigmas[idx].reshape(1).to(pipe.device)
                        noisy, _ = wan_forward_noising(clean, sigma)
                        current = guided_model_prediction(
                            model, shared, positive, negative, t,
                            noisy.to(pipe.torch_dtype), "current",
                            rollout_cfg_scale,
                        )
                        with torch.no_grad():
                            old = guided_model_prediction(
                                model, shared, positive, negative, t,
                                noisy.to(pipe.torch_dtype), "old",
                                rollout_cfg_scale,
                            )
                            reference = guided_model_prediction(
                                model, shared, positive, negative, t,
                                noisy.to(pipe.torch_dtype), "reference",
                                rollout_cfg_scale,
                            )
                        loss, info = compute_nft_loss(
                            clean_latent=clean,
                            noisy_latent=noisy,
                            sigma=sigma,
                            current_prediction=current,
                            old_prediction=old,
                            reference_prediction=reference,
                            advantage=advantage,
                            nft_beta=float(nc.get("beta", 1.0)),
                            advantage_clip_max=float(nc.get("adv_clip_max", 5)),
                            advantage_mode=nc.get("adv_mode", "all"),
                            reference_beta=float(nc.get("reference_beta", 1e-4)),
                        )
                        if not candidate["eligible"]:
                            loss = current.reshape(-1)[:0].sum()
                            info = {key: torch.zeros_like(value) for key, value in info.items()}
                        accelerator.backward(loss * loss_scale)
                        loss_values.append(loss.detach())
                        for key, value in info.items():
                            info_lists.setdefault(key, []).append(value)
            grad_norm = accelerator.clip_grad_norm_(
                params, float(cfg.get("max_grad_norm", 1.0))
            )
            optimizer.step()
            lr_scheduler.step()
            global_step += 1
            configured_ema_decay = nc.get("old_policy_ema_decay")
            if configured_ema_decay is None:
                decay = old_policy_decay(
                    global_step, int(nc.get("old_decay_type", 1))
                )
            else:
                decay = float(configured_ema_decay)
                if not 0.0 <= decay < 1.0:
                    raise ValueError(
                        "nft.old_policy_ema_decay must be in [0, 1)"
                    )
            update_old_adapter(raw.pipe.dit, decay)
            local_sums = torch.stack([
                torch.stack(loss_values).float().sum(),
                *(torch.stack(values).float().sum() for values in info_lists.values()),
            ])
            global_means = accelerator.reduce(local_sums, reduction="sum") / eligible_terms
            loss_global, *nft_means = global_means.tolist()
            nft_global = dict(zip(info_lists, nft_means))
            reference_loss_global = nft_global["reference_loss"]
            steps_since_reference_reset = (
                global_step - last_reference_reset_step
            )
            reset_due_to_drift = bool(
                kl_reset_enabled
                and steps_since_reference_reset >= kl_reset_min_interval
                and reference_loss_global > kl_reset_threshold
            )
            reset_due_to_interval = bool(
                kl_reset_enabled
                and kl_reset_max_interval > 0
                and steps_since_reference_reset >= kl_reset_max_interval
            )
            reference_reset_this_step = bool(
                reset_due_to_drift or reset_due_to_interval
            )
            reference_reset_reason = "none"
            if reference_reset_this_step:
                reference_reset_reason = (
                    "kl_drift" if reset_due_to_drift else "max_interval"
                )
                reset_reference_adapter(raw.pipe.dit)
                last_reference_reset_step = int(global_step)
                reference_reset_count += 1
                if accelerator.is_main_process:
                    print(
                        "KL_REFERENCE_RESET "
                        f"step={global_step} reason={reference_reset_reason} "
                        f"kl={reference_loss_global:.6g} "
                        f"threshold={kl_reset_threshold:.6g}",
                        flush=True,
                    )
            iteration_timing["nft_update_sec"] += (
                synchronized_time(accelerator.device) - stage_started_at
            )
            stage_started_at = synchronized_time(accelerator.device)
            progress.update(1)
            local_rewards = torch.cat([
                candidate["reward"]
                for group in rollout_buffer
                for candidate in group["candidates"]
            ])
            all_group_rewards = torch.cat(
                [x["global_rewards"] for x in rollout_buffer]
            )
            all_group_eligibility = torch.cat([
                x["global_eligibility"].bool() for x in rollout_buffer
            ])
            diagnostic_keys = sorted(
                rollout_buffer[0]["global_reward_diagnostics"]
            )
            all_reward_diagnostics = {
                key: torch.cat([
                    group["global_reward_diagnostics"][key]
                    for group in rollout_buffer
                ])
                for key in diagnostic_keys
            }
            motion_reward_correlation_mean = float(np.mean([
                group["motion_reward_correlation"] for group in rollout_buffer
            ]))
            local_advantages = torch.cat([
                candidate["advantage"]
                for group in rollout_buffer
                for candidate in group["candidates"]
            ])
            global_advantages = torch.cat([
                x["global_advantages"].float() for x in rollout_buffer
            ])
            nft_weights = map_nft_advantage(
                global_advantages,
                float(nc.get("adv_clip_max", 5)),
                nc.get("adv_mode", "all"),
            )
            grad_norm_value = accelerator.gather(
                torch.as_tensor(grad_norm, device=accelerator.device)
                .float().reshape(1)
            ).mean().item()
            record = {
                "step": global_step,
                "rollout_groups": groups_per_iteration,
                "candidates_per_rank": candidates_per_rank,
                "group_size": group_size,
                "reward_local": local_rewards.mean().item(),
                "reward_global_mean": all_group_rewards.mean().item(),
                "reward_global_std": all_group_rewards.std(unbiased=False).item(),
                "reward_global_min": all_group_rewards.min().item(),
                "reward_global_max": all_group_rewards.max().item(),
                "reward_values": all_group_rewards.float().cpu().tolist(),
                "constraint_mode": constraint_mode,
                "constraint_eligible_count": int(
                    all_group_eligibility.sum().item()
                ),
                "constraint_eligible_fraction": (
                    all_group_eligibility.float().mean().item()
                ),
                "constraint_skipped_groups_total": skipped_constraint_groups,
                "reward_diagnostics": {
                    key: {
                        "mean": values.float().mean().item(),
                        "std": values.float().std(unbiased=False).item(),
                    }
                    for key, values in all_reward_diagnostics.items()
                },
                "motion_reward_correlation": motion_reward_correlation_mean,
                "rollout_artifacts": [
                    {
                        "rollout_video": candidate.get("rollout_video_path"),
                        "vjepa_features": candidate.get("vjepa_feature_path"),
                    }
                    for group in rollout_buffer
                    for candidate in group["candidates"]
                ],
                "advantage": local_advantages.mean().item(),
                "advantage_global_mean": global_advantages.mean().item(),
                "advantage_global_std": global_advantages.std(unbiased=False).item(),
                "advantage_global_min": global_advantages.min().item(),
                "advantage_global_max": global_advantages.max().item(),
                "advantage_positive_fraction": (
                    (global_advantages > 0).float().mean().item()
                ),
                "advantage_values": global_advantages.float().cpu().tolist(),
                "nft_weight_mean": nft_weights.mean().item(),
                "nft_weight_std": nft_weights.std(unbiased=False).item(),
                "nft_weight_min": nft_weights.min().item(),
                "nft_weight_max": nft_weights.max().item(),
                "nft_weight_positive_fraction": (
                    (nft_weights > 0.5).float().mean().item()
                ),
                "nft_weight_values": nft_weights.float().cpu().tolist(),
                "loss": loss_global,
                "grad_norm": grad_norm_value,
                "learning_rate": lr_scheduler.get_last_lr()[0],
                "old_decay": decay,
                "kl_reference_reset_enabled": kl_reset_enabled,
                "kl_reference_reset_threshold": kl_reset_threshold,
                "kl_reference_loss_observed": reference_loss_global,
                "kl_reference_reset": reference_reset_this_step,
                "kl_reference_reset_reason": reference_reset_reason,
                "kl_reference_reset_count": reference_reset_count,
                "kl_steps_since_reference_reset": (
                    global_step - last_reference_reset_step
                ),
                **{f"nft_{key}": value for key, value in nft_global.items()},
            }
            with open(metrics_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
            if wandb_run is not None:
                wandb_run.log({
                    "train/step": global_step,
                    "loss/total": record["loss"],
                    "loss/policy": record["nft_policy_loss"],
                    "loss/positive": record["nft_positive_loss"],
                    "loss/negative": record["nft_negative_loss"],
                    "loss/reference": record["nft_reference_loss"],
                    "loss/reference_weighted": (
                        float(nc.get("reference_beta", 1e-4))
                        * record["nft_reference_loss"]
                    ),
                    "reward_update/mean": record["reward_global_mean"],
                    "reward_update/std": record["reward_global_std"],
                    "reward_update/min": record["reward_global_min"],
                    "reward_update/max": record["reward_global_max"],
                    "constraint_update/eligible_count": (
                        record["constraint_eligible_count"]
                    ),
                    "constraint_update/eligible_fraction": (
                        record["constraint_eligible_fraction"]
                    ),
                    "constraint_update/skipped_groups_total": (
                        record["constraint_skipped_groups_total"]
                    ),
                    "reward_components_update/motion_reward_correlation": (
                        record["motion_reward_correlation"]
                    ),
                    "advantage_update/mean": record["advantage_global_mean"],
                    "advantage_update/std": record["advantage_global_std"],
                    "advantage_update/min": record["advantage_global_min"],
                    "advantage_update/max": record["advantage_global_max"],
                    "advantage_update/positive_fraction": (
                        record["advantage_positive_fraction"]
                    ),
                    "nft/positive_ratio": record["nft_positive_ratio"],
                    "nft_weight/mean": record["nft_weight_mean"],
                    "nft_weight/std": record["nft_weight_std"],
                    "nft_weight/min": record["nft_weight_min"],
                    "nft_weight/max": record["nft_weight_max"],
                    "nft_weight/positive_fraction": (
                        record["nft_weight_positive_fraction"]
                    ),
                    "nft/old_deviation": record["nft_old_deviation"],
                    "kl/reference_loss": record[
                        "kl_reference_loss_observed"
                    ],
                    "kl/reset_threshold": record[
                        "kl_reference_reset_threshold"
                    ],
                    "kl/reference_reset": float(
                        record["kl_reference_reset"]
                    ),
                    "kl/reference_reset_count": record[
                        "kl_reference_reset_count"
                    ],
                    "kl/steps_since_reference_reset": record[
                        "kl_steps_since_reference_reset"
                    ],
                    "train/grad_norm": record["grad_norm"],
                    "train/learning_rate": record["learning_rate"],
                    "train/old_decay": record["old_decay"],
                    "train/rollout_groups": record["rollout_groups"],
                    "train/candidates_per_rank": record["candidates_per_rank"],
                    "train/group_size": record["group_size"],
                    **{
                        f"reward_components_update/{key}": values["mean"]
                        for key, values in record["reward_diagnostics"].items()
                    },
                })
            iteration_timing["metrics_sec"] += (
                synchronized_time(accelerator.device) - stage_started_at
            )
            progress.set_postfix(
                loss=f"{record['loss']:.4g}",
                reward=f"{record['reward_global_mean']:.3g}",
            )
            rollout_buffer.clear()
            optimizer.zero_grad(set_to_none=True)
            raw.pipe.dit.eval()
            stage_started_at = synchronized_time(accelerator.device)
            if monitor_dataset is not None:
                accelerator.wait_for_everyone()
                monitor_result = run_post_update_monitor(
                    model,
                    monitor_dataset,
                    cfg,
                    output,
                    global_step,
                    accelerator.process_index,
                    accelerator.num_processes,
                    backend,
                    reward_runner,
                    force_attr_head,
                    force_attr_k,
                    monitor_reward_cache,
                    monitor_motion_centers,
                )
                print(
                    "POST_UPDATE_FORCEPROMPTING "
                    f"step={global_step} rank={accelerator.process_index} "
                    f"case={monitor_result['sample_index']} "
                    f"seed={monitor_result['seed']} "
                    f"reward={monitor_result['reward']:.6f} "
                    "dynamic_motion_ratio="
                    f"{monitor_result['monitor_metrics']['dynamic_motion_ratio']:.6f} "
                    "motion_quality="
                    f"{monitor_result['monitor_metrics']['motion_quality']:.6f} "
                    "dynamic_lower_pass="
                    f"{monitor_result['monitor_metrics']['dynamic_lower_pass']:.0f} "
                    "dynamic_upper_pass="
                    f"{monitor_result['monitor_metrics']['dynamic_upper_pass']:.0f} "
                    "imaging_quality_pass="
                    f"{monitor_result['monitor_metrics']['imaging_quality_pass']:.0f} "
                    "temporal_flickering_pass="
                    f"{monitor_result['monitor_metrics']['temporal_flickering_pass']:.0f} "
                    "gate_pass="
                    f"{monitor_result['monitor_metrics']['gate_pass']:.0f} "
                    f"path={monitor_result['path']}",
                    flush=True,
                )
                local_monitor_metrics = torch.tensor(
                    [
                        monitor_result["monitor_metrics"]["vjepa"],
                        monitor_result["monitor_metrics"]["dynamic_motion_ratio"],
                        monitor_result["monitor_metrics"]["motion_quality"],
                        monitor_result["monitor_metrics"]["dynamic_lower_pass"],
                        monitor_result["monitor_metrics"]["dynamic_upper_pass"],
                        monitor_result["monitor_metrics"]["imaging_quality_pass"],
                        monitor_result["monitor_metrics"][
                            "temporal_flickering_pass"
                        ],
                        monitor_result["monitor_metrics"]["gate_pass"],
                    ],
                    device=accelerator.device,
                    dtype=torch.float32,
                )
                gathered_monitor_metrics = accelerator.gather(
                    local_monitor_metrics
                ).float().cpu().reshape(-1, 8)
                if accelerator.is_main_process:
                    monitor_cfg = cfg["post_update_eval"]
                    fixed_indices = [
                        int(value) for value in monitor_cfg["sample_indices"]
                    ]
                    fixed_seeds = [
                        int(value) for value in monitor_cfg["seeds"]
                    ]
                    fixed_names = [
                        str(value) for value in monitor_cfg["case_names"]
                    ]
                    reward_values = gathered_monitor_metrics[:, 0].tolist()
                    dynamic_values = gathered_monitor_metrics[:, 1].tolist()
                    motion_quality_values = gathered_monitor_metrics[:, 2].tolist()
                    dynamic_lower_pass_values = (
                        gathered_monitor_metrics[:, 3].tolist()
                    )
                    dynamic_upper_pass_values = (
                        gathered_monitor_metrics[:, 4].tolist()
                    )
                    imaging_quality_pass_values = (
                        gathered_monitor_metrics[:, 5].tolist()
                    )
                    temporal_flickering_pass_values = (
                        gathered_monitor_metrics[:, 6].tolist()
                    )
                    gate_pass_values = gathered_monitor_metrics[:, 7].tolist()
                    fixed_reward_record = {
                        "step": int(global_step),
                        "num_cases": len(reward_values),
                        "reward_mean": float(
                            gathered_monitor_metrics[:, 0].mean().item()
                        ),
                        "reward_std": float(
                            gathered_monitor_metrics[:, 0].std(unbiased=False).item()
                        ),
                        "reward_min": float(
                            gathered_monitor_metrics[:, 0].min().item()
                        ),
                        "reward_max": float(
                            gathered_monitor_metrics[:, 0].max().item()
                        ),
                        "vjepa_mean": float(
                            gathered_monitor_metrics[:, 0].mean().item()
                        ),
                        "dynamic_motion_ratio_mean": float(
                            gathered_monitor_metrics[:, 1].mean().item()
                        ),
                        "motion_quality_mean": float(
                            gathered_monitor_metrics[:, 2].mean().item()
                        ),
                        "dynamic_lower_pass_rate": float(
                            gathered_monitor_metrics[:, 3].mean().item()
                        ),
                        "dynamic_upper_pass_rate": float(
                            gathered_monitor_metrics[:, 4].mean().item()
                        ),
                        "imaging_quality_pass_rate": float(
                            gathered_monitor_metrics[:, 5].mean().item()
                        ),
                        "temporal_flickering_pass_rate": float(
                            gathered_monitor_metrics[:, 6].mean().item()
                        ),
                        "gate_pass_rate": float(
                            gathered_monitor_metrics[:, 7].mean().item()
                        ),
                        "positive_advantage_motion_floor": (
                            cfg["nft"].get("positive_advantage_motion_floor")
                        ),
                        "cases": [
                            {
                                "rank": int(rank),
                                "name": fixed_names[rank],
                                "sample_index": fixed_indices[rank],
                                "seed": fixed_seeds[rank],
                                "reward": float(reward_values[rank]),
                                "vjepa": float(reward_values[rank]),
                                "dynamic_motion_ratio": float(dynamic_values[rank]),
                                "motion_quality": float(
                                    motion_quality_values[rank]
                                ),
                                "dynamic_lower_pass": float(
                                    dynamic_lower_pass_values[rank]
                                ),
                                "dynamic_upper_pass": float(
                                    dynamic_upper_pass_values[rank]
                                ),
                                "imaging_quality_pass": float(
                                    imaging_quality_pass_values[rank]
                                ),
                                "temporal_flickering_pass": float(
                                    temporal_flickering_pass_values[rank]
                                ),
                                "gate_pass": float(gate_pass_values[rank]),
                            }
                            for rank in range(len(reward_values))
                        ],
                    }
                    reward_jsonl, reward_curve = update_fixed_reward_curve(
                        output, fixed_reward_record
                    )
                    print(
                        "POST_UPDATE_FIXED_REWARD "
                        f"step={global_step} "
                        f"mean={fixed_reward_record['reward_mean']:.6f} "
                        "dynamic_motion_ratio_mean="
                        f"{fixed_reward_record['dynamic_motion_ratio_mean']:.6f} "
                        "motion_quality_mean="
                        f"{fixed_reward_record['motion_quality_mean']:.6f} "
                        "dynamic_gate="
                        f"{fixed_reward_record['dynamic_lower_pass_rate']:.3f}/"
                        f"{fixed_reward_record['dynamic_upper_pass_rate']:.3f} "
                        "iq_gate="
                        f"{fixed_reward_record['imaging_quality_pass_rate']:.3f} "
                        "flicker_gate="
                        f"{fixed_reward_record['temporal_flickering_pass_rate']:.3f} "
                        "and_gate="
                        f"{fixed_reward_record['gate_pass_rate']:.3f} "
                        f"std={fixed_reward_record['reward_std']:.6f} "
                        f"curve={reward_curve} jsonl={reward_jsonl}",
                        flush=True,
                    )
                    if wandb_run is not None:
                        wandb_payload = {
                            "train/step": int(global_step),
                            "post_update_eval/reward_mean": (
                                fixed_reward_record["reward_mean"]
                            ),
                            "post_update_eval/reward_std": (
                                fixed_reward_record["reward_std"]
                            ),
                            "post_update_eval/reward_min": (
                                fixed_reward_record["reward_min"]
                            ),
                            "post_update_eval/reward_max": (
                                fixed_reward_record["reward_max"]
                            ),
                            "post_update_eval/vjepa_mean": (
                                fixed_reward_record["vjepa_mean"]
                            ),
                            "post_update_eval/dynamic_motion_ratio_mean": (
                                fixed_reward_record["dynamic_motion_ratio_mean"]
                            ),
                            "post_update_eval/motion_quality_mean": (
                                fixed_reward_record["motion_quality_mean"]
                            ),
                            "post_update_eval/dynamic_lower_pass_rate": (
                                fixed_reward_record["dynamic_lower_pass_rate"]
                            ),
                            "post_update_eval/dynamic_upper_pass_rate": (
                                fixed_reward_record["dynamic_upper_pass_rate"]
                            ),
                            "post_update_eval/imaging_quality_pass_rate": (
                                fixed_reward_record["imaging_quality_pass_rate"]
                            ),
                            "post_update_eval/temporal_flickering_pass_rate": (
                                fixed_reward_record[
                                    "temporal_flickering_pass_rate"
                                ]
                            ),
                            "post_update_eval/gate_pass_rate": (
                                fixed_reward_record["gate_pass_rate"]
                            ),
                            **{
                                f"post_update_eval/{item['name']}/vjepa": item["vjepa"]
                                for item in fixed_reward_record["cases"]
                            },
                            **{
                                f"post_update_eval/{item['name']}/dynamic_motion_ratio": (
                                    item["dynamic_motion_ratio"]
                                )
                                for item in fixed_reward_record["cases"]
                            },
                            **{
                                f"post_update_eval/{item['name']}/motion_quality": (
                                    item["motion_quality"]
                                )
                                for item in fixed_reward_record["cases"]
                            },
                            **{
                                f"post_update_eval/{item['name']}/{gate_name}": (
                                    item[gate_name]
                                )
                                for item in fixed_reward_record["cases"]
                                for gate_name in (
                                    "dynamic_lower_pass",
                                    "dynamic_upper_pass",
                                    "imaging_quality_pass",
                                    "temporal_flickering_pass",
                                    "gate_pass",
                                )
                            },
                        }
                        plot_every = max(
                            int(monitor_cfg.get("plot_every", 1)), 1
                        )
                        if (
                            monitor_cfg.get("log_curve_image", True)
                            and global_step % plot_every == 0
                        ):
                            import wandb as wandb_sdk
                            wandb_payload["post_update_eval/reward_curve"] = (
                                wandb_sdk.Image(str(reward_curve))
                            )
                        wandb_run.log(wandb_payload)
                accelerator.wait_for_everyone()
            iteration_timing["post_update_infer_sec"] += (
                synchronized_time(accelerator.device) - stage_started_at
            )
            stage_started_at = synchronized_time(accelerator.device)
            should_save = global_step % save_steps == 0
            if dense_save_start is not None and global_step >= int(dense_save_start):
                should_save = global_step % dense_save_steps == 0
            if should_save:
                save_checkpoint(
                    accelerator, model, optimizer, lr_scheduler, output, global_step
                )
            iteration_timing["checkpoint_sec"] += (
                synchronized_time(accelerator.device) - stage_started_at
            )
            iteration_timing["total_sec"] = (
                synchronized_time(accelerator.device) - iteration_started_at
            )
            timing_keys = list(iteration_timing)
            local_timing = torch.tensor(
                [iteration_timing[key] for key in timing_keys],
                device=accelerator.device,
                dtype=torch.float64,
            ).reshape(1, -1)
            gathered_timing = accelerator.gather(local_timing).reshape(
                -1, len(timing_keys)
            )
            wall_timing = gathered_timing.max(dim=0).values.cpu().tolist()
            wall_timing = dict(zip(timing_keys, wall_timing))
            candidate_count_per_rank = groups_per_iteration * candidates_per_rank
            wall_timing["rollout_per_candidate_sec"] = (
                wall_timing["rollout_sec"] / candidate_count_per_rank
            )
            wall_timing["reward_per_candidate_sec"] = (
                wall_timing["reward_sec"] / candidate_count_per_rank
            )
            if accelerator.is_main_process:
                print(
                    "RL_STAGE_TIMING "
                    f"step={global_step} "
                    + " ".join(
                        f"{key}={value:.3f}"
                        for key, value in wall_timing.items()
                    ),
                    flush=True,
                )
                if wandb_run is not None:
                    wandb_run.log({
                        "train/step": global_step,
                        **{
                            f"timing/{key}": value
                            for key, value in wall_timing.items()
                        },
                    })
        if global_step >= max_steps:
            break
    save_checkpoint(accelerator, model, optimizer, lr_scheduler, output, global_step)
    if wandb_enabled:
        accelerator.end_training()


if __name__ == "__main__":
    main()
