#!/usr/bin/env python3

from __future__ import annotations

import argparse
import base64
import copy
import io
import json
import os
import pickle
import sys
import tempfile
import time
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from einops import rearrange
import imageio.v2 as imageio
import numpy as np
import requests
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

REWARD_PROTOCOL = "gt_vjepa_region_negative_l1_v31"
PROJECT_ROOT = Path(__file__).resolve().parents[2]

PHYSFORCE_VLM_COMPONENT_WEIGHTS = {
    "artifact_free": 0.35,
    "temporal_coherence": 0.20,
    "object_integrity": 0.30,
    "scene_quality": 0.15,
}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=18200)
    p.add_argument(
        "--model",
        choices=["vith", "vitg", "vitg384", "vjepa2_1_vitg_384"],
        default="vjepa2_1_vitg_384",
    )
    p.add_argument("--window-size", type=int, default=16)
    p.add_argument("--context-frames", type=int, default=8)
    p.add_argument("--stride", type=int, default=8)
    p.add_argument("--window-batch-size", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--input-height", type=int, default=384)
    p.add_argument("--input-width", type=int, default=384)
    p.add_argument(
        "--checkpoint",
        default=os.environ.get("WMREWARD_CHECKPOINT", "models/VJEPA2.1/vjepa2_1_vitg_384.pt"),
    )
    p.add_argument(
        "--vjepa-root",
        default=str(PROJECT_ROOT / "third_party" / "vjepa2"),
    )
    p.add_argument(
        "--vbench-root",
        default=str(PROJECT_ROOT / "third_party" / "VBench"),
    )
    p.add_argument("--vbench-cache", default=os.environ.get("PHYSFORCE_VBENCH_CACHE", "cache/vbench"))
    p.add_argument(
        "--vbench-clip-l-checkpoint",
        default=os.environ.get("PHYSFORCE_CLIP_L_CHECKPOINT", "cache/clip/ViT-L-14.pt"),
    )
    p.add_argument(
        "--vbench-clip-b-checkpoint",
        default=os.environ.get("PHYSFORCE_CLIP_B_CHECKPOINT"),
    )
    p.add_argument("--vbench-dino-root")
    p.add_argument("--vbench-dino-checkpoint")
    p.add_argument("--vbench-raft-checkpoint")
    p.add_argument("--vbench-consistency-batch-size", type=int, default=16)
    p.add_argument("--video-fps", type=int, default=10)
    p.add_argument("--physforce-vlm-endpoints-file", default=None)
    p.add_argument("--physforce-vlm-frames", type=int, default=6)
    p.add_argument("--physforce-vlm-timeout", type=float, default=120.0)
    p.add_argument("--physforce-vlm-max-side", type=int, default=384)
    args = p.parse_args()
    cache = Path(args.vbench_cache)
    dino = Path(os.environ.get("PHYSFORCE_DINO_MODEL_ROOT", cache / "dino_model"))
    raft = Path(os.environ.get("PHYSFORCE_RAFT_MODEL_ROOT", cache / "raft_model/models"))
    args.vbench_clip_b_checkpoint = args.vbench_clip_b_checkpoint or str(cache / "clip_model/ViT-B-32.pt")
    args.vbench_dino_root = args.vbench_dino_root or str(dino / "facebookresearch_dino_main")
    args.vbench_dino_checkpoint = args.vbench_dino_checkpoint or str(dino / "dino_vitbase16_pretrain.pth")
    args.vbench_raft_checkpoint = args.vbench_raft_checkpoint or str(raft / "raft-things.pth")
    return args


def load_physforce_vlm_endpoints(path):
    if path is None:
        return []
    endpoint_path = Path(path)
    if not endpoint_path.is_file():
        raise FileNotFoundError(
            f"PhysForce VLM endpoint file does not exist: {endpoint_path}"
        )
    payload = json.loads(endpoint_path.read_text(encoding="utf-8"))
    endpoints = payload.get("endpoints") if isinstance(payload, dict) else None
    if not isinstance(endpoints, list) or not endpoints:
        raise ValueError("PhysForce VLM endpoint file needs a non-empty endpoints list")
    validated = []
    for index, endpoint in enumerate(endpoints):
        if not isinstance(endpoint, dict):
            raise ValueError(f"PhysForce VLM endpoint {index} must be an object")
        item = {
            key: str(endpoint.get(key, "")).strip()
            for key in ("name", "api_base", "api_key", "model")
        }
        missing = [key for key, value in item.items() if not value]
        if missing:
            raise ValueError(
                f"PhysForce VLM endpoint {index} is missing: {', '.join(missing)}"
            )
        validated.append(item)
    return validated


def sample_physforce_vlm_frames(video_tchw):
    count = min(int(ARGS.physforce_vlm_frames), int(video_tchw.shape[0]))
    indices = torch.linspace(0, video_tchw.shape[0] - 1, count).long()
    return [video_tchw[index] for index in indices]


def physforce_vlm_frame_data_url(frame):
    array = (
        frame.detach().float().clamp(0, 1).mul(255).byte()
        .permute(1, 2, 0).cpu().numpy()
    )
    image = Image.fromarray(array)
    max_side = int(ARGS.physforce_vlm_max_side)
    if max(image.size) > max_side:
        image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=82, optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def parse_physforce_vlm_result(content):
    if not isinstance(content, str):
        raise ValueError("PhysForce VLM response content is not text")
    text = content.strip()
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1].strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("PhysForce VLM response does not contain a JSON object")
    result = json.loads(text[start:end + 1])
    components = {}
    for key in PHYSFORCE_VLM_COMPONENT_WEIGHTS:
        raw_value = result[key]
        if isinstance(raw_value, bool):
            raise ValueError(f"PhysForce VLM {key} score must be numeric")
        value = float(raw_value)
        if not np.isfinite(value) or not 0.0 <= value <= 100.0:
            raise ValueError(f"PhysForce VLM {key} score is outside [0,100]")
        components[key] = value / 100.0
    score = sum(
        PHYSFORCE_VLM_COMPONENT_WEIGHTS[key] * components[key]
        for key in PHYSFORCE_VLM_COMPONENT_WEIGHTS
    )
    return float(score), components


def physforce_vlm_question(prompt):
    task_context = str(prompt or "").strip()
    return (
        "The images are uniformly sampled video frames in chronological order "
        "from a force-conditioned object-motion generation task. Inspect the "
        "actual frames carefully and judge video quality, not motion magnitude. "
        "Do not give a higher score merely because a video is static or has little "
        "change. Legitimate force-driven deformation is allowed; penalize identity "
        "loss, melting, duplicated or missing parts, tearing, severe blur, flicker, "
        "stutter, teleportation, and background corruption.\n\n"
        "Give four independently chosen integer scores from 0 (unusable) to 100 "
        "(excellent):\n"
        "- artifact_free: frame-level rendering without noise, warping, ghosting, "
        "or corrupted texture (35%).\n"
        "- temporal_coherence: coherent chronological evolution without flicker, "
        "jumps, frozen-frame hacking, or inconsistent geometry (20%).\n"
        "- object_integrity: the main object remains recognizable and structurally "
        "complete while it responds to force (30%).\n"
        "- scene_quality: background and overall visual realism remain stable and "
        "clean (15%).\n\n"
        "Return exactly one valid JSON object with the keys artifact_free, "
        "temporal_coherence, object_integrity, scene_quality, and reason. The four "
        "score values must be JSON numbers selected from visual evidence. The reason "
        "must cite the most important visible defect or strength. Do not output "
        "markdown.\n\n"
        f"Task description: {task_context}. Use it only to identify the intended "
        "main object and legitimate motion; do not score prompt adherence."
    )


def compute_physforce_vlm_quality(video_tchw, prompt):
    if not PHYSFORCE_VLM_ENDPOINTS:
        raise ValueError(
            "VLM reward requires --physforce-vlm-endpoints-file; "
            "no endpoints are configured"
        )
    content = [{"type": "text", "text": physforce_vlm_question(prompt)}]
    content.extend({
        "type": "image_url",
        "image_url": {
            "url": physforce_vlm_frame_data_url(frame),
            "detail": "low",
        },
    } for frame in sample_physforce_vlm_frames(video_tchw))

    global PHYSFORCE_VLM_NEXT_ENDPOINT
    start = PHYSFORCE_VLM_NEXT_ENDPOINT
    PHYSFORCE_VLM_NEXT_ENDPOINT = (start + 1) % len(PHYSFORCE_VLM_ENDPOINTS)
    errors = []
    for offset in range(len(PHYSFORCE_VLM_ENDPOINTS)):
        endpoint_index = (start + offset) % len(PHYSFORCE_VLM_ENDPOINTS)
        endpoint = PHYSFORCE_VLM_ENDPOINTS[endpoint_index]
        request_started = time.perf_counter()
        try:
            response = requests.post(
                f"{endpoint['api_base'].rstrip('/')}/chat/completions",
                headers={
                    "Authorization": f"Bearer {endpoint['api_key']}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": endpoint["model"],
                    "temperature": 0,
                    "messages": [{"role": "user", "content": content}],
                },
                timeout=float(ARGS.physforce_vlm_timeout),
            )
            response.raise_for_status()
            result = response.json()
            score, components = parse_physforce_vlm_result(
                result["choices"][0]["message"]["content"]
            )
            return score, components, {
                "endpoint_index": float(endpoint_index),
                "failover_count": float(offset),
                "latency_ms": float(
                    (time.perf_counter() - request_started) * 1000.0
                ),
            }
        except (requests.RequestException, KeyError, IndexError, TypeError, ValueError) as exc:
            errors.append(f"{endpoint['name']}: {type(exc).__name__}: {exc}")
    raise RuntimeError(
        "all PhysForce VLM endpoints failed: " + " | ".join(errors)
    )


def load_vbench_models():
    vbench_root = Path(ARGS.vbench_root)
    cache = Path(ARGS.vbench_cache)
    paths = {
        "amt_config": vbench_root / "vbench/third_party/amt/cfgs/AMT-S.yaml",
        "amt_checkpoint": cache / "amt_model/amt-s.pth",
        "aesthetic_checkpoint": (
            cache / "aesthetic_model/emb_reader/sa_0_4_vit_l_14_linear.pth"
        ),
        "clip_l_checkpoint": Path(ARGS.vbench_clip_l_checkpoint),
        "clip_b_checkpoint": Path(ARGS.vbench_clip_b_checkpoint),
        "dino_root": Path(ARGS.vbench_dino_root),
        "dino_checkpoint": Path(ARGS.vbench_dino_checkpoint),
        "raft_checkpoint": Path(ARGS.vbench_raft_checkpoint),
        "musiq_checkpoint": cache / "pyiqa_model/musiq_spaq_ckpt-358bb6af.pth",
    }
    file_keys = [
        "amt_config", "amt_checkpoint", "aesthetic_checkpoint",
        "clip_l_checkpoint", "clip_b_checkpoint", "dino_checkpoint",
        "raft_checkpoint", "musiq_checkpoint",
    ]
    missing = [str(paths[key]) for key in file_keys if not paths[key].is_file()]
    if not (paths["dino_root"] / "hubconf.py").is_file():
        missing.append(str(paths["dino_root"] / "hubconf.py"))
    if missing:
        raise FileNotFoundError(f"Missing local VBench checkpoints: {missing}")
    sys.path.insert(0, str(vbench_root))
    import clip
    from pyiqa.archs.musiq_arch import MUSIQ
    from vbench.aesthetic_quality import get_aesthetic_model, laion_aesthetic
    from vbench.dynamic_degree import DynamicDegree
    from vbench.third_party.RAFT.core.utils_core.utils import InputPadder
    from vbench.imaging_quality import technical_quality
    from vbench.motion_smoothness import MotionSmoothness
    from vbench.temporal_flickering import cal_score as temporal_flickering
    from vbench.utils import clip_transform, dino_transform
    from easydict import EasyDict as edict

    device = "cuda"
    motion = MotionSmoothness(
        str(paths["amt_config"]), str(paths["amt_checkpoint"]), device
    )
    aesthetic = get_aesthetic_model(
        str(paths["aesthetic_checkpoint"].parent)
    ).to(device).eval()
    clip_model, _ = clip.load(str(paths["clip_l_checkpoint"]), device=device)
    clip_model.eval()
    background_clip, _ = clip.load(
        str(paths["clip_b_checkpoint"]), device=device
    )
    background_clip.eval()
    saved_utils_module = sys.modules.pop("utils", None)
    sys.path.insert(0, str(paths["dino_root"]))
    try:
        dino = torch.hub.load(
            str(paths["dino_root"]), "dino_vitb16", source="local",
            trust_repo=True, pretrained=False,
        )
    finally:
        sys.path.remove(str(paths["dino_root"]))
        sys.modules.pop("utils", None)
        if saved_utils_module is not None:
            sys.modules["utils"] = saved_utils_module
    dino_state = torch.load(paths["dino_checkpoint"], map_location="cpu")
    dino.load_state_dict(dino_state, strict=True)
    dino = dino.to(device).eval()
    dynamic = DynamicDegree(
        edict({
            "model": str(paths["raft_checkpoint"]),
            "small": False,
            "mixed_precision": False,
            "alternate_corr": False,
        }),
        device,
    )
    imaging = MUSIQ(pretrained_model_path=str(paths["musiq_checkpoint"]))
    imaging = imaging.to(device).eval()
    return {
        "motion": motion,
        "temporal_flickering": temporal_flickering,
        "aesthetic": aesthetic,
        "clip": clip_model,
        "background_clip": background_clip,
        "clip_transform": clip_transform(224),
        "dino": dino,
        "dino_transform": dino_transform(224),
        "dynamic": dynamic,
        "raft_padder": InputPadder,
        "laion_aesthetic": laion_aesthetic,
        "imaging": imaging,
        "technical_quality": technical_quality,
    }


def _feature_consistency(features):
    if features.ndim != 2 or features.shape[0] < 2:
        raise ValueError(
            f"Expected at least two frame features [T,D], got {features.shape}"
        )
    features = F.normalize(features.float(), dim=-1, p=2)
    adjacent = F.cosine_similarity(features[1:], features[:-1], dim=-1)
    first = F.cosine_similarity(
        features[1:], features[:1].expand(features.shape[0] - 1, -1), dim=-1
    )
    return float(
        ((adjacent.clamp_min(0.0) + first.clamp_min(0.0)) * 0.5)
        .mean().item()
    )


def _compute_consistency_scores(frames_uint8):
    batch_size = int(ARGS.vbench_consistency_batch_size)
    if batch_size < 1:
        raise ValueError("vbench consistency batch size must be >= 1")
    frame_tensor = torch.from_numpy(frames_uint8).permute(0, 3, 1, 2)

    dino_input = VBENCH_MODELS["dino_transform"](frame_tensor)
    dino_features = []
    dino_dtype = next(VBENCH_MODELS["dino"].parameters()).dtype
    for chunk in dino_input.split(batch_size):
        dino_features.append(
            VBENCH_MODELS["dino"](
                chunk.to(device="cuda", dtype=dino_dtype, non_blocking=True)
            ).detach()
        )
    subject_consistency = _feature_consistency(torch.cat(dino_features, dim=0))

    clip_input = VBENCH_MODELS["clip_transform"](frame_tensor)
    clip_features = []
    clip_dtype = next(VBENCH_MODELS["background_clip"].parameters()).dtype
    for chunk in clip_input.split(batch_size):
        clip_features.append(
            VBENCH_MODELS["background_clip"].encode_image(
                chunk.to(device="cuda", dtype=clip_dtype, non_blocking=True)
            ).detach()
        )
    background_consistency = _feature_consistency(
        torch.cat(clip_features, dim=0)
    )
    return subject_consistency, background_consistency


def _compute_dynamic_scores(video_path):
    dynamic = VBENCH_MODELS["dynamic"]
    frames = dynamic.get_frames(video_path)
    dynamic.set_params(frame=frames[0], count=len(frames))
    flow_scores = []
    for image1, image2 in zip(frames[:-1], frames[1:]):
        padder = VBENCH_MODELS["raft_padder"](image1.shape)
        image1, image2 = padder.pad(image1, image2)
        _, flow_up = dynamic.model(image1, image2, iters=20, test_mode=True)
        flow_scores.append(float(dynamic.get_score(image1, flow_up)))
    if not flow_scores:
        return 0.0, 0.0
    count_num = max(1, min(int(dynamic.params["count_num"]), len(flow_scores)))
    threshold = max(float(dynamic.params["thres"]), 1.0e-6)
    kth_largest = sorted(flow_scores, reverse=True)[count_num - 1]
    motion_ratio = max(0.0, kth_largest / threshold)
    return float(dynamic.check_move(flow_scores)), float(motion_ratio)


def compute_vbench_quality(video_tchw):
    if video_tchw.ndim != 4 or video_tchw.shape[1] != 3:
        raise ValueError(
            f"Expected VBench video [T,3,H,W], got {tuple(video_tchw.shape)}"
        )
    frames = (
        video_tchw.detach().float().clamp(0, 1).permute(0, 2, 3, 1)
        .mul(255).round().byte().cpu().numpy()
    )
    handle = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    video_path = handle.name
    handle.close()
    writer = imageio.get_writer(video_path, fps=int(ARGS.video_fps), quality=8)
    try:
        for frame in frames:
            writer.append_data(frame)
    finally:
        writer.close()
    try:
        motion_smoothness = float(VBENCH_MODELS["motion"].motion_score(video_path))
        temporal_flickering = float(
            VBENCH_MODELS["temporal_flickering"](video_path)
        )
        aesthetic_quality = float(
            VBENCH_MODELS["laion_aesthetic"](
                VBENCH_MODELS["aesthetic"],
                VBENCH_MODELS["clip"],
                [video_path],
                "cuda",
            )[0]
        )
        imaging_quality = float(
            VBENCH_MODELS["technical_quality"](
                VBENCH_MODELS["imaging"], [video_path], "cuda"
            )[0]
        )
        subject_consistency, background_consistency = (
            _compute_consistency_scores(frames)
        )
        dynamic_degree, dynamic_motion_ratio = _compute_dynamic_scores(video_path)
    finally:
        Path(video_path).unlink(missing_ok=True)
    values = {
        "motion_smoothness": motion_smoothness,
        "temporal_flickering": temporal_flickering,
        "aesthetic_quality": aesthetic_quality,
        "imaging_quality": imaging_quality,
        "subject_consistency": subject_consistency,
        "background_consistency": background_consistency,
        "dynamic_degree": dynamic_degree,
        "dynamic_motion_ratio": dynamic_motion_ratio,
    }
    if not all(np.isfinite(value) for value in values.values()):
        raise RuntimeError(f"Non-finite VBench score: {values}")
    return {
        key: float(max(0.0, value)) if key == "dynamic_motion_ratio"
        else float(np.clip(value, 0.0, 1.0))
        for key, value in values.items()
    }


def compute_dynamic_motion_only(video_tchw):
    if video_tchw.ndim != 4 or video_tchw.shape[1] != 3:
        raise ValueError(
            f"Expected dynamic-only video [T,3,H,W], got {tuple(video_tchw.shape)}"
        )
    frames = (
        video_tchw.detach().float().clamp(0, 1).permute(0, 2, 3, 1)
        .mul(255).round().byte().cpu().numpy()
    )
    handle = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    video_path = handle.name
    handle.close()
    writer = imageio.get_writer(video_path, fps=int(ARGS.video_fps), quality=8)
    try:
        for frame in frames:
            writer.append_data(frame)
    finally:
        writer.close()
    try:
        dynamic_degree, dynamic_motion_ratio = _compute_dynamic_scores(video_path)
    finally:
        Path(video_path).unlink(missing_ok=True)
    if not np.isfinite(dynamic_motion_ratio):
        raise RuntimeError(
            f"Non-finite dynamic-only score: {dynamic_motion_ratio}"
        )
    return float(dynamic_degree), float(max(dynamic_motion_ratio, 0.0))


def load_models(model_name):
    specs = {
        "vith": ("vjepa2_vit_huge", 256, False, 1),
        "vitg": ("vjepa2_vit_giant", 256, False, 1),
        "vitg384": ("vjepa2_vit_giant_384", 384, False, 1),
        "vjepa2_1_vitg_384": ("vjepa2_1_vit_giant_384", 384, True, 4),
    }
    hub_name, img_size, hierarchical, distillation_levels = specs[model_name]
    repo = ARGS.vjepa_root
    encoder, predictor = torch.hub.load(
        repo, hub_name, source="local", trust_repo=True,
        pretrained=False,
    )
    checkpoint_path = Path(ARGS.checkpoint)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"V-JEPA checkpoint not found: {checkpoint_path}")
    state = torch.load(
        checkpoint_path, map_location="cpu", mmap=True, weights_only=False
    )

    def clean(source):
        return {
            key.replace("module.", "").replace("backbone.", ""): value
            for key, value in source.items()
        }

    encoder_key = "target_encoder" if "target_encoder" in state else "encoder"
    enc_result = encoder.load_state_dict(clean(state[encoder_key]), strict=True)
    pred_result = predictor.load_state_dict(clean(state["predictor"]), strict=True)
    print(
        f"Loaded local checkpoint {checkpoint_path}: "
        f"encoder_missing={len(enc_result.missing_keys)}, "
        f"encoder_unexpected={len(enc_result.unexpected_keys)}, "
        f"predictor_missing={len(pred_result.missing_keys)}, "
        f"predictor_unexpected={len(pred_result.unexpected_keys)}",
        flush=True,
    )
    del state
    target_encoder = copy.deepcopy(encoder)
    return (
        encoder.cuda().eval(),
        target_encoder.cuda().eval(),
        predictor.cuda().eval(),
        img_size,
        hierarchical,
        distillation_levels,
    )


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        print(f"[WMReward] {self.address_string()} {fmt % args}", flush=True)

    def do_GET(self):
        if self.path != "/health":
            self.send_error(404)
            return
        body = pickle.dumps(
            {
                "ok": True,
                "model": ARGS.model,
                "model_image_size": MODEL_IMAGE_SIZE,
                "input_size": {
                    "width": INPUT_WIDTH,
                    "height": INPUT_HEIGHT,
                },
                "patch_grid": {
                    "width": GRID_WIDTH,
                    "height": GRID_HEIGHT,
                },
                "window_batch_size": ARGS.window_batch_size,
                "window_size": ARGS.window_size,
                "context_frames": ARGS.context_frames,
                "future_frames": ARGS.window_size - ARGS.context_frames,
                "stride": ARGS.stride,
                "checkpoint": ARGS.checkpoint,
                "reward_protocol": REWARD_PROTOCOL,
                "server_entry": str(Path(__file__).resolve()),
                "project_root": str(PROJECT_ROOT),
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
                "vjepa_root": str(Path(ARGS.vjepa_root).resolve()),
                "vbench_root": str(Path(ARGS.vbench_root).resolve()),
                "physforce_vlm_endpoint_count": len(PHYSFORCE_VLM_ENDPOINTS),
                "physforce_vlm_endpoint_names": [
                    endpoint["name"] for endpoint in PHYSFORCE_VLM_ENDPOINTS
                ],
                "physforce_vlm_models": sorted({
                    endpoint["model"] for endpoint in PHYSFORCE_VLM_ENDPOINTS
                }),
            },
            protocol=pickle.HIGHEST_PROTOCOL,
        )
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path != "/score":
            self.send_error(404)
            return
        try:
            length = int(self.headers["Content-Length"])
            payload = pickle.loads(self.rfile.read(length))
            videos = payload["generated_videos"]
            dynamic_only = bool(payload.get("dynamic_only", False))
            skip_vbench_metrics = bool(
                payload.get("skip_vbench_metrics", False)
            )
            prompts = payload.get("prompts")
            ground_truth_videos = payload.get("ground_truth_videos")
            attribution_maps = payload.get("attribution_maps")
            visualization_paths = payload.get("vjepa_visualization_paths")
            visualization_fps = int(
                payload.get("vjepa_visualization_fps", 4)
            )
            reward_protocol = payload.get("reward_protocol")
            attribution_threshold = payload.get(
                "region_attribution_threshold", 0.65
            )
            if attribution_threshold is not None:
                attribution_threshold = float(attribution_threshold)
            weight_power = float(payload.get("region_weight_power", 1.0))
            region_reward_metric = str(
                payload.get("region_reward_metric", "negative_l1")
            ).strip().lower()
            motion_threshold = float(payload.get("vjepa_motion_threshold", 0.02))
            motion_scale = float(payload.get("vjepa_motion_scale", 0.10))
            self_weight = float(
                payload.get("self_predictor_reward_weight", 1.0)
            )
            gt_weight = float(payload.get("gt_encoder_reward_weight", 0.0))
            temporal_weight = float(payload.get("vbench_temporal_reward_weight", 0.0))
            visual_weight = float(payload.get("vbench_visual_reward_weight", 0.0))
            consistency_weight = float(
                payload.get("vbench_consistency_reward_weight", 0.0)
            )
            dynamic_weight = float(
                payload.get("vbench_dynamic_reward_weight", 0.0)
            )
            physforce_vlm_weight = float(
                payload.get("physforce_vlm_quality_reward_weight", 0.0)
            )
            vbench_only = bool(payload.get("vbench_only", False))
            apply_quality_gate = bool(payload.get("apply_quality_gate", True))
            constraint_metric = str(payload.get("constraint_metric", "")).strip()
            constraint_threshold = float(payload.get("constraint_threshold", 0.0))
            constraint_upper_threshold = float(
                payload.get("constraint_upper_threshold", 1.0e9)
            )
            constraint_metric_center = float(
                payload.get("constraint_metric_center", 1.0)
            )
            constraint_scale = float(payload.get("constraint_scale", 1.0))
            constraint_penalty_base = float(
                payload.get("constraint_penalty_base", -1.0)
            )
            constraint_mode = str(
                payload.get("constraint_mode", "hard_penalty")
            ).strip()
            constraint_motion_smoothness_floor = float(
                payload.get("constraint_motion_smoothness_floor", 0.0)
            )
            constraint_temporal_flickering_floor = float(
                payload.get("constraint_temporal_flickering_floor", 0.0)
            )
            constraint_imaging_quality_floor = float(
                payload.get("constraint_imaging_quality_floor", 0.0)
            )
            smoothness_mix = float(payload.get("motion_smoothness_mix", 0.5))
            flickering_mix = float(payload.get("temporal_flickering_mix", 0.5))
            aesthetic_mix = float(payload.get("aesthetic_quality_mix", 0.4))
            imaging_mix = float(payload.get("imaging_quality_mix", 0.6))
            background_mix = float(payload.get("background_consistency_mix", 0.10))
            subject_mix = float(payload.get("subject_consistency_mix", 0.05))
            dynamic_soft_temperature = float(
                payload.get("dynamic_soft_temperature", 0.25)
            )
            quality_floors = {
                "motion_smoothness": float(payload.get("motion_smoothness_floor", 0.975)),
                "temporal_flickering": float(payload.get("temporal_flickering_floor", 0.950)),
                "aesthetic_quality": float(payload.get("aesthetic_quality_floor", 0.380)),
                "imaging_quality": float(payload.get("imaging_quality_floor", 0.530)),
            }
            quality_temperatures = {
                "motion_smoothness": float(payload.get("motion_smoothness_temperature", 0.005)),
                "temporal_flickering": float(payload.get("temporal_flickering_temperature", 0.010)),
                "aesthetic_quality": float(payload.get("aesthetic_quality_temperature", 0.030)),
                "imaging_quality": float(payload.get("imaging_quality_temperature", 0.030)),
            }
            if reward_protocol != REWARD_PROTOCOL:
                raise ValueError(
                    f"reward protocol mismatch: client={reward_protocol!r}, "
                    f"server={REWARD_PROTOCOL!r}"
                )
            if gt_weight > 0 and (
                ground_truth_videos is None
                or len(ground_truth_videos) != len(videos)
            ):
                raise ValueError(
                    "ground_truth_videos must contain one paired GT per generated "
                    "video when gt_encoder_reward_weight > 0"
                )
            if ground_truth_videos is None:
                ground_truth_videos = [None] * len(videos)
            if physforce_vlm_weight > 0 and not PHYSFORCE_VLM_ENDPOINTS:
                raise ValueError(
                    "physforce_vlm_quality_reward_weight > 0 requires configured "
                    "VLM endpoints via --physforce-vlm-endpoints-file"
                )
            if physforce_vlm_weight > 0 and (
                prompts is None or len(prompts) != len(videos)
            ):
                raise ValueError(
                    "prompts must contain one task description per generated "
                    "video when physforce_vlm_quality_reward_weight > 0"
                )
            if prompts is None:
                prompts = [""] * len(videos)
            if attribution_maps is not None and len(attribution_maps) != len(videos):
                raise ValueError(
                    "attribution_maps must contain one map per generated video"
                )
            if visualization_paths is not None and len(visualization_paths) != len(videos):
                raise ValueError(
                    "vjepa_visualization_paths must contain one path per video"
                )
            if visualization_fps < 1:
                raise ValueError("vjepa_visualization_fps must be >= 1")
            if attribution_threshold is not None and attribution_threshold < 0:
                raise ValueError("region_attribution_threshold must be non-negative")
            if weight_power <= 0:
                raise ValueError("region_weight_power must be positive")
            if region_reward_metric != "negative_l1":
                raise ValueError("region_reward_metric must be 'negative_l1'")
            if motion_threshold < 0:
                raise ValueError("vjepa_motion_threshold must be non-negative")
            if motion_scale <= 0:
                raise ValueError("vjepa_motion_scale must be positive")
            if self_weight < 0 or gt_weight < 0:
                raise ValueError("self/GT reward weights must be non-negative")
            if not vbench_only and self_weight + gt_weight <= 0:
                raise ValueError(
                    "non-VBench-only reward needs a positive V-JEPA weight"
                )
            if (
                temporal_weight < 0 or visual_weight < 0
                or consistency_weight < 0 or dynamic_weight < 0
                or physforce_vlm_weight < 0
            ):
                raise ValueError("combined reward weights must be non-negative")
            if (
                (0.0 if vbench_only else self_weight + gt_weight)
                + temporal_weight + visual_weight + consistency_weight
                + physforce_vlm_weight + dynamic_weight <= 0
            ):
                raise ValueError("combined reward weights must have a positive sum")
            if (
                (0.0 if vbench_only else self_weight + gt_weight)
                + temporal_weight + visual_weight + consistency_weight
                + physforce_vlm_weight <= 0
            ):
                raise ValueError(
                    "visual/temporal/consistency reward needs a positive sum"
                )
            for label, first, second in (
                ("temporal", smoothness_mix, flickering_mix),
                ("visual", aesthetic_mix, imaging_mix),
                ("consistency", background_mix, subject_mix),
            ):
                if first < 0 or second < 0 or first + second <= 0:
                    raise ValueError(f"{label} VBench mix must have a positive sum")
            if dynamic_soft_temperature <= 0:
                raise ValueError("dynamic_soft_temperature must be positive")
            if any(value <= 0 for value in quality_temperatures.values()):
                raise ValueError("VBench quality-gate temperatures must be positive")
            if constraint_metric not in ("", "dynamic_motion_ratio"):
                raise ValueError(
                    "constraint_metric must be empty or 'dynamic_motion_ratio'"
                )
            if not np.isfinite(constraint_threshold):
                raise ValueError("constraint_threshold must be finite")
            if not np.isfinite(constraint_upper_threshold):
                raise ValueError("constraint_upper_threshold must be finite")
            if constraint_upper_threshold < constraint_threshold:
                raise ValueError(
                    "constraint_upper_threshold must be >= constraint_threshold"
                )
            if (
                not np.isfinite(constraint_metric_center)
                or constraint_metric_center <= 0
            ):
                raise ValueError(
                    "constraint_metric_center must be finite and positive"
                )
            if not np.isfinite(constraint_scale) or constraint_scale <= 0:
                raise ValueError("constraint_scale must be finite and positive")
            if not np.isfinite(constraint_penalty_base):
                raise ValueError("constraint_penalty_base must be finite")
            if constraint_mode not in (
                "none", "hard_penalty", "eligibility_filter"
            ):
                raise ValueError(
                    "constraint_mode must be 'none', 'hard_penalty' or "
                    "'eligibility_filter'"
                )
            if skip_vbench_metrics and (
                dynamic_only
                or temporal_weight > 0
                or visual_weight > 0
                or consistency_weight > 0
                or dynamic_weight > 0
                or apply_quality_gate
                or bool(constraint_metric)
                or constraint_motion_smoothness_floor > 0
                or constraint_temporal_flickering_floor > 0
                or constraint_imaging_quality_floor > 0
            ):
                raise ValueError(
                    "skip_vbench_metrics is only valid for pure V-JEPA "
                    "evaluation with every VBench weight/gate/constraint disabled"
                )
            for label, value in (
                (
                    "constraint_motion_smoothness_floor",
                    constraint_motion_smoothness_floor,
                ),
                (
                    "constraint_temporal_flickering_floor",
                    constraint_temporal_flickering_floor,
                ),
                (
                    "constraint_imaging_quality_floor",
                    constraint_imaging_quality_floor,
                ),
            ):
                if not np.isfinite(value) or not 0.0 <= value <= 1.0:
                    raise ValueError(f"{label} must be finite and in [0, 1]")
            scores, surprises, diagnostics = [], [], []
            with torch.inference_mode():
                if attribution_maps is None:
                    attribution_maps = [None] * len(videos)
                if visualization_paths is None:
                    visualization_paths = [None] * len(videos)
                for video, ground_truth, attribution, visualization_path, prompt in zip(
                    videos, ground_truth_videos, attribution_maps,
                    visualization_paths, prompts
                ):
                    if video.ndim != 4:
                        raise ValueError(
                            f"Expected generated video [T,C,H,W], got {video.shape}"
                        )
                    video_tchw = video.float().clamp(0, 1)
                    if dynamic_only:
                        dynamic_degree, dynamic_motion_ratio = (
                            compute_dynamic_motion_only(video_tchw)
                        )
                        scores.append(dynamic_motion_ratio)
                        surprises.append(0.0)
                        diagnostics.append({
                            "dynamic_degree": float(dynamic_degree),
                            "dynamic_motion_ratio": float(dynamic_motion_ratio),
                        })
                        continue
                    if vbench_only:
                        diagnostic = {
                            "predictor_similarity": 0.0,
                            "static_similarity": 0.0,
                            "prediction_gain": 0.0,
                            "prediction_gain_raw": 0.0,
                            "predictable_innovation": 0.0,
                            "self_predictor_reward": 0.0,
                            "gt_encoder_negative_l1_reward": 0.0,
                            "motion_strength_mean": 0.0,
                            "dynamic_token_fraction": 0.0,
                            "region_token_fraction": 0.0,
                            "static_error_mean": 0.0,
                            "static_error_p50": 0.0,
                            "static_error_p90": 0.0,
                        }
                    else:
                        video_bcthw = (
                            video_tchw.permute(1, 0, 2, 3).unsqueeze(0) * 2 - 1
                        )
                        if gt_weight > 0:
                            if ground_truth.ndim != 4:
                                raise ValueError(
                                    "Expected ground-truth video [T,C,H,W], got "
                                    f"{ground_truth.shape}"
                                )
                            ground_truth = (
                                ground_truth.float().permute(1, 0, 2, 3)
                                .unsqueeze(0) * 2 - 1
                            )
                        _, diagnostic = compute_region_weighted_similarity(
                            video_bcthw,
                            ground_truth,
                            attribution,
                            attribution_threshold,
                            weight_power,
                            motion_threshold,
                            motion_scale,
                            self_weight,
                            gt_weight,
                            visualization_path=visualization_path,
                            visualization_fps=visualization_fps,
                        )
                    if skip_vbench_metrics:
                        vbench = {
                            "motion_smoothness": 0.0,
                            "temporal_flickering": 0.0,
                            "aesthetic_quality": 0.0,
                            "imaging_quality": 0.0,
                            "background_consistency": 0.0,
                            "subject_consistency": 0.0,
                            "dynamic_degree": 0.0,
                            "dynamic_motion_ratio": 0.0,
                        }
                    else:
                        vbench = compute_vbench_quality(video_tchw)
                    temporal_quality = (
                        smoothness_mix * vbench["motion_smoothness"]
                        + flickering_mix * vbench["temporal_flickering"]
                    ) / (smoothness_mix + flickering_mix)
                    visual_quality = (
                        aesthetic_mix * vbench["aesthetic_quality"]
                        + imaging_mix * vbench["imaging_quality"]
                    ) / (aesthetic_mix + imaging_mix)
                    consistency_quality = (
                        background_mix * vbench["background_consistency"]
                        + subject_mix * vbench["subject_consistency"]
                    ) / (background_mix + subject_mix)
                    dynamic_soft_reward = float(
                        1.0 / (
                            1.0 + np.exp(
                                -np.clip(
                                    (vbench["dynamic_motion_ratio"] - 1.0)
                                    / dynamic_soft_temperature,
                                    -60.0,
                                    60.0,
                                )
                            )
                        )
                    )
                    if physforce_vlm_weight > 0:
                        physforce_vlm_score, physforce_vlm_components, physforce_vlm_meta = (
                            compute_physforce_vlm_quality(video_tchw, prompt)
                        )
                    else:
                        physforce_vlm_score = 0.0
                        physforce_vlm_components = {
                            key: 0.0 for key in PHYSFORCE_VLM_COMPONENT_WEIGHTS
                        }
                        physforce_vlm_meta = {
                            "endpoint_index": -1.0,
                            "failover_count": 0.0,
                            "latency_ms": 0.0,
                        }
                    effective_self_weight = 0.0 if vbench_only else self_weight
                    effective_gt_weight = 0.0 if vbench_only else gt_weight
                    quality_weight = (
                        effective_self_weight + effective_gt_weight
                        + temporal_weight + visual_weight + consistency_weight
                        + physforce_vlm_weight
                    )
                    score_without_dynamic = (
                        effective_self_weight
                        * float(diagnostic["self_predictor_reward"])
                        + effective_gt_weight
                        * float(diagnostic["gt_encoder_negative_l1_reward"])
                        + temporal_weight * temporal_quality
                        + visual_weight * visual_quality
                        + consistency_weight * consistency_quality
                        + physforce_vlm_weight * physforce_vlm_score
                    ) / quality_weight
                    total_weight = quality_weight + dynamic_weight
                    score_before_quality_gate = (
                        quality_weight * score_without_dynamic
                        + dynamic_weight * dynamic_soft_reward
                    ) / total_weight
                    gate_components = {
                        key: float(
                            1.0 / (
                                1.0 + np.exp(
                                    -np.clip(
                                        (vbench[key] - quality_floors[key])
                                        / quality_temperatures[key],
                                        -60.0,
                                        60.0,
                                    )
                                )
                            )
                        )
                        for key in quality_floors
                    }
                    quality_gate = (
                        min(gate_components.values())
                        if apply_quality_gate else 1.0
                    )
                    primary_score = float(score_before_quality_gate * quality_gate)
                    constraint_enabled = bool(constraint_metric) or (
                        constraint_mode == "eligibility_filter"
                    )
                    constraint_value_raw = (
                        float(vbench[constraint_metric])
                        if constraint_metric else 0.0
                    )
                    constraint_value = (
                        constraint_value_raw / constraint_metric_center
                        if constraint_metric else 0.0
                    )
                    constraint_lower_violation = (
                        max(
                            (constraint_threshold - constraint_value)
                            / constraint_scale,
                            0.0,
                        )
                        if constraint_metric else 0.0
                    )
                    constraint_upper_violation = (
                        max(
                            (constraint_value - constraint_upper_threshold)
                            / constraint_scale,
                            0.0,
                        )
                        if constraint_metric else 0.0
                    )
                    constraint_violation = (
                        constraint_lower_violation + constraint_upper_violation
                    )
                    constraint_dynamic_lower_pass = (
                        constraint_lower_violation <= 0.0
                    )
                    constraint_dynamic_upper_pass = (
                        constraint_upper_violation <= 0.0
                    )
                    constraint_dynamic_pass = (
                        constraint_dynamic_lower_pass
                        and constraint_dynamic_upper_pass
                    )
                    constraint_motion_smoothness_pass = (
                        float(vbench["motion_smoothness"])
                        >= constraint_motion_smoothness_floor
                    )
                    constraint_temporal_flickering_pass = (
                        float(vbench["temporal_flickering"])
                        >= constraint_temporal_flickering_floor
                    )
                    constraint_imaging_quality_pass = (
                        float(vbench["imaging_quality"])
                        >= constraint_imaging_quality_floor
                    )
                    constraint_pass = (
                        constraint_dynamic_pass
                        and constraint_motion_smoothness_pass
                        and constraint_temporal_flickering_pass
                        and constraint_imaging_quality_pass
                    )
                    if (
                        constraint_mode == "hard_penalty"
                        and not constraint_dynamic_pass
                    ):
                        score_value = (
                            constraint_penalty_base - constraint_violation
                        )
                    else:
                        score_value = primary_score
                    diagnostic.update(vbench)
                    diagnostic.update({
                        "vbench_temporal_reward": float(temporal_quality),
                        "vbench_visual_reward": float(visual_quality),
                        "vbench_consistency_reward": float(consistency_quality),
                        "vbench_dynamic_reward": float(dynamic_soft_reward),
                        "vbench_dynamic_gate": 1.0,
                        "physforce_vlm_quality_reward": float(physforce_vlm_score),
                        "physforce_vlm_artifact_free": float(
                            physforce_vlm_components["artifact_free"]
                        ),
                        "physforce_vlm_temporal_coherence": float(
                            physforce_vlm_components["temporal_coherence"]
                        ),
                        "physforce_vlm_object_integrity": float(
                            physforce_vlm_components["object_integrity"]
                        ),
                        "physforce_vlm_scene_quality": float(
                            physforce_vlm_components["scene_quality"]
                        ),
                        "physforce_vlm_endpoint_index": float(
                            physforce_vlm_meta["endpoint_index"]
                        ),
                        "physforce_vlm_failover_count": float(
                            physforce_vlm_meta["failover_count"]
                        ),
                        "physforce_vlm_latency_ms": float(
                            physforce_vlm_meta["latency_ms"]
                        ),
                        "physforce_vlm_available": float(physforce_vlm_weight > 0),
                        "combined_reward_without_dynamic": float(
                            score_without_dynamic
                        ),
                        "combined_reward_before_dynamic_gate": float(
                            score_without_dynamic
                        ),
                        "combined_reward_after_dynamic_gate": float(
                            score_before_quality_gate
                        ),
                        "combined_reward_before_quality_gate": float(
                            score_before_quality_gate
                        ),
                        "vbench_quality_gate": float(quality_gate),
                        "vbench_only": float(vbench_only),
                        "quality_gate_enabled": float(apply_quality_gate),
                        "primary_reward_before_constraint": primary_score,
                        "constraint_enabled": float(constraint_enabled),
                        "constraint_value": float(constraint_value),
                        "constraint_value_raw": float(constraint_value_raw),
                        "constraint_metric_center": float(
                            constraint_metric_center
                        ),
                        "constraint_threshold": float(constraint_threshold),
                        "constraint_upper_threshold": float(
                            constraint_upper_threshold
                        ),
                        "constraint_scale": float(constraint_scale),
                        "constraint_violation": float(constraint_violation),
                        "constraint_lower_violation": float(
                            constraint_lower_violation
                        ),
                        "constraint_upper_violation": float(
                            constraint_upper_violation
                        ),
                        "constraint_mode_eligibility_filter": float(
                            constraint_mode == "eligibility_filter"
                        ),
                        "constraint_dynamic_pass": float(
                            constraint_dynamic_pass
                        ),
                        "constraint_dynamic_lower_pass": float(
                            constraint_dynamic_lower_pass
                        ),
                        "constraint_dynamic_upper_pass": float(
                            constraint_dynamic_upper_pass
                        ),
                        "constraint_motion_smoothness_floor": float(
                            constraint_motion_smoothness_floor
                        ),
                        "constraint_motion_smoothness_pass": float(
                            constraint_motion_smoothness_pass
                        ),
                        "constraint_temporal_flickering_floor": float(
                            constraint_temporal_flickering_floor
                        ),
                        "constraint_temporal_flickering_pass": float(
                            constraint_temporal_flickering_pass
                        ),
                        "constraint_imaging_quality_floor": float(
                            constraint_imaging_quality_floor
                        ),
                        "constraint_imaging_quality_pass": float(
                            constraint_imaging_quality_pass
                        ),
                        "constraint_pass": float(constraint_pass),
                        "constraint_penalty_base": float(constraint_penalty_base),
                        "combined_reward": float(score_value),
                    })
                    diagnostic.update({
                        f"{key}_gate": value
                        for key, value in gate_components.items()
                    })
                    surprise_value = 1.0 - diagnostic["predictor_similarity"]
                    surprises.append(surprise_value)
                    scores.append(score_value)
                    diagnostics.append(diagnostic)
            body = pickle.dumps(
                {
                    "scores": scores,
                    "surprises": surprises,
                    "diagnostics": diagnostics,
                    "reward_protocol": REWARD_PROTOCOL,
                    "vjepa_visualization_paths": visualization_paths,
                },
                protocol=pickle.HIGHEST_PROTOCOL,
            )
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except Exception as exc:
            body = repr(exc).encode("utf-8")
            self.send_response(500)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)


def _prepare_attribution(attribution, device):
    attribution = torch.as_tensor(attribution, device=device, dtype=torch.float32)
    if attribution.ndim != 3:
        raise ValueError(
            f"Expected attribution map [T,H,W], got {tuple(attribution.shape)}"
        )
    return torch.nan_to_num(
        attribution, nan=0.0, posinf=0.0, neginf=0.0
    ).clamp_min(0.0)


@lru_cache(maxsize=16)
def _vjepa_token_centers(preprocessor, frame_size, token_size):
    height, width = frame_size
    resize, crop = preprocessor.eval_transform.transforms[:2]
    coordinates = np.zeros((height, width, 3), dtype=np.float32)
    coordinates[..., 0] = (np.arange(width, dtype=np.float32) + 0.5) * (2 / width) - 1
    coordinates[..., 1] = ((np.arange(height, dtype=np.float32) + 0.5) * (2 / height) - 1)[:, None]
    cropped = crop(resize([coordinates]))[0]
    field = torch.from_numpy(cropped[..., :2].copy()).permute(2, 0, 1)
    return F.interpolate(
        field.unsqueeze(0), size=token_size, mode="bilinear", align_corners=False
    )[0].permute(1, 2, 0).contiguous()


def _align_attribution_to_tokens(attribution, preprocessor, frame_size, output_size):
    frames, grid_height, grid_width = output_size
    centers = _vjepa_token_centers(preprocessor, frame_size, (grid_height, grid_width)).to(attribution)
    spatial = centers.unsqueeze(0).expand(frames, -1, -1, -1)
    time = (torch.arange(frames, device=attribution.device, dtype=attribution.dtype) + 0.5) * (2 / frames) - 1
    time = time[:, None, None, None].expand(-1, grid_height, grid_width, -1)
    grid = torch.cat((spatial, time), dim=-1).unsqueeze(0)
    return F.grid_sample(
        attribution[None, None], grid,
        mode="bilinear", padding_mode="border", align_corners=False,
    )[0, 0]


def _preprocess_video(video, dtype):
    if video.ndim != 5 or video.size(1) != 3:
        raise ValueError(f"Expected video [B,3,T,H,W], got {tuple(video.shape)}")
    processed = []
    for sample in video.detach().float().cpu():
        frames = (
            ((sample.permute(1, 2, 3, 0) + 1.0) * 127.5)
            .clamp(0.0, 255.0).round().byte().numpy()
        )
        views = VJEPA_PREPROCESSOR(frames)
        if not isinstance(views, (list, tuple)) or len(views) != 1:
            raise RuntimeError("Official V-JEPA preprocessor did not return one view")
        processed.append(views[0])
    return torch.stack(processed).to(device="cuda", dtype=dtype, non_blocking=True)


def _generate_causal_masks(batch_size, grid_depth, device):
    if ARGS.context_frames % ENCODER.tubelet_size:
        raise ValueError("context_frames must be divisible by the V-JEPA tubelet size")
    context_depth = ARGS.context_frames // ENCODER.tubelet_size
    if not 0 < context_depth < grid_depth:
        raise ValueError(
            f"Invalid context depth {context_depth} for grid depth {grid_depth}"
        )
    tokens_per_frame = GRID_HEIGHT * GRID_WIDTH
    context_tokens = context_depth * tokens_per_frame
    total_tokens = grid_depth * tokens_per_frame
    masks_enc = torch.arange(context_tokens, device=device).unsqueeze(0)
    masks_pred = torch.arange(context_tokens, total_tokens, device=device).unsqueeze(0)
    return (
        masks_enc.repeat(batch_size, 1),
        masks_pred.repeat(batch_size, 1),
    )


def _as_feature_tensor(features, name):
    if isinstance(features, (tuple, list)):
        if len(features) == 1:
            features = features[0]
        elif all(torch.is_tensor(item) for item in features):
            prefix = features[0].shape[:-1]
            if not all(item.shape[:-1] == prefix for item in features):
                raise ValueError(f"{name} returned incompatible feature shapes")
            features = torch.cat(list(features), dim=-1)
        else:
            raise TypeError(f"{name} returned unsupported nested features")
    if not torch.is_tensor(features) or features.ndim != 3:
        raise ValueError(
            f"{name} must be [B,N,D], got {type(features)!r} "
            f"{getattr(features, 'shape', None)}"
        )
    return features


def _normalize_features(features, name):
    features = _as_feature_tensor(features, name)
    if not USE_HIERARCHICAL_FEATURES:
        return F.layer_norm(features, (features.size(-1),))

    embed_dim = int(ENCODER.embed_dim)
    expected_dim = embed_dim * DISTILLATION_LEVELS
    if features.size(-1) != expected_dim:
        raise ValueError(
            f"{name} has dim {features.size(-1)}, expected "
            f"{DISTILLATION_LEVELS} x {embed_dim} = {expected_dim}"
        )
    levels = features.split(embed_dim, dim=-1)
    return torch.cat(
        [F.layer_norm(level, (embed_dim,)) for level in levels], dim=-1
    )


def _fit_feature_projector(*feature_groups):
    features = torch.cat(
        [group.reshape(-1, group.shape[-1]).float() for group in feature_groups],
        dim=0,
    )
    center = features.mean(dim=0, keepdim=True)
    centered = features - center
    components = min(3, centered.shape[0], centered.shape[1])
    if components < 1:
        raise ValueError("cannot visualize an empty V-JEPA feature tensor")
    _, _, basis = torch.pca_lowrank(
        centered, q=components, center=False, niter=2
    )
    if components < 3:
        basis = F.pad(basis, (0, 3 - components))
    projected = centered @ basis
    lo = torch.quantile(projected, 0.02, dim=0)
    hi = torch.quantile(projected, 0.98, dim=0)
    return center, basis, lo, hi


def _project_feature_rgb(features, projector):
    center, basis, lo, hi = projector
    projected = (features.float() - center) @ basis
    return ((projected - lo) / (hi - lo).clamp_min(1e-6)).clamp(0, 1)


def _scatter_token_rgb(token_rgb, mask, grid_depth, grid_height, grid_width):
    full = torch.zeros(
        (grid_depth * grid_height * grid_width, 3),
        device=token_rgb.device,
        dtype=token_rgb.dtype,
    )
    full[mask[0].long()] = token_rgb[0]
    return full.reshape(grid_depth, grid_height, grid_width, 3)


def _feature_panel(feature_rgb):
    array = (
        feature_rgb.detach().float().clamp(0, 1)
        .mul(255).round().byte().cpu().numpy()
    )
    resampling = getattr(Image, "Resampling", Image).NEAREST
    return Image.fromarray(array, mode="RGB").resize(
        (INPUT_WIDTH, INPUT_HEIGHT), resample=resampling
    )


def _render_feature_comparison(
    context_features,
    target_features,
    prediction_features,
    masks_enc,
    masks_pred,
    projector,
    chunk_id,
    grid_depth,
    grid_height,
    grid_width,
    tubelet,
):
    context_grid = _scatter_token_rgb(
        _project_feature_rgb(context_features, projector),
        masks_enc,
        grid_depth,
        grid_height,
        grid_width,
    )
    target_grid = _scatter_token_rgb(
        _project_feature_rgb(target_features, projector),
        masks_pred,
        grid_depth,
        grid_height,
        grid_width,
    )
    prediction_grid = _scatter_token_rgb(
        _project_feature_rgb(prediction_features, projector),
        masks_pred,
        grid_depth,
        grid_height,
        grid_width,
    )
    context_depth = ARGS.context_frames // tubelet
    header_h = label_h = 32
    canvas_h = header_h + 2 * (label_h + INPUT_HEIGHT)
    frames = []
    for depth in range(grid_depth):
        is_context = depth < context_depth
        if is_context:
            top = _feature_panel(context_grid[depth])
            bottom = Image.new("RGB", (INPUT_WIDTH, INPUT_HEIGHT), (0, 0, 0))
            top_label = "CONTEXT ENCODER"
            bottom_label = "PREDICTOR: N/A (context)"
        else:
            top = _feature_panel(target_grid[depth])
            bottom = _feature_panel(prediction_grid[depth])
            top_label = "TARGET ENCODER (future)"
            bottom_label = "PREDICTOR (future)"

        local_start = depth * tubelet
        global_start = chunk_id * ARGS.stride + local_start
        global_end = global_start + tubelet - 1
        canvas = Image.new("RGB", (INPUT_WIDTH, canvas_h), (18, 18, 18))
        draw = ImageDraw.Draw(canvas)
        draw.text(
            (8, 9),
            f"window={chunk_id:02d}  raw_frames={global_start:02d}-{global_end:02d}",
            fill=(255, 255, 255),
        )
        draw.text((8, header_h + 9), top_label, fill=(255, 255, 255))
        top_y = header_h + label_h
        canvas.paste(top, (0, top_y))
        bottom_label_y = top_y + INPUT_HEIGHT
        draw.text((8, bottom_label_y + 9), bottom_label, fill=(255, 255, 255))
        canvas.paste(bottom, (0, bottom_label_y + label_h))
        frames.append(np.asarray(canvas).copy())
    return frames


def _save_feature_visualization(frames, save_path, fps):
    if not frames:
        raise ValueError("V-JEPA visualization requested but no frames were produced")
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(str(save_path), fps=int(fps), quality=8)
    try:
        for frame in frames:
            writer.append_data(frame)
    finally:
        writer.close()


def compute_region_weighted_similarity(
    video,
    ground_truth_video,
    attribution,
    attribution_threshold,
    weight_power,
    motion_threshold,
    motion_scale,
    self_predictor_weight,
    gt_encoder_weight,
    visualization_path=None,
    visualization_fps=4,
):
    model_dtype = next(ENCODER.parameters()).dtype
    frames = _preprocess_video(video, model_dtype)
    use_gt_encoder = float(gt_encoder_weight) > 0
    gt_frames = None
    if use_gt_encoder:
        gt_frames = _preprocess_video(ground_truth_video, model_dtype)
    total_frames = int(frames.shape[2])
    if total_frames < ARGS.window_size:
        raise ValueError(
            f"video has {total_frames} frames, window requires {ARGS.window_size}"
        )
    if use_gt_encoder and int(gt_frames.shape[2]) != total_frames:
        raise ValueError(
            "generated/GT frame-count mismatch: "
            f"generated={total_frames}, gt={int(gt_frames.shape[2])}"
        )

    tubelet = ENCODER.tubelet_size
    grid_depth = ARGS.window_size // tubelet
    attr = None
    if attribution is not None:
        attr = _align_attribution_to_tokens(
            _prepare_attribution(attribution, frames.device),
            VJEPA_PREPROCESSOR,
            tuple(video.shape[-2:]),
            (total_frames, GRID_HEIGHT, GRID_WIDTH),
        )

    pieces = frames.unfold(2, ARGS.window_size, ARGS.stride)
    pieces = pieces.permute(0, 2, -1, 1, 3, 4).contiguous()
    pieces = pieces.flatten(0, 1)
    pieces = rearrange(pieces, "b t c h w -> b c t h w")
    gt_pieces = None
    if use_gt_encoder:
        gt_pieces = gt_frames.unfold(2, ARGS.window_size, ARGS.stride)
        gt_pieces = gt_pieces.permute(0, 2, -1, 1, 3, 4).contiguous()
        gt_pieces = gt_pieces.flatten(0, 1)
        gt_pieces = rearrange(
            gt_pieces, "b t c h w -> b c t h w"
        )
        if len(gt_pieces) != len(pieces):
            raise RuntimeError(
                "generated/GT window mismatch: "
                f"{len(pieces)} vs {len(gt_pieces)}"
            )
    feature_metrics = []
    token_weights = []
    feature_frames = [] if visualization_path is not None else None
    feature_projector = None
    for chunk_start in range(0, len(pieces), ARGS.window_batch_size):
        chunk = pieces[chunk_start:chunk_start + ARGS.window_batch_size]
        gt_chunk = None
        if use_gt_encoder:
            gt_chunk = gt_pieces[
                chunk_start:chunk_start + ARGS.window_batch_size
            ]
        chunk_batch = int(chunk.shape[0])
        masks_enc, masks_pred = _generate_causal_masks(
            batch_size=chunk_batch,
            grid_depth=grid_depth,
            device=frames.device,
        )
        if USE_HIERARCHICAL_FEATURES:
            target_full = TARGET_ENCODER(chunk, training=True)
        else:
            target_full = TARGET_ENCODER(chunk)
        target_full = _normalize_features(target_full, "target encoder")
        target = apply_masks(
            target_full, [masks_pred], concat=False
        )[0]
        gt_target_full = gt_target = None
        if use_gt_encoder:
            if USE_HIERARCHICAL_FEATURES:
                gt_target_full = TARGET_ENCODER(gt_chunk, training=True)
            else:
                gt_target_full = TARGET_ENCODER(gt_chunk)
            gt_target_full = _normalize_features(
                gt_target_full, "GT target encoder"
            )
            gt_target = apply_masks(
                gt_target_full, [masks_pred], concat=False
            )[0]
        if USE_HIERARCHICAL_FEATURES:
            context = ENCODER(chunk, masks_enc, training=True)
        else:
            context = ENCODER(chunk, masks_enc)
        context = _as_feature_tensor(context, "context encoder")
        predictor_output = PREDICTOR(
            context,
            masks_enc,
            masks_pred,
            H_patches=GRID_HEIGHT,
            W_patches=GRID_WIDTH,
        )
        if isinstance(predictor_output, tuple):
            prediction, prediction_context = predictor_output
        else:
            prediction, prediction_context = predictor_output, None
        prediction = _normalize_features(prediction, "predictor")
        context_prediction_space = _normalize_features(
            prediction_context if prediction_context is not None else context,
            "predictor context" if prediction_context is not None else "context encoder",
        )
        predictor_cosine = F.cosine_similarity(prediction, target, dim=-1)
        predictor_l1 = (
            prediction.float() - target.float()
        ).abs().mean(dim=-1)

        tokens_per_frame = GRID_HEIGHT * GRID_WIDTH
        context_depth = ARGS.context_frames // tubelet
        future_depth = grid_depth - context_depth
        last_context = context_prediction_space[:, -tokens_per_frame:, :]
        static_prediction = last_context.repeat(1, future_depth, 1)
        if static_prediction.shape != target.shape:
            raise RuntimeError(
                "persistence baseline shape mismatch: "
                f"static={tuple(static_prediction.shape)}, target={tuple(target.shape)}"
            )
        static_cosine = F.cosine_similarity(static_prediction, target, dim=-1)
        if use_gt_encoder:
            gt_l1 = (target.float() - gt_target.float()).abs().mean(dim=-1)
        else:
            gt_l1 = torch.zeros_like(predictor_l1)
        prediction_error = 1.0 - predictor_cosine.float()
        static_error = 1.0 - static_cosine.float()
        prediction_gain_raw = (
            (static_error - prediction_error) / static_error.clamp_min(1e-4)
        ).clamp(-1.0, 1.0)
        motion_strength = (
            (static_error - float(motion_threshold)) / float(motion_scale)
        ).clamp(0.0, 1.0)
        if feature_frames is not None:
            context_visual = context_prediction_space
            if feature_projector is None:
                feature_projector = _fit_feature_projector(
                    context_visual, target, prediction
                )
            for batch_id in range(chunk_batch):
                feature_frames.extend(
                    _render_feature_comparison(
                        context_features=context_visual[batch_id:batch_id + 1],
                        target_features=target[batch_id:batch_id + 1],
                        prediction_features=prediction[batch_id:batch_id + 1],
                        masks_enc=masks_enc[batch_id:batch_id + 1],
                        masks_pred=masks_pred[batch_id:batch_id + 1],
                        projector=feature_projector,
                        chunk_id=chunk_start + batch_id,
                        grid_depth=grid_depth,
                        grid_height=GRID_HEIGHT,
                        grid_width=GRID_WIDTH,
                        tubelet=tubelet,
                    )
                )
        if attr is None:
            region_weights = torch.ones_like(static_error)
        else:
            window_attr = torch.stack(
                [
                    attr[
                        (chunk_start + batch_id) * ARGS.stride:
                        (chunk_start + batch_id) * ARGS.stride + ARGS.window_size
                    ]
                    for batch_id in range(chunk_batch)
                ],
                dim=0,
            )
            token_attr = window_attr.reshape(
                chunk_batch, grid_depth, tubelet, GRID_HEIGHT, GRID_WIDTH
            ).mean(dim=2).reshape(chunk_batch, -1)
            selected_attr = torch.gather(token_attr, 1, masks_pred)
            if attribution_threshold is None:
                region_weights = selected_attr.pow(weight_power)
            else:
                region_weights = (
                    selected_attr > attribution_threshold
                ).to(selected_attr.dtype)

        if predictor_l1.shape != region_weights.shape:
            raise RuntimeError(
                "attribution/token L1 shape mismatch: "
                f"l1={tuple(predictor_l1.shape)}, "
                f"weights={tuple(region_weights.shape)}"
            )
        feature_metrics.append(torch.stack((
            predictor_l1, gt_l1, predictor_cosine.float(), static_cosine.float(),
            prediction_gain_raw, motion_strength,
        ), dim=-1).flatten(0, 1))
        token_weights.append(region_weights.flatten())

    if feature_frames is not None:
        _save_feature_visualization(
            feature_frames, visualization_path, visualization_fps
        )
    metrics = torch.cat(feature_metrics)
    weights = torch.cat(token_weights)
    region_fraction = (weights > 0).float().mean()
    weight_sum = weights.sum()
    empty_region = attr is not None and weight_sum.item() <= 1e-6
    if empty_region:
        weights = torch.ones_like(weights)
        weight_sum = weights.sum()
    means = (metrics * weights[:, None]).sum(dim=0) / weight_sum
    l1_error, gt_l1_error, predictor_similarity, static_similarity, gain, motion = means
    self_score = -l1_error
    gt_score = -gt_l1_error
    reward_weight_sum = float(self_predictor_weight + gt_encoder_weight)
    score = (
        float(self_predictor_weight) * self_score
        + float(gt_encoder_weight) * gt_score
    ) / reward_weight_sum
    selected = weights > 0
    static_error_values = 1.0 - metrics[selected, 3]
    dynamic_fraction = (metrics[selected, 5] > 0).float().mean()
    diagnostics = {
        "predictor_similarity": float(predictor_similarity),
        "static_similarity": float(static_similarity),
        "prediction_gain": float(gain),
        "prediction_gain_raw": float(gain),
        "predictable_innovation": float(predictor_similarity),
        "self_predictor_reward": float(self_score),
        "gt_encoder_negative_l1_reward": float(gt_score),
        "combined_reward": float(score),
        "motion_strength_mean": float(motion),
        "dynamic_token_fraction": float(dynamic_fraction),
        "region_token_fraction": float(region_fraction),
        "region_fallback_to_global": float(empty_region),
        "static_error_mean": float(static_error_values.mean()),
        "static_error_p50": float(torch.quantile(static_error_values, 0.50)),
        "static_error_p90": float(torch.quantile(static_error_values, 0.90)),
        "region_l1_error": float(l1_error),
        "region_negative_l1_reward": float(self_score),
        "region_reward_uses_negative_l1": 1.0,
    }
    return score, diagnostics


if __name__ == "__main__":
    ARGS = parse_args()
    if ARGS.physforce_vlm_frames < 1:
        raise ValueError("physforce-vlm-frames must be >= 1")
    if ARGS.physforce_vlm_timeout <= 0:
        raise ValueError("physforce-vlm-timeout must be positive")
    if ARGS.physforce_vlm_max_side < 32:
        raise ValueError("physforce-vlm-max-side must be >= 32")
    PHYSFORCE_VLM_ENDPOINTS = load_physforce_vlm_endpoints(
        ARGS.physforce_vlm_endpoints_file
    )
    PHYSFORCE_VLM_NEXT_ENDPOINT = (
        ARGS.port % len(PHYSFORCE_VLM_ENDPOINTS) if PHYSFORCE_VLM_ENDPOINTS else 0
    )
    vjepa_root = Path(ARGS.vjepa_root)
    if not (vjepa_root / "hubconf.py").exists():
        raise FileNotFoundError(
            f"Invalid V-JEPA repository: {vjepa_root}"
        )
    sys.path.insert(0, str(vjepa_root))
    from src.masks.utils import apply_masks

    if ARGS.input_height <= 0 or ARGS.input_width <= 0:
        raise ValueError("input height and width must be positive")
    if ARGS.window_batch_size < 1:
        raise ValueError("window batch size must be >= 1")

    (
        ENCODER,
        TARGET_ENCODER,
        PREDICTOR,
        MODEL_IMAGE_SIZE,
        USE_HIERARCHICAL_FEATURES,
        DISTILLATION_LEVELS,
    ) = load_models(ARGS.model)
    if ARGS.input_height != MODEL_IMAGE_SIZE or ARGS.input_width != MODEL_IMAGE_SIZE:
        raise ValueError(
            "V-JEPA2.1 native preprocessing requires square model input "
            f"{MODEL_IMAGE_SIZE}x{MODEL_IMAGE_SIZE}, got "
            f"{ARGS.input_width}x{ARGS.input_height}"
        )
    VJEPA_PREPROCESSOR = torch.hub.load(
        str(vjepa_root), "vjepa2_preprocessor", source="local",
        trust_repo=True, pretrained=False, crop_size=MODEL_IMAGE_SIZE,
    )
    VBENCH_MODELS = load_vbench_models()
    patch_size = int(ENCODER.patch_size)
    if ARGS.input_height % patch_size or ARGS.input_width % patch_size:
        raise ValueError(
            f"V-JEPA input {ARGS.input_width}x{ARGS.input_height} must be "
            f"divisible by patch size {patch_size}"
        )
    INPUT_HEIGHT = int(ARGS.input_height)
    INPUT_WIDTH = int(ARGS.input_width)
    GRID_HEIGHT = INPUT_HEIGHT // patch_size
    GRID_WIDTH = INPUT_WIDTH // patch_size
    print(
        f"WMReward ready: model={ARGS.model}, "
        f"input={INPUT_WIDTH}x{INPUT_HEIGHT}, "
        f"patch_grid={GRID_WIDTH}x{GRID_HEIGHT}, "
        f"pretrained_image={MODEL_IMAGE_SIZE}, "
        f"window={ARGS.window_size}, context={ARGS.context_frames}, "
        f"stride={ARGS.stride}, window_batch={ARGS.window_batch_size}, "
        f"protocol={REWARD_PROTOCOL}, "
        f"distillation_levels={DISTILLATION_LEVELS}, "
        f"checkpoint={ARGS.checkpoint}, vjepa_root={ARGS.vjepa_root}, "
        f"vbench_root={ARGS.vbench_root}, "
        f"physforce_vlm_endpoints={len(PHYSFORCE_VLM_ENDPOINTS)}, "
        f"physforce_vlm_frames={ARGS.physforce_vlm_frames}, "
        f"port={ARGS.port}",
        flush=True,
    )
    HTTPServer((ARGS.host, ARGS.port), Handler).serve_forever()
