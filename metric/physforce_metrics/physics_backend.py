from __future__ import annotations

from functools import lru_cache
import importlib.util
import math
from pathlib import Path


GT80_FRAMES = 81
GT80_FPS = 24.0
PHYSICS_KEYS = (
    "spatial_iou",
    "spatiotemporal_iou",
    "weighted_spatial_iou",
    "mse",
    "physics_pair_score",
)


@lru_cache(maxsize=1)
def _official():
    source = (
        Path(__file__).resolve().parents[1]
        / "third_party/physics-IQ-benchmark/physiq/calculate_and_write_metrics_to_csv.py"
    )
    spec = importlib.util.spec_from_file_location("_physforce_official_physics_iq", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load vendored Physics-IQ metrics: {source}")
    module = importlib.util.module_from_spec(spec)
    import sys
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _read_video(path: Path, limit: int | None = None):
    import cv2

    capture = cv2.VideoCapture(str(path))
    frames = []
    try:
        if not capture.isOpened():
            raise RuntimeError(f"Cannot open video: {path}")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        while limit is None or len(frames) < limit:
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            frames.append(frame)
    finally:
        capture.release()
    if len(frames) < 2:
        raise ValueError(f"Video has fewer than two frames: {path}")
    return frames, fps


def _validate_timeline(gt_path, gen_path, gt_count, gen_count, gt_fps, gen_fps, expected_frames, expected_fps):
    if expected_frames is None:
        if gen_count != gt_count:
            raise ValueError(f"Decoded frame counts differ: generated={gen_count} ({gen_path}), GT={gt_count} ({gt_path})")
    else:
        if gen_count != expected_frames:
            actual = f"at least {gen_count}" if gen_count > expected_frames else str(gen_count)
            raise ValueError(f"Expected {expected_frames} generated frames, got {actual}: {gen_path}")
        if gt_count < expected_frames:
            raise ValueError(f"Expected at least {expected_frames} GT frames, got {gt_count}: {gt_path}")
    fps = gt_fps if expected_fps is None else expected_fps
    if (
        not math.isfinite(fps)
        or fps <= 0
        or not math.isclose(gt_fps, fps, rel_tol=0.0, abs_tol=1e-3)
        or not math.isclose(gen_fps, fps, rel_tol=0.0, abs_tol=1e-3)
    ):
        raise ValueError(
            f"Expected matching positive FPS ({fps:g}): "
            f"generated={gen_fps:g} ({gen_path}), GT={gt_fps:g} ({gt_path})"
        )


def _motion_masks(frames, threshold: int):
    import cv2
    import numpy as np

    first = cv2.GaussianBlur(cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY), (5, 5), 0)
    average = first.astype("float")
    masks = [np.zeros_like(first, dtype=np.uint8)]
    kernel = np.ones((5, 5), np.uint8)
    for frame in frames[1:]:
        gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        cv2.accumulateWeighted(gray, average, 0.3)
        difference = cv2.absdiff(gray, cv2.convertScaleAbs(average))
        _, mask = cv2.threshold(difference, threshold, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        masks.append(mask)
    return np.stack(masks)


def paired_physics_metrics(
    gt_path: Path,
    gen_path: Path,
    threshold: int = 10,
    *,
    expected_frames: int | None = None,
    expected_fps: float | None = None,
) -> dict[str, float]:
    import cv2
    import numpy as np

    gt, gt_fps = _read_video(gt_path, limit=expected_frames)
    gen, gen_fps = _read_video(gen_path, limit=None if expected_frames is None else expected_frames + 1)
    _validate_timeline(
        gt_path, gen_path, len(gt), len(gen), gt_fps, gen_fps, expected_frames, expected_fps
    )
    official = _official()
    height, width = gt[0].shape[:2]
    size = (width // 4, height // 4)
    if min(size) < 1:
        raise ValueError(f"GT dimensions are too small for quarter-size evaluation: {width}x{height}")

    def resize_rgb(frames):
        return np.stack([
            cv2.resize(frame, size, interpolation=cv2.INTER_LINEAR)
            for frame in frames
        ]).astype(np.float32) / 255.0

    def resize_masks(masks):
        return np.stack([
            cv2.resize(mask, size, interpolation=cv2.INTER_LINEAR) > 127
            for mask in masks
        ])

    gt_rgb, gen_rgb = resize_rgb(gt), resize_rgb(gen)
    gt_mask = resize_masks(_motion_masks(gt, threshold))
    gen_mask = resize_masks(_motion_masks(gen, threshold))
    st_iou = float(np.mean(official.spatiotemporal_iou_per_frame(gt_mask, gen_mask)))
    gt_spatial, gen_spatial = (
        official.spatial_binary_masks(gt_mask), official.spatial_binary_masks(gen_mask)
    )
    spatial_iou = float(official.spatiotemporal_iou_per_frame(
        gt_spatial[None], gen_spatial[None]
    )[0])
    weighted_iou = float(official.compute_weighted_spatial_iou(
        official.weighted_spatial_mask(gt_mask), official.weighted_spatial_mask(gen_mask)
    ))
    mse = float(np.mean(official.mse_per_frame(gt_rgb, gen_rgb)))
    return {
        "spatial_iou": spatial_iou,
        "spatiotemporal_iou": st_iou,
        "weighted_spatial_iou": weighted_iou,
        "mse": mse,
        "physics_pair_score": float((spatial_iou + st_iou + weighted_iou) / 3.0 - mse),
    }


def read_alignment_metadata(
    gt_path: Path,
    gen_path: Path,
    *,
    expected_frames: int | None = None,
    expected_fps: float | None = None,
) -> dict:
    import cv2

    output = {}
    for role, path in (("gt", gt_path), ("gen", gen_path)):
        capture = cv2.VideoCapture(str(path))
        try:
            if not capture.isOpened():
                raise RuntimeError(f"Cannot open video: {path}")
            output[role] = {
                "path": str(Path(path).expanduser().resolve()),
                "frames": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
                "fps": float(capture.get(cv2.CAP_PROP_FPS)),
                "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            }
        finally:
            capture.release()
    gt, gen = output["gt"], output["gen"]
    _validate_timeline(
        gt_path, gen_path, gt["frames"], gen["frames"], gt["fps"], gen["fps"],
        expected_frames, expected_fps,
    )
    output["alignment"] = "matching frame indices at the same FPS"
    output["evaluation_frames"] = expected_frames if expected_frames is not None else gen["frames"]
    output["evaluation_size_wh"] = [output["gt"]["width"] // 4, output["gt"]["height"] // 4]
    return output
