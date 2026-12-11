from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np


EPS = 1e-8


def _read_video(path: Path, max_side: int = 0) -> tuple[list[np.ndarray], float]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if max_side > 0 and max(frame.shape[:2]) > max_side:
                scale = max_side / max(frame.shape[:2])
                frame = cv2.resize(
                    frame,
                    (round(frame.shape[1] * scale), round(frame.shape[0] * scale)),
                    interpolation=cv2.INTER_AREA,
                )
            frames.append(frame)
    finally:
        cap.release()
    if len(frames) < 2:
        raise ValueError(f"At least two frames are required: {path}")
    return frames, fps


def _resolve(path: str | Path, base_dir: Path) -> Path:
    path = Path(path).expanduser()
    return path.resolve() if path.is_absolute() else (base_dir / path).resolve()


def _load_mask_source(path: Path, shape: tuple[int, int]) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        array = np.load(path)
    elif suffix == ".npz":
        data = np.load(path)
        candidates = ["mask", "G", "gaussian", "control", "rgba"]
        key = next((name for name in candidates if name in data), data.files[0])
        array = data[key]
    elif suffix in {".mp4", ".avi", ".mov", ".mkv"}:
        video, _ = _read_video(path)
        array = np.stack([cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) for frame in video])
    else:
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise RuntimeError(f"Cannot read ROI mask: {path}")
        array = image[None]

    array = np.asarray(array)
    if array.ndim == 2:
        array = array[None]
    elif array.ndim == 4:
        if array.shape[1] <= 8 and array.shape[-1] > 8:
            array = array[:, 0]
        else:
            array = array[..., 0]
    elif array.ndim == 3 and array.shape[0] <= 8 and array.shape[-1] > 8:
        array = array[0][None]
    if array.ndim != 3:
        raise ValueError(f"Unsupported ROI mask shape {array.shape}: {path}")

    output = []
    for mask in array:
        mask = mask.astype(np.float32)
        if mask.max(initial=0.0) > 1.0:
            mask /= 255.0
        if mask.shape != shape:
            mask = cv2.resize(mask, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
        output.append(np.clip(mask, 0.0, 1.0))
    return np.stack(output)


def build_roi(
    record: dict[str, Any],
    frame_shape: tuple[int, int],
    base_dir: Path,
    dilation: int,
) -> np.ndarray:
    height, width = frame_shape
    if record.get("roi_mask_path"):
        roi = _load_mask_source(_resolve(record["roi_mask_path"], base_dir), frame_shape)
        if len(roi) > 1 and not bool(record.get("roi_temporal", True)):
            roi = np.max(roi, axis=0, keepdims=True)
    elif record.get("bbox_xyxy") is not None:
        x0, y0, x1, y1 = [int(round(v)) for v in record["bbox_xyxy"]]
        x0, x1 = sorted((max(0, x0), min(width, x1)))
        y0, y1 = sorted((max(0, y0), min(height, y1)))
        roi = np.zeros((1, height, width), dtype=np.float32)
        roi[:, y0:y1, x0:x1] = 1.0
    elif record.get("force_point_xy") is not None:
        x, y = [int(round(v)) for v in record["force_point_xy"]]
        radius = int(record.get("roi_radius", max(8, min(height, width) // 12)))
        mask = np.zeros((height, width), dtype=np.float32)
        cv2.circle(mask, (x, y), radius, 1.0, thickness=-1, lineType=cv2.LINE_AA)
        roi = mask[None]
    else:
        roi = np.ones((1, height, width), dtype=np.float32)

    if dilation > 0 and not np.all(roi >= 1.0 - EPS):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilation + 1,) * 2)
        roi = np.stack([cv2.dilate(mask, kernel) for mask in roi])
    return np.clip(roi.astype(np.float32), 0.0, 1.0)


def _flow_farneback(previous: np.ndarray, current: np.ndarray) -> np.ndarray:
    prev_gray = cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY)
    curr_gray = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
    return cv2.calcOpticalFlowFarneback(
        prev_gray,
        curr_gray,
        None,
        pyr_scale=0.5,
        levels=4,
        winsize=21,
        iterations=5,
        poly_n=7,
        poly_sigma=1.5,
        flags=0,
    ).astype(np.float32)


def _flow_dis(previous: np.ndarray, current: np.ndarray) -> np.ndarray:
    prev_gray = cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY)
    curr_gray = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
    estimator = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    estimator.setUseSpatialPropagation(True)
    return estimator.calc(prev_gray, curr_gray, None).astype(np.float32)


def _temporal_roi(roi: np.ndarray, index: int) -> np.ndarray:
    if len(roi) == 1:
        return roi[0]
    return np.maximum(roi[min(index, len(roi) - 1)], roi[min(index + 1, len(roi) - 1)])


def _force_vector(record: dict[str, Any]) -> np.ndarray:
    if record.get("force_vector") is not None:
        vector = np.asarray(record["force_vector"], dtype=np.float64)
    elif record.get("force_dx") is not None and record.get("force_dy") is not None:
        vector = np.asarray([record["force_dx"], record["force_dy"]], dtype=np.float64)
    elif record.get("force_angle_deg") is not None:
        theta = math.radians(float(record["force_angle_deg"]))
        convention = record.get("angle_convention", "image_ccw")
        if convention == "image_ccw":
            vector = np.asarray([math.cos(theta), -math.sin(theta)])
        elif convention == "image_cw":
            vector = np.asarray([math.cos(theta), math.sin(theta)])
        elif convention == "math_ccw":
            vector = np.asarray([math.cos(theta), -math.sin(theta)])
        else:
            raise ValueError(f"Unknown angle_convention: {convention}")
    else:
        raise ValueError("Record needs force_vector, force_dx/force_dy, or force_angle_deg")
    if vector.shape != (2,) or not np.isfinite(vector).all() or np.linalg.norm(vector) < EPS:
        raise ValueError(f"Invalid force vector: {vector}")
    return vector / np.linalg.norm(vector)


def _with_control_metadata(record: dict[str, Any], base_dir: Path) -> dict[str, Any]:
    if not record.get("control_npz"):
        return record
    effective = dict(record)
    control_path = _resolve(effective["control_npz"], base_dir)
    data = np.load(control_path, allow_pickle=False)
    if not any(key in effective for key in ("force_vector", "force_dx", "force_angle_deg")):
        if "direction_xy" not in data:
            raise KeyError(f"direction_xy is missing from {control_path}")
        effective["force_vector"] = np.asarray(data["direction_xy"], dtype=float).tolist()
    if effective.get("force_magnitude") is None and "rgba" in data:
        channel_order = [str(value) for value in np.asarray(data.get("channel_order", [])).tolist()]
        if "S" in channel_order:
            strength = np.asarray(data["rgba"])[..., channel_order.index("S")]
            effective["force_magnitude"] = float(np.max(np.abs(strength)))
    spatial_type = str(np.asarray(data.get("spatial_type", "local")).item())
    effective.setdefault("force_type", "wind" if spatial_type == "global" else "point")
    if spatial_type != "global" and effective.get("force_point_xy") is None and "origin_xy" in data:
        effective["force_point_xy"] = np.asarray(data["origin_xy"], dtype=float).tolist()
    has_explicit_roi = any(
        effective.get(key) is not None
        for key in ("roi_mask_path", "bbox_xyxy", "force_point_xy")
    )
    if not has_explicit_roi and spatial_type != "global":
        effective["roi_mask_path"] = str(control_path)
        effective.setdefault("roi_temporal", False)
    effective["control_npz"] = str(control_path)
    return effective


def angular_error_deg(vector: np.ndarray, target: np.ndarray) -> float:
    if np.linalg.norm(vector) < EPS:
        return float("nan")
    cosine = float(np.dot(vector, target) / (np.linalg.norm(vector) * np.linalg.norm(target)))
    return math.degrees(math.acos(float(np.clip(cosine, -1.0, 1.0))))


def evaluate_record(
    record: dict[str, Any],
    base_dir: Path,
    *,
    flow_backend: str = "farneback",
    flow_threshold: float = 0.25,
    response_threshold: float = 0.35,
    direction_window: int = 16,
    roi_dilation: int = 24,
    max_side: int = 0,
) -> dict[str, Any]:
    record = _with_control_metadata(record, base_dir)
    video_path = _resolve(record["video_path"], base_dir)
    frames, fps = _read_video(video_path, max_side=max_side)
    height, width = frames[0].shape[:2]
    roi = build_roi(record, (height, width), base_dir, dilation=roi_dilation)
    target = _force_vector(record)
    force_type = str(record.get("force_type", "point")).lower()

    start = max(0, int(record.get("start_frame", 0)))
    stop = min(len(frames) - 1, int(record.get("end_frame", len(frames) - 1)))
    if stop <= start:
        raise ValueError(f"Invalid frame window [{start}, {stop}] for {video_path}")
    direction_stop = min(stop, start + max(1, direction_window))
    estimator = _flow_dis if flow_backend == "dis" else _flow_farneback

    direction_sum = np.zeros(2, dtype=np.float64)
    direction_weight = 0.0
    frame_motion: list[float] = []

    for index in range(start, stop):
        flow = estimator(frames[index], frames[index + 1])
        mask = _temporal_roi(roi, index)

        compensate = record.get("compensate_camera_motion", "auto")
        should_compensate = (
            compensate is True
            or (compensate == "auto" and force_type not in {"wind", "global"} and np.any(mask < 0.5))
        )
        if should_compensate:
            background = mask < 0.1
            if int(background.sum()) >= 64:
                flow = flow - np.median(flow[background], axis=0)[None, None]

        magnitude = np.linalg.norm(flow, axis=-1)
        active = magnitude >= flow_threshold
        weighted_magnitude = np.maximum(magnitude - flow_threshold, 0.0)
        energy = magnitude.astype(np.float64)
        frame_motion.append(float((energy * mask).sum() / (mask.sum() + EPS)))

        if index < direction_stop:
            weights = weighted_magnitude * mask * active
            direction_sum += (flow * weights[..., None]).sum(axis=(0, 1))
            direction_weight += float(weights.sum())

    predicted = direction_sum / (direction_weight + EPS)
    error = angular_error_deg(predicted, target)
    cosine = float(np.dot(predicted, target) / (np.linalg.norm(predicted) + EPS))
    motion_score = float(np.mean(frame_motion)) if frame_motion else 0.0
    response = float(motion_score >= response_threshold)

    result: dict[str, Any] = {
        "case_id": str(record.get("case_id", video_path.stem)),
        "subset": record.get("subset"),
        "case_index": record.get("case_index"),
        "episode_name": record.get("episode_name"),
        "video_path": str(video_path),
        "control_npz": record.get("control_npz"),
        "seed": record.get("seed"),
        "force_type": force_type,
        "force_vector_xy": [float(target[0]), float(target[1])],
        "force_magnitude": record.get("force_magnitude"),
        "magnitude_group": record.get("magnitude_group", record.get("group_id")),
        "object_mass": record.get("object_mass"),
        "mass_group": record.get("mass_group"),
        "fps": fps,
        "evaluated_frame_pairs": stop - start,
        "direction_frame_pairs": direction_stop - start,
        "predicted_motion_vector_xy": [float(predicted[0]), float(predicted[1])],
        "direction_cosine": cosine,
        "direction_accuracy_30": float(np.isfinite(error) and error <= 30.0),
        "direction_accuracy_45": float(np.isfinite(error) and error <= 45.0),
        "motion_response": response,
        "roi_motion_magnitude": motion_score,
    }
    return result


def _rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    sorted_values = values[order]
    begin = 0
    while begin < len(values):
        end = begin + 1
        while end < len(values) and sorted_values[end] == sorted_values[begin]:
            end += 1
        ranks[order[begin:end]] = (begin + end - 1) / 2.0
        begin = end
    return ranks


def _spearman(x: Iterable[float], y: Iterable[float]) -> float:
    x_array = np.asarray(list(x), dtype=np.float64)
    y_array = np.asarray(list(y), dtype=np.float64)
    if len(x_array) < 2 or np.std(x_array) < EPS or np.std(y_array) < EPS:
        return float("nan")
    return float(np.corrcoef(_rankdata(x_array), _rankdata(y_array))[0, 1])


def _mean_finite(values: Iterable[Any]) -> float:
    array = np.asarray([v for v in values if v is not None], dtype=np.float64)
    array = array[np.isfinite(array)]
    return float(array.mean()) if len(array) else float("nan")


def _group_metrics(records: list[dict[str, Any]], group_key: str, x_key: str, inverse_x: bool = False):
    groups: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        group = record.get(group_key)
        if group is not None and record.get(x_key) is not None:
            groups.setdefault(str(group), []).append(record)
    correlations: list[float] = []
    monotonicities: list[float] = []
    details: list[dict[str, Any]] = []
    for name, items in sorted(groups.items()):
        items = sorted(items, key=lambda item: float(item[x_key]), reverse=inverse_x)
        x = np.asarray([float(item[x_key]) for item in items])
        if inverse_x:
            x = 1.0 / np.maximum(x, EPS)
        y = np.asarray([float(item["roi_motion_magnitude"]) for item in items])
        rho = _spearman(x, y)
        pairs = np.diff(y)
        monotonicity = float(np.mean(pairs >= 0)) if len(pairs) else float("nan")
        correlations.append(rho)
        monotonicities.append(monotonicity)
        details.append({"group": name, "count": len(items), "spearman": rho, "monotonicity": monotonicity})
    return _mean_finite(correlations), _mean_finite(monotonicities), details


def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        raise ValueError("No records to summarize")
    scalar_keys = [
        "direction_cosine",
        "direction_accuracy_30",
        "direction_accuracy_45",
        "motion_response",
        "roi_motion_magnitude",
    ]
    summary = {f"mean_{key}": _mean_finite(record.get(key) for record in records) for key in scalar_keys}
    summary["num_videos"] = len(records)
    return summary
