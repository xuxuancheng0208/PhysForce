#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import pickle
from pathlib import Path

import numpy as np

ENCODING_VERSION = "localized_force_rgba_signed_v6_exact_resize"


def raw_intervention_strength(domain: str, force: float, mass: float | None = None) -> float:
    if domain == "force_free":
        return 0.0
    if domain == "balls":
        if mass is None or float(mass) <= 0.0:
            raise ValueError("balls domain requires positive mass for F / m normalization")
        return float(force) / float(mass)
    return float(force)


def normalize_strength(value: float, min_val: float, max_val: float, eps: float = 1e-8) -> float:
    scaled = (float(value) - float(min_val)) / (float(max_val) - float(min_val) + float(eps))
    return float(min(1.0, max(0.0, scaled)))


def transform_geometry(
    point_xy: tuple[float, float],
    angle_deg: float,
    target_width: int,
    target_height: int,
    source_width: int | None = None,
    source_height: int | None = None,
    flip_y: bool = False,
) -> tuple[tuple[float, float], float, tuple[float, float]]:
    src_w = float(source_width or target_width)
    src_h = float(source_height or target_height)
    px, py = float(point_xy[0]), float(point_xy[1])
    if flip_y:
        py = src_h - py
    scale_x = float(target_width) / src_w
    scale_y = float(target_height) / src_h
    tx = px * scale_x
    ty = py * scale_y
    rad = math.radians(float(angle_deg))
    resized_rad = math.atan2(scale_y * math.sin(rad), scale_x * math.cos(rad))
    resized_deg = math.degrees(resized_rad) % 360.0
    dx = math.cos(resized_rad)
    dy = -math.sin(resized_rad)
    return (tx, ty), resized_deg, (dx, dy)


def build_rgba_array(
    *,
    spatial_type: str,
    strength: float,
    angle_deg: float,
    point_xy: tuple[float, float] = (416.0, 240.0),
    num_frames: int = 81,
    width: int = 832,
    height: int = 480,
    sigma: float = 24.0,
    support_sigma: float = 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    strength = float(min(1.0, max(0.0, strength)))
    frame = np.zeros((height, width, 4), dtype=np.float32)
    rad = math.radians(float(angle_deg))
    dx = math.cos(rad)
    dy = -math.sin(rad)
    if spatial_type == "none":
        direction_xy = np.array([0.0, 0.0], dtype=np.float32)
    elif spatial_type == "global":
        frame[..., 0] = 1.0
        frame[..., 1] = dx
        frame[..., 2] = dy
        frame[..., 3] = strength
        direction_xy = np.array([dx, dy], dtype=np.float32)
    elif spatial_type == "local":
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        d2 = (xx - float(point_xy[0])) ** 2 + (yy - float(point_xy[1])) ** 2
        radius2 = (float(support_sigma) * float(sigma)) ** 2
        support = d2 <= radius2
        gaussian = np.where(support, np.exp(-0.5 * d2 / (float(sigma) ** 2)), 0.0)
        w_mask = support.astype(np.float32)
        frame[..., 0] = gaussian
        frame[..., 1] = w_mask * dx
        frame[..., 2] = w_mask * dy
        frame[..., 3] = w_mask * strength
        direction_xy = np.array([dx, dy], dtype=np.float32)
    else:
        raise ValueError(f"Unsupported spatial_type: {spatial_type}")
    frame_f16 = frame.astype(np.float16)
    rgba = np.repeat(frame_f16[None, ...], int(num_frames), axis=0)
    return rgba, direction_xy


def save_control_npz(
    output_path: Path,
    *,
    spatial_type: str,
    strength: float,
    angle_deg: float,
    point_xy: tuple[float, float],
    num_frames: int = 81,
    width: int = 832,
    height: int = 480,
    fps: float = 24.0,
    sigma: float = 24.0,
    support_sigma: float = 3.0,
) -> dict:
    rgba, direction_xy = build_rgba_array(
        spatial_type=spatial_type,
        strength=strength,
        angle_deg=angle_deg,
        point_xy=point_xy,
        num_frames=num_frames,
        width=width,
        height=height,
        sigma=sigma,
        support_sigma=support_sigma,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    stored_spatial = "global" if spatial_type == "global" else "local"
    np.savez_compressed(
        output_path,
        rgba=rgba,
        fps=np.float32(fps),
        width=np.int32(width),
        height=np.int32(height),
        num_frames=np.int32(num_frames),
        motion_frames=np.int32(num_frames),
        encoding_version=np.array(ENCODING_VERSION),
        channel_order=np.array(["M", "cos_img", "sin_img", "S"]),
        direction_convention=np.array("image_xy_down: dx=cos(theta), dy=-sin(theta)"),
        force_angle_deg=np.float32(angle_deg),
        direction_xy=direction_xy,
        origin_xy=np.array([point_xy[0], point_xy[1]], dtype=np.float32),
        spatial_type=np.array(stored_spatial),
        local_support_sigma=np.float32(support_sigma),
        temporal_policy=np.array(f"fixed_{int(num_frames)}_full_static_control"),
    )
    return {
        "path": str(output_path),
        "shape": list(rgba.shape),
        "spatial_type": spatial_type,
        "strength": float(strength),
        "angle_deg": float(angle_deg),
        "origin_xy": [float(point_xy[0]), float(point_xy[1])],
        "direction_xy": [float(direction_xy[0]), float(direction_xy[1])],
    }


def read_records(table_path: Path) -> list[dict]:
    if table_path.suffix.lower() == ".jsonl":
        return [
            json.loads(line)
            for line in table_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    with table_path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def run_single_cmd(args):
    if args.spatial_type == "none":
        strength = 0.0
        point_xy = (args.width * 0.5, args.height * 0.5)
        angle_deg = 0.0
    else:
        if args.strength is not None:
            strength = float(args.strength)
        else:
            if args.force is None or args.domain_min is None or args.domain_max is None:
                raise ValueError("Provide --strength in [0,1] or (--force, --domain-min, --domain-max)")
            raw = raw_intervention_strength(args.domain, args.force, args.mass)
            strength = normalize_strength(raw, args.domain_min, args.domain_max)
        src_w, src_h = args.source_size if args.source_size else (None, None)
        raw_pt = tuple(args.point) if args.point else (args.width * 0.5, args.height * 0.5)
        point_xy, angle_deg, _ = transform_geometry(
            raw_pt,
            args.angle_deg,
            args.width,
            args.height,
            source_width=src_w,
            source_height=src_h,
            flip_y=args.flip_y,
        )
    info = save_control_npz(
        args.output,
        spatial_type=args.spatial_type,
        strength=strength,
        angle_deg=angle_deg,
        point_xy=point_xy,
        num_frames=args.frames,
        width=args.width,
        height=args.height,
        fps=args.fps,
        sigma=args.sigma,
        support_sigma=args.support_sigma,
    )
    print(json.dumps(info, indent=2))


def run_dataset_cmd(args):
    records = read_records(args.annotations)
    if not records:
        raise ValueError(f"No rows found in {args.annotations}")
    domain = args.domain
    spatial_default = (
        "none"
        if domain == "force_free"
        else ("global" if domain == "wind" else "local")
    )
    raw_values = []
    for row in records:
        if domain == "force_free" or row.get("force_norm") not in (None, ""):
            raw_values.append(None)
            continue
        force_val = float(row[args.force_col])
        mass_val = float(row[args.mass_col]) if domain == "balls" else None
        raw_values.append(raw_intervention_strength(domain, force_val, mass_val))
    numeric_raw = [v for v in raw_values if v is not None]
    min_val = args.domain_min if args.domain_min is not None else (min(numeric_raw) if numeric_raw else 0.0)
    max_val = args.domain_max if args.domain_max is not None else (max(numeric_raw) if numeric_raw else 1.0)

    out_root = args.output_root.expanduser().resolve()
    sketch_dir = out_root / "sketch" / "cam_high"
    labels_dir = out_root / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)
    pkl_rows = []
    for idx, (row, raw_val) in enumerate(zip(records, raw_values)):
        ep = str(row.get(args.id_col) or f"ep_{idx:06d}")
        video_rel = str(row[args.video_col])
        prompt = str(row.get(args.prompt_col) or "")
        spatial = str(row.get("spatial_type") or spatial_default)
        if spatial == "none":
            s_val = 0.0
            pt_xy = (args.width * 0.5, args.height * 0.5)
            ang_deg = 0.0
        else:
            if row.get("force_norm") not in (None, ""):
                s_val = float(row["force_norm"])
            else:
                s_val = normalize_strength(raw_val, min_val, max_val)
            src_w = int(row["source_width"]) if row.get("source_width") else (args.source_size[0] if args.source_size else None)
            src_h = int(row["source_height"]) if row.get("source_height") else (args.source_size[1] if args.source_size else None)
            px = float(row.get(args.x_col, args.width * 0.5))
            py = float(row.get(args.y_col, args.height * 0.5))
            raw_ang = float(row.get(args.angle_col, 0.0))
            pt_xy, ang_deg, _ = transform_geometry(
                (px, py),
                raw_ang,
                args.width,
                args.height,
                source_width=src_w,
                source_height=src_h,
                flip_y=args.flip_y,
            )
        npz_rel = Path("sketch") / "cam_high" / f"{ep}.rgba.npz"
        save_control_npz(
            out_root / npz_rel,
            spatial_type=spatial,
            strength=s_val,
            angle_deg=ang_deg,
            point_xy=pt_xy,
            num_frames=args.frames,
            width=args.width,
            height=args.height,
            fps=args.fps,
            sigma=args.sigma,
            support_sigma=args.support_sigma,
        )
        pkl_rows.append(
            {
                "episode_name": ep,
                "cam_high_video_path": video_rel,
                "force_map_rgba_path": npz_rel.as_posix(),
                "sketch_rgba_path": npz_rel.as_posix(),
                "video_length": int(row.get("video_length") or args.frames),
                "video_width": int(args.width),
                "video_height": int(args.height),
                "fps": float(row.get("fps") or args.fps),
                "force_norm": float(s_val),
                "force_angle_deg": float(ang_deg),
                "force_coord_x": float(pt_xy[0]),
                "force_coord_y": float(pt_xy[1]),
                "force_spatial_type": "global" if spatial == "global" else "local",
                "force_gaussian_sigma": float(args.sigma),
                "force_encoding_version": ENCODING_VERSION,
                "normalization_min": float(min_val),
                "normalization_max": float(max_val),
                "short-prompt": {"description": prompt},
                "long-prompt": {"caption": prompt},
            }
        )
    with (labels_dir / "data.pkl").open("wb") as f:
        pickle.dump(pkl_rows, f)
    (out_root / "dataset_info.json").write_text(
        json.dumps(
            {
                "dataset_type": "force",
                "domain": domain,
                "samples": len(pkl_rows),
                "encoding_version": ENCODING_VERSION,
                "normalization_min": float(min_val),
                "normalization_max": float(max_val),
                "width": int(args.width),
                "height": int(args.height),
                "num_frames": int(args.frames),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output_root": str(out_root),
                "samples": len(pkl_rows),
                "sketch_dir": str(sketch_dir),
                "normalization_min": float(min_val),
                "normalization_max": float(max_val),
            },
            indent=2,
        )
    )


def build_parser():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("single")
    s.add_argument("--output", type=Path, required=True)
    s.add_argument("--spatial-type", choices=("local", "global", "none"), default="local")
    s.add_argument("--domain", choices=("balls", "dominos", "plants", "wind", "force_free"), default="dominos")
    s.add_argument("--point", type=float, nargs=2, default=None)
    s.add_argument("--angle-deg", type=float, default=0.0)
    s.add_argument("--strength", type=float, default=None)
    s.add_argument("--force", type=float, default=None)
    s.add_argument("--mass", type=float, default=None)
    s.add_argument("--domain-min", type=float, default=None)
    s.add_argument("--domain-max", type=float, default=None)
    s.add_argument("--source-size", type=int, nargs=2, default=None)
    s.add_argument("--flip-y", action="store_true")
    s.add_argument("--frames", type=int, default=81)
    s.add_argument("--width", type=int, default=832)
    s.add_argument("--height", type=int, default=480)
    s.add_argument("--fps", type=float, default=24.0)
    s.add_argument("--sigma", type=float, default=24.0)
    s.add_argument("--support-sigma", type=float, default=3.0)

    d = sub.add_parser("dataset")
    d.add_argument("--annotations", type=Path, required=True)
    d.add_argument("--output-root", type=Path, required=True)
    d.add_argument("--domain", choices=("balls", "dominos", "plants", "wind", "force_free"), required=True)
    d.add_argument("--domain-min", type=float, default=None)
    d.add_argument("--domain-max", type=float, default=None)
    d.add_argument("--source-size", type=int, nargs=2, default=None)
    d.add_argument("--flip-y", action="store_true")
    d.add_argument("--id-col", default="episode_name")
    d.add_argument("--video-col", default="video_path")
    d.add_argument("--prompt-col", default="prompt")
    d.add_argument("--x-col", default="projectile_coordx")
    d.add_argument("--y-col", default="projectile_coordy")
    d.add_argument("--angle-col", default="projectile_force_angle")
    d.add_argument("--force-col", default="projectile_force_magnitude")
    d.add_argument("--mass-col", default="projectile_mass")
    d.add_argument("--frames", type=int, default=81)
    d.add_argument("--width", type=int, default=832)
    d.add_argument("--height", type=int, default=480)
    d.add_argument("--fps", type=float, default=24.0)
    d.add_argument("--sigma", type=float, default=24.0)
    d.add_argument("--support-sigma", type=float, default=3.0)
    return p


def main():
    args = build_parser().parse_args()
    if args.command == "single":
        run_single_cmd(args)
    else:
        run_dataset_cmd(args)


if __name__ == "__main__":
    main()
