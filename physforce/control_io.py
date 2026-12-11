from pathlib import Path

import cv2
import numpy as np
import torch

SUPPORTED = {
    "localized_force_rgba_signed_v4",
    "localized_force_rgba_signed_v5_image_y",
    "localized_force_rgba_signed_v6_exact_resize",
    "localized_force_rgba_signed_v7_early_acceleration",
}


def load_control(path, frames, height, width, extend=True):
    if path is None:
        return torch.zeros(4, frames, height, width, dtype=torch.float16), {"mode": "force-free", "active_frames": 0}
    with np.load(Path(path), allow_pickle=False) as payload:
        version = str(payload["encoding_version"])
        if version not in SUPPORTED:
            raise ValueError(f"Unsupported control encoding:{version}. Expected canonical four-channel v4/v5/v6/v7")
        control = np.array(payload["rgba"], copy=True)
    if control.ndim != 4 or control.shape[-1] != 4 or control.shape[0] < 1:
        raise ValueError(f"Expected[T,H,W,4] array, got{control.shape}")
    if control.dtype != np.float16:
        raise TypeError(f"Expected float16 control, got{control.dtype}")
    if not np.isfinite(control).all():
        raise ValueError("Nonfinite control values")
    if version == "localized_force_rgba_signed_v4":
        control[..., 2] *= -1
    if control[..., (0, 3)].min() < 0 or control[..., (0, 3)].max() > 1:
        raise ValueError("M/S must be in[0,1]")
    if control[..., 1:3].min() < -1 or control[..., 1:3].max() > 1:
        raise ValueError("Direction channels must be in[-1,1]")
    source_h, source_w = control.shape[1:3]
    if source_w * height != source_h * width:
        raise ValueError("Control resize must preserve exact aspect ratio")
    control = control[:frames]
    if (source_h, source_w) != (height, width):
        mode = cv2.INTER_AREA if height <= source_h and width <= source_w else cv2.INTER_LINEAR
        control = np.stack([cv2.resize(f.astype(np.float32), (width, height), interpolation=mode).astype(np.float16) for f in control])
    tensor = torch.from_numpy(np.ascontiguousarray(control)).permute(3, 0, 1, 2).contiguous()
    active = tensor[0].abs().amax(dim=(1, 2)) > 1e-6
    active_indices = torch.nonzero(active).flatten()
    before = int(active.sum())
    if extend and len(active_indices):
        first = int(active_indices[0])
        tensor[:, :first] = tensor[:, first:first + 1].clone()
        for i in range(first + 1, tensor.shape[1]):
            if not active[i]:
                tensor[:, i] = tensor[:, i - 1]
    if tensor.shape[1] < frames:
        pad = tensor[:, -1:].repeat(1, frames - tensor.shape[1], 1, 1) if extend and before else torch.zeros(4, frames - tensor.shape[1], height, width, dtype=tensor.dtype)
        tensor = torch.cat([tensor, pad], dim=1)
    return tensor.contiguous(), {"mode": "force-conditioned" if before else "force-free", "encoding_version": version, "active_frames_before": before, "active_frames_after": int((tensor[0].abs().amax(dim=(1, 2)) > 1e-6).sum()), "frames": frames, "full_control": extend}
