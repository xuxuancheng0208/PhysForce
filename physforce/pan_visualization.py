import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .models.pan import ForceAttributeHead


@torch.no_grad()
def predict_pan_frames(pipe, checkpoint, frames, k=1):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    for field in ("state_dict", "model", "force_attr_head"):
        if field in state and isinstance(state[field], dict):
            state = state[field]
            break
    clean = {}
    for key, value in state.items():
        for prefix in ("module.force_attr_head.", "force_attr_head.", "module."):
            if key.startswith(prefix):
                key = key[len(prefix):]
                break
        clean[key] = value
    channels = clean["proj_in.weight"].shape[1]
    hidden = clean["proj_in.weight"].shape[0]
    use_force = "force_gate.weight" in clean
    head = ForceAttributeHead(channels, hidden, use_force)
    head.load_state_dict(clean, strict=True)
    head = head.to(device=pipe.device, dtype=pipe.torch_dtype).eval()
    pipe.load_models_to_device(["vae"])
    force = getattr(pipe, "_force_attr_control_latents", None)
    if use_force and force is None:
        raise RuntimeError("No cached control latent from the preceding generation")
    video = pipe.preprocess_video([frame.convert("RGB") for frame in frames])
    response = pipe.vae.encode(
        video,
        device=pipe.device,
        tiled=True,
        tile_size=(34, 34),
        tile_stride=(18, 16),
    )
    response = response.to(device=pipe.device, dtype=pipe.torch_dtype)
    if use_force:
        force = force.to(device=pipe.device, dtype=pipe.torch_dtype)
        if force.shape[2:] != response.shape[2:]:
            force = F.interpolate(
                force.float(),
                size=response.shape[2:],
                mode="trilinear",
                align_corners=False,
            ).to(response.dtype)
    attr = head(
        response.permute(0, 2, 1, 3, 4).contiguous(),
        k=k,
        force_bfchw=force.permute(0, 2, 1, 3, 4).contiguous() if use_force else None,
    )
    values = attr[0].float().cpu().numpy()
    energy = np.linalg.norm(values, axis=1)
    lo, hi = np.percentile(energy[np.isfinite(energy)], (2, 98))
    norm = np.clip((energy - lo) / max(float(hi - lo), 1e-12), 0, 1)
    result = []
    for index in range(len(frames)):
        latent_index = min(len(norm) - 1, index * len(norm) // len(frames))
        gray = np.rint(norm[latent_index] * 255).astype(np.uint8)
        color = cv2.cvtColor(cv2.applyColorMap(gray, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
        result.append(Image.fromarray(color).resize(frames[0].size, Image.Resampling.BICUBIC))
    raw = {
        "pan_response": values,
        "pan_energy": energy,
        "display_percentiles": np.array([lo, hi]),
        "latent_interval": np.array(k),
    }
    return result, raw
