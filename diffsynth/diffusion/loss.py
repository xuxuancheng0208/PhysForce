from .base_pipeline import BasePipeline
import torch


def _dice_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6):
    pred = pred.float()
    target = target.float()
    inter = (pred * target).sum(dim=(-1, -2, -3))
    union = pred.sum(dim=(-1, -2, -3)) + target.sum(dim=(-1, -2, -3))
    dice = (2.0 * inter + eps) / (union + eps)
    return 1.0 - dice.mean()


def _build_force_delta_from_latent(feat_bcfhw: torch.Tensor, k: int) -> torch.Tensor:
    b, c, f, h, w = feat_bcfhw.shape
    k = max(1, min(int(k), f - 1))
    delta = feat_bcfhw[:, :, k:] - feat_bcfhw[:, :, :-k]
    return delta.permute(0, 2, 1, 3, 4).contiguous()


def _feat_energy_for_vis(feat_bnchw: torch.Tensor) -> torch.Tensor:
    energy = torch.linalg.vector_norm(feat_bnchw.float(), ord=2, dim=2, keepdim=True)
    flat = energy.reshape(energy.shape[0], energy.shape[1], -1)
    e_min = flat.min(dim=-1, keepdim=True).values.unsqueeze(-1).unsqueeze(-1)
    e_max = flat.max(dim=-1, keepdim=True).values.unsqueeze(-1).unsqueeze(-1)
    return ((energy - e_min) / (e_max - e_min).clamp_min(1e-6)).detach()


def _local_latent_displacement(
    latent_bcfhw: torch.Tensor,
    *,
    radius: int,
    temperature: float,
    eps: float,
):
    if latent_bcfhw.ndim != 5:
        raise ValueError(
            "Local latent displacement expects [B,C,F,H,W], got "
            f"{tuple(latent_bcfhw.shape)}"
        )
    radius = int(radius)
    temperature = float(temperature)
    if radius < 1:
        raise ValueError(f"direction radius must be >= 1, got {radius}")
    if temperature <= 0:
        raise ValueError(
            f"direction temperature must be > 0, got {temperature}"
        )

    latent = latent_bcfhw.float()
    source = torch.nn.functional.normalize(
        latent[:, :, :-1], dim=1, eps=float(eps)
    )
    target = torch.nn.functional.normalize(
        latent[:, :, 1:], dim=1, eps=float(eps)
    )
    _, _, _, h, w = source.shape
    padded_target = torch.nn.functional.pad(
        target, (radius, radius, radius, radius)
    )
    yy = torch.arange(h, device=latent.device).view(1, 1, h, 1)
    xx = torch.arange(w, device=latent.device).view(1, 1, 1, w)
    scores = []
    valid_offsets = []
    offsets = []
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            shifted = padded_target[
                ...,
                radius + dy:radius + dy + h,
                radius + dx:radius + dx + w,
            ]
            scores.append((source * shifted).sum(dim=1))
            valid_offsets.append(
                ((yy + dy >= 0) & (yy + dy < h))
                & ((xx + dx >= 0) & (xx + dx < w))
            )
            offsets.append((dx, dy))

    logits = torch.stack(scores, dim=2) / temperature
    valid = torch.cat(valid_offsets, dim=1).unsqueeze(0)
    logits = logits.masked_fill(~valid, -1.0e4)
    probability = torch.softmax(logits, dim=2)
    offset_tensor = torch.tensor(
        offsets, device=latent.device, dtype=probability.dtype
    )
    displacement = torch.stack(
        (
            (probability * offset_tensor[:, 0].view(1, 1, -1, 1, 1)).sum(2),
            (probability * offset_tensor[:, 1].view(1, 1, -1, 1, 1)).sum(2),
        ),
        dim=-1,
    )

    entropy = -(
        probability * probability.clamp_min(float(eps)).log()
    ).sum(dim=2)
    valid_count = valid.sum(dim=2).to(dtype=entropy.dtype)
    max_entropy = valid_count.clamp_min(2.0).log()
    confidence = (1.0 - entropy / max_entropy).clamp(0.0, 1.0)
    return displacement, confidence


def _force_attr_direction_loss(
    pred_latent_bcfhw: torch.Tensor,
    target_latent_bcfhw: torch.Tensor,
    *,
    radius: int = 2,
    temperature: float = 0.07,
    magnitude_lambda: float = 0.5,
    motion_scale: float = 0.05,
    eps: float = 1e-6,
):
    if pred_latent_bcfhw.shape != target_latent_bcfhw.shape:
        raise ValueError(
            "Force direction latent shapes must match: "
            f"pred={tuple(pred_latent_bcfhw.shape)}, "
            f"target={tuple(target_latent_bcfhw.shape)}"
        )
    if pred_latent_bcfhw.ndim != 5:
        raise ValueError(
            "Force direction expects [B,C,F,H,W], got "
            f"{tuple(pred_latent_bcfhw.shape)}"
        )
    pred = pred_latent_bcfhw.float()
    target = target_latent_bcfhw.detach().float()
    zero = pred.sum() * 0.0
    if pred.shape[2] < 3:
        detached_zero = zero.detach()
        return (
            zero, detached_zero, detached_zero, detached_zero, detached_zero
        )

    with torch.no_grad():
        target_displacement, target_confidence = _local_latent_displacement(
            target, radius=radius, temperature=temperature, eps=eps
        )
        target_speed = torch.linalg.vector_norm(
            target_displacement, ord=2, dim=-1
        )
        target_delta_energy = torch.linalg.vector_norm(
            target[:, :, 1:] - target[:, :, :-1], ord=2, dim=1
        )
        energy_scale = target_delta_energy.mean(
            dim=(-1, -2), keepdim=True
        ).clamp_min(float(eps))
        response_weight = target_delta_energy / (
            target_delta_energy + energy_scale
        )
        motion_weight = target_speed / (
            target_speed + float(motion_scale)
        )
        stable_time = (
            torch.arange(
                target_speed.shape[1], device=target.device
            ).view(1, -1, 1, 1) > 0
        )
        weight = (
            response_weight
            * target_confidence
            * motion_weight
            * stable_time.to(dtype=target.dtype)
        ).detach()

    pred_displacement, _ = _local_latent_displacement(
        pred, radius=radius, temperature=temperature, eps=eps
    )
    pred_speed = torch.linalg.vector_norm(
        pred_displacement, ord=2, dim=-1
    )
    cosine = torch.nn.functional.cosine_similarity(
        pred_displacement,
        target_displacement,
        dim=-1,
        eps=float(eps),
    )
    direction_map = 0.5 * (1.0 - cosine)
    magnitude_map = torch.nn.functional.smooth_l1_loss(
        pred_speed, target_speed, reduction="none"
    )
    weight_sum = weight.sum()
    direction_cos_loss = (
        direction_map * weight
    ).sum() / weight_sum.clamp_min(float(eps))
    magnitude_loss = (
        magnitude_map * weight
    ).sum() / weight_sum.clamp_min(float(eps))
    direction_loss = (
        direction_cos_loss + float(magnitude_lambda) * magnitude_loss
    )
    direction_loss = torch.where(weight_sum > 0, direction_loss, zero)
    direction_weight_mean = weight.mean().detach()
    target_speed_mean = (
        (target_speed * weight).sum() / weight_sum.clamp_min(float(eps))
    ).detach()
    return (
        direction_loss,
        direction_cos_loss.detach(),
        magnitude_loss.detach(),
        direction_weight_mean,
        target_speed_mean,
    )


def FlowMatchSFTLoss(pipe: BasePipeline, **inputs):
    max_timestep_boundary = int(inputs.get("max_timestep_boundary", 1) * len(pipe.scheduler.timesteps))
    min_timestep_boundary = int(inputs.get("min_timestep_boundary", 0) * len(pipe.scheduler.timesteps))

    timestep_id = torch.randint(min_timestep_boundary, max_timestep_boundary, (1,))
    timestep = pipe.scheduler.timesteps[timestep_id].to(dtype=pipe.torch_dtype, device=pipe.device)
    
    noise = torch.randn_like(inputs["input_latents"])
    inputs["latents"], sigma = pipe.scheduler.add_noise(inputs["input_latents"], noise, timestep)
    training_target = pipe.scheduler.training_target(inputs["input_latents"], noise, timestep)
    
    if "first_frame_latents" in inputs:
        inputs["latents"][:, :, 0:1] = inputs["first_frame_latents"]
    
    models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
    noise_pred = pipe.model_fn(**models, **inputs, timestep=timestep)
    pred_x0 = inputs["latents"] - sigma * noise_pred
    if "first_frame_latents" in inputs:
        noise_pred = noise_pred[:, :, 1:]
        training_target = training_target[:, :, 1:]
        pred_x0[:, :, 0:1] = inputs["first_frame_latents"]
    loss = torch.nn.functional.mse_loss(noise_pred.float(), training_target.float())
    loss = loss * pipe.scheduler.training_weight(timestep)
    loss_dict = {
        "loss_main": loss.detach().float(),
    }

    if getattr(pipe, "direct_delta_enabled", False):
        direct_k = int(getattr(pipe, "direct_delta_k", 1))
        direct_lambda = float(getattr(pipe, "direct_delta_lambda", 0.02))
        direct_loss_type = str(
            getattr(pipe, "direct_delta_loss_type", "l1")
        ).lower()
        pred_delta = _build_force_delta_from_latent(pred_x0, k=direct_k)
        target_delta_direct = _build_force_delta_from_latent(
            inputs["input_latents"], k=direct_k
        ).detach()
        if direct_loss_type == "mse":
            loss_direct_delta = torch.nn.functional.mse_loss(
                pred_delta.float(), target_delta_direct.float()
            )
        else:
            loss_direct_delta = torch.nn.functional.l1_loss(
                pred_delta.float(), target_delta_direct.float()
            )
        loss = loss + direct_lambda * loss_direct_delta
        loss_dict["loss_direct_delta"] = loss_direct_delta.detach().float()
        loss_dict["loss_direct_delta_weighted"] = (
            direct_lambda * loss_direct_delta.detach().float()
        )
        loss_dict["direct_delta_lambda"] = direct_lambda
        loss_dict["direct_delta_k"] = float(direct_k)
        loss_dict["direct_delta_loss_type"] = (
            0.0 if direct_loss_type == "mse" else 1.0
        )
        loss_dict["direct_delta_pred_mean"] = pred_delta.detach().float().mean()
        loss_dict["direct_delta_pred_std"] = pred_delta.detach().float().std()
        loss_dict["direct_delta_target_mean"] = (
            target_delta_direct.detach().float().mean()
        )
        loss_dict["direct_delta_target_std"] = (
            target_delta_direct.detach().float().std()
        )

    if getattr(pipe, "force_attr_enabled", False) and hasattr(pipe, "force_attr_head"):
        attr_k = int(getattr(pipe, "force_attr_k", 2))
        attr_lambda = float(getattr(pipe, "force_attr_lambda", 0.1))
        attr_direction_lambda = float(
            getattr(pipe, "force_attr_direction_lambda", 0.0)
        )
        attr_direction_radius = int(
            getattr(pipe, "force_attr_direction_radius", 2)
        )
        attr_direction_temperature = float(
            getattr(pipe, "force_attr_direction_temperature", 0.07)
        )
        attr_direction_magnitude_lambda = float(
            getattr(pipe, "force_attr_direction_magnitude_lambda", 0.5)
        )
        attr_loss_type = str(getattr(pipe, "force_attr_loss_type", "l1")).lower()
        attr_detach_main = bool(getattr(pipe, "force_attr_detach_main", True))

        feat = pred_x0.detach() if attr_detach_main else pred_x0
        feat_bfchw = feat.permute(0, 2, 1, 3, 4).contiguous()
        force_bfchw = None
        use_force_condition = bool(
            getattr(pipe, "force_attr_use_force_condition", False)
        )
        if use_force_condition:
            force_latents = getattr(pipe, "_force_attr_control_latents", None)
            if force_latents is None:
                force_latents = torch.zeros_like(feat)
            if force_latents.shape[1] != feat.shape[1]:
                raise RuntimeError(
                    "Force/response channel mismatch for attribution: "
                    f"force={force_latents.shape[1]}, response={feat.shape[1]}"
                )
            if force_latents.shape[2:] != feat.shape[2:]:
                force_latents = torch.nn.functional.interpolate(
                    force_latents.float(), size=feat.shape[2:],
                    mode="trilinear", align_corners=False,
                ).to(dtype=feat.dtype)
            force_bfchw = force_latents.detach().permute(
                0, 2, 1, 3, 4
            ).contiguous()
        attr_feat = pipe.force_attr_head(
            feat_bfchw, k=attr_k, force_bfchw=force_bfchw
        )

        feat_for_target = inputs.get("input_latents", None)
        if feat_for_target is None:
            feat_for_target = feat
        target_delta = _build_force_delta_from_latent(feat_for_target, k=attr_k).detach()

        if attr_loss_type == "mse":
            loss_attr_cont = torch.nn.functional.mse_loss(
                attr_feat.float(), target_delta.float()
            )
        else:
            loss_attr_cont = torch.nn.functional.l1_loss(
                attr_feat.float(), target_delta.float()
            )

        if attr_direction_lambda > 0.0 and not attr_detach_main:
            (
                loss_attr_direction,
                loss_attr_direction_cos,
                loss_attr_direction_magnitude,
                direction_weight_mean,
                target_direction_speed,
            ) = _force_attr_direction_loss(
                pred_x0,
                feat_for_target,
                radius=attr_direction_radius,
                temperature=attr_direction_temperature,
                magnitude_lambda=attr_direction_magnitude_lambda,
            )
        else:
            loss_attr_direction = attr_feat.sum() * 0.0
            loss_attr_direction_cos = loss_attr_direction.detach()
            loss_attr_direction_magnitude = loss_attr_direction.detach()
            direction_weight_mean = loss_attr_direction.detach()
            target_direction_speed = loss_attr_direction.detach()
        loss_attr = loss_attr_cont
        loss_attr_total = loss_attr_cont

        loss = loss + attr_lambda * loss_attr_total
        loss_dict["loss_attr"] = loss_attr.detach().float()
        loss_dict["loss_attr_total"] = loss_attr_total.detach().float()
        loss_dict["loss_attr_cont"] = loss_attr_cont.detach().float()
        loss_dict["loss_attr_direction"] = loss_attr_direction.detach().float()
        loss_dict["loss_attr_direction_cos"] = (
            loss_attr_direction_cos.detach().float()
        )
        loss_dict["loss_attr_direction_magnitude"] = (
            loss_attr_direction_magnitude.detach().float()
        )
        loss_dict["loss_attr_direction_weighted"] = (
            attr_direction_lambda * loss_attr_direction.detach().float()
        )
        loss_dict["force_attr_direction_lambda"] = attr_direction_lambda
        loss_dict["force_attr_direction_radius"] = attr_direction_radius
        loss_dict["force_attr_direction_temperature"] = attr_direction_temperature
        loss_dict["force_attr_direction_magnitude_lambda"] = (
            attr_direction_magnitude_lambda
        )
        loss_dict["force_attr_direction_weight_mean"] = direction_weight_mean
        loss_dict["force_attr_direction_valid_fraction"] = direction_weight_mean
        loss_dict["force_attr_target_direction_speed"] = target_direction_speed
        loss_dict["loss_attr_type"] = 0.0 if attr_loss_type == "mse" else 1.0
        loss_dict["attr_feat_mean"] = attr_feat.detach().float().mean()
        loss_dict["attr_feat_std"] = attr_feat.detach().float().std()
        loss_dict["target_delta_mean"] = target_delta.detach().float().mean()
        loss_dict["target_delta_std"] = target_delta.detach().float().std()
        loss_dict["force_attr_detach_main"] = float(1.0 if attr_detach_main else 0.0)
        loss_dict["force_attr_use_force_condition"] = float(
            1.0 if use_force_condition else 0.0
        )
        mask1_vis = _feat_energy_for_vis(attr_feat)
        mask2_vis = _feat_energy_for_vis(target_delta)
        pipe._last_attr_debug = {
            "mask1": mask1_vis.detach().float().cpu(),
            "mask1_prob": mask1_vis.detach().float().cpu(),
            "mask1_feat": attr_feat.detach().float().cpu(),
            "mask2": mask2_vis.detach().float().cpu(),
            "target_delta": target_delta.detach().float().cpu(),
        }

    pipe._last_loss_dict = loss_dict

    return loss, pred_x0

def FlowMatchSFTLoss_original(pipe: BasePipeline, **inputs):
    max_timestep_boundary = int(inputs.get("max_timestep_boundary", 1) * len(pipe.scheduler.timesteps))
    min_timestep_boundary = int(inputs.get("min_timestep_boundary", 0) * len(pipe.scheduler.timesteps))

    timestep_id = torch.randint(min_timestep_boundary, max_timestep_boundary, (1,))
    timestep = pipe.scheduler.timesteps[timestep_id].to(dtype=pipe.torch_dtype, device=pipe.device)
    
    noise = torch.randn_like(inputs["input_latents"])
    inputs["latents"], sigma = pipe.scheduler.add_noise(inputs["input_latents"], noise, timestep)
    training_target = pipe.scheduler.training_target(inputs["input_latents"], noise, timestep)
    
    if "first_frame_latents" in inputs:
        inputs["latents"][:, :, 0:1] = inputs["first_frame_latents"]
    
    models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
    noise_pred = pipe.model_fn(**models, **inputs, timestep=timestep)
    pred_x0 = inputs["latents"] - sigma * noise_pred
    if "first_frame_latents" in inputs:
        noise_pred = noise_pred[:, :, 1:]
        training_target = training_target[:, :, 1:]
        pred_x0[:, :, 0:1] = inputs["first_frame_latents"]
    loss = torch.nn.functional.mse_loss(noise_pred.float(), training_target.float())
    loss = loss * pipe.scheduler.training_weight(timestep)

    return loss, pred_x0

def FlowMatchSFTAudioVideoLoss(pipe: BasePipeline, **inputs):
    max_timestep_boundary = int(inputs.get("max_timestep_boundary", 1) * len(pipe.scheduler.timesteps))
    min_timestep_boundary = int(inputs.get("min_timestep_boundary", 0) * len(pipe.scheduler.timesteps))

    timestep_id = torch.randint(min_timestep_boundary, max_timestep_boundary, (1,))
    timestep = pipe.scheduler.timesteps[timestep_id].to(dtype=pipe.torch_dtype, device=pipe.device)
    
    noise = torch.randn_like(inputs["input_latents"])
    inputs["video_latents"] = pipe.scheduler.add_noise(inputs["input_latents"], noise, timestep)
    training_target = pipe.scheduler.training_target(inputs["input_latents"], noise, timestep)
    
    if inputs.get("audio_input_latents") is not None:
        audio_noise = torch.randn_like(inputs["audio_input_latents"])
        inputs["audio_latents"] = pipe.scheduler.add_noise(inputs["audio_input_latents"], audio_noise, timestep)
        training_target_audio = pipe.scheduler.training_target(inputs["audio_input_latents"], audio_noise, timestep)

    models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
    noise_pred, noise_pred_audio = pipe.model_fn(**models, **inputs, timestep=timestep)

    loss = torch.nn.functional.mse_loss(noise_pred.float(), training_target.float())
    loss = loss * pipe.scheduler.training_weight(timestep)
    if inputs.get("audio_input_latents") is not None:
        loss_audio = torch.nn.functional.mse_loss(noise_pred_audio.float(), training_target_audio.float())
        loss_audio = loss_audio * pipe.scheduler.training_weight(timestep)
        loss = loss + loss_audio
    return loss


def DirectDistillLoss(pipe: BasePipeline, **inputs):
    pipe.scheduler.set_timesteps(inputs["num_inference_steps"])
    pipe.scheduler.training = True
    models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
    for progress_id, timestep in enumerate(pipe.scheduler.timesteps):
        timestep = timestep.unsqueeze(0).to(dtype=pipe.torch_dtype, device=pipe.device)
        noise_pred = pipe.model_fn(**models, **inputs, timestep=timestep, progress_id=progress_id)
        inputs["latents"] = pipe.step(pipe.scheduler, progress_id=progress_id, noise_pred=noise_pred, **inputs)
    loss = torch.nn.functional.mse_loss(inputs["latents"].float(), inputs["input_latents"].float())
    return loss


class TrajectoryImitationLoss(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.initialized = False
    
    def initialize(self, device):
        import lpips
        self.loss_fn = lpips.LPIPS(net='alex').to(device)
        self.initialized = True

    def fetch_trajectory(self, pipe: BasePipeline, timesteps_student, inputs_shared, inputs_posi, inputs_nega, num_inference_steps, cfg_scale):
        trajectory = [inputs_shared["latents"].clone()]

        pipe.scheduler.set_timesteps(num_inference_steps, target_timesteps=timesteps_student)
        models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
        for progress_id, timestep in enumerate(pipe.scheduler.timesteps):
            timestep = timestep.unsqueeze(0).to(dtype=pipe.torch_dtype, device=pipe.device)
            noise_pred = pipe.cfg_guided_model_fn(
                pipe.model_fn, cfg_scale,
                inputs_shared, inputs_posi, inputs_nega,
                **models, timestep=timestep, progress_id=progress_id
            )
            inputs_shared["latents"] = pipe.step(pipe.scheduler, progress_id=progress_id, noise_pred=noise_pred.detach(), **inputs_shared)

            trajectory.append(inputs_shared["latents"].clone())
        return pipe.scheduler.timesteps, trajectory
    
    def align_trajectory(self, pipe: BasePipeline, timesteps_teacher, trajectory_teacher, inputs_shared, inputs_posi, inputs_nega, num_inference_steps, cfg_scale):
        loss = 0
        pipe.scheduler.set_timesteps(num_inference_steps, training=True)
        models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
        for progress_id, timestep in enumerate(pipe.scheduler.timesteps):
            timestep = timestep.unsqueeze(0).to(dtype=pipe.torch_dtype, device=pipe.device)

            progress_id_teacher = torch.argmin((timesteps_teacher - timestep).abs())
            inputs_shared["latents"] = trajectory_teacher[progress_id_teacher]

            noise_pred = pipe.cfg_guided_model_fn(
                pipe.model_fn, cfg_scale,
                inputs_shared, inputs_posi, inputs_nega,
                **models, timestep=timestep, progress_id=progress_id
            )

            sigma = pipe.scheduler.sigmas[progress_id]
            sigma_ = 0 if progress_id + 1 >= len(pipe.scheduler.timesteps) else pipe.scheduler.sigmas[progress_id + 1]
            if progress_id + 1 >= len(pipe.scheduler.timesteps):
                latents_ = trajectory_teacher[-1]
            else:
                progress_id_teacher = torch.argmin((timesteps_teacher - pipe.scheduler.timesteps[progress_id + 1]).abs())
                latents_ = trajectory_teacher[progress_id_teacher]
            
            denom = sigma_ - sigma
            denom = torch.sign(denom) * torch.clamp(denom.abs(), min=1e-6)
            target = (latents_ - inputs_shared["latents"]) / denom
            loss = loss + torch.nn.functional.mse_loss(noise_pred.float(), target.float()) * pipe.scheduler.training_weight(timestep)
        return loss
    
    def compute_regularization(self, pipe: BasePipeline, trajectory_teacher, inputs_shared, inputs_posi, inputs_nega, num_inference_steps, cfg_scale):
        inputs_shared["latents"] = trajectory_teacher[0]
        pipe.scheduler.set_timesteps(num_inference_steps)
        models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
        for progress_id, timestep in enumerate(pipe.scheduler.timesteps):
            timestep = timestep.unsqueeze(0).to(dtype=pipe.torch_dtype, device=pipe.device)
            noise_pred = pipe.cfg_guided_model_fn(
                pipe.model_fn, cfg_scale,
                inputs_shared, inputs_posi, inputs_nega,
                **models, timestep=timestep, progress_id=progress_id
            )
            inputs_shared["latents"] = pipe.step(pipe.scheduler, progress_id=progress_id, noise_pred=noise_pred.detach(), **inputs_shared)

        image_pred = pipe.vae_decoder(inputs_shared["latents"])
        image_real = pipe.vae_decoder(trajectory_teacher[-1])
        loss = self.loss_fn(image_pred.float(), image_real.float())
        return loss

    def forward(self, pipe: BasePipeline, inputs_shared, inputs_posi, inputs_nega):
        if not self.initialized:
            self.initialize(pipe.device)
        with torch.no_grad():
            pipe.scheduler.set_timesteps(8)
            timesteps_teacher, trajectory_teacher = self.fetch_trajectory(inputs_shared["teacher"], pipe.scheduler.timesteps, inputs_shared, inputs_posi, inputs_nega, 50, 2)
            timesteps_teacher = timesteps_teacher.to(dtype=pipe.torch_dtype, device=pipe.device)
        loss_1 = self.align_trajectory(pipe, timesteps_teacher, trajectory_teacher, inputs_shared, inputs_posi, inputs_nega, 8, 1)
        loss_2 = self.compute_regularization(pipe, trajectory_teacher, inputs_shared, inputs_posi, inputs_nega, 8, 1)
        loss = loss_1 + loss_2
        return loss
