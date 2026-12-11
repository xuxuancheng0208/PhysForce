from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass

import torch
from torch import nn


def wan_forward_noising(clean, sigma, noise=None):
    clean = clean.float()
    noise = torch.randn_like(clean) if noise is None else noise.float()
    sigma = sigma.float().reshape(-1, *([1] * (clean.ndim - 1)))
    return (1.0 - sigma) * clean + sigma * noise, noise


def wan_x0_from_velocity(noisy, velocity, sigma):
    sigma = sigma.float().reshape(-1, *([1] * (noisy.ndim - 1)))
    return noisy.float() - sigma * velocity.float()


def map_nft_advantage(advantage, clip_max, mode="all"):
    advantage = advantage.float().clamp(-clip_max, clip_max)
    if mode == "positive_only":
        advantage = advantage.clamp(0, clip_max)
    elif mode == "negative_only":
        advantage = advantage.clamp(-clip_max, 0)
    elif mode == "binary":
        advantage = advantage.sign() * clip_max
    elif mode != "all":
        raise ValueError(f"Unsupported NFT advantage mode: {mode}")
    return ((advantage / clip_max) * 0.5 + 0.5).clamp(0, 1)


def compute_nft_loss(
    *,
    clean_latent,
    noisy_latent,
    sigma,
    current_prediction,
    old_prediction,
    reference_prediction,
    advantage,
    nft_beta,
    advantage_clip_max,
    advantage_mode,
    reference_beta,
    adaptive_weight_eps=1e-5,
):
    if not 0.0 < nft_beta <= 1.0:
        raise ValueError("nft_beta must be in (0, 1]")
    dims = tuple(range(1, clean_latent.ndim))
    positive_v = nft_beta * current_prediction + (1 - nft_beta) * old_prediction.detach()
    negative_v = (1 + nft_beta) * old_prediction.detach() - nft_beta * current_prediction
    positive_x0 = wan_x0_from_velocity(noisy_latent, positive_v, sigma)
    negative_x0 = wan_x0_from_velocity(noisy_latent, negative_v, sigma)
    with torch.no_grad():
        positive_weight = (
            (positive_x0.double() - clean_latent.double()).abs()
            .mean(dim=dims, keepdim=True).clamp_min(adaptive_weight_eps)
        )
        negative_weight = (
            (negative_x0.double() - clean_latent.double()).abs()
            .mean(dim=dims, keepdim=True).clamp_min(adaptive_weight_eps)
        )
    positive_loss = (
        (positive_x0 - clean_latent.float()).square() / positive_weight
    ).mean(dim=dims)
    negative_loss = (
        (negative_x0 - clean_latent.float()).square() / negative_weight
    ).mean(dim=dims)
    positive_ratio = map_nft_advantage(
        advantage, advantage_clip_max, advantage_mode
    )
    policy = (
        positive_ratio * positive_loss / nft_beta
        + (1 - positive_ratio) * negative_loss / nft_beta
    ) * advantage_clip_max
    policy_loss = policy.mean()
    reference_loss = (
        current_prediction.float() - reference_prediction.float()
    ).square().mean()
    total = policy_loss + float(reference_beta) * reference_loss
    return total, {
        "policy_loss": policy_loss.detach(),
        "positive_loss": positive_loss.mean().detach(),
        "negative_loss": negative_loss.mean().detach(),
        "positive_ratio": positive_ratio.mean().detach(),
        "reference_loss": reference_loss.detach(),
        "old_deviation": (
            current_prediction.float() - old_prediction.float()
        ).square().mean().detach(),
    }


def old_policy_decay(step, decay_type):
    if decay_type == 0:
        return 0.0
    if decay_type == 1:
        return min(max(step, 0) * 0.001, 0.5)
    if decay_type == 2:
        return min(max(step - 75, 0) * 0.0075, 0.999)
    raise ValueError(f"Unsupported old-policy decay type: {decay_type}")


class DualLoRALinear(nn.Module):

    def __init__(self, base: nn.Module, rank: int, alpha: float, dropout: float):
        super().__init__()
        if not hasattr(base, "in_features") or not hasattr(base, "out_features"):
            raise TypeError(
                "DualLoRALinear base must expose in_features/out_features, got "
                f"{type(base).__name__}"
            )
        self.base = base
        self.base.requires_grad_(False)
        self.rank = int(rank)
        self.scale = float(alpha) / float(rank)
        self.dropout = nn.Dropout(float(dropout))
        self.current_A = nn.Linear(base.in_features, rank, bias=False)
        self.current_B = nn.Linear(rank, base.out_features, bias=False)
        self.old_A = nn.Linear(base.in_features, rank, bias=False)
        self.old_B = nn.Linear(rank, base.out_features, bias=False)
        self.reference_A = nn.Linear(base.in_features, rank, bias=False)
        self.reference_B = nn.Linear(rank, base.out_features, bias=False)
        nn.init.normal_(self.current_A.weight, std=1.0 / rank)
        nn.init.zeros_(self.current_B.weight)
        self.old_A.load_state_dict(self.current_A.state_dict())
        self.old_B.load_state_dict(self.current_B.state_dict())
        self.reference_A.load_state_dict(self.current_A.state_dict())
        self.reference_B.load_state_dict(self.current_B.state_dict())
        self.old_A.requires_grad_(False)
        self.old_B.requires_grad_(False)
        self.reference_A.requires_grad_(False)
        self.reference_B.requires_grad_(False)
        self.mode = "current"

    def forward(self, x):
        out = self.base(x)
        if self.mode == "base":
            return out
        if self.mode == "old":
            return out + self.old_B(self.old_A(x)) * self.scale
        if self.mode == "reference":
            return out + self.reference_B(self.reference_A(x)) * self.scale
        return out + self.current_B(self.current_A(self.dropout(x))) * self.scale


def _parent_and_leaf(root, qualified_name):
    bits = qualified_name.split(".")
    parent = root
    for bit in bits[:-1]:
        parent = parent[int(bit)] if bit.isdigit() else getattr(parent, bit)
    return parent, bits[-1]


def inject_dual_lora(
    model: nn.Module,
    rank=32,
    alpha=64.0,
    dropout=0.0,
    target_suffixes=("self_attn.q", "self_attn.k", "self_attn.v",
                     "self_attn.o", "cross_attn.q", "cross_attn.k",
                     "cross_attn.v", "cross_attn.o"),
):
    replacements = []
    for name, module in model.named_modules():
        is_supported_linear = isinstance(module, nn.Linear) or (
            hasattr(module, "base_layer")
            and hasattr(module, "in_features")
            and hasattr(module, "out_features")
        )
        if is_supported_linear and name.endswith(tuple(target_suffixes)):
            replacements.append((name, module))
    if not replacements:
        raise RuntimeError(
            "No native/PEFT Wan attention Linear matched NFT LoRA targets"
        )
    model.requires_grad_(False)
    for name, linear in replacements:
        parent, leaf = _parent_and_leaf(model, name)
        setattr(parent, leaf, DualLoRALinear(linear, rank, alpha, dropout))
    return len(replacements)


def iter_dual_lora(model):
    for module in model.modules():
        if isinstance(module, DualLoRALinear):
            yield module


def current_parameters(model):
    for layer in iter_dual_lora(model):
        yield from layer.current_A.parameters()
        yield from layer.current_B.parameters()


@contextlib.contextmanager
def adapter_mode(model, mode):
    layers = list(iter_dual_lora(model))
    previous = [layer.mode for layer in layers]
    for layer in layers:
        layer.mode = mode
    try:
        yield
    finally:
        for layer, old_mode in zip(layers, previous):
            layer.mode = old_mode


@torch.no_grad()
def update_old_adapter(model, decay):
    for layer in iter_dual_lora(model):
        for current, old in (
            (layer.current_A, layer.old_A), (layer.current_B, layer.old_B)
        ):
            for cp, op in zip(current.parameters(), old.parameters()):
                op.mul_(decay).add_(cp.detach(), alpha=1.0 - decay)


@torch.no_grad()
def reset_reference_adapter(model):
    for layer in iter_dual_lora(model):
        for current, reference in (
            (layer.current_A, layer.reference_A),
            (layer.current_B, layer.reference_B),
        ):
            reference.load_state_dict(current.state_dict())


def adapter_state_dict(model):
    state = {}
    for name, module in model.named_modules():
        if isinstance(module, DualLoRALinear):
            for branch in (
                "current_A", "current_B", "old_A", "old_B",
                "reference_A", "reference_B",
            ):
                for key, value in getattr(module, branch).state_dict().items():
                    state[f"{name}.{branch}.{key}"] = value.detach().cpu()
    return state


def load_adapter_state_dict(model, state):
    expected = adapter_state_dict(model)
    missing = set(expected) - set(state)
    unexpected = set(state) - set(expected)
    legacy_reference_missing = {
        key for key in missing
        if ".reference_A." in key or ".reference_B." in key
    }
    incompatible_missing = missing - legacy_reference_missing
    if incompatible_missing or unexpected:
        raise RuntimeError(
            f"NFT adapter mismatch: missing={list(incompatible_missing)[:5]}, "
            f"unexpected={list(unexpected)[:5]}"
        )
    modules = dict(model.named_modules())
    with torch.no_grad():
        for key, value in state.items():
            module_name, branch, parameter = key.rsplit(".", 2)
            target = getattr(modules[module_name], branch)
            getattr(target, parameter).copy_(
                value.to(device=getattr(target, parameter).device,
                         dtype=getattr(target, parameter).dtype)
            )
    if legacy_reference_missing:
        reset_reference_adapter(model)


def combine_standardized_reward_axes(diagnostics, axis_specs, eps=1e-6, eligible=None):
    if not axis_specs:
        raise ValueError("standardized reward axes cannot be empty")
    combined = None
    axis_values = {}
    axis_zscores = {}
    axis_stats = {}
    for name, spec in axis_specs.items():
        if not isinstance(spec, dict):
            raise TypeError(f"reward axis {name!r} must be a mapping")
        source = str(spec.get("source", name))
        if source not in diagnostics:
            raise KeyError(
                f"reward axis {name!r} requires missing diagnostic {source!r}"
            )
        values = diagnostics[source].float().reshape(-1)
        transform = str(spec.get("transform", "identity"))
        if transform in ("gaussian", "motion_conjunction"):
            center = float(spec["center"])
            sigma = float(spec["sigma"])
            if sigma <= 0:
                raise ValueError(f"reward axis {name!r} sigma must be > 0")
            values = torch.exp(-0.5 * ((values - center) / sigma).square())
            if transform == "motion_conjunction":
                smoothness_source = str(
                    spec.get("smoothness_source", "motion_smoothness")
                )
                flicker_source = str(
                    spec.get("flicker_source", "temporal_flickering")
                )
                for component_source in (smoothness_source, flicker_source):
                    if component_source not in diagnostics:
                        raise KeyError(
                            f"reward axis {name!r} requires missing diagnostic "
                            f"{component_source!r}"
                        )
                smoothness = diagnostics[smoothness_source].float().reshape(-1)
                flicker = diagnostics[flicker_source].float().reshape(-1)
                temporal_quality = torch.sqrt(
                    smoothness.clamp_min(0.0) * flicker.clamp_min(0.0)
                )
                values = values * temporal_quality
        elif transform != "identity":
            raise ValueError(
                f"reward axis {name!r} has unsupported transform {transform!r}"
            )
        eligible_values = values if eligible is None else values[eligible]
        mean = eligible_values.mean()
        observed_std = eligible_values.std(unbiased=False)
        denominator = observed_std.clamp_min(
            max(float(spec.get("min_std", 0.0)), float(eps))
        )
        zscore = (values - mean) / denominator
        if eligible is not None:
            zscore = zscore.masked_fill(~eligible, 0.0)
        weight = float(spec.get("weight", 1.0))
        contribution = weight * zscore
        combined = contribution if combined is None else combined + contribution
        axis_values[name] = values
        axis_zscores[name] = zscore
        axis_stats[name] = {
            "mean": mean.detach(),
            "std": observed_std.detach(),
            "denominator": denominator.detach(),
            "weight": weight,
        }
    return combined, axis_values, axis_zscores, axis_stats


def suppress_positive_advantages_below_floor(advantages, metric, floor):
    advantages = advantages.float()
    metric = metric.float().reshape(advantages.shape)
    floor = float(floor)
    suppressed = (metric < floor) & (advantages > 0)
    return torch.where(suppressed, torch.zeros_like(advantages), advantages), suppressed


def normalize_group_advantages(local_rewards, accelerator, eps=1e-6):
    gathered = accelerator.gather(local_rewards.float().reshape(-1))
    mean = gathered.mean()
    std = gathered.std(unbiased=False)
    return (local_rewards.float() - mean) / (std + eps), gathered


@dataclass
class RolloutResult:
    latent: torch.Tensor
    video: torch.Tensor | None
