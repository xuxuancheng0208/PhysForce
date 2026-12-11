import torch
from torch import nn

TARGETS = (
    "self_attn.q",
    "self_attn.k",
    "self_attn.v",
    "self_attn.o",
    "cross_attn.q",
    "cross_attn.k",
    "cross_attn.v",
    "cross_attn.o",
)


class CurrentLoRALinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        self.scale = float(alpha) / rank
        self.current_A = nn.Linear(base.in_features, rank, bias=False)
        self.current_B = nn.Linear(rank, base.out_features, bias=False)

    def forward(self, x):
        return self.base(x) + self.current_B(self.current_A(x)) * self.scale


def inject_and_load_current_policy(model, state, rank=32, alpha=64.0):
    targets = [
        (name, module)
        for name, module in model.named_modules()
        if (
            isinstance(module, nn.Linear)
            or (
                hasattr(module, "base_layer")
                and hasattr(module, "in_features")
                and hasattr(module, "out_features")
            )
        )
        and name.endswith(TARGETS)
    ]
    if len(targets) != 240:
        raise RuntimeError(f"Expected 240 NFT attention layers, got {len(targets)}")
    expected = set()
    for name, module in targets:
        layer = CurrentLoRALinear(module, rank, alpha)
        ref_weight = module.base_layer.weight if hasattr(module, "base_layer") else module.weight
        for branch in ("current_A", "current_B"):
            key = f"{name}.{branch}.weight"
            expected.add(key)
            weight = getattr(layer, branch).weight
            if key not in state or weight.shape != state[key].shape:
                raise RuntimeError(f"NFT missing or incompatible tensor: {key}")
            with torch.no_grad():
                weight.copy_(state[key])
        layer.current_A.to(dtype=ref_weight.dtype, device=ref_weight.device)
        layer.current_B.to(dtype=ref_weight.dtype, device=ref_weight.device)
        parent = model
        pieces = name.split(".")
        for part in pieces[:-1]:
            parent = parent[int(part)] if part.isdigit() else getattr(parent, part)
        setattr(parent, pieces[-1], layer)
    current_keys = {k for k in state if ".current_A." in k or ".current_B." in k}
    if current_keys != expected:
        raise RuntimeError("Unexpected NFT current-policy tensors")
    model.requires_grad_(False)
    model.eval()
    return len(targets)
