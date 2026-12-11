import torch


class ForceAttributeHead(torch.nn.Module):
    def __init__(self, in_channels=16, hidden_dim=64, use_force_condition=False):
        super().__init__()
        self.in_channels = int(in_channels)
        self.hidden_dim = int(hidden_dim)
        self.use_force_condition = bool(use_force_condition)
        self.proj_in = torch.nn.Conv2d(self.in_channels, self.hidden_dim, kernel_size=1, bias=True)
        self.act1 = torch.nn.SiLU()
        self.dw = torch.nn.Conv2d(
            self.hidden_dim, self.hidden_dim, kernel_size=3, padding=1,
            groups=self.hidden_dim, bias=True,
        )
        self.act2 = torch.nn.SiLU()
        self.proj_out = torch.nn.Conv2d(self.hidden_dim, self.in_channels, kernel_size=1, bias=True)
        if self.use_force_condition:
            self.force_proj_in = torch.nn.Conv2d(
                self.in_channels, self.hidden_dim, kernel_size=1, bias=True
            )
            self.force_dw = torch.nn.Conv2d(
                self.hidden_dim, self.hidden_dim, kernel_size=3, padding=1,
                groups=self.hidden_dim, bias=True,
            )
            self.force_gate = torch.nn.Conv2d(
                self.hidden_dim, self.hidden_dim, kernel_size=1, bias=True
            )
            torch.nn.init.zeros_(self.force_gate.weight)
            torch.nn.init.zeros_(self.force_gate.bias)

    def forward(self, feat_bfchw, k=2, force_bfchw=None):
        b, f, c, h, w = feat_bfchw.shape
        if c != self.in_channels:
            raise ValueError(
                f"PAN expects C={self.in_channels}, got C={c}; "
                "check force_attr_in_channels."
            )
        if f < 2:
            raise ValueError("PAN needs at least two latent frames")
        k = max(1, min(int(k), f - 1))
        delta = feat_bfchw[:, k:] - feat_bfchw[:, :-k]
        n = delta.shape[1]
        x = delta.reshape(b * n, c, h, w)
        x = self.act1(self.proj_in(x))
        x = self.act2(self.dw(x))
        if self.use_force_condition:
            if force_bfchw is None or force_bfchw.shape != feat_bfchw.shape:
                raise ValueError("PAN force latents must match [B,F,C,H,W] input latents")
            force_ctx = 0.5 * (force_bfchw[:, k:] + force_bfchw[:, :-k])
            force_ctx = force_ctx.reshape(b * n, c, h, w).detach()
            force_feat = self.act1(self.force_proj_in(force_ctx))
            force_feat = self.act2(self.force_dw(force_feat))
            gate = torch.tanh(self.force_gate(force_feat))
            x = x * (1.0 + gate)
        return self.proj_out(x).reshape(b, n, c, h, w)
