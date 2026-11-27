"""Model architectures: Compact Bidirectional Selective SSM (SeisSSM), Matched CNN (SeisCNN),
PhaseNet-style 1D U-Net baseline, Masked SSL Reconstructor, and Low-Rank Adaptation (LoRA).
"""
from __future__ import annotations
import math
from typing import Tuple, List
import torch
from torch import nn
from torch.nn import functional as F


def parallel_associative_scan(gates: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
    """Blelloch-style parallel prefix scan for first-order linear recurrences:
        h_t = gates_t * h_{t-1} + tokens_t
    Args:
        gates:  (B, L, D, N) multiplicative state-transition factors in (0, 1]
        tokens: (B, L, D, N) additive input terms
    Returns:
        states: (B, L, D, N) hidden states h_1..h_L computed in O(log L) parallel steps.
    """
    L = gates.shape[1]
    num_steps = int(math.ceil(math.log2(max(L, 2))))
    a = gates
    b = tokens
    for step in range(num_steps):
        offset = 1 << step
        if offset >= L:
            break
        a_prev = a[:, :-offset]
        b_prev = b[:, :-offset]
        a_curr = a[:, offset:]
        b_curr = b[:, offset:]
        new_b = a_curr * b_prev + b_curr
        new_a = a_curr * a_prev
        a = torch.cat([a[:, :offset], new_a], dim=1)
        b = torch.cat([b[:, :offset], new_b], dim=1)
    return b


class SelectiveSSM(nn.Module):
    """Mamba-style Selective State-Space (S6) layer with input-dependent (Delta, B, C)
    projections and O(log L) GPU parallel associative scan.

    Exposes standard nn.Linear projections (`in_proj`, `x_proj`, `dt_proj`, `out_proj`)
    so Low-Rank Adaptation (LoRA) can be injected cleanly without custom CUDA compilation.
    """
    def __init__(self, d_model: int = 64, d_state: int = 16, d_conv: int = 4, expand: int = 2):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = d_model * expand
        self.dt_rank = max(8, math.ceil(d_model / 8))

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(
            self.d_inner, self.d_inner, kernel_size=d_conv,
            groups=self.d_inner, padding=d_conv - 1, bias=True
        )
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        # HiPPO / S4D-Real diagonal initialization: A_n = -(n + 1)
        A = torch.arange(1, d_state + 1, dtype=torch.float32).unsqueeze(0).expand(self.d_inner, -1)
        self.A_log = nn.Parameter(torch.log(A.clone()))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

        # Initialize dt bias so softplus(dt_bias) lies in [0.001, 0.1]
        dt = torch.exp(torch.rand(self.d_inner) * (math.log(0.1) - math.log(0.001)) + math.log(0.001))
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        """u: (B, L, d_model) -> (B, L, d_model)"""
        B_sz, L, _ = u.shape
        xz = self.in_proj(u)
        x, z = xz.chunk(2, dim=-1)  # (B, L, d_inner)

        # Causal 1D depthwise convolution
        x_conv = self.conv1d(x.transpose(1, 2))[..., :L].transpose(1, 2)
        x_conv = F.silu(x_conv)

        # Input-dependent selective parameters
        x_dbl = self.x_proj(x_conv)
        dt, B_sel, C_sel = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(self.dt_proj(dt)).clamp(min=1e-4, max=5.0)  # (B, L, d_inner)

        # Zero-order / Euler-discretized selective state transition in float32 for numerical stability
        orig_dtype = u.dtype
        A = -torch.exp(self.A_log.float())  # (d_inner, d_state)
        dt_f = dt.float()
        x_f = x_conv.float()
        B_f = B_sel.float()
        C_f = C_sel.float()

        dA = torch.exp(dt_f.unsqueeze(-1) * A.unsqueeze(0).unsqueeze(0))  # (B, L, d_inner, d_state)
        dBx = (dt_f * x_f).unsqueeze(-1) * B_f.unsqueeze(2)               # (B, L, d_inner, d_state)

        states = parallel_associative_scan(dA, dBx)                        # (B, L, d_inner, d_state)
        y = (states * C_f.unsqueeze(2)).sum(dim=-1) + x_f * self.D.float() # (B, L, d_inner)
        y = y.to(orig_dtype) * F.silu(z)
        return self.out_proj(y)


class BiSSMBlock(nn.Module):
    """Bidirectional Selective State-Space block for fixed-window waveform analysis.
    Processes temporal features forward and backward so both pre-event noise and later
    S-wave arrivals inform P/S onset localization.
    """
    def __init__(self, d_model: int = 64, d_state: int = 16, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.fwd_ssm = SelectiveSSM(d_model=d_model, d_state=d_state, d_conv=4, expand=2)
        self.bwd_ssm = SelectiveSSM(d_model=d_model, d_state=d_state, d_conv=4, expand=2)
        self.merge = nn.Linear(d_model * 2, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, C, L) -> (B, C, L)"""
        seq = x.transpose(1, 2)  # (B, L, C)
        h = self.norm(seq)
        y_fwd = self.fwd_ssm(h)
        y_bwd = torch.flip(self.bwd_ssm(torch.flip(h, dims=[1])), dims=[1])
        y = self.merge(torch.cat([y_fwd, y_bwd], dim=-1))
        return (seq + self.drop(y)).transpose(1, 2)


class DilatedCNNBlock(nn.Module):
    """Matched convolutional residual block with multi-dilation depthwise-separable convolutions."""
    def __init__(self, d_model: int = 64, dilation: int = 1, dropout: float = 0.1):
        super().__init__()
        pad = 3 * dilation
        self.net = nn.Sequential(
            nn.GroupNorm(8, d_model),
            nn.Conv1d(d_model, d_model * 2, kernel_size=7, padding=pad, dilation=dilation, groups=d_model),
            nn.GELU(),
            nn.Conv1d(d_model * 2, d_model * 2, kernel_size=1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(d_model * 2, d_model, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class ConvStage(nn.Module):
    def __init__(self, c_in: int, c_out: int, kernel_size: int = 7, stride: int = 2):
        super().__init__()
        pad = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv1d(c_in, c_out, kernel_size=kernel_size, stride=stride, padding=pad, padding_mode="replicate"),
            nn.GroupNorm(8, c_out),
            nn.GELU(),
            nn.Conv1d(c_out, c_out, kernel_size=5, stride=1, padding=2, padding_mode="replicate"),
            nn.GroupNorm(8, c_out),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UpStage(nn.Module):
    def __init__(self, c_in: int, c_skip: int, c_out: int):
        super().__init__()
        self.fuse = nn.Sequential(
            nn.Conv1d(c_in + c_skip, c_out, kernel_size=5, padding=2, padding_mode="replicate"),
            nn.GroupNorm(8, c_out),
            nn.GELU(),
            nn.Conv1d(c_out, c_out, kernel_size=5, padding=2, padding_mode="replicate"),
            nn.GroupNorm(8, c_out),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        up = F.interpolate(x, size=skip.shape[-1], mode="linear", align_corners=False)
        return self.fuse(torch.cat([up, skip], dim=1))


class SeismicEncoder(nn.Module):
    """Multi-scale 1D convolutional stem + temporal sequence bottleneck (BiSSM or Matched CNN)."""
    def __init__(self, backend: str = "ssm", d_model: int = 64, n_layers: int = 3, dropout: float = 0.1):
        super().__init__()
        assert backend in ("ssm", "cnn"), f"Unsupported backend: {backend}"
        self.backend = backend
        self.d_model = d_model
        self.stem0 = nn.Sequential(
            nn.Conv1d(3, 24, kernel_size=7, stride=1, padding=3, padding_mode="replicate"),
            nn.GroupNorm(8, 24),
            nn.GELU(),
        )                                                 # (B, 24, 6000)
        self.stage1 = ConvStage(24, 32, stride=2)         # (B, 32, 3000)
        self.stage2 = ConvStage(32, 48, stride=4)         # (B, 48, 750)
        self.stage3 = ConvStage(48, d_model, stride=2)    # (B, 64, 375)

        if backend == "ssm":
            self.blocks = nn.ModuleList([
                BiSSMBlock(d_model=d_model, d_state=16, dropout=dropout)
                for _ in range(n_layers)
            ])
        else:
            dilations = [1, 2, 4, 8]
            self.blocks = nn.ModuleList([
                DilatedCNNBlock(d_model=d_model, dilation=dilations[i % len(dilations)], dropout=dropout)
                for i in range(n_layers + 1)  # +1 dilated residual block (253.6K total params)
            ])

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        s0 = self.stem0(x)        # 6000
        s1 = self.stage1(s0)      # 3000
        s2 = self.stage2(s1)      # 750
        z = self.stage3(s2)       # 375
        for blk in self.blocks:
            z = blk(z)
        return z, [s0, s1, s2]


class SeisBackbonePicker(nn.Module):
    """Joint Seismic Event Detector and Sample-Level P/S Phase Picker (`SeisSSM` / `SeisCNN`)."""
    def __init__(self, backend: str = "ssm", d_model: int = 64, n_layers: int = 3, dropout: float = 0.1):
        super().__init__()
        self.backend = backend
        self.encoder = SeismicEncoder(backend=backend, d_model=d_model, n_layers=n_layers, dropout=dropout)
        self.up2 = UpStage(d_model, 48, 48)
        self.up1 = UpStage(48, 32, 32)
        self.up0 = UpStage(32, 24, 24)
        self.phase_head = nn.Sequential(
            nn.Conv1d(24, 24, kernel_size=5, padding=2, padding_mode="replicate"),
            nn.GELU(),
            nn.Conv1d(24, 3, kernel_size=1),
        )
        # Attentive + max/mean pooling window-level earthquake detector
        self.attn_pool = nn.Linear(d_model, 1)
        self.event_head = nn.Sequential(
            nn.Linear(d_model * 2, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z, (s0, s1, s2) = self.encoder(x)
        d2 = self.up2(z, s2)
        d1 = self.up1(d2, s1)
        d0 = self.up0(d1, s0)
        phase_logits = self.phase_head(d0)  # (B, 3, L)

        z_t = z.transpose(1, 2)             # (B, L_b, d_model)
        w = torch.softmax(self.attn_pool(z_t), dim=1)
        pooled_attn = (z_t * w).sum(dim=1)
        pooled_max = z.amax(dim=-1)
        event_logit = self.event_head(torch.cat([pooled_attn, pooled_max], dim=-1)).squeeze(-1)
        return event_logit, phase_logits


class SSLMaskedReconstructor(nn.Module):
    """Self-supervised masked-segment waveform reconstructor.
    Pretrains the encoder (`SeismicEncoder`) on unlabeled STEAD training waveforms ONLY.
    Note: Skip `s0` at full resolution is intentionally excluded from reconstruction so
    masked segments must be inferred through temporal context in `encoder.blocks` rather
    than trivially copied from local stem features.
    """
    def __init__(self, backend: str = "ssm", d_model: int = 64, n_layers: int = 3, dropout: float = 0.1):
        super().__init__()
        self.encoder = SeismicEncoder(backend=backend, d_model=d_model, n_layers=n_layers, dropout=dropout)
        self.recon_decoder = nn.Sequential(
            nn.Conv1d(d_model, 48, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Upsample(scale_factor=4, mode="linear", align_corners=False),
            nn.Conv1d(48, 32, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Upsample(scale_factor=4, mode="linear", align_corners=False),
            nn.Conv1d(32, 3, kernel_size=5, padding=2),
        )

    def forward(self, x_corrupted: torch.Tensor) -> torch.Tensor:
        z, _ = self.encoder(x_corrupted)
        pred = self.recon_decoder(z)
        if pred.shape[-1] != x_corrupted.shape[-1]:
            pred = F.interpolate(pred, size=x_corrupted.shape[-1], mode="linear", align_corners=False)
        return pred


class PhaseNetBaseline(nn.Module):
    """Supervised 1D U-Net baseline inspired by PhaseNet (Zhu & Beroza, 2019) with an auxiliary
    detection head so it can be trained and evaluated fairly on the exact same STEAD_10K split.
    """
    def __init__(self, base_ch: int = 24):
        super().__init__()
        c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 3, base_ch * 4
        self.enc1 = ConvStage(3, c1, kernel_size=7, stride=1)
        self.enc2 = ConvStage(c1, c2, kernel_size=7, stride=4)
        self.enc3 = ConvStage(c2, c3, kernel_size=7, stride=4)
        self.enc4 = ConvStage(c3, c4, kernel_size=7, stride=4)
        self.bottleneck = ConvStage(c4, c4, kernel_size=7, stride=2)

        self.dec4 = UpStage(c4, c4, c3)
        self.dec3 = UpStage(c3, c3, c2)
        self.dec2 = UpStage(c2, c2, c1)
        self.dec1 = UpStage(c1, c1, c1)
        self.phase_head = nn.Conv1d(c1, 3, kernel_size=1)
        self.event_head = nn.Sequential(
            nn.Linear(c4 * 2, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        b = self.bottleneck(e4)
        d4 = self.dec4(b, e4)
        d3 = self.dec3(d4, e3)
        d2 = self.dec2(d3, e2)
        d1 = self.dec1(d2, e1)
        phase_logits = self.phase_head(d1)
        ev_feat = torch.cat([b.mean(dim=-1), b.amax(dim=-1)], dim=-1)
        event_logit = self.event_head(ev_feat).squeeze(-1)
        return event_logit, phase_logits


class LoRALinear(nn.Module):
    """Low-Rank Adaptation wrapper: y = W_0 x + (alpha / r) * B(A(x)), with W_0 frozen."""
    def __init__(self, base_linear: nn.Linear, rank: int = 8, alpha: float = 16.0, dropout: float = 0.05):
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad = False
        dev = base_linear.weight.device
        dt = base_linear.weight.dtype
        self.rank = rank
        self.scaling = alpha / float(rank)
        self.lora_drop = nn.Dropout(dropout)
        self.lora_A = nn.Parameter(torch.empty(rank, base_linear.in_features, device=dev, dtype=dt))
        self.lora_B = nn.Parameter(torch.zeros(base_linear.out_features, rank, device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_out = F.linear(F.linear(self.lora_drop(x), self.lora_A), self.lora_B) * self.scaling
        return base_out + lora_out


def apply_lora_to_ssm(
    model: SeisBackbonePicker,
    rank: int = 8,
    alpha: float = 16.0,
    train_norm: bool = True,
) -> SeisBackbonePicker:
    """Freezes the entire encoder and decoder, injects LoRA adapters into all SelectiveSSM
    projection layers (`in_proj`, `x_proj`, `dt_proj`, `out_proj`, and `merge`), and leaves
    only LoRA weights + task heads (`phase_head`, `attn_pool`, `event_head`) trainable.
    """
    for p in model.parameters():
        p.requires_grad = False

    for blk in model.encoder.blocks:
        if isinstance(blk, BiSSMBlock):
            for ssm in (blk.fwd_ssm, blk.bwd_ssm):
                ssm.in_proj = LoRALinear(ssm.in_proj, rank=rank, alpha=alpha)
                ssm.x_proj = LoRALinear(ssm.x_proj, rank=rank, alpha=alpha)
                ssm.dt_proj = LoRALinear(ssm.dt_proj, rank=rank, alpha=alpha)
                ssm.out_proj = LoRALinear(ssm.out_proj, rank=rank, alpha=alpha)
            blk.merge = LoRALinear(blk.merge, rank=rank, alpha=alpha)
            if train_norm:
                for p in blk.norm.parameters():
                    p.requires_grad = True

    for head in (model.phase_head, model.attn_pool, model.event_head):
        for p in head.parameters():
            p.requires_grad = True

    return model


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
