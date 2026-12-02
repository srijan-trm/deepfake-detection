"""v2 Single-stream (A, B) and Dual-stream (C-late, C-resid, C-early) models.

Every model takes (d, e, r=None) and returns a dict with:
  - logit:       (B, 1) primary binary real/fake logit
  - logits_3:    (B, 3) auxiliary 3-class logits (REAL, ENHANCED-REAL, FAKE)
  - aux_d_logit, aux_d_3, aux_e_logit, aux_e_3 (for C-late / C-resid when use_aux_heads=True)
"""

from __future__ import annotations

import json
import time
from typing import Any

import timm
import torch
import torch.nn as nn
from torch.utils.flop_counter import FlopCounterMode


class DualOutputHead(nn.Module):
    """Shared MLP trunk producing primary binary logit and auxiliary 3-class logits."""

    def __init__(self, in_dim: int, hidden_dim: int = 256, dropout: float = 0.3) -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.bin_head = nn.Linear(hidden_dim, 1)
        self.cls3_head = nn.Linear(hidden_dim, 3)

    def forward(self, feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(feat)
        return self.bin_head(h), self.cls3_head(h)


class SmallResidualEncoder(nn.Module):
    """Lightweight CNN encoding the scaled residual r = e - d."""

    def __init__(self, in_ch: int = 3, out_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
            nn.Conv2d(128, out_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_dim),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.out_dim = out_dim

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        return self.net(r)


def inflate_first_conv_6ch(encoder: nn.Module) -> nn.Module:
    """Inflate the 3-channel first conv stem of a timm backbone to 6 channels (0.5x pretrained weights each)."""
    if hasattr(encoder, "conv_stem") and isinstance(encoder.conv_stem, nn.Conv2d):
        old: nn.Conv2d = encoder.conv_stem
        new = nn.Conv2d(
            6,
            old.out_channels,
            kernel_size=old.kernel_size,
            stride=old.stride,
            padding=old.padding,
            dilation=old.dilation,
            groups=old.groups,
            bias=(old.bias is not None),
        )
        with torch.no_grad():
            new.weight[:, :3].copy_(old.weight * 0.5)
            new.weight[:, 3:].copy_(old.weight * 0.5)
            if old.bias is not None and new.bias is not None:
                new.bias.copy_(old.bias)
        encoder.conv_stem = new
        return encoder

    if hasattr(encoder, "conv1") and isinstance(encoder.conv1, nn.Conv2d):
        old = encoder.conv1
        new = nn.Conv2d(
            6,
            old.out_channels,
            kernel_size=old.kernel_size,
            stride=old.stride,
            padding=old.padding,
            bias=(old.bias is not None),
        )
        with torch.no_grad():
            new.weight[:, :3].copy_(old.weight * 0.5)
            new.weight[:, 3:].copy_(old.weight * 0.5)
            if old.bias is not None and new.bias is not None:
                new.bias.copy_(old.bias)
        encoder.conv1 = new
        return encoder

    raise ValueError("Unsupported backbone structure for 6-channel inflation")


class SingleStreamModel(nn.Module):
    """Model A (stream='d') or Model B (stream='e')."""

    def __init__(
        self,
        stream: str,
        backbone_name: str = "efficientnet_b0",
        pretrained: bool = True,
        head_hidden: int = 256,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        if stream not in ("d", "e"):
            raise ValueError(f"stream must be 'd' or 'e', got {stream}")
        self.arch = "A" if stream == "d" else "B"
        self.stream = stream
        self.fusion = "single"
        self.encoder = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0)
        self.head = DualOutputHead(self.encoder.num_features, hidden_dim=head_hidden, dropout=dropout)

    def forward(
        self,
        d: torch.Tensor,
        e: torch.Tensor,
        r: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        x = d if self.stream == "d" else e
        feat = self.encoder(x)
        logit, logits_3 = self.head(feat)
        return {
            "logit": logit,
            "logits_3": logits_3,
            "aux_d_logit": None,
            "aux_d_3": None,
            "aux_e_logit": None,
            "aux_e_3": None,
        }


class DualStreamModel(nn.Module):
    """Model C with fusion in {'late', 'resid', 'early'}, optional shared encoder, aux heads, and stream dropout."""

    def __init__(
        self,
        fusion: str = "late",
        backbone_name: str = "efficientnet_b0",
        pretrained: bool = True,
        share_encoder: bool = False,
        use_aux_heads: bool = True,
        stream_dropout: float = 0.15,
        head_hidden: int = 256,
        dropout: float = 0.3,
        resid_dim: int = 256,
        resid_scale: float = 5.0,
    ) -> None:
        super().__init__()
        if fusion not in ("late", "resid", "early"):
            raise ValueError(f"Unsupported fusion variant: {fusion}")
        self.arch = "C"
        self.fusion = fusion
        self.share_encoder = share_encoder
        self.use_aux_heads = bool(use_aux_heads and fusion != "early")
        self.stream_dropout = float(stream_dropout if fusion != "early" else 0.0)
        self.resid_scale = float(resid_scale)

        if fusion == "early":
            base = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0)
            self.encoder = inflate_first_conv_6ch(base)
            nf = self.encoder.num_features
            self.head = DualOutputHead(nf, hidden_dim=head_hidden, dropout=dropout)
            return

        self.encoder_d = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0)
        self.encoder_e = self.encoder_d if share_encoder else timm.create_model(backbone_name, pretrained=pretrained, num_classes=0)
        nf = self.encoder_d.num_features

        self.drop_token_d = nn.Parameter(torch.empty(1, nf))
        self.drop_token_e = nn.Parameter(torch.empty(1, nf))
        nn.init.normal_(self.drop_token_d, std=0.02)
        nn.init.normal_(self.drop_token_e, std=0.02)

        if self.use_aux_heads:
            self.aux_head_d = DualOutputHead(nf, hidden_dim=128, dropout=dropout)
            self.aux_head_e = DualOutputHead(nf, hidden_dim=128, dropout=dropout)
        else:
            self.aux_head_d = None
            self.aux_head_e = None

        fuse_dim = nf * 3
        if fusion == "resid":
            self.resid_encoder = SmallResidualEncoder(3, out_dim=resid_dim)
            fuse_dim += resid_dim
        else:
            self.resid_encoder = None

        self.head = DualOutputHead(fuse_dim, hidden_dim=head_hidden, dropout=dropout)

    def apply_stream_dropout(
        self,
        f_d: torch.Tensor,
        f_e: torch.Tensor,
        force_active: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Replace at most ONE stream's feature per sample with a learned token (never both)."""
        bsz = f_d.size(0)
        device = f_d.device
        drop_d = torch.zeros(bsz, dtype=torch.bool, device=device)
        drop_e = torch.zeros(bsz, dtype=torch.bool, device=device)

        if (self.training or force_active) and self.stream_dropout > 0.0:
            probs = torch.rand(bsz, device=device)
            half_p = 0.5 * self.stream_dropout
            drop_d = probs < half_p
            drop_e = (probs >= half_p) & (probs < self.stream_dropout)

            tok_d = self.drop_token_d.to(dtype=f_d.dtype, device=device).expand(bsz, -1)
            tok_e = self.drop_token_e.to(dtype=f_e.dtype, device=device).expand(bsz, -1)
            f_d = torch.where(drop_d.unsqueeze(1), tok_d, f_d)
            f_e = torch.where(drop_e.unsqueeze(1), tok_e, f_e)

        return f_d, f_e, drop_d, drop_e

    def encode_streams(
        self,
        d: torch.Tensor,
        e: torch.Tensor,
        r: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Extract stream embeddings (f_d, f_e, f_r) for late/resid fusion."""
        if self.fusion == "early":
            raise RuntimeError("encode_streams is not applicable to early fusion")
        f_d = self.encoder_d(d)
        f_e = self.encoder_e(e)
        f_r = None
        if self.resid_encoder is not None:
            if r is None:
                r = torch.clamp((e - d) * self.resid_scale, -1.0, 1.0)
            f_r = self.resid_encoder(r)
        return f_d, f_e, f_r

    def fuse_from_features(
        self,
        f_d: torch.Tensor,
        f_e: torch.Tensor,
        f_r: torch.Tensor | None = None,
        use_stream_dropout: bool = True,
    ) -> dict[str, torch.Tensor | None]:
        """Compute aux logits (before dropout) and fused logits (after optional stream dropout)."""
        aux_d_logit, aux_d_3 = self.aux_head_d(f_d) if self.aux_head_d is not None else (None, None)
        aux_e_logit, aux_e_3 = self.aux_head_e(f_e) if self.aux_head_e is not None else (None, None)

        if use_stream_dropout:
            f_d_f, f_e_f, _, _ = self.apply_stream_dropout(f_d, f_e)
        else:
            f_d_f, f_e_f = f_d, f_e

        parts = [f_d_f, f_e_f, torch.abs(f_d_f - f_e_f)]
        if f_r is not None:
            parts.append(f_r)
        fused = torch.cat(parts, dim=1)
        logit, logits_3 = self.head(fused)
        return {
            "logit": logit,
            "logits_3": logits_3,
            "aux_d_logit": aux_d_logit,
            "aux_d_3": aux_d_3,
            "aux_e_logit": aux_e_logit,
            "aux_e_3": aux_e_3,
        }

    def forward(
        self,
        d: torch.Tensor,
        e: torch.Tensor,
        r: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        if self.fusion == "early":
            x6 = torch.cat([d, e], dim=1)
            feat = self.encoder(x6)
            logit, logits_3 = self.head(feat)
            return {
                "logit": logit,
                "logits_3": logits_3,
                "aux_d_logit": None,
                "aux_d_3": None,
                "aux_e_logit": None,
                "aux_e_3": None,
            }
        f_d, f_e, f_r = self.encode_streams(d, e, r)
        return self.fuse_from_features(f_d, f_e, f_r, use_stream_dropout=True)


def build_v2_model(
    arch: str,
    fusion: str = "late",
    backbone: str = "efficientnet_b0",
    pretrained: bool = True,
    share_encoder: bool = False,
    use_aux_heads: bool = True,
    stream_dropout: float = 0.15,
    head_hidden: int = 256,
    dropout: float = 0.3,
) -> nn.Module:
    """Factory for v2 models A, B, and C (late/resid/early)."""
    arch_u = arch.upper()
    if arch_u == "A":
        return SingleStreamModel("d", backbone_name=backbone, pretrained=pretrained, head_hidden=head_hidden, dropout=dropout)
    if arch_u == "B":
        return SingleStreamModel("e", backbone_name=backbone, pretrained=pretrained, head_hidden=head_hidden, dropout=dropout)
    if arch_u == "C":
        return DualStreamModel(
            fusion=fusion,
            backbone_name=backbone,
            pretrained=pretrained,
            share_encoder=share_encoder,
            use_aux_heads=use_aux_heads,
            stream_dropout=stream_dropout,
            head_hidden=head_hidden,
            dropout=dropout,
        )
    raise ValueError(f"Unknown model arch: {arch}")


def count_parameters(model: nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_params": int(total), "trainable_params": int(trainable)}


def profile_model_cost(
    model: nn.Module,
    device: torch.device,
    batch_size: int = 16,
    warmup: int = 3,
    iters: int = 10,
) -> dict[str, Any]:
    """Measure parameter counts, single-sample GFLOPs, and inference latency."""
    model = model.to(device).eval()
    params = count_parameters(model)

    # FLOPs on batch=1 in eval mode
    d1 = torch.randn(1, 3, 224, 224, device=device)
    e1 = torch.randn(1, 3, 224, 224, device=device)
    r1 = torch.randn(1, 3, 224, 224, device=device)
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        _ = model(d1, e1, r1)
    gflops_bs1 = fc.get_total_flops() / 1e9

    db = torch.randn(batch_size, 3, 224, 224, device=device)
    eb = torch.randn(batch_size, 3, 224, 224, device=device)
    rb = torch.randn(batch_size, 3, 224, 224, device=device)
    use_amp = device.type == "cuda"

    with torch.no_grad():
        for _ in range(warmup):
            with torch.amp.autocast("cuda", enabled=use_amp):
                _ = model(db, eb, rb)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            with torch.amp.autocast("cuda", enabled=use_amp):
                _ = model(db, eb, rb)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

    ms_per_batch = (elapsed / iters) * 1000.0
    ms_per_sample = ms_per_batch / batch_size
    return {
        **params,
        "gflops_bs1": round(gflops_bs1, 4),
        "batch_size": batch_size,
        "latency_ms_per_batch": round(ms_per_batch, 3),
        "latency_ms_per_sample": round(ms_per_sample, 4),
    }


def profile_all_variants(device: torch.device | None = None, batch_size: int = 16) -> dict[str, dict[str, Any]]:
    """Profile A, B, C-late, C-resid, C-early, C-late-shared, and param-matched A (efficientnet_b2)."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    specs = {
        "A_effnet_b0": dict(arch="A", backbone="efficientnet_b0"),
        "B_effnet_b0": dict(arch="B", backbone="efficientnet_b0"),
        "C_late_sep": dict(arch="C", fusion="late", backbone="efficientnet_b0", share_encoder=False),
        "C_resid_sep": dict(arch="C", fusion="resid", backbone="efficientnet_b0", share_encoder=False),
        "C_early": dict(arch="C", fusion="early", backbone="efficientnet_b0"),
        "C_late_shared": dict(arch="C", fusion="late", backbone="efficientnet_b0", share_encoder=True),
        "A_param_matched_b2": dict(arch="A", backbone="efficientnet_b2"),
    }
    report: dict[str, dict[str, Any]] = {}
    for name, kw in specs.items():
        m = build_v2_model(pretrained=False, **kw)
        report[name] = profile_model_cost(m, device=device, batch_size=batch_size)
        del m
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return report


if __name__ == "__main__":
    rep = profile_all_variants()
    print(json.dumps(rep, indent=2))
