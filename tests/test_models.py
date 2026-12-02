"""Tests for src/models.py: forward shapes, param counts, 6-ch inflation, and stream dropout."""

from __future__ import annotations

import torch

from src.models import DualStreamModel, build_v2_model, count_parameters


def test_forward_shapes_and_param_counts() -> None:
    d = torch.randn(4, 3, 224, 224)
    e = torch.randn(4, 3, 224, 224)
    r = torch.randn(4, 3, 224, 224)

    configs = [
        ("A", dict(arch="A", backbone="efficientnet_b0")),
        ("B", dict(arch="B", backbone="efficientnet_b0")),
        ("C-late", dict(arch="C", fusion="late", share_encoder=False)),
        ("C-resid", dict(arch="C", fusion="resid", share_encoder=False)),
        ("C-early", dict(arch="C", fusion="early")),
        ("C-late-shared", dict(arch="C", fusion="late", share_encoder=True)),
        ("A-b2", dict(arch="A", backbone="efficientnet_b2")),
    ]

    for name, kw in configs:
        m = build_v2_model(pretrained=False, **kw)
        m.train()
        out = m(d, e, r)
        assert out["logit"].shape == (4, 1), f"{name} logit shape mismatch"
        assert out["logits_3"].shape == (4, 3), f"{name} logits_3 shape mismatch"
        if kw.get("arch") == "C" and kw.get("fusion") != "early":
            assert out["aux_d_logit"].shape == (4, 1)
            assert out["aux_d_3"].shape == (4, 3)
            assert out["aux_e_logit"].shape == (4, 1)
            assert out["aux_e_3"].shape == (4, 3)
        else:
            assert out["aux_d_logit"] is None
            assert out["aux_e_logit"] is None

        counts = count_parameters(m)
        assert counts["total_params"] > 0 and counts["trainable_params"] == counts["total_params"]
        print(f"{name:<15} total_params={counts['total_params']:,}")

    c_sep = build_v2_model("C", fusion="late", pretrained=False, share_encoder=False)
    c_shr = build_v2_model("C", fusion="late", pretrained=False, share_encoder=True)
    assert c_sep.encoder_d is not c_sep.encoder_e
    assert c_shr.encoder_d is c_shr.encoder_e


def test_stream_dropout_never_drops_both() -> None:
    torch.manual_seed(42)
    m = DualStreamModel(fusion="late", pretrained=False, stream_dropout=0.15)
    m.train()

    f_d = torch.ones(2000, m.encoder_d.num_features)
    f_e = torch.ones(2000, m.encoder_e.num_features) * 2.0
    fd_out, fe_out, drop_d, drop_e = m.apply_stream_dropout(f_d, f_e, force_active=True)

    assert not torch.any(drop_d & drop_e), "Stream dropout dropped both streams!"
    rate_d = float(drop_d.float().mean().item())
    rate_e = float(drop_e.float().mean().item())
    assert 0.04 < rate_d < 0.12, f"Unexpected drop_d rate: {rate_d}"
    assert 0.04 < rate_e < 0.12, f"Unexpected drop_e rate: {rate_e}"

    # Dropped samples receive learned token, kept samples keep original feature
    if drop_d.any():
        assert torch.allclose(fd_out[drop_d][0], m.drop_token_d[0])
    if (~drop_d).any():
        assert torch.allclose(fd_out[~drop_d], f_d[~drop_d])
    if drop_e.any():
        assert torch.allclose(fe_out[drop_e][0], m.drop_token_e[0])


def test_early_fusion_6ch_conv_stem() -> None:
    m = build_v2_model("C", fusion="early", pretrained=False)
    assert m.encoder.conv_stem.in_channels == 6
    x = torch.randn(2, 3, 224, 224)
    out = m(x, x)
    assert out["logit"].shape == (2, 1)
