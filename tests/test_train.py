"""Unit tests for Phase 5 training helpers (loss, video aggregation, C variant selection)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from scripts.train import aggregate_video_logits, compute_v2_loss, select_best_c
from src.models import build_v2_model


def test_compute_v2_loss_includes_aux_heads() -> None:
    d = torch.randn(4, 3, 224, 224)
    e = torch.randn(4, 3, 224, 224)
    y = torch.tensor([0.0, 1.0, 0.0, 1.0])
    c3 = torch.tensor([0, 2, 1, 2])

    m_a = build_v2_model("A", pretrained=False)
    out_a = m_a(d, e)
    loss_a = compute_v2_loss(out_a, y, c3)
    assert torch.isfinite(loss_a) and loss_a.item() > 0

    m_c = build_v2_model("C", fusion="late", pretrained=False, use_aux_heads=True)
    out_c = m_c(d, e)
    loss_c = compute_v2_loss(out_c, y, c3)
    assert torch.isfinite(loss_c) and loss_c.item() > 0


def test_aggregate_video_logits_separates_u_conditions() -> None:
    df = pd.DataFrame(
        [
            {"video_id": "v1", "pair_id": "p1", "label": "REAL", "class3": "REAL", "u": 0, "severity": "mild"},
            {"video_id": "v1", "pair_id": "p1", "label": "REAL", "class3": "REAL", "u": 0, "severity": "mild"},
            {"video_id": "v1", "pair_id": "p1", "label": "REAL", "class3": "ENHANCED-REAL", "u": 1, "severity": "mild"},
            {"video_id": "v1", "pair_id": "p1", "label": "REAL", "class3": "ENHANCED-REAL", "u": 1, "severity": "mild"},
        ]
    )
    logits = np.array([-2.0, 0.0, 1.0, 3.0])
    logits_3 = np.zeros((4, 3))
    agg = aggregate_video_logits(df, logits, logits_3, agg="mean")
    assert len(agg) == 2
    assert set(agg["u"].tolist()) == {0, 1}
    assert np.isclose(agg[agg["u"] == 0]["logit"].iloc[0], -1.0)
    assert np.isclose(agg[agg["u"] == 1]["logit"].iloc[0], 2.0)


def test_select_best_c() -> None:
    cands = [
        {
            "run_name": "Model_C_late_seed0",
            "fusion": "late",
            "best_val_video_auc": 0.9200,
            "best_val_metrics": {"val_enh_gap_05": 0.05, "val_fpr_real_u0_05": 0.1, "val_fpr_real_u1_05": 0.15, "val_video_cls3_acc": 0.8},
        },
        {
            "run_name": "Model_C_resid_seed0",
            "fusion": "resid",
            "best_val_video_auc": 0.9350,
            "best_val_metrics": {"val_enh_gap_05": 0.02, "val_fpr_real_u0_05": 0.1, "val_fpr_real_u1_05": 0.12, "val_video_cls3_acc": 0.82},
        },
    ]
    sel = select_best_c(cands)
    assert sel["chosen_fusion"] == "resid"
