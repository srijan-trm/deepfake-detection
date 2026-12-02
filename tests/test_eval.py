"""Unit tests for Phase 6 metrics, pair-level bootstrap, and eval_final lock enforcement."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score

from scripts.eval_final import check_and_acquire_lock
from src.eval_metrics import (
    compute_binary_metrics,
    pair_bootstrap_ci,
    paired_auc_diff_bootstrap,
    sample_bootstrap_pairs,
)


def test_metrics_match_sklearn_on_toy_data() -> None:
    y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    probs = np.array([0.05, 0.12, 0.25, 0.60, 0.18, 0.45, 0.72, 0.88, 0.91, 0.99])
    tau = 0.50

    m = compute_binary_metrics(y, probs, threshold=tau)
    assert np.isclose(m["auc"], roc_auc_score(y, probs), atol=1e-6)
    assert np.isclose(m["ap"], average_precision_score(y, probs), atol=1e-6)
    assert np.isclose(m["acc"], accuracy_score(y, (probs >= tau).astype(int)), atol=1e-6)
    assert 0.0 <= m["eer"] <= 1.0
    assert 0.0 <= m["fpr_at_tpr95"] <= 1.0
    assert 0.0 <= m["tpr_at_fpr1pct"] <= 1.0


def test_pair_bootstrap_and_paired_diff_identical_samples() -> None:
    rows = []
    for p in range(10):
        for u in (0, 1):
            rows.append({"video_id": f"r_{p}", "pair_id": f"pair_{p}", "y": 0, "u": u, "prob": 0.15 + 0.01 * p})
            rows.append({"video_id": f"f_{p}", "pair_id": f"pair_{p}", "y": 1, "u": u, "prob": 0.85 - 0.01 * p})
    vdf1 = pd.DataFrame(rows)
    vdf2 = vdf1.copy()
    vdf2["prob"] = np.clip(vdf1["prob"] - 0.05 * (vdf1["y"] == 1), 0.01, 0.99)

    boot = sample_bootstrap_pairs(vdf1["pair_id"].to_numpy(), n_boot=100, seed=7)
    ci = pair_bootstrap_ci(vdf1, threshold=0.5, boot_pairs=boot)
    assert ci["auc_ci95"][0] <= ci["auc_ci95"][1]
    diff = paired_auc_diff_bootstrap(vdf1, vdf2, boot)
    assert diff["ci95"][0] <= diff["diff"] <= diff["ci95"][1]


def test_eval_final_refuses_second_run(tmp_path: Path) -> None:
    lock_file = tmp_path / "test_eval.lock"
    audit_log = tmp_path / "test_eval_audit.log"

    # First run succeeds
    rec1 = check_and_acquire_lock(lock_file, audit_log, config_hash="abc123", force=False, force_reason=None)
    assert lock_file.is_file()
    assert rec1["forced"] is False

    # Second run without --force must refuse
    with pytest.raises(SystemExit):
        check_and_acquire_lock(lock_file, audit_log, config_hash="abc123", force=False, force_reason=None)

    # --force without --force-reason must also refuse
    with pytest.raises(SystemExit):
        check_and_acquire_lock(lock_file, audit_log, config_hash="abc123", force=True, force_reason="")

    # --force with explicit reason succeeds and logs audit record
    rec2 = check_and_acquire_lock(lock_file, audit_log, config_hash="abc123", force=True, force_reason="unit test override")
    assert rec2["forced"] is True
    assert rec2["force_reason"] == "unit test override"
    lines = audit_log.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[1])["force_reason"] == "unit test override"
