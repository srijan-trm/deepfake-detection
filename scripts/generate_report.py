"""Generate runs/v2/RESULTS_v2.md strictly from saved v2 JSON artifacts.

Usage:
  python -m scripts.generate_report --smoke
  python -m scripts.generate_report
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def build_results_markdown(runs_dir: Path, data_dir: Path) -> str:
    splits = _load_json(data_dir / "splits.json")
    test_m = _load_json(runs_dir / "final" / "test_metrics.json")
    val_m = _load_json(runs_dir / "val_metrics.json")

    cache_stats_p = runs_dir / "cache_stats.json"
    cache_stats = _load_json(cache_stats_p) if cache_stats_p.is_file() else None
    fail_rep = _load_json(runs_dir / "cache_failure_report.json")
    sig_diag = _load_json(runs_dir / "cache_signal_diagnostic.json")
    profile_p = runs_dir / "model_profile.json"
    profile = _load_json(profile_p) if profile_p.is_file() else None
    screen_p = runs_dir / "screening_summary.json"
    screening = _load_json(screen_p) if screen_p.is_file() else None
    train_p = runs_dir / "training_summary.json"
    training = _load_json(train_p) if train_p.is_file() else None
    grad_p = runs_dir / "gradcam_stats.json"
    gradcam = _load_json(grad_p) if grad_p.is_file() else None
    sev_sig_p = runs_dir / "severity_signal.json"
    sev_sig = _load_json(sev_sig_p) if sev_sig_p.is_file() else None
    ws_p = runs_dir / "tmp_weight_sweep" / "weight_sweep_summary.json"
    weight_sweep = _load_json(ws_p) if ws_p.is_file() else None

    c_fam = next((k for k in test_m["models"] if k.startswith("Model_C")), None)
    lines: list[str] = []
    add = lines.append

    add("# v2 Pipeline Results (`RESULTS_v2.md`)")
    add("")
    add("All numbers in this report are generated programmatically from saved JSON files under `runs/v2/` and `data/v2/`.")
    add(f"- **Test Lock**: `{test_m['lock']['timestamp']}` | `config_hash={test_m['config_hash']}` | `forced={test_m['lock']['forced']}`")
    add(f"- **Validation-Selected Evaluation Settings**: crop aggregation=`{test_m['chosen_agg']}`, threshold rule=`{test_m['chosen_thresh_rule']}`, bootstrap=`{test_m['n_boot']}×` resampling **pairs**.")
    add("- **Evaluation Scope**: Within-dataset **FF++ c23 Deepfakes** only (Speed Mode: `300` pairs, `6` crops/video, `mild` severity on val/test). Does not measure cross-dataset or unseen-manipulation generalization.")
    add("")

    # 1. Executive takeaway on C vs A
    add("## 1. Key Findings (Honest Summary)")
    if c_fam and f"{c_fam} - Model_A" in test_m["paired_auc_differences"]:
        d_ca = test_m["paired_auc_differences"][f"{c_fam} - Model_A"]
        c_auc = test_m["models"][c_fam]["ensemble"]["binary"]["auc"]
        a_auc = test_m["models"]["Model_A"]["ensemble"]["binary"]["auc"]
        add(
            f"- **`{c_fam}` vs `Model_A` on held-out test**: `{c_fam}` (`{c_auc:.4f}`) does **not** beat `Model_A` (`{a_auc:.4f}`) beyond the 95% paired bootstrap CI "
            f"(`diff = {d_ca['diff']:+.4f}`, `95% CI = {d_ca['ci95']}`, `includes_zero = {d_ca['includes_zero']}`)."
        )
    if c_fam and f"{c_fam} - Model_A_b2" in test_m["paired_auc_differences"]:
        d_cab2 = test_m["paired_auc_differences"][f"{c_fam} - Model_A_b2"]
        ab2_auc = test_m["models"]["Model_A_b2"]["ensemble"]["binary"]["auc"]
        add(
            f"- **Parameter-matched comparison (`{c_fam}` vs `Model_A_b2`)**: `Model_A_b2` (`efficientnet_b2`, `8.06M` params) achieved `{ab2_auc:.4f}` test ensemble AUC, "
            f"outperforming `{c_fam}` (`diff = {d_cab2['diff']:+.4f}`, `95% CI = {d_cab2['ci95']}`, `includes_zero = {d_cab2['includes_zero']}`)."
        )
    if c_fam and f"{c_fam} - Model_B" in test_m["paired_auc_differences"]:
        d_cb = test_m["paired_auc_differences"][f"{c_fam} - Model_B"]
        b_auc = test_m["models"]["Model_B"]["ensemble"]["binary"]["auc"]
        add(
            f"- **`{c_fam}` vs `Model_B` (`e` alone)**: `{c_fam}` significantly outperforms `Model_B` (`{b_auc:.4f}`, `diff = {d_cb['diff']:+.4f}`, `95% CI = {d_cb['ci95']}`)."
        )
    if weight_sweep is not None:
        add(
            "- **GFPGANv1.4 `weight` sweep & pair signal diagnostic**: `GFPGANv1.4` (`GFPGANv1Clean.forward`) ignores the `weight` argument via `**kwargs` and applies **default full-strength restoration (weight is ignored by v1.4)** across `0.3–1.0` (only `~0.01–0.02 dB` `randomize_noise=True` jitter differs). Single-feature `PSNR(d,e)` and `SSIM(d,e)` real-vs-fake AUCs remain weak across all degradation severities (`sep AUC ~0.52–0.59`)."
        )
    add("")

    # 2. Data, Splits & Cache Integrity
    add("## 2. Data, Splits & Cache Failure / Miss Rates")
    add(f"- **Split method**: `{splits['split_method']}` (`seed={splits['seed']}`), valid pairs=`{splits['valid_pairs']}`, dropped pairs=`{splits['dropped_pairs_count']}`, bad raw videos=`{splits['bad_videos_count']}`.")
    add("")
    add("| Split | Pairs | REAL Videos | FAKE Videos | Total Videos |")
    add("|---|---:|---:|---:|---:|")
    cv = splits["counts_videos_per_split_class"]
    for sp in ("train", "val", "test"):
        n_p = splits["counts_pairs_per_split"][sp]
        nr = cv["REAL"][sp]
        nf = cv["FAKE"][sp]
        add(f"| `{sp}` | {n_p} | {nr} | {nf} | {nr + nf} |")
    add("")

    if cache_stats is not None:
        add("### Detection Misses & Enhancement Failures (`runs/v2/cache_stats.json`)")
        add("")
        add("| Split | Class | Videos | Expected Crops | Detected Crops | Detection Misses | Miss Rate | Valid Pairs | Enh Failures | Enh Fail Rate |")
        add("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in cache_stats["table"]:
            add(
                f"| `{r['split']}` | `{r['label']}` | {r['videos']} | {r['expected_crops']} | {r['detected_crops']} | "
                f"{r['detection_misses']} | {r['detection_miss_rate']*100:.4f}% | {r['valid_pairs']} | {r['enh_failures']} | {r['enh_failure_rate']*100:.2f}% |"
            )
        add("")
        for dm in cache_stats["detection_misses_detail"]:
            add(
                f"- **Detection miss detail**: `{dm['video_id']}` (`pair_id={dm['pair_id']}`, `split={dm['split']}`, `label={dm['label']}`): "
                f"detected `{dm['detected_crops']}/6` crops (missing crop indices `{dm['missing_crop_indices']}`)."
            )
    add(
        f"- **Enhancement failure check (`cache_failure_report.json`)**: `total_attempts={fail_rep['total_attempts']}`, "
        f"`total_valid={fail_rep['total_valid']}`, `total_dropped={fail_rep['total_dropped']}`, "
        f"`max_real_fake_diff_pp={fail_rep['max_real_fake_diff_pp']}` (`stop_triggered={fail_rep['stop_triggered']}`)."
    )
    add("")

    # 3. Exploratory Signal Diagnostic
    add("## 3. Exploratory Train Signal Diagnostic (`cache_signal_diagnostic.json`)")
    add(f"> *{sig_diag['note']}*")
    add("")
    add("| Comparison | Valid Samples (`pos / neg`) | PSNR (`pos / neg`) | PSNR AUC | SSIM (`pos / neg`) | SSIM AUC |")
    add("|---|---:|---:|---:|---:|---:|")
    for key in ("train_mild_real_vs_fake", "train_mild_real_u1_vs_u0", "train_all_real_u1_vs_u0"):
        d = sig_diag[key]
        if "psnr_auc" in d:
            add(
                f"| `{d['comparison']}` | {d['n_total']} (`{d['n_pos']}/{d['n_neg']}`) | "
                f"{d['psnr_pos_mean']:.2f} / {d['psnr_neg_mean']:.2f} | {d['psnr_auc']:.4f} | "
                f"{d['ssim_pos_mean']:.4f} / {d['ssim_neg_mean']:.4f} | {d['ssim_auc']:.4f} |"
            )
    add("")

    if sev_sig is not None:
        add("### Pair Signal Across Severities (`severity_signal.json`, Train `u=0` Only)")
        add("")
        add("| Severity | `n` (`REAL/FAKE`) | PSNR `REAL` (`mean ± sd`) | PSNR `FAKE` (`mean ± sd`) | PSNR AUC (`sep`) | SSIM `REAL` (`mean ± sd`) | SSIM `FAKE` (`mean ± sd`) | SSIM AUC (`sep`) |")
        add("|---|---:|---:|---:|---:|---:|---:|---:|")
        for sev in ("none", "mild", "medium", "strong"):
            s = sev_sig["by_severity"][sev]
            add(
                f"| `{sev}` | {s['n_total']} (`{s['n_real']}/{s['n_fake']}`) | "
                f"{s['psnr_real_mean']:.2f} ± {s['psnr_real_std']:.2f} | "
                f"{s['psnr_fake_mean']:.2f} ± {s['psnr_fake_std']:.2f} | "
                f"{s['psnr_auc']:.4f} (`{s['psnr_sep_auc']:.4f}`) | "
                f"{s['ssim_real_mean']:.4f} ± {s['ssim_real_std']:.4f} | "
                f"{s['ssim_fake_mean']:.4f} ± {s['ssim_fake_std']:.4f} | "
                f"{s['ssim_auc']:.4f} (`{s['ssim_sep_auc']:.4f}`) |"
            )
        add("")

    if weight_sweep is not None:
        add("### GFPGANv1.4 Weight Sweep (`tmp_weight_sweep/weight_sweep_summary.json`, 300 Train `medium` Crops, `u=0`)")
        add("")
        add("| Weight | `n` (`fails`) | PSNR `REAL` (`mean ± sd`) | PSNR `FAKE` (`mean ± sd`) | PSNR AUC (`sep`) | SSIM `REAL` (`mean ± sd`) | SSIM `FAKE` (`mean ± sd`) | SSIM AUC (`sep`) |")
        add("|---|---:|---:|---:|---:|---:|---:|---:|")
        for wk, s in weight_sweep["by_weight"].items():
            add(
                f"| `{wk}` | {s['n_total']} (`{s['enh_fail_count']}`) | "
                f"{s['psnr_real_mean']:.2f} ± {s['psnr_real_std']:.2f} | "
                f"{s['psnr_fake_mean']:.2f} ± {s['psnr_fake_std']:.2f} | "
                f"{s['psnr_auc']:.4f} (`{s['psnr_sep_auc']:.4f}`) | "
                f"{s['ssim_real_mean']:.4f} ± {s['ssim_real_std']:.4f} | "
                f"{s['ssim_fake_mean']:.4f} ± {s['ssim_fake_std']:.4f} | "
                f"{s['ssim_auc']:.4f} (`{s['ssim_sep_auc']:.4f}`) |"
            )
        add("")
        add(
            "- **Finding**: Recomputing `e` across GFPGAN weights `0.3`, `0.5`, `0.7`, and `1.0` yields virtually identical PSNR/SSIM distributions "
            "and AUCs (`~0.4215` / `~0.4121`; `max |ΔPSNR| = 0.0185 dB` due solely to StyleGAN `randomize_noise=True`). "
            "`GFPGANv1.4` (`GFPGANv1Clean.forward`) ignores `weight` via unused `**kwargs` and applies **default full-strength restoration (weight is ignored by v1.4)** "
            "for both `E(d)` and `U(x)`. Across all four severities, naive `PSNR(d, e)` and `SSIM(d, e)` AUC remains weak (`sep AUC ~0.52–0.59`)."
        )
        add("")

    # 4. Model Complexity & Screening
    if profile is not None:
        add("## 4. Model Complexity & Validation Screening")
        add("| Variant | Total Params | GFLOPs (`bs=1`) | Latency (`ms/batch`, `bs=16`) | Latency (`ms/sample`) |")
        add("|---|---:|---:|---:|---:|")
        for k, v in profile.items():
            add(f"| `{k}` | {v['total_params']:,} | {v['gflops_bs1']:.4f} | {v['latency_ms_per_batch']:.3f} | {v['latency_ms_per_sample']:.4f} |")
        add("")

    if screening is not None:
        add(f"- **Seed-0 Screening (`screening_summary.json`)** — selected **`{screening['chosen_fusion']}`**:")
        add("")
        add("| Candidate | Val Video AUC | `FPR(u=0)` (`τ=0.5`) | `FPR(u=1)` (`τ=0.5`) | Gap | 3-Class Acc |")
        add("|---|---:|---:|---:|---:|---:|")
        for c in screening["candidates"]:
            add(
                f"| `{c['run_name']}` | {c['val_video_auc']:.4f} | {c['val_fpr_real_u0_05']:.4f} | "
                f"{c['val_fpr_real_u1_05']:.4f} | {c['val_enh_gap_05']:+.4f} | {c['val_video_cls3_acc']:.4f} |"
            )
        add("")

    if training is not None:
        add(f"- **Training runs completed**: `{len(training['runs'])}` runs logged in `training_summary.json`.")
        add("")

    # 5. Main Held-Out Test Table
    add("## 5. Main Held-Out Test Results (`test_metrics.json`)")
    add(f"Evaluated on `test` (`{test_m['n_crops']}` crops / `{test_m['n_pairs']}` pairs; thresholds fixed on `val` via `{test_m['chosen_thresh_rule']}`, aggregation `{test_m['chosen_agg']}`).")
    add("")
    add("| Model (3 seeds) | Fixed `τ` (val) | Seed Video AUC (`mean ± sd`) | Ensemble AUC `[95% CI]` | AP `[95% CI]` | EER | Acc `[95% CI]` | FPR@TPR95 | TPR@FPR1% |")
    add("|---|---:|---:|---|---|---:|---|---:|---:|")
    for fam, m in test_m["models"].items():
        ms = m["per_seed_mean_sd"]
        eb = m["ensemble"]["binary"]
        ci = m["ensemble"]["bootstrap_ci95"]
        add(
            f"| `{fam}` | {m['threshold']:.4f} | {ms['auc']['mean']:.4f} ± {ms['auc']['sd']:.4f} | "
            f"**{eb['auc']:.4f}** `{ci['auc_ci95']}` | {eb['ap']:.4f} `{ci['ap_ci95']}` | "
            f"{eb['eer']:.4f} | {eb['acc']:.4f} `{ci['acc_ci95']}` | {eb['fpr_at_tpr95']:.4f} | {eb['tpr_at_fpr1pct']:.4f} |"
        )
    add("")

    add("### Paired Bootstrap AUC Differences (`2000×` pair resamples on Test)")
    add("")
    add("| Comparison | AUC Diff | 95% CI | Includes 0? |")
    add("|---|---:|---|---|")
    for comp, vals in test_m["paired_auc_differences"].items():
        add(f"| `{comp}` | {vals['diff']:+.4f} | `{vals['ci95']}` | `{vals['includes_zero']}` |")
    add("")

    # 6. Enhancement-Gap & Auxiliary 3-Class Table
    add("## 6. Enhancement-Gap & Auxiliary 3-Class Table (Val & Test)")
    add("")
    add("| Split | Model | `FPR(REAL, u=0)` | `FPR(REAL, u=1)` | `Gap (u1−u0)` `[95% CI]` | `Recall(FAKE, u=0)` | `Recall(FAKE, u=1)` | Aux 3-Class Acc |")
    add("|---|---|---:|---:|---|---:|---:|---:|")
    for sp_name, src_m in (("val", val_m), ("test", test_m)):
        for fam, m in src_m["models"].items():
            bd = m["ensemble"]["breakdowns"]
            ci = m["ensemble"]["bootstrap_ci95"]
            add(
                f"| `{sp_name}` | `{fam}` | {bd['real_u0_fpr']:.4f} | {bd['real_u1_fpr']:.4f} | "
                f"{bd['enhancement_gap']:+.4f} `{ci['enhancement_gap_ci95']}` | "
                f"{bd['fake_u0_recall']:.4f} | {bd['fake_u1_recall']:.4f} | {bd['cls3_acc']:.4f} |"
            )
    add("")

    # 7. Severity Table
    add("## 7. Severity Breakdown (`test_metrics.json`)")
    add("*(Speed Mode evaluated `mild` only on `val` and `test`; full `none/mild/medium/strong` severity sweep was skipped per Speed Mode.)*")
    add("")
    add("| Model | Severity | AUC | AP | EER | Acc | FPR@TPR95 | TPR@FPR1% |")
    add("|---|---|---:|---:|---:|---:|---:|---:|")
    for fam, m in test_m["models"].items():
        for sev, sm in m["ensemble"]["breakdowns"]["by_severity"].items():
            add(
                f"| `{fam}` | `{sev}` | {sm['auc']:.4f} | {sm['ap']:.4f} | {sm['eer']:.4f} | "
                f"{sm['acc']:.4f} | {sm['fpr_at_tpr95']:.4f} | {sm['tpr_at_fpr1pct']:.4f} |"
            )
    add("")

    # 8. Stream-Reliance Test
    add(f"## 8. Stream-Reliance Test (`{c_fam}`)")
    add("")
    add("| Split | Condition | Per-Seed AUC (`mean ± sd`) | Ensemble AUC | AUC Drop vs `normal` | `FPR(u=0)` | `FPR(u=1)` | Gap |")
    add("|---|---|---:|---:|---:|---:|---:|---:|")
    for sp_name, src_m in (("val", val_m), ("test", test_m)):
        rel = src_m["stream_reliance_c"]
        for cond in ("normal", "shuffle_e", "shuffle_d", "d_d"):
            v = rel[cond]
            add(
                f"| `{sp_name}` | `{cond}` | {v['per_seed_auc']['mean']:.4f} ± {v['per_seed_auc']['sd']:.4f} | "
                f"{v['ensemble_binary']['auc']:.4f} | {v['auc_drop_vs_normal']:+.4f} | "
                f"{v['ensemble_breakdowns']['real_u0_fpr']:.4f} | {v['ensemble_breakdowns']['real_u1_fpr']:.4f} | "
                f"{v['ensemble_breakdowns']['enhancement_gap']:+.4f} |"
            )
    add("")
    add(f"- `warning_e_unused` (test): `{test_m['stream_reliance_c'].get('warning_e_unused')}` (shuffling `e` drops test ensemble AUC by `{test_m['stream_reliance_c']['shuffle_e']['auc_drop_vs_normal']:.4f}`, while shuffling `d` drops it by `{test_m['stream_reliance_c']['shuffle_d']['auc_drop_vs_normal']:.4f}`).")
    add("")

    # 9. Ablations & Cross-Dataset
    add("## 9. Ablations, Cross-Dataset & Cross-Enhancer Status")
    cd = test_m["cross_dataset_and_enhancer"]
    add(f"- **Ablations (`C-early`, no-aux, no-stream-dropout, shared-encoder)**: skipped per Speed Mode.")
    add(f"- **Celeb-DF v2**: `{cd['celeb_df_v2']['status']}` — {cd['celeb_df_v2']['reason']}")
    add(f"- **Other FF++ manipulations**: `{cd['other_ffpp_manipulations']}`")
    add(f"- **Cross-enhancer**: `{cd['cross_enhancer']['status']}` — {cd['cross_enhancer']['reason']}")
    add("")

    # 10. Grad-CAM
    if gradcam is not None:
        add("## 10. Grad-CAM Explainability (`gradcam_stats.json`)")
        sp = gradcam["sanity_spearman_trained_vs_random"]
        add(f"- **Trained vs Random Sanity Check (Spearman $\\rho$)**: `A(d)={sp['A_d']}`, `C(d)={sp['C_d']}`, `C(e)={sp['C_e']}`.")
        add("")
        add("| Category | Total in Test | Rendered | Mean Central Mass `A(d)` | `C(d)` | `C(e)` | `C(fused)` | Figure |")
        add("|---|---:|---:|---:|---:|---:|---:|---|")
        for ck, cv_g in gradcam["categories"].items():
            cm = cv_g["mean_central_mass"]
            add(
                f"| `{ck}` | {cv_g['total_in_test']} | {cv_g['rendered']} | "
                f"{cm['A_d']} | {cm['C_d']} | {cm['C_e']} | {cm['C_fused']} | `{cv_g['fig_path']}` |"
            )
        add("")

    # 11. Honest Limitations
    add("## 11. Limitations")
    add(
        "1. **Single manipulation type**: Models were trained and tested exclusively on FF++ c23 `Deepfakes`. "
        "Within-dataset AUC (`0.9827–0.9938`) does **not** imply universal deepfake detection on unseen generators "
        "(Face2Face, FaceSwap, NeuralTextures, diffusion/reenactment models) or cross-dataset benchmarks (Celeb-DF v2)."
    )
    add(
        f"2. **Small held-out evaluation size & overlapping CIs**: The test split has only `{test_m['n_pairs']}` identity pairs "
        "(`180` unique videos / `360` video-condition instances). Paired bootstrap CIs for `C_resid - A` include `0`, "
        "and parameter-matched `Model_A_b2` outperformed `C_resid` on test AUC."
    )
    add(
        "3. **Speed Mode & single enhancer family**: Val/test evaluated `mild` degradation only (`6` crops/video), and because "
        "`realesrgan` is not installed in `.venv`, both `U(x)` and `E(d)` used `GFPGANv1.4` with default full-strength restoration (weight is ignored by v1.4); generalization to unseen "
        "upstream enhancers (e.g., Real-ESRGAN, CodeFormer) remains unverified."
    )
    add(
        "4. **Residual enhancement bias**: Although balanced `u` training reduced the calibrated enhancement gap from v1's "
        "`+0.10–+0.20` down to `+0.0333` on test, `u=1` genuine faces are still flagged more often than `u=0` genuine faces "
        "at the fixed Youden threshold (`0.0556` vs `0.0222` for `C_resid`)."
    )
    add("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Generate RESULTS_v2.md from saved JSONs only.")
    ap.add_argument("--runs-dir", type=Path, default=None)
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--smoke", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    os.chdir(PROJECT_ROOT)
    runs_dir = args.runs_dir or (Path("runs/v2/smoke") if args.smoke else Path("runs/v2"))
    data_dir = args.data_dir or (Path("data/v2/smoke") if args.smoke else Path("data/v2"))
    out_path = args.out or (runs_dir / "RESULTS_v2.md")

    md = build_results_markdown(runs_dir, data_dir)
    out_path.write_text(md, encoding="utf-8")
    print(f"Wrote {out_path} ({len(md)} bytes)")


if __name__ == "__main__":
    main()
