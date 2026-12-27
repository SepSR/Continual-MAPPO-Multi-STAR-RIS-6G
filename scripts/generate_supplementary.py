"""Generate SUPPLEMENTARY_RESULTS.md programmatically from results/experiment_summary.json."""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
s = json.loads((ROOT / "results" / "experiment_summary.json").read_text(encoding="utf-8"))

lines = [
    "# Companion Supplementary Experimental Results (10-Seed Unified Suite)",
    "",
    "All tables below are generated programmatically from the single-source-of-truth file `results/experiment_summary.json`",
    "(10 seeds `42..51` on `Intel Core i5-1135G7`, primary passive coupled phase-shift STAR-RIS `N = 64`, 3GPP TR 38.901 `InH-LOS`",
    "+ exact ITU-R P.2040-3 Fresnel concrete walls + symmetric 3GPP Clause 7.6.4.1 `30 dB` self-blocking + `1x` speed `v = 1.2 m/s`).",
    "",
    "---",
    "## S1. Separate Validation Split Tuning (`val_seeds = [1001, 1002]`)",
    "| Configuration | Pre $\\mathcal{T}_A$ (Gbps) | Zero-Shot $\\mathcal{T}_A$ (Gbps) | Task-B $\\mathcal{T}_B$ (Gbps) | Val. Score ($\\text{ZS}+\\mathcal{T}_B$) |",
    "|---|---:|---:|---:|---:|",
]
for tag, d in s["exp0_validation"]["summary"].items():
    lines.append(f"| `{tag}` | {d['pre_T_A']:.3f} | {d['zs_T_A']:.3f} | {d['end_T_B']:.3f} | **{d['val_score']:.3f}** |")

lines += [
    "",
    "---",
    "## S2. Independent Drift Detector Calibration & Held-Out Evaluation (30 Trials/Scenario, 95% Clopper–Pearson CIs)",
    f"Calibration rule: `{s['drift_calibration']['calibration_rule']}`.",
    "",
    "| Detector | $\\epsilon_{\\text{th}}$ | Doorway AUROC | Doorway PR-AUC | Null Mean / P99 / P99.9 | FA/Phase | $\\mathcal{T}_A\\to\\mathcal{T}_B$ Miss [95% CI] (Delay) | $\\mathcal{T}_A\\to\\mathcal{T}_C$ Miss [95% CI] (Delay) | Same-Room 35 dB Shutter Miss (No-$\\chi$) |",
    "|---|---:|---:|---:|---|---:|---|---|---:|",
]
for m, d in s["drift_calibration"]["detectors"].items():
    nn = d["test_null_nominal"]
    ab, ac, sh = d["T_A_to_T_B"], d["T_A_to_T_C"], d["same_room_shutter35"]
    lines.append(
        f"| `{m}` | {d['threshold']:.3f} | {d['doorway_auroc']:.4f} | {d['doorway_pr_auc']:.4f} "
        f"| {nn['mean']:.2f} / {nn['p99']:.2f} / {nn['p999']:.2f} | {nn['fa_per_phase_5000slots']:.2f} "
        f"| {ab['miss_rate']*100:.1f}% [{ab['miss_ci95'][0]*100:.1f}, {ab['miss_ci95'][1]*100:.1f}] ({ab['mean_delay_slots']:.1f} sl.) "
        f"| {ac['miss_rate']*100:.1f}% [{ac['miss_ci95'][0]*100:.1f}, {ac['miss_ci95'][1]*100:.1f}] ({ac['mean_delay_slots']:.1f} sl.) "
        f"| {sh['miss_rate']*100:.1f}% |"
    )

lines += [
    "",
    "### S2.1 Robustness Modes (Blind No-$\\chi$, Noisy Localization, Clamp-Floor Sensitivity)",
    "| Mode | $\\epsilon_{\\text{th}}$ | FA/Phase | $\\mathcal{T}_A\\to\\mathcal{T}_B$ AUROC (Miss) | $\\mathcal{T}_A\\to\\mathcal{T}_C$ AUROC (Miss) |",
    "|---|---:|---:|---|---|",
]
for lbl, d in s["drift_calibration"]["robustness_modes"].items():
    lines.append(
        f"| `{lbl}` | {d['threshold']:.2f} | {d['fa_per_phase']:.2f} "
        f"| {d['T_A_to_T_B']['auroc']:.4f} ({d['T_A_to_T_B']['miss_rate']*100:.0f}%) "
        f"| {d['T_A_to_T_C']['auroc']:.4f} ({d['T_A_to_T_C']['miss_rate']*100:.0f}%) |"
    )

lines += [
    "",
    "---",
    "## S3. Full 10-Seed Statistical Comparisons vs. Continual MAPPO (Two-Sided Paired $t$, Wilcoxon, Holm, Cohen's $d$, 95% Bootstrap CI)",
    "| Baseline | Mean Diff (Gbps) | 95% Bootstrap CI (Gbps) | Cohen's $d$ | $p_{t,\\text{Holm}}$ | $p_{W,\\text{Holm}}$ | $\\mathcal{T}_B$ Diff (Gbps) |",
    "|---|---:|---|---:|---:|---:|---:|",
]
st = s["exp1"]["stat_tests_zs_vs_continual_mappo"]
for b, ci in st["diff_bootstrap_ci95"].items():
    tb_d = st["plasticity_tb_diff"][b]["tb_diff_gbps"]
    lines.append(
        f"| `{b}` | {ci['mean_diff_gbps']:+.3f} | [{ci['ci95_gbps'][0]:+.3f}, {ci['ci95_gbps'][1]:+.3f}] "
        f"| {st['cohens_d'][b]:+.2f} | {st['paired_t_twosided_holm'][b]:.2e} | {st['wilcoxon_twosided_holm'][b]:.2e} | {tb_d:+.3f} |"
    )

lines += [
    "",
    "---",
    "## S4. Extended MARL, Mobility, Observation, Reward, Discount, Multiple-Access & Component Ablations",
    "| Variant | Pre $\\mathcal{T}_A$ | End $\\mathcal{T}_B$ | Zero-Shot $\\mathcal{T}_A$ | Final $\\mathcal{T}_A$ | FM (%) |",
    "|---|---:|---:|---:|---:|---:|",
]
for tag in ("staggered_cm", "hovering_cm", "blind_no_chi_cm", "noisy_pos_0.5m", "est_reward_cm", "bandit_gamma0", "long_gamma090"):
    d = s["exp1"]["methods"][tag]
    lines.append(f"| `{tag}` | {d['pre_T_A']['mean']:.3f} | {d['end_T_B']['mean']:.3f} | {d['zeroshot_T_A']['mean']:.3f} | {d['final_T_A']['mean']:.3f} | {d['fm_pct']['mean']:.1f}% |")
for tag, d in s["exp1"]["alt_marl"].items():
    lines.append(f"| `{tag}` | {d['pre_T_A']['mean']:.3f} | {d['end_T_B']['mean']:.3f} | {d['zeroshot_T_A']['mean']:.3f} | {d['final_T_A']['mean']:.3f} | {d['fm_pct']['mean']:.1f}% |")
for tag, d in s["exp5"]["component_ablations"].items():
    lines.append(f"| `{tag}` | {d['pre_T_A']['mean']:.3f} | {d['end_T_B']['mean']:.3f} | {d['zeroshot_T_A']['mean']:.3f} | {d['final_T_A']['mean']:.3f} | {d['fm_pct']['mean']:.1f}% |")

lines += [
    "",
    "### S4.1 Multiple-Access (Clustered NOMA vs. 4-Stream WMMSE SDMA vs. OMA) & Effective Channel Rank",
    "| Regime / Array | Closed-Form Heur. NOMA | Continual MAPPO NOMA | 4-Stream SDMA (WMMSE) | OMA (TDMA) | Eff. Rank |",
    "|---|---:|---:|---:|---:|---:|",
]
ma = s["exp1"]["multiple_access_and_heuristic"]
rl_ref = {"T_A": s["exp1"]["methods"]["continual_mappo"]["final_T_A"]["mean"],
          "T_B": s["exp2"]["rl"]["T_B_star_64"]["30"]["gross"]["mean"],
          "T_C": s["exp2"]["rl"]["T_C_star_64"]["30"]["gross"]["mean"]}
for reg in ("T_A", "T_B", "T_C", "T_A_Mt2", "T_B_Mt2"):
    m = ma[reg]
    rl_str = f"{rl_ref[reg]:.3f}" if reg in rl_ref else "—"
    lines.append(f"| `{reg}` | {m['heuristic_noma_gbps']['mean']:.3f} | {rl_str} | {m['sdma_4stream_gbps']['mean']:.3f} | {m['oma_tdma_gbps']['mean']:.3f} | {m['effective_rank']['mean']:.2f} |")

lines += [
    "",
    "---",
    "## S5. Paired 8-Episode Multi-Start AO/SCA vs. Continual MAPPO (`30 dBm`, 10 Seeds)",
    "| Architecture | $\\mathcal{T}_A$ RL / AO (Ratio) | $\\mathcal{T}_B$ RL / AO (Ratio) | $\\mathcal{T}_C$ RL / AO (Ratio) |",
    "|---|---|---|---|",
]
e2_rl, e2_ao = s["exp2"]["rl"], s["exp2"]["ao"]
for lbl, k_rl, k_ao in [
    ("STAR-Coupled 128", "star_128", "ao_star_128"),
    ("STAR-Coupled 64", "star_64", "ao_star_64"),
    ("STAR-Indep 64", "star_indep_64", "ao_star_indep_64"),
    ("Side-by-Side 180° RIS-64", "conv_64", "ao_conv_64"),
    ("STAR-Coupled 32", "star_32", "ao_star_32"),
    ("No-RIS", "no_ris", "ao_no_ris"),
]:
    cols = []
    for reg in ("T_A", "T_B", "T_C"):
        rk = f"{reg}_{k_rl}"
        ak = f"{reg}_{k_ao}"
        if rk in e2_rl and ak in e2_ao and "30" in e2_rl[rk] and "30" in e2_ao[ak]:
            vr, va = e2_rl[rk]["30"]["gross"]["mean"], e2_ao[ak]["30"]["mean"]
            cols.append(f"{vr:.3f} / {va:.3f} ({vr/max(va,1e-6)*100:.1f}%)")
        else:
            cols.append("—")
    lines.append(f"| {lbl} | {cols[0]} | {cols[1]} | {cols[2]} |")

lines += [
    "",
    "---",
    "## S6. Imperfect CSI Sweep, Discrete Phase Quantization, 3 dB Insertion Loss & 16-Subband Wideband OFDM",
    "### S6.1 CSI Error Monotonicity (`P_max = 30 dBm`, 10 Seeds)",
    "| Arch. / Regime | $\\sigma_e^2=0.00$ | $0.01$ | $0.05$ | $0.10$ | $0.20$ |",
    "|---|---:|---:|---:|---:|---:|",
]
for tag, sm in s["exp3"]["csi_sweep"].items():
    for reg in ("T_A", "T_B"):
        vals = " | ".join(f"{sm[k][reg]['mean']:.3f}" for k in ("0.00", "0.01", "0.05", "0.10", "0.20"))
        lines.append(f"| `{tag}` ({reg}) | {vals} |")

lines += [
    "",
    "### S6.2 Discrete Phase Quantization, 3 dB Insertion Loss & Wideband 16-Subband OFDM (`B = 200 MHz, tau_rms = 30 ns`)",
    "| Hardware / Wideband Condition | $\\mathcal{T}_A$ (Gbps) | $\\mathcal{T}_B$ (Gbps) | $\\mathcal{T}_C$ (Gbps) |",
    "|---|---:|---:|---:|",
]
for k, v in s["exp3"]["hardware_ablations"].items():
    lines.append(f"| `{k}` | {v['T_A']['mean']:.3f} | {v['T_B']['mean']:.3f} | {v['T_C']['mean']:.3f} |")
for reg, v in s["exp3"]["ofdm_wideband"].items():
    lines.append(f"| `OFDM 16-subband ({reg})` | Narrow={v['narrowband_gbps']['mean']:.3f} | Wide16={v['ofdm_16subband_gbps']['mean']:.3f} | Gap={v['gap_pct']['mean']:+.1f}% |")

lines += [
    "",
    "---",
    "## S7. Full Propagation Sensitivity Grid (`L_blk in {0, 10, 20, 30} dB` × `L_wall in {5, 10, 20, 30, concrete_10cm, plasterboard_10cm}`)",
    "| $L_{\\text{sb}}$ (dB) | Wall Model / $L_{\\text{wall}}$ | $\\mathcal{T}_A$: STAR / 180° / No-RIS | $\\mathcal{T}_B$: STAR / 180° / No-RIS | $\\mathcal{T}_C$: STAR / 180° / No-RIS |",
    "|---:|---|---|---|---|",
]
for cell in s["exp3"]["sensitivity_grid"]:
    rA, rB, rC = cell["rates"]["T_A"], cell["rates"]["T_B"], cell["rates"]["T_C"]
    lines.append(
        f"| {cell['L_blk']:.0f} | `{cell['L_wall']}` "
        f"| {rA['star_coupled_64']:.2f} / {rA['conv180_64']:.2f} / {rA['no_ris']:.2f} "
        f"| {rB['star_coupled_64']:.2f} / {rB['conv180_64']:.2f} / {rB['no_ris']:.2f} "
        f"| {rC['star_coupled_64']:.2f} / {rC['conv180_64']:.2f} / {rC['no_ris']:.2f} |"
    )

lines += [
    "",
    "---",
    "## S8. Full End-to-End CPU Latency & Memory Breakdown (`Intel Core i5-1135G7`, 1 Thread)",
    f"- **Parameters:** Total = `{s['latency_memory']['param_counts']['total']:,}` (`BS={s['latency_memory']['param_counts']['bs_actor']:,}`, `RIS={s['latency_memory']['param_counts']['ris_actor_each']:,}` each, `Critic={s['latency_memory']['param_counts']['critic']:,}`).",
    f"- **Memory:** 1-anchor EWC = `{s['latency_memory']['memory']['total_continual_1anchor_mb']:.2f} MB`, 6-anchor Multi-Anchor EWC = `{s['latency_memory']['memory']['total_continual_6anchor_mb']:.2f} MB`, vs. CLEAR/Replay-5000 = `{s['latency_memory']['memory']['clear_replay_5000_mb']:.2f} MB` (`BS deploy = {s['latency_memory']['memory']['bs_deploy_kb']:.1f} KB`, `RIS deploy = {s['latency_memory']['memory']['ris_deploy_kb']:.1f} KB`).",
    f"- **Latency (same-stack NumPy/C-BLAS):** NN forward = `{s['latency_memory']['latency_ms']['blas_nn_mean']:.3f} ms` (`p99 = {s['latency_memory']['latency_ms']['blas_nn_p99']:.3f} ms`), feature/RZF/co-phasing = `{s['latency_memory']['latency_ms']['feat_rzf_cophasing_mean']:.3f} ms`, W2 check = `{s['latency_memory']['latency_ms']['w2_detector_mean']:.3f} ms`, backhaul (`N=64`) = `{s['latency_memory']['backhaul']['N64']['latency_us_10gbps']:.2f} us`, PIN switching = `5 us` -> End-to-End = `{s['latency_memory']['latency_ms']['end_to_end_control_ms']:.3f} ms`, vs. same-stack 5-start C/BLAS AO = `{s['latency_memory']['latency_ms']['ao_blas_5start_mean']:.2f} ms` (`{s['latency_memory']['latency_ms']['speedup_blas_nn_vs_ao_blas_5start']:.1f}x` speedup) and PyTorch 5-start AO = `{s['latency_memory']['latency_ms']['ao_pytorch_5start_mean']:.1f} ms` (`{s['latency_memory']['latency_ms']['speedup_pytorch_nn_vs_ao_pytorch_5start']:.0f}x` vs PyTorch NN `{s['latency_memory']['latency_ms']['pytorch_nn_mean']:.3f} ms`).",
    f"- **Async Background Consolidation & Training:** Main-thread spawn = `{s['latency_memory']['latency_ms']['async_fisher_main_thread_spawn_ms']:.2f} ms` (zero control stall), background Fisher = `{s['latency_memory']['latency_ms']['async_fisher_background_thread_ms']:.1f} ms`, episodic PPO background training = `{s['latency_memory']['latency_ms']['ppo_train_background_ms_per_ep']:.1f} ms/ep`.",
]

(ROOT / "SUPPLEMENTARY_RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("Wrote SUPPLEMENTARY_RESULTS.md successfully!")
# Print refreshed AO table for manuscript verification
for l in lines:
    if l.startswith("| STAR-") or l.startswith("| Side-by-Side") or l.startswith("| No-RIS"):
        print(" ", l)
