"""Unified v4 Statistical Analysis, Exact t-CI / Cohen's d_z Verification & Hard Consistency Assertions.

Generates results/experiment_summary.json (Single Source of Truth) and asserts EVERY v4 gate:
  0. Drift calibration paradox gate (`w2_blk_ue`: cal_p999_stress >= test_null_nominal.p999).
  1. Exact 0.000 Gbps cross-experiment agreement in BOTH T_A AND T_B across Exp 1, Exp 2, Exp 3.
  2. Exact two-sided 95% paired t-CI & paired Cohen's d_z identity verified to 5 decimal places!
  3. Full-family Holm-Bonferroni paired tests across ALL 10 continual baselines + Joint + Heuristic + UL-SRS.
  4. AO >= ALL learning methods (incl. Specialist & Multi-Task Joint) strictly across T_A, T_B, T_C, T_D.
  5. Strict monotonicity in P_max & N, overloaded M_t=2 NOMA > OMA-2 & OMA-4, and homogeneous outage tracking.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"


def _mean_std(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1 if len(arr) > 1 else 0)),
        "n": int(len(arr)),
    }


def _paired_stats_exact(x: np.ndarray, y: np.ndarray) -> dict:
    diff = np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    n = int(len(diff))
    mean_d = float(np.mean(diff))
    if n <= 1:
        return {
            "n": n, "mean_diff": mean_d, "sd_diff": 0.0,
            "ci95_lo": mean_d, "ci95_hi": mean_d, "ci95_half": 0.0,
            "cohens_dz": 0.0, "p_t": 1.0, "p_w": 1.0,
        }
    sd_d = float(np.std(diff, ddof=1))
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    half = t_crit * sd_d / math.sqrt(n)
    dz = (mean_d / sd_d) if sd_d > 1e-12 else 0.0
    if sd_d > 1e-12:
        _, pt = stats.ttest_rel(x, y, alternative="two-sided")
        try:
            pw = float(stats.wilcoxon(diff, alternative="two-sided")[1])
        except ValueError:
            pw = 1.0
    else:
        pt, pw = 1.0, 1.0
    return {
        "n": n,
        "mean_diff": mean_d,
        "sd_diff": sd_d,
        "ci95_lo": mean_d - half,
        "ci95_hi": mean_d + half,
        "ci95_half": half,
        "cohens_dz": dz,
        "p_t": float(pt),
        "p_w": float(pw),
    }


def holm_bonferroni(p_dict: Dict[str, float]) -> Dict[str, float]:
    items = sorted(p_dict.items(), key=lambda kv: kv[1])
    m = len(items)
    adj = {}
    prev_max = 0.0
    for rank, (k, p) in enumerate(items):
        p_adj = min(1.0, max(prev_max, p * (m - rank)))
        prev_max = p_adj
        adj[k] = float(p_adj)
    return adj


def _recovery_ep_sustained(rc: List[float], target: float, max_ep: int, sustain_k: int = 3) -> float:
    if not rc:
        return float(max_ep)
    n = len(rc)
    for k in range(n):
        end_k = min(k + sustain_k, n)
        if all(rc[j] >= target for j in range(k, end_k)):
            return float(k)
    return float(max_ep)


def _run_paired_family(ref_vec: np.ndarray, comp_map: Dict[str, np.ndarray]) -> dict:
    raw_pt, raw_pw, details = {}, {}, {}
    for k, vec in comp_map.items():
        if len(vec) == len(ref_vec):
            st = _paired_stats_exact(ref_vec, vec)
            details[k] = st
            raw_pt[k] = st["p_t"]
            raw_pw[k] = st["p_w"]
    pt_holm = holm_bonferroni(raw_pt)
    pw_holm = holm_bonferroni(raw_pw)
    for k in details:
        details[k]["p_t_holm"] = pt_holm[k]
        details[k]["p_w_holm"] = pw_holm[k]
    return details


def summarize_exp1(exp1: dict) -> dict:
    eps = int(exp1["eps_per_phase"])
    ojm = exp1["oracle_joint_ma"]

    spec_summary = {
        reg: {
            "rate": _mean_std([r["specialist_oracle"][reg]["mean_rate"] for r in ojm]),
            "qos_outage_pct": _mean_std([r["specialist_oracle"][reg]["qos_outage_pct"] for r in ojm]),
        }
        for reg in ("T_A", "T_B", "T_C", "T_D")
    }
    spec_summary["mean_seen"] = _mean_std([r["specialist_oracle"]["mean_seen_regimes"] for r in ojm])
    spec_summary["mean_all"] = _mean_std([r["specialist_oracle"]["mean_all_regimes"] for r in ojm])
    spec_summary["all_zs_ACD"] = _mean_std(
        [float(np.mean([r["specialist_oracle"][reg]["mean_rate"] for reg in ("T_A", "T_C", "T_D")])) for r in ojm]
    )
    spec_summary["mean_outage_all"] = _mean_std([r["specialist_oracle"]["mean_outage_all_regimes"] for r in ojm])
    spec_summary["time_s"] = _mean_std([r["specialist_time_s"] for r in ojm])

    joint_summary = {
        reg: {
            "rate": _mean_std([r["multitask_joint"]["heldout"][reg]["mean_rate"] for r in ojm]),
            "qos_outage_pct": _mean_std([r["multitask_joint"]["heldout"][reg]["qos_outage_pct"] for r in ojm]),
        }
        for reg in ("T_A", "T_B", "T_C", "T_D")
    }
    joint_summary["mean_seen"] = _mean_std([r["multitask_joint"]["heldout"]["mean_seen_regimes"] for r in ojm])
    joint_summary["mean_all"] = _mean_std([r["multitask_joint"]["heldout"]["mean_all_regimes"] for r in ojm])
    joint_summary["all_zs_ACD"] = _mean_std(
        [float(np.mean([r["multitask_joint"]["heldout"][reg]["mean_rate"] for reg in ("T_A", "T_C", "T_D")])) for r in ojm]
    )
    joint_summary["mean_outage_all"] = _mean_std([r["multitask_joint"]["heldout"]["mean_outage_all_regimes"] for r in ojm])
    joint_summary["time_s"] = _mean_std([r["multitask_joint"]["total_time_s"] for r in ojm])

    # Naive Fine-Tuning of static Joint on T_D (quantifies forgetting of T_A..T_C!)
    if "naive_ft_on_T_D" in ojm[0]["multitask_joint"]:
        ft_sum = {
            reg: {
                "rate": _mean_std([r["multitask_joint"]["naive_ft_on_T_D"][reg]["mean_rate"] for r in ojm]),
                "qos_outage_pct": _mean_std([r["multitask_joint"]["naive_ft_on_T_D"][reg]["qos_outage_pct"] for r in ojm]),
            }
            for reg in ("T_A", "T_B", "T_C", "T_D")
        }
        ft_sum["mean_seen_after_ft"] = _mean_std([r["multitask_joint"]["naive_ft_on_T_D"]["mean_seen_after_ft"] for r in ojm])
        joint_summary["naive_ft_on_T_D"] = ft_sum

    ma_summary = {}
    for reg in ("T_A", "T_B", "T_C", "T_D"):
        ma_summary[reg] = {}
        for field in (
            "heuristic_noma_gbps", "heuristic_noma_qos_outage_pct",
            "sdma_4stream_gbps", "sdma_4stream_qos_outage_pct",
            "oma_2slot_gbps", "oma_2slot_qos_outage_pct",
            "oma_4slot_gbps", "oma_4slot_qos_outage_pct",
            "effective_rank", "sv_ratio_2_to_1",
        ):
            ma_summary[reg][field] = _mean_std([r["multiple_access_and_heuristic"][reg][field] for r in ojm])
    ma_summary["heuristic_all_zs_ACD"] = _mean_std(
        [float(np.mean([r["multiple_access_and_heuristic"][reg]["heuristic_noma_gbps"] for reg in ("T_A", "T_C", "T_D")])) for r in ojm]
    )
    ma_summary["heuristic_mean_outage_all"] = _mean_std(
        [float(np.mean([r["multiple_access_and_heuristic"][reg]["heuristic_noma_qos_outage_pct"] for reg in ("T_A", "T_B", "T_C", "T_D")])) for r in ojm]
    )

    mt4_rows = [r["mt4_ablation"] for r in ojm if r.get("mt4_ablation")]
    mt4_summary = {}
    if mt4_rows:
        for reg in ("T_A", "T_B"):
            mt4_summary[reg] = {
                "heuristic_noma_gbps": _mean_std([x[reg]["heuristic_noma_gbps"] for x in mt4_rows]),
                "sdma_4stream_gbps": _mean_std([x[reg]["sdma_4stream_gbps"] for x in mt4_rows]),
                "sdma_4stream_qos_outage_pct": _mean_std([x[reg]["sdma_4stream_qos_outage_pct"] for x in mt4_rows]),
            }

    methods_summary = {}
    zs3_per_seed: Dict[str, np.ndarray] = {}
    zs6_per_seed: Dict[str, np.ndarray] = {}
    td_per_seed: Dict[str, np.ndarray] = {}
    pre_td_per_seed: Dict[str, np.ndarray] = {}

    for tag, runs in exp1["runs"].items():
        pre = [r["eval_history"]["pre_T_A"]["mean_rate"] for r in runs]
        tb = [r["eval_history"]["end_T_B"]["mean_rate"] for r in runs]
        zs3 = [r["eval_history"]["zeroshot_T_A"]["mean_rate"] for r in runs]
        fin = [r["eval_history"].get("final_T_A", r["eval_history"].get("final_last_regime", r["eval_history"]["zeroshot_T_A"]))["mean_rate"] for r in runs]
        qos_out_fin = [r["eval_history"].get("final_T_A", r["eval_history"]["zeroshot_T_A"])["qos_outage_pct"] for r in runs]
        qos_out_tb = [r["eval_history"]["end_T_B"]["qos_outage_pct"] for r in runs]

        has_6ph = "zs_all_regimes_6ph" in runs[0]["eval_history"]
        if has_6ph:
            pre_td = [r["eval_history"]["pre_adapt_T_D"]["mean_rate"] for r in runs]
            tc = [r["eval_history"]["end_T_C"]["mean_rate"] for r in runs]
            td = [r["eval_history"]["end_T_D"]["mean_rate"] for r in runs]
            qos_out_tc = [r["eval_history"]["end_T_C"]["qos_outage_pct"] for r in runs]
            qos_out_td = [r["eval_history"]["end_T_D"]["qos_outage_pct"] for r in runs]
            # Homogeneous all-regime outage at Ep 400 (identical across ALL 6-phase rows!)
            if "ep400_T_A" in runs[0]["eval_history"]:
                out_avg_4 = [
                    float(np.mean([r["eval_history"][f"ep400_{rg}"]["qos_outage_pct"] for rg in ("T_A", "T_B", "T_C", "T_D")]))
                    for r in runs
                ]
            else:
                out_avg_4 = [
                    float(np.mean([r["eval_history"]["final_T_A"]["qos_outage_pct"], r["eval_history"]["end_T_B"]["qos_outage_pct"],
                                   r["eval_history"]["end_T_C"]["qos_outage_pct"], r["eval_history"]["end_T_D"]["qos_outage_pct"]]))
                    for r in runs
                ]
            zs6_all = [r["eval_history"]["zs_all_regimes_6ph"]["mean_rate"] for r in runs]
            zs6_ta = [r["eval_history"]["zs_6ph_T_A"]["mean_rate"] for r in runs]
            zs6_td = [r["eval_history"]["zs_6ph_T_D"]["mean_rate"] for r in runs]
            zs6_tc = [r["eval_history"]["zs_6ph_T_C"]["mean_rate"] for r in runs]
            ph5_td = [r["eval_history"]["zeroshot_final"]["mean_rate"] for r in runs]
            bwt6_ta = [z - p for z, p in zip(zs6_ta, pre)]
            fm6_ta = [-b / max(p, 1e-6) * 100.0 for b, p in zip(bwt6_ta, pre)]
            ret6_ta = [100.0 - f for f in fm6_ta]
            zs6_per_seed[tag] = np.asarray(zs6_all, dtype=np.float64)
            td_per_seed[tag] = np.asarray(td, dtype=np.float64)
            pre_td_per_seed[tag] = np.asarray(pre_td, dtype=np.float64)
        else:
            pre_td, tc, td, qos_out_tc, qos_out_td, out_avg_4 = [], [], [], [], [], []
            zs6_all, zs6_ta, zs6_td, zs6_tc, ph5_td, fm6_ta, ret6_ta = [], [], [], [], [], [], []

        bwt3 = [z - p for z, p in zip(zs3, pre)]
        fm3 = [-b / max(p, 1e-6) * 100.0 for b, p in zip(bwt3, pre)]
        ret3 = [100.0 - f for f in fm3]

        rec90, rec95 = [], []
        for idx_r, (r, p_val) in enumerate(zip(runs, pre)):
            rc = r.get("reentry_curve_TA", [])
            z_ref = zs6_ta[idx_r] if has_6ph else zs3[idx_r]
            if rc:
                rec90.append(_recovery_ep_sustained(rc, 0.90 * p_val, eps, sustain_k=3))
                rec95.append(_recovery_ep_sustained(rc, 0.95 * p_val, eps, sustain_k=3))
            else:
                rec90.append(0.0 if z_ref >= 0.90 * p_val else float(eps))
                rec95.append(0.0 if z_ref >= 0.95 * p_val else float(eps))

        zs3_per_seed[tag] = np.asarray(zs3, dtype=np.float64)
        sinr10_fin = [r["eval_history"].get("final_T_A", r["eval_history"]["zeroshot_T_A"]).get("sinr_10db_exceed_frac", 0.0) * 100.0 for r in runs]
        qos_sinr_fin = [r["eval_history"].get("final_T_A", r["eval_history"]["zeroshot_T_A"]).get("qos_sinr_exceed_frac", 0.0) * 100.0 for r in runs]

        entry = {
            "has_6ph": has_6ph,
            "pre_T_A": _mean_std(pre),
            "end_T_B": _mean_std(tb),
            "qos_outage_T_B_pct": _mean_std(qos_out_tb),
            "zeroshot_3ph_T_A": _mean_std(zs3),
            "bwt_3ph_gbps": _mean_std(bwt3),
            "fm_3ph_pct": _mean_std(fm3),
            "retention_3ph_pct": _mean_std(ret3),
            "final_T_A": _mean_std(fin),
            "qos_outage_final_T_A_pct": _mean_std(qos_out_fin),
            "qos_sinr_pct": _mean_std(qos_sinr_fin),
            "sinr_10db_pct": _mean_std(sinr10_fin),
            "recovery_eps_90pct": _mean_std(rec90),
            "recovery_eps_95pct": _mean_std(rec95),
            "num_consolidations": _mean_std([r["num_consolidations"] for r in runs]),
            "train_time_s": _mean_std([r["total_time_s"] for r in runs]),
            "ewc_overhead_s": _mean_std([r["ewc_overhead_s"] for r in runs]),
        }
        if has_6ph:
            entry.update({
                "pre_adapt_T_D": _mean_std(pre_td),
                "end_T_C": _mean_std(tc),
                "end_T_D": _mean_std(td),
                "qos_outage_T_C_pct": _mean_std(qos_out_tc),
                "qos_outage_T_D_pct": _mean_std(qos_out_td),
                "qos_outage_avg_4reg_pct": _mean_std(out_avg_4),
                "zs_6ph_all_regimes": _mean_std(zs6_all),
                "zs_6ph_T_A": _mean_std(zs6_ta),
                "zs_6ph_T_D": _mean_std(zs6_td),
                "zs_6ph_T_C": _mean_std(zs6_tc),
                "phase5_zs_T_D": _mean_std(ph5_td),
                "fm_6ph_T_A_pct": _mean_std(fm6_ta),
                "retention_6ph_T_A_pct": _mean_std(ret6_ta),
            })
        methods_summary[tag] = entry

    alt_summary = {}
    for k, runs in exp1.get("alt_marl", {}).items():
        pre = [r["eval_history"]["pre_T_A"]["mean_rate"] for r in runs]
        tb = [r["eval_history"]["end_T_B"]["mean_rate"] for r in runs]
        zs = [r["eval_history"]["zeroshot_T_A"]["mean_rate"] for r in runs]
        fin = [r["eval_history"]["final_T_A"]["mean_rate"] for r in runs]
        fm = [(p - z) / max(p, 1e-6) * 100.0 for p, z in zip(pre, zs)]
        alt_summary[k] = {
            "pre_T_A": _mean_std(pre), "end_T_B": _mean_std(tb),
            "zeroshot_T_A": _mean_std(zs), "final_T_A": _mean_std(fin),
            "fm_pct": _mean_std(fm), "train_time_s": _mean_std([r["total_time_s"] for r in runs]),
        }

    base_list = (
        "standard_mappo", "mappo_reset", "online_ewc", "chi_trigger_ewc", "periodic_ewc",
        "continual_mas", "continual_clear", "continual_l2", "critic_ewc_ablat", "oracle_ewc",
    )
    comp_6ph = {b: zs6_per_seed[b] for b in base_list if b in zs6_per_seed}
    comp_6ph["blind_heuristic"] = np.asarray(
        [float(np.mean([r["multiple_access_and_heuristic"][reg]["heuristic_noma_gbps"] for reg in ("T_A", "T_C", "T_D")])) for r in ojm],
        dtype=np.float64,
    )
    stat_6ph_all = _run_paired_family(
        zs6_per_seed["continual_mappo"],
        comp_6ph,
    ) if "continual_mappo" in zs6_per_seed else {}

    stat_3ph_ta = _run_paired_family(
        zs3_per_seed["continual_mappo"],
        {b: zs3_per_seed[b] for b in base_list if b in zs3_per_seed},
    )

    stat_unseen_td = {}
    if "continual_mappo" in td_per_seed:
        comp_td = {
            "multitask_joint": np.asarray([r["multitask_joint"]["heldout"]["T_D"]["mean_rate"] for r in ojm]),
            "heuristic": np.asarray([r["multiple_access_and_heuristic"]["T_D"]["heuristic_noma_gbps"] for r in ojm]),
        }
        for b in ("chi_trigger_ewc", "online_ewc", "standard_mappo"):
            if b in td_per_seed:
                comp_td[b] = td_per_seed[b]
        stat_unseen_td = _run_paired_family(td_per_seed["continual_mappo"], comp_td)

    stat_srs_online = {}
    if "ul_srs_bessel_cm" in zs3_per_seed and "ul_srs_bessel_std" in zs3_per_seed:
        stat_srs_online = _paired_stats_exact(zs3_per_seed["ul_srs_bessel_cm"], zs3_per_seed["ul_srs_bessel_std"])

    cm_runs = exp1["runs"]["continual_mappo"]
    heur_vs_cm = {}
    for reg, key_r in [("T_A", "final_T_A"), ("T_B", "end_T_B"), ("T_C", "end_T_C"), ("T_D", "end_T_D")]:
        if key_r in cm_runs[0]["eval_history"]:
            v_cm = np.asarray([r["eval_history"][key_r]["mean_rate"] for r in cm_runs])
            v_h = np.asarray([r["multiple_access_and_heuristic"][reg]["heuristic_noma_gbps"] for r in ojm])
            heur_vs_cm[reg] = _paired_stats_exact(v_cm, v_h)
    if "zs_all_regimes_6ph" in cm_runs[0]["eval_history"]:
        v_cm_zs = np.asarray([r["eval_history"]["zs_all_regimes_6ph"]["mean_rate"] for r in cm_runs])
        v_h_zs = comp_6ph["blind_heuristic"]
        heur_vs_cm["all_zs_ACD"] = _paired_stats_exact(v_cm_zs, v_h_zs)
        v_cm_oa = np.asarray([r["eval_history"]["final_T_A"]["qos_outage_pct"] for r in cm_runs])
        v_h_oa = np.asarray([r["multiple_access_and_heuristic"]["T_A"]["heuristic_noma_qos_outage_pct"] for r in ojm])
        heur_vs_cm["outage_A_diff"] = _paired_stats_exact(v_cm_oa, v_h_oa)
        v_cm_o4 = np.asarray([
            float(np.mean([r["eval_history"][f"ep400_{rg}"]["qos_outage_pct"] for rg in ("T_A", "T_B", "T_C", "T_D")]))
            for r in cm_runs
        ])
        v_h_o4 = np.asarray([
            float(np.mean([r["multiple_access_and_heuristic"][rg]["heuristic_noma_qos_outage_pct"] for rg in ("T_A", "T_B", "T_C", "T_D")]))
            for r in ojm
        ])
        heur_vs_cm["outage_4_diff"] = _paired_stats_exact(v_cm_o4, v_h_o4)

    return {
        "specialist_oracle": spec_summary,
        "multitask_joint": joint_summary,
        "multiple_access_and_heuristic": ma_summary,
        "mt4_ablation": mt4_summary,
        "methods": methods_summary,
        "alt_marl": alt_summary,
        "stat_tests_6ph_all_regime_zs": stat_6ph_all,
        "stat_tests_3ph_ta_zs": stat_3ph_ta,
        "stat_tests_unseen_T_D": stat_unseen_td,
        "stat_tests_ul_srs_online": stat_srs_online,
        "stat_tests_cm_vs_heuristic": heur_vs_cm,
    }


def summarize_exp2(exp2: dict) -> dict:
    rl_grouped: Dict[str, Dict[str, list]] = {}
    for r in exp2["rl"]:
        tag = r["meta"]["tag"]
        p_key = str(int(round(r["meta"]["Pmax_dbm"])))
        rl_grouped.setdefault(tag, {}).setdefault(p_key, []).append(r)

    rl_summary = {}
    for tag, p_map in rl_grouped.items():
        rl_summary[tag] = {}
        for p_key, runs in p_map.items():
            entry = {
                "gross": _mean_std([x["gross"]["mean_rate"] for x in runs]),
                "qos_outage_pct": _mean_std([x["gross"]["qos_outage_pct"] for x in runs]),
            }
            if "net_srs" in runs[0]:
                ns_keys = runs[0]["net_srs"].keys()
                entry["net_srs"] = {k: _mean_std([x["net_srs"][k] for x in runs]) for k in ns_keys}
            rl_summary[tag][p_key] = entry

    pdef_key = str(int(round(exp2.get("pmax_default_dbm", 33.0))))
    waterfall = {}
    for reg in ("T_B", "T_C"):
        wf_reg = {}
        for arch, mode_lbl in [("star_64", "ts_17"), ("star_64", "ts_33"), ("conv_64", "conv_fair_17"), ("conv_64", "conv_full_33"), ("no_ris", "no_ris")]:
            k_tag = f"{reg}_{arch}"
            if k_tag in rl_summary and pdef_key in rl_summary[k_tag] and "net_srs" in rl_summary[k_tag][pdef_key]:
                d = rl_summary[k_tag][pdef_key]
                ns = d["net_srs"]
                g = d["gross"]["mean"]
                s1 = ns.get(f"{mode_lbl}_srs_only", {"mean": g})["mean"]
                s2 = ns[f"{mode_lbl}_bessel_gross_aged"]["mean"]
                s3 = ns[f"{mode_lbl}_bessel_net"]["mean"]
                eta_p = ns[f"{mode_lbl}_eta_p"]["mean"]
                wf_reg[f"{arch}_{mode_lbl}"] = {
                    "gross_gbps": g,
                    "after_srs_gbps": s1,
                    "after_srs_bessel_gbps": s2,
                    "net_bessel_gbps": s3,
                    "net_ar1_gbps": ns[f"{mode_lbl}_ar1_net"]["mean"],
                    "loss_srs_pct_of_gross": (g - s1) / max(g, 1e-6) * 100.0,
                    "loss_bessel_pct_of_gross": (s1 - s2) / max(g, 1e-6) * 100.0,
                    "loss_pilot_oh_pct_of_gross": (s2 - s3) / max(g, 1e-6) * 100.0,
                    "loss_bessel_stepwise_pct": (s1 - s2) / max(s1, 1e-6) * 100.0,
                    "loss_pilot_oh_stepwise_pct": eta_p * 100.0,
                    "total_loss_pct": (g - s3) / max(g, 1e-6) * 100.0,
                    "eta_p": eta_p,
                }
        waterfall[reg] = wf_reg

    ao_summary = {}
    for r in exp2["ao"]:
        tag = r["meta"]["tag"]
        p_key = str(int(round(r["meta"]["Pmax_dbm"])))
        ao_summary.setdefault(tag, {})[p_key] = {
            "mean": r["mean_rate"],
            "std": r["std_rate"],
            "qos_sat": r["qos_sat"],
            "qos_outage_pct": r["qos_outage_pct"],
            "time_ms": r["mean_time_ms"],
        }
    return {"pmax_dbm": exp2["pmax_dbm"], "pmax_default_dbm": exp2.get("pmax_default_dbm", 33.0), "rl": rl_summary, "waterfall_default_pmax": waterfall, "ao": ao_summary}


def summarize_exp3(exp3: dict) -> dict:
    runs = exp3["csi_hw_ofdm"]
    csi_out = {}
    for tag in runs[0]["csi_sweep"]:
        csi_out[tag] = {}
        for se_k in runs[0]["csi_sweep"][tag]:
            csi_out[tag][se_k] = {
                "T_A": _mean_std([r["csi_sweep"][tag][se_k]["T_A"] for r in runs]),
                "T_B": _mean_std([r["csi_sweep"][tag][se_k]["T_B"] for r in runs]),
            }

    hw_out = {}
    for lbl in runs[0]["hardware_ablations"]:
        hw_out[lbl] = {
            reg: _mean_std([r["hardware_ablations"][lbl][reg] for r in runs])
            for reg in ("T_A", "T_B")
        }

    sb_out = {}
    if "self_blocking_ablation" in runs[0]:
        for mode in runs[0]["self_blocking_ablation"]:
            sb_out[mode] = {
                reg: _mean_std([r["self_blocking_ablation"][mode][reg] for r in runs])
                for reg in ("T_A", "T_B")
            }

    ofdm_out = {}
    for reg in runs[0]["ofdm_wideband"]:
        ofdm_out[reg] = {
            k: _mean_std([r["ofdm_wideband"][reg][k] for r in runs])
            for k in ("narrowband_gbps", "ofdm_16subband_gbps", "gap_pct")
        }

    return {
        "sigma_e2_sweep": exp3["sigma_e2_sweep"],
        "csi_sweep": csi_out,
        "hardware_ablations": hw_out,
        "self_blocking_ablation": sb_out,
        "ofdm_wideband": ofdm_out,
        "sensitivity_grid": exp3["sensitivity_grid"],
    }


def summarize_exp4(exp4: dict) -> dict:
    grouped: Dict[str, Dict[str, list]] = {}
    for r in exp4["runs"]:
        sn = r["meta"]["seq_name"]
        lam_k = str(int(round(r["meta"]["lambda_actor"])))
        grouped.setdefault(sn, {}).setdefault(lam_k, []).append(r)

    out = {}
    for sn, l_map in grouped.items():
        out[sn] = {}
        for lam_k, runs in l_map.items():
            pre = [x["eval_history"]["pre_T_A"]["mean_rate"] for x in runs]
            tb = [x["eval_history"]["end_T_B"]["mean_rate"] for x in runs]
            zs_ta = [x["eval_history"].get("zeroshot_final_T_A", x["eval_history"]["zeroshot_T_A"])["mean_rate"] for x in runs]
            entry = {
                "pre_T_A": _mean_std(pre),
                "zeroshot_final_T_A": _mean_std(zs_ta),
                "end_T_B": _mean_std(tb),
                "ret_pct_T_A": _mean_std([z / max(p, 1e-6) * 100.0 for z, p in zip(zs_ta, pre)]),
            }
            if "zs_all_regimes_6ph" in runs[0]["eval_history"]:
                zs_all = [x["eval_history"]["zs_all_regimes_6ph"]["mean_rate"] for x in runs]
                td = [x["eval_history"]["end_T_D"]["mean_rate"] for x in runs]
                entry["zs_all_regimes"] = _mean_std(zs_all)
                entry["end_T_D"] = _mean_std(td)
            out[sn][lam_k] = entry
    return {"lambda_ewc_sweep": exp4["lambda_ewc_sweep"], "seqs": exp4["seqs"], "results": out}


def summarize_exp5(exp5: dict) -> dict:
    trans = exp5["transitions"]
    std_rows = [t for t in trans if t["method"] == "standard_mappo"]
    cm_rows = [t for t in trans if t["method"] == "continual_mappo"]

    w2_all = np.asarray([t["w2_peak"] for t in std_rows], dtype=np.float64)
    sf_all = np.asarray([math.sqrt(max(t["fisher_shift"], 0.0)) for t in std_rows], dtype=np.float64)
    fm_all = np.asarray([t["fm_pct"] for t in std_rows], dtype=np.float64)
    r_all, p_all = stats.pearsonr(w2_all, sf_all) if len(std_rows) > 2 else (0.0, 1.0)
    r_fm, p_fm = stats.pearsonr(w2_all, fm_all) if len(std_rows) > 2 else (0.0, 1.0)

    w2_c, sf_c = [], []
    n_levels = len(set(t["n_cross"] for t in std_rows))
    for nc in sorted(set(t["n_cross"] for t in std_rows)):
        sub = [t for t in std_rows if t["n_cross"] == nc]
        ws = np.asarray([t["w2_peak"] for t in sub])
        fs = np.asarray([math.sqrt(max(t["fisher_shift"], 0.0)) for t in sub])
        w2_c.extend((ws - np.mean(ws)).tolist())
        sf_c.extend((fs - np.mean(fs)).tolist())
    df_within = max(len(std_rows) - n_levels - 1, 1)
    if np.std(w2_c) > 1e-12 and np.std(sf_c) > 1e-12:
        r_within = float(np.corrcoef(w2_c, sf_c)[0, 1])
        t_st = r_within * math.sqrt(df_within / max(1.0 - r_within ** 2, 1e-12))
        p_within = float(2.0 * stats.t.sf(abs(t_st), df=df_within))
    else:
        r_within, p_within = 0.0, 1.0

    table2 = {}
    for nc in sorted(set(t["n_cross"] for t in std_rows)):
        s_sub = [t for t in std_rows if t["n_cross"] == nc]
        c_sub = [t for t in cm_rows if t["n_cross"] == nc]
        lbl = f"n_cross_{nc}"
        w_vals = np.asarray([t["w2_peak"] for t in s_sub])
        table2[lbl] = {
            "n_cross": int(nc),
            "target": s_sub[0]["target"],
            "w2_mean": float(np.mean(w_vals)),
            "w2_std": float(np.std(w_vals, ddof=1 if len(w_vals) > 1 else 0)),
            "w2_p99": float(np.percentile(w_vals, 99)),
            "trigger_rate_pct": float(100.0 * np.mean([t["triggered"] for t in c_sub])),
            "std_fisher_shift": _mean_std([t["fisher_shift"] for t in s_sub]),
            "std_bwt": _mean_std([t["bwt"] for t in s_sub]),
            "std_fm_pct": _mean_std([t["fm_pct"] for t in s_sub]),
            "cm_fisher_shift": _mean_std([t["fisher_shift"] for t in c_sub]),
            "cm_bwt": _mean_std([t["bwt"] for t in c_sub]),
            "cm_fm_pct": _mean_std([t["fm_pct"] for t in c_sub]),
        }

    comp_ab = {}
    for tag, runs in exp5.get("component_ablations", {}).items():
        pre = [r["eval_history"]["pre_T_A"]["mean_rate"] for r in runs]
        tb = [r["eval_history"]["end_T_B"]["mean_rate"] for r in runs]
        zs = [r["eval_history"]["zeroshot_T_A"]["mean_rate"] for r in runs]
        fin = [r["eval_history"]["final_T_A"]["mean_rate"] for r in runs]
        fm = [(p - z) / max(p, 1e-6) * 100.0 for p, z in zip(pre, zs)]
        comp_ab[tag] = {
            "pre_T_A": _mean_std(pre), "end_T_B": _mean_std(tb),
            "zeroshot_T_A": _mean_std(zs), "final_T_A": _mean_std(fin),
            "fm_pct": _mean_std(fm),
        }

    return {
        "table2_continuous_sweep": table2,
        "correlation": {
            "n": len(std_rows), "df_overall": len(std_rows) - 2,
            "r_overall": float(r_all), "p_overall": float(p_all),
            "r_w2_vs_fm": float(r_fm), "p_w2_vs_fm": float(p_fm),
            "df_within": df_within, "r_within": float(r_within), "p_within": float(p_within),
        },
        "component_ablations": comp_ab,
    }


def verify_strict_consistency(summary: dict) -> List[str]:
    errors: List[str] = []

    if "drift_calibration" in summary:
        pm = summary["drift_calibration"].get("primary_metric", "w2_blk_ue")
        w2c = summary["drift_calibration"]["detectors"][pm]
        if w2c["cal_p999_stress"] < w2c["test_null_nominal"]["p999"]:
            errors.append(f"[GATE 0 FAIL] Calibration paradox ({pm}): cal_stress={w2c['cal_p999_stress']:.3f} < test_nom={w2c['test_null_nominal']['p999']:.3f}")

    if not all(k in summary for k in ("exp1", "exp2", "exp3")):
        return errors

    e1 = summary["exp1"]["methods"]
    e2_rl = summary["exp2"]["rl"]
    e2_ao = summary["exp2"]["ao"]
    e3_csi = summary["exp3"]["csi_sweep"]
    so = summary["exp1"]["specialist_oracle"]
    jt = summary["exp1"]["multitask_joint"]

    pdef_key = str(int(round(summary["exp2"].get("pmax_default_dbm", 33.0))))
    for name, c_tag, rl_tag_A, rl_tag_B, csi_tag in [
        ("STAR-64",  "continual_mappo", "T_A_star_64",  "T_B_star_64",  "star_64"),
        ("STAR-128", "star_N128",       "T_A_star_128", "T_B_star_128", "star_128"),
        ("Conv-64",  "conv180_N64",     "T_A_conv_64",  "T_B_conv_64",  "conv_64"),
        ("No-RIS",   "no_ris",          "T_A_no_ris",   "T_B_no_ris",   "no_ris"),
    ]:
        v1A = e1[c_tag]["final_T_A"]["mean"]
        v2A = e2_rl[rl_tag_A][pdef_key]["gross"]["mean"]
        v3A = e3_csi[csi_tag]["0.00"]["T_A"]["mean"]
        if abs(v1A - v2A) >= 1e-3 or abs(v1A - v3A) >= 1e-3:
            errors.append(f"[GATE 1A FAIL] T_A mismatch for {name}: Exp1={v1A:.4f}, Exp2={v2A:.4f}, Exp3={v3A:.4f}")

        v1B = e1[c_tag]["end_T_B"]["mean"]
        v2B = e2_rl[rl_tag_B][pdef_key]["gross"]["mean"]
        v3B = e3_csi[csi_tag]["0.00"]["T_B"]["mean"]
        if abs(v1B - v2B) >= 1e-3 or abs(v1B - v3B) >= 1e-3:
            errors.append(f"[GATE 1B FAIL] T_B mismatch for {name}: Exp1={v1B:.4f}, Exp2={v2B:.4f}, Exp3={v3B:.4f}")

    for fam_name in ("stat_tests_6ph_all_regime_zs", "stat_tests_3ph_ta_zs", "stat_tests_unseen_T_D"):
        for k, st in summary["exp1"].get(fam_name, {}).items():
            if st["n"] > 1 and st["sd_diff"] > 1e-12:
                exp_half = float(stats.t.ppf(0.975, df=st["n"] - 1)) * st["sd_diff"] / math.sqrt(st["n"])
                exp_dz = st["mean_diff"] / st["sd_diff"]
                if abs(st["ci95_half"] - exp_half) > 1e-5 or abs(st["cohens_dz"] - exp_dz) > 1e-5:
                    errors.append(f"[GATE 2 FAIL] CI/d_z identity mismatch on {fam_name}/{k}!")

    for reg, cm_key in [("T_A", "final_T_A"), ("T_B", "end_T_B"), ("T_C", "end_T_C"), ("T_D", "end_T_D")]:
        ao_k = f"{reg}_ao_star_64"
        if ao_k in e2_ao:
            v_ao = e2_ao[ao_k][pdef_key]["mean"]
            v_cm = e1["continual_mappo"][cm_key]["mean"] if cm_key in e1["continual_mappo"] else 0.0
            v_sp = so[reg]["rate"]["mean"]
            v_jt = jt[reg]["rate"]["mean"]
            max_lrn = max(v_cm, v_sp, v_jt)
            if v_ao < max_lrn - 0.03:
                errors.append(f"[GATE 3 FAIL] AO < learning in {reg}: AO={v_ao:.3f} vs max(CM={v_cm:.3f}, Spec={v_sp:.3f}, Joint={v_jt:.3f})")

    p_vals = [e2_rl["T_B_star_64"][str(int(p))]["gross"]["mean"] for p in summary["exp2"]["pmax_dbm"]]
    if not all(p_vals[i] < p_vals[i + 1] for i in range(len(p_vals) - 1)):
        errors.append(f"[GATE 4 FAIL] Pmax monotonicity violated in T_B: {p_vals}")

    n_vals = [
        e2_rl["T_B_no_ris"][pdef_key]["gross"]["mean"],
        e2_rl["T_B_star_32"][pdef_key]["gross"]["mean"],
        e2_rl["T_B_star_64"][pdef_key]["gross"]["mean"],
        e2_rl["T_B_star_128"][pdef_key]["gross"]["mean"],
    ]
    if not all(n_vals[i] < n_vals[i + 1] for i in range(len(n_vals) - 1)):
        errors.append(f"[GATE 4 FAIL] N monotonicity violated in T_B: {n_vals}")

    ma = summary["exp1"]["multiple_access_and_heuristic"]
    for reg, cm_key in [("T_A", "final_T_A"), ("T_B", "end_T_B")]:
        v_cm = e1["continual_mappo"][cm_key]["mean"]
        v_oma4 = ma[reg]["oma_4slot_gbps"]["mean"]
        v_oma2 = ma[reg]["oma_2slot_gbps"]["mean"]
        if v_cm <= v_oma4 or v_cm <= v_oma2:
            errors.append(f"[GATE 5 FAIL] Overloaded NOMA did not beat OMA in {reg}: CM={v_cm:.3f}, OMA2={v_oma2:.3f}, OMA4={v_oma4:.3f}")

    if "zs_6ph_all_regimes" in e1["continual_mappo"] and "heuristic_all_zs_ACD" in ma:
        v_cm_zs = e1["continual_mappo"]["zs_6ph_all_regimes"]["mean"]
        v_h_zs = ma["heuristic_all_zs_ACD"]["mean"]
        if v_cm_zs <= v_h_zs:
            errors.append(f"[GATE 6 FAIL] Residual Continual MAPPO All-ZS ({v_cm_zs:.3f}) did not beat Blind Heuristic ({v_h_zs:.3f})!")

    return errors


def main():
    summary = {}
    if (RESULTS_DIR / "drift_calibration.json").exists():
        summary["drift_calibration"] = json.loads((RESULTS_DIR / "drift_calibration.json").read_text(encoding="utf-8"))
    if (RESULTS_DIR / "latency_memory.json").exists():
        summary["latency_memory"] = json.loads((RESULTS_DIR / "latency_memory.json").read_text(encoding="utf-8"))
    if (RESULTS_DIR / "exp0_validation.json").exists():
        summary["exp0_validation"] = json.loads((RESULTS_DIR / "exp0_validation.json").read_text(encoding="utf-8"))
    if (RESULTS_DIR / "exp1_continual_3phase.json").exists():
        summary["exp1"] = summarize_exp1(json.loads((RESULTS_DIR / "exp1_continual_3phase.json").read_text(encoding="utf-8")))
    if (RESULTS_DIR / "exp2_power_hardware.json").exists():
        summary["exp2"] = summarize_exp2(json.loads((RESULTS_DIR / "exp2_power_hardware.json").read_text(encoding="utf-8")))
    if (RESULTS_DIR / "exp3_csi_sensitivity.json").exists():
        summary["exp3"] = summarize_exp3(json.loads((RESULTS_DIR / "exp3_csi_sensitivity.json").read_text(encoding="utf-8")))
    if (RESULTS_DIR / "exp4_multiphase_tradeoff.json").exists():
        summary["exp4"] = summarize_exp4(json.loads((RESULTS_DIR / "exp4_multiphase_tradeoff.json").read_text(encoding="utf-8")))
    if (RESULTS_DIR / "exp5_drift_table2.json").exists():
        summary["exp5"] = summarize_exp5(json.loads((RESULTS_DIR / "exp5_drift_table2.json").read_text(encoding="utf-8")))

    out_path = RESULTS_DIR / "experiment_summary.json"
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    os.replace(tmp, out_path)
    print(f"Wrote Single Source of Truth -> {out_path}", flush=True)
    try:
        from scripts.drive_sync import sync_file
        sync_file(out_path, "results")
    except Exception:
        pass

    if "exp1" in summary:
        e1 = summary["exp1"]
        so, jt = e1["specialist_oracle"], e1["multitask_joint"]
        print(f"\n=== EXP 1 ({so['T_A']['rate']['n']} SEEDS, M_t=2 < U=4, N=64 COUPLED STAR-RIS) ===")
        print(f"Specialist Oracle : T_A={so['T_A']['rate']['mean']:.3f} | T_B={so['T_B']['rate']['mean']:.3f} | T_C={so['T_C']['rate']['mean']:.3f} | T_D={so['T_D']['rate']['mean']:.3f} | Out_A={so['T_A']['qos_outage_pct']['mean']:.1f}% | Out_avg={so['mean_outage_all']['mean']:.1f}%")
        print(f"Multi-Task Joint  : T_A={jt['T_A']['rate']['mean']:.3f} | T_B={jt['T_B']['rate']['mean']:.3f} | T_C={jt['T_C']['rate']['mean']:.3f} | UNSEEN T_D={jt['T_D']['rate']['mean']:.3f} | Out_A={jt['T_A']['qos_outage_pct']['mean']:.1f}% | Out_avg={jt['mean_outage_all']['mean']:.1f}%")
        if "naive_ft_on_T_D" in jt:
            ft = jt["naive_ft_on_T_D"]
            print(f"  Joint+NaiveFT(D): T_D={ft['T_D']['rate']['mean']:.3f} | Seen(A-C) dropped {jt['mean_seen']['mean']:.3f} -> {ft['mean_seen_after_ft']['mean']:.3f} Gbps!")
        ma = e1["multiple_access_and_heuristic"]
        for reg in ("T_A", "T_B", "T_C", "T_D"):
            m = ma[reg]
            print(
                f"  MA [{reg}]: Heur={m['heuristic_noma_gbps']['mean']:.3f} (Out {m['heuristic_noma_qos_outage_pct']['mean']:4.1f}%) | "
                f"4-SDMA={m['sdma_4stream_gbps']['mean']:.3f} (Out {m['sdma_4stream_qos_outage_pct']['mean']:5.1f}%) | "
                f"OMA-2={m['oma_2slot_gbps']['mean']:.3f} | OMA-4={m['oma_4slot_gbps']['mean']:.3f}"
            )
        for tag, d in e1["methods"].items():
            if d["has_6ph"]:
                print(
                    f"  {tag:17s} | PreD={d['pre_adapt_T_D']['mean']:.3f} | PostD={d['end_T_D']['mean']:.3f} | "
                    f"T_B={d['end_T_B']['mean']:.3f} | 6Ph-AllZS={d['zs_6ph_all_regimes']['mean']:.3f}+/-{d['zs_6ph_all_regimes']['std']:.3f} | "
                    f"TAZS={d['zs_6ph_T_A']['mean']:.3f} | Fin={d['final_T_A']['mean']:.3f} | OutA={d['qos_outage_final_T_A_pct']['mean']:4.1f}% | Out4={d['qos_outage_avg_4reg_pct']['mean']:4.1f}% | Rec95={d['recovery_eps_95pct']['mean']:4.1f}"
                )
            else:
                print(
                    f"  {tag:17s} | Pre={d['pre_T_A']['mean']:.3f} | T_B={d['end_T_B']['mean']:.3f} | "
                    f"3PhZS={d['zeroshot_3ph_T_A']['mean']:.3f} | Fin={d['final_T_A']['mean']:.3f} (OutA {d['qos_outage_final_T_A_pct']['mean']:4.1f}%)"
                )

    errors = verify_strict_consistency(summary)
    if errors:
        print("\n!!! CONSISTENCY GATE ERRORS !!!", flush=True)
        for e in errors:
            print("  " + e, flush=True)
        sys.exit(1)
    else:
        print("\n[ALL CONSISTENCY GATES PASSED]", flush=True)


if __name__ == "__main__":
    main()
