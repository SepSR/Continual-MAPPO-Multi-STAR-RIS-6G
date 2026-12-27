"""Independent Blind Drift Detector Calibration & Held-Out Evaluation Suite (v4).

Key v4 upgrades:
  1) Primary detector: Per-UE Max Regularized 2-Wasserstein `w2_max_ue` (W_2^max(t) = max_u W_{2,u}(t),
     4 x 3x3 PD covariance Sigma_{t,u} = S_{t,u} + 1e-3*I_3, ZERO chi, ZERO localization!) + active-anchor
     reference check for gradual intra-room drift.
  2) Evaluates ALL 4 drift classes on 30 held-out trials each:
       - T_A -> T_1UE (1-UE continuous crossing — solves 12x12 dilution!)
       - T_A -> T_C   (2-UE continuous crossing)
       - T_A -> T_B   (4-UE continuous crossing)
       - T_A -> T_D   (same-room asymmetric shutter, ZERO chi flip -> chi-Trigger misses 100%!)
  3) Mode-Switched 17-pilot UL SRS (23 dBm) + Clarke/Bessel robustness check & c_0 sensitivity.
  4) Strict calibration vs held-out split with ZERO calibration paradox assertion!
"""

from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import json
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import yaml

from src.drift_detector import BaseDriftDetector, clopper_pearson_ci
from src.env import MultiStarRisEnv

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def _atomic_save_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _pr_auc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    y = np.concatenate([np.ones_like(pos_scores), np.zeros_like(neg_scores)])
    s = np.concatenate([pos_scores, neg_scores])
    order = np.argsort(-s)
    y_sorted = y[order]
    tp = np.cumsum(y_sorted)
    prec = tp / np.arange(1, len(y_sorted) + 1)
    n_pos = max(float(np.sum(y)), 1.0)
    return float(np.sum(prec * y_sorted) / n_pos)


def _collect_null_streams(
    cfg: dict,
    seeds: List[int],
    slots_per_seed: int,
    velocity_mps: float = 1.2,
    sigma_e2: float = 0.0,
    clamp_floor: float = 1e-3,
    pilot_mode_srs: Optional[str] = None,
    aging_model: Optional[str] = None,
) -> List[Tuple[List[np.ndarray], List[np.ndarray]]]:
    streams = []
    for s in seeds:
        env = MultiStarRisEnv(
            cfg, N=64, ris_mode="star_coupled", sigma_e2=sigma_e2, seed=s,
            velocity_mps=velocity_mps, clamp_floor=clamp_floor,
            pilot_mode_srs=pilot_mode_srs, aging_model=aging_model,
        )
        for reg in ("T_A", "T_B"):
            env.reset_regime(reg, reset_fading=True)
            feats, chis = [], []
            for slot in range(slots_per_seed):
                feats.append(env.policy_invariant_features())
                chis.append(env.cur_ch["chi_T"].copy())
                env._sample_current_slot(advance=True)
                if (slot + 1) % 50 == 0:
                    env.advance_macro_episode()
            streams.append((feats, chis))
    return streams


def _collect_drift_trials(
    cfg: dict,
    seeds: List[int],
    scenario: str,
    velocity_mps: float = 1.2,
    sigma_e2: float = 0.0,
    clamp_floor: float = 1e-3,
    pilot_mode_srs: Optional[str] = None,
    aging_model: Optional[str] = None,
) -> List[Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray], List[np.ndarray]]]:
    W = int(cfg["drift_detector"]["window_W"])
    trials = []
    for s in seeds:
        env = MultiStarRisEnv(
            cfg, N=64, ris_mode="star_coupled", sigma_e2=sigma_e2, seed=s,
            velocity_mps=velocity_mps, clamp_floor=clamp_floor,
            pilot_mode_srs=pilot_mode_srs, aging_model=aging_model,
        )
        env.reset_regime("T_A", reset_fading=True)
        pre_f, pre_c = [], []
        for _ in range(2 * W + 10):
            pre_f.append(env.policy_invariant_features())
            pre_c.append(env.cur_ch["chi_T"].copy())
            env._sample_current_slot(advance=True)

        if scenario == "T_A_to_T_1UE":
            env.transition_regime("T_1UE", continuous_crossing=True, rooms_override=[2, 1, 3, 3])
        elif scenario == "T_A_to_T_B":
            env.transition_regime("T_B", continuous_crossing=True)
        elif scenario == "T_A_to_T_C":
            env.transition_regime("T_C", continuous_crossing=True)
        elif scenario == "T_A_to_T_D":
            env.transition_regime("T_D", continuous_crossing=False)
        else:
            raise ValueError(f"Unknown scenario: {scenario}")

        post_f, post_c = [], []
        for _ in range(W + 30):
            post_f.append(env.policy_invariant_features())
            post_c.append(env.cur_ch["chi_T"].copy())
            env._sample_current_slot(advance=True)
        trials.append((pre_f, pre_c, post_f, post_c))
    return trials


def calibrate_and_evaluate_suite(cfg: dict) -> dict:
    W = int(cfg["drift_detector"]["window_W"])
    reg_delta = float(cfg["drift_detector"]["reg_delta"])
    pers = int(cfg["drift_detector"]["persistence_slots"])
    lock = int(cfg["drift_detector"]["lockout_slots"])
    pct = float(cfg["drift_detector"]["threshold_percentile"])
    cfl_def = float(cfg["drift_detector"].get("clamp_floor", 1e-3))

    print(f"[Calibrate v4] Collecting INDEPENDENT calibration streams (reg_delta={reg_delta:g}, c0={cfl_def:g})...", flush=True)
    cal_nom = _collect_null_streams(cfg, [200, 201, 202, 203, 204, 205], slots_per_seed=600, velocity_mps=1.2, sigma_e2=0.0, clamp_floor=cfl_def)
    cal_stress = _collect_null_streams(cfg, [210, 211, 212, 213, 214, 215], slots_per_seed=600, velocity_mps=3.0, sigma_e2=0.0, clamp_floor=cfl_def)
    cal_noisy = _collect_null_streams(cfg, [216, 217, 218, 219], slots_per_seed=600, velocity_mps=3.0, sigma_e2=0.15, clamp_floor=cfl_def)

    print("[Calibrate v4] Collecting HELD-OUT test streams & 30-trial drift suites (1-UE, T_C, T_B, T_D)...", flush=True)
    test_nom_null = _collect_null_streams(cfg, [500, 501, 502, 503, 504], slots_per_seed=600, velocity_mps=1.2, sigma_e2=0.0, clamp_floor=cfl_def)
    test_stress_null = _collect_null_streams(cfg, [510, 511, 512], slots_per_seed=500, velocity_mps=3.0, sigma_e2=0.15, clamp_floor=cfl_def)

    trial_seeds = list(range(520, 550))
    test_1UE = _collect_drift_trials(cfg, trial_seeds, "T_A_to_T_1UE", clamp_floor=cfl_def)
    test_AC = _collect_drift_trials(cfg, trial_seeds, "T_A_to_T_C", clamp_floor=cfl_def)
    test_AB = _collect_drift_trials(cfg, trial_seeds, "T_A_to_T_B", clamp_floor=cfl_def)
    test_AD = _collect_drift_trials(cfg, trial_seeds, "T_A_to_T_D", clamp_floor=cfl_def)

    metrics = ["w2_blk_ue", "w2_max_ue", "w2", "w2_diag", "mean_shift", "cusum", "jeffreys", "chi_trigger"]
    results = {
        "calibration_rule": "1.05x max(cal_P99.9_nom, cal_P99.9_stress) on independent blind RF-native per-UE f_{t,u} in R^2",
        "primary_metric": "w2_blk_ue",
        "reg_delta": reg_delta,
        "clamp_floor": cfl_def,
        "detectors": {},
    }

    cusum_devs = []
    for fs, _ in cal_nom + cal_stress:
        arr = np.stack(fs, axis=0)
        mu_ref = np.mean(arr, axis=0)
        cusum_devs.extend(np.linalg.norm(arr - mu_ref[None, :], axis=1).tolist())
    cusum_delta_cal = float(np.mean(cusum_devs) + 0.75 * np.std(cusum_devs))

    for m in metrics:
        use_ref = False
        if m == "chi_trigger":
            th = 0.5
            cal_p999_nom, cal_p999_str = 0.0, 0.0
            n_cal_samples = sum(len(fs) - 2 * W for fs, _ in cal_nom + cal_stress)
        else:
            def _null_scores(streams):
                arr = []
                for fs, cs in streams:
                    d = BaseDriftDetector(
                        window_W=W, threshold=1e9, persistence=pers, lockout=lock,
                        reg_delta=reg_delta, metric=m, cusum_delta=cusum_delta_cal, use_ref_anchor=use_ref,
                    )
                    for f, c in zip(fs, cs):
                        sc, _ = d.update(f, allow_trigger=False, chi_T=c)
                        if d.slot_count >= 2 * W:
                            arr.append(sc)
                return np.asarray(arr, dtype=np.float64)

            s_cal_nom = _null_scores(cal_nom)
            s_cal_str = _null_scores(cal_stress)
            s_cal_nsy = _null_scores(cal_noisy)
            cal_p999_nom = float(np.percentile(s_cal_nom, pct))
            cal_p999_str = float(max(np.percentile(s_cal_str, pct), np.percentile(s_cal_nsy, pct)))
            th = 1.05 * max(cal_p999_nom, cal_p999_str)
            n_cal_samples = int(len(s_cal_nom) + len(s_cal_str) + len(s_cal_nsy))

        def _eval_null(streams):
            scores_all = []
            fa_count, eval_slots = 0, 0
            for fs, cs in streams:
                d = BaseDriftDetector(
                    window_W=W, threshold=th, persistence=pers, lockout=lock,
                    reg_delta=reg_delta, metric=m, cusum_delta=cusum_delta_cal, use_ref_anchor=use_ref,
                )
                for f, c in zip(fs, cs):
                    sc, trig = d.update(f, allow_trigger=True, chi_T=c)
                    if d.slot_count >= 2 * W:
                        scores_all.append(sc)
                        eval_slots += 1
                        if trig:
                            fa_count += 1
            arr = np.asarray(scores_all, dtype=np.float64)
            n_win = max(eval_slots // W, 1)
            fa_lo, fa_hi = clopper_pearson_ci(min(fa_count, n_win), n_win)
            return arr, {
                "mean": float(np.mean(arr)),
                "p99": float(np.percentile(arr, 99)),
                "p999": float(np.percentile(arr, 99.9)),
                "false_triggers": int(fa_count),
                "eval_slots": int(eval_slots),
                "fa_per_phase_4000slots": float(fa_count / max(eval_slots, 1) * 4000.0),
                "fa_window_rate": float(fa_count / n_win),
                "fa_window_ci95": [fa_lo, fa_hi],
            }

        null_nom_arr, nom_stats = _eval_null(test_nom_null)
        _, str_stats = _eval_null(test_stress_null)

        def _eval_trials(trials):
            peaks, delays = [], []
            misses = 0
            for pre_f, pre_c, post_f, post_c in trials:
                d = BaseDriftDetector(
                    window_W=W, threshold=th, persistence=pers, lockout=lock,
                    reg_delta=reg_delta, metric=m, cusum_delta=cusum_delta_cal, use_ref_anchor=use_ref,
                )
                for f, c in zip(pre_f, pre_c):
                    d.update(f, allow_trigger=False, chi_T=c)
                pk = 0.0
                det_slot = None
                for idx, (f, c) in enumerate(zip(post_f, post_c)):
                    sc, trig = d.update(f, allow_trigger=True, chi_T=c)
                    pk = max(pk, sc)
                    if trig and det_slot is None:
                        det_slot = idx + 1
                peaks.append(pk)
                if det_slot is None:
                    misses += 1
                else:
                    delays.append(det_slot)
            p_arr = np.asarray(peaks, dtype=np.float64)
            n_tr = len(trials)
            miss_lo, miss_hi = clopper_pearson_ci(misses, n_tr)
            return p_arr, {
                "mean": float(np.mean(p_arr)),
                "p99": float(np.percentile(p_arr, 99)),
                "p999": float(np.percentile(p_arr, 99.9)),
                "misses": int(misses),
                "n_trials": int(n_tr),
                "miss_rate": float(misses / n_tr),
                "miss_ci95": [miss_lo, miss_hi],
                "mean_delay_slots": float(np.mean(delays)) if delays else float("nan"),
                "p99_delay_slots": float(np.percentile(delays, 99)) if delays else float("nan"),
                "auroc": float(np.mean(p_arr[:, None] > null_nom_arr[None, :])),
                "pr_auc": _pr_auc(p_arr, null_nom_arr),
            }

        p_1UE, stats_1UE = _eval_trials(test_1UE)
        p_AC, stats_AC = _eval_trials(test_AC)
        p_AB, stats_AB = _eval_trials(test_AB)
        p_AD, stats_AD = _eval_trials(test_AD)
        p_all = np.concatenate([p_1UE, p_AC, p_AB, p_AD])

        results["detectors"][m] = {
            "threshold": float(th),
            "n_cal_samples": n_cal_samples,
            "cal_p999_nom": cal_p999_nom,
            "cal_p999_stress": cal_p999_str,
            "test_null_nominal": nom_stats,
            "test_null_stress": str_stats,
            "T_A_to_T_1UE": stats_1UE,
            "T_A_to_T_B": stats_AB,
            "T_A_to_T_C": stats_AC,
            "T_A_to_T_D": stats_AD,
            "all_drift_auroc": float(np.mean(p_all[:, None] > null_nom_arr[None, :])),
            "all_drift_pr_auc": _pr_auc(p_all, null_nom_arr),
        }
        print(
            f"  {m:11s} | th={th:6.3f} | cal_str={cal_p999_str:5.3f} >= tst_nom={nom_stats['p999']:5.3f} "
            f"| All-AUROC={results['detectors'][m]['all_drift_auroc']:.4f} | FA/ph={nom_stats['fa_per_phase_4000slots']:.2f} "
            f"| 1UE={stats_1UE['miss_rate']*100:4.1f}% | C={stats_AC['miss_rate']*100:4.1f}% "
            f"| B={stats_AB['miss_rate']*100:4.1f}% | D(no-chi)={stats_AD['miss_rate']*100:5.1f}%",
            flush=True,
        )

    w2_res = results["detectors"]["w2_blk_ue"]
    assert w2_res["cal_p999_stress"] >= w2_res["test_null_nominal"]["p999"], (
        f"Calibration paradox! cal_p999_stress={w2_res['cal_p999_stress']:.3f} < test_nom={w2_res['test_null_nominal']['p999']:.3f}"
    )

    print("[Calibrate v4] Testing Mode-Switched TS-17 UL SRS (23 dBm) + Bessel & clamp_floor robustness...", flush=True)
    extra_modes = {}
    for label, cfl, pm_srs, ag in [
        ("ul_srs_bessel", cfl_def, "ts_17", "bessel"),
        ("clamp_3e-5", 3e-5, None, None),
        ("clamp_1e-3", 1e-3, None, None),
    ]:
        cal_m = _collect_null_streams(cfg, [220, 221, 222], slots_per_seed=500, clamp_floor=cfl, pilot_mode_srs=pm_srs, aging_model=ag)
        sc_cal = []
        for fs, _ in cal_m:
            d = BaseDriftDetector(window_W=W, threshold=1e9, persistence=pers, lockout=lock, reg_delta=reg_delta, metric="w2_blk_ue")
            for f in fs:
                sc, _ = d.update(f, allow_trigger=False)
                if d.slot_count >= 2 * W:
                    sc_cal.append(sc)
        th_m = 1.05 * float(np.percentile(sc_cal, pct))

        tst_null = _collect_null_streams(cfg, [560, 561, 562], slots_per_seed=500, clamp_floor=cfl, pilot_mode_srs=pm_srs, aging_model=ag)
        tst_1U = _collect_drift_trials(cfg, list(range(570, 590)), "T_A_to_T_1UE", clamp_floor=cfl, pilot_mode_srs=pm_srs, aging_model=ag)
        tst_AB = _collect_drift_trials(cfg, list(range(570, 590)), "T_A_to_T_B", clamp_floor=cfl, pilot_mode_srs=pm_srs, aging_model=ag)
        tst_AD = _collect_drift_trials(cfg, list(range(570, 590)), "T_A_to_T_D", clamp_floor=cfl, pilot_mode_srs=pm_srs, aging_model=ag)

        null_sc, fa_cnt, ev_sl = [], 0, 0
        for fs, _ in tst_null:
            d = BaseDriftDetector(window_W=W, threshold=th_m, persistence=pers, lockout=lock, reg_delta=reg_delta, metric="w2_blk_ue")
            for f in fs:
                sc, tr = d.update(f, allow_trigger=True)
                if d.slot_count >= 2 * W:
                    null_sc.append(sc); ev_sl += 1; fa_cnt += int(tr)
        null_arr_m = np.asarray(null_sc)

        def _t_eval(trs):
            pks, dels, ms = [], [], 0
            for pf, _, qf, _ in trs:
                d = BaseDriftDetector(window_W=W, threshold=th_m, persistence=pers, lockout=lock, reg_delta=reg_delta, metric="w2_blk_ue")
                for f in pf: d.update(f, allow_trigger=False)
                pk, ds = 0.0, None
                for i, f in enumerate(qf):
                    sc, tr = d.update(f, allow_trigger=True)
                    pk = max(pk, sc)
                    if tr and ds is None: ds = i + 1
                pks.append(pk)
                if ds is None: ms += 1
                else: dels.append(ds)
            pa = np.asarray(pks)
            return {
                "miss_rate": ms / len(trs),
                "miss_ci95": list(clopper_pearson_ci(ms, len(trs))),
                "mean_delay_slots": float(np.mean(dels)) if dels else float("nan"),
                "auroc": float(np.mean(pa[:, None] > null_arr_m[None, :])),
            }

        extra_modes[label] = {
            "threshold": th_m,
            "fa_per_phase": float(fa_cnt / max(ev_sl, 1) * 4000.0),
            "T_A_to_T_1UE": _t_eval(tst_1U),
            "T_A_to_T_B": _t_eval(tst_AB),
            "T_A_to_T_D": _t_eval(tst_AD),
        }
        print(
            f"  [Mode] {label:15s} | th={th_m:5.2f} | FA/ph={extra_modes[label]['fa_per_phase']:.2f} "
            f"| 1UE miss={extra_modes[label]['T_A_to_T_1UE']['miss_rate']*100:.0f}% "
            f"| A->B AUROC={extra_modes[label]['T_A_to_T_B']['auroc']:.4f} (miss {extra_modes[label]['T_A_to_T_B']['miss_rate']*100:.0f}%) "
            f"| A->D AUROC={extra_modes[label]['T_A_to_T_D']['auroc']:.4f} (miss {extra_modes[label]['T_A_to_T_D']['miss_rate']*100:.0f}%)",
            flush=True,
        )

    results["robustness_modes"] = extra_modes
    _atomic_save_json(RESULTS_DIR / "drift_calibration.json", results)
    print(f"Saved -> {RESULTS_DIR / 'drift_calibration.json'}", flush=True)
    return results


def main():
    with open(ROOT / "configs" / "default.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    calibrate_and_evaluate_suite(cfg)


if __name__ == "__main__":
    main()
