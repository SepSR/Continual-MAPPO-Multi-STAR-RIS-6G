"""Unified 10-Seed v4 Experiment Suite (Speed-Engineered Single Source of Truth — IEEE WCL Final Revision).

Hardware-engineered for Intel Core i5-1135G7 (4C/8T) targeting ~18-24 min total wall time:
  - Single-threaded BLAS/OpenMP/PyTorch inside every worker (`max_workers = 6`).
  - Unbuffered per-job progress logging with elapsed time & ETA (`flush=True`) + atomic JSON saves.
  - Lossless Phase-1 checkpoint branching + exact Block-1 reuse inside Block 2 (33 dBm) & Block 4 (lambda=0, 5k).
  - Exact Mode-Switched TS-Pilot / ES-Data (Wu et al., IEEE CL 2022: ts_17 & ts_33), blind 2D per-UE
    block-diagonal 2-Wasserstein detector (`w2_blk_ue`), QoS-fair Blind Heuristic, 2-UE scheduled WMMSE
    SDMA-TDMA + M_t=4 ablation, Pre-Adapt vs Post-Adapt T_D + Joint Naive-FT forgetting, homogeneous
    Ep-400 all-regime outages, coupled-phase penalty in mixed T_C, full-link self-blocking ablation,
    and AO gap decomposition!
"""

from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
import ctypes
import gc
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import yaml

torch.set_num_threads(1)

from src.ao_optimizer import closed_form_heuristic_solution, solve_ao_clustered_noma
from src.baselines import CentralizedPPOTrainer, evaluate_closed_form_heuristic_suite
from src.drift_detector import BaseDriftDetector
from src.env import (
    MultiStarRisEnv,
    compute_effective_channels,
    decode_bs_action_structured,
    evaluate_clustered_noma,
)
from src.mappo import MAPPOTrainer, REGIME_SEED_BASE

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
CKPT_DIR = RESULTS_DIR / "checkpoints_v5"
JOB_CACHE_DIR = CKPT_DIR / "job_cache"
RESULTS_DIR.mkdir(exist_ok=True)
CKPT_DIR.mkdir(exist_ok=True)
JOB_CACHE_DIR.mkdir(exist_ok=True)


def _sync_result_to_drive(path: Path) -> None:
    """Continuously sync completed block JSON to Google Drive (Milestone 2) without ever halting compute."""
    try:
        from scripts.drive_sync import sync_file
        sync_file(path, "results")
    except Exception as exc:
        print(f"  [DriveSync][WARN] Non-fatal sync error for {path.name}: {exc}", flush=True)


def _worker_init() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    # Keep UI & display driver 100% smooth on Windows Intel Iris Xe (BELOW_NORMAL_PRIORITY_CLASS)
    if sys.platform == "win32":
        try:
            ctypes.windll.kernel32.SetPriorityClass(
                ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000
            )
        except Exception:
            pass
    else:
        try:
            os.nice(10)
        except Exception:
            pass


def _load_cfg() -> dict:
    with open(ROOT / "configs" / "default.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _load_w2_threshold(default: float = 0.82) -> Tuple[str, float]:
    p = RESULTS_DIR / "drift_calibration.json"
    if p.exists():
        d = json.loads(p.read_text(encoding="utf-8"))
        pm = str(d.get("primary_metric", "w2_blk_ue"))
        if pm in d["detectors"]:
            return pm, float(d["detectors"][pm]["threshold"])
    return "w2_blk_ue", default


def _load_val_hyperparams(cfg: dict) -> dict:
    p = RESULTS_DIR / "exp0_validation.json"
    if p.exists():
        d = json.loads(p.read_text(encoding="utf-8"))
        if "selected" in d:
            return d["selected"]
    m = cfg["marl"]
    return {
        "continual_mappo": {"lambda_actor": float(m["ewc_lambda_actor"]), "lambda_critic": 0.0},
        "actor_only_ewc": {"lambda_actor": float(m["ewc_lambda_actor"]), "lambda_critic": 0.0},
        "online_ewc": {"lambda_actor": float(m["ewc_lambda_actor"]), "lambda_critic": 0.0, "ewc_gamma": 0.70},
        "continual_mas": {"lambda_actor": float(m["mas_lambda_actor"]), "lambda_critic": float(m["mas_lambda_critic"])},
        "continual_l2": {"lambda_actor": float(m["l2_lambda"]), "lambda_critic": float(m["l2_lambda"])},
        "continual_clear": {"replay_bc_coef": float(m["replay_bc_coef"])},
    }


def _atomic_save(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


_GLOBAL_DEADLINE_S: float | None = None


class _CheckpointPause(Exception):
    """Raised when --max-minutes graceful checkpoint deadline is reached after draining in-flight workers."""


def _run_pool(fn, jobs: List[dict], max_workers: int, label: str, cache_prefix: str | None = None) -> List[dict]:
    """Execute job pool with optional per-job atomic disk caching so restarts NEVER lose completed work!"""
    t0 = time.perf_counter()
    n = len(jobs)
    out: List[dict | None] = [None] * n
    if n == 0:
        return out

    pending_idx: List[int] = []
    cached_cnt = 0
    for i, j in enumerate(jobs):
        if cache_prefix is not None:
            key = j.get("_cache_key", str(i))
            cp = JOB_CACHE_DIR / f"{cache_prefix}__{key}.json"
            if cp.exists():
                try:
                    out[i] = json.loads(cp.read_text(encoding="utf-8"))
                    cached_cnt += 1
                    continue
                except Exception:
                    pass
        pending_idx.append(i)

    if cached_cnt > 0:
        print(f"  [{label}] Loaded {cached_cnt}/{n} cached jobs from disk; running {len(pending_idx)} remaining...", flush=True)
    if not pending_idx:
        return out

    def _save_job(i_idx: int, res_obj: dict) -> None:
        if cache_prefix is not None:
            key = jobs[i_idx].get("_cache_key", str(i_idx))
            cp = JOB_CACHE_DIR / f"{cache_prefix}__{key}.json"
            tmp = cp.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(res_obj), encoding="utf-8")
            os.replace(tmp, cp)

    m = len(pending_idx)
    if max_workers <= 1 or m == 1:
        for k_i, idx in enumerate(pending_idx):
            if _GLOBAL_DEADLINE_S is not None and time.perf_counter() >= _GLOBAL_DEADLINE_S:
                print(f"  [{label}] Graceful checkpoint pause at {cached_cnt+k_i}/{n} done.", flush=True)
                raise _CheckpointPause()
            res_obj = fn(jobs[idx])
            out[idx] = res_obj
            _save_job(idx, res_obj)
            el = time.perf_counter() - t0
            eta = el / (k_i + 1) * (m - k_i - 1)
            print(f"  [{label}] {cached_cnt+k_i+1}/{n} done | elapsed {el:.1f}s | ETA {eta:.1f}s", flush=True)
        return out

    from concurrent.futures import FIRST_COMPLETED, wait

    done_cnt = 0
    paused = False
    it_pending = iter(pending_idx)
    with ProcessPoolExecutor(max_workers=max_workers, initializer=_worker_init) as ex:
        active = {}
        for _ in range(min(max_workers, m)):
            idx = next(it_pending)
            active[ex.submit(fn, jobs[idx])] = idx
        while active:
            done_futs, _ = wait(active.keys(), return_when=FIRST_COMPLETED)
            for fut in done_futs:
                idx = active.pop(fut)
                res_obj = fut.result()
                out[idx] = res_obj
                _save_job(idx, res_obj)
                done_cnt += 1
                el = time.perf_counter() - t0
                eta = el / done_cnt * (m - done_cnt)
                if done_cnt == m or done_cnt % max(1, min(6, m // 10 or 1)) == 0 or m <= 12:
                    print(f"  [{label}] {cached_cnt+done_cnt}/{n} done | elapsed {el:.1f}s | ETA {eta:.1f}s", flush=True)
                if not paused:
                    if _GLOBAL_DEADLINE_S is not None and time.perf_counter() >= _GLOBAL_DEADLINE_S:
                        paused = True
                        print(f"  [{label}] Reached graceful checkpoint deadline; draining {len(active)} in-flight worker(s)...", flush=True)
                    else:
                        nxt = next(it_pending, None)
                        if nxt is not None:
                            active[ex.submit(fn, jobs[nxt])] = nxt
    if paused and done_cnt < m:
        print(f"  [{label}] Graceful checkpoint saved ({cached_cnt+done_cnt}/{n} cached on disk).", flush=True)
        raise _CheckpointPause()
    return out


# =============================================================================
# Top-level multiprocessing workers
# =============================================================================

def _worker_phase1_ckpt(args: dict) -> dict:
    """Train Phase-1 (T_A) once per seed, saving exact checkpoint for lossless branching."""
    cfg = _load_cfg()
    seed = int(args["seed"])
    eps = int(args["eps"])
    th = float(args["w2_th"])
    det_metric = str(args.get("det_metric", "w2_blk_ue"))
    N = int(cfg["system"]["N_elements_default"])
    ris_mode = str(cfg["system"]["ris_mode_default"])
    Pmax_def = float(cfg["system"]["Pmax_dbm"])
    eval_eps = int(cfg["experiments"]["eval_suite_episodes"])

    env = MultiStarRisEnv(cfg, N=N, ris_mode=ris_mode, sigma_e2=0.0, Pmax_dbm=Pmax_def, seed=seed)
    tr = MAPPOTrainer(cfg, env, method="continual_mappo", detector_metric=det_metric, detector_threshold=th, seed=seed)
    res = tr.run_sequence(["T_A"], episodes_per_phase=eps, record_heldout_curve=True, eval_all_regimes_at_end=False)
    pre_ev = tr.evaluate_heldout("T_A", eval_seed=REGIME_SEED_BASE["T_A"] + seed, n_episodes=eval_eps)

    ckpt = tr.export_checkpoint()
    ckpt["pre_T_A"] = pre_ev
    ckpt["p1_heldout_curve"] = res["heldout_curve"]
    ckpt["p1_time_s"] = res["total_time_s"]
    torch.save(ckpt, CKPT_DIR / f"seed_{seed}.pt")
    return {"seed": seed, "pre_T_A": pre_ev["mean_rate"], "qos_out": pre_ev["qos_outage_pct"], "time_s": res["total_time_s"]}


def _worker_cl_run(args: dict) -> dict:
    cfg = _load_cfg()
    seed = int(args["seed"])
    method = str(args["method"])
    seq = list(args["seq"])
    eps = int(args["eps"])
    N = int(args.get("N", cfg["system"]["N_elements_default"]))
    ris_mode = str(args.get("ris_mode", cfg["system"]["ris_mode_default"]))
    sigma_e2 = float(args.get("sigma_e2", 0.0))
    Pmax_dbm = float(args.get("Pmax_dbm", cfg["system"]["Pmax_dbm"]))
    th = float(args.get("det_th", 0.82))
    det_metric = str(args.get("det_metric", "w2_blk_ue"))
    lam_a = args.get("lambda_actor", None)
    lam_c = args.get("lambda_critic", None)
    ewc_gam = args.get("ewc_gamma", None)
    bc_coef = args.get("replay_bc_coef", None)
    gamma_ov = args.get("gamma_override", None)
    reward_mode = str(args.get("reward_mode", "true"))
    bs_pm = str(args.get("bs_param_mode", "rzf_per_interferer"))
    ris_pm = str(args.get("ris_param_mode", "uniform_es_null"))
    mob_pat = str(args.get("mobility_pattern", "sync"))
    use_fifo = bool(args.get("use_fifo_delay", True))
    buf_strat = str(args.get("buffer_strategy", "reservoir"))
    use_dsnap = bool(args.get("use_delayed_snapshot", True))
    norm_f = bool(args.get("normalize_fisher", True))
    record_ho = bool(args.get("record_heldout_curve", False))
    record_re_only = bool(args.get("record_reentry_only", False))
    stop_zs = bool(args.get("stop_at_final_zeroshot", False))
    collect_sinr = bool(args.get("collect_sinr", False))
    branch_p1 = bool(args.get("branch_phase1", False))
    save_final_tag = args.get("save_final_tag", None)
    save_tb_tag = args.get("save_tb_tag", None)
    aging_model = args.get("aging_model", None)
    pilot_mode_srs = args.get("pilot_mode_srs", None)
    use_res = args.get("use_residual_policy", None)
    use_pd = args.get("use_primal_dual_qos", None)
    res_logstd = args.get("residual_init_log_std", None)
    qos_tgt = args.get("qos_target_violation", None)

    env = MultiStarRisEnv(
        cfg, N=N, ris_mode=ris_mode, sigma_e2=sigma_e2, Pmax_dbm=Pmax_dbm, seed=seed,
        reward_mode=reward_mode, bs_param_mode=bs_pm, ris_param_mode=ris_pm,
        aging_model=aging_model, pilot_mode_srs=pilot_mode_srs,
    )
    tr = MAPPOTrainer(
        cfg, env, method=method, detector_metric=det_metric, detector_threshold=th,
        lambda_actor_override=lam_a, lambda_critic_override=lam_c, gamma_override=gamma_ov,
        ewc_gamma_override=ewc_gam, replay_bc_coef_override=bc_coef,
        use_fifo_delay=use_fifo, buffer_strategy=buf_strat, use_delayed_snapshot=use_dsnap,
        normalize_fisher=norm_f, use_residual_policy=use_res, use_primal_dual_qos=use_pd,
        residual_init_log_std_override=res_logstd, qos_target_violation_override=qos_tgt,
        seed=seed,
    )

    p1_curve = {}
    p1_time = 0.0
    preloaded_ev = None
    start_phase = 0
    if branch_p1:
        ckpt = torch.load(CKPT_DIR / f"seed_{seed}.pt", weights_only=False)
        tr.load_checkpoint(ckpt, load_optimizers=True)
        preloaded_ev = {"pre_T_A": ckpt["pre_T_A"]}
        p1_curve = ckpt["p1_heldout_curve"]
        p1_time = float(ckpt["p1_time_s"])
        start_phase = 1

    tb_ckpt_path = str(CKPT_DIR / f"tb33_{save_tb_tag}_seed_{seed}.pt") if save_tb_tag is not None else None
    is_6ph_full = (len(seq) == 6)
    ep400_ckpt_path = str(CKPT_DIR / f"final_{save_final_tag}_seed_{seed}.pt") if (save_final_tag is not None and is_6ph_full) else None

    res = tr.run_sequence(
        seq, episodes_per_phase=eps, continuous_crossing=True,
        collect_sinr_in_last_phase=False, record_heldout_curve=record_ho,
        record_reentry_only=record_re_only, stop_at_final_zeroshot=stop_zs,
        start_phase_idx=start_phase, preloaded_eval_history=preloaded_ev,
        eval_all_regimes_at_end=(not stop_zs), mobility_pattern=mob_pat,
        save_phase1_end_ckpt_path=tb_ckpt_path,
        save_ep400_ckpt_path=ep400_ckpt_path,
        collect_sinr_at_ep400=(collect_sinr and is_6ph_full),
    )

    if branch_p1:
        merged_curve = {int(k): float(v) for k, v in p1_curve.items()}
        for k, v in res["heldout_curve"].items():
            merged_curve[int(k)] = float(v)
        res["heldout_curve"] = merged_curve
        res["total_time_s"] = float(res["total_time_s"] + p1_time)

    # For 3-phase hardware runs, save final_T_A checkpoint & collect SINR at end
    if save_final_tag is not None and not is_6ph_full:
        torch.save(tr.export_checkpoint(), CKPT_DIR / f"final_{save_final_tag}_seed_{seed}.pt")

    if collect_sinr and not is_6ph_full:
        eval_eps = int(cfg["experiments"]["eval_suite_episodes"])
        ev_sinr = tr.evaluate_heldout("T_A", eval_seed=REGIME_SEED_BASE["T_A"] + seed, n_episodes=eval_eps, collect_sinr=True)
        res["sinr_samples_db"] = [float(x) for x in ev_sinr["sinr_samples_db"]]
    elif not (collect_sinr and is_6ph_full):
        res["sinr_samples_db"] = []

    res["meta"] = args
    return res


def _worker_specialist_and_joint(args: dict) -> dict:
    """Train Specialist Oracle (220 ep cosine LR across T_A..T_D), Multi-Task Joint (280 ep on T_A..T_C ONLY +
    Naive-FT forgetting check on T_D!), QoS-Fair Blind Heuristic + 4-SDMA + 2-UE WMMSE SDMA-TDMA + OMA-4,
    plus 5-seed M_t=4 non-overloaded comparison!"""
    cfg = _load_cfg()
    seed = int(args["seed"])
    run_mt4 = bool(args.get("run_mt4", False))
    or_eps = int(cfg["marl"]["oracle_episodes"])
    joint_eps = int(cfg["marl"]["joint_episodes"])
    eval_eps = int(cfg["experiments"]["eval_suite_episodes"])
    N = int(cfg["system"]["N_elements_default"])
    ris_mode = str(cfg["system"]["ris_mode_default"])
    Pmax_def = float(cfg["system"]["Pmax_dbm"])

    spec_out = {}
    spec_time = 0.0
    for reg, base in REGIME_SEED_BASE.items():
        env = MultiStarRisEnv(cfg, N=N, ris_mode=ris_mode, sigma_e2=0.0, Pmax_dbm=Pmax_def, seed=seed)
        tr = MAPPOTrainer(cfg, env, method="standard_mappo", seed=seed)
        r = tr.run_sequence(
            [reg], episodes_per_phase=or_eps, cosine_lr_total_eps=or_eps,
            eval_all_regimes_at_end=False, reset_each_episode=True,
        )
        spec_time += r["total_time_s"]
        spec_out[reg] = tr.evaluate_heldout(reg, eval_seed=base + seed, n_episodes=eval_eps)
    spec_out["mean_seen_regimes"] = float(np.mean([spec_out[r]["mean_rate"] for r in ("T_A", "T_B", "T_C")]))
    spec_out["mean_all_regimes"] = float(np.mean([spec_out[r]["mean_rate"] for r in ("T_A", "T_B", "T_C", "T_D")]))
    spec_out["mean_outage_all_regimes"] = float(np.mean([spec_out[r]["qos_outage_pct"] for r in ("T_A", "T_B", "T_C", "T_D")]))

    env_j = MultiStarRisEnv(cfg, N=N, ris_mode=ris_mode, sigma_e2=0.0, Pmax_dbm=Pmax_def, seed=seed)
    tr_j = MAPPOTrainer(cfg, env_j, method="standard_mappo", seed=seed)
    joint_res = tr_j.train_multitask_joint(("T_A", "T_B", "T_C"), total_episodes=joint_eps)

    ma_out = {}
    for reg, base in REGIME_SEED_BASE.items():
        ma_out[reg] = evaluate_closed_form_heuristic_suite(
            cfg, reg, eval_seed=base + seed, N=N, ris_mode=ris_mode, Pmax_dbm=Pmax_def, n_episodes=eval_eps
        )

    mt4_out = {}
    if run_mt4:
        for reg in ("T_A", "T_B"):
            mt4_out[reg] = evaluate_closed_form_heuristic_suite(
                cfg, reg, eval_seed=REGIME_SEED_BASE[reg] + seed, N=N, ris_mode=ris_mode,
                Pmax_dbm=Pmax_def, n_episodes=4, Mt_override=4,
            )

    return {
        "seed": seed,
        "specialist_oracle": spec_out,
        "specialist_time_s": spec_time,
        "multitask_joint": joint_res,
        "multiple_access_and_heuristic": ma_out,
        "mt4_ablation": mt4_out,
    }


def _worker_central_ppo(args: dict) -> dict:
    cfg = _load_cfg()
    seed = int(args["seed"])
    eps = int(args["eps"])
    use_ewc = bool(args.get("use_ewc", True))
    det_metric = str(args.get("det_metric", "w2_blk_ue"))
    det_th = float(args.get("det_th", 0.813))
    lam_a = args.get("lambda_actor", None)
    N = int(cfg["system"]["N_elements_default"])
    ris_mode = str(cfg["system"]["ris_mode_default"])
    Pmax_def = float(cfg["system"]["Pmax_dbm"])
    env = MultiStarRisEnv(cfg, N=N, ris_mode=ris_mode, sigma_e2=0.0, Pmax_dbm=Pmax_def, seed=seed)
    tr = CentralizedPPOTrainer(
        cfg, env, seed=seed, use_ewc=use_ewc,
        detector_metric=det_metric, detector_threshold=det_th, lambda_actor=lam_a,
    )
    res = tr.run_sequence(["T_A", "T_B", "T_A"], episodes_per_phase=eps)
    res["meta"] = args
    return res


def _worker_power_and_net(args: dict) -> dict:
    """Power scaling + Exact Mode-Switched TS-17/TS-33 UL SRS + Bessel/AR(1) Net-Rate Waterfall."""
    cfg = _load_cfg()
    N = int(args["N"])
    ris_mode = str(args["ris_mode"])
    Pmax_dbm = float(args["Pmax_dbm"])
    regime = str(args["regime"])
    seed = int(args["seed"])
    eval_eps = int(cfg["experiments"]["eval_suite_episodes"])
    reg_off = REGIME_SEED_BASE[regime]

    env = MultiStarRisEnv(cfg, N=N, ris_mode=ris_mode, sigma_e2=0.0, Pmax_dbm=Pmax_dbm, seed=seed)
    tr = MAPPOTrainer(cfg, env, method="continual_mappo", seed=seed)

    reuse_path = args.get("reuse_ckpt_path", None)
    warm_path = args.get("warmstart_ckpt_path", None)
    if reuse_path is not None:
        ckpt = torch.load(Path(reuse_path), weights_only=False)
        tr.load_checkpoint(ckpt, load_optimizers=False)
    elif warm_path is not None:
        ckpt = torch.load(Path(warm_path), weights_only=False)
        tr.load_checkpoint(ckpt, load_optimizers=False)
        tr.run_sequence([regime], episodes_per_phase=int(args["eps"]), continuous_crossing=False, eval_all_regimes_at_end=False)
    else:
        tr.run_sequence([regime], episodes_per_phase=int(args["eps"]), continuous_crossing=False, eval_all_regimes_at_end=False)

    ev_gross = tr.evaluate_heldout(regime, eval_seed=reg_off + seed, n_episodes=eval_eps)
    out = {"meta": args, "gross": ev_gross}

    if args.get("eval_net_srs", False):
        ch_m = env.ch_model
        net_out = {}
        if ris_mode == "no_ris":
            modes_to_eval = [("no_ris", "ts_17", "no_ris")]
        elif ris_mode == "conv180":
            modes_to_eval = [("conv_fair_17", "conv_fair_17", "conv_fair_17"), ("conv_full_33", "conv_full_33", "conv_full_33")]
        else:
            # Mode-Switched TS-Pilot / ES-Data (Wu et al. IEEE CL 2022): ts_17 (N_g=4/face) & ts_33 (N_g=8/face)!
            modes_to_eval = [("ts_17", "ts_17", "ts_17"), ("ts_33", "ts_33", "ts_33")]

        for label_m, srs_m, ov_m in modes_to_eval:
            eta_p = ch_m.pilot_overhead(ov_m)
            net_out[f"{label_m}_eta_p"] = eta_p
            if args.get("eval_waterfall", False):
                env.aging_model = None
                env.pilot_mode_srs = srs_m
                ev_srs_only = tr.evaluate_heldout(regime, eval_seed=reg_off + seed, n_episodes=eval_eps)
                net_out[f"{label_m}_srs_only"] = ev_srs_only["mean_rate"]
            for age_m in ("bessel", "ar1"):
                env.aging_model = age_m
                env.pilot_mode_srs = srs_m
                ev_ag = tr.evaluate_heldout(regime, eval_seed=reg_off + seed, n_episodes=eval_eps)
                net_out[f"{label_m}_{age_m}_gross_aged"] = ev_ag["mean_rate"]
                net_out[f"{label_m}_{age_m}_net"] = (1.0 - eta_p) * ev_ag["mean_rate"]
            env.aging_model = None
            env.pilot_mode_srs = None
        out["net_srs"] = net_out
    return out


def _worker_ao_shared_suite(args: dict) -> dict:
    """Vectorized Batched 5-Start AO/SCA on exact 8 held-out episode drops per seed (plus optional uniform_es / rzf_subspace)."""
    cfg = _load_cfg()
    N = int(args["N"])
    ris_mode = str(args["ris_mode"])
    regime = str(args["regime"])
    Pmax_dbm = float(args["Pmax_dbm"])
    sigma_e2 = float(args.get("sigma_e2", 0.0))
    seeds = list(args["seeds"])
    num_starts = int(args.get("num_starts", cfg["experiments"]["ao_num_starts"]))
    num_iters = int(args.get("num_iters", cfg["experiments"]["ao_iters"]))
    tol = float(cfg["experiments"].get("ao_tol", 1e-4))
    kappa = float(cfg["marl"]["qos_penalty_kappa"])
    uniform_es_only = bool(args.get("uniform_es_only", False))
    rzf_subspace_only = bool(args.get("rzf_subspace_only", False))
    reg_off = REGIME_SEED_BASE[regime]

    per_seed = []
    all_qos, all_times = [], []
    for s in seeds:
        env = MultiStarRisEnv(cfg, N=N, ris_mode=ris_mode, sigma_e2=sigma_e2, Pmax_dbm=Pmax_dbm, seed=reg_off + s)
        xi_sic = env.ch_model.sic_residual_coeff * sigma_e2
        s_rates = []
        for ep in range(8):
            env.reset_regime(regime, reset_fading=True)
            if rzf_subspace_only:
                t0 = time.perf_counter()
                _, (Wc, alc, pTc, pRc, _) = closed_form_heuristic_solution(
                    env.cur_ch, env.Pmax_w, env.ch_model.sigma2, env.ch_model.B_hz,
                    r_min=env.r_min, kappa=kappa, ris_mode=ris_mode, xi_sic=xi_sic,
                    grid_search=True, u_bs_ris_unit=env.geom.u_bs_ris_unit,
                )
                h_t = compute_effective_channels(env.cur_ch["h_d"], env.cur_ch["H_c"], env.cur_ch["chi_T"], env.cur_ch["chi_R"], pTc, pRc)
                m = evaluate_clustered_noma(h_t, h_t, Wc, alc, env.ch_model.sigma2, env.ch_model.B_hz, env.r_min, xi_sic=xi_sic)
                s_rates.append(m["gross_rate_gbps"])
                all_qos.append(1.0 if m["qos_satisfied"] else 0.0)
                all_times.append((time.perf_counter() - t0) * 1000.0)
            else:
                res = solve_ao_clustered_noma(
                    env.cur_ch, env.Pmax_w, env.ch_model.sigma2, env.ch_model.B_hz,
                    r_min=env.r_min, kappa=kappa, ris_mode=ris_mode, xi_sic=xi_sic,
                    num_starts=num_starts, num_iters=num_iters, tol=tol, seed=s * 100 + ep,
                    u_bs_ris_unit=env.geom.u_bs_ris_unit, uniform_es_only=uniform_es_only,
                )
                s_rates.append(res["gross_rate_gbps"])
                all_qos.append(1.0 if res["qos_satisfied"] else 0.0)
                all_times.append(res["solve_time_ms"])
        per_seed.append(float(np.mean(s_rates)))
    return {
        "meta": args,
        "mean_rate": float(np.mean(per_seed)),
        "std_rate": float(np.std(per_seed, ddof=1 if len(per_seed) > 1 else 0)),
        "per_seed": per_seed,
        "qos_sat": float(np.mean(all_qos)),
        "qos_outage_pct": float(100.0 * (1.0 - np.mean(all_qos))),
        "mean_time_ms": float(np.mean(all_times)),
    }


def _worker_csi_and_hardware_ablations(args: dict) -> dict:
    """Pure-eval 10-seed CSI sweep, 1-4 bit quantization, 3 dB loss, 16-subband OFDM & full-link SB ablation."""
    cfg = _load_cfg()
    seed = int(args["seed"])
    eval_eps = int(cfg["experiments"]["eval_suite_episodes"])
    N = int(cfg["system"]["N_elements_default"])
    Pmax_def = float(cfg["system"]["Pmax_dbm"])

    out = {"seed": seed, "csi_sweep": {}, "hardware_ablations": {}, "ofdm_wideband": {}, "self_blocking_ablation": {}}

    for tag, N_v, mode_v, ckpt_tag in [
        ("star_64", 64, "star_coupled", "continual_mappo"),
        ("star_128", 128, "star_coupled", "star_N128"),
        ("conv_64", 64, "conv180", "conv180_N64"),
        ("no_ris", 64, "no_ris", "no_ris"),
    ]:
        ckpt_A = torch.load(CKPT_DIR / f"final_{ckpt_tag}_seed_{seed}.pt", weights_only=False)
        ckpt_B = torch.load(CKPT_DIR / f"tb33_{ckpt_tag}_seed_{seed}.pt", weights_only=False)
        out["csi_sweep"][tag] = {}
        for se2 in cfg["channel"]["sigma_e2_sweep"]:
            env = MultiStarRisEnv(cfg, N=N_v, ris_mode=mode_v, sigma_e2=float(se2), Pmax_dbm=Pmax_def, seed=seed)
            tr = MAPPOTrainer(cfg, env, method="continual_mappo", seed=seed)
            tr.load_checkpoint(ckpt_A, load_optimizers=False)
            ev_A = tr.evaluate_heldout("T_A", eval_seed=REGIME_SEED_BASE["T_A"] + seed, n_episodes=eval_eps)
            tr.load_checkpoint(ckpt_B, load_optimizers=False)
            ev_B = tr.evaluate_heldout("T_B", eval_seed=REGIME_SEED_BASE["T_B"] + seed, n_episodes=eval_eps)
            out["csi_sweep"][tag][f"{se2:.2f}"] = {"T_A": ev_A["mean_rate"], "T_B": ev_B["mean_rate"]}

    ckpt_A = torch.load(CKPT_DIR / f"final_continual_mappo_seed_{seed}.pt", weights_only=False)
    ckpt_B = torch.load(CKPT_DIR / f"tb33_continual_mappo_seed_{seed}.pt", weights_only=False)
    for label, pb, ins in [
        ("cont_0dB", 0, 0.0),
        ("4bit_0dB", 4, 0.0),
        ("3bit_0dB", 3, 0.0),
        ("2bit_0dB", 2, 0.0),
        ("1bit_0dB", 1, 0.0),
        ("cont_3dB_loss", 0, 3.0),
    ]:
        env = MultiStarRisEnv(cfg, N=N, ris_mode="star_coupled", sigma_e2=0.0, Pmax_dbm=Pmax_def, seed=seed,
                              phase_bits=pb, insertion_loss_db=ins)
        tr = MAPPOTrainer(cfg, env, method="continual_mappo", seed=seed)
        tr.load_checkpoint(ckpt_A, load_optimizers=False)
        ev_A = tr.evaluate_heldout("T_A", eval_seed=REGIME_SEED_BASE["T_A"] + seed, n_episodes=eval_eps)
        tr.load_checkpoint(ckpt_B, load_optimizers=False)
        ev_B = tr.evaluate_heldout("T_B", eval_seed=REGIME_SEED_BASE["T_B"] + seed, n_episodes=eval_eps)
        out["hardware_ablations"][label] = {"T_A": ev_A["mean_rate"], "T_B": ev_B["mean_rate"]}

    # 3GPP Cl. 7.6.4.1 Self-Blocking Ablation: Specular LoS-only (default) vs Full-Link (LoS+NLoS)
    for sb_mode in ("los_only", "full_link"):
        env_sb = MultiStarRisEnv(cfg, N=N, ris_mode="star_coupled", sigma_e2=0.0, Pmax_dbm=Pmax_def, seed=seed,
                                 self_blocking_mode=sb_mode)
        tr_sb = MAPPOTrainer(cfg, env_sb, method="continual_mappo", seed=seed)
        tr_sb.load_checkpoint(ckpt_A, load_optimizers=False)
        ev_A = tr_sb.evaluate_heldout("T_A", eval_seed=REGIME_SEED_BASE["T_A"] + seed, n_episodes=eval_eps)
        tr_sb.load_checkpoint(ckpt_B, load_optimizers=False)
        ev_B = tr_sb.evaluate_heldout("T_B", eval_seed=REGIME_SEED_BASE["T_B"] + seed, n_episodes=eval_eps)
        out["self_blocking_ablation"][sb_mode] = {"T_A": ev_A["mean_rate"], "T_B": ev_B["mean_rate"]}

    # Wideband 16-subband OFDM frequency-selective sensitivity (shared flat RIS phase across 200 MHz!)
    env_w = MultiStarRisEnv(cfg, N=N, ris_mode="star_coupled", sigma_e2=0.0, Pmax_dbm=Pmax_def, seed=REGIME_SEED_BASE["T_B"] + seed)
    tr_w = MAPPOTrainer(cfg, env_w, method="continual_mappo", seed=seed)
    for reg, ck in [("T_A", ckpt_A), ("T_B", ckpt_B)]:
        tr_w.load_checkpoint(ck, load_optimizers=False)
        obs, _ = env_w.reset_regime(reg, reset_fading=True)
        narrow_rates, wideband_rates = [], []
        for _ in range(12):
            bs_a, _, _, _, _, _, _, _, _, _ = tr_w.select_same_slot_actions(env_w, obs["ris"], deterministic=True)
            bs_exec = tr_w.exec_bs_action(bs_a)
            obs, _, _, info = env_w.step(bs_exec, use_prepared_ris=True, compute_drift_feat=False)
            narrow_rates.append(info["gross_rate_gbps"])
            subs = env_w.ch_model.sample_ofdm_subbands(env_w.cur_ch, env_w.mobility.positions, n_subbands=16)
            sb_rs = []
            for sc in subs:
                h_eff_f = compute_effective_channels(sc["h_d"], sc["H_c"], sc["chi_T"], sc["chi_R"], info["phi_T"], info["phi_R"])
                W_f, al_f = decode_bs_action_structured(bs_exec, h_eff_f, env_w.Pmax_w, env_w.ch_model.sigma2, G=2, Mt=env_w.Mt, param_mode=env_w.bs_param_mode)
                m_f = evaluate_clustered_noma(h_eff_f, h_eff_f, W_f, al_f, env_w.ch_model.sigma2, env_w.ch_model.B_hz, env_w.r_min)
                sb_rs.append(m_f["gross_rate_gbps"])
            wideband_rates.append(float(np.mean(sb_rs)))
            env_w.advance_macro_episode()
        out["ofdm_wideband"][reg] = {
            "narrowband_gbps": float(np.mean(narrow_rates)),
            "ofdm_16subband_gbps": float(np.mean(wideband_rates)),
            "gap_pct": float((np.mean(wideband_rates) - np.mean(narrow_rates)) / max(np.mean(narrow_rates), 1e-6) * 100.0),
        }
    return out


def _worker_sensitivity_grid(args: dict) -> dict:
    """L_sb x L_wall sensitivity grid (incl. L_sb=0 dB unobstructed LOS & concrete vs drywall)."""
    cfg = _load_cfg()
    L_blk = float(args["L_blk"])
    L_wall = args["L_wall"]
    seeds = list(args["seeds"])
    kappa = float(cfg["marl"]["qos_penalty_kappa"])

    Pmax_def = float(cfg["system"]["Pmax_dbm"])
    wall_ov = float(L_wall) if isinstance(L_wall, (int, float)) else None
    w_mat = "plasterboard" if L_wall == "plasterboard_10cm" else "concrete"
    w_thk = 0.10

    out_reg = {}
    for reg in ("T_A", "T_B", "T_C"):
        base = REGIME_SEED_BASE[reg]
        out_reg[reg] = {}
        for mode_lbl, r_mode in [("star_coupled_64", "star_coupled"), ("conv180_64", "conv180"), ("no_ris", "no_ris")]:
            vals = []
            for s in seeds:
                env = MultiStarRisEnv(
                    cfg, N=64, ris_mode=r_mode, sigma_e2=0.0, Pmax_dbm=Pmax_def, seed=base + s,
                    self_block_loss_db=L_blk, wall_loss_override_db=wall_ov, wall_material=w_mat, wall_thickness_m=w_thk,
                )
                sr = []
                for snap in range(3):
                    env.reset_regime(reg, reset_fading=True)
                    res = solve_ao_clustered_noma(
                        env.cur_ch, env.Pmax_w, env.ch_model.sigma2, env.ch_model.B_hz,
                        r_min=env.r_min, kappa=kappa, ris_mode=r_mode,
                        num_starts=2, num_iters=45, seed=s * 10 + snap, u_bs_ris_unit=env.geom.u_bs_ris_unit,
                    )
                    sr.append(res["gross_rate_gbps"])
                vals.append(float(np.mean(sr)))
            out_reg[reg][mode_lbl] = float(np.mean(vals))
    return {"L_blk": L_blk, "L_wall": L_wall, "rates": out_reg}


def _worker_table2_continuous_drift(args: dict) -> dict:
    """Continuous drift-intensity sweep for Table II: n_cross in {0, 1, 2, 3, 4} UEs crossing x=10
    using blind per-UE block-diagonal 2-Wasserstein (`w2_blk_ue`) under IDENTICAL protocol to Table III."""
    cfg = _load_cfg()
    seed = int(args["seed"])
    n_cross = int(args["n_cross"])
    method = str(args["method"])
    eps = int(args["eps"])
    th = float(args["w2_th"])
    det_metric = str(args.get("det_metric", "w2_blk_ue"))
    lam_a = args.get("lambda_actor", None)
    lam_c = args.get("lambda_critic", None)
    eval_eps = int(cfg["experiments"]["eval_suite_episodes"])

    target_rooms_map = {
        0: [1, 1, 3, 3],
        1: [2, 1, 3, 3],
        2: [1, 2, 3, 4],
        3: [2, 2, 4, 3],
        4: [2, 2, 4, 4],
    }
    target_rooms = target_rooms_map[n_cross]
    target_name = {0: "T_A", 1: "T_1UE", 2: "T_C", 3: "T_3UE", 4: "T_B"}[n_cross]

    Pmax_def = float(cfg["system"]["Pmax_dbm"])
    env = MultiStarRisEnv(cfg, N=64, ris_mode="star_coupled", sigma_e2=0.0, Pmax_dbm=Pmax_def, seed=seed)
    tr = MAPPOTrainer(
        cfg, env, method=method, detector_metric=det_metric, detector_threshold=th,
        lambda_actor_override=lam_a, lambda_critic_override=lam_c, seed=seed,
    )
    ckpt = torch.load(CKPT_DIR / f"seed_{seed}.pt", weights_only=False)
    tr.load_checkpoint(ckpt, load_optimizers=True)
    pre_rate = float(ckpt["pre_T_A"]["mean_rate"])

    W = int(cfg["drift_detector"]["window_W"])
    reg_delta = float(cfg["drift_detector"]["reg_delta"])
    det = BaseDriftDetector(window_W=W, threshold=th, reg_delta=reg_delta, metric=det_metric)
    env.reset_regime("T_A", reset_fading=True)
    for _ in range(2 * W + 5):
        det.update(env.policy_invariant_features(), allow_trigger=False)
        env._sample_current_slot(advance=True)
    if n_cross > 0:
        env.transition_regime(target_name, continuous_crossing=True, rooms_override=target_rooms)
    w2_peak = 0.0
    triggered_any = False
    for _ in range(W + 30):
        sc, tg = det.update(env.policy_invariant_features(), allow_trigger=True)
        w2_peak = max(w2_peak, sc)
        if tg:
            triggered_any = True
        env._sample_current_slot(advance=True)

    tr.consolidator.consolidate()
    if method == "standard_mappo" or (not triggered_any):
        tr.uses_cl_penalty = False

    obs, state = env.reset_regime("T_A", reset_fading=True)
    if n_cross > 0:
        obs, state = env.transition_regime(target_name, continuous_crossing=True, rooms_override=target_rooms)
    for ep in range(eps):
        rollout = tr._empty_rollout()
        ep_viol_cnt = np.zeros(env.U, dtype=np.float64)
        for slot in range(tr.T_ep):
            bs_a, ris_as, bs_lp, ris_lps, val, _, _, _, bs_obs_c, st_c = tr.select_same_slot_actions(env, obs["ris"], deterministic=False)
            n_obs, n_st, rw, info = env.step(tr.exec_bs_action(bs_a), use_prepared_ris=True, compute_drift_feat=False)
            ep_viol_cnt += (info["se_per_ue"] < env.r_min).astype(np.float64)
            rollout["bs_obs"].append(bs_obs_c); rollout["ris_obs"].append(obs["ris"])
            rollout["states"].append(st_c); rollout["bs_act"].append(bs_a); rollout["ris_act"].append(ris_as)
            rollout["bs_lp"].append(bs_lp); rollout["ris_lp"].append(ris_lps); rollout["values"].append(val)
            rollout["rewards"].append(rw); rollout["dones"].append(1.0 if slot == tr.T_ep - 1 else 0.0)
            obs, state = n_obs, n_st
        tr.update_primal_dual_qos(ep_viol_cnt / tr.T_ep)
        if state is None:
            _, _, _, _, nv_t2, _, _, _, _, _ = tr.select_same_slot_actions(env, obs["ris"], deterministic=True)
            rollout["next_value"] = nv_t2
        else:
            rollout["next_value"] = float(tr.critic(torch.from_numpy(state).unsqueeze(0)).item()) * tr.ret_rms.std + tr.ret_rms.mean
        tr._ppo_update(rollout)
        if ep >= 1:
            obs, state = env.advance_macro_episode()

    post_ev = tr.evaluate_heldout("T_A", eval_seed=REGIME_SEED_BASE["T_A"] + seed, n_episodes=eval_eps)
    post_rate = float(post_ev["mean_rate"])
    bwt = post_rate - pre_rate
    fm = -bwt / max(pre_rate, 1e-6) * 100.0
    f_shift = tr.consolidator.fisher_shift_metric()
    return {
        "seed": seed,
        "n_cross": n_cross,
        "target": target_name,
        "method": method,
        "w2_peak": float(w2_peak),
        "triggered": bool(triggered_any),
        "fisher_shift": float(f_shift),
        "pre_rate": pre_rate,
        "post_rate": post_rate,
        "bwt": float(bwt),
        "fm_pct": float(fm),
    }


# =============================================================================
# Block orchestrators
# =============================================================================

def run_block0_validation(cfg: dict, max_workers: int, det_metric: str, w2_th: float) -> dict:
    """3-seed independent validation split (1001..1003) tuning ALL continual baselines fairly on single-regime Gbps scale!"""
    print("\n================ BLOCK 0: 3-SEED INDEPENDENT VALIDATION TUNING ================", flush=True)
    val_seeds = [int(s) for s in cfg["experiments"]["val_seeds"]]
    eps = int(cfg["marl"]["episodes_per_phase"])
    seq_val = ["T_A", "T_D", "T_C", "T_B", "T_A"]

    p1_jobs = [{"seed": s, "eps": eps, "w2_th": w2_th, "det_metric": det_metric} for s in val_seeds if not (CKPT_DIR / f"seed_{s}.pt").exists()]
    if p1_jobs:
        _run_pool(_worker_phase1_ckpt, p1_jobs, max_workers, "B0-ValP1")

    candidates = [
        ("actor_only_ewc",  "ao_1500",   {"lambda_actor": 1500.0,  "lambda_critic": 0.0,     "branch_phase1": True}),
        ("actor_only_ewc",  "ao_5000",   {"lambda_actor": 5000.0,  "lambda_critic": 0.0,     "branch_phase1": True}),
        ("actor_only_ewc",  "ao_15000",  {"lambda_actor": 15000.0, "lambda_critic": 0.0,     "branch_phase1": True}),
        ("continual_mappo", "ac_1500",   {"lambda_actor": 1500.0,  "lambda_critic": 500.0,   "branch_phase1": True}),
        ("continual_mappo", "ac_5000",   {"lambda_actor": 5000.0,  "lambda_critic": 1666.67, "branch_phase1": True}),
        ("online_ewc",      "on_1500",   {"lambda_actor": 1500.0,  "lambda_critic": 0.0,     "ewc_gamma": 0.70, "branch_phase1": True}),
        ("online_ewc",      "on_5000",   {"lambda_actor": 5000.0,  "lambda_critic": 0.0,     "ewc_gamma": 0.70, "branch_phase1": True}),
        ("online_ewc",      "on_15000",  {"lambda_actor": 15000.0, "lambda_critic": 0.0,     "ewc_gamma": 0.70, "branch_phase1": True}),
        ("continual_mas",   "mas_500",   {"lambda_actor": 500.0,   "lambda_critic": 166.67,  "branch_phase1": True}),
        ("continual_mas",   "mas_1500",  {"lambda_actor": 1500.0,  "lambda_critic": 500.0,   "branch_phase1": True}),
        ("continual_mas",   "mas_5000",  {"lambda_actor": 5000.0,  "lambda_critic": 1666.67, "branch_phase1": True}),
        ("continual_l2",    "l2_50",     {"lambda_actor": 50.0,    "lambda_critic": 50.0,    "branch_phase1": True}),
        ("continual_l2",    "l2_200",    {"lambda_actor": 200.0,   "lambda_critic": 200.0,   "branch_phase1": True}),
        ("continual_clear", "clr_0.2",   {"replay_bc_coef": 0.2,   "branch_phase1": False}),
        ("continual_clear", "clr_0.5",   {"replay_bc_coef": 0.5,   "branch_phase1": False}),
    ]
    jobs = []
    for meth, tag, kw in candidates:
        for s in val_seeds:
            j = {"tag": tag, "family": meth, "method": meth, "seq": seq_val, "eps": eps, "seed": s,
                 "det_metric": det_metric, "det_th": w2_th, "stop_at_final_zeroshot": True,
                 "_cache_key": f"{tag}_s{s}"}
            j.update(kw)
            jobs.append(j)

    res = _run_pool(_worker_cl_run, jobs, max_workers, "B0-ValGrid", cache_prefix="b0_val")
    grouped: Dict[str, list] = {}
    for r in res:
        grouped.setdefault(r["meta"]["tag"], []).append(r)

    summary = {}
    best_per_family: Dict[str, Tuple[float, dict]] = {}
    for tag, rs in grouped.items():
        fam = rs[0]["meta"]["family"]
        zs_all = [x["eval_history"]["zs_all_regimes_6ph"]["mean_rate"] for x in rs]
        zs_ta = [x["eval_history"]["zs_6ph_T_A"]["mean_rate"] for x in rs]
        td = [x["eval_history"]["end_T_D"]["mean_rate"] for x in rs]
        tb = [x["eval_history"]["end_T_B"]["mean_rate"] for x in rs]
        # Normalized Gbps-scale composite validation score: 0.5*All-ZS + 0.25*T_D + 0.25*T_B
        score = float(0.5 * np.mean(zs_all) + 0.25 * np.mean(td) + 0.25 * np.mean(tb))
        summary[tag] = {
            "family": fam,
            "zs_all_6ph": float(np.mean(zs_all)),
            "zs_6ph_TA": float(np.mean(zs_ta)),
            "end_T_B": float(np.mean(tb)),
            "end_T_D": float(np.mean(td)),
            "val_score_gbps": score,
        }
        print(f"  [Val] {tag:10s} | 6Ph-ZS_all={summary[tag]['zs_all_6ph']:.3f} | T_D={summary[tag]['end_T_D']:.3f} | T_B={summary[tag]['end_T_B']:.3f} | Score={score:.3f} Gbps", flush=True)
        hp = {k: v for k, v in rs[0]["meta"].items() if k in ("lambda_actor", "lambda_critic", "ewc_gamma", "replay_bc_coef")}
        if fam not in best_per_family or score > best_per_family[fam][0]:
            best_per_family[fam] = (score, hp)

    selected = {fam: hp for fam, (_, hp) in best_per_family.items()}
    print("  [Val Selected Hyperparameters]:", json.dumps(selected), flush=True)
    out = {"val_seeds": val_seeds, "summary": summary, "selected": selected}
    p_out = RESULTS_DIR / "exp0_validation.json"
    _atomic_save(p_out, out)
    _sync_result_to_drive(p_out)
    return out


def run_block1_main(cfg: dict, seeds: List[int], max_workers: int, det_metric: str, w2_th: float) -> dict:
    """Core 10-Seed 6-Phase (Ep 1..480) Continual Benchmark + Specialist/Joint(+NaiveFT)/MA(+Mt=4) + HW + UL-SRS."""
    print(f"\n================ BLOCK 1: CORE {len(seeds)}-SEED 6-PHASE & 3-PHASE BENCHMARK ================", flush=True)
    eps = int(cfg["marl"]["episodes_per_phase"])
    hp = _load_val_hyperparams(cfg)
    seq_6ph = ["T_A", "T_D", "T_C", "T_B", "T_A", "T_D"]
    seq_3ph = ["T_A", "T_B", "T_A"]

    # 1A) Phase-1 shared checkpoints
    p1_jobs = [{"seed": s, "eps": eps, "w2_th": w2_th, "det_metric": det_metric} for s in seeds if not (CKPT_DIR / f"seed_{s}.pt").exists()]
    if p1_jobs:
        _run_pool(_worker_phase1_ckpt, p1_jobs, max_workers, "B1-Phase1Ckpt")

    # 1B) Specialist Oracle (220 ep) + Multi-Task Joint (280 ep + Naive-FT on T_D) + QoS-Fair Heuristic/SDMA/OMA (+ 5-seed M_t=4)
    or_jobs = [{"seed": s, "run_mt4": (i < 5), "_cache_key": f"s{s}"} for i, s in enumerate(seeds)]
    or_res = _run_pool(_worker_specialist_and_joint, or_jobs, max_workers, "B1-Oracle+Joint+MA", cache_prefix="b1_ojm")

    cm_hp = hp.get("actor_only_ewc", {"lambda_actor": 5000.0, "lambda_critic": 0.0})
    ac_hp = hp.get("continual_mappo", {"lambda_actor": 5000.0, "lambda_critic": 1666.67})
    on_hp = hp.get("online_ewc", {"lambda_actor": 5000.0, "lambda_critic": 0.0, "ewc_gamma": 0.70})
    mas_hp = hp.get("continual_mas", {"lambda_actor": 1500.0, "lambda_critic": 500.0})
    l2_hp = hp.get("continual_l2", {"lambda_actor": 200.0, "lambda_critic": 200.0})
    clr_hp = hp.get("continual_clear", {"replay_bc_coef": 0.2})

    # Core 11 Continual methods on 6-phase cycle:
    # Fig-2 curves run FULL 6 phases (Ep 1..480, stop_at_final_zeroshot=False) while recording Ep-400 final_T_A & ep400 outages!
    # Other 7 continual methods stop right after Ep 400 (phase_idx==5) where IDENTICAL Ep-400 metrics are already recorded!
    cl_specs = [
        ("continual_mappo",  {"method": "continual_mappo",  "seq": seq_6ph, "stop_at_final_zeroshot": False, "branch_phase1": True,
                              "record_heldout_curve": True, "collect_sinr": True, "save_final_tag": "continual_mappo", "save_tb_tag": "continual_mappo", **cm_hp}),
        ("critic_ewc_ablat", {"method": "continual_mappo",  "seq": seq_6ph, "stop_at_final_zeroshot": True,  "branch_phase1": True,
                              "record_reentry_only": True, **ac_hp}),
        ("online_ewc",       {"method": "online_ewc",       "seq": seq_6ph, "stop_at_final_zeroshot": False, "branch_phase1": True,
                              "record_heldout_curve": True, **on_hp}),
        ("oracle_ewc",       {"method": "oracle_ewc",       "seq": seq_6ph, "stop_at_final_zeroshot": True,  "branch_phase1": True,
                              "record_reentry_only": True, **cm_hp}),
        ("chi_trigger_ewc",  {"method": "chi_trigger_ewc",  "seq": seq_6ph, "stop_at_final_zeroshot": True,  "branch_phase1": True,
                              "record_reentry_only": True, **cm_hp}),
        ("periodic_ewc",     {"method": "periodic_ewc",     "seq": seq_6ph, "stop_at_final_zeroshot": True,  "branch_phase1": False,
                              "record_reentry_only": True, **cm_hp}),
        ("continual_mas",    {"method": "continual_mas",    "seq": seq_6ph, "stop_at_final_zeroshot": True,  "branch_phase1": True,
                              "record_reentry_only": True, **mas_hp}),
        ("continual_clear",  {"method": "continual_clear",  "seq": seq_6ph, "stop_at_final_zeroshot": True,  "branch_phase1": False,
                              "record_reentry_only": True, **clr_hp}),
        ("continual_l2",     {"method": "continual_l2",     "seq": seq_6ph, "stop_at_final_zeroshot": True,  "branch_phase1": True,
                              "record_reentry_only": True, **l2_hp}),
        ("mappo_reset",      {"method": "mappo_reset",      "seq": seq_6ph, "stop_at_final_zeroshot": False, "branch_phase1": True,
                              "record_heldout_curve": True}),
        ("standard_mappo",   {"method": "standard_mappo",   "seq": seq_6ph, "stop_at_final_zeroshot": False, "branch_phase1": True,
                              "record_heldout_curve": True, "collect_sinr": True}),
        # Hardware architectures (10 seeds, 3-phase T_A->T_B->T_A)
        ("star_indep_N64",   {"method": "continual_mappo",  "seq": seq_3ph, "ris_mode": "star_indep",  "N": 64,  "branch_phase1": False,
                              "save_final_tag": "star_indep_N64", "save_tb_tag": "star_indep_N64", **cm_hp}),
        ("star_N32",         {"method": "continual_mappo",  "seq": seq_3ph, "ris_mode": "star_coupled","N": 32,  "branch_phase1": False,
                              "save_final_tag": "star_N32", "save_tb_tag": "star_N32", **cm_hp}),
        ("star_N128",        {"method": "continual_mappo",  "seq": seq_3ph, "ris_mode": "star_coupled","N": 128, "branch_phase1": False,
                              "collect_sinr": True, "save_final_tag": "star_N128", "save_tb_tag": "star_N128", **cm_hp}),
        ("conv180_N64",      {"method": "continual_mappo",  "seq": seq_3ph, "ris_mode": "conv180",     "N": 64,  "branch_phase1": False,
                              "collect_sinr": True, "save_final_tag": "conv180_N64", "save_tb_tag": "conv180_N64", **cm_hp}),
        ("no_ris",           {"method": "continual_mappo",  "seq": seq_3ph, "ris_mode": "no_ris",      "N": 64,  "branch_phase1": False,
                              "collect_sinr": True, "save_final_tag": "no_ris", "save_tb_tag": "no_ris", **cm_hp}),
        # Dedicated 10-seed online Mode-Switched TS-17 UL SRS (23 dBm) + Clarke/Bessel continual test!
        ("ul_srs_bessel_cm",  {"method": "continual_mappo", "seq": seq_3ph, "branch_phase1": False,
                               "pilot_mode_srs": "ts_17", "aging_model": "bessel", **cm_hp}),
        ("ul_srs_bessel_std", {"method": "standard_mappo",  "seq": seq_3ph, "branch_phase1": False,
                               "pilot_mode_srs": "ts_17", "aging_model": "bessel"}),
        # Secondary 5-seed ablations (mobility, estimated-CSI reward, discount horizon)
        ("staggered_cm",     {"method": "continual_mappo",  "seq": seq_3ph, "mobility_pattern": "staggered", "branch_phase1": True, **cm_hp}),
        ("hovering_cm",      {"method": "continual_mappo",  "seq": seq_3ph, "mobility_pattern": "hovering",  "branch_phase1": True, **cm_hp}),
        ("est_reward_cm",    {"method": "continual_mappo",  "seq": seq_3ph, "reward_mode": "est", "sigma_e2": 0.05, "branch_phase1": False, **cm_hp}),
        ("bandit_gamma0",    {"method": "continual_mappo",  "seq": seq_3ph, "gamma_override": 0.0,  "branch_phase1": False, **cm_hp}),
        ("long_gamma090",    {"method": "continual_mappo",  "seq": seq_3ph, "gamma_override": 0.90, "branch_phase1": False, **cm_hp}),
    ]

    full_seed_tags = {
        "continual_mappo", "critic_ewc_ablat", "online_ewc", "oracle_ewc", "chi_trigger_ewc", "periodic_ewc",
        "continual_mas", "continual_clear", "continual_l2", "mappo_reset", "standard_mappo",
        "star_indep_N64", "star_N32", "star_N128", "conv180_N64", "no_ris",
        "ul_srs_bessel_cm", "ul_srs_bessel_std",
    }
    jobs = []
    for tag, spec in cl_specs:
        s_list = seeds if tag in full_seed_tags else seeds[: min(5, len(seeds))]
        for s in s_list:
            j = {"tag": tag, "eps": eps, "seed": s, "det_metric": det_metric, "det_th": w2_th, "_cache_key": f"{tag}_s{s}"}
            j.update(spec)
            jobs.append(j)

    raw_runs = _run_pool(_worker_cl_run, jobs, max_workers, "B1-Continual6Ph+HW+SRS", cache_prefix="b1_cl")
    grouped: Dict[str, list] = {}
    for r in raw_runs:
        grouped.setdefault(r["meta"]["tag"], []).append(r)

    alt_seeds = seeds[: min(5, len(seeds))]
    alt_jobs = [
        {"seed": s, "eps": eps, "use_ewc": True, "det_metric": det_metric, "det_th": w2_th,
         "lambda_actor": cm_hp["lambda_actor"], "_cache_key": f"ewc_s{s}"}
        for s in alt_seeds
    ]
    alt_raw = _run_pool(_worker_central_ppo, alt_jobs, max_workers, "B1-CentralPPO+EWC", cache_prefix="b1_cppo_ewc")

    out = {
        "seeds": seeds,
        "eps_per_phase": eps,
        "selected_hyperparams": hp,
        "oracle_joint_ma": or_res,
        "runs": grouped,
        "alt_marl": {"single_agent_ppo_ewc": alt_raw, "single_agent_ppo": alt_raw},
    }
    p_out = RESULTS_DIR / "exp1_continual_3phase.json"
    _atomic_save(p_out, out)
    _sync_result_to_drive(p_out)
    gc.collect()
    return out


def run_block2_power_net_ao(cfg: dict, seeds: List[int], max_workers: int) -> dict:
    """10-Seed Power Scaling (15..38 dBm), Mode-Switched TS-17/33 Waterfall in T_B & T_C, & Paired Batched AO + Gap Decomp."""
    print(f"\n================ BLOCK 2: {len(seeds)}-SEED POWER, TS-PILOT WATERFALL & PAIRED AO ================", flush=True)
    pmax_list = [float(p) for p in cfg["experiments"]["pmax_sweep_dbm"]]
    pmax_def = float(cfg["system"]["Pmax_dbm"])
    pdef_int = int(round(pmax_def))

    arch_specs = [
        ("star_128",      128, "star_coupled", "star_N128"),
        ("star_64",        64, "star_coupled", "continual_mappo"),
        ("star_indep_64",  64, "star_indep",   "star_indep_N64"),
        ("conv_64",        64, "conv180",      "conv180_N64"),
        ("star_32",        32, "star_coupled", "star_N32"),
        ("no_ris",         64, "no_ris",       "no_ris"),
    ]
    rl_jobs = []
    for tag, N_v, mode_v, ckpt_tag in arch_specs:
        for p_dbm in pmax_list:
            is_def = (int(round(p_dbm)) == pdef_int)
            for s in seeds:
                if tag in ("star_128", "star_64", "conv_64", "star_32", "no_ris") or is_def:
                    if is_def:
                        rl_jobs.append({
                            "tag": f"T_B_{tag}", "N": N_v, "ris_mode": mode_v, "Pmax_dbm": p_dbm,
                            "regime": "T_B", "seed": s, "eps": 0,
                            "reuse_ckpt_path": str(CKPT_DIR / f"tb33_{ckpt_tag}_seed_{s}.pt"),
                            "eval_net_srs": True, "eval_waterfall": True,
                        })
                    else:
                        rl_jobs.append({
                            "tag": f"T_B_{tag}", "N": N_v, "ris_mode": mode_v, "Pmax_dbm": p_dbm,
                            "regime": "T_B", "seed": s, "eps": 15,
                            "warmstart_ckpt_path": str(CKPT_DIR / f"tb33_{ckpt_tag}_seed_{s}.pt"),
                            "eval_net_srs": True, "eval_waterfall": False,
                        })
                if is_def:
                    rl_jobs.append({
                        "tag": f"T_A_{tag}", "N": N_v, "ris_mode": mode_v, "Pmax_dbm": p_dbm,
                        "regime": "T_A", "seed": s, "eps": 0,
                        "reuse_ckpt_path": str(CKPT_DIR / f"final_{ckpt_tag}_seed_{s}.pt"),
                        "eval_net_srs": False, "eval_waterfall": False,
                    })
        # Mixed T_C across ALL 6 hardware modes (incl. star_indep_64 for coupled-phase penalty in mixed T_C!)
        for s in seeds:
            rl_jobs.append({
                "tag": f"T_C_{tag}", "N": N_v, "ris_mode": mode_v, "Pmax_dbm": pmax_def,
                "regime": "T_C", "seed": s, "eps": 22,
                "warmstart_ckpt_path": str(CKPT_DIR / f"tb33_{ckpt_tag}_seed_{s}.pt"),
                "eval_net_srs": True, "eval_waterfall": True,
            })

    for j_i, j in enumerate(rl_jobs):
        j["_cache_key"] = f"{j['tag']}_p{int(round(j['Pmax_dbm']))}_s{j['seed']}"
    rl_res = _run_pool(_worker_power_and_net, rl_jobs, max_workers, "B2-Power+Waterfall", cache_prefix="b2_rl")

    ao_jobs = []
    for p_dbm in pmax_list:
        for tag, N_v, mode_v in [
            ("T_B_ao_star_64", 64, "star_coupled"),
            ("T_B_ao_star_128", 128, "star_coupled"),
            ("T_B_ao_conv_64", 64, "conv180"),
            ("T_B_ao_no_ris", 64, "no_ris"),
        ]:
            ao_jobs.append({"tag": tag, "N": N_v, "ris_mode": mode_v, "regime": "T_B", "Pmax_dbm": p_dbm, "seeds": seeds})
    for reg in ("T_A", "T_C", "T_D"):
        for tag, N_v, mode_v in [
            (f"{reg}_ao_star_64", 64, "star_coupled"),
            (f"{reg}_ao_conv_64", 64, "conv180"),
            (f"{reg}_ao_no_ris", 64, "no_ris"),
        ]:
            ao_jobs.append({"tag": tag, "N": N_v, "ris_mode": mode_v, "regime": reg, "Pmax_dbm": pmax_def, "seeds": seeds})
    ao_jobs.append({"tag": "T_B_ao_star_indep_64", "N": 64, "ris_mode": "star_indep", "regime": "T_B", "Pmax_dbm": pmax_def, "seeds": seeds})
    ao_jobs.append({"tag": "T_C_ao_star_indep_64", "N": 64, "ris_mode": "star_indep", "regime": "T_C", "Pmax_dbm": pmax_def, "seeds": seeds})
    ao_jobs.append({"tag": "T_B_ao_star_32", "N": 32, "ris_mode": "star_coupled", "regime": "T_B", "Pmax_dbm": pmax_def, "seeds": seeds})
    ao_jobs.append({"tag": "T_A_ao_star_128", "N": 128, "ris_mode": "star_coupled", "regime": "T_A", "Pmax_dbm": pmax_def, "seeds": seeds})

    # AO Gap Decomposition on T_B & T_C: full AO vs uniform-ES AO vs RZF+nulling subspace!
    for reg in ("T_B", "T_C"):
        ao_jobs.append({"tag": f"{reg}_ao_uniform_es_64", "N": 64, "ris_mode": "star_coupled", "regime": reg,
                        "Pmax_dbm": pmax_def, "seeds": seeds[:5], "uniform_es_only": True})
        ao_jobs.append({"tag": f"{reg}_ao_rzf_subspace_64", "N": 64, "ris_mode": "star_coupled", "regime": reg,
                        "Pmax_dbm": pmax_def, "seeds": seeds[:5], "rzf_subspace_only": True})

    for j in ao_jobs:
        j["_cache_key"] = f"{j['tag']}_p{int(round(j['Pmax_dbm']))}"
    ao_res = _run_pool(_worker_ao_shared_suite, ao_jobs, max_workers, "B2-MultiStartAO", cache_prefix="b2_ao")

    out = {"seeds": seeds, "pmax_dbm": pmax_list, "pmax_default_dbm": pmax_def, "rl": rl_res, "ao": ao_res}
    p_out = RESULTS_DIR / "exp2_power_hardware.json"
    _atomic_save(p_out, out)
    _sync_result_to_drive(p_out)
    gc.collect()
    return out


def run_block3_csi_and_sensitivity(cfg: dict, seeds: List[int], max_workers: int) -> dict:
    """Pure-Eval 10-Seed CSI Sweep, 1-4 Bit Quant, 3 dB Loss, 16-Subband OFDM, Full-Link SB, & Wall Grid."""
    print(f"\n================ BLOCK 3: CSI, 1-4 BIT QUANT, OFDM, SB & WALL GRID ================", flush=True)
    csi_hw = _run_pool(_worker_csi_and_hardware_ablations, [{"seed": s, "_cache_key": f"s{s}"} for s in seeds], max_workers, "B3-CSI+HW+OFDM", cache_prefix="b3_csi")

    grid_seeds = seeds[: min(5, len(seeds))]
    grid_jobs = []
    for lb in (0.0, 30.0):
        for lw in (10.0, 20.0, "plasterboard_10cm", "concrete_10cm"):
            grid_jobs.append({"L_blk": lb, "L_wall": lw, "seeds": grid_seeds, "_cache_key": f"lb{lb}_lw{lw}"})
    grid_res = _run_pool(_worker_sensitivity_grid, grid_jobs, max_workers, "B3-LsbXLwallGrid", cache_prefix="b3_grid")

    out = {"seeds": seeds, "sigma_e2_sweep": cfg["channel"]["sigma_e2_sweep"], "csi_hw_ofdm": csi_hw, "sensitivity_grid": grid_res}
    p_out = RESULTS_DIR / "exp3_csi_sensitivity.json"
    _atomic_save(p_out, out)
    _sync_result_to_drive(p_out)
    gc.collect()
    return out


def run_block4_multiphase_tradeoff(cfg: dict, seeds: List[int], max_workers: int, det_metric: str, w2_th: float) -> dict:
    """10-Seed Multi-Phase Zero-Shot Stability-Plasticity Sweep (reuses Block-1 lambda=0 & tuned lambda identically!)."""
    print(f"\n================ BLOCK 4: {len(seeds)}-SEED MULTI-PHASE ZERO-SHOT TRADE-OFF ================", flush=True)
    eps = int(cfg["marl"]["episodes_per_phase"])
    lambdas = [float(x) for x in cfg["experiments"]["lambda_ewc_sweep"]]
    hp = _load_val_hyperparams(cfg)
    lam_cm_sel = float(hp.get("actor_only_ewc", {}).get("lambda_actor", 5000.0))
    lam_on_sel = float(hp.get("online_ewc", {}).get("lambda_actor", 5000.0))
    gam_on_sel = float(hp.get("online_ewc", {}).get("ewc_gamma", 0.70))

    # Reuse exact Block-1 6-phase runs at lambda=0 (standard_mappo) & tuned lambda (continual_mappo / online_ewc)!
    reused_runs = []
    exp1_p = RESULTS_DIR / "exp1_continual_3phase.json"
    exp1_d = json.loads(exp1_p.read_text(encoding="utf-8")) if exp1_p.exists() else None

    seqs = {
        "3phase":        ["T_A", "T_B", "T_A"],
        "6phase_multi":  ["T_A", "T_D", "T_C", "T_B", "T_A"],
        "6phase_online": ["T_A", "T_D", "T_C", "T_B", "T_A"],
    }
    jobs = []
    for sn, sq in seqs.items():
        for lam in lambdas:
            # Check exact Block-1 reuse!
            if exp1_d is not None and sn in ("6phase_multi", "6phase_online"):
                b1_tag = None
                if lam == 0.0:
                    b1_tag = "standard_mappo"
                elif sn == "6phase_multi" and abs(lam - lam_cm_sel) < 1e-6:
                    b1_tag = "continual_mappo"
                elif sn == "6phase_online" and abs(lam - lam_on_sel) < 1e-6:
                    b1_tag = "online_ewc"
                if b1_tag is not None and b1_tag in exp1_d["runs"]:
                    for r in exp1_d["runs"][b1_tag]:
                        r_copy = {"eval_history": r["eval_history"], "meta": {"seq_name": sn, "lambda_actor": lam, "seed": r["meta"]["seed"]}}
                        reused_runs.append(r_copy)
                    continue

            for s in seeds:
                if lam == 0.0:
                    method = "standard_mappo"
                elif sn == "6phase_online":
                    method = "online_ewc"
                else:
                    method = "continual_mappo"
                jobs.append({
                    "seq_name": sn, "seq": sq, "eps": eps, "seed": s, "method": method,
                    "det_metric": det_metric, "det_th": w2_th,
                    "lambda_actor": lam, "lambda_critic": 0.0,
                    "ewc_gamma": gam_on_sel if sn == "6phase_online" else None,
                    "branch_phase1": True, "stop_at_final_zeroshot": True,
                })
    for j in jobs:
        j["_cache_key"] = f"{j['seq_name']}_l{int(round(j['lambda_actor']))}_s{j['seed']}"
    print(f"  [B4] Reused {len(reused_runs)} exact Block-1 runs; launching {len(jobs)} sweep runs...", flush=True)
    res = _run_pool(_worker_cl_run, jobs, max_workers, "B4-MultiPhaseZS", cache_prefix="b4_zs")
    out = {"seeds": seeds, "lambda_ewc_sweep": lambdas, "seqs": seqs, "runs": reused_runs + res}
    p_out = RESULTS_DIR / "exp4_multiphase_tradeoff.json"
    _atomic_save(p_out, out)
    _sync_result_to_drive(p_out)
    gc.collect()
    return out


def run_block5_table2_and_ablations(cfg: dict, seeds: List[int], max_workers: int, det_metric: str, w2_th: float) -> dict:
    """10-Seed Continuous Drift-Intensity Sweep (Table II using w2_blk_ue) + 5-Seed Component Ablations (incl. v5 residual & primal-dual)."""
    print(f"\n================ BLOCK 5: CONTINUOUS DRIFT TABLE II & COMPONENT ABLATIONS ================", flush=True)
    eps = int(cfg["marl"]["episodes_per_phase"])
    hp = _load_val_hyperparams(cfg)
    cm_hp = hp.get("actor_only_ewc", {"lambda_actor": 5000.0, "lambda_critic": 0.0})

    t2_jobs = []
    for n_cross in (0, 1, 2, 3, 4):
        for method in ("standard_mappo", "continual_mappo"):
            for s in seeds:
                t2_jobs.append({"seed": s, "n_cross": n_cross, "method": method, "eps": eps,
                                "det_metric": det_metric, "w2_th": w2_th, **cm_hp})
    for j in t2_jobs:
        j["_cache_key"] = f"nc{j['n_cross']}_{j['method']}_s{j['seed']}"
    t2_res = _run_pool(_worker_table2_continuous_drift, t2_jobs, max_workers, "B5-Table2Sweep", cache_prefix="b5_t2")

    ab_seeds = seeds[: min(5, len(seeds))]
    ab_specs = [
        ("ab_no_residual",      {"method": "continual_mappo", "use_residual_policy": False, "branch_phase1": False, **cm_hp}),
        ("ab_fixed_kappa",      {"method": "continual_mappo", "use_primal_dual_qos": False, "branch_phase1": False, **cm_hp}),
        ("ab_no_fifo",          {"method": "continual_mappo", "use_fifo_delay": False, "branch_phase1": False, **cm_hp}),
        ("ab_recency_buf",      {"method": "continual_mappo", "buffer_strategy": "recency", "branch_phase1": False, **cm_hp}),
        ("ab_immediate_snap",   {"method": "continual_mappo", "use_delayed_snapshot": False, "branch_phase1": False, **cm_hp}),
        ("ab_shared_mu",        {"method": "continual_mappo", "bs_param_mode": "rzf_shared", "branch_phase1": False, **cm_hp}),
        ("ab_no_ris_null",      {"method": "continual_mappo", "ris_param_mode": "uniform_es", "branch_phase1": False, **cm_hp}),
        ("ab_subarray_es",      {"method": "continual_mappo", "ris_param_mode": "subarray_es", "branch_phase1": False, **cm_hp}),
        ("ab_unconstrained_bf", {"method": "continual_mappo", "bs_param_mode": "unconstrained_bf", "branch_phase1": False, **cm_hp}),
    ]
    ab_jobs = []
    for tag, sp in ab_specs:
        for s in ab_seeds:
            j = {"tag": tag, "seq": ["T_A", "T_B", "T_A"], "eps": eps, "seed": s, "det_metric": det_metric, "det_th": w2_th}
            j.update(sp)
            ab_jobs.append(j)
    for j in ab_jobs:
        j["_cache_key"] = f"{j['tag']}_s{j['seed']}"
    ab_res = _run_pool(_worker_cl_run, ab_jobs, max_workers, "B5-ComponentAblations", cache_prefix="b5_ab")
    ab_grouped: Dict[str, list] = {}
    for r in ab_res:
        ab_grouped.setdefault(r["meta"]["tag"], []).append(r)

    out = {"seeds": seeds, "transitions": t2_res, "component_ablations": ab_grouped}
    p_out = RESULTS_DIR / "exp5_drift_table2.json"
    _atomic_save(p_out, out)
    _sync_result_to_drive(p_out)
    gc.collect()
    return out


def main():
    global _GLOBAL_DEADLINE_S
    parser = argparse.ArgumentParser()
    parser.add_argument("--blocks", nargs="+", type=int, default=[0, 1, 2, 3, 4, 5])
    parser.add_argument("--smoke", action="store_true", help="Fast 1-seed smoke test")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--max-minutes", type=float, default=0.0, help="Graceful checkpoint pause after N minutes (0=unlimited)")
    parser.add_argument("--skip-done", action="store_true", help="Skip blocks whose final expN_*.json already exists")
    args = parser.parse_args()

    cfg = _load_cfg()
    req_w = int(args.workers if args.workers is not None else cfg["experiments"].get("max_workers", 3))
    max_workers = min(3, req_w) if sys.platform == "win32" else max(1, req_w)
    det_metric, w2_th = _load_w2_threshold()
    if args.max_minutes > 0.0:
        _GLOBAL_DEADLINE_S = time.perf_counter() + args.max_minutes * 60.0

    if args.smoke:
        seeds = [int(cfg["experiments"]["base_seed"])]
        print(f"=== 1-SEED v5 SMOKE TEST (metric={det_metric}, w2_th={w2_th:.3f}, workers={max_workers}) ===", flush=True)
    else:
        base = int(cfg["experiments"]["base_seed"])
        n_s = int(cfg["experiments"]["num_seeds"])
        seeds = [base + i for i in range(n_s)]
        print(f"=== UNIFIED {n_s}-SEED v5 SUITE (seeds={seeds[0]}..{seeds[-1]}, metric={det_metric}, th={w2_th:.3f}, workers={max_workers}) ===", flush=True)

    block_files = {
        0: RESULTS_DIR / "exp0_validation.json",
        1: RESULTS_DIR / "exp1_continual_3phase.json",
        2: RESULTS_DIR / "exp2_power_hardware.json",
        3: RESULTS_DIR / "exp3_csi_sensitivity.json",
        4: RESULTS_DIR / "exp4_multiphase_tradeoff.json",
        5: RESULTS_DIR / "exp5_drift_table2.json",
    }

    t_all = time.perf_counter()
    try:
        if 0 in args.blocks and not args.smoke and not (args.skip_done and block_files[0].exists()):
            run_block0_validation(cfg, max_workers, det_metric, w2_th)
        if 1 in args.blocks and not (args.skip_done and block_files[1].exists()):
            run_block1_main(cfg, seeds, max_workers, det_metric, w2_th)
        if 2 in args.blocks and not (args.skip_done and block_files[2].exists()):
            run_block2_power_net_ao(cfg, seeds, max_workers)
        if 3 in args.blocks and not (args.skip_done and block_files[3].exists()):
            run_block3_csi_and_sensitivity(cfg, seeds, max_workers)
        if 4 in args.blocks and not (args.skip_done and block_files[4].exists()):
            run_block4_multiphase_tradeoff(cfg, seeds, max_workers, det_metric, w2_th)
        if 5 in args.blocks and not (args.skip_done and block_files[5].exists()):
            run_block5_table2_and_ablations(cfg, seeds, max_workers, det_metric, w2_th)
    except _CheckpointPause:
        print(f"\n[CHECKPOINT PAUSE] Cleanly saved all completed jobs after {(time.perf_counter() - t_all)/60.0:.2f} min. Re-run with --skip-done to continue.", flush=True)
        sys.exit(42)

    print(f"\nALL REQUESTED v5 BLOCKS COMPLETED in {(time.perf_counter() - t_all)/60.0:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
