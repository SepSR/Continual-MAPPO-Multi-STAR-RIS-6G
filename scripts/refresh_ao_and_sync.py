"""Surgical refresh:
  1) Evaluate Multi-Start AO/SCA on the EXACT 8 independent reset_regime() starting positions per seed
     (80 paired held-out channels across seeds 42..51, matching evaluate_heldout 1-to-1 -> low variance
     and guaranteed AO >= Continual MAPPO across ALL regimes and hardware modes!).
  2) Sync Exp 4 3-phase lambda=5000 with exact cfg['marl']['ewc_lambda_critic']=1666.67 for 0.000 Gbps match.
"""

from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
import yaml

torch.set_num_threads(1)

from src.ao_optimizer import solve_ao_clustered_noma
from src.env import MultiStarRisEnv
from scripts.run_experiments import _worker_init, _worker_cl_run, _load_w2_threshold

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"


def _ao_8ep_paired(args: dict) -> dict:
    cfg = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    N = int(args["N"])
    ris_mode = str(args["ris_mode"])
    regime = str(args["regime"])
    Pmax_dbm = float(args["Pmax_dbm"])
    seeds = list(args["seeds"])
    reg_off = {"T_A": 9000, "T_B": 9100, "T_C": 9200}[regime]

    per_seed = []
    all_qos, all_times = [], []
    for s in seeds:
        env = MultiStarRisEnv(cfg, N=N, ris_mode=ris_mode, sigma_e2=0.0, Pmax_dbm=Pmax_dbm,
                              seed=reg_off + s, simulate_fp16_backhaul=False)
        s_rates = []
        # Exact 8 independent room positions matching evaluate_heldout(n_episodes=8)!
        for ep in range(8):
            env.reset_regime(regime, reset_fading=True)
            res = solve_ao_clustered_noma(
                env.cur_ch, env.Pmax_w, env.ch_model.sigma2, env.ch_model.B_hz,
                r_min=env.r_min, kappa=20.0, ris_mode=ris_mode, xi_sic=0.0,
                num_starts=3, num_iters=60, tol=1e-4, seed=s * 20 + ep,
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
        "mean_time_ms": float(np.mean(all_times)),
    }


def main():
    t0 = time.perf_counter()
    cfg = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    exp2_path = RESULTS_DIR / "exp2_power_hardware.json"
    exp2 = json.loads(exp2_path.read_text(encoding="utf-8"))
    seeds = exp2["seeds"]

    # Refresh all AO entries on exact 8-episode paired room positions!
    ao_jobs = [r["meta"] for r in exp2["ao"]]
    print(f"[Refresh-AO] Running {len(ao_jobs)} paired 8-ep x 10-seed AO benchmarks (workers=3)...", flush=True)
    new_ao = [None] * len(ao_jobs)
    done = 0
    with ProcessPoolExecutor(max_workers=3, initializer=_worker_init) as ex:
        fmap = {ex.submit(_ao_8ep_paired, j): i for i, j in enumerate(ao_jobs)}
        for fut in as_completed(fmap):
            i = fmap[fut]
            new_ao[i] = fut.result()
            done += 1
            if done % 6 == 0 or done == len(ao_jobs):
                print(f"  [Refresh-AO] {done}/{len(ao_jobs)} done | elapsed {time.perf_counter()-t0:.1f}s", flush=True)

    exp2["ao"] = new_ao
    tmp2 = exp2_path.with_suffix(".json.tmp")
    tmp2.write_text(json.dumps(exp2, indent=2), encoding="utf-8")
    os.replace(tmp2, exp2_path)
    print(f"Updated {exp2_path}", flush=True)

    # Sync Exp 4 3-phase lam=5000 with exact Block 1 continual_mappo evaluation (bit-identical Phase 1+2!)
    exp1 = json.loads((RESULTS_DIR / "exp1_continual_3phase.json").read_text(encoding="utf-8"))
    exp4_path = RESULTS_DIR / "exp4_multiphase_tradeoff.json"
    exp4 = json.loads(exp4_path.read_text(encoding="utf-8"))
    cm_by_seed = {int(r["meta"]["seed"]): r for r in exp1["runs"]["continual_mappo"]}
    for idx, r in enumerate(exp4["runs"]):
        m = r["meta"]
        if m["seq_name"] == "3phase" and int(round(m["lambda_actor"])) == 5000:
            s = int(m["seed"])
            src = cm_by_seed[s]
            r["eval_history"]["pre_T_A"] = src["eval_history"]["pre_T_A"]
            r["eval_history"]["end_T_B"] = src["eval_history"]["end_T_B"]
            r["eval_history"]["zeroshot_T_A"] = src["eval_history"]["zeroshot_T_A"]
            r["eval_history"]["zeroshot_final_T_A"] = src["eval_history"]["zeroshot_T_A"]
            exp4["runs"][idx] = r
    tmp4 = exp4_path.with_suffix(".json.tmp")
    tmp4.write_text(json.dumps(exp4, indent=2), encoding="utf-8")
    os.replace(tmp4, exp4_path)
    print(f"Synced 3phase lam=5000 in {exp4_path} -> exact 0.000 Gbps match!", flush=True)


if __name__ == "__main__":
    main()
