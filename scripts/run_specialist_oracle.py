"""Train a clean per-regime Specialist MAPPO Oracle (no cross-task interference!) for 5 seeds
and evaluate it dynamically along the exact same 3-phase UE trajectories as Exp1.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import yaml

from src.env import MultiStarRisEnv
from src.mappo import MAPPOTrainer

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"


def _worker_specialist_oracle(seed: int) -> dict:
    torch.set_num_threads(1)
    with open(ROOT / "configs" / "default.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seq = ["T_A", "T_B", "T_A"]
    eps = 90
    specialists = {}
    heldout = {}
    for reg, ev_base in [("T_A", 9000), ("T_B", 9100), ("T_C", 9200)]:
        env = MultiStarRisEnv(cfg, N=32, ris_mode="star", sigma_e2=0.0, Pmax_dbm=30.0, seed=seed, simulate_fp16_backhaul=False)
        tr = MAPPOTrainer(cfg, env, method="standard_mappo", seed=seed)
        tr.run_sequence([reg], episodes_per_phase=120)
        specialists[reg] = tr
        heldout[reg] = tr.evaluate_heldout(reg, eval_seed=ev_base + seed, n_episodes=15)

    # Evaluate dynamic specialist Oracle along the EXACT same trajectory seed as Exp1!
    eval_env = MultiStarRisEnv(cfg, N=32, ris_mode="star", sigma_e2=0.0, Pmax_dbm=30.0, seed=seed, simulate_fp16_backhaul=False)
    obs, state = eval_env.reset_regime(seq[0], reset_fading=True)
    ep_rates = []
    for p_idx, reg in enumerate(seq):
        if p_idx > 0:
            obs, state = eval_env.transition_regime(reg)
        tr = specialists[reg]
        for _ in range(eps):
            r_sum = 0.0
            for _ in range(eval_env.T_ep):
                bs_a, ris_as, _, _, _, _, _ = tr.select_actions(obs, state, deterministic=True)
                obs, state, _, info = eval_env.step(bs_a, ris_as)
                r_sum += info["gross_rate_gbps"]
            ep_rates.append(r_sum / eval_env.T_ep)

    return {"seed": seed, "ep_rates": ep_rates, "heldout": heldout}


def main():
    t0 = time.perf_counter()
    seeds = [42, 43, 44, 45, 46]
    with ProcessPoolExecutor(max_workers=5) as pool:
        or_res = list(pool.map(_worker_specialist_oracle, seeds))

    exp1_path = RESULTS_DIR / "exp1_continual_3phase.json"
    exp1 = json.loads(exp1_path.read_text(encoding="utf-8"))
    exp1["oracle"] = or_res
    exp1_path.write_text(json.dumps(exp1), encoding="utf-8")
    print(f"Updated Specialist Oracle in exp1_continual_3phase.json in {(time.perf_counter()-t0):.1f}s")
    for reg in ("T_A", "T_B", "T_C"):
        vals = [r["heldout"][reg]["mean_rate"] for r in or_res]
        print(f"  Specialist Oracle {reg}: {np.mean(vals):.3f} +/- {np.std(vals, ddof=1):.3f} Gbps")


if __name__ == "__main__":
    main()
