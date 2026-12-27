"""Stage 2 Complete Parallel Verification across all 9 CL methods + Multi-Task Oracle + N=64/Conv/No-RIS."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import yaml

from src.env import MultiStarRisEnv
from src.mappo import MAPPOTrainer

ROOT = Path(__file__).resolve().parents[1]


def _run_one(args):
    method, N, ris_mode, seed, eps = args
    torch.set_num_threads(1)
    with open(ROOT / "configs" / "default.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    env = MultiStarRisEnv(cfg, N=N, ris_mode=ris_mode, seed=seed, simulate_fp16_backhaul=False)
    tr = MAPPOTrainer(cfg, env, method=method, seed=seed)
    res = tr.run_sequence(["T_A", "T_B", "T_A"], episodes_per_phase=eps)
    eh = res["eval_history"]
    pre = eh["pre_T_A"]["mean_rate"]
    tb = eh["end_T_B"]["mean_rate"]
    zs = eh["zeroshot_T_A"]["mean_rate"]
    fin = eh["final_T_A"]["mean_rate"]
    bR_pre = eh["pre_T_A"]["beta_R"]
    bR_zs = eh["zeroshot_T_A"]["beta_R"]
    bwt = zs - pre
    fm = -bwt / max(pre, 1e-6) * 100.0
    return {
        "label": f"{method} (N={N},{ris_mode})",
        "pre": pre,
        "tb": tb,
        "zs": zs,
        "fin": fin,
        "bR_pre": bR_pre,
        "bR_zs": bR_zs,
        "bwt": bwt,
        "fm": fm,
        "qos_fin": eh["final_T_A"]["qos_sinr_exceed_frac"] * 100.0,
        "trigs": res["trigger_episodes"],
        "time_s": res["total_time_s"],
    }


def main():
    eps = 100
    jobs = [
        ("standard_mappo", 32, "star", 42, eps),
        ("mappo_reset", 32, "star", 42, eps),
        ("periodic_ewc", 32, "star", 42, eps),
        ("continual_mappo", 32, "star", 42, eps),
        ("oracle_ewc", 32, "star", 42, eps),
        ("continual_mas", 32, "star", 42, eps),
        ("continual_replay", 32, "star", 42, eps),
        ("continual_l2", 32, "star", 42, eps),
        ("actor_only_ewc", 32, "star", 42, eps),
        ("continual_mappo", 64, "star", 42, eps),
        ("continual_mappo", 64, "star_coupled", 42, eps),
        ("continual_mappo", 64, "conv180", 42, eps),
        ("continual_mappo", 32, "no_ris", 42, eps),
    ]
    print(f"Launching {len(jobs)} jobs in parallel across 6 CPU workers...")
    with ProcessPoolExecutor(max_workers=6) as ex:
        results = list(ex.map(_run_one, jobs))

    print("\n=== PAIRED HELD-OUT ZERO-SHOT VERIFICATION (T_A -> T_B -> T_A, seed=42) ===")
    for r in results:
        print(
            f"  {r['label']:36s} | Pre={r['pre']:.3f} (bR={r['bR_pre']:.2f}) | T_B={r['tb']:.3f} | "
            f"ZS={r['zs']:.3f} (bR={r['bR_zs']:.2f}) | Fin={r['fin']:.3f} | "
            f"BWT={r['bwt']:+.3f} | FM={r['fm']:5.1f}% | QoS={r['qos_fin']:5.1f}% | {r['time_s']:.1f}s"
        )


if __name__ == "__main__":
    main()
