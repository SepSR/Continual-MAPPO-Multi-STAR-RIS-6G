"""One-command end-to-end reproducibility & verification pipeline for the 4-page IEEE WCL manuscript (v5).

Runs (with single-threaded BLAS/Torch across 3 workers for safe, deterministic execution on 4C/8T CPUs):
  1) Physics, geometry, channel, residual policy, primal-dual QoS, and fair M_t=4 SDMA tests (pytest 7/7)
  2) Independent blind per-UE 2x2 W2 drift detector calibration (N_cal=16,672) & 120-trial held-out evaluation
  3) Same-stack C/BLAS vs. PyTorch CPU latency, amortized LMMSE, deadline-miss fallback, and memory benchmark
  4) Unified 10-seed (42..51) 6-block PyTorch experiment suite (Blocks 0-5, max_workers=3, atomic checkpoints)
  5) Statistical analysis (paired t-CI, d_z, Holm-Bonferroni t/Wilcoxon) & hard consistency gates (Gates 0-6)
  6) Publication-grade IEEE WCL vector figures with >=8pt fonts & semi-transparent legends (Figs. 1-4)
  7) Automated 4-page asymmetric-margin, uniform no-DOI citations, SSOT, and prose audit (scripts/audit_manuscript.py)
"""

from __future__ import annotations

import os
import subprocess
import sys


def run_step(cmd: list[str], label: str) -> None:
    print(f"\n{'='*72}\n[REPRODUCE] {label}\n{'='*72}", flush=True)
    env = os.environ.copy()
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[k] = "1"
    subprocess.run(cmd, check=True, env=env)


def main() -> None:
    py = sys.executable
    run_step([py, "-m", "pytest", "-v", "tests/test_physics.py"], "1/7 Physics, Residual & QoS Unit Tests")
    run_step([py, "-u", "-m", "scripts.calibrate_detector"], "2/7 Independent Drift Detector Calibration")
    run_step([py, "-u", "-m", "scripts.benchmark_latency"], "3/7 Same-Stack CPU Latency & Memory Benchmark")
    run_step(
        [py, "-u", "-m", "scripts.run_experiments", "--blocks", "0", "1", "2", "3", "4", "5", "--workers", "3"],
        "4/7 Unified 10-Seed v5 Experiment Suite",
    )
    run_step([py, "-u", "-m", "scripts.stats_tests"], "5/7 Statistical Tests & Hard Consistency Assertions")
    run_step([py, "-u", "-m", "scripts.plot_figures"], "6/7 IEEE WCL Vector Figures (Figs. 1-4)")
    run_step([py, "-u", "-m", "scripts.audit_manuscript"], "7/7 Automated 4-Page Manuscript Adversarial Audit")
    print("\nALL 10-seed v5 experiments, assertions, figures, and 4-page manuscript gates PASSED 100%!")


if __name__ == "__main__":
    main()
