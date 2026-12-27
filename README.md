# Continual MAPPO for Mobility-Aware 6G Multi-STAR-RIS Indoor NOMA Networks

[![Paper](https://img.shields.io/badge/Manuscript-IEEE%20WCL%20(Submitted)-00629B.svg)](manuscript.pdf)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official code, C99 real-time slot kernel, 10-seed simulation logs, physics unit tests, and reproducibility pipeline for:

> **Continual MAPPO for Mobility-Aware 6G Multi-STAR-RIS Indoor NOMA Networks**  
> Sepehr Rahmani, Sana Rahmani, and Sina Rahmani  
> *Submitted to IEEE Wireless Communications Letters (2026)*

---

## Overview

Indoor 28 GHz links experience severe concrete-wall penetration (37–49 dB) and 30 dB human self-blocking, motivating wall-mounted **simultaneously transmitting and reflecting reconfigurable intelligent surfaces (STAR-RISs)** with passive coupled phase shifts ($|\vartheta_{k,n}^T - \vartheta_{k,n}^R| = \pi/2$). Under pedestrian doorway mobility and intra-room shutters, abrupt wall-loss jumps and transmission/reflection (T/R) mode flips cause spatial concept drift and catastrophic forgetting in multi-agent reinforcement learning (MARL).

We introduce **Localization-Free, BS-Hosted Residual Continual MAPPO** for coupled multi-STAR-RIS overloaded clustered NOMA ($M_t = 2 < U = 4$), combining:
1. **Zero-initialized residual policies** on a localization-free (blind) heuristic manifold with closed-form $2\times 2$ QoS-projected RZF beamforming and nulling co-phasing.
2. **Mode-switched TS-pilot / ES-data channel estimation** ($\tau_p = 17$ symbols, $N_g = 4$/face, matched-load absorbing RIS-off symbol) enabling blind R/T separation without UE positions or $\chi$ labels.
3. **Closed-form per-UE $2\times 2$ Gaussian 2-Wasserstein (Fréchet) drift detector** ($\mathcal{W}_2^{\mathrm{blk}}$) capturing 1–4 UE doorway crossings and zero-χ intra-room shutters (`1.0000` AUROC, `0.00` FA/phase, `0%` miss).
4. **Bounded actor-only multi-anchor EWC** ($R \le 6$, FIFO eviction, `1.72 MB` memory — $3\times$ lower than CLEAR and $2\times$ lower than actor–critic EWC).

<p align="center">
  <img src="figures/fig1_system_model.png" width="46%" alt="Indoor 28 GHz System Layout" />
  <img src="figures/fig2_continual_resilience.png" width="48%" alt="6-Phase Continual Trajectories" />
</p>

---

## Headline Verified Results (10 Seeds, $N = 64$ Coupled, $P_{\max} = 33$ dBm)

| Metric | Proposed (Residual Continual MAPPO) | Baseline Comparison |
| :--- | :---: | :--- |
| **C99 End-to-End Latency** (GaAs <0.5 µs) | **0.201 ms** (`P99 = 0.535 ms`, `1.3%` miss) | **48.4×–154.5×** faster than 1-/5-start C/BLAS AO (`9.70`/`30.98 ms`) |
| **Optimality vs. 5-Start 400-Slot AO** | **82.7%–91.9%** (`83.3%` $\mathcal{T}_A$, `85.4%` $\mathcal{T}_B$, `82.7%` $\mathcal{T}_C$, `91.9%` $\mathcal{T}_D$) | Only `3.4%–9.6%` residual-RL gap below RZF+nulling |
| **6-Phase All-ZS Retention** ($\mathcal{T}_A, \mathcal{T}_C, \mathcal{T}_D$) | **1.366 ± 0.043 Gbps** (`100.1%` $\mathcal{T}_A$, `FM = -0.1%`) | Beats Std. MAPPO (`1.288`, $p_{t,\mathrm{Holm}} = 2.2\times 10^{-3}$) & Blind Heuristic (`1.343`, $p_{t,\mathrm{Holm}} = 0.0431$) |
| **Residual Policy Gain** (Table IV, 5 seeds) | **1.416 Gbps** (`11.7%` $\mathrm{Out}_B$) | **+13.3%** $\mathcal{T}_B$ & **−16.4 pp** $\mathrm{Out}_B$ vs. No Residual (`1.250`, `28.1%`) |
| **Net Rate vs. Conventional $180^\circ$ RIS** (23 dBm UL SRS + Bessel) | **0.763 Gbps** ($\mathcal{T}_B$) / **0.805 Gbps** ($\mathcal{T}_C$) | **+65.3%–+76.1%** ($\mathcal{T}_B$) and **+7.3%–+14.0%** ($\mathcal{T}_C$); preserved under identical 5 µs PIN diodes (`0.704`/`0.743` vs. `0.426`/`0.692` Gbps) |
| **Memory Footprint** | **1.72 MB** (`54,643` params, $N$-invariant) | **3.0×** smaller than CLEAR (`5.16 MB`), **2.0×** smaller than Actor–Critic EWC (`3.52 MB`) |

<p align="center">
  <img src="figures/fig3_power_scaling.png" width="94%" alt="Power Scaling and Net Rate" />
</p>
<p align="center">
  <img src="figures/fig4_cdf_tradeoff.png" width="94%" alt="SINR CDF and Stability-Plasticity Trade-Off" />
</p>

---

## Repository Structure

```text
.
├── configs/
│   └── default.yaml              # Unified 28 GHz channel, geometry, MARL, and EWC configuration
├── src/
│   ├── geometry.py               # 3D office layout, doorways, ray–wall intersections, 3GPP antennas
│   ├── channel.py                # ITU-R P.2040-4 Fresnel concrete walls, Tang RIS PL, Rician, Bessel aging, TS pilots
│   ├── env.py                    # Overloaded clustered MISO-NOMA environment & residual physics-informed decoder
│   ├── drift_detector.py         # Closed-form per-UE 2x2 W2 detector + Diagonal W2, CUSUM, Jeffreys KL, Mean-shift
│   ├── networks.py               # N-invariant BS & STAR-RIS actors and centralized critic (54,643 params)
│   ├── ewc.py                    # FIFO-guarded reservoir buffer & bounded multi-anchor actor EWC
│   ├── mappo.py                  # Full-batch PPO + GAE + primal-dual QoS trainer
│   ├── baselines.py              # Online EWC, CLEAR, MAS, L2, Periodic EWC, Blind Heuristic, SDMA/OMA
│   ├── ao_optimizer.py           # Multi-start C/BLAS alternating optimization upper reference
│   └── fast_slot_kernel.c        # C99 real-time slot inference kernel (0.201 ms mean E2E)
├── scripts/
│   ├── run_experiments.py        # Unified 10-seed benchmark suite (Blocks 0–5)
│   ├── stats_tests.py            # Automated consistency gates, paired t/Wilcoxon Holm–Bonferroni tests
│   ├── calibrate_detector.py     # Independent drift detector calibration & stress sweeps
│   ├── benchmark_latency.py      # Single-thread CPU latency & memory profiling
│   ├── plot_figures.py           # Publication-grade 1:1 IEEE vector figure generator (Figs. 1–4)
│   └── audit_manuscript.py       # Automated 4-page layout, citation, and Single-Source-of-Truth audit
├── tests/
│   └── test_physics.py           # Physical link budget, Shannon bound, TS-pilot, QoS projection & W2 unit tests
├── results/                      # Complete 10-seed raw JSON logs & experiment_summary.json
├── figures/                      # Final IEEE vector PDFs and PNG previews (Figs. 1–4)
├── manuscript.tex                # Camera-ready 4-page IEEE WCL LaTeX source
├── manuscript.pdf                # Compiled 4-page IEEE WCL manuscript
├── reproduce_all.py              # One-command full reproduction entrypoint
├── requirements.txt              # Python dependencies
├── CITATION.cff                  # GitHub citation metadata
└── LICENSE                       # MIT License
```

---

## Quickstart & Reproduction

### 1. Environment Setup
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run Physics & Mathematical Verification Tests
```bash
pytest -v tests/test_physics.py
```

### 3. Fast Verification From Saved 10-Seed Results (< 10 seconds)
Regenerate all statistical consistency gates, all four IEEE vector figures, and run the manuscript audit directly from `results/`:
```bash
python -u -m scripts.stats_tests
python -u -m scripts.plot_figures
python -u -m scripts.audit_manuscript
```

### 4. Full End-to-End 10-Seed Reproduction
To re-run all simulations from scratch (Validation Block 0 + 10-seed Blocks 1–5 + calibration + latency + plots):
```bash
python -u reproduce_all.py
```

---

## Citation

If you find this code or framework useful in your research, please cite:

```bibtex
@article{rahmani2026continual,
  author  = {Rahmani, Sepehr and Rahmani, Sana and Rahmani, Sina},
  title   = {Continual {MAPPO} for Mobility-Aware {6G} Multi-{STAR-RIS} Indoor {NOMA} Networks},
  journal = {IEEE Wireless Communications Letters},
  year    = {2026},
  note    = {Submitted}
}
```

## License

This project is released under the [MIT License](LICENSE).
