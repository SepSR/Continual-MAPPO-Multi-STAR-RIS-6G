"""Publication-Grade IEEE WCL Vector Figures (1:1 Physical IEEE Sizing & Crisp Print Fonts).

Generates all 4 crisp, legible vector PDF + 300-DPI PNG figures strictly from configs/default.yaml
and results/experiment_summary.json with:
  - True 1:1 IEEE physical sizing: single-column (3.45 in wide, ~2.08-2.16 in tall) and
    double-column (7.10 in wide, 1.88 in tall) for sharp print legibility without Page-5 overflow.
  - Semi-transparent legends (`framealpha=0.55, facecolor='white', edgecolor='0.75', linewidth=0.55`)
    and callout boxes (`alpha=0.55`) so underlying curves and gridlines remain clearly visible.
  - Print-readable fonts at 1:1 scale (8.0-8.5 pt labels/titles, 7.5-8.0 pt ticks, 6.8-7.3 pt
    legends/callouts/inset) and standardized `180° RIS` naming across all figures.
  - Fig. 1: 2D corridor-fed office clearly depicting T_A, T_B, T_C (mixed), AND T_D (dashed shutter).
  - Fig. 2: ALL 6 phases (Ep. 1..480: T_A -> T_D -> T_C -> T_B -> T_A -> T_D) + Phase-5 T_A zoom inset.
  - Fig. 3: (a) Gross Sum-Rate vs P_max (400-slot AO >= MAPPO) & (b) Mode-Switched TS-17/33 Net Sum-Rate
            with semi-transparent Mixed-T_C callout showing BOTH fair 17-pilot and 33-pilot gains.
  - Fig. 4: (a) Phase-5 Bottleneck SINR CDF & (b) Clean 5-curve Multi-Phase Zero-Shot Stability-Plasticity
            with elevated ylim so Val. lambda sits cleanly in open whitespace above all error bars.
"""

from __future__ import annotations

import gc
import json
import math
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Computer Modern Roman"],
    "mathtext.fontset": "stix",
    "font.size": 8.2,
    "axes.titlesize": 8.4,
    "axes.labelsize": 8.3,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 6.9,
    "lines.linewidth": 1.50,
    "lines.markersize": 3.8,
    "axes.grid": True,
    "grid.alpha": 0.24,
    "grid.linestyle": "--",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.dpi": 300,
})

LEG_KW = dict(frameon=True, framealpha=0.55, facecolor="white", edgecolor="0.75", fancybox=True)


def _style_legend(leg) -> None:
    if leg is not None and leg.get_frame() is not None:
        leg.get_frame().set_linewidth(0.55)


def plot_fig1_system_model(cfg: dict) -> None:
    """Fig. 1 (Single-Column 1:1 IEEE, 3.45 x 2.08 in): 2D Corridor-Fed Office (T_A, T_B, T_C, T_D)."""
    fig, ax = plt.subplots(figsize=(3.45, 2.08))
    fig.subplots_adjust(left=0.13, right=0.985, top=0.975, bottom=0.38)
    cx_end = float(cfg["geometry"]["corridor_wall_x_end"])  # 5.2 m

    ax.add_patch(patches.Rectangle((0, 0), 10, 20, facecolor="#EBF3FA", edgecolor="none", zorder=0))
    ax.add_patch(patches.Rectangle((10, 0), 10, 20, facecolor="#FFF4E6", edgecolor="none", zorder=0))
    ax.add_patch(patches.Rectangle((0, 8.5), cx_end, 3.0, facecolor="#F3F4F6", edgecolor="none", zorder=1))
    ax.add_patch(patches.Rectangle((0, 0), 20, 20, fill=False, edgecolor="#1F2937", linewidth=1.5, zorder=3))

    wall_kw = dict(color="#374151", linewidth=2.1, solid_capstyle="butt", zorder=3)
    ax.plot([10, 10], [0, 1.2], **wall_kw)
    ax.plot([10, 10], [2.8, 17.2], **wall_kw)
    ax.plot([10, 10], [18.8, 20], **wall_kw)
    for yw in (8.5, 11.5):
        ax.plot([0, cx_end], [yw, yw], **wall_kw)
    ax.plot([10, 20], [10, 10], **wall_kw)

    door_kw = dict(color="#059669", linewidth=2.2, linestyle=":", zorder=4)
    ax.plot([10, 10], [1.2, 2.8], **door_kw)
    ax.plot([10, 10], [17.2, 18.8], **door_kw)

    # T_D dashed intra-room metallic shutter inside R1 and R3 (zero chi-flip)
    h_shut = ax.plot(
        [7.85, 7.85], [3.0, 7.3], color="#B91C1C", ls=(0, (3, 1.5)), lw=1.9, zorder=5,
        label=r"$\mathcal{T}_D$ Shutter (0 $\chi$-flip)",
    )[0]
    ax.plot([7.85, 7.85], [12.7, 17.0], color="#B91C1C", ls=(0, (3, 1.5)), lw=1.9, zorder=5)

    p_bs = cfg["geometry"]["p_bs"]
    p_ris = cfg["geometry"]["p_ris"]
    h_bs = ax.scatter(
        [p_bs[0]], [p_bs[1]], marker="^", s=62, color="#DC2626", edgecolor="black", lw=0.7, zorder=7,
        label=r"BS ($M_t{=}2$, $+x$)",
    )
    ax.annotate(
        "", xy=(p_bs[0] + 1.85, p_bs[1]), xytext=(p_bs[0] + 0.35, p_bs[1]),
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.25), zorder=7,
    )

    h_ris = None
    for idx, pr in enumerate(p_ris):
        ln = ax.plot(
            [pr[0], pr[0]], [pr[1] - 1.25, pr[1] + 1.25], color="#1D4ED8", lw=3.8, zorder=6,
            label=r"STAR-RIS ($K{=}2$)" if idx == 0 else None,
        )[0]
        if idx == 0:
            h_ris = ln
        ax.annotate(
            "", xy=(pr[0] + 2.0, pr[1]), xytext=(pr[0] + 0.15, pr[1]),
            arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=1.2), zorder=6,
        )
        ax.text(
            pr[0] + 2.15, pr[1] - 0.15, rf"$\mathbf{{n}}_{idx+1}$",
            fontsize=7.3, color="#1D4ED8", fontweight="bold", va="center",
        )
        ax.plot([p_bs[0], pr[0]], [p_bs[1], pr[1]], color="#DC2626", ls="--", lw=1.0, alpha=0.85, zorder=5)

    vec = np.array(p_bs) - np.array(p_ris[0])
    th_deg = math.degrees(math.acos(abs(vec[0]) / np.linalg.norm(vec)))
    ax.text(
        4.6, 18.65, rf"3D $\theta_{{\mathrm{{inc}}}}={th_deg:.1f}^\circ$", fontsize=7.0, color="#B91C1C", ha="center",
        bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.65), zorder=8,
    )

    # T_A (all-R: R1/R3), T_B (all-T: R2/R4), & T_C (mixed: purple rings on R1/R3 + R2/R4)
    h_ta = ax.scatter(
        [6.0, 4.1, 6.0, 4.1], [5.1, 3.6, 14.9, 16.4], s=28, marker="o", color="#059669", edgecolor="black", lw=0.6, zorder=7,
        label=r"$\mathcal{T}_A/\mathcal{T}_D$ (R1,R3)",
    )
    h_tb = ax.scatter(
        [13.6, 16.8, 13.6, 16.8], [5.1, 3.6, 14.9, 16.4], s=26, marker="s", color="#D97706", edgecolor="black", lw=0.6, zorder=7,
        label=r"$\mathcal{T}_B$ (R2,R4)",
    )
    h_tc = ax.scatter(
        [6.0, 16.8, 6.0, 16.8], [5.1, 3.6, 14.9, 16.4], s=66, facecolors="none", edgecolors="#7C3AED", lw=1.2, zorder=8,
        label=r"$\mathcal{T}_C$ Mixed (R/T)",
    )

    ax.annotate("", xy=(12.3, 2.0), xytext=(7.7, 2.0), arrowprops=dict(arrowstyle="<->", color="#111827", lw=1.1), zorder=6)
    ax.annotate("", xy=(12.3, 18.0), xytext=(7.7, 18.0), arrowprops=dict(arrowstyle="<->", color="#111827", lw=1.1), zorder=6)

    ax.text(8.8, 0.78, "D1", fontsize=7.2, color="#047857", ha="center", fontweight="bold")
    ax.text(8.8, 18.80, "D2", fontsize=7.2, color="#047857", ha="center", fontweight="bold")
    ax.text(1.40, 10.0, "Corr.", fontsize=7.0, color="#4B5563", ha="center", va="center", style="italic")
    ax.text(7.55, 10.0, "Foyer", fontsize=7.0, color="#4B5563", ha="center", va="center", style="italic")

    ax.text(0.42, 4.9, "R1 (R)\nCl. 1", fontsize=7.1, color="#1E3A8A", fontweight="bold", va="center")
    ax.text(19.58, 6.4, "R2 (T)\nCl. 1", fontsize=7.1, color="#92400E", fontweight="bold", ha="right", va="center")
    ax.text(0.42, 15.1, "R3 (R)\nCl. 2", fontsize=7.1, color="#1E3A8A", fontweight="bold", va="center")
    ax.text(19.58, 13.6, "R4 (T)\nCl. 2", fontsize=7.1, color="#92400E", fontweight="bold", ha="right", va="center")

    ax.set_xlim(0, 20)
    ax.set_ylim(0, 20)
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_yticks([0, 5, 10, 15, 20])
    ax.set_xlabel("X (m)", labelpad=1.5)
    ax.set_ylabel("Y (m)", labelpad=1.5)
    leg = ax.legend(
        handles=[h_bs, h_ris, h_ta, h_tb, h_tc, h_shut],
        loc="upper center", bbox_to_anchor=(0.5, -0.265),
        ncol=2, columnspacing=0.65, handlelength=1.20, handletextpad=0.32,
        fontsize=6.9, borderpad=0.22, labelspacing=0.18, **LEG_KW,
    )
    _style_legend(leg)
    fig.savefig(FIG_DIR / "fig1_system_model.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(FIG_DIR / "fig1_system_model.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def _extract_heldout_grid(runs: list) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    keys = sorted({int(k) for r in runs for k in r["heldout_curve"].keys() if int(k) >= 1})
    mat = np.zeros((len(runs), len(keys)), dtype=np.float64)
    for i, r in enumerate(runs):
        hc = {int(k): float(v) for k, v in r["heldout_curve"].items()}
        ks = sorted(hc.keys())
        vs = [hc[kk] for kk in ks]
        for j, k in enumerate(keys):
            mat[i, j] = hc[k] if k in hc else float(np.interp(k, ks, vs))
    mu = np.mean(mat, axis=0)
    sd = np.std(mat, axis=0, ddof=1 if len(runs) > 1 else 0)
    return np.asarray(keys, dtype=np.float64), mu, sd


def plot_fig2_continual_resilience(exp1: dict, summary: dict) -> None:
    """Fig. 2 (Single-Column 1:1 IEEE, 3.45 x 2.16 in): FULL 6-Phase Trajectory + Re-entry Zoom."""
    eps = int(exp1["eps_per_phase"])  # 80
    n_tot = 6 * eps                   # 480 (Ph1:T_A, Ph2:T_D, Ph3:T_C, Ph4:T_B, Ph5:T_A, Ph6:T_D)
    fig, ax = plt.subplots(figsize=(3.45, 2.16))
    fig.subplots_adjust(left=0.13, right=0.985, top=0.80, bottom=0.175)

    phase_regs = ["T_A", "T_D", "T_C", "T_B", "T_A", "T_D"]
    phase_bg = ["#EFF6FF", "#FEE2E2", "#ECFDF5", "#FEF3C7", "#EFF6FF", "#FEE2E2"]
    phase_lbls = [r"$\mathcal{T}_A$", r"$\mathcal{T}_D$", r"$\mathcal{T}_C$", r"$\mathcal{T}_B$", r"$\mathcal{T}_A$", r"$\mathcal{T}_D$"]
    phase_cols = ["#1E3A8A", "#991B1B", "#065F46", "#92400E", "#1E3A8A", "#991B1B"]

    for p_idx in range(6):
        lo, hi = p_idx * eps, (p_idx + 1) * eps
        ax.axvspan(max(1, lo), hi, color=phase_bg[p_idx], alpha=0.48, zorder=0)
        if p_idx > 0:
            ax.axvline(lo, color="#6B7280", ls="--", lw=0.80, zorder=2)

    so = summary["exp1"]["specialist_oracle"]
    jt = summary["exp1"]["multitask_joint"]
    for p_idx, reg in enumerate(phase_regs):
        lo, hi = max(1, p_idx * eps), (p_idx + 1) * eps
        ax.plot([lo, hi], [so[reg]["rate"]["mean"], so[reg]["rate"]["mean"]],
                color="#111827", ls=":", lw=1.25, label=("Specialist" if p_idx == 0 else None), zorder=6)
        ax.plot([lo, hi], [jt[reg]["rate"]["mean"], jt[reg]["rate"]["mean"]],
                color="#059669", ls="-.", lw=1.10, label=("Joint Train" if p_idx == 0 else None), zorder=5)

    curve_specs = [
        ("continual_mappo", "Continual", "#1D4ED8", "-", "o", 1.55, 5),
        ("online_ewc",      "Online EWC", "#7C3AED", (0, (4, 1.5)), "d", 1.15, 4),
        ("standard_mappo",  "Std. MAPPO", "#DC2626", "--", "s", 1.35, 4),
        ("mappo_reset",     "MAPPO+Reset", "#D97706", (0, (2.5, 1, 1, 1)), "^", 1.15, 3),
    ]
    for tag, label, col, ls, mk, lw, zo in curve_specs:
        xs, mu, sd = _extract_heldout_grid(exp1["runs"][tag])
        for p_idx in range(6):
            lo = 1 if p_idx == 0 else p_idx * eps + 1
            hi = (p_idx + 1) * eps
            mask = (xs >= lo) & (xs <= hi)
            if not np.any(mask):
                continue
            ax.plot(
                xs[mask], mu[mask], color=col, ls=ls, lw=lw, marker=mk,
                markevery=max(1, int(np.sum(mask)) // 3), markersize=2.7,
                label=(label if p_idx == 0 else None), zorder=zo,
            )
            if tag in ("continual_mappo", "standard_mappo"):
                ax.fill_between(xs[mask], mu[mask] - sd[mask], mu[mask] + sd[mask],
                                color=col, alpha=0.14, lw=0, zorder=zo - 1)

    y_hi = max(2.25, so["T_A"]["rate"]["mean"] + 0.40)
    ax.set_xlim(1, n_tot)
    ax.set_xticks([1, 80, 160, 240, 320, 400, 480])
    ax.set_ylim(0.0, y_hi)
    for p_idx in range(6):
        cx = (p_idx + 0.5) * eps
        ax.text(cx, y_hi - 0.04, phase_lbls[p_idx], ha="center", va="top", fontsize=7.6,
                color=phase_cols[p_idx], fontweight="bold")

    # Clean, spacious Phase-5 T_A Re-entry Zoom inset strictly below T_D curve with zero overlap
    axins = ax.inset_axes([0.075, 0.095, 0.375, 0.305], facecolor=(1.0, 1.0, 1.0, 0.88))
    for tag, _, col, ls, mk, lw, _ in curve_specs:
        rcs = [r["reentry_curve_TA"][:26] for r in exp1["runs"][tag] if r.get("reentry_curve_TA")]
        if rcs:
            arr = np.asarray(rcs, dtype=np.float64)
            z_x = np.arange(arr.shape[1])
            z_mu = np.mean(arr, axis=0)
            axins.plot(z_x, z_mu, color=col, ls=ls, lw=lw * 0.90, marker=mk, markevery=5, markersize=2.4)
    axins.axhline(so["T_A"]["rate"]["mean"], color="#111827", ls=":", lw=0.9)
    axins.set_xlim(0, 25)
    axins.set_ylim(1.38, so["T_A"]["rate"]["mean"] + 0.07)
    axins.set_xticks([0, 10, 20])
    axins.set_yticks([1.45, 1.65])
    axins.tick_params(labelsize=6.8, pad=1.0, length=2.2)
    axins.text(
        0.96, 0.05, r"Ph. 5 $\mathcal{T}_A$", transform=axins.transAxes,
        ha="right", va="bottom", fontsize=6.8, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.72),
    )
    axins.grid(True, alpha=0.22)

    n_seeds = so["T_A"]["rate"]["n"]
    ax.set_xlabel(rf"Episode (6 Phases, $N{{=}}64$ Coupled, {n_seeds} Seeds)", labelpad=1.5)
    ax.set_ylabel("Sum-Rate (Gbps)", labelpad=1.5)
    leg = ax.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.035), ncol=3,
        handlelength=1.15, columnspacing=0.50, handletextpad=0.25,
        fontsize=6.85, borderpad=0.22, labelspacing=0.18, **LEG_KW,
    )
    _style_legend(leg)

    fig.savefig(FIG_DIR / "fig2_continual_resilience.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(FIG_DIR / "fig2_continual_resilience.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close("all")
    gc.collect()


def plot_fig3_power_scaling(summary: dict) -> None:
    """Fig. 3 (Double-Column 1:1 IEEE, 7.10 x 1.88 in): (a) Gross Sum-Rate & (b) Mode-Switched TS-17/33 Net Rate."""
    e2 = summary["exp2"]
    pmax = [int(p) for p in e2["pmax_dbm"]]
    p_keys = [str(p) for p in pmax]
    pdef = str(int(round(e2["pmax_default_dbm"])))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.10, 1.88), sharex=True)

    gross_specs = [
        ("ao", "T_B_ao_star_128", "400-Slot AO (STAR-128)", "#111827", ":", "s", 1.30),
        ("rl", "T_B_star_128",    "STAR-128 (MAPPO)", "#1D4ED8", "-", "o", 1.60),
        ("ao", "T_B_ao_star_64",  "400-Slot AO (STAR-64)", "#4B5563", ":", "d", 1.25),
        ("rl", "T_B_star_64",     "STAR-64 (MAPPO)", "#059669", "-", "^", 1.55),
        ("rl", "T_B_conv_64",     r"$180^\circ$ RIS (64)", "#D97706", "--", "v", 1.45),
        ("rl", "T_B_star_32",     "STAR-32 (MAPPO)", "#7C3AED", "-.", "p", 1.40),
        ("rl", "T_B_no_ris",      "No-RIS (Direct)", "#DC2626", "--", "x", 1.35),
    ]
    g_top = 0.0
    for kind, tag, lbl, col, ls, mk, lw in gross_specs:
        if kind == "ao" and tag in e2["ao"]:
            ys = [e2["ao"][tag][k]["mean"] for k in p_keys]
            g_top = max(g_top, max(ys))
            ax1.plot(pmax, ys, color=col, ls=ls, marker=mk, lw=lw, markersize=3.6, label=lbl)
        elif kind == "rl" and tag in e2["rl"]:
            ys = [e2["rl"][tag][k]["gross"]["mean"] for k in p_keys]
            sds = [e2["rl"][tag][k]["gross"]["std"] for k in p_keys]
            g_top = max(g_top, max(y + s for y, s in zip(ys, sds)))
            ax1.errorbar(pmax, ys, yerr=sds, color=col, ls=ls, marker=mk, lw=lw, markersize=3.6, capsize=1.9, label=lbl)

    ax1.set_title(r"(a) Gross Sum-Rate vs. $P_{\max}$ ($\mathcal{T}_B$, 10 cm Concrete)", pad=4.0)
    ax1.set_xlabel(r"BS Transmit Power $P_{\max}$ (dBm)", labelpad=1.5)
    ax1.set_ylabel("Gross (Gbps)", labelpad=2.0)
    ax1.set_xticks(pmax)
    ax1.set_ylim(-0.10, max(5.15, g_top * 1.46))
    leg1 = ax1.legend(
        loc="upper left", ncol=2, fontsize=6.9, handlelength=1.20,
        columnspacing=0.60, handletextpad=0.30, labelspacing=0.18, borderpad=0.22, **LEG_KW,
    )
    _style_legend(leg1)

    # Panel (b): Mode-Switched TS-Pilot (17-pilot & 33-pilot) + Bessel aging
    net_specs = [
        ("T_B_star_128", "ts_17_bessel_net",        "STAR-128 (TS 17)", "#1D4ED8", "-", "o", 1.60),
        ("T_B_star_64",  "ts_17_bessel_net",        "STAR-64 (TS 17)",  "#059669", "-", "^", 1.55),
        ("T_B_star_64",  "ts_33_bessel_net",        "STAR-64 (TS 33)",  "#0891B2", "-.", "d", 1.40),
        ("T_B_conv_64",  "conv_fair_17_bessel_net", r"$180^\circ$ RIS (17)", "#D97706", "--", "v", 1.40),
        ("T_B_conv_64",  "conv_full_33_bessel_net", r"$180^\circ$ RIS (33)", "#92400E", ":", "s", 1.45),
        ("T_B_no_ris",   "no_ris_bessel_net",       "No-RIS (1-pilot)",       "#DC2626", "--", "x", 1.35),
    ]
    y_top = 0.0
    for tag, field, lbl, col, ls, mk, lw in net_specs:
        if tag in e2["rl"] and "net_srs" in e2["rl"][tag][p_keys[0]] and field in e2["rl"][tag][p_keys[0]]["net_srs"]:
            ys = [e2["rl"][tag][k]["net_srs"][field]["mean"] for k in p_keys]
            sds = [e2["rl"][tag][k]["net_srs"][field]["std"] for k in p_keys]
            y_top = max(y_top, max(y + s for y, s in zip(ys, sds)))
            ax2.errorbar(pmax, ys, yerr=sds, color=col, ls=ls, marker=mk, lw=lw, markersize=3.6, capsize=1.9, label=lbl)

    y2_lim = max(2.15, y_top * 1.72)
    wf_tc = e2["waterfall_default_pmax"].get("T_C", {})
    if "star_64_ts_17" in wf_tc and "conv_64_conv_fair_17" in wf_tc and "conv_64_conv_full_33" in wf_tc:
        v_s = wf_tc["star_64_ts_17"]["net_bessel_gbps"]
        v_c17 = wf_tc["conv_64_conv_fair_17"]["net_bessel_gbps"]
        v_c33 = wf_tc["conv_64_conv_full_33"]["net_bessel_gbps"]
        g17 = (v_s - v_c17) / max(v_c17, 1e-6) * 100.0
        g33 = (v_s - v_c33) / max(v_c33, 1e-6) * 100.0
        ax2.text(
            38.3, y2_lim * 0.96,
            rf"$\mathcal{{T}}_C$ ({pdef} dBm): STAR {v_s:.3f}" + "\n"
            + rf"vs $180^\circ$ RIS (17): {v_c17:.3f} (+{g17:.1f}%)" + "\n"
            + rf"vs $180^\circ$ RIS (33): {v_c33:.3f} (+{g33:.1f}%)",
            ha="right", va="top", fontsize=6.8, color="#1F2937",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="0.75", lw=0.55, alpha=0.55),
            zorder=8,
        )

    ax2.set_title(r"(b) Net Rate (Mode-Switched UL SRS $23$ dBm + Bessel)", pad=4.0)
    ax2.set_xlabel(r"BS Transmit Power $P_{\max}$ (dBm)", labelpad=1.5)
    ax2.set_ylabel("Net (Gbps)", labelpad=2.0)
    ax2.set_xticks(pmax)
    ax2.set_ylim(-0.05, y2_lim)
    leg2 = ax2.legend(
        loc="upper left", ncol=1, fontsize=6.9, handlelength=1.20,
        handletextpad=0.30, labelspacing=0.18, borderpad=0.22, **LEG_KW,
    )
    _style_legend(leg2)

    fig.tight_layout(pad=0.30, w_pad=1.6)
    fig.savefig(FIG_DIR / "fig3_power_scaling.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(FIG_DIR / "fig3_power_scaling.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close("all")
    gc.collect()


def plot_fig4_cdf_tradeoff(exp1: dict, summary: dict) -> None:
    """Fig. 4 (Double-Column 1:1 IEEE, 7.10 x 1.88 in): (a) Phase-5 SINR CDF & (b) Stability-Plasticity."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.10, 1.88))

    cdf_specs = [
        ("star_N128",       "Prop. MAPPO (STAR-128)", "#059669", "-.", 1.55),
        ("continual_mappo", "Prop. MAPPO (STAR-64)", "#1D4ED8", "-", 1.65),
        ("standard_mappo",  "Std. MAPPO (STAR-64)", "#DC2626", "--", 1.50),
        ("conv180_N64",     r"$180^\circ$ RIS (64)", "#D97706", ":", 1.55),
        ("no_ris",          "No-RIS (Direct Only)", "#6B7280", (0, (3, 1, 1, 1)), 1.35),
    ]
    for tag, lbl, col, ls, lw in cdf_specs:
        if tag not in exp1["runs"]:
            continue
        all_sinrs = []
        for r in exp1["runs"][tag]:
            all_sinrs.extend(r.get("sinr_samples_db", []))
        if not all_sinrs:
            continue
        arr = np.sort(np.asarray(all_sinrs, dtype=np.float64))
        cdf = np.linspace(0.0, 1.0, len(arr))
        idx = np.linspace(0, len(arr) - 1, 400, dtype=int)
        ax1.plot(arr[idx], cdf[idx], color=col, ls=ls, lw=lw, label=lbl)

    ax1.axvline(-3.83, color="#059669", ls=":", lw=1.25)
    ax1.text(
        -3.2, 0.85, r"$\Gamma_{\min}{=}-3.83$ dB", fontsize=6.9, color="#047857", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.65),
    )
    ax1.axvline(10.0, color="#374151", ls=":", lw=1.0, alpha=0.8)
    ax1.text(
        9.3, 0.27, "10 dB", fontsize=7.0, color="#374151", fontweight="bold", ha="right", va="center",
        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.70),
    )

    ax1.set_xlim(-12, 30)
    ax1.set_ylim(0.0, 1.03)
    ax1.set_xlabel("Bottleneck SINR (dB)", labelpad=1.5)
    ax1.set_ylabel("Empirical CDF", labelpad=2.0)
    ax1.set_title(r"(a) Phase-5 Bottleneck SINR CDF ($\mathcal{T}_A$)", pad=4.0)
    leg1 = ax1.legend(
        loc="lower right", fontsize=6.9, handlelength=1.25,
        handletextpad=0.30, labelspacing=0.18, borderpad=0.22, **LEG_KW,
    )
    _style_legend(leg1)

    # Panel (b): Clean 5-curve Multi-Phase Zero-Shot Stability-Plasticity with open whitespace above & below
    e4 = summary["exp4"]
    lams = [int(x) for x in e4["lambda_ewc_sweep"]]
    x_pos = np.arange(len(lams), dtype=np.float64)
    x_labels = [str(l) if l < 1000 else f"{l//1000}k" if l % 1000 == 0 else f"{l/1000:.1f}k" for l in lams]

    def _ext(sn, field):
        mus = [e4["results"][sn][str(l)][field]["mean"] for l in lams]
        sds = [e4["results"][sn][str(l)][field]["std"] for l in lams]
        return np.asarray(mus), np.asarray(sds)

    zs3_mu, zs3_sd = _ext("3phase", "zeroshot_final_T_A")
    zs6m_mu, zs6m_sd = _ext("6phase_multi", "zeroshot_final_T_A")
    zs6o_mu, zs6o_sd = _ext("6phase_online", "zeroshot_final_T_A")
    tb6m_mu, tb6m_sd = _ext("6phase_multi", "end_T_B")
    tb6o_mu, tb6o_sd = _ext("6phase_online", "end_T_B")

    max_err_top = float(max(
        np.max(zs3_mu + zs3_sd), np.max(zs6m_mu + zs6m_sd),
        np.max(zs6o_mu + zs6o_sd), np.max(tb6m_mu + tb6m_sd),
    ))
    y_upper = max(1.96, max_err_top + 0.24)
    y_lower = 0.92

    sel_lam = int(round(summary.get("exp0_validation", {}).get("selected", {}).get("actor_only_ewc", {}).get("lambda_actor", 1500)))
    if sel_lam in lams:
        idx_sel = lams.index(sel_lam)
        if sel_lam >= 1000 and sel_lam % 1000 == 0:
            lam_lbl = f"{sel_lam // 1000}\\mathrm{{k}}"
        elif sel_lam >= 1000:
            lam_lbl = f"{sel_lam / 1000:.1f}\\mathrm{{k}}"
        else:
            lam_lbl = str(sel_lam)
        ax2.axvspan(idx_sel - 0.30, idx_sel + 0.30, color="#DBEAFE", alpha=0.52, zorder=0)
        ax2.text(
            idx_sel, y_upper - 0.03, rf"Val. $\lambda{{=}}{lam_lbl}$", ha="center", va="top",
            fontsize=6.9, color="#1E3A8A", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.68),
        )

    ax2.errorbar(x_pos - 0.08, zs3_mu,  yerr=zs3_sd,  color="#059669", ls="-.", marker="^", capsize=1.8, lw=1.40, label=r"3-Ph. ZS $\mathcal{T}_A$")
    ax2.errorbar(x_pos - 0.02, zs6m_mu, yerr=zs6m_sd, color="#1D4ED8", ls="-",  marker="o", capsize=1.8, lw=1.60, label=r"6-Ph. Multi ZS $\mathcal{T}_A$")
    ax2.errorbar(x_pos + 0.03, zs6o_mu, yerr=zs6o_sd, color="#7C3AED", ls="--", marker="d", capsize=1.8, lw=1.30, label=r"6-Ph. Online ZS $\mathcal{T}_A$")
    ax2.errorbar(x_pos + 0.07, tb6m_mu, yerr=tb6m_sd, color="#DC2626", ls="-",  marker="s", capsize=1.8, lw=1.40, label=r"6-Ph. Multi $\mathcal{T}_B$")
    ax2.errorbar(x_pos + 0.11, tb6o_mu, yerr=tb6o_sd, color="#D97706", ls=":",  marker="x", capsize=1.8, lw=1.35, label=r"6-Ph. Online $\mathcal{T}_B$")

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(x_labels)
    ax2.set_ylim(y_lower, y_upper)
    ax2.set_xlabel(r"Actor EWC Weight $\lambda_{\mathrm{EWC}}$ ($\lambda_\psi{=}0$, log-spaced)", labelpad=1.5)
    ax2.set_ylabel("Sum-Rate (Gbps)", labelpad=2.0)
    ax2.set_title(r"(b) Multi-Phase Stability–Plasticity ($\pm 1\;\mathrm{SD}$)", pad=4.0)
    leg2 = ax2.legend(
        loc="lower right", ncol=2, fontsize=6.8, columnspacing=0.55,
        handlelength=1.15, handletextpad=0.28, labelspacing=0.18, borderpad=0.20, **LEG_KW,
    )
    _style_legend(leg2)

    fig.tight_layout(pad=0.30, w_pad=1.6)
    fig.savefig(FIG_DIR / "fig4_cdf_tradeoff.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(FIG_DIR / "fig4_cdf_tradeoff.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close("all")
    gc.collect()


def main():
    with open(ROOT / "configs" / "default.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    exp1 = json.loads((RESULTS_DIR / "exp1_continual_3phase.json").read_text(encoding="utf-8"))
    summary = json.loads((RESULTS_DIR / "experiment_summary.json").read_text(encoding="utf-8"))

    plot_fig1_system_model(cfg)
    plt.close("all")
    gc.collect()
    plot_fig2_continual_resilience(exp1, summary)
    plot_fig3_power_scaling(summary)
    plot_fig4_cdf_tradeoff(exp1, summary)
    print("Generated all 4 polished v5 IEEE WCL vector PDF + 300-DPI PNG figures in figures/")
    try:
        from scripts.drive_sync import sync_milestone
        sync_milestone("m3_figures")
    except Exception:
        pass


if __name__ == "__main__":
    main()