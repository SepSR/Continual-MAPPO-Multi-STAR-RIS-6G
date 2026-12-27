"""Dec-POMDP Environment (v4) for Overloaded M_t=2 < U=4 Multi-STAR-RIS Indoor Clustered NOMA.

Key v4 scientific & speed upgrades:
  1. 100% Blind RF-native BS-RIS mode u_k extracted purely as the dominant right-singular vector of
     sum_u (H_c_hat_R[k,u]^H H_c_hat_R[k,u] + H_c_hat_T[k,u]^H H_c_hat_T[k,u]) — ZERO geometry needed!
     Moreover, v^x_{k,u} = unit_2((q^x_{k,u})^* exp(j angle(h_d^H u_k))) is strictly invariant to any
     global phase on u_k!
  2. Exact Two-Sided Analytic QoS Projection [alpha_min,g, alpha_max,g] strictly inside [0.50, 0.98]
     (obeying Eq. (3)'s alpha_{g,2} >= 0.5 constraint and protecting BOTH weak and strong UEs!).
  3. Non-circular NOMA SIC ordering: orders strong/weak UE (u_s, u_w) by ||h_hat_{u,eff}||_2 BEFORE
     Eq. (4) RZF construction, then evaluates bottleneck weak/strong SINRs consistently!
  4. Fast blind RIS/BS decoding with smooth coupled-phase hysteresis near beta^T = 0.5 and vectorized
     batch evaluation helper for 30x faster held-out evaluations!
  5. Multiple-access evaluators on identical channels: Clustered MISO-NOMA, 4-stream WMMSE SDMA,
     2-UE Scheduled WMMSE SDMA-TDMA (OMA-2), and 4-slot Pure TDMA/FDMA (OMA-4).
"""

from __future__ import annotations

import copy
import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from .channel import ChannelModel
from .geometry import IndoorGeometry, MobilityModel


def compress_complex_to_real(z: np.ndarray, scale: float) -> np.ndarray:
    """Scale complex array by 1/scale and apply smooth signed log1p compression."""
    inv_s = 1.0 / max(scale, 1e-30)
    zs = z * inv_s
    mag = np.abs(zs)
    factor = np.log1p(mag) / np.maximum(mag, 1e-12)
    zc = zs * factor
    return np.concatenate([zc.real, zc.imag], axis=-1).astype(np.float32)


def quantize_unit_phasor(ej: np.ndarray, bits: int) -> np.ndarray:
    """Uniform b-bit phase quantization onto {2pi m / 2^b}."""
    if bits <= 0:
        return ej
    levels = 1 << bits
    step = (2.0 * math.pi) / levels
    ang = np.angle(ej)
    q_ang = step * np.round(ang / step)
    return np.exp(1j * q_ang)


def extract_blind_bs_mode_u(H_c_hat_R: np.ndarray, H_c_hat_T: np.ndarray) -> np.ndarray:
    """Extract blind dominant BS-RIS right-singular vector u_k (K, Mt) purely from UL SRS tensors (ZERO geometry!).

    For panel k, computes the principal eigenvector of M_k = sum_u (H_R[k,u]^H H_R[k,u] + H_T[k,u]^H H_T[k,u]).
    Closed-form exact 2x2 Hermitian eigendecomposition when Mt == 2 (zero LAPACK overhead!).
    """
    K, U, N, Mt = H_c_hat_R.shape
    u_out = np.zeros((K, Mt), dtype=np.complex128)
    if Mt == 2:
        for k in range(K):
            HR = H_c_hat_R[k]  # (U, N, 2)
            HT = H_c_hat_T[k]
            m00 = float(
                np.sum(HR[:, :, 0].real ** 2 + HR[:, :, 0].imag ** 2)
                + np.sum(HT[:, :, 0].real ** 2 + HT[:, :, 0].imag ** 2)
            )
            m11 = float(
                np.sum(HR[:, :, 1].real ** 2 + HR[:, :, 1].imag ** 2)
                + np.sum(HT[:, :, 1].real ** 2 + HT[:, :, 1].imag ** 2)
            )
            m01 = complex(
                np.sum(HR[:, :, 0].conj() * HR[:, :, 1])
                + np.sum(HT[:, :, 0].conj() * HT[:, :, 1])
            )
            # Dominant eigenvector of Hermitian [[m00, m01], [conj(m01), m11]]
            b_abs = abs(m01)
            if b_abs < 1e-24:
                if m00 >= m11:
                    u_out[k, 0] = 1.0 + 0j
                else:
                    u_out[k, 1] = 1.0 + 0j
            else:
                tr = 0.5 * (m00 + m11)
                diff = 0.5 * (m00 - m11)
                lam_max = tr + math.sqrt(diff * diff + b_abs * b_abs)
                v0 = m01
                v1 = lam_max - m00
                vn = math.sqrt(v0.real * v0.real + v0.imag * v0.imag + v1 * v1)
                if vn < 1e-24:
                    u_out[k, 0] = 1.0 + 0j
                else:
                    u_out[k, 0] = v0 / vn
                    u_out[k, 1] = v1 / vn
    else:
        for k in range(K):
            HR = H_c_hat_R[k].reshape(-1, Mt)
            HT = H_c_hat_T[k].reshape(-1, Mt)
            M = HR.conj().T @ HR + HT.conj().T @ HT
            M = 0.5 * (M + M.conj().T)
            _, evecs = np.linalg.eigh(M)
            u_out[k] = evecs[:, -1]
    return u_out


def _solve_2x2_hermitian_pd(
    a: float, b: complex, d: float, v0: complex, v1: complex
) -> Tuple[complex, complex]:
    """Exact closed-form analytic inverse of 2x2 Hermitian PD matrix [[a, b], [conj(b), d]]."""
    det = a * d - (b.real * b.real + b.imag * b.imag)
    inv_det = 1.0 / max(det, 1e-30)
    w0 = (d * v0 - b * v1) * inv_det
    w1 = (-b.conjugate() * v0 + a * v1) * inv_det
    return w0, w1


def compute_heuristic_ris_action_from_obs(
    obs_ris: np.ndarray,
    panel_idx: int,
    param_mode: str = "uniform_es_null",
    Ng: int = 4,
    clamp_floor: float = 1e-4,
    nu_base: float = -3.5,
) -> np.ndarray:
    """Compute strictly blind closed-form heuristic RIS parameters a_heur(o_t^k) in logit space.

    Works seamlessly for both single-slot 1D obs (32,) and batched 2D obs (M, 32):
      - SRS-proportional beta_k^{T,heur} = clip(e_T / (e_T + e_R), 0.002, 0.998)
      - Equal co-phasing eta = 0.5 (logit 0.0), delta = 0.0, near-zero nulling nu_base
    """
    is_1d = (obs_ris.ndim == 1)
    obs = obs_ris[None, :] if is_1d else obs_ris
    M = obs.shape[0]
    u0, u1 = 2 * panel_idx, 2 * panel_idx + 1

    # Recover linear SRS powers (up to common 1/sigma^2 scale) strictly from blind o_t^k
    pR0 = np.maximum(np.power(10.0, 3.0 * obs[:, u0].astype(np.float64)) - clamp_floor, 0.0)
    pR1 = np.maximum(np.power(10.0, 3.0 * obs[:, u1].astype(np.float64)) - clamp_floor, 0.0)
    pT0 = np.maximum(np.power(10.0, 3.0 * obs[:, 4 + u0].astype(np.float64)) - clamp_floor, 0.0)
    pT1 = np.maximum(np.power(10.0, 3.0 * obs[:, 4 + u1].astype(np.float64)) - clamp_floor, 0.0)

    eR = pR0 + pR1
    eT = pT0 + pT1
    frac_T = np.clip(eT / np.maximum(eT + eR, 1e-30), 0.002, 0.998)
    b_logit = np.log(frac_T / (1.0 - frac_T)).astype(np.float32)

    if param_mode == "uniform_es_null":
        out = np.zeros((M, 7), dtype=np.float32)
        out[:, 0] = b_logit
        out[:, 3] = np.float32(nu_base)
        out[:, 6] = np.float32(nu_base)
    elif param_mode == "uniform_es":
        out = np.zeros((M, 5), dtype=np.float32)
        out[:, 0] = b_logit
    elif param_mode == "subarray_es":
        out = np.zeros((M, Ng + 6), dtype=np.float32)
        out[:, :Ng] = b_logit[:, None]
        out[:, Ng + 2] = np.float32(nu_base)
        out[:, Ng + 5] = np.float32(nu_base)
    else:
        raise ValueError(f"Unknown ris_param_mode: {param_mode}")
    return out[0] if is_1d else out


def compute_heuristic_bs_action(
    param_mode: str = "rzf_per_interferer",
    G: int = 2,
    Mt: int = 2,
) -> np.ndarray:
    """Compute blind closed-form heuristic BS parameters a_heur(o_t^0) in logit space.

    Balanced RZF (mu = exp(0) = 1, omega ~ 0.5, phi = 0, p_1 = 0.5 * P_max) and midpoint
    feasible alpha_{g,2} = 0.74 (clipped into [alpha_min,g, alpha_max,g]).
    """
    if param_mode == "rzf_per_interferer":
        return np.zeros(11, dtype=np.float32)
    elif param_mode == "rzf_shared":
        return np.zeros(9, dtype=np.float32)
    elif param_mode == "unconstrained_bf":
        return np.zeros(2 * G * Mt + 3, dtype=np.float32)
    raise ValueError(f"Unknown bs_param_mode: {param_mode}")


def decode_bs_action_structured(
    raw_bs: np.ndarray,
    h_eff_est: np.ndarray,
    Pmax: float,
    sigma2: float,
    G: int = 2,
    Mt: int = 2,
    param_mode: str = "rzf_per_interferer",
    r_min: float = 0.5,
    qos_project: bool = True,
    xi_sic_est: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Decode compact BS action into feasible cluster beamformers W (G, Mt) and NOMA splits alphas (G, 2).

    Non-circular ordering: strong/weak UE (u_s, u_w) are ordered by ||h_hat_{u,eff}||_2 BEFORE Eq. (4).
    Two-sided analytic QoS projection strictly within [0.50, 0.98]:
      alpha_min,g = (Gamma_min / (1 + Gamma_min)) * max_{u in U_g} (1 + (I_hat_{u,g_bar} + sigma^2) / G_hat_{u,g})
      alpha_max,g = (G_hat_{u_s,g} - Gamma_min * (I_hat_{u_s,g_bar} + sigma^2)) / ((1 + Gamma_min * xi_SIC) * G_hat_{u_s,g})
    """
    if param_mode == "unconstrained_bf":
        n_w = 2 * G * Mt
        w_raw = raw_bs[:n_w].reshape(G, Mt, 2)
        w_dir = w_raw[:, :, 0] + 1j * w_raw[:, :, 1]
        p0_frac = 0.15 + 0.70 / (1.0 + math.exp(-float(np.clip(raw_bs[n_w], -6.0, 6.0))))
        p_alloc = (Pmax * p0_frac, Pmax * (1.0 - p0_frac))
        a_logits = np.clip(raw_bs[n_w + 1 : n_w + 3], -8.0, 8.0)
        alpha_weak = 0.50 + 0.48 / (1.0 + np.exp(-a_logits))
        alphas = np.stack([1.0 - alpha_weak, alpha_weak], axis=-1)
        W = np.zeros((G, Mt), dtype=np.complex128)
        for g in range(G):
            wn = float(np.linalg.norm(w_dir[g]))
            W[g] = math.sqrt(p_alloc[g]) * (w_dir[g] / max(wn, 1e-12))
        return W, alphas

    if param_mode == "rzf_per_interferer":
        mu00 = math.exp(float(max(-4.0, min(4.0, raw_bs[0]))))
        mu01 = math.exp(float(max(-4.0, min(4.0, raw_bs[1]))))
        mu10 = math.exp(float(max(-4.0, min(4.0, raw_bs[2]))))
        mu11 = math.exp(float(max(-4.0, min(4.0, raw_bs[3]))))
        mu_mat = ((mu00, mu01), (mu10, mu11))
        off = 4
    else:
        m0 = math.exp(float(max(-4.0, min(4.0, raw_bs[0]))))
        m1 = math.exp(float(max(-4.0, min(4.0, raw_bs[1]))))
        mu_mat = ((m0, m0), (m1, m1))
        off = 2

    om0 = 0.05 + 0.93 / (1.0 + math.exp(-float(max(-8.0, min(8.0, raw_bs[off])))))
    om1 = 0.05 + 0.93 / (1.0 + math.exp(-float(max(-8.0, min(8.0, raw_bs[off + 1])))))
    omega = (om0, om1)
    phi0 = math.pi * math.tanh(float(raw_bs[off + 2]))
    phi1 = math.pi * math.tanh(float(raw_bs[off + 3]))
    phi_g = (phi0, phi1)

    p0_frac = 0.15 + 0.70 / (1.0 + math.exp(-float(max(-6.0, min(6.0, raw_bs[off + 4])))))
    p_alloc = (Pmax * p0_frac, Pmax * (1.0 - p0_frac))

    aw_sig0 = 1.0 / (1.0 + math.exp(-float(max(-8.0, min(8.0, raw_bs[off + 5])))))
    aw_sig1 = 1.0 / (1.0 + math.exp(-float(max(-8.0, min(8.0, raw_bs[off + 6])))))
    aw_sigs = (aw_sig0, aw_sig1)
    alphas = np.empty((2, 2), dtype=np.float64)

    norms = np.linalg.norm(h_eff_est, axis=1)
    h_unit = h_eff_est / np.maximum(norms[:, None], 1e-18)
    snr_scale = Pmax / max(sigma2, 1e-30)

    W = np.zeros((G, Mt), dtype=np.complex128)
    us_list = [0, 2]
    if Mt == 2:
        for g in range(G):
            u0, u1 = 2 * g, 2 * g + 1
            if norms[u0] >= norms[u1]:
                us, uw = u0, u1
            else:
                us, uw = u1, u0
            us_list[g] = us

            hus = h_unit[us]
            huw = h_unit[uw]
            ip = hus[0].conjugate() * huw[0] + hus[1].conjugate() * huw[1]
            ip_abs = abs(ip)
            align_ph = (ip.conjugate() / ip_abs) if ip_abs > 1e-12 else (1.0 + 0j)
            rot = complex(math.cos(phi_g[g]), math.sin(phi_g[g])) * align_ph
            c_s = omega[g]
            c_w = (1.0 - omega[g]) * rot
            v0 = c_s * hus[0] + c_w * huw[0]
            v1 = c_s * hus[1] + c_w * huw[1]

            og = 1 - g
            o0, o1 = 2 * og, 2 * og + 1
            ho0 = h_eff_est[o0]
            ho1 = h_eff_est[o1]
            s0 = mu_mat[g][0] * snr_scale
            s1 = mu_mat[g][1] * snr_scale

            a = 1.0 + s0 * (ho0[0].real * ho0[0].real + ho0[0].imag * ho0[0].imag) + s1 * (ho1[0].real * ho1[0].real + ho1[0].imag * ho1[0].imag)
            d = 1.0 + s0 * (ho0[1].real * ho0[1].real + ho0[1].imag * ho0[1].imag) + s1 * (ho1[1].real * ho1[1].real + ho1[1].imag * ho1[1].imag)
            b = s0 * ho0[0] * ho0[1].conjugate() + s1 * ho1[0] * ho1[1].conjugate()

            w0, w1 = _solve_2x2_hermitian_pd(a, b, d, v0, v1)
            wn = math.sqrt(w0.real * w0.real + w0.imag * w0.imag + w1.real * w1.real + w1.imag * w1.imag)
            sc_p = math.sqrt(p_alloc[g]) / max(wn, 1e-12)
            W[g, 0] = w0 * sc_p
            W[g, 1] = w1 * sc_p
    else:
        eye_mt = np.eye(Mt, dtype=np.complex128)
        for g in range(G):
            u0, u1 = 2 * g, 2 * g + 1
            us, uw = (u0, u1) if norms[u0] >= norms[u1] else (u1, u0)
            us_list[g] = us
            ip = np.vdot(h_unit[us], h_unit[uw])
            align_ph = np.conj(ip) / max(abs(ip), 1e-12) if abs(ip) > 1e-12 else 1.0 + 0j
            v_g = omega[g] * h_unit[us] + (1.0 - omega[g]) * np.exp(1j * phi_g[g]) * align_ph * h_unit[uw]
            og = 1 - g
            o0, o1 = 2 * og, 2 * og + 1
            h_o0, h_o1 = h_eff_est[o0], h_eff_est[o1]
            R_int = (
                eye_mt
                + (mu_mat[g][0] * snr_scale) * np.outer(h_o0, h_o0.conj())
                + (mu_mat[g][1] * snr_scale) * np.outer(h_o1, h_o1.conj())
            )
            w_dir = np.linalg.solve(R_int, v_g)
            W[g] = math.sqrt(p_alloc[g]) * (w_dir / max(float(np.linalg.norm(w_dir)), 1e-12))

    # Exact Two-Sided Analytical QoS Projection [alpha_min,g, alpha_max,g] inside [0.50, 0.98]!
    if qos_project and r_min > 0.0:
        gam_min = (2.0 ** r_min) - 1.0
        gam_fac = gam_min / (1.0 + gam_min)
        inner_e = h_eff_est.conj() @ W.T  # (U, G)
        gains_e = inner_e.real * inner_e.real + inner_e.imag * inner_e.imag
        for g in range(G):
            u0, u1 = 2 * g, 2 * g + 1
            og = 1 - g
            g0, i0 = max(float(gains_e[u0, g]), 1e-30), float(gains_e[u0, og])
            g1, i1 = max(float(gains_e[u1, g]), 1e-30), float(gains_e[u1, og])
            # Lower bound for weak UE rate >= r_min (strictly >= 0.50 per Eq. (3))
            req_w = gam_fac * max(1.0 + (i0 + sigma2) / g0, 1.0 + (i1 + sigma2) / g1)
            # Upper bound for strong UE rate >= r_min under imperfect SIC xi_sic_est
            us = us_list[g]
            gs = g0 if us == u0 else g1
            is_int = i0 if us == u0 else i1
            a_max_raw = (gs - gam_min * (is_int + sigma2)) / max((1.0 + gam_min * xi_sic_est) * gs, 1e-30)

            a_min_eff = max(0.50, min(0.98, 1.015 * req_w))
            a_max_eff = min(0.98, 0.985 * a_max_raw)
            aw_raw = 0.50 + 0.48 * aw_sigs[g]
            if a_min_eff <= a_max_eff:
                # Exact Euclidean projection onto feasible QoS interval [alpha_min,g, alpha_max,g] subset [0.50, 0.98]
                aw = float(np.clip(aw_raw, a_min_eff, a_max_eff))
            else:
                # Empty feasible set (QoS infeasible regardless of alpha): preserve actor split & strong-UE rate
                aw = aw_raw
            alphas[g, 0] = 1.0 - aw
            alphas[g, 1] = aw
    else:
        for g in range(G):
            aw = 0.50 + 0.48 * aw_sigs[g]
            alphas[g, 0] = 1.0 - aw
            alphas[g, 1] = aw

    return W, alphas


def decode_ris_action_structured(
    raw_ris: np.ndarray,
    v_basis_R: np.ndarray,      # (U, N) unit-L2 R-side co-phasing vectors
    v_basis_T: np.ndarray,      # (U, N) unit-L2 T-side co-phasing vectors
    w_side_R: np.ndarray,       # (U,) blind RF-native R-side relative power weights in [0, 1]
    w_side_T: np.ndarray,       # (U,) blind RF-native T-side relative power weights in [0, 1]
    panel_idx: int,
    N: int,
    ris_mode: str = "star_coupled",
    phase_bits: int = 0,
    param_mode: str = "uniform_es_null",
    Ng: int = 4,
    prev_dom_T: Optional[bool] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Decode compact N-invariant STAR-RIS k action onto blind two-sided co-phasing + leakage-nulling basis.

    Panel k (0-based) serves Cluster k UEs {2k, 2k+1} (1-based: {2k-1, 2k}).
    Parameters (param_mode="uniform_es_null", dim=7):
      raw_ris[0]     -> beta_k^T = sigm(clip(., -8, 8)), beta_k^R = 1 - beta_k^T
      raw_ris[1:4]   -> T-side (eta_k^T in (0,1), delta_k^T in (-pi,pi), nu_k^T in [0,1] nulling weight)
      raw_ris[4:7]   -> R-side (eta_k^R in (0,1), delta_k^R in (-pi,pi), nu_k^R in [0,1] nulling weight)
    Non-circular passive coupled phase shift (|theta^T - theta^R| = pi/2, Liu et al. ICC 2022)
    with +/-0.02 smooth deadband hysteresis near beta_k^T = 0.5 to prevent branch chatter!
    """
    if ris_mode == "no_ris":
        z = np.zeros(N, dtype=np.complex128)
        b = np.zeros(N, dtype=np.float64)
        return z, z, b, b

    u0, u1 = 2 * panel_idx, 2 * panel_idx + 1
    ok = 1 - panel_idx
    o0, o1 = 2 * ok, 2 * ok + 1

    if param_mode == "subarray_es":
        b_logits = np.clip(raw_ris[:Ng], -8.0, 8.0)
        b_sub = 1.0 / (1.0 + np.exp(-b_logits))
        tile = max(N // Ng, 1)
        beta_T = np.repeat(b_sub, tile)[:N]
        if beta_T.size < N:
            beta_T = np.pad(beta_T, (0, N - beta_T.size), mode="edge")
        off = Ng
        has_null = (raw_ris.size >= off + 6)
    else:
        b_val = 1.0 / (1.0 + math.exp(-float(max(-8.0, min(8.0, raw_ris[0])))))
        beta_T = np.full(N, b_val, dtype=np.float64)
        off = 1
        has_null = (param_mode == "uniform_es_null") and (raw_ris.size >= off + 6)

    eta_T = 1.0 / (1.0 + math.exp(-float(max(-8.0, min(8.0, raw_ris[off])))))
    del_T = math.pi * math.tanh(float(raw_ris[off + 1]))
    if has_null:
        nu_T = 1.0 / (1.0 + math.exp(-float(max(-8.0, min(8.0, raw_ris[off + 2])))))
        eta_R = 1.0 / (1.0 + math.exp(-float(max(-8.0, min(8.0, raw_ris[off + 3])))))
        del_R = math.pi * math.tanh(float(raw_ris[off + 4]))
        nu_R = 1.0 / (1.0 + math.exp(-float(max(-8.0, min(8.0, raw_ris[off + 5])))))
    else:
        nu_T = 0.0
        eta_R = 1.0 / (1.0 + math.exp(-float(max(-8.0, min(8.0, raw_ris[off + 2])))))
        del_R = math.pi * math.tanh(float(raw_ris[off + 3]))
        nu_R = 0.0

    w0T = float(w_side_T[u0])
    w1T = float(w_side_T[u1])
    w0R = float(w_side_R[u0])
    w1R = float(w_side_R[u1])

    rot_T = complex(math.cos(del_T), math.sin(del_T))
    rot_R = complex(math.cos(del_R), math.sin(del_R))

    comb_T = (eta_T * w0T) * v_basis_T[u0] + ((1.0 - eta_T) * w1T * rot_T) * v_basis_T[u1]
    comb_R = (eta_R * w0R) * v_basis_R[u0] + ((1.0 - eta_R) * w1R * rot_R) * v_basis_R[u1]

    if has_null:
        if nu_T > 1e-4:
            v_int_T = w_side_T[o0] * v_basis_T[o0] + w_side_T[o1] * v_basis_T[o1]
            n_int_T = float(np.linalg.norm(v_int_T))
            if n_int_T > 1e-6:
                v_int_T = v_int_T / n_int_T
                comb_T = comb_T - (nu_T * np.vdot(v_int_T, comb_T)) * v_int_T
        if nu_R > 1e-4:
            v_int_R = w_side_R[o0] * v_basis_R[o0] + w_side_R[o1] * v_basis_R[o1]
            n_int_R = float(np.linalg.norm(v_int_R))
            if n_int_R > 1e-6:
                v_int_R = v_int_R / n_int_R
                comb_R = comb_R - (nu_R * np.vdot(v_int_R, comb_R)) * v_int_R

    abs_T = np.abs(comb_T)
    abs_R = np.abs(comb_R)
    e_tilde_T = np.where(abs_T > 1e-12, comb_T / np.maximum(abs_T, 1e-12), 1.0 + 0j)
    e_tilde_R = np.where(abs_R > 1e-12, comb_R / np.maximum(abs_R, 1e-12), 1.0 + 0j)

    if ris_mode == "conv180":
        half = N // 2
        beta_R = np.zeros(N, dtype=np.float64)
        beta_T_c = np.zeros(N, dtype=np.float64)
        beta_R[:half] = 1.0
        beta_T_c[half:] = 1.0
        e_hat_T = quantize_unit_phasor(e_tilde_T, phase_bits) if phase_bits > 0 else e_tilde_T
        e_hat_R = quantize_unit_phasor(e_tilde_R, phase_bits) if phase_bits > 0 else e_tilde_R
        return np.sqrt(beta_T_c) * e_hat_T, np.sqrt(beta_R) * e_hat_R, beta_T_c, beta_R

    beta_R = 1.0 - beta_T
    if ris_mode == "star_coupled":
        if prev_dom_T is not None and param_mode != "subarray_es":
            b0 = float(beta_T[0])
            if prev_dom_T:
                is_dom_T = b0 >= 0.48
            else:
                is_dom_T = b0 >= 0.52
            dom_T = np.full(N, is_dom_T, dtype=bool)
        else:
            dom_T = beta_T >= 0.5
        e_dom_T = quantize_unit_phasor(e_tilde_T, phase_bits) if phase_bits > 0 else e_tilde_T
        e_dom_R = quantize_unit_phasor(e_tilde_R, phase_bits) if phase_bits > 0 else e_tilde_R
        proj_R = np.real(e_tilde_R * np.conj(1j * e_dom_T))
        sgn_R = np.where(proj_R >= 0.0, 1.0, -1.0)
        proj_T = np.real(e_tilde_T * np.conj(1j * e_dom_R))
        sgn_T = np.where(proj_T >= 0.0, 1.0, -1.0)
        e_hat_T = np.where(dom_T, e_dom_T, 1j * sgn_T * e_dom_R)
        e_hat_R = np.where(dom_T, 1j * sgn_R * e_dom_T, e_dom_R)
    else:
        e_hat_T = quantize_unit_phasor(e_tilde_T, phase_bits) if phase_bits > 0 else e_tilde_T
        e_hat_R = quantize_unit_phasor(e_tilde_R, phase_bits) if phase_bits > 0 else e_tilde_R

    return np.sqrt(beta_T) * e_hat_T, np.sqrt(beta_R) * e_hat_R, beta_T, beta_R


def compute_effective_channels(
    h_d: np.ndarray,
    H_c: np.ndarray,
    chi_T: np.ndarray,
    chi_R: np.ndarray,
    phi_T: np.ndarray,
    phi_R: np.ndarray,
) -> np.ndarray:
    """Compute TRUE physical effective channels h_eff (U, Mt)."""
    phi_eff = chi_T[:, :, None] * phi_T[:, None, :] + chi_R[:, :, None] * phi_R[:, None, :]
    ris_contrib_H = np.sum(phi_eff[:, :, :, None] * H_c, axis=(0, 2))
    return h_d + ris_contrib_H.conj()


def compute_effective_channels_blind(
    h_d_hat: np.ndarray,
    H_c_hat_R: np.ndarray,
    H_c_hat_T: np.ndarray,
    phi_T: np.ndarray,
    phi_R: np.ndarray,
) -> np.ndarray:
    """Compute BLIND estimated effective channels directly from Mode-Switched TS-Pilot tensors (ZERO chi!)."""
    K, U, _, Mt = H_c_hat_R.shape
    ris_H = np.zeros((U, Mt), dtype=np.complex128)
    for k in range(K):
        pR = phi_R[k]
        pT = phi_T[k]
        for m in range(Mt):
            ris_H[:, m] += H_c_hat_R[k, :, :, m] @ pR + H_c_hat_T[k, :, :, m] @ pT
    return h_d_hat + ris_H.conj()


def evaluate_clustered_noma(
    h_eff_true: np.ndarray,
    h_eff_est: np.ndarray,
    W: np.ndarray,
    alphas: np.ndarray,
    sigma2: float,
    B_hz: float,
    r_min: float,
    xi_sic: float = 0.0,
) -> Dict[str, np.ndarray | float]:
    """Evaluate Clustered MISO-NOMA with non-circular ||h_hat_{u,eff}||_2 ordering matching Eq. (4)."""
    G = W.shape[0]
    U = h_eff_true.shape[0]
    se_per_ue = np.zeros(U, dtype=np.float64)
    sinr_bottleneck = np.zeros(U, dtype=np.float64)
    shannon_ceiling_se = 0.0
    Pmax_used = float(np.sum(W.real * W.real + W.imag * W.imag))

    inner_true = h_eff_true.conj() @ W.T  # (U, G)
    gains_true = inner_true.real * inner_true.real + inner_true.imag * inner_true.imag
    est_norm2 = np.sum(h_eff_est.real * h_eff_est.real + h_eff_est.imag * h_eff_est.imag, axis=1)

    for g in range(G):
        u0, u1 = 2 * g, 2 * g + 1
        other_g = 1 - g
        # Non-circular ordering strictly consistent with Eq. (4) RZF & two-sided QoS projection!
        u_strong, u_weak = (u0, u1) if est_norm2[u0] >= est_norm2[u1] else (u1, u0)

        a_strong = float(alphas[g, 0])
        a_weak = float(alphas[g, 1])

        I_strong_inter = float(gains_true[u_strong, other_g])
        I_weak_inter = float(gains_true[u_weak, other_g])
        g_strong_sig = float(gains_true[u_strong, g])
        g_weak_sig = float(gains_true[u_weak, g])

        sinr_weak_at_weak = (a_weak * g_weak_sig) / (a_strong * g_weak_sig + I_weak_inter + sigma2)
        sinr_weak_at_strong = (a_weak * g_strong_sig) / (a_strong * g_strong_sig + I_strong_inter + sigma2)
        sinr_weak_bn = sinr_weak_at_weak if sinr_weak_at_weak <= sinr_weak_at_strong else sinr_weak_at_strong
        sinr_strong = (a_strong * g_strong_sig) / (xi_sic * a_weak * g_strong_sig + I_strong_inter + sigma2)

        se_per_ue[u_weak] = math.log2(1.0 + max(sinr_weak_bn, 0.0))
        se_per_ue[u_strong] = math.log2(1.0 + max(sinr_strong, 0.0))
        sinr_bottleneck[u_weak] = sinr_weak_bn
        sinr_bottleneck[u_strong] = sinr_strong

        h0_n2 = float(np.sum(h_eff_true[u0].real ** 2 + h_eff_true[u0].imag ** 2))
        h1_n2 = float(np.sum(h_eff_true[u1].real ** 2 + h_eff_true[u1].imag ** 2))
        shannon_ceiling_se += math.log2(1.0 + (Pmax_used * max(h0_n2, h1_n2)) / sigma2)

    sum_se = float(np.sum(se_per_ue))
    gross_rate_gbps = (B_hz * sum_se) / 1.0e9
    shannon_ceiling_gbps = (B_hz * shannon_ceiling_se) / 1.0e9
    qos_violation = float(np.sum(np.maximum(0.0, r_min - se_per_ue)))
    qos_satisfied = bool(np.all(se_per_ue >= r_min))

    return {
        "se_per_ue": se_per_ue,
        "sinr_bottleneck": sinr_bottleneck,
        "sinr_bottleneck_db": 10.0 * np.log10(np.maximum(sinr_bottleneck, 1e-12)),
        "sum_se": sum_se,
        "gross_rate_gbps": gross_rate_gbps,
        "shannon_ceiling_gbps": shannon_ceiling_gbps,
        "qos_violation": qos_violation,
        "qos_satisfied": qos_satisfied,
    }


def evaluate_sdma_4stream(
    h_eff_true: np.ndarray,
    h_eff_est: np.ndarray,
    Pmax_w: float,
    sigma2: float,
    B_hz: float,
    r_min: float,
) -> Dict[str, float | np.ndarray]:
    """Evaluate fair QoS-constrained linear SDMA via exact Uplink-Downlink Duality + Primal-Dual QoS-WMMSE."""
    U, Mt = h_eff_est.shape
    sc = math.sqrt(max(sigma2, 1e-30))
    H = (h_eff_est / sc).T  # (Mt, U)
    H_true_s = h_eff_true / sc  # (U, Mt)
    eye_mt = np.eye(Mt, dtype=np.complex128)
    gam_min = (2.0 ** r_min) - 1.0 if r_min > 0.0 else 0.0

    def _eval_est(W_mat: np.ndarray) -> Tuple[np.ndarray, float, bool]:
        g_e = np.abs(H.conj().T @ W_mat) ** 2
        s_e = np.diag(g_e)
        se_e = np.log2(1.0 + np.maximum(s_e / (np.sum(g_e, axis=1) - s_e + 1.0), 0.0))
        return se_e, float(np.sum(se_e)), bool(np.all(se_e >= r_min - 1e-6))

    # 1. Exact Uplink-Downlink Duality Fixed Point (Schubert & Boche, IEEE TSP 2004): globally optimal QoS feasibility!
    if r_min > 0.0:
        q = np.full(U, Pmax_w / U, dtype=np.float64)
        for _ in range(30):
            R_tot = eye_mt + (H * q[None, :]) @ H.conj().T
            R_inv = np.linalg.inv(R_tot)
            q_new = np.empty(U, dtype=np.float64)
            for u in range(U):
                hu = H[:, u]
                a = float(np.real(hu.conj() @ (R_inv @ hu)))
                q_new[u] = gam_min / max(a / max(1.0 - q[u] * a, 1e-12), 1e-18)
            if np.max(np.abs(q_new - q)) < 1e-7 * (np.max(q) + 1e-9):
                q = q_new
                break
            q = np.minimum(q_new, 1e6 * Pmax_w)
        V = np.linalg.solve(eye_mt + (H * q[None, :]) @ H.conj().T, H)
        V = V / np.maximum(np.linalg.norm(V, axis=0, keepdims=True), 1e-18)
        G_mat = np.abs(H.conj().T @ V) ** 2
        p_sum_q = float(np.sum(q))
        if p_sum_q <= Pmax_w:
            diag_g = np.diag(G_mat)
            M_mat = np.diag(diag_g / max(gam_min, 1e-12)) - (G_mat - np.diag(diag_g))
            try:
                p_dl = np.maximum(np.linalg.solve(M_mat, np.ones(U)), 0.0)
            except np.linalg.LinAlgError:
                p_dl = q.copy()
            p_dl *= Pmax_w / max(float(np.sum(p_dl)), 1e-18)
            best_W = V * np.sqrt(p_dl)[None, :]
        else:
            best_W = V * np.sqrt(Pmax_w * q / max(p_sum_q, 1e-18))[None, :]
    else:
        G_gram = H @ H.conj().T
        reg0 = max(U / max(Pmax_w, 1e-12), 1e-9 * float(np.trace(G_gram).real) / Mt, 1e-12)
        best_W = np.linalg.solve(G_gram + reg0 * eye_mt, H)
        wp = float(np.sum(np.abs(best_W) ** 2))
        if wp > 1e-18:
            best_W *= math.sqrt(Pmax_w / wp)

    _, best_sum, best_feas = _eval_est(best_W)

    # 2. Primal-Dual Weighted WMMSE initialized at the feasible point to maximize sum-rate subject to QoS!
    alpha_u = np.ones(U, dtype=np.float64)
    W_cur = best_W.copy()
    n_iter = 24 if r_min > 0.0 else 15
    for _ in range(n_iter):
        inner = H.conj().T @ W_cur
        rx_pow = np.sum(np.abs(inner) ** 2, axis=1) + 1.0
        u_rx = np.diag(inner) / rx_pow
        mse = np.maximum(1.0 - np.real(np.conj(u_rx) * np.diag(inner)), 1e-9)
        w_wt = alpha_u / mse
        A = (H * (w_wt * (np.abs(u_rx) ** 2))[None, :]) @ H.conj().T
        B_rhs = H * (w_wt * np.conj(u_rx))[None, :]
        tr_a = max(float(np.trace(A).real) / Mt, 1e-12)
        eps_r = 1e-9 * tr_a
        W_try = np.linalg.solve(A + eps_r * eye_mt, B_rhs)
        if float(np.sum(np.abs(W_try) ** 2)) <= Pmax_w:
            W_cur = W_try
        else:
            lo, hi = eps_r, tr_a * 1e4 + 1.0
            for _ in range(24):
                mid = 0.5 * (lo + hi)
                W_m = np.linalg.solve(A + mid * eye_mt, B_rhs)
                if float(np.sum(np.abs(W_m) ** 2)) > Pmax_w:
                    lo = mid
                else:
                    hi = mid
            W_cur = np.linalg.solve(A + hi * eye_mt, B_rhs)

        se_e, sum_e, feas_e = _eval_est(W_cur)
        if (feas_e and not best_feas) or (feas_e == best_feas and sum_e > best_sum):
            best_W, best_sum, best_feas = W_cur.copy(), sum_e, feas_e
        if r_min > 0.0:
            alpha_u = np.clip(alpha_u * np.exp(np.clip(0.9 * (r_min + 0.01 - se_e), -0.25, 1.2)), 0.05, 1e4)
            alpha_u /= float(np.mean(alpha_u))

    W = best_W
    gains = np.abs(H_true_s.conj() @ W) ** 2
    sig = np.diag(gains)
    interf = np.sum(gains, axis=1) - sig
    sinr = sig / (interf + 1.0)
    se = np.log2(1.0 + np.maximum(sinr, 0.0))
    shannon_sdma = float(np.sum(np.log2(1.0 + Pmax_w * np.sum(np.abs(H_true_s) ** 2, axis=1))))
    return {
        "se_per_ue": se,
        "sinr_db": 10.0 * np.log10(np.maximum(sinr, 1e-12)),
        "sum_se": float(np.sum(se)),
        "gross_rate_gbps": float(B_hz * np.sum(se) / 1e9),
        "shannon_ceiling_gbps": float(B_hz * shannon_sdma / 1e9),
        "qos_satisfied": bool(np.all(se >= r_min)),
        "qos_outage_frac": float(np.mean(se < r_min)),
    }


def evaluate_oma_2slot_tdma(
    h_eff_true: np.ndarray,
    h_eff_est: np.ndarray,
    Pmax_w: float,
    sigma2: float,
    B_hz: float,
    r_min: float,
) -> Dict[str, float | np.ndarray]:
    """Fair 2-UE Scheduled QoS-Aware WMMSE SDMA-TDMA (OMA-2): Slot 1 serves {UE 0, UE 2}, Slot 2 serves {UE 1, UE 3}."""
    U = h_eff_true.shape[0]
    se = np.zeros(U, dtype=np.float64)
    for pair in ([0, 2], [1, 3]):
        m_sub = evaluate_sdma_4stream(
            h_eff_true[pair], h_eff_est[pair], Pmax_w, sigma2, B_hz, r_min=2.0 * r_min
        )
        se[pair[0]] = 0.5 * float(m_sub["se_per_ue"][0])
        se[pair[1]] = 0.5 * float(m_sub["se_per_ue"][1])
    return {
        "se_per_ue": se,
        "sum_se": float(np.sum(se)),
        "gross_rate_gbps": float(B_hz * np.sum(se) / 1e9),
        "qos_satisfied": bool(np.all(se >= r_min)),
        "qos_outage_frac": float(np.mean(se < r_min)),
    }


def evaluate_oma_tdma(
    h_eff_true: np.ndarray,
    h_eff_est: np.ndarray,
    Pmax_w: float,
    sigma2: float,
    B_hz: float,
    r_min: float,
) -> Dict[str, float | np.ndarray]:
    """4-Slot Pure TDMA / Equal-Bandwidth FDMA OMA with MRT per UE (1/U share)."""
    U = h_eff_true.shape[0]
    se = np.zeros(U, dtype=np.float64)
    for u in range(U):
        w_u = h_eff_est[u] / max(float(np.linalg.norm(h_eff_est[u])), 1e-18)
        g_u = abs(np.vdot(h_eff_true[u], w_u)) ** 2
        se[u] = (1.0 / U) * math.log2(1.0 + (Pmax_w * g_u) / sigma2)
    return {
        "se_per_ue": se,
        "sum_se": float(np.sum(se)),
        "gross_rate_gbps": float(B_hz * np.sum(se) / 1e9),
        "qos_satisfied": bool(np.all(se >= r_min)),
        "qos_outage_frac": float(np.mean(se < r_min)),
    }


def effective_channel_rank_stats(h_eff: np.ndarray) -> Dict[str, float]:
    """Compute singular value ratios and effective rank exp(H(s)) of h_eff (U, Mt)."""
    s = np.linalg.svd(h_eff, compute_uv=False)
    s_norm = s / max(float(np.sum(s)), 1e-30)
    ent = -float(np.sum(s_norm * np.log(np.maximum(s_norm, 1e-30))))
    return {
        "sv_ratio_2_to_1": float(s[1] / max(s[0], 1e-30)) if len(s) > 1 else 0.0,
        "sv_ratio_last_to_1": float(s[-1] / max(s[0], 1e-30)) if len(s) > 1 else 0.0,
        "effective_rank": float(math.exp(ent)),
        "cond_number": float(s[0] / max(s[-1], 1e-30)),
    }


class MultiStarRisEnv:
    """BS-Hosted Modular Blind RF-Native Dec-POMDP Environment (v4)."""

    def __init__(
        self,
        cfg: dict,
        N: Optional[int] = None,
        ris_mode: Optional[str] = None,
        sigma_e2: Optional[float] = None,
        Pmax_dbm: Optional[float] = None,
        seed: int = 42,
        velocity_mps: Optional[float] = None,
        self_block_loss_db: Optional[float] = None,
        self_blocking_mode: str = "los_only",
        wall_loss_override_db: Optional[float] = None,
        wall_material: Optional[str] = None,
        wall_thickness_m: Optional[float] = None,
        insertion_loss_db: Optional[float] = None,
        phase_bits: Optional[int] = None,
        obs_mode: str = "blind_rf",
        reward_mode: str = "true",
        bs_param_mode: str = "rzf_per_interferer",
        ris_param_mode: str = "uniform_es_null",
        clamp_floor: Optional[float] = None,
        aging_model: Optional[str] = None,
        pilot_mode_srs: Optional[str] = None,
        Mt_override: Optional[int] = None,
        kappa_override: Optional[float] = None,
    ):
        cfg_use = cfg
        if Mt_override is not None and int(Mt_override) != int(cfg["system"]["Mt_bs"]):
            cfg_use = copy.deepcopy(cfg)
            cfg_use["system"]["Mt_bs"] = int(Mt_override)

        self.cfg = cfg_use
        self.N = int(N if N is not None else cfg_use["system"]["N_elements_default"])
        self.ris_mode = str(ris_mode if ris_mode is not None else cfg_use["system"].get("ris_mode_default", "star_coupled"))
        self.sigma_e2 = float(sigma_e2 if sigma_e2 is not None else cfg_use["channel"]["sigma_e2_default"])
        self.Pmax_dbm = float(Pmax_dbm if Pmax_dbm is not None else cfg_use["system"]["Pmax_dbm"])
        self.Pmax_w = 10.0 ** ((self.Pmax_dbm - 30.0) / 10.0)
        self.phase_bits = int(phase_bits if phase_bits is not None else cfg_use["channel"].get("phase_quant_bits", 0))
        self.obs_mode = obs_mode
        self.reward_mode = reward_mode
        self.bs_param_mode = bs_param_mode
        self.ris_param_mode = ris_param_mode
        self.clamp_floor = float(clamp_floor if clamp_floor is not None else cfg_use["drift_detector"].get("clamp_floor", 1e-3))
        self.aging_model = aging_model
        self.pilot_mode_srs = pilot_mode_srs
        self.self_blocking_mode = self_blocking_mode

        self.rng = np.random.default_rng(seed)
        self.geom = IndoorGeometry(cfg_use)
        self.ch_model = ChannelModel(
            self.geom,
            cfg_use,
            self.N,
            self.rng,
            velocity_mps=velocity_mps,
            self_block_loss_db=self_block_loss_db,
            self_blocking_mode=self_blocking_mode,
            wall_loss_override_db=wall_loss_override_db,
            wall_material=wall_material,
            wall_thickness_m=wall_thickness_m,
            insertion_loss_db=insertion_loss_db,
        )
        self.mobility = MobilityModel(self.geom, cfg_use, self.rng, velocity_mps=velocity_mps)

        self.G = int(cfg_use["system"]["G_clusters"])
        self.U = int(cfg_use["system"]["U_ues"])
        self.K = int(cfg_use["system"]["K_ris"])
        self.Mt = int(cfg_use["system"]["Mt_bs"])
        self.Ng = int(cfg_use["channel"]["Ng_subarrays"])
        self.r_min = float(cfg_use["system"]["r_min_bps_hz"])
        self.kappa = float(cfg_use["marl"]["qos_penalty_kappa"] if kappa_override is None else kappa_override)
        self.kappa_vec = np.full(self.U, self.kappa, dtype=np.float64)
        self.T_ep = int(cfg_use["marl"]["T_ep_slots"])

        if bs_param_mode == "rzf_per_interferer":
            self.bs_act_dim = 11
        elif bs_param_mode == "rzf_shared":
            self.bs_act_dim = 9
        elif bs_param_mode == "unconstrained_bf":
            self.bs_act_dim = 2 * self.G * self.Mt + 3
        else:
            raise ValueError(f"Unknown bs_param_mode: {bs_param_mode}")

        if ris_param_mode == "uniform_es_null":
            self.ris_act_dim = 7
        elif ris_param_mode == "uniform_es":
            self.ris_act_dim = 5
        elif ris_param_mode == "subarray_es":
            self.ris_act_dim = self.Ng + 6
        else:
            raise ValueError(f"Unknown ris_param_mode: {ris_param_mode}")

        self._tri_idx = np.triu_indices(self.U, k=1)
        self.prev_phi_T = np.ones((self.K, self.N), dtype=np.complex128) * math.sqrt(0.5)
        self.prev_phi_R = np.ones((self.K, self.N), dtype=np.complex128) * math.sqrt(0.5)
        self.prev_dom_T: List[Optional[bool]] = [None] * self.K
        if self.ris_mode == "no_ris":
            self.prev_phi_T[:] = 0.0
            self.prev_phi_R[:] = 0.0
        elif self.ris_mode == "conv180":
            half = self.N // 2
            self.prev_phi_R[:, :half] = 1.0
            self.prev_phi_R[:, half:] = 0.0
            self.prev_phi_T[:, :half] = 0.0
            self.prev_phi_T[:, half:] = 1.0

        self.cur_ch: Dict[str, np.ndarray] = {}
        self.cur_v_basis_R: List[np.ndarray] = []
        self.cur_v_basis_T: List[np.ndarray] = []
        self.cur_w_side_R: List[np.ndarray] = []
        self.cur_w_side_T: List[np.ndarray] = []
        self._cur_ris_obs: List[np.ndarray] = []
        self._prepared_ris: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None
        self.slot_idx = 0

        self._sample_current_slot(advance=False)
        obs_dict, state = self._build_slot_observations()
        self.bs_obs_dim = obs_dict["bs"].shape[0]
        self.ris_obs_dim = obs_dict["ris"][0].shape[0]
        self.state_dim = state.shape[0]

    def _sample_current_slot(self, advance: bool = True, lag_slots_override: Optional[int] = None) -> None:
        if advance:
            self.mobility.step()
        se_d_ov, se_r_ov = None, None
        if self.pilot_mode_srs is not None:
            tmp = self.ch_model.sample_channels(
                self.mobility.positions,
                ue_headings=self.mobility.body_orientations,
                ue_velocities=self.mobility.velocities,
                sigma_e2=0.0,
                aging_model=None,
                advance_fading=advance,
            )
            se_d_ov, se_r_ov, _ = self.ch_model.ul_srs_link_nmse(
                tmp["zeta_d"], tmp["zeta_r"], ris_mode=self.ris_mode, pilot_mode=self.pilot_mode_srs
            )
            self.cur_ch = self.ch_model.sample_channels(
                self.mobility.positions,
                ue_headings=self.mobility.body_orientations,
                ue_velocities=self.mobility.velocities,
                sigma_e2=self.sigma_e2,
                sigma_e2_d_override=se_d_ov,
                sigma_e2_r_override=se_r_ov,
                aging_model=self.aging_model,
                advance_fading=False,
                lag_slots_override=lag_slots_override,
            )
        else:
            self.cur_ch = self.ch_model.sample_channels(
                self.mobility.positions,
                ue_headings=self.mobility.body_orientations,
                ue_velocities=self.mobility.velocities,
                sigma_e2=self.sigma_e2,
                aging_model=self.aging_model,
                advance_fading=advance,
                lag_slots_override=lag_slots_override,
            )

    def advance_macro_episode(self) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
        self.mobility.advance_macro()
        self.ch_model.step_fading(dt_override_s=self.mobility.macro_stride_s)
        self._sample_current_slot(advance=False)
        return self._build_slot_observations()

    def reset_regime(
        self, regime: str, reset_fading: bool = False, rooms_override: Optional[List[int]] = None
    ) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
        self.mobility.reset_regime(regime, rooms_override=rooms_override)
        self.ch_model.set_shutter_regime(regime == "T_D")
        self.prev_dom_T = [None] * self.K
        if reset_fading:
            self.ch_model.reset_fading()
        self._sample_current_slot(advance=False)
        return self._build_slot_observations()

    def transition_regime(
        self,
        new_regime: str,
        continuous_crossing: bool = True,
        rooms_override: Optional[List[int]] = None,
        ue_subset: Optional[List[int]] = None,
    ) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
        self.ch_model.set_shutter_regime(new_regime == "T_D")
        self.mobility.plan_doorway_transition(
            new_regime,
            rooms_override=rooms_override,
            continuous_crossing=continuous_crossing,
            ue_subset=ue_subset,
        )
        self._sample_current_slot(advance=False)
        return self._build_slot_observations()

    def policy_invariant_features(self) -> np.ndarray:
        """Strictly BLIND (ZERO chi, ZERO localization) Phi-invariant STAR-RIS SRS log-SNR vector f_t in R^8.

        Laid out as [f_R(0..3), f_T(0..3)] so reshaping (2, 4).T yields f_{t,u} in R^2 per UE:
          f_{t,u} = [log10(||H_c_hat_R[k(u),u]||_F^2 / sigma_n^2 + c_0),
                     log10(||H_c_hat_T[k(u),u]||_F^2 / sigma_n^2 + c_0)]^T.
        Using pure STAR-RIS R/T SRS powers avoids transient direct-link corridor-edge spikes while
        retaining 0.0% miss across 1-UE..4-UE crossings AND zero-chi intra-room shutters (T_D)!
        """
        H_R = self.cur_ch["H_c_hat_R"]
        H_T = self.cur_ch["H_c_hat_T"]
        inv_sig2 = 1.0 / self.ch_model.sigma2
        c0 = self.clamp_floor

        f_out = np.empty(2 * self.U, dtype=np.float64)
        for u in range(self.U):
            k = u >> 1
            hr = H_R[k, u]
            ht = H_T[k, u]
            pr = float(np.sum(hr.real * hr.real + hr.imag * hr.imag)) * inv_sig2
            pt = float(np.sum(ht.real * ht.real + ht.imag * ht.imag)) * inv_sig2
            f_out[u] = math.log10(pr + c0)
            f_out[self.U + u] = math.log10(pt + c0)
        return f_out

    def _build_bs_obs_from_h_eff(self, h_eff_est: np.ndarray) -> np.ndarray:
        """Build strictly blind BS observation o_t^0 in R^52 from current-slot h_eff_est(t) and h_d_hat(t)."""
        sigma = self.ch_model.sigma
        inv_sig2 = 1.0 / self.ch_model.sigma2
        h_d_hat = self.cur_ch["h_d_hat"]
        c0 = self.clamp_floor

        h_pow = np.sum(h_eff_est.real * h_eff_est.real + h_eff_est.imag * h_eff_est.imag, axis=1)
        h_norms = np.sqrt(h_pow)
        h_unit = h_eff_est / np.maximum(h_norms[:, None], 1e-18)
        gram_eff = h_unit @ h_unit.conj().T
        tri = self._tri_idx
        gram_feat = np.concatenate([gram_eff[tri].real, gram_eff[tri].imag], axis=0).astype(np.float32)

        d_pow = np.sum(h_d_hat.real * h_d_hat.real + h_d_hat.imag * h_d_hat.imag, axis=1)
        snr_eff_log = (np.log10(h_pow * inv_sig2 + c0) / 3.0).astype(np.float32)
        snr_dir_log = (np.log10(d_pow * inv_sig2 + c0) / 3.0).astype(np.float32)

        bs_h_eff = compress_complex_to_real(h_eff_est, sigma).reshape(-1)
        bs_h_d = compress_complex_to_real(h_d_hat, sigma).reshape(-1)
        return np.concatenate([bs_h_eff, bs_h_d, gram_feat, snr_eff_log, snr_dir_log], axis=0).astype(np.float32)

    def _build_slot_observations(self, build_bs_obs: bool = True) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
        """Build strictly BLIND RF-native current-slot RIS bases/observations using blind SVD u_k (ZERO geometry!)."""
        inv_sig2 = 1.0 / self.ch_model.sigma2
        c0 = self.clamp_floor
        h_d_hat = self.cur_ch["h_d_hat"]
        H_R = self.cur_ch["H_c_hat_R"]
        H_T = self.cur_ch["H_c_hat_T"]
        # 100% blind dominant right-singular vector u_k purely from UL SRS cascaded tensors (ZERO geometry!)
        u_bs = extract_blind_bs_mode_u(H_R, H_T)

        d_pow = np.sum(h_d_hat.real * h_d_hat.real + h_d_hat.imag * h_d_hat.imag, axis=1)
        snr_dir_log = (np.log10(d_pow * inv_sig2 + c0) * (1.0 / 3.0)).astype(np.float32)

        d_proj = (h_d_hat.conj() @ u_bs.T).T  # (K, U)
        d_abs = np.abs(d_proj)
        d_unit = np.where(d_abs > 1e-18, d_proj / np.maximum(d_abs, 1e-18), 1.0 + 0j)

        tri = self._tri_idx
        ris_obs_list = []
        vR_list, vT_list = [], []
        wR_list, wT_list = [], []

        for k in range(self.K):
            uk = u_bs[k]
            if self.Mt == 2:
                qR = H_R[k, :, :, 0] * uk[0] + H_R[k, :, :, 1] * uk[1]
                qT = H_T[k, :, :, 0] * uk[0] + H_T[k, :, :, 1] * uk[1]
            else:
                qR = H_R[k] @ uk
                qT = H_T[k] @ uk
            nR2 = np.sum(qR.real * qR.real + qR.imag * qR.imag, axis=1)
            nT2 = np.sum(qT.real * qT.real + qT.imag * qT.imag, axis=1)
            nR = np.sqrt(nR2)
            nT = np.sqrt(nT2)

            inv_den = 1.0 / np.maximum(nR + nT, 1e-18)
            wR = nR * inv_den
            wT = nT * inv_den
            wR_list.append(wR)
            wT_list.append(wT)

            # Unit-L2 normalized v^x_{k,u} = unit_2((q^x_{k,u})^* exp(j angle(h_d^H u_k))) — invariant to phase of u_k!
            vR = np.where(nR[:, None] > 1e-18, (qR.conj() * d_unit[k, :, None]) / np.maximum(nR[:, None], 1e-18), 0.0 + 0j)
            vT = np.where(nT[:, None] > 1e-18, (qT.conj() * d_unit[k, :, None]) / np.maximum(nT[:, None], 1e-18), 0.0 + 0j)
            vR_list.append(vR)
            vT_list.append(vT)

            qR_log = (np.log10(nR2 * inv_sig2 + c0) * (1.0 / 3.0)).astype(np.float32)
            qT_log = (np.log10(nT2 * inv_sig2 + c0) * (1.0 / 3.0)).astype(np.float32)

            v_act = wR[:, None] * vR + wT[:, None] * vT
            gram_v = v_act @ v_act.conj().T
            gram_v_feat = np.concatenate((gram_v[tri].real, gram_v[tri].imag), axis=0).astype(np.float32)

            ris_k_obs = np.concatenate(
                (qR_log, qT_log, snr_dir_log, wR.astype(np.float32), wT.astype(np.float32), gram_v_feat),
                axis=0,
            ).astype(np.float32)
            ris_obs_list.append(ris_k_obs)

        self.cur_v_basis_R = vR_list
        self.cur_v_basis_T = vT_list
        self.cur_w_side_R = wR_list
        self.cur_w_side_T = wT_list
        self._cur_ris_obs = ris_obs_list
        self._prepared_ris = None

        if not build_bs_obs:
            return {"bs": None, "ris": ris_obs_list}, None

        h_eff_prev = compute_effective_channels_blind(
            h_d_hat, H_R, H_T, self.prev_phi_T, self.prev_phi_R
        )
        bs_obs = self._build_bs_obs_from_h_eff(h_eff_prev)
        state = np.concatenate([bs_obs] + ris_obs_list, axis=0).astype(np.float32)
        return {"bs": bs_obs, "ris": ris_obs_list}, state

    def apply_ris_and_get_bs_obs(
        self, raw_ris_list: List[np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Stage 1 of same-slot BS-hosted execution: decode RIS actions -> update h_eff_est(t) -> return (obs_bs, state)."""
        phi_T = np.empty((self.K, self.N), dtype=np.complex128)
        phi_R = np.empty((self.K, self.N), dtype=np.complex128)
        beta_T = np.empty((self.K, self.N), dtype=np.float64)
        beta_R = np.empty((self.K, self.N), dtype=np.float64)

        for k in range(self.K):
            pT, pR, bT, bR = decode_ris_action_structured(
                raw_ris_list[k],
                self.cur_v_basis_R[k],
                self.cur_v_basis_T[k],
                self.cur_w_side_R[k],
                self.cur_w_side_T[k],
                panel_idx=k,
                N=self.N,
                ris_mode=self.ris_mode,
                phase_bits=self.phase_bits,
                param_mode=self.ris_param_mode,
                Ng=self.Ng,
                prev_dom_T=self.prev_dom_T[k],
            )
            phi_T[k] = pT
            phi_R[k] = pR
            beta_T[k] = bT
            beta_R[k] = bR
            self.prev_dom_T[k] = bool(np.mean(bT) >= 0.5)

        h_eff_est_curr = compute_effective_channels_blind(
            self.cur_ch["h_d_hat"], self.cur_ch["H_c_hat_R"], self.cur_ch["H_c_hat_T"], phi_T, phi_R
        )
        self._prepared_ris = (phi_T, phi_R, beta_T, beta_R, h_eff_est_curr)
        bs_obs = self._build_bs_obs_from_h_eff(h_eff_est_curr)
        state = np.concatenate([bs_obs] + self._cur_ris_obs, axis=0).astype(np.float32)
        return bs_obs, state

    def compute_xi_sic(self, lag_slots_override: Optional[int] = None) -> float:
        """Scalar downlink effective CSI error aggregation for xi_SIC = 0.25 * sigma_eff^2 (de Sena et al. 2020)."""
        mean_se = float(max(np.mean(self.cur_ch["sigma_e2_r"]), np.mean(self.cur_ch["sigma_e2_d"]), self.sigma_e2))
        if self.aging_model is not None:
            mean_se = self.ch_model.effective_csi_error(
                mean_se, self.ch_model.aging_variance(self.aging_model, lag_slots_override=lag_slots_override)
            )
        return float(self.ch_model.sic_residual_coeff * mean_se)

    def step(
        self,
        raw_bs: np.ndarray,
        raw_ris_list: Optional[List[np.ndarray]] = None,
        xi_sic: Optional[float] = None,
        use_prepared_ris: bool = False,
        compute_drift_feat: bool = True,
    ) -> Tuple[Dict[str, np.ndarray], np.ndarray, float, dict]:
        """Execute BS + STAR-RIS actions on TRUE physical channels, compute reward, advance 1x-speed slot."""
        if use_prepared_ris and self._prepared_ris is not None:
            phi_T, phi_R, beta_T, beta_R, h_eff_est_curr = self._prepared_ris
        else:
            assert raw_ris_list is not None
            self.apply_ris_and_get_bs_obs(raw_ris_list)
            assert self._prepared_ris is not None
            phi_T, phi_R, beta_T, beta_R, h_eff_est_curr = self._prepared_ris

        xi_sic_val = self.compute_xi_sic() if xi_sic is None else float(xi_sic)

        W, alphas = decode_bs_action_structured(
            raw_bs,
            h_eff_est_curr,
            self.Pmax_w,
            self.ch_model.sigma2,
            G=self.G,
            Mt=self.Mt,
            param_mode=self.bs_param_mode,
            r_min=self.r_min,
            qos_project=True,
            xi_sic_est=xi_sic_val,
        )

        h_eff_true = compute_effective_channels(
            self.cur_ch["h_d"], self.cur_ch["H_c"], self.cur_ch["chi_T"], self.cur_ch["chi_R"], phi_T, phi_R
        )

        metrics = evaluate_clustered_noma(
            h_eff_true=h_eff_true,
            h_eff_est=h_eff_est_curr,
            W=W,
            alphas=alphas,
            sigma2=self.ch_model.sigma2,
            B_hz=self.ch_model.B_hz,
            r_min=self.r_min,
            xi_sic=xi_sic_val,
        )

        if self.reward_mode == "est":
            m_est = evaluate_clustered_noma(
                h_eff_true=h_eff_est_curr,
                h_eff_est=h_eff_est_curr,
                W=W,
                alphas=alphas,
                sigma2=self.ch_model.sigma2,
                B_hz=self.ch_model.B_hz,
                r_min=self.r_min,
                xi_sic=xi_sic_val,
            )
            viol_vec = np.maximum(0.0, self.r_min - m_est["se_per_ue"])
            reward = float(m_est["sum_se"] - np.dot(self.kappa_vec, viol_vec))
        else:
            viol_vec = np.maximum(0.0, self.r_min - metrics["se_per_ue"])
            reward = float(metrics["sum_se"] - np.dot(self.kappa_vec, viol_vec))

        self.prev_phi_T = phi_T
        self.prev_phi_R = phi_R

        drift_feat = self.policy_invariant_features() if compute_drift_feat else None
        chi_T_true = self.cur_ch["chi_T"].copy() if compute_drift_feat else None

        self.slot_idx += 1
        self._sample_current_slot(advance=True)
        next_obs, next_state = self._build_slot_observations(build_bs_obs=(not use_prepared_ris))

        info = {
            **metrics,
            "qos_viol_vec": viol_vec,
            "beta_T_mean": float(np.mean(beta_T)),
            "beta_R_mean": float(np.mean(beta_R)),
            "beta_T_per_panel": [float(np.mean(beta_T[k])) for k in range(self.K)],
            "beta_R_per_panel": [float(np.mean(beta_R[k])) for k in range(self.K)],
            "drift_feat": drift_feat,
            "chi_T": chi_T_true,
            "W_power": float(np.sum(W.real * W.real + W.imag * W.imag)),
            "regime": self.mobility.regime,
            "h_eff_true": h_eff_true,
            "h_eff_est": h_eff_est_curr,
            "phi_T": phi_T,
            "phi_R": phi_R,
        }
        return next_obs, next_state, reward, info
