"""End-to-End Real-Time Slot Latency (< 0.5 ms Target), LMMSE Cost, Deadline-Miss Fallback,
Per-UE W2 Timing, Same-Stack BLAS 1-/5-Start AO & Memory Benchmark (v4).
"""

from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import ctypes
import json
import math
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from src.ao_optimizer import solve_ao_clustered_noma, solve_ao_numpy_blas
from src.drift_detector import BaseDriftDetector
from src.env import MultiStarRisEnv, _solve_2x2_hermitian_pd
from src.ewc import CleanTransition
from src.mappo import MAPPOTrainer, _extract_mlp_blas, _forward_blas_1d

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def _cpu_brand_string() -> str:
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            if name:
                return str(name).strip()
    except Exception:
        pass
    try:
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.exists():
            for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or platform.machine()


class _MLP2LayerC(ctypes.Structure):
    _fields_ = [
        ("in_dim", ctypes.c_int),
        ("h1", ctypes.c_int),
        ("h2", ctypes.c_int),
        ("out_dim", ctypes.c_int),
        ("w1", ctypes.POINTER(ctypes.c_float)),
        ("b1", ctypes.POINTER(ctypes.c_float)),
        ("ln1_w", ctypes.POINTER(ctypes.c_float)),
        ("ln1_b", ctypes.POINTER(ctypes.c_float)),
        ("ln1_eps", ctypes.c_float),
        ("w2", ctypes.POINTER(ctypes.c_float)),
        ("b2", ctypes.POINTER(ctypes.c_float)),
        ("ln2_w", ctypes.POINTER(ctypes.c_float)),
        ("ln2_b", ctypes.POINTER(ctypes.c_float)),
        ("ln2_eps", ctypes.c_float),
        ("w3", ctypes.POINTER(ctypes.c_float)),
        ("b3", ctypes.POINTER(ctypes.c_float)),
        ("res_bound", ctypes.c_float),
    ]


def _load_c_slot_lib() -> ctypes.CDLL | None:
    c_src = ROOT / "src" / "fast_slot_kernel.c"
    if not c_src.exists():
        return None
    ext = ".dll" if platform.system() == "Windows" else ".so"
    lib_p = ROOT / "src" / f"libfast_slot{ext}"
    if (not lib_p.exists()) or (c_src.stat().st_mtime > lib_p.stat().st_mtime):
        try:
            cmd = ["gcc", "-O3", "-march=native", "-shared", "-fPIC", str(c_src), "-o", str(lib_p), "-lm"]
            subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except Exception:
            return None
    try:
        lib = ctypes.CDLL(str(lib_p))
        p_f = ctypes.POINTER(ctypes.c_float)
        p_d = ctypes.POINTER(ctypes.c_double)
        p_m = ctypes.POINTER(_MLP2LayerC)
        lib.run_nn_only_c.argtypes = [p_m, p_m, p_m, p_f, p_f, p_f, p_f, p_f, p_f]
        lib.run_nn_only_c.restype = None
        lib.compute_blind_u_bs_c.argtypes = [ctypes.c_int, p_f, p_f, p_f, p_f, p_f, p_f]
        lib.compute_blind_u_bs_c.restype = None
        lib.run_slot_c.argtypes = [
            ctypes.c_int,
            ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_int, ctypes.c_float, ctypes.c_float,
            ctypes.c_int, p_f, p_f,
            p_m, p_m, p_m,
            p_f, p_f, p_f, p_f, p_f, p_f, p_f, p_f,
            p_d, p_d, p_d, p_f, p_f, p_f, p_f,
        ]
        lib.run_slot_c.restype = None
        return lib
    except Exception:
        return None


def _pack_mlp2_c(layers: list) -> tuple[_MLP2LayerC, list]:
    """Pack _extract_mlp_blas layer list into _MLP2LayerC struct + keep numpy backing buffers alive."""
    # Expected: lin1, ln1, tanh, lin2, ln2, tanh, lin3, [optional res_tanh]
    w1 = np.ascontiguousarray(layers[0][1], dtype=np.float32)
    b1 = np.ascontiguousarray(layers[0][2], dtype=np.float32)
    ln1_w = np.ascontiguousarray(layers[1][1], dtype=np.float32)
    ln1_b = np.ascontiguousarray(layers[1][2], dtype=np.float32)
    ln1_eps = float(layers[1][3])
    w2 = np.ascontiguousarray(layers[3][1], dtype=np.float32)
    b2 = np.ascontiguousarray(layers[3][2], dtype=np.float32)
    ln2_w = np.ascontiguousarray(layers[4][1], dtype=np.float32)
    ln2_b = np.ascontiguousarray(layers[4][2], dtype=np.float32)
    ln2_eps = float(layers[4][3])
    w3 = np.ascontiguousarray(layers[6][1], dtype=np.float32)
    b3 = np.ascontiguousarray(layers[6][2], dtype=np.float32)
    res_b = float(layers[7][1]) if (len(layers) > 7 and layers[7][0] == "res_tanh") else 0.0
    f_p = lambda arr: arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    st = _MLP2LayerC(
        int(w1.shape[1]), int(w1.shape[0]), int(w2.shape[0]), int(w3.shape[0]),
        f_p(w1), f_p(b1), f_p(ln1_w), f_p(ln1_b), ctypes.c_float(ln1_eps),
        f_p(w2), f_p(b2), f_p(ln2_w), f_p(ln2_b), ctypes.c_float(ln2_eps),
        f_p(w3), f_p(b3), ctypes.c_float(res_b),
    )
    return st, [w1, b1, ln1_w, ln1_b, w2, b2, ln2_w, ln2_b, w3, b3]


class FastSlotController:
    """Zero-allocation C-BLAS/NumPy real-time BS-hosted slot controller (blind u_k + two-sided [a_min, a_max] QoS!)."""

    def __init__(self, env: MultiStarRisEnv, w_ris: list, w_bs: list, phase_bits: int = 4,
                 use_residual: bool = True, residual_bound: float = 6.0, residual_nu_base: float = -3.5):
        self.N = env.N
        self.sigma = float(env.ch_model.sigma)
        self.inv_sigma = np.float32(1.0 / max(self.sigma, 1e-30))
        self.sigma2 = float(env.ch_model.sigma2)
        self.inv_sig2 = np.float32(1.0 / self.sigma2)
        self.Pmax_w = float(env.Pmax_w)
        self.snr_scale = self.Pmax_w / self.sigma2
        self.c0 = np.float32(env.clamp_floor)
        self.gam_min = (2.0 ** float(env.r_min)) - 1.0
        self.gam_fac = self.gam_min / (1.0 + self.gam_min)
        self.tri_r, self.tri_c = env._tri_idx
        self.w_ris = w_ris
        self.w_bs = w_bs
        self.use_residual = bool(use_residual)
        self.residual_bound = float(residual_bound)
        self.residual_nu_base = float(residual_nu_base)
        self.phase_bits = int(phase_bits)
        self.q_levels = 1 << phase_bits if phase_bits > 0 else 0
        self.q_step = (2.0 * math.pi / self.q_levels) if phase_bits > 0 else 0.0
        self.ris_obs_buf = np.empty(32, dtype=np.float32)
        self.bs_obs_buf = np.empty(52, dtype=np.float32)
        self.phi_T = np.empty((2, self.N), dtype=np.complex64)
        self.phi_R = np.empty((2, self.N), dtype=np.complex64)
        self.W = np.empty((2, 2), dtype=np.complex128)
        self.alphas = np.empty((2, 2), dtype=np.float64)
        if phase_bits > 0:
            angs = np.arange(self.q_levels, dtype=np.float32) * np.float32(self.q_step)
            self.q_lut = np.exp(1j * angs).astype(np.complex64)
            self.inv_q_step = np.float32(float(self.q_levels) / (2.0 * math.pi))
        else:
            self.q_lut = None

    def compute_blind_u_bs(self, H_R: np.ndarray, H_T: np.ndarray) -> np.ndarray:
        """Compute blind dominant BS mode u_k once per UL SRS pilot block (T_blk = 4 slots, amortized /4)."""
        HR0, HR1 = H_R[:, :, :, 0], H_R[:, :, :, 1]
        HT0, HT1 = H_T[:, :, :, 0], H_T[:, :, :, 1]
        u_bs = np.empty((2, 2), dtype=np.complex64)
        for k in range(2):
            hr0f, hr1f = HR0[k].ravel(), HR1[k].ravel()
            ht0f, ht1f = HT0[k].ravel(), HT1[k].ravel()
            mk0 = float(np.vdot(hr0f, hr0f).real + np.vdot(ht0f, ht0f).real)
            mk1 = float(np.vdot(hr1f, hr1f).real + np.vdot(ht1f, ht1f).real)
            b_k = complex(np.vdot(hr0f, hr1f) + np.vdot(ht0f, ht1f))
            ba = abs(b_k)
            if ba < 1e-24:
                u_bs[k, 0] = 1.0 if mk0 >= mk1 else 0.0
                u_bs[k, 1] = 0.0 if mk0 >= mk1 else 1.0
            else:
                lmax = 0.5 * (mk0 + mk1) + math.sqrt(0.25 * (mk0 - mk1) ** 2 + ba * ba)
                v1 = lmax - mk0
                vn = math.sqrt(ba * ba + v1 * v1)
                u_bs[k, 0] = b_k / vn
                u_bs[k, 1] = v1 / vn
        return u_bs

    def run_slot(self, h_d_hat: np.ndarray, H_R: np.ndarray, H_T: np.ndarray, u_bs: np.ndarray | None = None):
        inv_sig2 = self.inv_sig2
        c0 = self.c0
        third = np.float32(1.0 / 3.0)
        tri_r, tri_c = self.tri_r, self.tri_c
        obs_r = self.ris_obs_buf

        HR0, HR1 = H_R[:, :, :, 0], H_R[:, :, :, 1]
        HT0, HT1 = H_T[:, :, :, 0], H_T[:, :, :, 1]
        if u_bs is None:
            u_bs = self.compute_blind_u_bs(H_R, H_T)

        # Fuse both panels (K=2) into ONE vectorized C-BLAS pass (half the Python/NumPy dispatch overhead!)
        d_pow = h_d_hat.real[:, 0] ** 2 + h_d_hat.imag[:, 0] ** 2 + h_d_hat.real[:, 1] ** 2 + h_d_hat.imag[:, 1] ** 2
        snr_dir = np.log10(d_pow * inv_sig2 + c0) * third
        d_proj = (h_d_hat.conj() @ u_bs.T).T
        d_unit = d_proj / np.maximum(np.abs(d_proj), np.float32(1e-18))

        qR_all = HR0 * u_bs[:, None, 0:1] + HR1 * u_bs[:, None, 1:2]
        qT_all = HT0 * u_bs[:, None, 0:1] + HT1 * u_bs[:, None, 1:2]
        nR2_all = (qR_all.real * qR_all.real + qR_all.imag * qR_all.imag).sum(axis=2)
        nT2_all = (qT_all.real * qT_all.real + qT_all.imag * qT_all.imag).sum(axis=2)
        nR_all = np.sqrt(nR2_all)
        nT_all = np.sqrt(nT2_all)
        inv_den = np.float32(1.0) / np.maximum(nR_all + nT_all, np.float32(1e-18))
        wR_all = nR_all * inv_den
        wT_all = nT_all * inv_den
        vR_all = qR_all.conj() * (d_unit / np.maximum(nR_all, np.float32(1e-18)))[:, :, None]
        vT_all = qT_all.conj() * (d_unit / np.maximum(nT_all, np.float32(1e-18)))[:, :, None]
        qR_log_all = np.log10(nR2_all * inv_sig2 + c0) * third
        qT_log_all = np.log10(nT2_all * inv_sig2 + c0) * third
        v_act_all = wR_all[:, :, None] * vR_all + wT_all[:, :, None] * vT_all
        gv_all = np.matmul(v_act_all, np.swapaxes(v_act_all.conj(), 1, 2))

        obs_r[8:12] = snr_dir
        ris_H = np.zeros((4, 2), dtype=np.complex64)
        q_mask = self.q_levels - 1
        inv_qs = self.inv_q_step if self.q_lut is not None else np.float32(0.0)
        q_lut = self.q_lut
        rb = self.residual_bound
        nu_b = self.residual_nu_base

        for k in range(2):
            vR, vT = vR_all[k], vT_all[k]
            wR, wT = wR_all[k], wT_all[k]
            gv = gv_all[k]
            obs_r[0:4] = qR_log_all[k]
            obs_r[4:8] = qT_log_all[k]
            obs_r[12:16] = wR
            obs_r[16:20] = wT
            obs_r[20:26] = gv[tri_r, tri_c].real
            obs_r[26:32] = gv[tri_r, tri_c].imag

            raw = _forward_blas_1d(obs_r, self.w_ris[k])
            u0, u1 = k << 1, (k << 1) + 1
            o0, o1 = (1 - k) << 1, ((1 - k) << 1) + 1
            if self.use_residual:
                eT = float(nT2_all[k, u0]) + float(nT2_all[k, u1])
                eR = float(nR2_all[k, u0]) + float(nR2_all[k, u1])
                fT = min(0.998, max(0.002, eT / max(eT + eR, 1e-30)))
                b_heur = math.log(fT / (1.0 - fT))
                r0 = b_heur + max(-rb, min(rb, float(raw[0])))
                r1 = max(-rb, min(rb, float(raw[1])))
                r2 = max(-rb, min(rb, float(raw[2])))
                r3 = nu_b + max(-rb, min(rb, float(raw[3])))
                r4 = max(-rb, min(rb, float(raw[4])))
                r5 = max(-rb, min(rb, float(raw[5])))
                r6 = nu_b + max(-rb, min(rb, float(raw[6])))
            else:
                r0, r1, r2, r3, r4, r5, r6 = (float(raw[i]) for i in range(7))

            bT = 1.0 / (1.0 + math.exp(-max(-8.0, min(8.0, r0))))
            etaT = 1.0 / (1.0 + math.exp(-max(-8.0, min(8.0, r1))))
            delT = math.pi * math.tanh(r2)
            nuT = 1.0 / (1.0 + math.exp(-max(-8.0, min(8.0, r3))))
            etaR = 1.0 / (1.0 + math.exp(-max(-8.0, min(8.0, r4))))
            delR = math.pi * math.tanh(r5)
            nuR = 1.0 / (1.0 + math.exp(-max(-8.0, min(8.0, r6))))

            cT = np.complex64(etaT * float(wT[u0])) * vT[u0] + np.complex64((1.0 - etaT) * float(wT[u1]) * complex(math.cos(delT), math.sin(delT))) * vT[u1]
            cR = np.complex64(etaR * float(wR[u0])) * vR[u0] + np.complex64((1.0 - etaR) * float(wR[u1]) * complex(math.cos(delR), math.sin(delR))) * vR[u1]

            if nuT > 1e-4:
                vi = wT[o0] * vT[o0] + wT[o1] * vT[o1]
                ni2 = float(np.vdot(vi, vi).real)
                if ni2 > 1e-12:
                    cT = cT - np.complex64((nuT / ni2) * np.vdot(vi, cT)) * vi
            if nuR > 1e-4:
                vi = wR[o0] * vR[o0] + wR[o1] * vR[o1]
                ni2 = float(np.vdot(vi, vi).real)
                if ni2 > 1e-12:
                    cR = cR - np.complex64((nuR / ni2) * np.vdot(vi, cR)) * vi

            if bT >= 0.5:
                e_dom = q_lut[(np.rint(np.angle(cT) * inv_qs).astype(np.int32)) & q_mask] if q_lut is not None else cT / np.maximum(np.abs(cT), np.float32(1e-12))
                sgn = np.where((cR.real * e_dom.imag - cR.imag * e_dom.real) >= 0.0, np.float32(1.0), np.float32(-1.0))
                pT = np.float32(math.sqrt(bT)) * e_dom
                pR = np.float32(math.sqrt(1.0 - bT)) * (1j * sgn * e_dom)
            else:
                e_dom = q_lut[(np.rint(np.angle(cR) * inv_qs).astype(np.int32)) & q_mask] if q_lut is not None else cR / np.maximum(np.abs(cR), np.float32(1e-12))
                sgn = np.where((cT.real * e_dom.imag - cT.imag * e_dom.real) >= 0.0, np.float32(1.0), np.float32(-1.0))
                pR = np.float32(math.sqrt(1.0 - bT)) * e_dom
                pT = np.float32(math.sqrt(bT)) * (1j * sgn * e_dom)

            self.phi_T[k] = pT
            self.phi_R[k] = pR
            ris_H[:, 0] += HR0[k] @ pR + HT0[k] @ pT
            ris_H[:, 1] += HR1[k] @ pR + HT1[k] @ pT

        h_eff = h_d_hat + ris_H.conj()
        h_pow = h_eff.real[:, 0] ** 2 + h_eff.imag[:, 0] ** 2 + h_eff.real[:, 1] ** 2 + h_eff.imag[:, 1] ** 2
        h_norms = np.sqrt(h_pow)
        h_unit = h_eff * (np.float32(1.0) / np.maximum(h_norms[:, None], np.float32(1e-18)))
        ge = h_unit @ h_unit.conj().T

        ob = self.bs_obs_buf
        zs = h_eff * self.inv_sigma
        mg = np.abs(zs)
        zc = zs * (np.log1p(mg) / np.maximum(mg, np.float32(1e-12)))
        ob[0:8] = zc.real.ravel()
        ob[8:16] = zc.imag.ravel()
        zd = h_d_hat * self.inv_sigma
        md = np.abs(zd)
        zdc = zd * (np.log1p(md) / np.maximum(md, np.float32(1e-12)))
        ob[16:24] = zdc.real.ravel()
        ob[24:32] = zdc.imag.ravel()
        ob[32:38] = ge[tri_r, tri_c].real
        ob[38:44] = ge[tri_r, tri_c].imag
        ob[44:48] = np.log10(h_pow * inv_sig2 + c0) * third
        ob[48:52] = snr_dir

        raw_bs = _forward_blas_1d(ob, self.w_bs)
        if self.use_residual:
            raw_bs = np.clip(raw_bs, -rb, rb)

        p0_frac = 0.15 + 0.70 / (1.0 + math.exp(-float(max(-6.0, min(6.0, raw_bs[8])))))
        p_alloc = (self.Pmax_w * p0_frac, self.Pmax_w * (1.0 - p0_frac))
        aw_sigs = (
            1.0 / (1.0 + math.exp(-float(max(-8.0, min(8.0, raw_bs[9]))))),
            1.0 / (1.0 + math.exp(-float(max(-8.0, min(8.0, raw_bs[10]))))),
        )
        us_list = [0, 2]
        for g in range(2):
            mu0 = math.exp(float(max(-4.0, min(4.0, raw_bs[2 * g])))) * self.snr_scale
            mu1 = math.exp(float(max(-4.0, min(4.0, raw_bs[2 * g + 1])))) * self.snr_scale
            om = 0.05 + 0.93 / (1.0 + math.exp(-float(max(-8.0, min(8.0, raw_bs[4 + g])))))
            ph = math.pi * math.tanh(float(raw_bs[6 + g]))

            u0, u1 = g << 1, (g << 1) + 1
            us, uw = (u0, u1) if h_norms[u0] >= h_norms[u1] else (u1, u0)
            us_list[g] = us
            hus0, hus1 = complex(h_unit[us, 0]), complex(h_unit[us, 1])
            huw0, huw1 = complex(h_unit[uw, 0]), complex(h_unit[uw, 1])
            ip = hus0.conjugate() * huw0 + hus1.conjugate() * huw1
            ip_abs = abs(ip)
            align = (ip.conjugate() / ip_abs) if ip_abs > 1e-12 else (1.0 + 0j)
            cw = (1.0 - om) * complex(math.cos(ph), math.sin(ph)) * align
            v0 = om * hus0 + cw * huw0
            v1 = om * hus1 + cw * huw1

            o0, o1 = (1 - g) << 1, ((1 - g) << 1) + 1
            ho00, ho01 = complex(h_eff[o0, 0]), complex(h_eff[o0, 1])
            ho10, ho11 = complex(h_eff[o1, 0]), complex(h_eff[o1, 1])
            a = 1.0 + mu0 * (ho00.real ** 2 + ho00.imag ** 2) + mu1 * (ho10.real ** 2 + ho10.imag ** 2)
            d = 1.0 + mu0 * (ho01.real ** 2 + ho01.imag ** 2) + mu1 * (ho11.real ** 2 + ho11.imag ** 2)
            b = mu0 * ho00 * ho01.conjugate() + mu1 * ho10 * ho11.conjugate()
            w0, w1 = _solve_2x2_hermitian_pd(a, b, d, v0, v1)
            sc = math.sqrt(p_alloc[g]) / max(math.sqrt(w0.real ** 2 + w0.imag ** 2 + w1.real ** 2 + w1.imag ** 2), 1e-12)
            self.W[g, 0] = w0 * sc
            self.W[g, 1] = w1 * sc

        # Two-sided [alpha_min,g, alpha_max,g] QoS projection strictly inside [0.50, 0.98]
        inner_e = h_eff.conj() @ self.W.T
        gains_e = inner_e.real * inner_e.real + inner_e.imag * inner_e.imag
        gf = self.gam_fac
        gm = self.gam_min
        s2 = self.sigma2
        for g in range(2):
            u0, u1 = g << 1, (g << 1) + 1
            og = 1 - g
            g0, i0 = max(float(gains_e[u0, g]), 1e-30), float(gains_e[u0, og])
            g1, i1 = max(float(gains_e[u1, g]), 1e-30), float(gains_e[u1, og])
            req_w = gf * max(1.0 + (i0 + s2) / g0, 1.0 + (i1 + s2) / g1)
            gs = g0 if us_list[g] == u0 else g1
            is_int = i0 if us_list[g] == u0 else i1
            a_max_raw = (gs - gm * (is_int + s2)) / gs
            a_lo = max(0.50, min(0.98, 1.015 * req_w))
            a_hi = min(0.98, 0.985 * a_max_raw)
            aw_raw = 0.50 + 0.48 * aw_sigs[g]
            aw = max(a_lo, min(a_hi, aw_raw)) if a_lo <= a_hi else aw_raw
            self.alphas[g, 0] = 1.0 - aw
            self.alphas[g, 1] = aw
        return self.W, self.alphas, self.phi_T, self.phi_R


def benchmark_all(cfg: dict) -> dict:
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    N_def = int(cfg["system"]["N_elements_default"])
    env = MultiStarRisEnv(cfg, N=N_def, ris_mode="star_coupled", seed=42)
    tr = MAPPOTrainer(cfg, env, method="continual_mappo", seed=42)
    obs, state = env.reset_regime("T_A", reset_fading=True)

    pc = tr.param_counts
    p_tot = pc["total"]
    p_actors = pc["bs_actor"] + pc["ris_actors_total"]
    bytes_fp32 = 4
    max_anchors = int(cfg["marl"].get("ewc_max_anchors", 6))
    ewc_1anchor_bytes = 4 * p_tot * bytes_fp32
    ewc_6anchor_bytes = (2 + 2 * max_anchors) * p_tot * bytes_fp32
    ewc_6anchor_actor_only_bytes = (2 + 2 * max_anchors) * p_actors * bytes_fp32
    floats_per_tr = env.bs_obs_dim + env.K * env.ris_obs_dim + env.state_dim
    dprev_bytes = int(cfg["marl"]["fisher_buffer_size"]) * floats_per_tr * bytes_fp32
    clear_floats = floats_per_tr + env.bs_act_dim + env.K * env.ris_act_dim + 1
    clear_bytes = int(cfg["marl"]["replay_buffer_size"]) * clear_floats * bytes_fp32

    # PyTorch eager NN forward pass
    bs_t = torch.from_numpy(obs["bs"]).unsqueeze(0)
    ris_ts = [torch.from_numpy(obs["ris"][k]).unsqueeze(0) for k in range(env.K)]
    with torch.no_grad():
        for _ in range(100):
            tr.bs_actor(bs_t)
            for k in range(env.K): tr.ris_actors[k](ris_ts[k])
        t_pt = []
        for _ in range(1000):
            t0 = time.perf_counter()
            tr.bs_actor(bs_t)
            for k in range(env.K): tr.ris_actors[k](ris_ts[k])
            t_pt.append((time.perf_counter() - t0) * 1000.0)

    # Pure NumPy/C-BLAS FP32 NN forward pass (alone)
    w_bs, _ = _extract_mlp_blas(tr.bs_actor, is_critic=False)
    w_ris = [_extract_mlp_blas(tr.ris_actors[k], is_critic=False)[0] for k in range(env.K)]
    bs_np = obs["bs"].astype(np.float32)
    ris_nps = [obs["ris"][k].astype(np.float32) for k in range(env.K)]
    for _ in range(200):
        _forward_blas_1d(bs_np, w_bs)
        for k in range(env.K): _forward_blas_1d(ris_nps[k], w_ris[k])
    t_blas_nn = []
    for _ in range(3000):
        t0 = time.perf_counter()
        _forward_blas_1d(bs_np, w_bs)
        for k in range(env.K): _forward_blas_1d(ris_nps[k], w_ris[k])
        t_blas_nn.append((time.perf_counter() - t0) * 1000.0)

    # Zero-allocation NumPy/BLAS Full Critical Path (reference) + Compiled C99 Kernel (primary!)
    ch = env.cur_ch
    h_d_c64 = np.ascontiguousarray(ch["h_d_hat"], dtype=np.complex64)
    H_R_c64 = np.ascontiguousarray(ch["H_c_hat_R"], dtype=np.complex64)
    H_T_c64 = np.ascontiguousarray(ch["H_c_hat_T"], dtype=np.complex64)
    ctrl = FastSlotController(
        env, w_ris, w_bs, phase_bits=4,
        use_residual=bool(cfg["marl"].get("use_residual_policy", True)),
        residual_bound=float(cfg["marl"].get("residual_bound", 6.0)),
        residual_nu_base=float(cfg["marl"].get("residual_nu_base", -3.5)),
    )
    u_bs_blk = ctrl.compute_blind_u_bs(H_R_c64, H_T_c64)
    for _ in range(300):
        ctrl.run_slot(h_d_c64, H_R_c64, H_T_c64, u_bs=u_bs_blk)
    W_ref, al_ref, pT_ref, pR_ref = ctrl.run_slot(h_d_c64, H_R_c64, H_T_c64, u_bs=u_bs_blk)
    W_ref, al_ref = W_ref.copy(), al_ref.copy()
    t_crit_py = []
    T_blk = int(cfg["channel"]["T_blk_slots"])
    for it in range(1000):
        t0 = time.perf_counter()
        if (it % T_blk) == 0:
            u_bs_blk = ctrl.compute_blind_u_bs(H_R_c64, H_T_c64)
        ctrl.run_slot(h_d_c64, H_R_c64, H_T_c64, u_bs=u_bs_blk)
        t_crit_py.append((time.perf_counter() - t0) * 1000.0)
    t_crit_py_arr = np.asarray(t_crit_py, dtype=np.float64)

    c_lib = _load_c_slot_lib()
    c_backend_used = False
    c_parity_err = None
    t_c_nn_arr = None
    if c_lib is not None:
        m_r0, _keep0 = _pack_mlp2_c(w_ris[0])
        m_r1, _keep1 = _pack_mlp2_c(w_ris[1])
        m_bs, _keep2 = _pack_mlp2_c(w_bs)
        f_p = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        d_p = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        hd_r = np.ascontiguousarray(h_d_c64.real, dtype=np.float32)
        hd_i = np.ascontiguousarray(h_d_c64.imag, dtype=np.float32)
        hr_r = np.ascontiguousarray(H_R_c64.real, dtype=np.float32)
        hr_i = np.ascontiguousarray(H_R_c64.imag, dtype=np.float32)
        ht_r = np.ascontiguousarray(H_T_c64.real, dtype=np.float32)
        ht_i = np.ascontiguousarray(H_T_c64.imag, dtype=np.float32)
        ubs_r = np.empty((2, 2), dtype=np.float32)
        ubs_i = np.empty((2, 2), dtype=np.float32)
        W_r = np.empty((2, 2), dtype=np.float64)
        W_i = np.empty((2, 2), dtype=np.float64)
        al_c = np.empty((2, 2), dtype=np.float64)
        pT_r = np.empty((2, ctrl.N), dtype=np.float32)
        pT_i = np.empty((2, ctrl.N), dtype=np.float32)
        pR_r = np.empty((2, ctrl.N), dtype=np.float32)
        pR_i = np.empty((2, ctrl.N), dtype=np.float32)
        ql_r = np.ascontiguousarray(ctrl.q_lut.real, dtype=np.float32)
        ql_i = np.ascontiguousarray(ctrl.q_lut.imag, dtype=np.float32)

        c_lib.compute_blind_u_bs_c(ctrl.N, f_p(hr_r), f_p(hr_i), f_p(ht_r), f_p(ht_i), f_p(ubs_r), f_p(ubs_i))
        c_lib.run_slot_c(
            ctrl.N, float(ctrl.inv_sigma), float(ctrl.inv_sig2), float(ctrl.sigma2), float(ctrl.Pmax_w),
            float(ctrl.c0), float(ctrl.gam_min), float(ctrl.gam_fac),
            1 if ctrl.use_residual else 0, float(ctrl.residual_bound), float(ctrl.residual_nu_base),
            ctrl.q_levels, f_p(ql_r), f_p(ql_i),
            ctypes.byref(m_r0), ctypes.byref(m_r1), ctypes.byref(m_bs),
            f_p(hd_r), f_p(hd_i), f_p(hr_r), f_p(hr_i), f_p(ht_r), f_p(ht_i), f_p(ubs_r), f_p(ubs_i),
            d_p(W_r), d_p(W_i), d_p(al_c), f_p(pT_r), f_p(pT_i), f_p(pR_r), f_p(pR_i),
        )
        W_c = W_r + 1j * W_i
        c_parity_err = float(max(np.max(np.abs(W_c - W_ref)), np.max(np.abs(al_c - al_ref))))
        assert c_parity_err < 1e-3, f"C99 slot kernel parity mismatch: {c_parity_err}"

        # Measure C99 NN-only forward pass
        o_r0 = np.ascontiguousarray(ris_nps[0], dtype=np.float32)
        o_r1 = np.ascontiguousarray(ris_nps[1], dtype=np.float32)
        o_bs = np.ascontiguousarray(bs_np, dtype=np.float32)
        y_r0 = np.empty(7, dtype=np.float32)
        y_r1 = np.empty(7, dtype=np.float32)
        y_bs = np.empty(11, dtype=np.float32)
        for _ in range(500):
            c_lib.run_nn_only_c(
                ctypes.byref(m_r0), ctypes.byref(m_r1), ctypes.byref(m_bs),
                f_p(o_r0), f_p(o_r1), f_p(o_bs), f_p(y_r0), f_p(y_r1), f_p(y_bs),
            )
        t_c_nn = []
        for _ in range(5000):
            t0 = time.perf_counter()
            c_lib.run_nn_only_c(
                ctypes.byref(m_r0), ctypes.byref(m_r1), ctypes.byref(m_bs),
                f_p(o_r0), f_p(o_r1), f_p(o_bs), f_p(y_r0), f_p(y_r1), f_p(y_bs),
            )
            t_c_nn.append((time.perf_counter() - t0) * 1000.0)
        t_c_nn_arr = np.asarray(t_c_nn, dtype=np.float64)

        # Measure C99 full critical path (blind u_k updated once per T_blk=4 slots!)
        for _ in range(500):
            c_lib.run_slot_c(
                ctrl.N, float(ctrl.inv_sigma), float(ctrl.inv_sig2), float(ctrl.sigma2), float(ctrl.Pmax_w),
                float(ctrl.c0), float(ctrl.gam_min), float(ctrl.gam_fac),
                1 if ctrl.use_residual else 0, float(ctrl.residual_bound), float(ctrl.residual_nu_base),
                ctrl.q_levels, f_p(ql_r), f_p(ql_i),
                ctypes.byref(m_r0), ctypes.byref(m_r1), ctypes.byref(m_bs),
                f_p(hd_r), f_p(hd_i), f_p(hr_r), f_p(hr_i), f_p(ht_r), f_p(ht_i), f_p(ubs_r), f_p(ubs_i),
                d_p(W_r), d_p(W_i), d_p(al_c), f_p(pT_r), f_p(pT_i), f_p(pR_r), f_p(pR_i),
            )
        t_crit_c = []
        for it in range(5000):
            t0 = time.perf_counter()
            if (it % T_blk) == 0:
                c_lib.compute_blind_u_bs_c(ctrl.N, f_p(hr_r), f_p(hr_i), f_p(ht_r), f_p(ht_i), f_p(ubs_r), f_p(ubs_i))
            c_lib.run_slot_c(
                ctrl.N, float(ctrl.inv_sigma), float(ctrl.inv_sig2), float(ctrl.sigma2), float(ctrl.Pmax_w),
                float(ctrl.c0), float(ctrl.gam_min), float(ctrl.gam_fac),
                1 if ctrl.use_residual else 0, float(ctrl.residual_bound), float(ctrl.residual_nu_base),
                ctrl.q_levels, f_p(ql_r), f_p(ql_i),
                ctypes.byref(m_r0), ctypes.byref(m_r1), ctypes.byref(m_bs),
                f_p(hd_r), f_p(hd_i), f_p(hr_r), f_p(hr_i), f_p(ht_r), f_p(ht_i), f_p(ubs_r), f_p(ubs_i),
                d_p(W_r), d_p(W_i), d_p(al_c), f_p(pT_r), f_p(pT_i), f_p(pR_r), f_p(pR_i),
            )
            t_crit_c.append((time.perf_counter() - t0) * 1000.0)
        t_crit_arr = np.asarray(t_crit_c, dtype=np.float64)
        c_backend_used = True
    else:
        t_crit_arr = t_crit_py_arr

    # Actual CPU LMMSE linear channel estimation cost (1x per T_blk=4 slots -> amortized / 4!)
    lmmse_17_mean, lmmse_17_p99 = env.ch_model.benchmark_lmmse_estimation_ms("ts_17")
    lmmse_33_mean, lmmse_33_p99 = env.ch_model.benchmark_lmmse_estimation_ms("ts_33")

    # Off-critical-path asynchronous drift detectors: Per-UE Block-Diag Cardano W2 (PRIMARY!) vs Joint 12x12 W2 vs Diag-W2
    W = int(cfg["drift_detector"]["window_W"])
    reg_delta = float(cfg["drift_detector"]["reg_delta"])
    det_ue = BaseDriftDetector(window_W=W, threshold=3.0, reg_delta=reg_delta, metric="w2_blk_ue")
    det_full = BaseDriftDetector(window_W=W, threshold=3.2, reg_delta=reg_delta, metric="w2")
    det_diag = BaseDriftDetector(window_W=W, threshold=3.2, reg_delta=reg_delta, metric="w2_diag")
    for _ in range(2 * W):
        f = env.policy_invariant_features()
        det_ue.update(f, allow_trigger=False)
        det_full.update(f, allow_trigger=False)
        det_diag.update(f, allow_trigger=False)
        env._sample_current_slot(advance=True)
    t_w2_ue, t_w2_full, t_w2_diag = [], [], []
    for _ in range(1000):
        f = env.policy_invariant_features()
        t0 = time.perf_counter()
        det_ue.update(f, allow_trigger=False)
        t_w2_ue.append((time.perf_counter() - t0) * 1000.0)
        t0 = time.perf_counter()
        det_full.update(f, allow_trigger=False)
        t_w2_full.append((time.perf_counter() - t0) * 1000.0)
        t0 = time.perf_counter()
        det_diag.update(f, allow_trigger=False)
        t_w2_diag.append((time.perf_counter() - t0) * 1000.0)

    # Same-stack C-BLAS AO (BOTH 1-start and 5-start!) vs PyTorch Batched Multi-Start AO
    t_ao_blas_1, t_ao_blas_5 = [], []
    for _ in range(20):
        r1 = solve_ao_numpy_blas(ch, env.Pmax_w, env.ch_model.sigma2, env.ch_model.B_hz, ris_mode="star_coupled", n_outer=20, num_starts=1, u_bs_ris_unit=env.geom.u_bs_ris_unit)
        r5 = solve_ao_numpy_blas(ch, env.Pmax_w, env.ch_model.sigma2, env.ch_model.B_hz, ris_mode="star_coupled", n_outer=20, num_starts=5, u_bs_ris_unit=env.geom.u_bs_ris_unit)
        t_ao_blas_1.append(r1["solve_time_ms"])
        t_ao_blas_5.append(r5["solve_time_ms"])

    t_ao_pt_1, t_ao_pt_5 = [], []
    for i in range(5):
        r1 = solve_ao_clustered_noma(ch, env.Pmax_w, env.ch_model.sigma2, env.ch_model.B_hz, ris_mode="star_coupled", num_starts=1, num_iters=60, seed=i, u_bs_ris_unit=env.geom.u_bs_ris_unit)
        r5 = solve_ao_clustered_noma(ch, env.Pmax_w, env.ch_model.sigma2, env.ch_model.B_hz, ris_mode="star_coupled", num_starts=5, num_iters=80, seed=i, u_bs_ris_unit=env.geom.u_bs_ris_unit)
        t_ao_pt_1.append(r1["solve_time_ms"])
        t_ao_pt_5.append(r5["solve_time_ms"])

    # Async background-thread Fisher consolidation (Actor-Critic vs Actor-Only) + PPO training cost
    for _ in range(150):
        tr.consolidator.D_prev.add(CleanTransition(bs_obs=obs["bs"], ris_obs=obs["ris"], state=state))
    _, spawn_ao_ms = tr.consolidator.consolidate_async()
    tr.consolidator.join_async()
    bg_fisher_ao_ms = tr.consolidator.last_async_fisher_ms

    tr_ac = MAPPOTrainer(cfg, env, method="continual_mappo", lambda_critic_override=1666.67, seed=42)
    for _ in range(150):
        tr_ac.consolidator.D_prev.add(CleanTransition(bs_obs=obs["bs"], ris_obs=obs["ris"], state=state))
    _, spawn_ac_ms = tr_ac.consolidator.consolidate_async()
    tr_ac.consolidator.join_async()
    bg_fisher_ac_ms = tr_ac.consolidator.last_async_fisher_ms

    t_ep0 = time.perf_counter()
    tr.run_sequence(["T_A"], episodes_per_phase=5, continuous_crossing=False, eval_all_regimes_at_end=False)
    ppo_train_ms_per_ep = (time.perf_counter() - t_ep0) * 1000.0 / 5.0

    # Control link (100 Mbps Ethernet: 4-bit dom phase + 1-bit sec sign = 5 bits/el + 8-bit panel beta header)
    control_link = {}
    for N_val in (32, 64, 128):
        raw_bits = env.K * (N_val * 5 + 8)
        framed_bits = int(round(raw_bits * 1.25))
        control_link[f"N{N_val}"] = {
            "raw_bits": raw_bits,
            "framed_bits": framed_bits,
            "latency_us_100mbps": framed_bits / 100.0,
        }

    sym_us = 500.0 / 56.0
    pilot_17_ms = (17 * sym_us) / 1000.0
    pilot_33_ms = (33 * sym_us) / 1000.0
    link_ms = control_link[f"N{N_def}"]["latency_us_100mbps"] / 1000.0
    pin_switch_ms = 0.005
    lmmse_amort_ms = lmmse_17_mean / T_blk

    e2e_samples_ms = t_crit_arr + lmmse_amort_ms + link_ms + pin_switch_ms
    e2e_critical_mean_ms = float(np.mean(e2e_samples_ms))
    e2e_critical_p99_ms = float(np.percentile(e2e_samples_ms, 99))
    deadline_miss_rate = float(np.mean(e2e_samples_ms > 0.50))

    # Simulate exact fallback rate impact of deadline misses (holding previous slot -> 2-slot Bessel aging on missed fraction!)
    env_fb = MultiStarRisEnv(cfg, N=N_def, ris_mode="star_coupled", pilot_mode_srs="ts_17", aging_model="bessel", seed=42)
    tr_fb = MAPPOTrainer(cfg, env_fb, method="continual_mappo", seed=42)
    tr_fb.run_sequence(["T_B"], episodes_per_phase=20, continuous_crossing=False, eval_all_regimes_at_end=False)
    r_lag1 = tr_fb.evaluate_heldout("T_B", eval_seed=9142, n_episodes=4, lag_slots_override=1)["mean_rate"]
    r_lag2 = tr_fb.evaluate_heldout("T_B", eval_seed=9142, n_episodes=4, lag_slots_override=2)["mean_rate"]
    fallback_loss_pct = float(deadline_miss_rate * max(r_lag1 - r_lag2, 0.0) / max(r_lag1, 1e-6) * 100.0)

    out = {
        "hardware": {
            "cpu_model": _cpu_brand_string(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "num_threads": 1,
        },
        "param_counts": pc,
        "obs_dims": {"bs": env.bs_obs_dim, "ris": env.ris_obs_dim, "state": env.state_dim},
        "act_dims": {"bs": env.bs_act_dim, "ris": env.ris_act_dim},
        "memory": {
            "ewc_1anchor_mb": ewc_1anchor_bytes / 1e6,
            "ewc_6anchor_mb": ewc_6anchor_bytes / 1e6,
            "ewc_6anchor_actor_only_mb": ewc_6anchor_actor_only_bytes / 1e6,
            "dprev_mb": dprev_bytes / 1e6,
            "total_continual_6anchor_mb": (ewc_6anchor_bytes + dprev_bytes) / 1e6,
            "total_actor_only_6anchor_mb": (ewc_6anchor_actor_only_bytes + dprev_bytes) / 1e6,
            "clear_replay_5000_mb": clear_bytes / 1e6,
            "bs_deploy_kb": pc["bs_actor"] * bytes_fp32 / 1e3,
            "ris_deploy_kb": pc["ris_actor_each"] * bytes_fp32 / 1e3,
        },
        "latency_ms": {
            "critical_path_backend": "c99_compiled" if c_backend_used else "numpy_blas",
            "c99_parity_max_err": c_parity_err,
            "pytorch_nn_mean": float(np.mean(t_pt)),
            "pytorch_nn_p99": float(np.percentile(t_pt, 99)),
            "blas_nn_mean": float(np.mean(t_c_nn_arr)) if t_c_nn_arr is not None else float(np.mean(t_blas_nn)),
            "blas_nn_p99": float(np.percentile(t_c_nn_arr, 99)) if t_c_nn_arr is not None else float(np.percentile(t_blas_nn, 99)),
            "numpy_blas_nn_mean": float(np.mean(t_blas_nn)),
            "numpy_blas_critical_path_mean": float(np.mean(t_crit_py_arr)),
            "features_heur_rzf_cophasing_mean": float(
                max(0.0, np.mean(t_crit_arr) - (np.mean(t_c_nn_arr) if t_c_nn_arr is not None else np.mean(t_blas_nn)))
            ),
            "critical_path_compute_mean": float(np.mean(t_crit_arr)),
            "critical_path_compute_p99": float(np.percentile(t_crit_arr, 99)),
            "lmmse_17_per_block_mean": lmmse_17_mean,
            "lmmse_17_amortized_slot_mean": lmmse_amort_ms,
            "lmmse_33_per_block_mean": lmmse_33_mean,
            "control_link_100mbps_N64_ms": link_ms,
            "pin_switching_ms": pin_switch_ms,
            "e2e_critical_path_mean_ms": e2e_critical_mean_ms,
            "e2e_critical_path_p99_ms": e2e_critical_p99_ms,
            "deadline_miss_rate_0p5ms": deadline_miss_rate,
            "deadline_miss_fallback_loss_pct": fallback_loss_pct,
            "w2_blk_ue_async_mean": float(np.mean(t_w2_ue)),
            "w2_blk_ue_async_p99": float(np.percentile(t_w2_ue, 99)),
            "w2_full_12x12_async_mean": float(np.mean(t_w2_full)),
            "w2_diag_mean": float(np.mean(t_w2_diag)),
            "pilot_17_burst_ms": pilot_17_ms,
            "pilot_17_amortized_slot_ms": pilot_17_ms / T_blk,
            "pilot_33_burst_ms": pilot_33_ms,
            "ao_blas_1start_mean": float(np.mean(t_ao_blas_1)),
            "ao_blas_5start_mean": float(np.mean(t_ao_blas_5)),
            "ao_pytorch_1start_mean": float(np.mean(t_ao_pt_1)),
            "ao_pytorch_5start_mean": float(np.mean(t_ao_pt_5)),
            "speedup_e2e_vs_ao_blas_1start": float(np.mean(t_ao_blas_1) / max(e2e_critical_mean_ms, 1e-6)),
            "speedup_e2e_vs_ao_blas_5start": float(np.mean(t_ao_blas_5) / max(e2e_critical_mean_ms, 1e-6)),
            "async_fisher_ac_spawn_ms": float(spawn_ac_ms),
            "async_fisher_ac_bg_ms": float(bg_fisher_ac_ms),
            "async_fisher_ao_spawn_ms": float(spawn_ao_ms),
            "async_fisher_ao_bg_ms": float(bg_fisher_ao_ms),
            "ppo_train_background_ms_per_ep": float(ppo_train_ms_per_ep),
            "fits_0p5ms_slot_budget": bool(e2e_critical_mean_ms < 0.50),
            "fits_0p5ms_p99_budget": bool(e2e_critical_p99_ms < 0.50),
        },
        "control_link_100mbps": control_link,
    }
    out_p = RESULTS_DIR / "latency_memory.json"
    tmp = out_p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out, indent=2), encoding="utf-8")
    os.replace(tmp, out_p)
    try:
        from scripts.drive_sync import sync_file
        sync_file(out_p, "results")
    except Exception:
        pass
    print(json.dumps(out, indent=2), flush=True)
    return out


def main():
    with open(ROOT / "configs" / "default.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    benchmark_all(cfg)


if __name__ == "__main__":
    main()
