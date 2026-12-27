"""Channel-Model-Grounded 28 GHz Multi-STAR-RIS Indoor Channel Model (v4).

Key v4 physical upgrades:
  1) Mode-Switched TS-Pilot / ES-Data Protocol (Wu et al., IEEE CL 2022, doi: 10.1109/LCOMM.2021.3139198):
       - Symbol 0: RIS off -> direct MMSE h_d_hat (1 symbol).
       - Symbols 1..K*N_g: pure-R orthogonal DFT Psi_R (beta^R=1, beta^T=0) -> full-aperture H_c_hat_R
         with ZERO 3 dB ES pilot-splitting loss!
       - Symbols K*N_g+1..2*K*N_g: pure-T orthogonal DFT Psi_T (beta^T=1, beta^R=0) -> full-aperture H_c_hat_T
         with ZERO 3 dB ES pilot-splitting loss!
       - Total tau_p = 2*K*N_g + 1: N_g=4/face -> 17 symbols (eta_p = 7.59%, rank-8 identifiable per face!);
         N_g=8/face -> 33 symbols (eta_p = 14.73%) for BOTH full-res STAR-RIS & side-by-side 180-deg RIS!
  2) Distinct srs_bw_hz (B_SRS = 10 MHz) vs carrier bandwidth (B = 200 MHz); block flat-fading + 16-subband OFDM.
  3) Physically regular cos(theta_dep) at x = 10: applied strictly to specular LoS, with floor 0.25 on scattered NLoS.
  4) Explicit toggleable self-blocking mode: "los_only" (3GPP Cl. 7.6.4.1 specular cone, default) vs "full_link" ablation.
  5) Exact ITU-R P.2040-4 (Sep. 2025) Fresnel dielectric slab transmission loss (concrete eps_r'=5.24, sigma_c=0.626 S/m)
     + 3GPP TR 38.901 Table 7.3-1 directional BS element pattern (8 dBi max) + Gudmundson spatial shadow fading.
  6) Exact CPU LMMSE estimation benchmark helper for honest end-to-end latency accounting.
"""

from __future__ import annotations

import cmath
import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.special import j0

from .geometry import IndoorGeometry, WallHit

EPS0 = 8.8541878128e-12


def itur_fresnel_wall_loss_db(
    fc_ghz: float,
    cos_inc: float,
    material: str = "concrete",
    thickness_m: float = 0.10,
    materials_dict: Optional[dict] = None,
) -> float:
    """Exact ITU-R P.2040-4 single-layer dielectric slab Fresnel transmission loss (TE/TM avg, dB)."""
    default_mats = {
        "concrete": {"a": 5.24, "b": 0.0, "c": 0.0462, "d": 0.7822},
        "plasterboard": {"a": 2.73, "b": 0.0, "c": 0.0085, "d": 0.9395},
        "brick": {"a": 3.91, "b": 0.0, "c": 0.0238, "d": 0.1600},
    }
    m = (materials_dict or default_mats)[material]
    f_hz = fc_ghz * 1.0e9
    lam = 3.0e8 / f_hz
    eps_r = float(m["a"]) * (fc_ghz ** float(m["b"]))
    sigma_s = float(m["c"]) * (fc_ghz ** float(m["d"]))
    eps_i = sigma_s / (2.0 * math.pi * f_hz * EPS0)
    erc = complex(eps_r, -eps_i)

    ct = float(np.clip(cos_inc, 0.05, 1.0))
    st2 = max(1.0 - ct * ct, 0.0)
    sq = cmath.sqrt(erc - st2)
    q = (2.0 * math.pi * thickness_m / lam) * sq
    e_jq = cmath.exp(-1j * q)
    e_2jq = e_jq * e_jq

    r_te = (ct - sq) / (ct + sq)
    r_tm = (erc * ct - sq) / (erc * ct + sq)
    t_te = ((1.0 - r_te * r_te) * e_jq) / (1.0 - (r_te * r_te) * e_2jq)
    t_tm = ((1.0 - r_tm * r_tm) * e_jq) / (1.0 - (r_tm * r_tm) * e_2jq)
    tau = 0.5 * (abs(t_te) ** 2 + abs(t_tm) ** 2)
    return float(-10.0 * math.log10(max(tau, 1e-30)))


def build_upa_spatial_correlation(ny: int, nz: int, rho: float) -> Tuple[np.ndarray, np.ndarray]:
    idx_y = np.arange(ny, dtype=np.float64)
    idx_z = np.arange(nz, dtype=np.float64)
    Ry = rho ** np.abs(idx_y[:, None] - idx_y[None, :])
    Rz = rho ** np.abs(idx_z[:, None] - idx_z[None, :])
    R = np.kron(Ry, Rz)
    evals, evecs = np.linalg.eigh(R)
    evals = np.maximum(evals, 1e-12)
    R_sqrt = (evecs * np.sqrt(evals)[None, :]) @ evecs.T
    return R, R_sqrt


class ChannelModel:
    """28 GHz Multi-STAR-RIS Indoor Channel Model (v4)."""

    def __init__(
        self,
        geom: IndoorGeometry,
        cfg: dict,
        N: int,
        rng: np.random.Generator,
        velocity_mps: Optional[float] = None,
        self_block_loss_db: Optional[float] = None,
        self_blocking_mode: str = "los_only",  # "los_only" (3GPP Cl. 7.6.4.1 default) or "full_link" ablation
        wall_loss_override_db: Optional[float] = None,
        wall_material: Optional[str] = None,
        wall_thickness_m: Optional[float] = None,
        insertion_loss_db: Optional[float] = None,
    ):
        self.geom = geom
        self.cfg = cfg
        self.N = int(N)
        self.rng = rng
        self.self_blocking_mode = str(self_blocking_mode)

        sys_cfg = cfg["system"]
        ch_cfg = cfg["channel"]

        self.fc_ghz: float = float(sys_cfg["fc_ghz"])
        self.B_hz: float = float(sys_cfg["bandwidth_hz"])
        self.B_srs_hz: float = float(sys_cfg.get("srs_bw_hz", sys_cfg.get("coherence_bw_hz", 10.0e6)))
        self.scs_hz: float = float(sys_cfg.get("subcarrier_spacing_hz", 120.0e3))
        self.N0_dbm_hz: float = float(sys_cfg["N0_dbm_hz"])
        self.NF_ue_db: float = float(sys_cfg.get("noise_figure_ue_db", 7.0))
        self.NF_bs_db: float = float(sys_cfg.get("noise_figure_bs_db", 5.0))
        self.P_ue_srs_dbm: float = float(sys_cfg.get("P_ue_srs_dbm", 23.0))

        self.sigma2_dbm: float = self.N0_dbm_hz + self.NF_ue_db + 10.0 * math.log10(self.B_hz)
        self.sigma2: float = 10.0 ** ((self.sigma2_dbm - 30.0) / 10.0)
        self.sigma: float = math.sqrt(self.sigma2)

        self.G_bs_dbi: float = float(sys_cfg["G_bs_dbi"])
        self.G_ue_dbi: float = float(sys_cfg["G_ue_dbi"])
        self.G_ue_lin: float = 10.0 ** (self.G_ue_dbi / 10.0)
        self.G_cell: float = float(sys_cfg["G_cell_linear"])

        self.wall_material: str = str(wall_material if wall_material is not None else ch_cfg["wall_material"])
        self.wall_thickness_m: float = float(wall_thickness_m if wall_thickness_m is not None else ch_cfg["wall_thickness_m"])
        self.itur_materials: dict = dict(ch_cfg["itur_materials"])
        wl_ov = ch_cfg.get("wall_loss_override_db", None) if wall_loss_override_db is None else wall_loss_override_db
        self.wall_loss_override_db: Optional[float] = None if wl_ov is None else float(wl_ov)

        self.sigma_sf_db: float = float(ch_cfg["sigma_sf_los_db"])
        self.d_cor_sf_m: float = float(ch_cfg["d_cor_sf_m"])
        self.self_block_loss_db: float = float(
            self_block_loss_db if self_block_loss_db is not None else ch_cfg["self_block_loss_db"]
        )
        self.sb_phi_c: float = float(ch_cfg["self_block_phi_center_deg"])
        self.sb_phi_span: float = float(ch_cfg["self_block_phi_span_deg"])
        self.sb_theta_c: float = float(ch_cfg["self_block_theta_center_deg"])
        self.sb_theta_span: float = float(ch_cfg["self_block_theta_span_deg"])
        self.insertion_loss_db: float = float(
            insertion_loss_db if insertion_loss_db is not None else ch_cfg.get("insertion_loss_db", 0.0)
        )

        # T_D same-room asymmetric metallic shutter blockage parameters (zero chi flip!)
        td_r = ch_cfg.get("shutter_td_ris_loss_db", [10.0, 4.0, 10.0, 4.0])
        td_d = ch_cfg.get("shutter_td_dir_loss_db", [22.0, 12.0, 22.0, 12.0])
        self.shutter_td_ris_db: np.ndarray = np.asarray(td_r if isinstance(td_r, list) else [td_r, 0.0, td_r, 0.0], dtype=np.float64)
        self.shutter_td_dir_db: np.ndarray = np.asarray(td_d if isinstance(td_d, list) else [td_d, 0.0, td_d, 0.0], dtype=np.float64)
        self.extra_direct_block_db: np.ndarray = np.zeros(geom.U_ues, dtype=np.float64)
        self.extra_ris_block_db: np.ndarray = np.zeros((geom.K_ris, geom.U_ues), dtype=np.float64)

        self.K_br_lin: float = 10.0 ** (float(ch_cfg["K_rician_bs_ris_db"]) / 10.0)
        self.K_dir_lin: float = 10.0 ** (float(ch_cfg.get("K_rician_direct_db", 6.0)) / 10.0)
        self.K_ru_lin: float = 10.0 ** (float(ch_cfg["K_rician_ris_ue_db"]) / 10.0)
        self.spatial_corr_rho: float = float(ch_cfg["spatial_corr_rho"])

        self.v_mps: float = float(velocity_mps if velocity_mps is not None else ch_cfg["velocity_mps"])
        self.dt: float = float(ch_cfg["slot_duration_s"])
        self.ofdm_sym_per_slot: int = int(ch_cfg["ofdm_symbols_per_slot"])
        self.Ng: int = int(ch_cfg.get("Ng_subarrays", 4))
        self.Ng_full: int = int(ch_cfg.get("Ng_subarrays_full", 8))
        self.T_blk: int = int(ch_cfg["T_blk_slots"])
        self.pipeline_lag: int = int(ch_cfg["pipeline_lag_slots"])
        self.sic_residual_coeff: float = float(ch_cfg["sic_residual_coeff"])
        self.rms_delay_spread_ns: float = float(ch_cfg.get("rms_delay_spread_ns", 30.0))

        self.f_D: float = self.v_mps / self.geom.wavelength
        self.rho_aging: float = float(j0(2.0 * np.pi * self.f_D * self.dt))

        ny, nz = geom.upa_dims(self.N)
        self.ny, self.nz = ny, nz
        self.R_ris, self.R_ris_sqrt = build_upa_spatial_correlation(ny, nz, self.spatial_corr_rho)
        self.R_ris_sqrt_T = np.ascontiguousarray(self.R_ris_sqrt.T)

        # Precompute tile subarray aggregation matrices for fast LMMSE NMSE lookup!
        self._lmmse_cache: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

        iy_grid, iz_grid = np.meshgrid(np.arange(ny, dtype=np.float64), np.arange(nz, dtype=np.float64), indexing="ij")
        self._upa_iy = iy_grid.reshape(-1)
        self._upa_iz = iz_grid.reshape(-1)
        self._bs_m = np.arange(geom.Mt_bs, dtype=np.float64)
        self._fresnel_cos_grid = np.linspace(0.05, 1.0, 201)
        self._fresnel_lut_cache: Dict[float, np.ndarray] = {}
        for thk in (self.wall_thickness_m, getattr(geom, "corr_wall_thick_m", self.wall_thickness_m)):
            self._fresnel_lut_cache[round(float(thk), 4)] = np.array(
                [
                    itur_fresnel_wall_loss_db(
                        self.fc_ghz, float(c), material=self.wall_material,
                        thickness_m=float(thk), materials_dict=self.itur_materials,
                    )
                    for c in self._fresnel_cos_grid
                ],
                dtype=np.float64,
            )

        self.dx_dy: float = self.geom.d_elem ** 2
        self.zeta_G: np.ndarray = np.zeros(geom.K_ris, dtype=np.float64)
        self.G_los: np.ndarray = np.zeros((geom.K_ris, self.N, geom.Mt_bs), dtype=np.complex128)
        self.G_k: np.ndarray = np.zeros((geom.K_ris, self.N, geom.Mt_bs), dtype=np.complex128)
        self._init_bs_ris_channels()

        self.z_d: np.ndarray = self._complex_normal((geom.U_ues, geom.Mt_bs))
        self.z_r: np.ndarray = self._complex_normal((geom.K_ris, geom.U_ues, self.N))
        self.sf_direct_db: np.ndarray = self.rng.normal(0.0, self.sigma_sf_db, size=geom.U_ues)
        self.sf_ris_db: np.ndarray = self.rng.normal(0.0, self.sigma_sf_db, size=(geom.K_ris, geom.U_ues))
        self._last_ue_pos: Optional[np.ndarray] = None
        self._geom_cache_pos: Optional[np.ndarray] = None
        self._geom_cache_lg: Optional[dict] = None
        self._geom_cache_wall_d: Optional[np.ndarray] = None
        self._geom_cache_wall_r: Optional[np.ndarray] = None

    def _get_lmmse_mats(self, ng_eff: int, n_active: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        key = (ng_eff, n_active)
        if key not in self._lmmse_cache:
            # 2D spatially contiguous UPA tile partitioning for correlated subarrays!
            ny_act, nz_act = self.geom.upa_dims(n_active)
            # Factor ng_eff into (gy, gz) tiles matching UPA aspect ratio
            best_g = (1, ng_eff)
            best_diff = 1e9
            for gy in range(1, ng_eff + 1):
                if ng_eff % gy == 0:
                    gz = ng_eff // gy
                    if ny_act % gy == 0 and nz_act % gz == 0:
                        diff = abs((ny_act / gy) - (nz_act / gz))
                        if diff < best_diff:
                            best_diff = diff
                            best_g = (gy, gz)
            gy, gz = best_g
            ty, tz = ny_act // gy, nz_act // gz
            P_sub = np.zeros((ng_eff, n_active), dtype=np.float64)
            if gy * gz == ng_eff and ny_act % gy == 0 and nz_act % gz == 0:
                g_idx = 0
                for iy_b in range(gy):
                    for iz_b in range(gz):
                        for dy in range(ty):
                            for dz in range(tz):
                                n_i = (iy_b * ty + dy) * nz_act + (iz_b * tz + dz)
                                P_sub[g_idx, n_i] = 1.0
                        g_idx += 1
            else:
                tile_sz = max(n_active // ng_eff, 1)
                for g in range(ng_eff):
                    P_sub[g, g * tile_sz : (g + 1) * tile_sz] = 1.0
            R_act = self.R_ris[:n_active, :n_active]
            C_nlos = R_act / (self.K_ru_lin + 1.0)
            PC = P_sub @ C_nlos
            PCP = PC @ P_sub.T
            # Eigendecompose PCP once -> O(ng_eff) closed-form trace(C_err) with ZERO per-call np.linalg.solve!
            ev_pcp, U_pcp = np.linalg.eigh(0.5 * (PCP + PCP.T))
            ev_pcp = np.maximum(ev_pcp, 0.0)
            # trace(PC^T (PCP + v I)^{-1} PC) = sum_i ||(U^T PC)_i||^2 / (ev_i + v)
            proj_sq = np.sum((U_pcp.T @ PC) ** 2, axis=1)
            self._lmmse_cache[key] = (P_sub, C_nlos, ev_pcp, proj_sq)
        return self._lmmse_cache[key]

    def set_shutter_regime(self, active: bool) -> None:
        """Enable/disable T_D same-room asymmetric metallic shutter in R1/R3 (zero chi flip!)."""
        self.extra_direct_block_db[:] = 0.0
        self.extra_ris_block_db[:, :] = 0.0
        if active:
            self.extra_direct_block_db[:] = self.shutter_td_dir_db
            self.extra_ris_block_db[:, :] = self.shutter_td_ris_db[None, :]

    def _complex_normal(self, shape) -> np.ndarray:
        return (self.rng.standard_normal(shape) + 1j * self.rng.standard_normal(shape)) / math.sqrt(2.0)

    def wall_loss_for_hits_db(self, hits: List[WallHit]) -> float:
        if not hits:
            return 0.0
        if self.wall_loss_override_db is not None:
            return float(len(hits) * self.wall_loss_override_db)
        total = 0.0
        for h in hits:
            thk_key = round(float(h.thickness_m), 4)
            lut = self._fresnel_lut_cache.get(thk_key)
            if lut is None:
                lut = self._fresnel_lut_cache[round(float(self.wall_thickness_m), 4)]
            total += float(np.interp(h.cos_inc, self._fresnel_cos_grid, lut))
        return float(total)

    def _init_bs_ris_channels(self) -> None:
        K_br = self.K_br_lin
        w_los = math.sqrt(K_br / (K_br + 1.0))
        w_nlos = math.sqrt(1.0 / (K_br + 1.0))
        for k in range(self.geom.K_ris):
            d1 = self.geom.d_bs_ris[k]
            cos_inc = self.geom.cos_inc[k]
            g_bs_lin_k = 10.0 ** (self.geom.g_bs_to_ris_dbi[k] / 10.0)
            wall_db = self.wall_loss_for_hits_db(self.geom.wall_hits_bs_ris[k])
            self.zeta_G[k] = (
                (g_bs_lin_k * self.dx_dy * cos_inc)
                / (4.0 * math.pi * (d1 ** 2))
                * (10.0 ** (-wall_db / 10.0))
            )
            a_ris = self.geom.steering_ris_upa(self.N, self.geom.az_aoa_ris[k], self.geom.el_aoa_ris[k])
            a_bs = self.geom.steering_bs_ula(math.sin(self.geom.theta_aod_bs[k]))
            prop_phase = np.exp(-1j * 2.0 * np.pi * d1 / self.geom.wavelength)
            G_los_unit = prop_phase * np.outer(a_ris, a_bs.conj())
            G_nlos_corr = self.R_ris_sqrt @ self._complex_normal((self.N, self.geom.Mt_bs))
            self.G_los[k] = G_los_unit
            self.G_k[k] = math.sqrt(self.zeta_G[k]) * (w_los * G_los_unit + w_nlos * G_nlos_corr)

    def reset_fading(self) -> None:
        self.z_d = self._complex_normal((self.geom.U_ues, self.geom.Mt_bs))
        self.z_r = self._complex_normal((self.geom.K_ris, self.geom.U_ues, self.N))
        self.sf_direct_db = self.rng.normal(0.0, self.sigma_sf_db, size=self.geom.U_ues)
        self.sf_ris_db = self.rng.normal(0.0, self.sigma_sf_db, size=(self.geom.K_ris, self.geom.U_ues))
        self._last_ue_pos = None

    def step_fading(self, dt_override_s: Optional[float] = None) -> None:
        dt_eff = self.dt if dt_override_s is None else float(dt_override_s)
        rho = float(np.clip(j0(2.0 * np.pi * self.f_D * dt_eff), -0.999, 0.999))
        innov = math.sqrt(max(1.0 - rho * rho, 0.0))
        self.z_d = rho * self.z_d + innov * self._complex_normal(self.z_d.shape)
        self.z_r = rho * self.z_r + innov * self._complex_normal(self.z_r.shape)

    def _update_shadow_fading(self, p_ues: np.ndarray) -> None:
        if self._last_ue_pos is None or self.sigma_sf_db <= 0.0:
            self._last_ue_pos = p_ues.copy()
            return
        diff = p_ues - self._last_ue_pos
        disp = np.sqrt(np.sum(diff * diff, axis=1))
        if np.any(disp > 1e-9):
            alpha = np.exp(-disp / max(self.d_cor_sf_m, 1e-3))
            innov = np.sqrt(np.maximum(1.0 - alpha * alpha, 0.0)) * self.sigma_sf_db
            self.sf_direct_db = alpha * self.sf_direct_db + innov * self.rng.standard_normal(self.geom.U_ues)
            self.sf_ris_db = alpha[None, :] * self.sf_ris_db + innov[None, :] * self.rng.standard_normal((self.geom.K_ris, self.geom.U_ues))
        self._last_ue_pos = p_ues.copy()

    def _self_blocking_loss_db_vec(self, az_rad: np.ndarray, zen_rad: np.ndarray, ue_heading_rad: np.ndarray) -> np.ndarray:
        if self.self_block_loss_db <= 0.0:
            return np.zeros_like(az_rad, dtype=np.float64)
        phi_lcs = np.degrees(az_rad - ue_heading_rad) % 360.0
        theta_lcs = np.degrees(zen_rad)
        dphi = np.abs(((phi_lcs - self.sb_phi_c + 180.0) % 360.0) - 180.0)
        dtheta = np.abs(theta_lcs - self.sb_theta_c)
        hit = (dphi < 0.5 * self.sb_phi_span) & (dtheta < 0.5 * self.sb_theta_span)
        return np.where(hit, self.self_block_loss_db, 0.0)

    def _self_blocking_loss_db(self, az_ray_rad: float, zen_ray_rad: float, ue_heading_rad: float) -> float:
        if self.self_block_loss_db <= 0.0:
            return 0.0
        phi_lcs = (math.degrees(az_ray_rad - ue_heading_rad)) % 360.0
        theta_lcs = math.degrees(zen_ray_rad)
        dphi = abs(((phi_lcs - self.sb_phi_c + 180.0) % 360.0) - 180.0)
        dtheta = abs(theta_lcs - self.sb_theta_c)
        if dphi < 0.5 * self.sb_phi_span and dtheta < 0.5 * self.sb_theta_span:
            return self.self_block_loss_db
        return 0.0

    def direct_path_gain(
        self,
        d: np.ndarray,
        g_bs_ue_dbi: np.ndarray,
        wall_losses_db: np.ndarray,
        sb_losses_db: np.ndarray,
    ) -> np.ndarray:
        """Consistent Friis 20*log10(d) + directional 3GPP BS gain + ITU-R Fresnel + L_sh,d,u + self-blocking."""
        pl_db = (
            32.45
            + 20.0 * np.log10(self.fc_ghz)
            + 20.0 * np.log10(np.maximum(d, self.geom.d_min))
            + wall_losses_db
            + sb_losses_db
            + self.extra_direct_block_db
            + self.sf_direct_db
            - g_bs_ue_dbi
            - self.G_ue_dbi
        )
        return 10.0 ** (-pl_db / 10.0)

    def ris_ue_path_gain(
        self,
        d_r: np.ndarray,
        cos_dep: np.ndarray,
        wall_losses_db: np.ndarray,
        sb_losses_db: np.ndarray,
    ) -> np.ndarray:
        lam = self.geom.wavelength
        base = (self.G_ue_lin * self.G_cell * (lam ** 2) * cos_dep) / (16.0 * (math.pi ** 2) * (d_r ** 2))
        total_loss_db = wall_losses_db + sb_losses_db + self.extra_ris_block_db + self.sf_ris_db + self.insertion_loss_db
        return base * (10.0 ** (-total_loss_db / 10.0))

    def ul_srs_link_nmse(
        self,
        zeta_d: np.ndarray,
        zeta_r: np.ndarray,
        ris_mode: str = "star_coupled",
        pilot_mode: str = "ts_17",
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
        """Mode-Switched TS-Pilot / ES-Data LMMSE NMSE (Wu et al., IEEE CL 2022).

        Pilot modes:
          - "ts_17" (PRIMARY, alias "es_17"): N_g=4 subarrays/face, pure-R Psi_R (8 sym) + pure-T Psi_T (8 sym) + 1 direct = 17 sym.
            Full N-element aperture & ZERO 3 dB ES pilot-splitting loss, rank-8 identifiable per face!
          - "ts_33": N_g=8 subarrays/face, pure-R (16 sym) + pure-T (16 sym) + 1 direct = 33 sym (full resolution).
          - "conv_fair_17": Side-by-side 180-deg RIS (N/2 per half-panel), N_g=4 per half-panel -> 17 sym.
          - "conv_full_33": Side-by-side 180-deg RIS (N/2 per half-panel), N_g=8 per half-panel -> 33 sym.
        """
        # Comb-4 FDM SRS across B_SRS = 10 MHz (4 UEs orthogonally multiplexed across subcarriers!)
        p_sub_dbm = self.P_ue_srs_dbm + 10.0 * math.log10(self.B_srs_hz / self.B_hz)
        noise_sym_dbm = self.N0_dbm_hz + self.NF_bs_db + 10.0 * math.log10(self.scs_hz)
        snr_1sym_base = 10.0 ** ((p_sub_dbm - noise_sym_dbm) / 10.0)

        snr_p_d = snr_1sym_base * zeta_d
        sigma_e2_d = 1.0 / (1.0 + snr_p_d)

        K = self.geom.K_ris
        if pilot_mode in ("ts_17", "es_17"):
            ng_eff = min(self.Ng, self.N)
            n_active = self.N
            split_factor = 1.0  # Mode-Switched TS-Pilot: pure-R then pure-T -> ZERO 3 dB ES splitting loss!
            n_dft_sym = K * ng_eff  # 8 symbols per face (rank-8 orthogonal DFT Psi_R / Psi_T)
        elif pilot_mode == "ts_33":
            ng_eff = min(self.Ng_full, self.N)
            n_active = self.N
            split_factor = 1.0
            n_dft_sym = K * ng_eff  # 16 symbols per face -> 33 total
        elif pilot_mode == "conv_fair_17":
            n_active = self.N // 2
            ng_eff = min(self.Ng, n_active)
            split_factor = 1.0
            n_dft_sym = K * ng_eff  # 8 symbols per half-panel -> 17 total
        elif pilot_mode == "conv_full_33":
            n_active = self.N // 2
            ng_eff = min(self.Ng_full, n_active)
            split_factor = 1.0
            n_dft_sym = K * ng_eff  # 16 symbols per half-panel -> 33 total
        else:
            raise ValueError(f"Unknown pilot_mode: {pilot_mode}")

        _, C_nlos, ev_pcp, proj_sq = self._get_lmmse_mats(ng_eff, n_active)
        tr_cnlos = float(np.trace(C_nlos))
        tile_sz = max(n_active // ng_eff, 1)

        U = self.geom.U_ues
        sigma_e2_r = np.zeros((K, U), dtype=np.float64)
        snr_p_r_db_list = []

        for k in range(K):
            for u in range(U):
                snr_elem = snr_1sym_base * self.zeta_G[k] * zeta_r[k, u] * self.geom.Mt_bs * n_dft_sym * split_factor
                snr_sub = snr_elem * tile_sz
                snr_p_r_db_list.append(10.0 * math.log10(max(snr_sub, 1e-12)))
                noise_var = 1.0 / max(snr_elem, 1e-12)
                tr_err = tr_cnlos - float(np.sum(proj_sq / (ev_pcp + noise_var)))
                nmse_nlos = max(tr_err, 0.0) / n_active
                nmse_los = (self.K_ru_lin / (self.K_ru_lin + 1.0)) * min(2.0 / max(n_active * snr_elem, 1e-12), 1.0)
                sigma_e2_r[k, u] = float(np.clip(nmse_nlos + nmse_los, 1e-6, 0.99))

        return sigma_e2_d, sigma_e2_r, {
            "mean_snr_p_d_db": float(np.mean(10.0 * np.log10(np.maximum(snr_p_d, 1e-12)))),
            "mean_snr_p_r_db": float(np.mean(snr_p_r_db_list)),
            "mean_sigma_e2_d": float(np.mean(sigma_e2_d)),
            "mean_sigma_e2_r": float(np.mean(sigma_e2_r)),
            "ng_eff": int(ng_eff),
            "n_active": int(n_active),
            "tau_p": int(2 * K * ng_eff + 1),
        }

    def benchmark_lmmse_estimation_ms(self, pilot_mode: str = "ts_17", n_iters: int = 2000) -> Tuple[float, float]:
        """Measure actual CPU time (ms) to execute linear LMMSE pilot-block channel estimation (1x per T_blk=4 slots)."""
        K, U, Mt = self.geom.K_ris, self.geom.U_ues, self.geom.Mt_bs
        ng_eff = self.Ng if pilot_mode in ("ts_17", "es_17", "conv_fair_17") else self.Ng_full
        n_act = self.N if pilot_mode in ("ts_17", "es_17", "ts_33") else (self.N // 2)
        n_sym = K * ng_eff
        # Precomputed DFT demod + LMMSE interpolation matrix W_lmmse (N_act, ng_eff) & DFT matrix Psi^H (K*ng_eff, K*ng_eff)
        Psi_H = np.fft.fft(np.eye(n_sym), norm="ortho").conj().T.astype(np.complex64)
        W_interp = np.ascontiguousarray(np.random.default_rng(0).standard_normal((n_act, ng_eff)).astype(np.float32))
        Y_R = (np.random.default_rng(1).standard_normal((U, Mt, n_sym)) + 1j * np.random.default_rng(2).standard_normal((U, Mt, n_sym))).astype(np.complex64)
        Y_T = (np.random.default_rng(3).standard_normal((U, Mt, n_sym)) + 1j * np.random.default_rng(4).standard_normal((U, Mt, n_sym))).astype(np.complex64)
        for _ in range(100):
            Z_R = Y_R @ Psi_H
            Z_T = Y_T @ Psi_H
            _ = W_interp @ Z_R[:, :, :ng_eff].reshape(U * Mt, ng_eff).T
            _ = W_interp @ Z_T[:, :, :ng_eff].reshape(U * Mt, ng_eff).T
        ts = []
        for _ in range(n_iters):
            t0 = time.perf_counter()
            Z_R = Y_R @ Psi_H
            Z_T = Y_T @ Psi_H
            for k in range(K):
                sl = slice(k * ng_eff, (k + 1) * ng_eff)
                _ = W_interp @ Z_R[:, :, sl].reshape(U * Mt, ng_eff).T
                _ = W_interp @ Z_T[:, :, sl].reshape(U * Mt, ng_eff).T
            ts.append((time.perf_counter() - t0) * 1000.0)
        return float(np.mean(ts)), float(np.percentile(ts, 99))

    def sample_channels(
        self,
        p_ues: np.ndarray,
        ue_headings: Optional[np.ndarray] = None,
        ue_velocities: Optional[np.ndarray] = None,
        sigma_e2: float = 0.0,
        sigma_e2_d_override: Optional[np.ndarray] = None,
        sigma_e2_r_override: Optional[np.ndarray] = None,
        aging_model: Optional[str] = None,
        advance_fading: bool = True,
        lag_slots_override: Optional[int] = None,
    ) -> Dict[str, np.ndarray]:
        """Generate true channels plus blind Mode-Switched TS-Pilot estimated channels (H_c_hat_R, H_c_hat_T)."""
        if advance_fading:
            self.step_fading()
        self._update_shadow_fading(p_ues)

        U = self.geom.U_ues
        K = self.geom.K_ris
        Mt = self.geom.Mt_bs
        # Cache macro wall/antenna geometry within a single 25ms episode (<= 3cm move < 0.004 dB)
        # while STILL computing exact slot-by-slot Euclidean d_direct & d_ris_ue for exact Doppler phase!
        need_geom = (self._geom_cache_pos is None) or (float(np.max(np.abs(p_ues - self._geom_cache_pos))) > 0.04)
        if not need_geom:
            # Never cache across the x=10 wall!
            if np.any((p_ues[:, 0] >= 10.0) != (self._geom_cache_pos[:, 0] >= 10.0)):
                need_geom = True
        if need_geom:
            lg = self.geom.ue_link_geometry(p_ues)
            wall_d_db = np.array([self.wall_loss_for_hits_db(lg["wall_hits_direct"][u]) for u in range(U)], dtype=np.float64)
            wall_r_db = np.zeros((K, U), dtype=np.float64)
            for k in range(K):
                w_hk = lg["wall_hits_ris"][k]
                for u in range(U):
                    if w_hk[u]:
                        wall_r_db[k, u] = self.wall_loss_for_hits_db(w_hk[u])
            self._geom_cache_pos = p_ues.copy()
            self._geom_cache_lg = lg
            self._geom_cache_wall_d = wall_d_db
            self._geom_cache_wall_r = wall_r_db
            d_dir_exact = lg["d_direct"]
            d_ris_exact = lg["d_ris_ue"]
        else:
            lg = self._geom_cache_lg
            wall_d_db = self._geom_cache_wall_d
            wall_r_db = self._geom_cache_wall_r
            vec_b2u = p_ues - self.geom.p_bs[None, :]
            d_dir_exact = np.maximum(np.sqrt(np.sum(vec_b2u * vec_b2u, axis=1)), self.geom.d_min)
            vec_r2u = p_ues[None, :, :] - self.geom.p_ris[:, None, :]
            d_ris_exact = np.maximum(np.sqrt(np.sum(vec_r2u * vec_r2u, axis=2)), self.geom.d_min)

        headings = np.zeros(U, dtype=np.float64) if ue_headings is None else ue_headings
        sb_d_db = self._self_blocking_loss_db_vec(lg["az_bs_at_ue"], lg["zen_bs_at_ue"], headings)
        sb_r_db = self._self_blocking_loss_db_vec(lg["az_ris_at_ue"], lg["zen_ris_at_ue"], headings[None, :])

        # Physically regular cos_dep: specular LoS uses exact cos_dep; diffuse NLoS uses clamped floor >= 0.25 at x=10!
        cos_dep_los = lg["cos_dep"]
        cos_dep_nlos = np.maximum(cos_dep_los, 0.25)

        if self.self_blocking_mode == "full_link":
            # Ablation: apply 3GPP Cl. 7.6.4.1 self-blocking to ENTIRE link (LoS + NLoS)
            zeta_d = self.direct_path_gain(d_dir_exact, lg["g_bs_ue_dbi"], wall_d_db, sb_d_db)
            zeta_r_los = self.ris_ue_path_gain(d_ris_exact, cos_dep_los, wall_r_db, sb_r_db)
            zeta_r_nlos = self.ris_ue_path_gain(d_ris_exact, cos_dep_nlos, wall_r_db, sb_r_db)
            sb_d_amp = np.ones(U, dtype=np.float64)
            sb_r_amp = np.ones((K, U), dtype=np.float64)
        else:
            # Default 3GPP Cl. 7.6.4.1: attenuates specular LoS cone while preserving diffuse indoor NLoS scatterers
            zeta_d = self.direct_path_gain(d_dir_exact, lg["g_bs_ue_dbi"], wall_d_db, np.zeros(U, dtype=np.float64))
            zeta_r_los = self.ris_ue_path_gain(d_ris_exact, cos_dep_los, wall_r_db, np.zeros((K, U), dtype=np.float64))
            zeta_r_nlos = self.ris_ue_path_gain(d_ris_exact, cos_dep_nlos, wall_r_db, np.zeros((K, U), dtype=np.float64))
            sb_d_amp = 10.0 ** (-sb_d_db / 20.0)
            sb_r_amp = 10.0 ** (-sb_r_db / 20.0)
        zeta_r = zeta_r_los  # exact Tang Eq. 20 gain for all interior UEs (where cos_dep >= 0.35 > 0.25)

        w_los_d = math.sqrt(self.K_dir_lin / (self.K_dir_lin + 1.0))
        w_nlos_d = math.sqrt(1.0 / (self.K_dir_lin + 1.0))
        has_los_d = (lg["nw_direct"] == 0) & (self.extra_direct_block_db <= 0.0)
        sqrt_zd = np.sqrt(zeta_d)[:, None]
        a_bs_all = np.exp(-1j * math.pi * lg["dir_y_bs_ue"][:, None] * self._bs_m[None, :])
        ph_d_all = np.exp(-1j * (2.0 * math.pi / self.geom.wavelength) * d_dir_exact)[:, None]
        h_d_los = sqrt_zd * (w_los_d * has_los_d[:, None].astype(np.float64) * sb_d_amp[:, None]) * ph_d_all * a_bs_all
        h_d_nlos = sqrt_zd * np.where(has_los_d[:, None], w_nlos_d, 1.0) * self.z_d
        h_d = h_d_los + h_d_nlos

        w_los_ru = math.sqrt(self.K_ru_lin / (self.K_ru_lin + 1.0))
        w_nlos_ru = math.sqrt(1.0 / (self.K_ru_lin + 1.0))
        has_los_r = (lg["nw_ris_ue"] == 0) & (self.extra_ris_block_db <= 0.0)
        nlos_corr_all = self.z_r @ self.R_ris_sqrt_T
        sqrt_zr_los = np.sqrt(zeta_r_los)[:, :, None]
        sqrt_zr_nlos = np.sqrt(zeta_r_nlos)[:, :, None]
        phase_upa = -math.pi * (
            lg["dir_y_dep"][:, :, None] * self._upa_iy[None, None, :]
            + lg["dir_z_dep"][:, :, None] * self._upa_iz[None, None, :]
        )
        prop_r = (-2.0 * math.pi / self.geom.wavelength) * d_ris_exact[:, :, None]
        a_dep_all = np.exp(1j * (phase_upa + prop_r))
        h_r_los = sqrt_zr_los * (w_los_ru * has_los_r[:, :, None].astype(np.float64) * sb_r_amp[:, :, None]) * a_dep_all
        h_r_nlos = sqrt_zr_nlos * np.where(has_los_r[:, :, None], w_nlos_ru, 1.0) * nlos_corr_all
        h_r = h_r_los + h_r_nlos
        H_c = h_r.conj()[:, :, :, None] * self.G_k[:, None, :, :]

        # NLoS-only Clarke/Bessel (or AR(1)) aging + deterministic LoS radial-velocity phase shift
        if aging_model is not None:
            lag_base = self.pipeline_lag if lag_slots_override is None else int(lag_slots_override)
            tau = int(self.rng.integers(lag_base, lag_base + self.T_blk))
            tau_s = tau * self.dt
            if aging_model == "bessel":
                rho_tau = float(j0(2.0 * np.pi * self.f_D * tau_s))
            elif aging_model == "ar1":
                rho_tau = float(self.rho_aging ** tau)
            else:
                raise ValueError(f"Unknown aging_model: {aging_model}")
            rho_tau = float(np.clip(rho_tau, -0.999, 0.999))
            innov_age = math.sqrt(max(1.0 - rho_tau * rho_tau, 0.0))

            vel = np.zeros((U, 3)) if ue_velocities is None else ue_velocities
            h_d_los_aged = h_d_los.copy()
            h_r_los_aged = h_r_los.copy()
            for u in range(U):
                u_dir_b = (p_ues[u] - self.geom.p_bs) / max(lg["d_direct"][u], 1e-6)
                v_rad_b = float(np.dot(vel[u], u_dir_b))
                h_d_los_aged[u] *= np.exp(1j * 2.0 * np.pi * v_rad_b * tau_s / self.geom.wavelength)
                for k in range(K):
                    u_dir_r = (p_ues[u] - self.geom.p_ris[k]) / max(lg["d_ris_ue"][k, u], 1e-6)
                    v_rad_r = float(np.dot(vel[u], u_dir_r))
                    h_r_los_aged[k, u] *= np.exp(1j * 2.0 * np.pi * v_rad_r * tau_s / self.geom.wavelength)

            h_d_nlos_pow = np.sqrt(np.maximum(np.mean(np.abs(h_d_nlos) ** 2, axis=-1, keepdims=True), 1e-30))
            h_d_nlos_aged = rho_tau * h_d_nlos + innov_age * h_d_nlos_pow * self._complex_normal((U, Mt))

            e_r_age = self._complex_normal((K, U, self.N)) @ self.R_ris_sqrt_T
            h_r_nlos_pow = np.sqrt(np.maximum(np.mean(np.abs(h_r_nlos) ** 2, axis=-1, keepdims=True), 1e-30))
            h_r_nlos_aged = rho_tau * h_r_nlos + innov_age * h_r_nlos_pow * e_r_age

            h_d_base = h_d_los_aged + h_d_nlos_aged
            h_r_base = h_r_los_aged + h_r_nlos_aged
        else:
            h_d_base = h_d
            h_r_base = h_r

        se_d = np.full(U, float(sigma_e2), dtype=np.float64) if sigma_e2_d_override is None else np.asarray(sigma_e2_d_override, dtype=np.float64)
        se_r = np.full((K, U), float(sigma_e2), dtype=np.float64) if sigma_e2_r_override is None else np.asarray(sigma_e2_r_override, dtype=np.float64)

        if np.any(se_d > 0.0) or np.any(se_r > 0.0):
            s_sig_d = np.sqrt(np.maximum(1.0 - se_d, 0.0))[:, None]
            s_err_d = np.sqrt(np.maximum(se_d, 0.0))[:, None]
            e_d = np.sqrt(zeta_d)[:, None] * self._complex_normal((U, Mt))
            h_d_hat = s_sig_d * h_d_base + s_err_d * e_d

            s_sig_r = np.sqrt(np.maximum(1.0 - se_r, 0.0))[:, :, None]
            s_err_r = np.sqrt(np.maximum(se_r, 0.0))[:, :, None]
            e_r = np.sqrt(zeta_r_nlos)[:, :, None] * (self._complex_normal((K, U, self.N)) @ self.R_ris_sqrt_T)
            h_r_hat = s_sig_r * h_r_base + s_err_r * e_r
            H_c_hat = h_r_hat.conj()[:, :, :, None] * self.G_k[:, None, :, :]
        else:
            h_d_hat = h_d_base.copy()
            h_r_hat = h_r_base.copy()
            H_c_hat = h_r_hat.conj()[:, :, :, None] * self.G_k[:, None, :, :]

        # Blind Mode-Switched TS-Pilot estimates (H_c_hat_R, H_c_hat_T):
        # Pure-R DFT phase measures chi_R * H_c_hat; Pure-T DFT phase measures chi_T * H_c_hat (ZERO oracle chi!).
        chi_T = lg["chi_T"]
        chi_R = lg["chi_R"]
        H_c_hat_R = chi_R[:, :, None, None] * H_c_hat
        H_c_hat_T = chi_T[:, :, None, None] * H_c_hat
        if np.any(se_r > 0.0):
            n_c = self.B_srs_hz / self.scs_hz
            noise_bsrs_w = 10.0 ** ((self.N0_dbm_hz + self.NF_bs_db + 10.0 * math.log10(self.B_srs_hz) - 30.0) / 10.0)
            p_ue_w = 10.0 ** ((self.P_ue_srs_dbm - 30.0) / 10.0)
            silent_var = noise_bsrs_w / max(p_ue_w * n_c * (K * self.Ng) * self.N * self.geom.Mt_bs, 1e-12)
            silent_std = math.sqrt(silent_var)
            H_c_hat_R = H_c_hat_R + chi_T[:, :, None, None] * silent_std * self._complex_normal(H_c_hat.shape)
            H_c_hat_T = H_c_hat_T + chi_R[:, :, None, None] * silent_std * self._complex_normal(H_c_hat.shape)

        return {
            "h_d": h_d,
            "h_r": h_r,
            "H_c": H_c,
            "h_d_hat": h_d_hat,
            "h_r_hat": h_r_hat,
            "H_c_hat": H_c_hat,
            "H_c_hat_R": H_c_hat_R,
            "H_c_hat_T": H_c_hat_T,
            "zeta_d": zeta_d,
            "zeta_r": zeta_r,
            "zeta_G": self.zeta_G.copy(),
            "chi_T": chi_T,
            "chi_R": chi_R,
            "nw_direct": lg["nw_direct"],
            "nw_ris_ue": lg["nw_ris_ue"],
            "sb_d_db": sb_d_db,
            "sb_r_db": sb_r_db,
            "wall_d_db": wall_d_db,
            "wall_r_db": wall_r_db,
            "sigma_e2_d": se_d,
            "sigma_e2_r": se_r,
        }

    def sample_ofdm_subbands(
        self, ch_center: Dict[str, np.ndarray], p_ues: np.ndarray, n_subbands: int = 16
    ) -> List[Dict[str, np.ndarray]]:
        freqs = np.linspace(-0.5 * self.B_hz, 0.5 * self.B_hz, n_subbands)
        tau_rms = self.rms_delay_spread_ns * 1e-9
        n_taps = 6
        delays = np.linspace(0.0, 4.0 * tau_rms, n_taps)
        pdp = np.exp(-delays / max(tau_rms, 1e-12))
        pdp /= np.sum(pdp)
        tap_weights = np.sqrt(pdp)

        U, K, Mt = self.geom.U_ues, self.geom.K_ris, self.geom.Mt_bs
        d_taps = self._complex_normal((n_taps, U, Mt))
        r_taps = self._complex_normal((n_taps, K, U, self.N)) @ self.R_ris_sqrt_T
        lg = self.geom.ue_link_geometry(p_ues)

        w_los_d = math.sqrt(self.K_dir_lin / (self.K_dir_lin + 1.0))
        w_nlos_d = math.sqrt(1.0 / (self.K_dir_lin + 1.0))
        w_los_r = math.sqrt(self.K_ru_lin / (self.K_ru_lin + 1.0))
        w_nlos_r = math.sqrt(1.0 / (self.K_ru_lin + 1.0))

        subbands = []
        for df in freqs:
            e_taps = tap_weights * np.exp(-1j * 2.0 * np.pi * df * delays)
            z_d_f = np.tensordot(e_taps, d_taps, axes=([0], [0]))
            z_r_f = np.tensordot(e_taps, r_taps, axes=([0], [0]))
            h_d_f = np.zeros((U, Mt), dtype=np.complex128)
            for u in range(U):
                is_los = (lg["nw_direct"][u] == 0) and (ch_center["sb_d_db"][u] <= 0.0) and (self.extra_direct_block_db[u] <= 0.0)
                if is_los:
                    a_bs = self.geom.steering_bs_ula(lg["dir_y_bs_ue"][u] * (1.0 + df / (self.fc_ghz * 1e9)))
                    ph = np.exp(-1j * 2.0 * np.pi * (self.fc_ghz * 1e9 + df) * lg["d_direct"][u] / 3.0e8)
                    h_d_f[u] = math.sqrt(ch_center["zeta_d"][u]) * (w_los_d * ph * a_bs + w_nlos_d * z_d_f[u])
                else:
                    h_d_f[u] = math.sqrt(ch_center["zeta_d"][u]) * z_d_f[u]

            h_r_f = np.zeros((K, U, self.N), dtype=np.complex128)
            for k in range(K):
                for u in range(U):
                    is_los = (lg["nw_ris_ue"][k, u] == 0) and (ch_center["sb_r_db"][k, u] <= 0.0) and (self.extra_ris_block_db[k, u] <= 0.0)
                    if is_los:
                        sf = 1.0 + df / (self.fc_ghz * 1e9)
                        a_dep = self.geom.steering_ris_upa(self.N, lg["dir_y_dep"][k, u] * sf, lg["dir_z_dep"][k, u] * sf)
                        ph = np.exp(-1j * 2.0 * np.pi * (self.fc_ghz * 1e9 + df) * lg["d_ris_ue"][k, u] / 3.0e8)
                        h_r_f[k, u] = math.sqrt(ch_center["zeta_r"][k, u]) * (w_los_r * ph * a_dep + w_nlos_r * z_r_f[k, u])
                    else:
                        h_r_f[k, u] = math.sqrt(ch_center["zeta_r"][k, u]) * z_r_f[k, u]

            H_c_f = h_r_f.conj()[:, :, :, None] * self.G_k[:, None, :, :]
            subbands.append({
                "h_d": h_d_f, "h_r": h_r_f, "H_c": H_c_f,
                "h_d_hat": h_d_f, "h_r_hat": h_r_f, "H_c_hat": H_c_f,
                "H_c_hat_R": ch_center["chi_R"][:, :, None, None] * H_c_f,
                "H_c_hat_T": ch_center["chi_T"][:, :, None, None] * H_c_f,
                "chi_T": ch_center["chi_T"], "chi_R": ch_center["chi_R"],
            })
        return subbands

    def aging_variance(self, model: str = "bessel", lag_slots_override: Optional[int] = None) -> float:
        lag_b = self.pipeline_lag if lag_slots_override is None else int(lag_slots_override)
        taus = np.arange(lag_b, lag_b + self.T_blk, dtype=np.float64)
        if model == "bessel":
            return float(np.mean(1.0 - (j0(2.0 * np.pi * self.f_D * taus * self.dt) ** 2)))
        if model == "ar1":
            return float(np.mean(1.0 - (self.rho_aging ** (2.0 * taus))))
        raise ValueError(f"Unknown aging model: {model}")

    def effective_csi_error(self, sigma_e2: float, sigma_age2: float) -> float:
        return float(1.0 - (1.0 - sigma_e2) * (1.0 - sigma_age2))

    def pilot_overhead(self, mode: str = "ts_17") -> float:
        denom = float(self.ofdm_sym_per_slot * self.T_blk)
        K = self.geom.K_ris
        if mode == "no_ris":
            tau_p = 1
        elif mode in ("star", "ts_17", "es_17", "conv_fair", "conv_fair_17"):
            tau_p = 2 * K * self.Ng + 1          # 2*2*4 + 1 = 17 symbols (7.59%)
        elif mode in ("ts_33", "conv_unshared", "conv_full_33"):
            tau_p = 2 * K * self.Ng_full + 1     # 2*2*8 + 1 = 33 symbols (14.73%)
        else:
            raise ValueError(f"Unknown pilot mode: {mode}")
        return tau_p / denom
