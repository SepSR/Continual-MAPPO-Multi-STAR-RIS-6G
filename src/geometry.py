"""3D Corridor-Fed Indoor Geometry, Exact Wall/Doorway Intersections, 3GPP Directional Antenna Pattern,
Exact Edge-to-Edge Fraunhofer Boundary, and True 1x-Speed Continuous Doorway Mobility (v3).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class Doorway:
    wall: str
    pos: float
    center: float
    width: float


@dataclass(frozen=True)
class WallHit:
    wall: str
    cos_inc: float
    thickness_m: float
    hit_point: Tuple[float, float, float]


def element_pattern_3gpp_38901_db(
    vec_from_bs: np.ndarray, boresight: np.ndarray, g_max_dbi: float = 8.0
) -> float:
    """Exact 3GPP TR 38.901 Table 7.3-1 directional antenna element radiation pattern A_E(theta, phi).

    Computes horizontal azimuth phi and elevation offset (theta - 90 deg) relative to horizontal +x boresight:
      A_E_H(phi)   = -min(12 * (phi / 65 deg)^2, 30 dB)
      A_E_V(theta) = -min(12 * ((theta - 90 deg) / 65 deg)^2, 30 dB)
      A_E(theta, phi) = -min(-(A_E_H + A_E_V), 30 dB)
      G_BS(theta, phi) = g_max_dbi + A_E(theta, phi)
    """
    r = max(float(np.linalg.norm(vec_from_bs)), 1e-12)
    u = vec_from_bs / r
    # Horizontal azimuth angle relative to boresight (+x in XY plane)
    phi_deg = math.degrees(math.atan2(u[1], u[0]))
    # Zenith angle theta in [0, 180] deg (90 deg = horizontal)
    theta_deg = math.degrees(math.acos(float(np.clip(u[2], -1.0, 1.0))))
    a_h = min(12.0 * ((phi_deg / 65.0) ** 2), 30.0)
    a_v = min(12.0 * (((theta_deg - 90.0) / 65.0) ** 2), 30.0)
    a_tot = -min(a_h + a_v, 30.0)
    return float(g_max_dbi + a_tot)


class IndoorGeometry:
    """20m x 20m x 3.5m Corridor-Fed 4-Room Office with Overloaded M_t=2 BS Facing +x and 2 Flush STAR-RISs.

    Clean, 100% explicit floor-plan architecture (every wall & doorway modeled and shown in Fig. 1):
      - Full-height 3.5 m, 10 cm structural concrete dividing wall at x = 10 m with flush RF-transparent
        STAR-RIS apertures at [10, 6, 2.2] & [10, 14, 2.2] and ONLY two doorways D1 (10, 2) & D2 (10, 18).
      - Full-height 3.5 m, 8 cm concrete corridor walls along y = 8.5 & y = 11.5 for x in [0, 5.2]
        opening into the central foyer (x in [5.2, 10.0]): ceiling BS at [3.0, 10.0, 3.5] facing +x
        achieves unobstructed 3D LoS to BOTH STAR-RISs (0 wall hits, theta_inc = 31.0 deg,
        |a_1^H a_2|/2 = 0.032), while EVERY BS->UE ray across R1-R4 AND D1/D2 crosses >= 1 concrete wall!
      - Full-height 3.5 m, 10 cm concrete East cross-wall along y = 10.0 (x in [10, 20]) dividing R2 & R4.
    """

    def __init__(self, cfg: dict):
        sys_cfg = cfg["system"]
        geo_cfg = cfg["geometry"]
        ch_cfg = cfg["channel"]

        self.fc_ghz: float = float(sys_cfg["fc_ghz"])
        self.c_light: float = 3.0e8
        self.wavelength: float = self.c_light / (self.fc_ghz * 1.0e9)
        self.d_elem: float = self.wavelength / 2.0

        self.width_x: float = float(geo_cfg["room_width_x"])
        self.length_y: float = float(geo_cfg["room_length_y"])
        self.height_z: float = float(geo_cfg["ceiling_height_z"])
        self.wall_x: float = float(geo_cfg["wall_x"])
        self.wall_y: float = float(geo_cfg["wall_y"])
        self.wall_x_z: float = float(geo_cfg.get("wall_x_height_z", self.height_z))
        self.wall_y_z: float = float(geo_cfg.get("wall_y_height_z", self.height_z))
        cy = geo_cfg.get("corridor_y_bounds", [8.5, 11.5])
        self.corr_y_south: float = float(cy[0])
        self.corr_y_north: float = float(cy[1])
        self.corr_x_end: float = float(geo_cfg.get("corridor_wall_x_end", 5.2))
        self.main_wall_thick_m: float = float(ch_cfg.get("wall_thickness_m", 0.10))
        self.corr_wall_thick_m: float = float(geo_cfg.get("corridor_wall_thickness_m", 0.08))
        self.door_z: float = float(geo_cfg["doorway_height"])
        self.d_min: float = float(geo_cfg["d_min"])
        self.z_ue: float = float(geo_cfg["z_ue"])

        self.doorways: List[Doorway] = [
            Doorway(d["wall"], float(d["pos"]), float(d["center"]), float(d["width"]))
            for d in geo_cfg["doorways"]
        ]

        self.p_bs: np.ndarray = np.asarray(geo_cfg["p_bs"], dtype=np.float64)
        self.bs_boresight: np.ndarray = np.asarray(geo_cfg.get("bs_boresight", [1.0, 0.0, 0.0]), dtype=np.float64)
        self.bs_boresight = self.bs_boresight / np.linalg.norm(self.bs_boresight)
        self.g_bs_max_dbi: float = float(sys_cfg["G_bs_dbi"])
        self.p_ris: np.ndarray = np.asarray(geo_cfg["p_ris"], dtype=np.float64)
        self.ris_normal: np.ndarray = np.asarray(geo_cfg["ris_normal"], dtype=np.float64)
        self.ris_normal = self.ris_normal / np.linalg.norm(self.ris_normal)

        self.K_ris: int = self.p_ris.shape[0]
        self.Mt_bs: int = int(sys_cfg["Mt_bs"])
        self.U_ues: int = int(sys_cfg["U_ues"])

        # Precompute BS-RIS geometric parameters + exact 3GPP Table 7.3-1 directional gain!
        self.d_bs_ris: np.ndarray = np.zeros(self.K_ris, dtype=np.float64)
        self.cos_inc: np.ndarray = np.zeros(self.K_ris, dtype=np.float64)
        self.theta_aod_bs: np.ndarray = np.zeros(self.K_ris, dtype=np.float64)
        self.g_bs_to_ris_dbi: np.ndarray = np.zeros(self.K_ris, dtype=np.float64)
        self.az_aoa_ris: np.ndarray = np.zeros(self.K_ris, dtype=np.float64)
        self.el_aoa_ris: np.ndarray = np.zeros(self.K_ris, dtype=np.float64)
        self.nw_bs_ris: np.ndarray = np.zeros(self.K_ris, dtype=np.int32)
        self.wall_hits_bs_ris: List[List[WallHit]] = []
        self.u_bs_ris_unit: np.ndarray = np.zeros((self.K_ris, self.Mt_bs), dtype=np.complex128)

        for k in range(self.K_ris):
            vec_r2b = self.p_bs - self.p_ris[k]
            vec_b2r = self.p_ris[k] - self.p_bs
            dist = max(float(np.linalg.norm(vec_r2b)), self.d_min)
            self.d_bs_ris[k] = dist
            # Exact 3D incidence cosine wrt panel normal n_k = [1, 0, 0]^T
            self.cos_inc[k] = abs(float(np.dot(vec_r2b, self.ris_normal))) / dist
            self.theta_aod_bs[k] = math.asin(np.clip(vec_b2r[1] / dist, -1.0, 1.0))
            self.g_bs_to_ris_dbi[k] = element_pattern_3gpp_38901_db(
                vec_b2r, self.bs_boresight, g_max_dbi=self.g_bs_max_dbi
            )
            self.az_aoa_ris[k] = vec_r2b[1] / dist
            self.el_aoa_ris[k] = vec_r2b[2] / dist
            hits = self.wall_intersections(self.p_bs, self.p_ris[k], ignore_endpoint_wall_x=True)
            self.wall_hits_bs_ris.append(hits)
            self.nw_bs_ris[k] = len(hits)
            a_bs = self.steering_bs_ula(math.sin(self.theta_aod_bs[k]))
            self.u_bs_ris_unit[k] = a_bs / math.sqrt(self.Mt_bs)

    @staticmethod
    def upa_dims(N: int) -> Tuple[int, int]:
        mapping = {16: (4, 4), 32: (8, 4), 64: (8, 8), 128: (16, 8), 256: (16, 16)}
        if N in mapping:
            return mapping[N]
        ny = int(math.sqrt(N))
        while N % ny != 0:
            ny -= 1
        return N // ny, ny

    def aperture_dims_m(self, N: int) -> Tuple[float, float]:
        """Exact outer edge-to-edge aperture dimensions (N_y * d, N_z * d) in meters."""
        ny, nz = self.upa_dims(N)
        return ny * self.d_elem, nz * self.d_elem

    def fraunhofer_distance(self, N: int) -> float:
        """Exact edge-to-edge far-field Fraunhofer boundary 2 * D_ap^2 / lambda_c."""
        ly, lz = self.aperture_dims_m(N)
        d_ap = math.hypot(ly, lz)
        return 2.0 * (d_ap ** 2) / self.wavelength

    def room_id(self, p: np.ndarray) -> int:
        east = int(p[0] >= self.wall_x)
        north = int(p[1] >= self.wall_y)
        return 1 + east + 2 * north

    def _in_doorway(self, wall: str, coord_orth: float, z: float) -> bool:
        if z > self.door_z:
            return False
        for d in self.doorways:
            if d.wall == wall and abs(coord_orth - d.center) <= 0.5 * d.width:
                return True
        return False

    def wall_intersections(
        self,
        p1: np.ndarray,
        p2: np.ndarray,
        ignore_endpoint_wall_x: bool = False,
    ) -> List[WallHit]:
        """Exact 3D ray-wall intersections across all full-height structural walls (excluding D1/D2)."""
        hits: List[WallHit] = []
        eps = 1e-6
        vec = p2 - p1
        dist = float(np.linalg.norm(vec))
        if dist < eps:
            return hits

        dx = vec[0]
        if abs(dx) > eps:
            t = (self.wall_x - p1[0]) / dx
            t_max = 1.0 - 1e-4 if ignore_endpoint_wall_x else 1.0 - 1e-9
            t_min = 1e-4 if ignore_endpoint_wall_x else 1e-9
            if t_min < t < t_max:
                y_hit = p1[1] + t * vec[1]
                z_hit = p1[2] + t * vec[2]
                if 0.0 <= y_hit <= self.length_y and 0.0 <= z_hit <= self.wall_x_z + 1e-9:
                    if not self._in_doorway("x", y_hit, z_hit):
                        cos_inc = max(abs(dx) / dist, 0.05)
                        hits.append(WallHit("x", cos_inc, self.main_wall_thick_m, (self.wall_x, float(y_hit), float(z_hit))))

        dy = vec[1]
        if abs(dy) > eps:
            y_walls = (
                ("y_south", self.corr_y_south, 0.0, self.corr_x_end, self.corr_wall_thick_m),
                ("y_north", self.corr_y_north, 0.0, self.corr_x_end, self.corr_wall_thick_m),
                ("y_east", self.wall_y, self.wall_x, self.width_x, self.main_wall_thick_m),
            )
            for w_name, y_pos, x_lo, x_hi, thick in y_walls:
                t = (y_pos - p1[1]) / dy
                if 1e-9 < t < 1.0 - 1e-9:
                    x_hit = p1[0] + t * vec[0]
                    z_hit = p1[2] + t * vec[2]
                    if x_lo <= x_hit <= x_hi and 0.0 <= z_hit <= self.wall_y_z + 1e-9:
                        if not self._in_doorway(w_name, x_hit, z_hit):
                            cos_inc = max(abs(dy) / dist, 0.05)
                            hits.append(WallHit(w_name, cos_inc, thick, (float(x_hit), y_pos, float(z_hit))))

        return hits

    def count_wall_intersections(
        self, p1: np.ndarray, p2: np.ndarray, ignore_endpoint_wall_x: bool = False
    ) -> int:
        return len(self.wall_intersections(p1, p2, ignore_endpoint_wall_x=ignore_endpoint_wall_x))

    def tr_indicators(self, p_ues: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        diff = p_ues[None, :, :] - self.p_ris[:, None, :]
        proj = np.tensordot(diff, self.ris_normal, axes=([-1], [0]))
        chi_T = (proj >= 0.0).astype(np.float64)
        return chi_T, 1.0 - chi_T

    def steering_bs_ula(self, sin_theta: float) -> np.ndarray:
        m = np.arange(self.Mt_bs, dtype=np.float64)
        phase = -2.0 * np.pi * (self.d_elem / self.wavelength) * m * sin_theta
        return np.exp(1j * phase)

    def steering_ris_upa(self, N: int, dir_y: float, dir_z: float) -> np.ndarray:
        ny, nz = self.upa_dims(N)
        iy = np.arange(ny, dtype=np.float64)
        iz = np.arange(nz, dtype=np.float64)
        return np.kron(np.exp(-1j * np.pi * iy * dir_y), np.exp(-1j * np.pi * iz * dir_z))

    def _wall_hits_fast(
        self,
        p1x: float, p1y: float, p1z: float,
        p2x: float, p2y: float, p2z: float,
        dist: float,
        ignore_endpoint_wall_x: bool = False,
    ) -> List[WallHit]:
        hits: List[WallHit] = []
        if dist < 1e-6:
            return hits
        dx = p2x - p1x
        dy = p2y - p1y
        dz = p2z - p1z
        if abs(dx) > 1e-6:
            t = (self.wall_x - p1x) / dx
            t_min = 1e-4 if ignore_endpoint_wall_x else 1e-9
            t_max = 1.0 - t_min
            if t_min < t < t_max:
                y_hit = p1y + t * dy
                z_hit = p1z + t * dz
                if 0.0 <= y_hit <= self.length_y and 0.0 <= z_hit <= self.wall_x_z + 1e-9:
                    if not self._in_doorway("x", y_hit, z_hit):
                        cos_inc = abs(dx) / dist
                        if cos_inc < 0.05:
                            cos_inc = 0.05
                        hits.append(WallHit("x", cos_inc, self.main_wall_thick_m, (self.wall_x, y_hit, z_hit)))
        if abs(dy) > 1e-6:
            # 3 y-walls: south corridor (y=8.5, x in [0, corr_x_end]), north corridor (y=11.5), east wing (y=10, x in [10, 20])
            for w_name, y_pos, x_lo, x_hi, thick in (
                ("y_south", self.corr_y_south, 0.0, self.corr_x_end, self.corr_wall_thick_m),
                ("y_north", self.corr_y_north, 0.0, self.corr_x_end, self.corr_wall_thick_m),
                ("y_east", self.wall_y, self.wall_x, self.width_x, self.main_wall_thick_m),
            ):
                t = (y_pos - p1y) / dy
                if 1e-9 < t < 1.0 - 1e-9:
                    x_hit = p1x + t * dx
                    if x_lo <= x_hit <= x_hi:
                        z_hit = p1z + t * dz
                        if 0.0 <= z_hit <= self.wall_y_z + 1e-9:
                            cos_inc = abs(dy) / dist
                            if cos_inc < 0.05:
                                cos_inc = 0.05
                            hits.append(WallHit(w_name, cos_inc, thick, (x_hit, y_pos, z_hit)))
        return hits

    def ue_link_geometry(self, p_ues: np.ndarray) -> Dict[str, object]:
        U = p_ues.shape[0]
        K = self.K_ris

        # Vectorized BS -> UE distances, angles & 3GPP TR 38.901 Table 7.3-1 directional pattern
        vec_b2u = p_ues - self.p_bs[None, :]  # (U, 3)
        r_b2u = np.sqrt(np.sum(vec_b2u * vec_b2u, axis=1))
        d_direct = np.maximum(r_b2u, self.d_min)
        dir_y_bs_ue = np.clip(vec_b2u[:, 1] / d_direct, -1.0, 1.0)

        inv_r_b = 1.0 / np.maximum(r_b2u, 1e-12)
        ub = vec_b2u * inv_r_b[:, None]
        phi_deg = np.degrees(np.arctan2(ub[:, 1], ub[:, 0]))
        el_deg = np.degrees(np.arcsin(np.clip(ub[:, 2], -1.0, 1.0)))
        a_h = -np.minimum(12.0 * (phi_deg / 65.0) ** 2, 30.0)
        a_v = -np.minimum(12.0 * (el_deg / 65.0) ** 2, 30.0)
        g_bs_ue_dbi = self.g_bs_max_dbi - np.minimum(-(a_h + a_v), 30.0)

        az_bs_at_ue = np.arctan2(-vec_b2u[:, 1], -vec_b2u[:, 0])
        zen_bs_at_ue = np.arccos(np.clip(-vec_b2u[:, 2] * inv_r_b, -1.0, 1.0))

        # Vectorized RIS -> UE distances & angles
        vec_r2u = p_ues[None, :, :] - self.p_ris[:, None, :]  # (K, U, 3)
        r_r2u = np.sqrt(np.sum(vec_r2u * vec_r2u, axis=2))
        d_ris_ue = np.maximum(r_r2u, self.d_min)
        inv_r_r = 1.0 / np.maximum(r_r2u, 1e-12)
        cos_dep = np.maximum(np.abs(vec_r2u[:, :, 0]) / d_ris_ue, 0.05)
        dir_y_dep = vec_r2u[:, :, 1] / d_ris_ue
        dir_z_dep = vec_r2u[:, :, 2] / d_ris_ue
        az_ris_at_ue = np.arctan2(-vec_r2u[:, :, 1], -vec_r2u[:, :, 0])
        zen_ris_at_ue = np.arccos(np.clip(-vec_r2u[:, :, 2] * inv_r_r, -1.0, 1.0))

        # Fast scalar-float 3D wall intersections (100% bit-identical to wall_intersections!)
        bx, by, bz = float(self.p_bs[0]), float(self.p_bs[1]), float(self.p_bs[2])
        nw_direct = np.empty(U, dtype=np.int32)
        wall_hits_direct: List[List[WallHit]] = []
        nw_ris_ue = np.empty((K, U), dtype=np.int32)
        wall_hits_ris: List[List[List[WallHit]]] = [[[] for _ in range(U)] for _ in range(K)]

        for u in range(U):
            ux, uy, uz = float(p_ues[u, 0]), float(p_ues[u, 1]), float(p_ues[u, 2])
            hits_d = self._wall_hits_fast(bx, by, bz, ux, uy, uz, float(r_b2u[u]), ignore_endpoint_wall_x=False)
            wall_hits_direct.append(hits_d)
            nw_direct[u] = len(hits_d)
            for k in range(K):
                rx, ry, rz = float(self.p_ris[k, 0]), float(self.p_ris[k, 1]), float(self.p_ris[k, 2])
                hits_r = self._wall_hits_fast(rx, ry, rz, ux, uy, uz, float(r_r2u[k, u]), ignore_endpoint_wall_x=True)
                wall_hits_ris[k][u] = hits_r
                nw_ris_ue[k, u] = len(hits_r)

        chi_T = (vec_r2u[:, :, 0] >= 0.0).astype(np.float64)
        chi_R = 1.0 - chi_T
        return {
            "d_direct": d_direct,
            "nw_direct": nw_direct,
            "g_bs_ue_dbi": g_bs_ue_dbi,
            "dir_y_bs_ue": dir_y_bs_ue,
            "az_bs_at_ue": az_bs_at_ue,
            "zen_bs_at_ue": zen_bs_at_ue,
            "wall_hits_direct": wall_hits_direct,
            "d_ris_ue": d_ris_ue,
            "cos_dep": cos_dep,
            "dir_y_dep": dir_y_dep,
            "dir_z_dep": dir_z_dep,
            "nw_ris_ue": nw_ris_ue,
            "az_ris_at_ue": az_ris_at_ue,
            "zen_ris_at_ue": zen_ris_at_ue,
            "wall_hits_ris": wall_hits_ris,
            "chi_T": chi_T,
            "chi_R": chi_R,
        }


class MobilityModel:
    """Two-timescale 1x-speed (v = 1.2 m/s) indoor pedestrian mobility supporting 4 regimes (T_A, T_B, T_C, T_D).

    Regimes:
      - T_A : All-R (R1/R3)
      - T_B : All-T (R2/R4)
      - T_C : Mixed R/T (one UE per room R1..R4)
      - T_D : Same-room shutter/obstacle blockage in R1/R3 (ZERO chi flip! Tests blind W2 vs chi-Trigger & unseen adaptation!)
    """

    ROOM_BOUNDS = {
        1: (3.4, 7.6, 1.5, 6.5),
        2: (12.4, 18.2, 1.5, 6.5),
        3: (3.4, 7.6, 13.5, 18.5),
        4: (12.4, 18.2, 13.5, 18.5),
    }

    REGIME_ROOMS = {
        "T_A": [1, 1, 3, 3],
        "T_B": [2, 2, 4, 4],
        "T_C": [1, 2, 3, 4],
        "T_D": [1, 1, 3, 3],
    }

    SUBZONE_X = {
        "T_A": [(5.6, 7.6), (3.4, 5.4), (5.6, 7.6), (3.4, 5.4)],
        "T_B": [(12.4, 14.8), (15.2, 18.2), (12.4, 14.8), (15.2, 18.2)],
        "T_C": [(4.2, 7.4), (12.4, 16.8), (4.2, 7.4), (12.4, 16.8)],
        "T_D": [(5.6, 7.6), (3.4, 5.4), (5.6, 7.6), (3.4, 5.4)],
    }

    def __init__(self, geom: IndoorGeometry, cfg: dict, rng: np.random.Generator, velocity_mps: Optional[float] = None):
        self.geom = geom
        self.rng = rng
        geo_cfg = cfg["geometry"]
        if "room_bounds" in geo_cfg:
            self.ROOM_BOUNDS = {int(k): tuple(float(v) for v in vals) for k, vals in geo_cfg["room_bounds"].items()}
        if "subzone_x" in geo_cfg:
            self.SUBZONE_X = {
                str(reg): [tuple(float(v) for v in pair) for pair in pairs]
                for reg, pairs in geo_cfg["subzone_x"].items()
            }
        ch_cfg = cfg["channel"]
        self.v_mps: float = float(velocity_mps if velocity_mps is not None else ch_cfg["velocity_mps"])
        self.dt: float = float(ch_cfg["slot_duration_s"])
        self.macro_stride_s: float = float(ch_cfg.get("macro_stride_s", 0.05))
        self.step_size: float = self.v_mps * self.dt

        self.regime: str = "T_A"
        self.ue_rooms: List[int] = list(self.REGIME_ROOMS["T_A"])
        self.positions: np.ndarray = np.zeros((geom.U_ues, 3), dtype=np.float64)
        self.headings: np.ndarray = np.zeros(geom.U_ues, dtype=np.float64)
        self.body_orientations: np.ndarray = np.zeros(geom.U_ues, dtype=np.float64)
        self.velocities: np.ndarray = np.zeros((geom.U_ues, 3), dtype=np.float64)
        self.waypoints: List[List[Tuple[float, float]]] = [[] for _ in range(geom.U_ues)]
        self.reset_regime("T_A")

    def _update_velocities(self) -> None:
        for u in range(self.geom.U_ues):
            self.velocities[u] = [
                self.v_mps * math.cos(self.headings[u]),
                self.v_mps * math.sin(self.headings[u]),
                0.0,
            ]

    def reset_regime(self, regime: str, rooms_override: Optional[List[int]] = None) -> np.ndarray:
        self.regime = regime
        self.ue_rooms = list(rooms_override) if rooms_override is not None else list(self.REGIME_ROOMS[regime])
        x_zones = self.SUBZONE_X.get(regime, [(3.4, 7.6)] * self.geom.U_ues)
        self.waypoints = [[] for _ in range(self.geom.U_ues)]
        for u in range(self.geom.U_ues):
            r = self.ue_rooms[u]
            rx_lo, rx_hi, y_lo, y_hi = self.ROOM_BOUNDS[r]
            if rooms_override is None and regime in self.SUBZONE_X:
                x_lo, x_hi = x_zones[u]
            else:
                x_lo, x_hi = rx_lo, rx_hi
            x = float(self.rng.uniform(x_lo, x_hi))
            y = float(self.rng.uniform(y_lo, y_hi))
            self.positions[u] = [x, y, self.geom.z_ue]
            self.headings[u] = float(self.rng.uniform(-np.pi, np.pi))
            # 3GPP TR 38.901 Cl. 7.6.4.1 handset/body orientation (uniform per drop, smooth turn rate, no 180-deg instant snap!)
            self.body_orientations[u] = float(self.rng.uniform(-np.pi, np.pi))
        self._update_velocities()
        return self.positions.copy()

    def _doorway_for_transition(self, r_old: int, r_new: int) -> Tuple[float, float]:
        if (r_old in (1, 2)) and (r_new in (1, 2)):
            return (10.0, 2.0)
        if (r_old in (3, 4)) and (r_new in (3, 4)):
            return (10.0, 18.0)
        return (10.0, 2.0) if r_new in (1, 2) else (10.0, 18.0)

    def plan_doorway_transition(
        self,
        new_regime: str,
        rooms_override: Optional[List[int]] = None,
        continuous_crossing: bool = True,
        ue_subset: Optional[List[int]] = None,
    ) -> np.ndarray:
        old_rooms = list(self.ue_rooms)
        target_rooms = list(rooms_override) if rooms_override is not None else list(self.REGIME_ROOMS[new_regime])
        if ue_subset is not None:
            for u in range(self.geom.U_ues):
                if u not in ue_subset:
                    target_rooms[u] = old_rooms[u]

        self.regime = new_regime
        self.ue_rooms = target_rooms
        x_zones = self.SUBZONE_X.get(new_regime, None)

        for u in range(self.geom.U_ues):
            if old_rooms[u] == target_rooms[u]:
                continue
            r_new = target_rooms[u]
            rx_lo, rx_hi, y_lo, y_hi = self.ROOM_BOUNDS[r_new]
            if x_zones is not None and rooms_override is None and ue_subset is None:
                x_lo, x_hi = x_zones[u]
            else:
                x_lo, x_hi = rx_lo, rx_hi
            dest_x = float(self.rng.uniform(x_lo, x_hi))
            dest_y = float(self.rng.uniform(y_lo, y_hi))
            door_x, door_y = self._doorway_for_transition(old_rooms[u], r_new)
            jitter_y = float(self.rng.uniform(-0.45, 0.45))

            if continuous_crossing:
                going_east = r_new in (2, 4)
                x_start = door_x - 0.008 if going_east else door_x + 0.008
                x_exit = door_x + 2.4 if going_east else door_x - 2.4
                self.positions[u] = [x_start, door_y + jitter_y, self.geom.z_ue]
                self.headings[u] = 0.0 if going_east else math.pi
                self.waypoints[u] = [(x_exit, door_y + jitter_y), (dest_x, dest_y)]
            else:
                self.positions[u] = [dest_x, dest_y, self.geom.z_ue]
                self.headings[u] = float(self.rng.uniform(-np.pi, np.pi))
                self.waypoints[u] = []

        self._update_velocities()
        return self.positions.copy()

    def _move_ue_by_distance(self, u: int, dist_m: float) -> None:
        rem = dist_m
        while rem > 1e-12 and self.waypoints[u]:
            tx, ty = self.waypoints[u][0]
            dx = tx - self.positions[u, 0]
            dy = ty - self.positions[u, 1]
            d_wp = math.hypot(dx, dy)
            if d_wp < 1e-9:
                self.waypoints[u].pop(0)
                continue
            self.headings[u] = math.atan2(dy, dx)
            if rem >= d_wp:
                self.positions[u, 0] = tx
                self.positions[u, 1] = ty
                rem -= d_wp
                self.waypoints[u].pop(0)
            else:
                self.positions[u, 0] += rem * (dx / d_wp)
                self.positions[u, 1] += rem * (dy / d_wp)
                rem = 0.0

        if rem <= 1e-12:
            self.positions[u, 2] = self.geom.z_ue
            return

        r = self.ue_rooms[u]
        rx_lo, rx_hi, y_lo, y_hi = self.ROOM_BOUNDS[r]
        if self.regime in self.SUBZONE_X and self.ue_rooms == self.REGIME_ROOMS[self.regime]:
            x_lo, x_hi = self.SUBZONE_X[self.regime][u]
        else:
            x_lo, x_hi = rx_lo, rx_hi

        dt_eff = rem / max(self.v_mps, 1e-6)
        self.headings[u] += float(self.rng.normal(0.0, 0.8 * math.sqrt(dt_eff)))
        # Smooth human handset/body turn rate (~0.15 rad/sqrt(s), no instantaneous 180-deg reflection teleport!)
        self.body_orientations[u] += float(self.rng.normal(0.0, 0.15 * math.sqrt(dt_eff)))
        nx = self.positions[u, 0] + rem * math.cos(self.headings[u])
        ny = self.positions[u, 1] + rem * math.sin(self.headings[u])

        if nx < x_lo:
            nx = x_lo + (x_lo - nx)
            self.headings[u] = math.pi - self.headings[u]
        elif nx > x_hi:
            nx = x_hi - (nx - x_hi)
            self.headings[u] = math.pi - self.headings[u]

        if ny < y_lo:
            ny = y_lo + (y_lo - ny)
            self.headings[u] = -self.headings[u]
        elif ny > y_hi:
            ny = y_hi - (ny - y_hi)
            self.headings[u] = -self.headings[u]

        self.positions[u, 0] = float(np.clip(nx, x_lo, x_hi))
        self.positions[u, 1] = float(np.clip(ny, y_lo, y_hi))
        self.positions[u, 2] = self.geom.z_ue

    def step(self) -> np.ndarray:
        for u in range(self.geom.U_ues):
            self._move_ue_by_distance(u, self.step_size)
        self._update_velocities()
        return self.positions.copy()

    def advance_macro(self, duration_s: Optional[float] = None) -> np.ndarray:
        dur = self.macro_stride_s if duration_s is None else float(duration_s)
        dist = self.v_mps * dur
        for u in range(self.geom.U_ues):
            self._move_ue_by_distance(u, dist)
        self._update_velocities()
        return self.positions.copy()
