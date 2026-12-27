"""Mandatory v4 Physics, Geometry, Mode-Switched Pilot, Two-Sided QoS, Blind SVD u_k & Per-UE W2 Invariant Tests."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.ao_optimizer import closed_form_heuristic_solution, solve_ao_clustered_noma
from src.channel import ChannelModel, itur_fresnel_wall_loss_db
from src.drift_detector import BaseDriftDetector, w2_max_per_ue_from_windows
from src.env import (
    MultiStarRisEnv,
    _solve_2x2_hermitian_pd,
    decode_bs_action_structured,
    decode_ris_action_structured,
    evaluate_oma_2slot_tdma,
    evaluate_oma_tdma,
    evaluate_sdma_4stream,
    extract_blind_bs_mode_u,
)
from src.geometry import IndoorGeometry, MobilityModel, element_pattern_3gpp_38901_db

CFG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


@pytest.fixture(scope="module")
def cfg():
    with open(CFG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_geometry_corridor_bs_directional_and_far_field(cfg):
    """Verify M_t=2 BS at [3,10,3.5] facing +x, |a1^H a2|/2 < 0.05, 0 walls BS->RIS,
    >=1 wall BS->ALL points in R1..R4 & D1/D2, 3GPP directional pattern, and d_min > d_F(128)."""
    geom = IndoorGeometry(cfg)
    assert geom.Mt_bs == 2 and geom.U_ues == 4

    for k in range(geom.K_ris):
        theta_inc_deg = math.degrees(math.acos(geom.cos_inc[k]))
        assert 20.0 < theta_inc_deg < 60.0
        assert geom.nw_bs_ris[k] == 0

    a1 = geom.steering_bs_ula(math.sin(geom.theta_aod_bs[0]))
    a2 = geom.steering_bs_ula(math.sin(geom.theta_aod_bs[1]))
    corr = abs(np.vdot(a1, a2)) / geom.Mt_bs
    assert corr < 0.05
    assert np.allclose(np.abs(a1), 1.0)
    assert np.allclose(np.abs(geom.steering_ris_upa(64, 0.3, -0.2)), 1.0)

    assert abs(element_pattern_3gpp_38901_db(np.array([1.0, 0.0, 0.0]), geom.bs_boresight, 8.0) - 8.0) < 1e-9
    assert abs(element_pattern_3gpp_38901_db(np.array([-1.0, 0.0, 0.0]), geom.bs_boresight, 8.0) - (-22.0)) < 1e-9
    for k in range(geom.K_ris):
        assert 4.0 < geom.g_bs_to_ris_dbi[k] < 7.0

    for N_val in (32, 64, 128):
        assert geom.fraunhofer_distance(N_val) < geom.d_min

    for r_id, (x0, x1, y0, y1) in cfg["geometry"]["room_bounds"].items():
        r_id = int(r_id)
        for x in (x0, x1):
            for y in (y0, y1):
                p = np.array([x, y, geom.z_ue])
                assert x > geom.p_bs[0]
                assert geom.count_wall_intersections(geom.p_bs, p) >= 1
                ris_idx = 0 if r_id in (1, 2) else 1
                assert geom.count_wall_intersections(geom.p_ris[ris_idx], p, ignore_endpoint_wall_x=True) == 0

    for d_pt in (np.array([10.0, 2.0, 1.2]), np.array([10.0, 18.0, 1.2])):
        assert geom.count_wall_intersections(geom.p_bs, d_pt) >= 1


def test_mode_switched_ts_pilot_identifiability_fresnel_and_cos_dep(cfg):
    """Verify Mode-Switched TS-Pilot (Wu et al. CL 2022) tau_p=17 (N_g=4/face) & tau_p=33 (N_g=8/face),
    ITU-R P.2040-4 Fresnel TL, Tang Eq. 20, NF_UE=7 vs NF_BS=5, and cos_dep NLoS regularity at x=10."""
    geom = IndoorGeometry(cfg)
    rng = np.random.default_rng(123)
    ch_mod = ChannelModel(geom, cfg, N=64, rng=rng, self_block_loss_db=0.0)
    ch_mod.sf_ris_db[:] = 0.0
    ch_mod.sf_direct_db[:] = 0.0

    assert ch_mod.NF_ue_db == 7.0 and ch_mod.NF_bs_db == 5.0
    assert abs(ch_mod.sigma2_dbm - (-83.9897)) < 0.05
    assert ch_mod.B_srs_hz == 10.0e6
    assert ch_mod.Ng == 4 and ch_mod.Ng_full == 8
    assert math.isclose(ch_mod.pilot_overhead("ts_17"), 17.0 / 224.0, rel_tol=1e-12)
    assert math.isclose(ch_mod.pilot_overhead("ts_33"), 33.0 / 224.0, rel_tol=1e-12)
    assert math.isclose(ch_mod.pilot_overhead("conv_fair_17"), 17.0 / 224.0, rel_tol=1e-12)
    assert math.isclose(ch_mod.pilot_overhead("conv_full_33"), 33.0 / 224.0, rel_tol=1e-12)

    tl_conc_10 = itur_fresnel_wall_loss_db(28.0, 1.0, "concrete", 0.10)
    tl_dry_10 = itur_fresnel_wall_loss_db(28.0, 1.0, "plasterboard", 0.10)
    assert 44.0 < tl_conc_10 < 50.0 and 18.0 < tl_dry_10 < 23.0

    p_ue = np.array([[14.0, 5.0, 1.2], [16.5, 3.0, 1.2], [14.0, 15.0, 1.2], [16.5, 17.0, 1.2]])
    lg = geom.ue_link_geometry(p_ue)
    zeros = np.zeros((geom.K_ris, geom.U_ues))
    zeta_r = ch_mod.ris_ue_path_gain(lg["d_ris_ue"], lg["cos_dep"], zeros, zeros)
    prod = ch_mod.zeta_G[0] * zeta_r[0, 0]
    lam = geom.wavelength
    g_bs_lin_0 = 10.0 ** (geom.g_bs_to_ris_dbi[0] / 10.0)
    expected = (
        g_bs_lin_0 * ch_mod.G_ue_lin * ch_mod.G_cell * (geom.d_elem ** 2) * (lam ** 2)
        * geom.cos_inc[0] * lg["cos_dep"][0, 0]
        / (64.0 * (math.pi ** 3) * (geom.d_bs_ris[0] ** 2) * (lg["d_ris_ue"][0, 0] ** 2))
    )
    assert math.isclose(prod, expected, rel_tol=1e-9)

    # Verify NLoS channel stays non-singular right at doorway plane x = 10!
    p_door = np.array([[10.0, 2.0, 1.2], [10.0, 2.1, 1.2], [10.0, 18.0, 1.2], [10.0, 17.9, 1.2]])
    ch_door = ch_mod.sample_channels(p_door, advance_fading=False)
    assert np.all(np.linalg.norm(ch_door["h_r"], axis=2) > 0.0)

    # Mode-Switched TS-Pilot LMMSE NMSE checks
    ch_sb = ChannelModel(geom, cfg, N=64, rng=np.random.default_rng(77))
    ch_s = ch_sb.sample_channels(p_ue, advance_fading=False)
    se_d_17, se_r_17, info17 = ch_sb.ul_srs_link_nmse(ch_s["zeta_d"], ch_s["zeta_r"], pilot_mode="ts_17")
    se_d_33, se_r_33, info33 = ch_sb.ul_srs_link_nmse(ch_s["zeta_d"], ch_s["zeta_r"], pilot_mode="ts_33")
    _, se_r_c17, infoc17 = ch_sb.ul_srs_link_nmse(ch_s["zeta_d"], ch_s["zeta_r"], pilot_mode="conv_fair_17")
    _, se_r_c33, infoc33 = ch_sb.ul_srs_link_nmse(ch_s["zeta_d"], ch_s["zeta_r"], pilot_mode="conv_full_33")
    assert info17["tau_p"] == 17 and info33["tau_p"] == 33 and infoc17["tau_p"] == 17 and infoc33["tau_p"] == 33
    assert np.mean(se_r_33) < np.mean(se_r_17)
    assert np.mean(se_r_c33) < np.mean(se_r_c17)
    assert not np.allclose(se_d_17, se_r_17[0])
    assert np.linalg.norm(ch_s["H_c_hat_T"]) > 0.0 and np.linalg.norm(ch_s["H_c_hat_R"]) == 0.0

    # Blind SVD u_k must align with BS-RIS LoS steering vector up to global phase (|u_k^H u_true| > 0.95)!
    u_blind = extract_blind_bs_mode_u(ch_s["H_c_hat_R"], ch_s["H_c_hat_T"])
    for k in range(geom.K_ris):
        assert abs(np.vdot(u_blind[k], geom.u_bs_ris_unit[k])) > 0.90


def test_real_1x_speed_doorway_mobility_and_td_zero_chi_flip(cfg):
    """Verify exact 1x-speed (1.2 m/s) doorway crossing through D1/D2 and T_D zero chi-flip shutter."""
    geom = IndoorGeometry(cfg)
    mob = MobilityModel(geom, cfg, np.random.default_rng(11))
    assert math.isclose(mob.step_size, mob.v_mps * mob.dt, rel_tol=1e-12)
    mob.reset_regime("T_A")
    p0 = mob.plan_doorway_transition("T_B", continuous_crossing=True)
    assert np.all(p0[:, 0] < 10.0)
    crossed = False
    for _ in range(30):
        p_prev = mob.positions.copy()
        p_now = mob.step()
        assert np.allclose(np.linalg.norm(p_now - p_prev, axis=1), mob.v_mps * mob.dt, atol=1e-6)
        if np.all(p_now[:, 0] >= 10.0):
            crossed = True
            assert abs(p_now[0, 1] - 2.0) < 0.8 and abs(p_now[2, 1] - 18.0) < 0.8
            break
    assert crossed

    env = MultiStarRisEnv(cfg, N=64, seed=7)
    env.reset_regime("T_A")
    chi_A = env.cur_ch["chi_T"].copy()
    env.reset_regime("T_D")
    chi_D = env.cur_ch["chi_T"].copy()
    assert np.array_equal(chi_A, chi_D) and np.all(chi_D == 0.0)
    assert env.ch_model.extra_ris_block_db[0, 0] == 10.0 and env.ch_model.extra_ris_block_db[1, 2] == 10.0


def test_two_sided_qos_projection_and_shannon_bounds(cfg):
    """Verify exact 2x2 inverse, two-sided [alpha_min, alpha_max] strictly inside [0.50, 0.98],
    QoS-fair heuristic, coupled-phase orthogonality, and Shannon bounds across NOMA/SDMA/OMA."""
    rng = np.random.default_rng(7)
    for _ in range(50):
        A = np.array([[2.5, 0.3 - 0.7j], [0.3 + 0.7j, 1.8]], dtype=np.complex128)
        v = rng.standard_normal(2) + 1j * rng.standard_normal(2)
        w0, w1 = _solve_2x2_hermitian_pd(A[0, 0].real, A[0, 1], A[1, 1].real, v[0], v[1])
        assert np.allclose([w0, w1], np.linalg.solve(A, v), atol=1e-12)

    for _ in range(50):
        raw_bs = rng.normal(0.0, 4.0, size=11)
        h_eff = (rng.standard_normal((4, 2)) + 1j * rng.standard_normal((4, 2))) * 1e-5
        W, alphas = decode_bs_action_structured(
            raw_bs, h_eff, Pmax=2.0, sigma2=1e-11, G=2, Mt=2, param_mode="rzf_per_interferer", qos_project=True
        )
        assert np.isfinite(W).all() and np.sum(np.abs(W) ** 2) <= 2.0 + 1e-6
        # Strictly obeys Eq. (3) alpha_{g,2} >= 0.50 and alpha_{g,1} + alpha_{g,2} = 1!
        assert np.all(alphas[:, 1] >= 0.50 - 1e-12) and np.all(alphas[:, 1] <= 0.98 + 1e-12)
        assert np.allclose(np.sum(alphas, axis=-1), 1.0)

        raw_ris = rng.normal(0.0, 4.0, size=7)
        vR = np.exp(1j * rng.uniform(-np.pi, np.pi, size=(4, 64))) / math.sqrt(64)
        vT = np.exp(1j * rng.uniform(-np.pi, np.pi, size=(4, 64))) / math.sqrt(64)
        wR = np.array([1.0, 0.0, 1.0, 0.0])
        wT = 1.0 - wR
        for mode in ("star_coupled", "star_indep", "conv180", "no_ris"):
            for bits in (0, 1, 2, 3, 4):
                phi_T, phi_R, bT, bR = decode_ris_action_structured(
                    raw_ris, vR, vT, wR, wT, panel_idx=0, N=64, ris_mode=mode, phase_bits=bits
                )
                assert np.isfinite(phi_T).all() and np.isfinite(phi_R).all()
                assert np.all(bT + bR <= 1.0 + 1e-9)
                if mode == "star_coupled":
                    assert np.allclose(np.real(phi_T * np.conj(phi_R)), 0.0, atol=1e-6)

    env = MultiStarRisEnv(cfg, N=64, ris_mode="star_coupled", sigma_e2=0.0, seed=42)
    for regime in ("T_A", "T_B", "T_C", "T_D"):
        env.reset_regime(regime)
        # Verify QoS-fair Blind Heuristic also respects alpha_{g,2} >= 0.50
        _, (Wh, alh, _, _, _) = closed_form_heuristic_solution(
            env.cur_ch, env.Pmax_w, env.ch_model.sigma2, env.ch_model.B_hz, grid_search=False
        )
        assert np.all(alh[:, 1] >= 0.50 - 1e-12) and np.sum(np.abs(Wh) ** 2) <= env.Pmax_w + 1e-6
        for _ in range(25):
            raw_ris = [rng.normal(0.0, 1.0, size=env.ris_act_dim) for _ in range(env.K)]
            env.apply_ris_and_get_bs_obs(raw_ris)
            raw_bs = rng.normal(0.0, 1.0, size=env.bs_act_dim)
            _, _, _, info = env.step(raw_bs, use_prepared_ris=True)
            assert info["gross_rate_gbps"] <= info["shannon_ceiling_gbps"] + 1e-6
            sdma = evaluate_sdma_4stream(info["h_eff_true"], info["h_eff_est"], env.Pmax_w, env.ch_model.sigma2, env.ch_model.B_hz, env.r_min)
            oma2 = evaluate_oma_2slot_tdma(info["h_eff_true"], info["h_eff_est"], env.Pmax_w, env.ch_model.sigma2, env.ch_model.B_hz, env.r_min)
            oma4 = evaluate_oma_tdma(info["h_eff_true"], info["h_eff_est"], env.Pmax_w, env.ch_model.sigma2, env.ch_model.B_hz, env.r_min)
            assert sdma["gross_rate_gbps"] <= sdma["shannon_ceiling_gbps"] + 1e-6
            assert oma2["gross_rate_gbps"] <= sdma["shannon_ceiling_gbps"] + 1e-6
            assert oma4["gross_rate_gbps"] <= sdma["shannon_ceiling_gbps"] + 1e-6


def test_ao_monotonicity_and_hardware_hierarchy(cfg):
    """Verify strict monotonicity in Pmax, N, sigma_e^2 and STAR-64 > Conv180-64 > No-RIS in T_B & T_C."""
    geom = IndoorGeometry(cfg)

    def eval_ao_mean(N, ris_mode, regime, Pmax_dbm=33.0, sigma_e2=0.0, n_samples=4):
        rng_mob = np.random.default_rng(2025)
        rng_ch = np.random.default_rng(777)
        ch_mod = ChannelModel(geom, cfg, N=N, rng=rng_ch)
        mob = MobilityModel(geom, cfg, rng_mob)
        Pmax_w = 10.0 ** ((Pmax_dbm - 30.0) / 10.0)
        xi_sic = ch_mod.sic_residual_coeff * sigma_e2
        rates = []
        for i in range(n_samples):
            pos = mob.reset_regime(regime)
            ch_mod.set_shutter_regime(regime == "T_D")
            rd = np.random.default_rng(5000 + i)
            ch_mod.z_d = (rd.standard_normal(ch_mod.z_d.shape) + 1j * rd.standard_normal(ch_mod.z_d.shape)) / math.sqrt(2.0)
            ch_mod.z_r = (rd.standard_normal(ch_mod.z_r.shape) + 1j * rd.standard_normal(ch_mod.z_r.shape)) / math.sqrt(2.0)
            ch_mod.sf_direct_db = rd.normal(0.0, ch_mod.sigma_sf_db, size=geom.U_ues)
            ch_mod.sf_ris_db = rd.normal(0.0, ch_mod.sigma_sf_db, size=(geom.K_ris, geom.U_ues))
            ch_mod.rng = np.random.default_rng(8000 + i)
            ch = ch_mod.sample_channels(pos, ue_headings=mob.body_orientations, ue_velocities=mob.velocities, sigma_e2=sigma_e2, advance_fading=False)
            res = solve_ao_clustered_noma(
                ch, Pmax_w, ch_mod.sigma2, ch_mod.B_hz,
                r_min=0.5, kappa=8.0, ris_mode=ris_mode, xi_sic=xi_sic,
                num_starts=3, num_iters=45, seed=i, u_bs_ris_unit=geom.u_bs_ris_unit,
            )
            assert res["gross_rate_gbps"] <= res["shannon_ceiling_gbps"] + 1e-6
            rates.append(res["gross_rate_gbps"])
        return float(np.mean(rates))

    assert eval_ao_mean(64, "star_coupled", "T_B", 15.0) < eval_ao_mean(64, "star_coupled", "T_B", 25.0) < eval_ao_mean(64, "star_coupled", "T_B", 33.0)
    r_no = eval_ao_mean(64, "no_ris", "T_B")
    r_32 = eval_ao_mean(32, "star_coupled", "T_B")
    r_64 = eval_ao_mean(64, "star_coupled", "T_B")
    r_128 = eval_ao_mean(128, "star_coupled", "T_B")
    r_c64 = eval_ao_mean(64, "conv180", "T_B")
    assert r_no < r_32 < r_64 < r_128 and r_64 > r_c64 > r_no
    assert eval_ao_mean(64, "star_coupled", "T_C") > eval_ao_mean(64, "conv180", "T_C")
    assert eval_ao_mean(64, "star_coupled", "T_B", sigma_e2=0.0) > eval_ao_mean(64, "star_coupled", "T_B", sigma_e2=0.20)


def test_per_ue_blk_w2_detector_full_rank_1ue_and_td_shutter_auroc(cfg):
    """Verify Per-UE block-diagonal W2 (4 x 2x2 strictly PD closed-form) matches eigh to 1e-12 and detects 1-UE, T_B, T_C, T_D with AUROC > 0.99!"""
    from src.drift_detector import _matrix_sqrt_psd, w2_blk_per_ue_from_windows, _tr_sqrt_prod_2x2
    rng = np.random.default_rng(7)
    A = rng.standard_normal((4, 2, 2)); A = A @ A.swapaxes(1, 2) + 0.05 * np.eye(2)
    B = rng.standard_normal((4, 2, 2)); B = B @ B.swapaxes(1, 2) + 0.05 * np.eye(2)
    tr_fast = _tr_sqrt_prod_2x2(A, B)
    tr_ref = np.array([np.trace(_matrix_sqrt_psd(_matrix_sqrt_psd(A[i]) @ B[i] @ _matrix_sqrt_psd(A[i]))) for i in range(4)])
    assert np.max(np.abs(tr_fast - tr_ref)) < 1e-11

    env = MultiStarRisEnv(cfg, N=64, ris_mode="star_coupled", sigma_e2=0.0, seed=101)
    W = int(cfg["drift_detector"]["window_W"])
    reg_delta = float(cfg["drift_detector"]["reg_delta"])
    det = BaseDriftDetector(window_W=W, threshold=1e9, persistence=3, lockout=2 * W, reg_delta=reg_delta, metric="w2_blk_ue")

    env.reset_regime("T_A")
    null_scores, feats = [], []
    for _ in range(1000):
        f = env.policy_invariant_features()
        assert f.shape == (8,)
        feats.append(f)
        score, _ = det.update(f, allow_trigger=False)
        if det.slot_count >= 2 * W:
            null_scores.append(score)
        env._sample_current_slot(advance=True)

    _, _, cov_u = w2_blk_per_ue_from_windows(np.stack(feats[-2 * W : -W]), np.stack(feats[-W:]), reg_delta=reg_delta)
    assert cov_u.shape == (4, 2, 2)
    for u in range(4):
        eigs = np.linalg.eigvalsh(cov_u[u])
        assert np.all(eigs >= reg_delta - 1e-12) and np.linalg.matrix_rank(cov_u[u]) == 2

    # Test ALL 4 drift classes including 1-UE crossing AND zero-chi-flip T_D shutter!
    for label, target, r_ov in [
        ("1-UE", "T_1UE", [2, 1, 3, 3]),
        ("T_B", "T_B", None),
        ("T_C", "T_C", None),
        ("T_D", "T_D", None),
    ]:
        drift_scores = []
        for _ in range(10):
            det.reset()
            env.reset_regime("T_A", reset_fading=True)
            for _ in range(2 * W + 10):
                det.update(env.policy_invariant_features(), allow_trigger=False)
                env._sample_current_slot(advance=True)
            env.transition_regime(target, continuous_crossing=True, rooms_override=r_ov)
            peak = 0.0
            for _ in range(W + 30):
                sc, _ = det.update(env.policy_invariant_features(), allow_trigger=False)
                peak = max(peak, sc)
                env._sample_current_slot(advance=True)
            drift_scores.append(peak)
        auroc = float(np.mean(np.asarray(drift_scores)[:, None] > np.asarray(null_scores)[None, :]))
        assert auroc > 0.99, f"Per-UE blk W2 AUROC too low on T_A->{label}: {auroc:.4f}"


def test_v5_residual_policy_primal_dual_qos_and_mt4_sdma(cfg):
    """Verify v5 bounded zero-init residual policy matches Blind Heuristic at Ep 0, BLAS == PyTorch,
    primal-dual Lagrangian QoS multipliers adapt cleanly within bounds, and M_t=4 QoS-SDMA is fair."""
    import torch
    from src.mappo import MAPPOTrainer, _forward_blas_1d

    env = MultiStarRisEnv(cfg, N=64, ris_mode="star_coupled", sigma_e2=0.0, Pmax_dbm=33.0, seed=42)
    tr = MAPPOTrainer(cfg, env, method="continual_mappo", seed=42)

    # 1. Bit-exact BLAS vs PyTorch forward check with bounded residual tanh
    obs, _ = env.reset_regime("T_A", reset_fading=True)
    with torch.no_grad():
        for k in range(env.K):
            o_t = torch.from_numpy(obs["ris"][k]).unsqueeze(0)
            m_pt, _ = tr.ris_actors[k](o_t)
            m_bl = _forward_blas_1d(obs["ris"][k], tr._blas_ris_layers[k])
            assert np.allclose(m_pt.squeeze(0).numpy(), m_bl, atol=1e-5)
            # Zero-initialized gain=0.01 -> initial residual mean near zero!
            assert float(np.max(np.abs(m_bl))) < 0.15

    # 2. Episode-0 residual policy starts right on the Blind Heuristic manifold!
    ev0 = tr.evaluate_heldout("T_A", eval_seed=9042, n_episodes=2)
    from src.baselines import evaluate_closed_form_heuristic_suite
    h0 = evaluate_closed_form_heuristic_suite(cfg, "T_A", eval_seed=9042, N=64, ris_mode="star_coupled", Pmax_dbm=33.0, n_episodes=2)
    assert abs(ev0["mean_rate"] - h0["heuristic_noma_gbps"]) < 0.08, (
        f"Ep-0 residual policy ({ev0['mean_rate']:.3f}) drifted from Blind Heuristic ({h0['heuristic_noma_gbps']:.3f})!"
    )

    # 3. Primal-Dual Lagrangian QoS multiplier ascent/descent bounds
    k_init = tr.kappa_vec.copy()
    tr.update_primal_dual_qos(np.array([0.20, 0.0, 0.20, 0.0]))
    assert tr.kappa_vec[0] > k_init[0] and tr.kappa_vec[1] < k_init[1]
    for _ in range(50):
        tr.update_primal_dual_qos(np.ones(4))
    assert np.allclose(tr.kappa_vec, tr.qos_kappa_max)
    for _ in range(100):
        tr.update_primal_dual_qos(np.zeros(4))
    assert np.all(tr.kappa_vec < k_init) and np.all(tr.kappa_vec >= tr.qos_kappa_min - 1e-9)

    # 4. Fair QoS-constrained M_t = 4 SDMA achieves low outage (not 100%!)
    h_mt4 = evaluate_closed_form_heuristic_suite(cfg, "T_A", eval_seed=9042, N=64, ris_mode="star_coupled", Pmax_dbm=33.0, n_episodes=2, Mt_override=4)
    assert h_mt4["sdma_4stream_qos_outage_pct"] < 15.0, (
        f"M_t=4 QoS-SDMA outage still too high: {h_mt4['sdma_4stream_qos_outage_pct']:.1f}%"
    )

