"""CTDE Continual MAPPO Engine (v4) — Speed-Engineered BS-Hosted Execution & 6-Phase Benchmarks.

Key v4 scientific & speed upgrades:
  1) Exact FIFO-before-drift contamination guard (Alg. 1): on slot t, checks drift FIRST; pushes
     to Q_W -> D_prev ONLY if no drift fires on slot t, eliminating any post-drift leakage!
  2) Per-UE Blind Max Regularized W2 detector (`w2_max_ue`) default + skips W2 completely on
     non-W2 methods (`standard_mappo`, `oracle_ewc`, `periodic_ewc`, `continual_clear`, `specialist`, `joint`).
  3) Fast C/BLAS FP32 actor/critic inference cache during rollouts (~3x faster, exact same math)
     + Process-local 400-slot HeldoutSuiteCache with vectorized batched evaluation (~30x faster!).
  4) Honest Pre-Adapt `T_D` Zero-Shot (start of Phase 2, apples-to-apples vs frozen Joint) AND
     Post-Adapt `T_D` + full 6-phase held-out trajectory (`Ep. 1..480`) + homogeneous per-regime
     QoS outages across ALL 4 regimes (`T_A, T_B, T_C, T_D`) + Joint Naive-FT-on-T_D forgetting check!
"""

from __future__ import annotations

import copy
import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

torch.distributions.Distribution.set_default_validate_args(False)
_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)

from .drift_detector import BaseDriftDetector
from .env import (
    MultiStarRisEnv,
    compute_effective_channels,
    compute_effective_channels_blind,
    compute_heuristic_bs_action,
    compute_heuristic_ris_action_from_obs,
    decode_bs_action_structured,
    decode_ris_action_structured,
    evaluate_clustered_noma,
)
from .ewc import CleanTransition, ReplayBCBuffer, TwoBufferConsolidator
from .networks import (
    CentralizedCritic,
    GaussianMLPActor,
    RunningMeanStd,
    count_model_parameters,
)

REGIME_SEED_BASE = {"T_A": 9000, "T_B": 9100, "T_C": 9200, "T_D": 9300}

# Process-local cache of pre-generated 400-slot exogenous held-out channel & blind-basis suites
_HELDOUT_SUITE_CACHE: Dict[tuple, dict] = {}


def _extract_mlp_blas(module: nn.Module, is_critic: bool = False):
    layers = []
    for m in module.net:
        if isinstance(m, nn.Linear):
            layers.append((
                "linear",
                np.ascontiguousarray(m.weight.detach().numpy(), dtype=np.float32),
                np.ascontiguousarray(m.bias.detach().numpy(), dtype=np.float32),
            ))
        elif isinstance(m, nn.LayerNorm):
            layers.append((
                "ln",
                np.ascontiguousarray(m.weight.detach().numpy(), dtype=np.float32),
                np.ascontiguousarray(m.bias.detach().numpy(), dtype=np.float32),
                float(m.eps),
            ))
        elif isinstance(m, nn.Tanh):
            layers.append(("tanh",))
    if not is_critic:
        layers.append((
            "linear",
            np.ascontiguousarray(module.mean_head.weight.detach().numpy(), dtype=np.float32),
            np.ascontiguousarray(module.mean_head.bias.detach().numpy(), dtype=np.float32),
        ))
        rb = float(getattr(module, "residual_bound", 0.0))
        if rb > 0.0:
            layers.append(("res_tanh", np.float32(rb), np.float32(1.0 / rb)))
        std_np = np.exp(np.clip(module.log_std.detach().numpy(), -3.0, 0.5)).astype(np.float32)
        return layers, std_np
    return layers


def _forward_blas_1d(x: np.ndarray, layers) -> np.ndarray:
    h = x
    for item in layers:
        kind = item[0]
        if kind == "linear":
            h = item[1] @ h + item[2]
        elif kind == "ln":
            mu = float(h.mean())
            diff = h - mu
            var = float(np.dot(diff, diff)) / diff.size
            h = diff * (1.0 / math.sqrt(var + item[3])) * item[1] + item[2]
        elif kind == "tanh":
            h = np.tanh(h)
        elif kind == "res_tanh":
            h = item[1] * np.tanh(h * item[2])
    return h


def _forward_blas_batch(X: np.ndarray, layers) -> np.ndarray:
    """Batched FP32 MLP forward pass for (B, D) input."""
    H = X
    for item in layers:
        kind = item[0]
        if kind == "linear":
            H = H @ item[1].T + item[2][None, :]
        elif kind == "ln":
            mu = np.mean(H, axis=-1, keepdims=True)
            diff = H - mu
            var = np.mean(diff * diff, axis=-1, keepdims=True)
            H = (diff / np.sqrt(var + item[3])) * item[1][None, :] + item[2][None, :]
        elif kind == "tanh":
            H = np.tanh(H)
        elif kind == "res_tanh":
            H = item[1] * np.tanh(H * item[2])
    return H


def make_eval_env_from(env: MultiStarRisEnv, eval_seed: int) -> MultiStarRisEnv:
    """Clone environment configuration onto an isolated held-out seed (never mutating training env)."""
    return MultiStarRisEnv(
        env.cfg,
        N=env.N,
        ris_mode=env.ris_mode,
        sigma_e2=env.sigma_e2,
        Pmax_dbm=env.Pmax_dbm,
        seed=eval_seed,
        velocity_mps=env.ch_model.v_mps,
        self_block_loss_db=env.ch_model.self_block_loss_db,
        self_blocking_mode=env.self_blocking_mode,
        wall_loss_override_db=env.ch_model.wall_loss_override_db,
        wall_material=env.ch_model.wall_material,
        wall_thickness_m=env.ch_model.wall_thickness_m,
        insertion_loss_db=env.ch_model.insertion_loss_db,
        phase_bits=env.phase_bits,
        obs_mode=env.obs_mode,
        reward_mode=env.reward_mode,
        bs_param_mode=env.bs_param_mode,
        ris_param_mode=env.ris_param_mode,
        clamp_floor=env.clamp_floor,
        aging_model=env.aging_model,
        pilot_mode_srs=env.pilot_mode_srs,
        kappa_override=env.kappa,
    )


def _get_or_build_heldout_suite(
    env: MultiStarRisEnv, regime: str, eval_seed: int, n_episodes: int, lag_slots_override: Optional[int] = None
) -> dict:
    """Pre-generate exact exogenous 400-slot held-out channel & blind RIS basis suite ONCE per key."""
    key = (
        regime,
        int(eval_seed),
        int(n_episodes),
        int(env.N),
        str(env.ris_mode),
        round(float(env.sigma_e2), 6),
        round(float(env.ch_model.v_mps), 4),
        round(float(env.ch_model.self_block_loss_db), 3),
        str(env.self_blocking_mode),
        str(env.ch_model.wall_loss_override_db),
        str(env.ch_model.wall_material),
        round(float(env.ch_model.wall_thickness_m), 4),
        round(float(env.ch_model.insertion_loss_db), 3),
        str(env.aging_model),
        str(env.pilot_mode_srs),
        int(env.Mt),
        int(env.Ng),
        lag_slots_override,
    )
    cached = _HELDOUT_SUITE_CACHE.get(key)
    if cached is not None:
        return cached

    ev_env = make_eval_env_from(env, eval_seed)
    T_ep = ev_env.T_ep
    M = n_episodes * T_ep
    K, U, N, Mt = ev_env.K, ev_env.U, ev_env.N, ev_env.Mt

    ris_obs = [np.empty((M, ev_env.ris_obs_dim), dtype=np.float32) for _ in range(K)]
    vR = np.empty((M, K, U, N), dtype=np.complex128)
    vT = np.empty((M, K, U, N), dtype=np.complex128)
    wR = np.empty((M, K, U), dtype=np.float64)
    wT = np.empty((M, K, U), dtype=np.float64)
    h_d = np.empty((M, U, Mt), dtype=np.complex128)
    H_c = np.empty((M, K, U, N, Mt), dtype=np.complex128)
    h_d_hat = np.empty((M, U, Mt), dtype=np.complex128)
    H_c_hat_R = np.empty((M, K, U, N, Mt), dtype=np.complex128)
    H_c_hat_T = np.empty((M, K, U, N, Mt), dtype=np.complex128)
    chi_T = np.empty((M, K, U), dtype=np.float64)
    chi_R = np.empty((M, K, U), dtype=np.float64)
    xi_sics = np.empty(M, dtype=np.float64)

    idx = 0
    for _ in range(n_episodes):
        ev_env.mobility.reset_regime(regime)
        ev_env.ch_model.set_shutter_regime(regime == "T_D")
        ev_env.ch_model.reset_fading()
        ev_env._sample_current_slot(advance=False, lag_slots_override=lag_slots_override)
        obs, _ = ev_env._build_slot_observations(build_bs_obs=False)
        for _ in range(T_ep):
            ch = ev_env.cur_ch
            for k in range(K):
                ris_obs[k][idx] = obs["ris"][k]
                vR[idx, k] = ev_env.cur_v_basis_R[k]
                vT[idx, k] = ev_env.cur_v_basis_T[k]
                wR[idx, k] = ev_env.cur_w_side_R[k]
                wT[idx, k] = ev_env.cur_w_side_T[k]
            h_d[idx] = ch["h_d"]
            H_c[idx] = ch["H_c"]
            h_d_hat[idx] = ch["h_d_hat"]
            H_c_hat_R[idx] = ch["H_c_hat_R"]
            H_c_hat_T[idx] = ch["H_c_hat_T"]
            chi_T[idx] = ch["chi_T"]
            chi_R[idx] = ch["chi_R"]
            xi_sics[idx] = ev_env.compute_xi_sic(lag_slots_override=lag_slots_override)
            idx += 1
            ev_env._sample_current_slot(advance=True, lag_slots_override=lag_slots_override)
            obs, _ = ev_env._build_slot_observations(build_bs_obs=False)

    suite = {
        "M": M,
        "T_ep": T_ep,
        "n_episodes": n_episodes,
        "ris_obs": ris_obs,
        "vR": vR,
        "vT": vT,
        "wR": wR,
        "wT": wT,
        "h_d": h_d,
        "H_c": H_c,
        "h_d_hat": h_d_hat,
        "H_c_hat_R": H_c_hat_R,
        "H_c_hat_T": H_c_hat_T,
        "chi_T": chi_T,
        "chi_R": chi_R,
        "xi_sics": xi_sics,
        "sigma": float(ev_env.ch_model.sigma),
        "sigma2": float(ev_env.ch_model.sigma2),
        "B_hz": float(ev_env.ch_model.B_hz),
        "clamp_floor": float(ev_env.clamp_floor),
        "tri_idx": ev_env._tri_idx,
    }
    # Cap cache at 24 suites (~80 MB max) so worker memory stays tiny
    if len(_HELDOUT_SUITE_CACHE) >= 24:
        _HELDOUT_SUITE_CACHE.pop(next(iter(_HELDOUT_SUITE_CACHE)))
    _HELDOUT_SUITE_CACHE[key] = suite
    return suite


class MAPPOTrainer:
    """Unified BS-Hosted Same-Slot CTDE MAPPO / Continual MAPPO Engine (v4)."""

    def __init__(
        self,
        cfg: dict,
        env: MultiStarRisEnv,
        method: str = "continual_mappo",
        detector_metric: Optional[str] = None,
        detector_threshold: Optional[float] = None,
        lambda_actor_override: Optional[float] = None,
        lambda_critic_override: Optional[float] = None,
        gamma_override: Optional[float] = None,
        ewc_gamma_override: Optional[float] = None,
        replay_bc_coef_override: Optional[float] = None,
        use_fifo_delay: bool = True,
        buffer_strategy: str = "reservoir",
        use_delayed_snapshot: bool = True,
        normalize_fisher: bool = True,
        use_residual_policy: Optional[bool] = None,
        use_primal_dual_qos: Optional[bool] = None,
        residual_init_log_std_override: Optional[float] = None,
        qos_target_violation_override: Optional[float] = None,
        qos_dual_lr_override: Optional[float] = None,
        seed: int = 42,
    ):
        self.cfg = cfg
        self.env = env
        self.method = method
        self.seed = seed

        torch.manual_seed(seed)
        np.random.seed(seed)
        self._np_rng = np.random.default_rng(seed + 7777)

        m_cfg = cfg["marl"]
        d_cfg = cfg["drift_detector"]

        self.T_ep = int(m_cfg["T_ep_slots"])
        self.gamma = float(m_cfg["gamma"] if gamma_override is None else gamma_override)
        self.gae_lambda = float(m_cfg["gae_lambda"])
        self.clip_eps = float(m_cfg["clip_eps"])
        self.ppo_epochs = int(m_cfg["ppo_epochs"])
        self.update_every_ep = int(m_cfg["update_every_episodes"])
        self.minibatch_size = int(m_cfg["minibatch_size"])
        self.c1_vf = float(m_cfg["value_loss_coef"])
        self.c2_ent = float(m_cfg["entropy_coef"])
        self.max_grad_norm = float(m_cfg["max_grad_norm"])
        self.lr_actor = float(m_cfg["lr_actor"])
        self.lr_critic = float(m_cfg["lr_critic"])
        self.warmup_ep = int(d_cfg["warmup_episodes"])
        self.periodic_interval = int(m_cfg["periodic_ewc_interval"])

        # v5 Upgrade 1: Bounded Zero-Initialized Residual Physics-Informed Policy
        self.use_residual_policy = bool(
            m_cfg.get("use_residual_policy", True) if use_residual_policy is None else use_residual_policy
        )
        # Note: unconstrained_bf ablation has no structured RZF heuristic, so fall back to direct policy there
        if env.bs_param_mode == "unconstrained_bf":
            self.use_residual_policy = False
        self.residual_init_gain = float(m_cfg.get("residual_init_gain", 0.01)) if self.use_residual_policy else 0.1
        self.init_log_std = float(
            residual_init_log_std_override
            if residual_init_log_std_override is not None
            else (m_cfg.get("residual_init_log_std", -1.1) if self.use_residual_policy else -0.4)
        )
        self.residual_bound = float(m_cfg.get("residual_bound", 6.0)) if self.use_residual_policy else 0.0
        self.residual_nu_base = float(m_cfg.get("residual_nu_base", -3.5))
        self._a_heur_bs = compute_heuristic_bs_action(env.bs_param_mode, env.G, env.Mt)

        # v5 Upgrade 2: Online Primal-Dual Adaptive Lagrangian QoS Control
        self.use_primal_dual_qos = bool(
            m_cfg.get("use_primal_dual_qos", True) if use_primal_dual_qos is None else use_primal_dual_qos
        )
        self.qos_target_violation = float(
            m_cfg.get("qos_target_violation", 0.015)
            if qos_target_violation_override is None
            else qos_target_violation_override
        )
        self.qos_dual_lr = float(
            m_cfg.get("qos_dual_lr", 10.0) if qos_dual_lr_override is None else qos_dual_lr_override
        )
        self.qos_kappa_min = float(m_cfg.get("qos_kappa_min", 4.0))
        self.qos_kappa_max = float(m_cfg.get("qos_kappa_max", 45.0))
        self.kappa_vec = np.full(env.U, float(env.kappa), dtype=np.float64)
        self.env.kappa_vec = self.kappa_vec.copy()

        h_bs = int(m_cfg["hidden_dim_bs"])
        h_ris = int(m_cfg["hidden_dim_ris"])
        h_cr = int(m_cfg["hidden_dim_critic"])

        self.bs_actor = GaussianMLPActor(
            env.bs_obs_dim, env.bs_act_dim, hidden_dim=h_bs,
            init_log_std=self.init_log_std, init_gain=self.residual_init_gain,
            residual_bound=self.residual_bound,
        )
        self.ris_actors = [
            GaussianMLPActor(
                env.ris_obs_dim, env.ris_act_dim, hidden_dim=h_ris,
                init_log_std=self.init_log_std, init_gain=self.residual_init_gain,
                residual_bound=self.residual_bound,
            )
            for _ in range(env.K)
        ]
        self.critic = CentralizedCritic(env.state_dim, hidden_dim=h_cr)
        self.ret_rms = RunningMeanStd()

        self.param_counts = count_model_parameters(self.bs_actor, self.ris_actors, self.critic)
        self._init_optimizers()
        self._sync_blas_cache()

        W = int(d_cfg["window_W"])
        det_m = str(detector_metric if detector_metric is not None else d_cfg.get("metric_default", "w2_blk_ue"))
        eff_det_metric = "chi_trigger" if method == "chi_trigger_ewc" else det_m
        th = float(detector_threshold if detector_threshold is not None else 2.50)
        self.detector = BaseDriftDetector(
            window_W=W,
            threshold=th,
            persistence=int(d_cfg["persistence_slots"]),
            lockout=int(d_cfg["lockout_slots"]),
            reg_delta=float(d_cfg.get("reg_delta", 1e-3)),
            metric=eff_det_metric,
            use_ref_anchor=(eff_det_metric == "w2_max_ue"),
        )

        lam_a = float(
            lambda_actor_override
            if lambda_actor_override is not None
            else (
                m_cfg["mas_lambda_actor"]
                if method == "continual_mas"
                else (m_cfg["l2_lambda"] if method == "continual_l2" else m_cfg["ewc_lambda_actor"])
            )
        )
        lam_c = float(
            lambda_critic_override
            if lambda_critic_override is not None
            else (m_cfg["mas_lambda_critic"] if method == "continual_mas" else m_cfg["ewc_lambda_critic"])
        )

        cl_mode = "ewc_anchored"
        if method == "online_ewc":
            cl_mode = "ewc_online"
        elif method == "continual_mas":
            cl_mode = "mas"
        elif method == "continual_l2":
            cl_mode = "l2"
        elif method == "actor_only_ewc":
            cl_mode = "actor_only_ewc"

        ewc_gam = float(m_cfg["ewc_gamma"] if ewc_gamma_override is None else ewc_gamma_override)
        self.consolidator = TwoBufferConsolidator(
            bs_actor=self.bs_actor,
            ris_actors=self.ris_actors,
            critic=self.critic,
            window_W=W,
            fisher_buffer_size=int(m_cfg["fisher_buffer_size"]),
            min_fisher_samples=int(d_cfg.get("min_fisher_samples", 64)),
            lambda_actor=lam_a,
            lambda_critic=lam_c,
            gamma_ewc=ewc_gam,
            max_anchors=int(m_cfg.get("ewc_max_anchors", 6)),
            mode=cl_mode,
            use_fifo_delay=use_fifo_delay,
            buffer_strategy=buffer_strategy,
            use_delayed_snapshot=use_delayed_snapshot,
            normalize_fisher=normalize_fisher,
            seed=seed + 1000,
        )
        bc_c = float(m_cfg["replay_bc_coef"] if replay_bc_coef_override is None else replay_bc_coef_override)
        self.replay_bc = ReplayBCBuffer(
            capacity=int(m_cfg["replay_buffer_size"]),
            bc_coef=bc_c,
            val_coef=0.25 if method == "continual_clear" else 0.0,
            seed=seed + 2000,
        )

        self.uses_cl_penalty = method in (
            "continual_mappo",
            "online_ewc",
            "oracle_ewc",
            "chi_trigger_ewc",
            "periodic_ewc",
            "continual_mas",
            "continual_l2",
            "actor_only_ewc",
        )
        self.uses_drift_trigger = method in (
            "continual_mappo",
            "online_ewc",
            "chi_trigger_ewc",
            "continual_mas",
            "continual_l2",
            "actor_only_ewc",
            "mappo_reset",
        )

    def _sync_blas_cache(self) -> None:
        self._blas_bs_layers, self._blas_bs_std = _extract_mlp_blas(self.bs_actor, is_critic=False)
        self._blas_bs_logstd = np.log(self._blas_bs_std)
        self._blas_ris_layers = []
        self._blas_ris_std = []
        self._blas_ris_logstd = []
        for m in self.ris_actors:
            ly, st = _extract_mlp_blas(m, is_critic=False)
            self._blas_ris_layers.append(ly)
            self._blas_ris_std.append(st)
            self._blas_ris_logstd.append(np.log(st))
        self._blas_cr_layers = _extract_mlp_blas(self.critic, is_critic=True)

    def _init_optimizers(self) -> None:
        param_groups = [{"params": list(self.bs_actor.parameters()), "lr": self.lr_actor}]
        for m in self.ris_actors:
            param_groups.append({"params": list(m.parameters()), "lr": self.lr_actor})
        param_groups.append({"params": list(self.critic.parameters()), "lr": self.lr_critic})
        self.opt_all = torch.optim.Adam(param_groups, eps=1e-5, foreach=True)

    def _reset_optimizers_and_entropy(self) -> None:
        self._init_optimizers()
        with torch.no_grad():
            self.bs_actor.log_std.fill_(self.init_log_std)
            for m in self.ris_actors:
                m.log_std.fill_(self.init_log_std)
        self._sync_blas_cache()

    def exec_bs_action(self, bs_delta: np.ndarray) -> np.ndarray:
        """Map actor residual output to physical BS action a_t = a_heur + clip(Delta a_t, -B, B)."""
        if not self.use_residual_policy:
            return bs_delta
        return self._a_heur_bs + np.clip(bs_delta, -self.residual_bound, self.residual_bound)

    def update_primal_dual_qos(self, ep_viol_rate_per_ue: np.ndarray) -> None:
        """Online damped Primal-Dual Lagrangian multiplier update:
        kappa_u <- clip((1 - rho)*kappa_u + rho*kappa_0 + eta_k * (v_bar_u - eps_QoS), kappa_min, kappa_max).
        """
        if not self.use_primal_dual_qos:
            return
        rho = 0.08
        k0 = float(self.env.kappa)
        self.kappa_vec = np.clip(
            (1.0 - rho) * self.kappa_vec + rho * k0 + self.qos_dual_lr * (ep_viol_rate_per_ue - self.qos_target_violation),
            self.qos_kappa_min,
            self.qos_kappa_max,
        )
        self.env.kappa_vec = self.kappa_vec.copy()

    def export_checkpoint(self) -> dict:
        return {
            "bs_actor": copy.deepcopy(self.bs_actor.state_dict()),
            "ris_actors": [copy.deepcopy(m.state_dict()) for m in self.ris_actors],
            "critic": copy.deepcopy(self.critic.state_dict()),
            "opt_all": copy.deepcopy(self.opt_all.state_dict()),
            "ret_rms": (self.ret_rms.mean, self.ret_rms.var, self.ret_rms.count),
            "consolidator": self.consolidator.export_state(),
            "replay_bc_data": copy.deepcopy(self.replay_bc.buf.data),
            "replay_bc_seen": self.replay_bc.buf.n_seen,
            "kappa_vec": self.kappa_vec.copy(),
        }

    def load_checkpoint(self, ckpt: dict, load_optimizers: bool = True) -> None:
        self.bs_actor.load_state_dict(ckpt["bs_actor"])
        for m, sd in zip(self.ris_actors, ckpt["ris_actors"]):
            m.load_state_dict(sd)
        self.critic.load_state_dict(ckpt["critic"])
        if load_optimizers and "opt_all" in ckpt:
            self.opt_all.load_state_dict(ckpt["opt_all"])
        else:
            self._init_optimizers()
        self.ret_rms.mean, self.ret_rms.var, self.ret_rms.count = ckpt["ret_rms"]
        self.consolidator.load_state(ckpt["consolidator"])
        self.replay_bc.buf.data = copy.deepcopy(ckpt["replay_bc_data"])
        self.replay_bc.buf.n_seen = int(ckpt["replay_bc_seen"])
        if "kappa_vec" in ckpt:
            self.kappa_vec = np.asarray(ckpt["kappa_vec"], dtype=np.float64).copy()
            self.env.kappa_vec = self.kappa_vec.copy()
        self._sync_blas_cache()

    def select_same_slot_actions(
        self, env_obj: MultiStarRisEnv, obs_ris: List[np.ndarray], deterministic: bool = False
    ) -> Tuple[np.ndarray, List[np.ndarray], float, List[float], float, np.ndarray, List[np.ndarray], float, np.ndarray, np.ndarray]:
        """Fast C/BLAS FP32 two-stage same-slot BS-hosted inference with residual physics-informed policy.

        Returns actor-space (residual) actions `(bs_delta, ris_deltas, ...)` for exact PPO log_prob;
        Stage 1 automatically adds `a_heur_ris(o_t^k)` before calling `env_obj.apply_ris_and_get_bs_obs(...)`,
        and callers pass `self.exec_bs_action(bs_delta)` into `env_obj.step(...)`.
        """
        ris_deltas, ris_execs, ris_lps, ris_means = [], [], [], []
        for k in range(env_obj.K):
            rm = _forward_blas_1d(obs_ris[k], self._blas_ris_layers[k])
            if deterministic:
                ra = rm
                rlp = 0.0
            else:
                zr = self._np_rng.standard_normal(rm.shape).astype(np.float32)
                ra = rm + self._blas_ris_std[k] * zr
                rlp = float(np.sum(-0.5 * (zr * zr) - self._blas_ris_logstd[k] - _HALF_LOG_2PI))
            ris_deltas.append(ra)
            if self.use_residual_policy:
                a_h = compute_heuristic_ris_action_from_obs(
                    obs_ris[k], k, env_obj.ris_param_mode, env_obj.Ng, env_obj.clamp_floor, self.residual_nu_base
                )
                ris_execs.append(a_h + np.clip(ra, -self.residual_bound, self.residual_bound))
            else:
                ris_execs.append(ra)
            ris_lps.append(rlp)
            ris_means.append(rm)

        bs_obs_curr, state_curr = env_obj.apply_ris_and_get_bs_obs(ris_execs)

        bs_mean = _forward_blas_1d(bs_obs_curr, self._blas_bs_layers)
        if deterministic:
            bs_a_np = bs_mean
            bs_lp = 0.0
        else:
            z = self._np_rng.standard_normal(bs_mean.shape).astype(np.float32)
            bs_a_np = bs_mean + self._blas_bs_std * z
            bs_lp = float(np.sum(-0.5 * (z * z) - self._blas_bs_logstd - _HALF_LOG_2PI))

        val_norm = float(_forward_blas_1d(state_curr, self._blas_cr_layers)[0])
        val = val_norm * self.ret_rms.std + self.ret_rms.mean
        return bs_a_np, ris_deltas, bs_lp, ris_lps, val, bs_mean, ris_means, val_norm, bs_obs_curr, state_curr

    def _ppo_update(self, rollout: dict) -> Tuple[float, float]:
        t0 = time.perf_counter()
        N_tr = len(rollout["rewards"])
        rewards = np.asarray(rollout["rewards"], dtype=np.float64)
        values = np.asarray(rollout["values"], dtype=np.float64)
        dones = np.asarray(rollout["dones"], dtype=np.float64)
        next_val = float(rollout["next_value"])

        adv = np.zeros(N_tr, dtype=np.float64)
        last_gae = 0.0
        for t in reversed(range(N_tr)):
            v_next = next_val if t == N_tr - 1 else values[t + 1]
            non_term = 1.0 - dones[t]
            delta = rewards[t] + self.gamma * v_next * non_term - values[t]
            last_gae = delta + self.gamma * self.gae_lambda * non_term * last_gae
            adv[t] = last_gae
        returns = adv + values

        self.ret_rms.update(returns)
        ret_norm = (returns - self.ret_rms.mean) / self.ret_rms.std
        adv_std = (adv - np.mean(adv)) / (np.std(adv) + 1e-8)

        bs_obs_t = torch.tensor(np.stack(rollout["bs_obs"]), dtype=torch.float32)
        bs_act_t = torch.tensor(np.stack(rollout["bs_act"]), dtype=torch.float32)
        bs_old_lp_t = torch.tensor(np.asarray(rollout["bs_lp"]), dtype=torch.float32)

        ris_obs_ts = [
            torch.tensor(np.stack([r[k] for r in rollout["ris_obs"]]), dtype=torch.float32)
            for k in range(self.env.K)
        ]
        ris_act_ts = [
            torch.tensor(np.stack([r[k] for r in rollout["ris_act"]]), dtype=torch.float32)
            for k in range(self.env.K)
        ]
        ris_old_lp_ts = [
            torch.tensor(np.asarray([r[k] for r in rollout["ris_lp"]]), dtype=torch.float32)
            for k in range(self.env.K)
        ]

        state_t = torch.tensor(np.stack(rollout["states"]), dtype=torch.float32)
        ret_norm_t = torch.tensor(ret_norm, dtype=torch.float32)
        adv_t = torch.tensor(adv_std, dtype=torch.float32)

        mb_size = min(self.minibatch_size, N_tr)
        cr_gn_list = []

        for _ in range(self.ppo_epochs):
            perm = torch.randperm(N_tr) if mb_size < N_tr else None
            for start in range(0, N_tr, mb_size):
                if perm is None:
                    a_mb = adv_t
                    bo, ba, blp, st_mb, rt_mb = bs_obs_t, bs_act_t, bs_old_lp_t, state_t, ret_norm_t
                    ro_list, ra_list, rlp_list = ris_obs_ts, ris_act_ts, ris_old_lp_ts
                else:
                    idx = perm[start : start + mb_size]
                    a_mb = adv_t[idx]
                    bo, ba, blp, st_mb, rt_mb = bs_obs_t[idx], bs_act_t[idx], bs_old_lp_t[idx], state_t[idx], ret_norm_t[idx]
                    ro_list = [t[idx] for t in ris_obs_ts]
                    ra_list = [t[idx] for t in ris_act_ts]
                    rlp_list = [t[idx] for t in ris_old_lp_ts]

                # Fused single backward + single foreach Adam step across disjoint networks (100% bit-exact gradients!)
                new_lp, ent = self.bs_actor.evaluate_actions(bo, ba)
                ratio = torch.exp(torch.clamp(new_lp - blp, -10.0, 10.0))
                surr1 = ratio * a_mb
                surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * a_mb
                loss_total = -torch.min(surr1, surr2).mean() - self.c2_ent * ent.mean()
                if self.uses_cl_penalty:
                    loss_total = loss_total + self.consolidator.penalty_actor("bs", self.bs_actor)
                elif self.method in ("continual_replay", "continual_clear"):
                    loss_total = loss_total + self.replay_bc.bc_loss_actor("bs", self.bs_actor)

                if self.env.ris_mode != "no_ris":
                    for k, m in enumerate(self.ris_actors):
                        new_lp_r, ent_r = m.evaluate_actions(ro_list[k], ra_list[k])
                        ratio_r = torch.exp(torch.clamp(new_lp_r - rlp_list[k], -10.0, 10.0))
                        s1 = ratio_r * a_mb
                        s2 = torch.clamp(ratio_r, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * a_mb
                        loss_r = -torch.min(s1, s2).mean() - self.c2_ent * ent_r.mean()
                        if self.uses_cl_penalty:
                            loss_r = loss_r + self.consolidator.penalty_actor(f"ris_{k}", m)
                        elif self.method in ("continual_replay", "continual_clear"):
                            loss_r = loss_r + self.replay_bc.bc_loss_actor(f"ris_{k}", m)
                        loss_total = loss_total + loss_r

                v_pred = self.critic(st_mb)
                loss_v = self.c1_vf * torch.mean((v_pred - rt_mb) ** 2)
                if self.uses_cl_penalty:
                    loss_v = loss_v + self.consolidator.penalty_critic()
                elif self.method == "continual_clear":
                    loss_v = loss_v + self.replay_bc.bc_loss_critic(self.critic)
                loss_total = loss_total + loss_v

                self.opt_all.zero_grad(set_to_none=True)
                loss_total.backward()
                nn.utils.clip_grad_norm_(self.bs_actor.parameters(), self.max_grad_norm)
                if self.env.ris_mode != "no_ris":
                    for m in self.ris_actors:
                        nn.utils.clip_grad_norm_(m.parameters(), self.max_grad_norm)
                gn = float(nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm).item())
                cr_gn_list.append(gn)
                self.opt_all.step()

        self._sync_blas_cache()
        return time.perf_counter() - t0, float(np.mean(cr_gn_list)) if cr_gn_list else 0.0

    def run_sequence(
        self,
        regime_sequence: List[str],
        episodes_per_phase: int,
        continuous_crossing: bool = True,
        collect_sinr_in_last_phase: bool = False,
        record_heldout_curve: bool = False,
        stop_at_final_zeroshot: bool = False,
        cosine_lr_total_eps: int = 0,
        start_phase_idx: int = 0,
        preloaded_eval_history: Optional[Dict[str, dict]] = None,
        eval_all_regimes_at_end: bool = True,
        mobility_pattern: str = "sync",
        record_reentry_only: bool = False,
        save_phase1_end_ckpt_path: Optional[str] = None,
        save_ep400_ckpt_path: Optional[str] = None,
        collect_sinr_at_ep400: bool = False,
        reset_each_episode: bool = False,
    ) -> dict:
        """Execute multi-phase continual trajectory with exact FIFO-before-drift safety & pre/post T_D logging."""
        t_start = time.perf_counter()
        ewc_overhead_s = 0.0
        ep_rates, ep_qos_sat, ep_regimes, ep_beta_R, ep_beta_T = [], [], [], [], []
        trigger_episodes: List[int] = []
        sinr_samples_db: List[float] = []
        phase_boundaries: List[int] = []
        critic_grad_norms_per_ep: List[float] = []

        heldout_curve: Dict[int, float] = {}
        reentry_curve_TA: List[float] = []
        eval_history: Dict[str, dict] = {} if preloaded_eval_history is None else copy.deepcopy(preloaded_eval_history)
        eval_eps = int(self.cfg["experiments"].get("eval_suite_episodes", 8))

        def _reg_seed(reg: str) -> int:
            return REGIME_SEED_BASE[reg] + self.seed

        scheds = []
        if cosine_lr_total_eps > 0:
            scheds.append(torch.optim.lr_scheduler.CosineAnnealingLR(self.opt_all, T_max=cosine_lr_total_eps, eta_min=self.lr_actor * 0.1))

        global_ep = start_phase_idx * episodes_per_phase
        if start_phase_idx == 0:
            obs, state = self.env.reset_regime(regime_sequence[0], reset_fading=True)
            self.detector.reset()
            if record_heldout_curve:
                ev0 = self.evaluate_heldout(regime_sequence[0], eval_seed=_reg_seed(regime_sequence[0]), n_episodes=eval_eps)
                heldout_curve[0] = ev0["mean_rate"]
        else:
            prev_reg = regime_sequence[start_phase_idx - 1]
            obs, state = self.env.reset_regime(prev_reg, reset_fading=True)
            self.detector.reset()
            if self.uses_drift_trigger:
                W = self.detector.W
                for _ in range(2 * W):
                    self.detector.update(
                        self.env.policy_invariant_features(), allow_trigger=False, chi_T=self.env.cur_ch["chi_T"]
                    )
                    self.env._sample_current_slot(advance=True)
                obs, state = self.env._build_slot_observations(build_bs_obs=False)

        rollout = self._empty_rollout()
        eps_since_update = 0
        n_phases = len(regime_sequence)

        for phase_idx in range(start_phase_idx, n_phases):
            regime = regime_sequence[phase_idx]
            if phase_idx > 0:
                phase_boundaries.append(global_ep)
                prev_reg = regime_sequence[phase_idx - 1]
                if phase_idx == 1 and "pre_T_A" not in eval_history:
                    ev_pre = self.evaluate_heldout(regime_sequence[0], eval_seed=_reg_seed(regime_sequence[0]), n_episodes=eval_eps)
                    eval_history["pre_T_A"] = ev_pre
                    if record_heldout_curve:
                        heldout_curve[global_ep] = ev_pre["mean_rate"]
                # Record HONEST Pre-Adapt Zero-Shot on T_D right BEFORE Phase-2 T_D adaptation!
                if phase_idx == 1 and regime == "T_D" and "pre_adapt_T_D" not in eval_history:
                    eval_history["pre_adapt_T_D"] = self.evaluate_heldout("T_D", eval_seed=_reg_seed("T_D"), n_episodes=eval_eps)
                elif phase_idx == 2:
                    ev_prev = self.evaluate_heldout(prev_reg, eval_seed=_reg_seed(prev_reg), n_episodes=eval_eps)
                    ev_zs_ta = self.evaluate_heldout(regime_sequence[0], eval_seed=_reg_seed(regime_sequence[0]), n_episodes=eval_eps)
                    eval_history[f"end_{prev_reg}"] = ev_prev
                    eval_history["zeroshot_T_A"] = ev_zs_ta
                    if save_phase1_end_ckpt_path is not None and prev_reg == "T_B":
                        torch.save(self.export_checkpoint(), save_phase1_end_ckpt_path)
                    if record_heldout_curve:
                        heldout_curve[global_ep] = ev_prev["mean_rate"]
                elif phase_idx >= 3:
                    ev_prev = self.evaluate_heldout(
                        prev_reg, eval_seed=_reg_seed(prev_reg), n_episodes=eval_eps,
                        collect_sinr=(collect_sinr_at_ep400 and phase_idx == 5 and prev_reg == "T_A"),
                    )
                    eval_history[f"end_{prev_reg}"] = ev_prev
                    if phase_idx == 5 and prev_reg == "T_A":
                        eval_history["final_T_A"] = {k: v for k, v in ev_prev.items() if k != "sinr_samples_db"}
                        if collect_sinr_at_ep400 and "sinr_samples_db" in ev_prev:
                            sinr_samples_db = list(ev_prev["sinr_samples_db"])
                        if save_ep400_ckpt_path is not None:
                            torch.save(self.export_checkpoint(), save_ep400_ckpt_path)
                        # Record exact homogeneous all-regime outages at Ep 400 (identical whether continuing to Ep 480 or stopping!)
                        for r_h in ("T_A", "T_B", "T_C", "T_D"):
                            if r_h == "T_A":
                                eval_history[f"ep400_{r_h}"] = eval_history["final_T_A"]
                            else:
                                eval_history[f"ep400_{r_h}"] = self.evaluate_heldout(r_h, eval_seed=_reg_seed(r_h), n_episodes=eval_eps)
                    if save_phase1_end_ckpt_path is not None and prev_reg == "T_B":
                        torch.save(self.export_checkpoint(), save_phase1_end_ckpt_path)
                    if record_heldout_curve:
                        heldout_curve[global_ep] = ev_prev["mean_rate"]

                if phase_idx >= 2:
                    eval_history[f"phase{phase_idx}_zs_{regime}"] = self.evaluate_heldout(
                        regime, eval_seed=_reg_seed(regime), n_episodes=eval_eps
                    )
                    # Right after completing all 4 distinct regimes (phase_idx == 4: T_A->T_D->T_C->T_B -> entering T_A!),
                    # evaluate ALL 3 prior regimes {T_A, T_D, T_C} zero-shot BEFORE Phase-5 updates!
                    if phase_idx == 4:
                        prior_regs = [r for r in ("T_A", "T_B", "T_C", "T_D") if r != prev_reg]
                        zs_map = {}
                        for r_old in prior_regs:
                            zs_map[r_old] = self.evaluate_heldout(r_old, eval_seed=_reg_seed(r_old), n_episodes=eval_eps)
                            eval_history[f"zs_6ph_{r_old}"] = zs_map[r_old]
                        eval_history["zs_all_regimes_6ph"] = {
                            "mean_rate": float(np.mean([zs_map[r]["mean_rate"] for r in prior_regs])),
                            "qos_sat": float(np.mean([zs_map[r]["qos_sat"] for r in prior_regs])),
                            "qos_outage_pct": float(100.0 * (1.0 - np.mean([zs_map[r]["qos_sat"] for r in prior_regs]))),
                        }
                        if "T_A" in zs_map:
                            eval_history["zeroshot_final_T_A"] = zs_map["T_A"]
                        if (record_heldout_curve or record_reentry_only) and regime == "T_A":
                            reentry_curve_TA.append(zs_map["T_A"]["mean_rate"])

                if (phase_idx == n_phases - 1) or (stop_at_final_zeroshot and phase_idx == n_phases - 1):
                    if "zeroshot_T_A" in eval_history and phase_idx == 2 and regime == regime_sequence[0]:
                        ev_fzs = eval_history["zeroshot_T_A"]
                    elif f"phase{phase_idx}_zs_{regime}" in eval_history:
                        ev_fzs = eval_history[f"phase{phase_idx}_zs_{regime}"]
                    else:
                        ev_fzs = self.evaluate_heldout(regime, eval_seed=_reg_seed(regime), n_episodes=eval_eps)
                    eval_history["zeroshot_final"] = ev_fzs
                    if regime == "T_A":
                        eval_history["zeroshot_final_T_A"] = ev_fzs
                    if (record_heldout_curve or record_reentry_only) and (not stop_at_final_zeroshot) and regime == "T_A":
                        reentry_curve_TA.append(ev_fzs["mean_rate"])
                    if stop_at_final_zeroshot:
                        break

                if self.method == "oracle_ewc":
                    t_c0 = time.perf_counter()
                    self.consolidator.consolidate()
                    ewc_overhead_s += time.perf_counter() - t_c0
                    trigger_episodes.append(global_ep)
                    if self.use_primal_dual_qos:
                        self.kappa_vec[:] = float(self.env.kappa)
                        self.env.kappa_vec = self.kappa_vec.copy()

                if mobility_pattern == "staggered" and regime != "T_D":
                    obs, state = self.env.transition_regime(regime, continuous_crossing=continuous_crossing, ue_subset=[0])
                else:
                    obs, state = self.env.transition_regime(regime, continuous_crossing=continuous_crossing)

            for ep_in_phase in range(episodes_per_phase):
                global_ep += 1

                if phase_idx > 0 and regime != "T_D":
                    if mobility_pattern == "staggered" and ep_in_phase in (5, 10, 15):
                        u_cross = ep_in_phase // 5
                        if u_cross < self.env.U:
                            obs, state = self.env.transition_regime(
                                regime, continuous_crossing=continuous_crossing, ue_subset=[u_cross]
                            )
                    elif mobility_pattern == "hovering" and ep_in_phase in (3, 6):
                        prev_reg = regime_sequence[phase_idx - 1]
                        tgt_r = prev_reg if ep_in_phase == 3 else regime
                        obs, state = self.env.transition_regime(
                            tgt_r, continuous_crossing=continuous_crossing, ue_subset=[0]
                        )

                ep_rate_sum, ep_qos_sum, ep_bR_sum, ep_bT_sum = 0.0, 0.0, 0.0, 0.0
                ep_viol_cnt = np.zeros(self.env.U, dtype=np.float64)
                drift_this_ep = False

                for slot in range(self.T_ep):
                    (
                        bs_a, ris_as, bs_lp, ris_lps, val,
                        bs_mean, ris_means, val_norm, bs_obs_curr, state_curr
                    ) = self.select_same_slot_actions(self.env, obs["ris"], deterministic=False)

                    next_obs, next_state, reward, info = self.env.step(
                        self.exec_bs_action(bs_a), use_prepared_ris=True, compute_drift_feat=self.uses_drift_trigger
                    )

                    rollout["bs_obs"].append(bs_obs_curr)
                    rollout["ris_obs"].append(obs["ris"])
                    rollout["states"].append(state_curr)
                    rollout["bs_act"].append(bs_a)
                    rollout["ris_act"].append(ris_as)
                    rollout["bs_lp"].append(bs_lp)
                    rollout["ris_lp"].append(ris_lps)
                    rollout["values"].append(val)
                    rollout["rewards"].append(reward)
                    rollout["dones"].append(1.0 if slot == self.T_ep - 1 else 0.0)

                    # Check drift BEFORE pushing to Q_W -> D_prev (Alg. 1 strict zero-contamination ordering!)
                    triggered = False
                    if self.uses_drift_trigger:
                        allow_trig = (global_ep > self.warmup_ep)
                        _, triggered = self.detector.update(
                            info["drift_feat"], allow_trigger=allow_trig, chi_T=info["chi_T"]
                        )
                        if triggered:
                            drift_this_ep = True
                            trigger_episodes.append(global_ep)
                            if self.use_primal_dual_qos:
                                self.kappa_vec[:] = float(self.env.kappa)
                                self.env.kappa_vec = self.kappa_vec.copy()
                            if self.method == "mappo_reset":
                                self._reset_optimizers_and_entropy()
                            elif self.uses_cl_penalty:
                                t_c0 = time.perf_counter()
                                self.consolidator.consolidate()
                                ewc_overhead_s += time.perf_counter() - t_c0

                    # Push transition to FIFO Q_W -> D_prev ONLY if no drift fired on this slot!
                    if not triggered:
                        if self.uses_cl_penalty:
                            self.consolidator.push_transition(
                                CleanTransition(bs_obs=bs_obs_curr, ris_obs=obs["ris"], state=state_curr)
                            )
                        elif self.method in ("continual_replay", "continual_clear"):
                            self.replay_bc.add(
                                CleanTransition(
                                    bs_obs=bs_obs_curr,
                                    ris_obs=obs["ris"],
                                    state=state_curr,
                                    bs_mean=bs_mean,
                                    ris_means=ris_means,
                                    critic_val=val_norm,
                                )
                            )

                    ep_rate_sum += info["gross_rate_gbps"]
                    ep_qos_sum += 1.0 if info["qos_satisfied"] else 0.0
                    ep_viol_cnt += (info["se_per_ue"] < self.env.r_min).astype(np.float64)
                    ep_bR_sum += info["beta_R_mean"]
                    ep_bT_sum += info["beta_T_mean"]
                    if collect_sinr_in_last_phase and phase_idx == n_phases - 1 and ep_in_phase >= episodes_per_phase // 2:
                        sinr_samples_db.extend(info["sinr_bottleneck_db"].tolist())

                    obs, state = next_obs, next_state

                self.update_primal_dual_qos(ep_viol_cnt / self.T_ep)

                if self.method == "periodic_ewc" and (global_ep % self.periodic_interval == 0):
                    t_c0 = time.perf_counter()
                    self.consolidator.consolidate()
                    ewc_overhead_s += time.perf_counter() - t_c0
                    trigger_episodes.append(global_ep)

                if self.uses_cl_penalty:
                    self.consolidator.update_delayed_snapshot(drift_this_ep)

                ep_rates.append(ep_rate_sum / self.T_ep)
                ep_qos_sat.append(ep_qos_sum / self.T_ep)
                ep_regimes.append(regime)
                ep_beta_R.append(ep_bR_sum / self.T_ep)
                ep_beta_T.append(ep_bT_sum / self.T_ep)

                eps_since_update += 1
                if eps_since_update >= self.update_every_ep:
                    if state is None:
                        _, _, _, _, nv, _, _, _, _, _ = self.select_same_slot_actions(self.env, obs["ris"], deterministic=True)
                    else:
                        nv = float(_forward_blas_1d(state, self._blas_cr_layers)[0]) * self.ret_rms.std + self.ret_rms.mean
                    rollout["next_value"] = nv
                    _, cr_gn = self._ppo_update(rollout)
                    critic_grad_norms_per_ep.append(cr_gn)
                    rollout = self._empty_rollout()
                    eps_since_update = 0
                for sc in scheds:
                    sc.step()

                if reset_each_episode:
                    obs, state = self.env.reset_regime(regime, reset_fading=True)
                elif ep_in_phase >= 1:
                    obs, state = self.env.advance_macro_episode()

                # Record Phase-5 T_A re-entry curve cleanly (for both 6-phase full & stop_zs runs!)
                is_ta_reentry = (regime == "T_A" and phase_idx == (4 if n_phases == 6 else (n_phases - 1)))
                if record_heldout_curve or record_reentry_only:
                    if is_ta_reentry:
                        pre_ref = eval_history.get("pre_T_A", {}).get("mean_rate", 1e9)
                        already_rec = (
                            (not record_heldout_curve)
                            and len(reentry_curve_TA) >= 3
                            and all(x >= 0.95 * pre_ref for x in reentry_curve_TA[-3:])
                        )
                        if (not already_rec) and (ep_in_phase < 25 or (record_heldout_curve and ((ep_in_phase + 1) % 10 == 0 or ep_in_phase == episodes_per_phase - 1))):
                            ev_k = self.evaluate_heldout(regime, eval_seed=_reg_seed(regime), n_episodes=eval_eps)
                            if record_heldout_curve:
                                heldout_curve[global_ep] = ev_k["mean_rate"]
                            reentry_curve_TA.append(ev_k["mean_rate"])
                        elif len(reentry_curve_TA) > 0:
                            reentry_curve_TA.append(reentry_curve_TA[-1])
                    elif record_heldout_curve:
                        if global_ep == 1 or (ep_in_phase + 1) % 10 == 0 or ep_in_phase == episodes_per_phase - 1:
                            ev_k = self.evaluate_heldout(regime, eval_seed=_reg_seed(regime), n_episodes=eval_eps)
                            heldout_curve[global_ep] = ev_k["mean_rate"]

        if not stop_at_final_zeroshot:
            eval_history["final_last_regime"] = self.evaluate_heldout(
                regime_sequence[-1], eval_seed=_reg_seed(regime_sequence[-1]), n_episodes=eval_eps
            )
            if eval_all_regimes_at_end:
                for reg in ("T_A", "T_B", "T_C", "T_D"):
                    key = f"final_{reg}"
                    if key in eval_history and len(regime_sequence) == 6 and reg == "T_A":
                        continue  # Keep Ep-400 post-T_A final_T_A intact!
                    if reg == regime_sequence[-1]:
                        eval_history[key] = eval_history["final_last_regime"]
                    else:
                        eval_history[key] = self.evaluate_heldout(reg, eval_seed=_reg_seed(reg), n_episodes=eval_eps)
                eval_history["final_mean_all_regimes"] = float(
                    np.mean([eval_history[f"final_{r}"]["mean_rate"] for r in ("T_A", "T_B", "T_C", "T_D")])
                )
            elif regime_sequence[-1] == "T_A":
                eval_history["final_T_A"] = eval_history["final_last_regime"]
            if record_heldout_curve:
                heldout_curve[global_ep] = eval_history["final_last_regime"]["mean_rate"]

        total_time_s = time.perf_counter() - t_start
        return {
            "method": self.method,
            "ep_rates": ep_rates,
            "ep_qos_sat": ep_qos_sat,
            "ep_regimes": ep_regimes,
            "ep_beta_R": ep_beta_R,
            "ep_beta_T": ep_beta_T,
            "heldout_curve": heldout_curve,
            "reentry_curve_TA": reentry_curve_TA,
            "phase_boundaries": phase_boundaries,
            "trigger_episodes": trigger_episodes,
            "num_consolidations": self.consolidator.num_consolidations,
            "skipped_low_samples": self.consolidator.skipped_low_samples,
            "sinr_samples_db": sinr_samples_db,
            "critic_grad_norms": critic_grad_norms_per_ep,
            "eval_history": eval_history,
            "fisher_shift": self.consolidator.fisher_shift_metric(),
            "total_time_s": total_time_s,
            "ewc_overhead_s": ewc_overhead_s,
            "param_counts": self.param_counts,
        }

    def evaluate_heldout(
        self,
        regime: str,
        eval_seed: int = 9000,
        n_episodes: int = 8,
        deterministic: bool = True,
        collect_sinr: bool = False,
        lag_slots_override: Optional[int] = None,
    ) -> dict:
        """Vectorized batched paired evaluation on cached 400-slot exogenous held-out suite (~30x faster!)."""
        suite = _get_or_build_heldout_suite(
            self.env, regime, eval_seed, n_episodes, lag_slots_override=lag_slots_override
        )
        M = suite["M"]
        T_ep = suite["T_ep"]
        K, U, N, Mt = self.env.K, self.env.U, self.env.N, self.env.Mt
        sigma = suite["sigma"]
        sigma2 = suite["sigma2"]
        inv_sigma = 1.0 / max(sigma, 1e-30)
        inv_sig2 = 1.0 / sigma2
        c0 = suite["clamp_floor"]
        tri_r, tri_c = suite["tri_idx"]
        B_hz = suite["B_hz"]
        Pmax_w = self.env.Pmax_w
        r_min = self.env.r_min

        # Stage 1: Batched C/BLAS RIS forward across ALL M=400 slots in ONE matrix multiply!
        raw_ris_all = [
            _forward_blas_batch(suite["ris_obs"][k], self._blas_ris_layers[k]) for k in range(K)
        ]
        if self.use_residual_policy:
            for k in range(K):
                a_h_k = compute_heuristic_ris_action_from_obs(
                    suite["ris_obs"][k], k, self.env.ris_param_mode, self.env.Ng, c0, self.residual_nu_base
                )
                raw_ris_all[k] = a_h_k + np.clip(raw_ris_all[k], -self.residual_bound, self.residual_bound)

        vR_all, vT_all = suite["vR"], suite["vT"]
        wR_all, wT_all = suite["wR"], suite["wT"]
        h_d_hat_all = suite["h_d_hat"]
        HR_all, HT_all = suite["H_c_hat_R"], suite["H_c_hat_T"]
        ris_mode = self.env.ris_mode
        phase_bits = self.env.phase_bits
        ris_pm = self.env.ris_param_mode
        Ng = self.env.Ng
        bs_pm = self.env.bs_param_mode

        # Fully vectorized RIS decode across ALL M=400 slots for standard modes (~40x faster!)
        if ris_pm in ("uniform_es_null", "uniform_es"):
            if ris_mode == "no_ris":
                phi_T = np.zeros((M, K, N), dtype=np.complex128)
                phi_R = np.zeros((M, K, N), dtype=np.complex128)
                beta_T_means = np.zeros(M, dtype=np.float64)
                beta_R_means = np.zeros(M, dtype=np.float64)
            else:
                phi_T = np.empty((M, K, N), dtype=np.complex128)
                phi_R = np.empty((M, K, N), dtype=np.complex128)
                bT_acc = np.zeros(M, dtype=np.float64)
                has_null = (ris_pm == "uniform_es_null")
                q_step = (2.0 * math.pi / (1 << phase_bits)) if phase_bits > 0 else 0.0
                for k in range(K):
                    rr = raw_ris_all[k].astype(np.float64)
                    bT_s = 1.0 / (1.0 + np.exp(-np.clip(rr[:, 0], -8.0, 8.0)))  # (M,)
                    etaT = 1.0 / (1.0 + np.exp(-np.clip(rr[:, 1], -8.0, 8.0)))
                    delT = math.pi * np.tanh(rr[:, 2])
                    if has_null:
                        nuT = 1.0 / (1.0 + np.exp(-np.clip(rr[:, 3], -8.0, 8.0)))
                        etaR = 1.0 / (1.0 + np.exp(-np.clip(rr[:, 4], -8.0, 8.0)))
                        delR = math.pi * np.tanh(rr[:, 5])
                        nuR = 1.0 / (1.0 + np.exp(-np.clip(rr[:, 6], -8.0, 8.0)))
                    else:
                        nuT = np.zeros(M, dtype=np.float64)
                        etaR = 1.0 / (1.0 + np.exp(-np.clip(rr[:, 3], -8.0, 8.0)))
                        delR = math.pi * np.tanh(rr[:, 4])
                        nuR = np.zeros(M, dtype=np.float64)

                    u0, u1 = 2 * k, 2 * k + 1
                    o0, o1 = 2 * (1 - k), 2 * (1 - k) + 1
                    rotT = np.cos(delT) + 1j * np.sin(delT)
                    rotR = np.cos(delR) + 1j * np.sin(delR)

                    cT = (etaT * wT_all[:, k, u0])[:, None] * vT_all[:, k, u0] + ((1.0 - etaT) * wT_all[:, k, u1] * rotT)[:, None] * vT_all[:, k, u1]
                    cR = (etaR * wR_all[:, k, u0])[:, None] * vR_all[:, k, u0] + ((1.0 - etaR) * wR_all[:, k, u1] * rotR)[:, None] * vR_all[:, k, u1]

                    if has_null:
                        viT = wT_all[:, k, o0:o0 + 1] * vT_all[:, k, o0] + wT_all[:, k, o1:o1 + 1] * vT_all[:, k, o1]
                        nT_i = np.linalg.norm(viT, axis=1, keepdims=True)
                        viT_u = np.where(nT_i > 1e-6, viT / np.maximum(nT_i, 1e-18), 0.0 + 0j)
                        projT = np.sum(viT_u.conj() * cT, axis=1, keepdims=True)
                        cT = cT - (nuT[:, None] * projT) * viT_u

                        viR = wR_all[:, k, o0:o0 + 1] * vR_all[:, k, o0] + wR_all[:, k, o1:o1 + 1] * vR_all[:, k, o1]
                        nR_i = np.linalg.norm(viR, axis=1, keepdims=True)
                        viR_u = np.where(nR_i > 1e-6, viR / np.maximum(nR_i, 1e-18), 0.0 + 0j)
                        projR = np.sum(viR_u.conj() * cR, axis=1, keepdims=True)
                        cR = cR - (nuR[:, None] * projR) * viR_u

                    aT = np.abs(cT)
                    eT = np.where(aT > 1e-12, cT / np.maximum(aT, 1e-12), 1.0 + 0j)
                    aR = np.abs(cR)
                    eR = np.where(aR > 1e-12, cR / np.maximum(aR, 1e-12), 1.0 + 0j)

                    if ris_mode == "conv180":
                        if phase_bits > 0:
                            eT = np.exp(1j * (np.round(np.angle(eT) / q_step) * q_step))
                            eR = np.exp(1j * (np.round(np.angle(eR) / q_step) * q_step))
                        half = N // 2
                        pTk = np.zeros((M, N), dtype=np.complex128)
                        pRk = np.zeros((M, N), dtype=np.complex128)
                        pRk[:, :half] = eR[:, :half]
                        pTk[:, half:] = eT[:, half:]
                        bT_acc += 0.5
                    elif ris_mode == "star_coupled":
                        domT = (bT_s >= 0.5)[:, None]
                        e_dom = np.where(domT, eT, eR)
                        e_sec_d = np.where(domT, eR, eT)
                        if phase_bits > 0:
                            e_dom = np.exp(1j * (np.round(np.angle(e_dom) / q_step) * q_step))
                        proj = np.real(e_sec_d * np.conj(1j * e_dom))
                        sgn = np.where(proj >= 0.0, 1.0, -1.0)
                        e_sec = 1j * sgn * e_dom
                        eT_f = np.where(domT, e_dom, e_sec)
                        eR_f = np.where(domT, e_sec, e_dom)
                        pTk = np.sqrt(bT_s)[:, None] * eT_f
                        pRk = np.sqrt(1.0 - bT_s)[:, None] * eR_f
                        bT_acc += bT_s
                    else:
                        if phase_bits > 0:
                            eT = np.exp(1j * (np.round(np.angle(eT) / q_step) * q_step))
                            eR = np.exp(1j * (np.round(np.angle(eR) / q_step) * q_step))
                        pTk = np.sqrt(bT_s)[:, None] * eT
                        pRk = np.sqrt(1.0 - bT_s)[:, None] * eR
                        bT_acc += bT_s

                    phi_T[:, k] = pTk
                    phi_R[:, k] = pRk
                beta_T_means = bT_acc / K
                beta_R_means = 1.0 - beta_T_means
            # Vectorized blind effective channels: (B, K, U, N, Mt) x (B, K, N) -> (B, U, Mt)
            ris_H_est = np.einsum("bkunm,bkn->bum", HR_all, phi_R) + np.einsum("bkunm,bkn->bum", HT_all, phi_T)
            h_eff_est = h_d_hat_all + ris_H_est.conj()
        else:
            phi_T = np.empty((M, K, N), dtype=np.complex128)
            phi_R = np.empty((M, K, N), dtype=np.complex128)
            beta_T_means = np.empty(M, dtype=np.float64)
            beta_R_means = np.empty(M, dtype=np.float64)
            h_eff_est = np.empty((M, U, Mt), dtype=np.complex128)
            for i in range(M):
                bT_sum, bR_sum = 0.0, 0.0
                for k in range(K):
                    pT, pR, bT, bR = decode_ris_action_structured(
                        raw_ris_all[k][i], vR_all[i, k], vT_all[i, k], wR_all[i, k], wT_all[i, k],
                        panel_idx=k, N=N, ris_mode=ris_mode, phase_bits=phase_bits, param_mode=ris_pm, Ng=Ng,
                    )
                    phi_T[i, k] = pT
                    phi_R[i, k] = pR
                    bT_sum += float(np.mean(bT))
                    bR_sum += float(np.mean(bR))
                beta_T_means[i] = bT_sum / K
                beta_R_means[i] = bR_sum / K
                h_eff_est[i] = compute_effective_channels_blind(h_d_hat_all[i], HR_all[i], HT_all[i], phi_T[i], phi_R[i])

        # Vectorized BS observation construction across all M=400 slots!
        h_pow = np.sum(h_eff_est.real ** 2 + h_eff_est.imag ** 2, axis=2)  # (M, U)
        h_norms = np.sqrt(h_pow)
        h_unit = h_eff_est / np.maximum(h_norms[:, :, None], 1e-18)
        ge = np.matmul(h_unit, np.swapaxes(h_unit.conj(), 1, 2))  # (M, U, U)

        d_pow = np.sum(h_d_hat_all.real ** 2 + h_d_hat_all.imag ** 2, axis=2)
        snr_eff_log = (np.log10(h_pow * inv_sig2 + c0) / 3.0).astype(np.float32)
        snr_dir_log = (np.log10(d_pow * inv_sig2 + c0) / 3.0).astype(np.float32)

        zs = h_eff_est * inv_sigma
        mg = np.abs(zs)
        zc = zs * (np.log1p(mg) / np.maximum(mg, 1e-12))
        bs_h_eff = np.concatenate([zc.real, zc.imag], axis=-1).reshape(M, -1).astype(np.float32)

        zd = h_d_hat_all * inv_sigma
        md = np.abs(zd)
        zdc = zd * (np.log1p(md) / np.maximum(md, 1e-12))
        bs_h_d = np.concatenate([zdc.real, zdc.imag], axis=-1).reshape(M, -1).astype(np.float32)

        gram_feat = np.concatenate([ge[:, tri_r, tri_c].real, ge[:, tri_r, tri_c].imag], axis=-1).astype(np.float32)
        bs_obs_all = np.concatenate([bs_h_eff, bs_h_d, gram_feat, snr_eff_log, snr_dir_log], axis=-1)

        # Stage 2: Batched C/BLAS BS forward across ALL M=400 slots in ONE matrix multiply!
        raw_bs_all = _forward_blas_batch(bs_obs_all, self._blas_bs_layers)
        if self.use_residual_policy:
            raw_bs_all = self._a_heur_bs[None, :] + np.clip(raw_bs_all, -self.residual_bound, self.residual_bound)

        h_d_all = suite["h_d"]
        H_c_all = suite["H_c"]
        chi_T_all = suite["chi_T"]
        chi_R_all = suite["chi_R"]
        xi_sics = suite["xi_sics"]

        # Vectorized true effective channels across all M=400 slots!
        phi_eff_all = chi_T_all[:, :, :, None] * phi_T[:, :, None, :] + chi_R_all[:, :, :, None] * phi_R[:, :, None, :]
        h_true_all = h_d_all + np.einsum("bkun,bkunm->bum", phi_eff_all, H_c_all).conj()

        # Vectorized BS RZF decode & NOMA evaluation for standard Mt=2 rzf_per_interferer (~40x faster!)
        if bs_pm == "rzf_per_interferer" and Mt == 2:
            rb = raw_bs_all.astype(np.float64)
            snr_scale = Pmax_w / sigma2
            p0_f = 0.15 + 0.70 / (1.0 + np.exp(-np.clip(rb[:, 8], -6.0, 6.0)))
            p_alloc = np.stack([Pmax_w * p0_f, Pmax_w * (1.0 - p0_f)], axis=1)  # (M, 2)
            aw_sigs = 1.0 / (1.0 + np.exp(-np.clip(rb[:, 9:11], -8.0, 8.0)))    # (M, 2)
            W_all = np.empty((M, 2, 2), dtype=np.complex128)
            u0_is_s = np.empty((M, 2), dtype=bool)

            for g in range(2):
                mu0 = np.exp(np.clip(rb[:, 2 * g], -4.0, 4.0)) * snr_scale
                mu1 = np.exp(np.clip(rb[:, 2 * g + 1], -4.0, 4.0)) * snr_scale
                om = 0.05 + 0.93 / (1.0 + np.exp(-np.clip(rb[:, 4 + g], -8.0, 8.0)))
                ph = math.pi * np.tanh(rb[:, 6 + g])
                u0, u1 = 2 * g, 2 * g + 1
                o0, o1 = 2 * (1 - g), 2 * (1 - g) + 1
                is_s0 = h_pow[:, u0] >= h_pow[:, u1]
                u0_is_s[:, g] = is_s0
                hus = np.where(is_s0[:, None], h_unit[:, u0], h_unit[:, u1])
                huw = np.where(is_s0[:, None], h_unit[:, u1], h_unit[:, u0])
                ip = np.sum(hus.conj() * huw, axis=1)
                ip_a = np.abs(ip)
                align = np.where(ip_a > 1e-12, ip.conj() / np.maximum(ip_a, 1e-12), 1.0 + 0j)
                cw = (1.0 - om) * (np.cos(ph) + 1j * np.sin(ph)) * align
                v = om[:, None] * hus + cw[:, None] * huw

                ho0 = h_eff_est[:, o0]
                ho1 = h_eff_est[:, o1]
                a = 1.0 + mu0 * (ho0[:, 0].real ** 2 + ho0[:, 0].imag ** 2) + mu1 * (ho1[:, 0].real ** 2 + ho1[:, 0].imag ** 2)
                d = 1.0 + mu0 * (ho0[:, 1].real ** 2 + ho0[:, 1].imag ** 2) + mu1 * (ho1[:, 1].real ** 2 + ho1[:, 1].imag ** 2)
                b = mu0 * ho0[:, 0] * ho0[:, 1].conj() + mu1 * ho1[:, 0] * ho1[:, 1].conj()
                det = a * d - (b.real * b.real + b.imag * b.imag)
                inv_det = np.where(det > 1e-24, 1.0 / np.maximum(det, 1e-24), 0.0)
                w0 = np.where(det > 1e-24, (d * v[:, 0] - b * v[:, 1]) * inv_det, v[:, 0])
                w1 = np.where(det > 1e-24, (-b.conj() * v[:, 0] + a * v[:, 1]) * inv_det, v[:, 1])
                wn = np.maximum(np.sqrt(w0.real ** 2 + w0.imag ** 2 + w1.real ** 2 + w1.imag ** 2), 1e-12)
                sc = np.sqrt(p_alloc[:, g]) / wn
                W_all[:, g, 0] = w0 * sc
                W_all[:, g, 1] = w1 * sc

            # Vectorized Two-Sided [alpha_min,g, alpha_max,g] QoS projection
            inner_e = np.einsum("bum,bgm->bug", h_eff_est.conj(), W_all)
            gains_e = inner_e.real ** 2 + inner_e.imag ** 2
            gam_min = (2.0 ** r_min) - 1.0
            gam_fac = gam_min / (1.0 + gam_min)
            alphas_w = np.empty((M, 2), dtype=np.float64)
            for g in range(2):
                u0, u1 = 2 * g, 2 * g + 1
                og = 1 - g
                g0 = np.maximum(gains_e[:, u0, g], 1e-30); i0 = gains_e[:, u0, og]
                g1 = np.maximum(gains_e[:, u1, g], 1e-30); i1 = gains_e[:, u1, og]
                req_w = gam_fac * np.maximum(1.0 + (i0 + sigma2) / g0, 1.0 + (i1 + sigma2) / g1)
                gs = np.where(u0_is_s[:, g], g0, g1)
                is_i = np.where(u0_is_s[:, g], i0, i1)
                a_max_raw = (gs - gam_min * (is_i + sigma2)) / np.maximum((1.0 + gam_min * xi_sics) * gs, 1e-30)
                a_lo = np.clip(1.015 * req_w, 0.50, 0.98)
                a_hi = np.minimum(0.98, 0.985 * a_max_raw)
                aw_raw = 0.50 + 0.48 * aw_sigs[:, g]
                feas = a_lo <= a_hi
                aw_f = np.clip(aw_raw, a_lo, np.maximum(a_lo, a_hi))
                alphas_w[:, g] = np.where(feas, aw_f, aw_raw)

            # Vectorized true clustered NOMA evaluation across all M=400 slots!
            inner_t = np.einsum("bum,bgm->bug", h_true_all.conj(), W_all)
            gains_t = inner_t.real ** 2 + inner_t.imag ** 2
            se_all = np.empty((M, 4), dtype=np.float64)
            sinr_lin = np.empty((M, 4), dtype=np.float64)
            for g in range(2):
                u0, u1 = 2 * g, 2 * g + 1
                og = 1 - g
                is_s0 = u0_is_s[:, g]
                gs = np.where(is_s0, gains_t[:, u0, g], gains_t[:, u1, g])
                gw = np.where(is_s0, gains_t[:, u1, g], gains_t[:, u0, g])
                Is = np.where(is_s0, gains_t[:, u0, og], gains_t[:, u1, og])
                Iw = np.where(is_s0, gains_t[:, u1, og], gains_t[:, u0, og])
                aw = alphas_w[:, g]
                as_ = 1.0 - aw
                sw_w = (aw * gw) / (as_ * gw + Iw + sigma2)
                sw_s = (aw * gs) / (as_ * gs + Is + sigma2)
                sw = np.minimum(sw_w, sw_s)
                ss = (as_ * gs) / (xi_sics * aw * gs + Is + sigma2)
                se_w = np.log2(1.0 + np.maximum(sw, 0.0))
                se_s = np.log2(1.0 + np.maximum(ss, 0.0))
                se_all[:, u0] = np.where(is_s0, se_s, se_w)
                se_all[:, u1] = np.where(is_s0, se_w, se_s)
                sinr_lin[:, u0] = np.where(is_s0, ss, sw)
                sinr_lin[:, u1] = np.where(is_s0, sw, ss)

            slot_rates = (B_hz * np.sum(se_all, axis=1)) / 1.0e9
            slot_qos = np.all(se_all >= r_min, axis=1).astype(np.float64)
            sinr_arr = 10.0 * np.log10(np.maximum(sinr_lin, 1e-12))
        else:
            slot_rates = np.empty(M, dtype=np.float64)
            slot_qos = np.empty(M, dtype=np.float64)
            sinr_arr = np.empty((M, U), dtype=np.float64)
            for i in range(M):
                W, alphas = decode_bs_action_structured(
                    raw_bs_all[i], h_eff_est[i], Pmax_w, sigma2,
                    G=self.env.G, Mt=Mt, param_mode=bs_pm, r_min=r_min, qos_project=True, xi_sic_est=float(xi_sics[i]),
                )
                met = evaluate_clustered_noma(h_true_all[i], h_eff_est[i], W, alphas, sigma2, B_hz, r_min, xi_sic=float(xi_sics[i]))
                slot_rates[i] = met["gross_rate_gbps"]
                slot_qos[i] = 1.0 if met["qos_satisfied"] else 0.0
                sinr_arr[i] = met["sinr_bottleneck_db"]

        ep_rates_arr = slot_rates.reshape(n_episodes, T_ep).mean(axis=1)
        ep_qos_arr = slot_qos.reshape(n_episodes, T_ep).mean(axis=1)
        sinr_flat = sinr_arr.reshape(-1)
        qos_sat_mean = float(np.mean(ep_qos_arr))

        out = {
            "mean_rate": float(np.mean(ep_rates_arr)),
            "std_rate": float(np.std(ep_rates_arr)),
            "qos_sat": qos_sat_mean,
            "qos_outage_pct": float(100.0 * (1.0 - qos_sat_mean)),
            "beta_R": float(np.mean(beta_R_means)),
            "beta_T": float(np.mean(beta_T_means)),
            "sinr_p10_db": float(np.percentile(sinr_flat, 10)),
            "sinr_p50_db": float(np.percentile(sinr_flat, 50)),
            "sinr_10db_exceed_frac": float(np.mean(sinr_flat >= 10.0)),
            "qos_sinr_exceed_frac": float(np.mean(sinr_flat >= (10.0 * math.log10(2.0 ** r_min - 1.0)))),
        }
        if collect_sinr:
            out["sinr_samples_db"] = sinr_flat.tolist()
        return out

    def train_multitask_joint(
        self, regimes: Tuple[str, ...] = ("T_A", "T_B", "T_C"), total_episodes: int = 280
    ) -> dict:
        """Privileged Multi-Task Joint Training pretrained ONLY on {T_A, T_B, T_C} (T_D strictly unseen!),
        PLUS naive fine-tuning on T_D (80 ep. without EWC) proving static Joint forgets T_A..T_C if fine-tuned!"""
        t0 = time.perf_counter()
        scheds = [
            torch.optim.lr_scheduler.CosineAnnealingLR(self.opt_all, T_max=total_episodes, eta_min=self.lr_actor * 0.1),
        ]
        rollout = self._empty_rollout()
        for ep in range(total_episodes):
            regime = regimes[ep % len(regimes)]
            obs, state = self.env.reset_regime(regime, reset_fading=True)
            ep_viol_cnt = np.zeros(self.env.U, dtype=np.float64)
            for slot in range(self.T_ep):
                bs_a, ris_as, bs_lp, ris_lps, val, _, _, _, bs_obs_c, st_c = self.select_same_slot_actions(
                    self.env, obs["ris"], deterministic=False
                )
                next_obs, next_state, reward, info = self.env.step(
                    self.exec_bs_action(bs_a), use_prepared_ris=True, compute_drift_feat=False
                )
                ep_viol_cnt += (info["se_per_ue"] < self.env.r_min).astype(np.float64)
                rollout["bs_obs"].append(bs_obs_c)
                rollout["ris_obs"].append(obs["ris"])
                rollout["states"].append(st_c)
                rollout["bs_act"].append(bs_a)
                rollout["ris_act"].append(ris_as)
                rollout["bs_lp"].append(bs_lp)
                rollout["ris_lp"].append(ris_lps)
                rollout["values"].append(val)
                rollout["rewards"].append(reward)
                rollout["dones"].append(1.0 if slot == self.T_ep - 1 else 0.0)
                obs, state = next_obs, next_state
            self.update_primal_dual_qos(ep_viol_cnt / self.T_ep)
            if state is None:
                _, _, _, _, nv, _, _, _, _, _ = self.select_same_slot_actions(self.env, obs["ris"], deterministic=True)
            else:
                nv = float(_forward_blas_1d(state, self._blas_cr_layers)[0]) * self.ret_rms.std + self.ret_rms.mean
            rollout["next_value"] = nv
            self._ppo_update(rollout)
            rollout = self._empty_rollout()
            for sc in scheds:
                sc.step()

        train_time_s = time.perf_counter() - t0
        eval_eps = int(self.cfg["experiments"].get("eval_suite_episodes", 8))
        held = {}
        for reg, base in REGIME_SEED_BASE.items():
            held[reg] = self.evaluate_heldout(reg, eval_seed=base + self.seed, n_episodes=eval_eps)
        held["mean_seen_regimes"] = float(np.mean([held[r]["mean_rate"] for r in regimes]))
        held["mean_all_regimes"] = float(np.mean([held[r]["mean_rate"] for r in REGIME_SEED_BASE]))
        held["mean_outage_all_regimes"] = float(np.mean([held[r]["qos_outage_pct"] for r in REGIME_SEED_BASE]))

        # Naive fine-tuning of Joint on T_D (80 ep., no EWC) to quantify forgetting of T_A..T_C!
        ft_eps = int(self.cfg["marl"]["episodes_per_phase"])
        self._init_optimizers()
        self.run_sequence(["T_D"], episodes_per_phase=ft_eps, continuous_crossing=False, eval_all_regimes_at_end=False)
        ft_eval = {}
        for reg, base in REGIME_SEED_BASE.items():
            ft_eval[reg] = self.evaluate_heldout(reg, eval_seed=base + self.seed, n_episodes=eval_eps)
        ft_eval["mean_seen_after_ft"] = float(np.mean([ft_eval[r]["mean_rate"] for r in regimes]))
        ft_eval["mean_all_after_ft"] = float(np.mean([ft_eval[r]["mean_rate"] for r in REGIME_SEED_BASE]))
        return {"heldout": held, "total_time_s": train_time_s, "naive_ft_on_T_D": ft_eval}

    @staticmethod
    def _empty_rollout() -> dict:
        return {
            "bs_obs": [], "ris_obs": [], "states": [],
            "bs_act": [], "ris_act": [], "bs_lp": [], "ris_lp": [],
            "values": [], "rewards": [], "dones": [], "next_value": 0.0,
        }
