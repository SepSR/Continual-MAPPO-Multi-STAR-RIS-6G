"""Decisive Baselines (v3):
  1) Zero-Learning BLIND Closed-Form Physics Heuristic
  2) 4-Stream Linear SDMA (WMMSE, Shi et al. IEEE TSP 2011), 2-Slot Cluster-TDMA (OMA-2),
     and 4-Slot Pure TDMA/FDMA (OMA-4) on identical channels under overloaded M_t = 2 < U = 4!
  3) Single-Agent Centralized PPO (tests modular CTDE decomposition)
"""

from __future__ import annotations

import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

from .ao_optimizer import closed_form_heuristic_solution
from .env import (
    MultiStarRisEnv,
    compute_effective_channels,
    compute_effective_channels_blind,
    effective_channel_rank_stats,
    evaluate_clustered_noma,
    evaluate_oma_2slot_tdma,
    evaluate_oma_tdma,
    evaluate_sdma_4stream,
)
from .mappo import REGIME_SEED_BASE, make_eval_env_from
from .networks import CentralizedCritic, GaussianMLPActor, RunningMeanStd


def evaluate_closed_form_heuristic_suite(
    cfg: dict,
    regime: str,
    eval_seed: int,
    N: int = 64,
    ris_mode: str = "star_coupled",
    sigma_e2: float = 0.0,
    Pmax_dbm: float = 30.0,
    n_episodes: int = 8,
    Mt_override: int | None = None,
) -> dict:
    """Evaluate zero-learning blind heuristic + 4-stream WMMSE SDMA + OMA-2 + OMA-4 on identical channels."""
    env = MultiStarRisEnv(
        cfg, N=N, ris_mode=ris_mode, sigma_e2=sigma_e2, Pmax_dbm=Pmax_dbm,
        seed=eval_seed, Mt_override=Mt_override,
    )
    T_ep = env.T_ep

    heur_rates, sdma_rates, oma2_rates, oma4_rates = [], [], [], []
    heur_qos, sdma_qos, oma2_qos, oma4_qos = [], [], [], []
    eff_ranks, sv2_ratios = [], []
    xi_sic = env.ch_model.sic_residual_coeff * sigma_e2

    for _ in range(n_episodes):
        env.reset_regime(regime, reset_fading=True)
        for _ in range(T_ep):
            ch = env.cur_ch
            _, (W_h, al_h, pT_h, pR_h, _) = closed_form_heuristic_solution(
                ch, env.Pmax_w, env.ch_model.sigma2, env.ch_model.B_hz,
                r_min=env.r_min, kappa=env.kappa, ris_mode=ris_mode,
                xi_sic=xi_sic, phase_bits=env.phase_bits, grid_search=False,
                u_bs_ris_unit=None,
            )
            h_true = compute_effective_channels(ch["h_d"], ch["H_c"], ch["chi_T"], ch["chi_R"], pT_h, pR_h)
            h_est = compute_effective_channels_blind(ch["h_d_hat"], ch["H_c_hat_R"], ch["H_c_hat_T"], pT_h, pR_h)

            m_noma = evaluate_clustered_noma(h_true, h_est, W_h, al_h, env.ch_model.sigma2, env.ch_model.B_hz, env.r_min, xi_sic=xi_sic)
            m_sdma = evaluate_sdma_4stream(h_true, h_est, env.Pmax_w, env.ch_model.sigma2, env.ch_model.B_hz, env.r_min)
            m_oma2 = evaluate_oma_2slot_tdma(h_true, h_est, env.Pmax_w, env.ch_model.sigma2, env.ch_model.B_hz, env.r_min)
            m_oma4 = evaluate_oma_tdma(h_true, h_est, env.Pmax_w, env.ch_model.sigma2, env.ch_model.B_hz, env.r_min)
            rk = effective_channel_rank_stats(h_true)

            heur_rates.append(m_noma["gross_rate_gbps"])
            sdma_rates.append(m_sdma["gross_rate_gbps"])
            oma2_rates.append(m_oma2["gross_rate_gbps"])
            oma4_rates.append(m_oma4["gross_rate_gbps"])
            heur_qos.append(1.0 if m_noma["qos_satisfied"] else 0.0)
            sdma_qos.append(1.0 if m_sdma["qos_satisfied"] else 0.0)
            oma2_qos.append(1.0 if m_oma2["qos_satisfied"] else 0.0)
            oma4_qos.append(1.0 if m_oma4["qos_satisfied"] else 0.0)
            eff_ranks.append(rk["effective_rank"])
            sv2_ratios.append(rk["sv_ratio_2_to_1"])

            env._sample_current_slot(advance=True)

    return {
        "heuristic_noma_gbps": float(np.mean(heur_rates)),
        "heuristic_noma_qos_sat": float(np.mean(heur_qos)),
        "heuristic_noma_qos_outage_pct": float(100.0 * (1.0 - np.mean(heur_qos))),
        "sdma_4stream_gbps": float(np.mean(sdma_rates)),
        "sdma_4stream_qos_sat": float(np.mean(sdma_qos)),
        "sdma_4stream_qos_outage_pct": float(100.0 * (1.0 - np.mean(sdma_qos))),
        "oma_2slot_gbps": float(np.mean(oma2_rates)),
        "oma_2slot_qos_sat": float(np.mean(oma2_qos)),
        "oma_2slot_qos_outage_pct": float(100.0 * (1.0 - np.mean(oma2_qos))),
        "oma_4slot_gbps": float(np.mean(oma4_rates)),
        "oma_4slot_qos_sat": float(np.mean(oma4_qos)),
        "oma_4slot_qos_outage_pct": float(100.0 * (1.0 - np.mean(oma4_qos))),
        "effective_rank": float(np.mean(eff_ranks)),
        "sv_ratio_2_to_1": float(np.mean(sv2_ratios)),
    }


class CentralizedPPOTrainer:
    """Single-Agent Centralized PPO (with optional identical blind W2 + multi-anchor EWC for fair CTDE comparison)."""

    def __init__(
        self,
        cfg: dict,
        env: MultiStarRisEnv,
        seed: int = 42,
        use_ewc: bool = True,
        detector_metric: str = "w2_blk_ue",
        detector_threshold: float = 0.813,
        lambda_actor: float | None = None,
    ):
        from collections import deque
        from .drift_detector import BaseDriftDetector
        from .env import compute_heuristic_bs_action, compute_heuristic_ris_action_from_obs

        self.cfg = cfg
        self.env = env
        self.seed = seed
        self.use_ewc = bool(use_ewc)
        torch.manual_seed(seed)
        np.random.seed(seed)
        self._rng = np.random.default_rng(seed + 4321)

        m_cfg = cfg["marl"]
        d_cfg = cfg["drift_detector"]
        self.T_ep = int(m_cfg["T_ep_slots"])
        self.gamma = float(m_cfg["gamma"])
        self.gae_lambda = float(m_cfg["gae_lambda"])
        self.clip_eps = float(m_cfg["clip_eps"])
        self.ppo_epochs = int(m_cfg["ppo_epochs"])
        self.c1_vf = float(m_cfg["value_loss_coef"])
        self.c2_ent = float(m_cfg["entropy_coef"])
        self.max_grad_norm = float(m_cfg["max_grad_norm"])
        self.warmup_ep = int(d_cfg["warmup_episodes"])

        # Same residual policy + primal-dual Lagrangian QoS backbone as CTDE MAPPO!
        self.use_residual = bool(m_cfg.get("use_residual_policy", True))
        init_gain = float(m_cfg.get("residual_init_gain", 0.01)) if self.use_residual else 0.1
        init_ls = float(m_cfg.get("residual_init_log_std", -1.1)) if self.use_residual else -0.4
        self.res_bound = float(m_cfg.get("residual_bound", 6.0)) if self.use_residual else 0.0
        self.nu_base = float(m_cfg.get("residual_nu_base", -3.5))
        self._a_heur_bs = compute_heuristic_bs_action(env.bs_param_mode, env.G, env.Mt)
        self._heur_ris_fn = compute_heuristic_ris_action_from_obs

        self.use_pd_qos = bool(m_cfg.get("use_primal_dual_qos", True))
        self.qos_target = float(m_cfg.get("qos_target_violation", 0.015))
        self.qos_dual_lr = float(m_cfg.get("qos_dual_lr", 10.0))
        self.qos_kmin = float(m_cfg.get("qos_kappa_min", 4.0))
        self.qos_kmax = float(m_cfg.get("qos_kappa_max", 45.0))
        self.kappa_vec = np.full(env.U, float(env.kappa), dtype=np.float64)
        self.env.kappa_vec = self.kappa_vec.copy()

        self.total_act_dim = env.bs_act_dim + env.K * env.ris_act_dim
        self.actor = GaussianMLPActor(
            env.state_dim, self.total_act_dim, hidden_dim=128,
            init_log_std=init_ls, init_gain=init_gain, residual_bound=self.res_bound,
        )
        self.critic = CentralizedCritic(env.state_dim, hidden_dim=128)
        self.ret_rms = RunningMeanStd()
        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=float(m_cfg["lr_actor"]), eps=1e-5)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=float(m_cfg["lr_critic"]), eps=1e-5)
        self.param_count = sum(p.numel() for p in self.actor.parameters()) + sum(p.numel() for p in self.critic.parameters())

        # Identical blind W2 detector + FIFO Q_W -> reservoir D_prev + bounded multi-anchor actor EWC!
        self.W = int(d_cfg["window_W"])
        self.detector = BaseDriftDetector(
            window_W=self.W, threshold=float(detector_threshold),
            persistence=int(d_cfg["persistence_slots"]), lockout=int(d_cfg["lockout_slots"]),
            reg_delta=float(d_cfg.get("reg_delta", 1e-3)), metric=detector_metric,
        )
        self.lambda_actor = float(m_cfg["ewc_lambda_actor"] if lambda_actor is None else lambda_actor)
        self.max_anchors = int(m_cfg.get("ewc_max_anchors", 6))
        self.min_fisher = int(d_cfg.get("min_fisher_samples", 64))
        self.buf_cap = int(m_cfg["fisher_buffer_size"])
        self.Q_W = deque()
        self.D_prev: List[np.ndarray] = []
        self.D_seen = 0
        self.snap_curr = [p.detach().clone() for p in self.actor.parameters()]
        self.snap_prev = [p.detach().clone() for p in self.actor.parameters()]
        self.anchors: List[Tuple[List[torch.Tensor], List[torch.Tensor]]] = []
        self.num_consolidations = 0

    def _split_and_exec_action(
        self, act: np.ndarray, obs_ris: List[np.ndarray], env_obj: MultiStarRisEnv
    ) -> Tuple[np.ndarray, List[np.ndarray]]:
        bs_d = act[: env_obj.bs_act_dim]
        bs_exec = (self._a_heur_bs + np.clip(bs_d, -self.res_bound, self.res_bound)) if self.use_residual else bs_d
        ris_execs = []
        off = env_obj.bs_act_dim
        for k in range(env_obj.K):
            rd = act[off : off + env_obj.ris_act_dim]
            if self.use_residual:
                ah = self._heur_ris_fn(obs_ris[k], k, env_obj.ris_param_mode, env_obj.Ng, env_obj.clamp_floor, self.nu_base)
                ris_execs.append(ah + np.clip(rd, -self.res_bound, self.res_bound))
            else:
                ris_execs.append(rd)
            off += env_obj.ris_act_dim
        return bs_exec, ris_execs

    def _push_clean_state(self, st: np.ndarray) -> None:
        self.Q_W.append(st.copy())
        if len(self.Q_W) > self.W:
            clean = self.Q_W.popleft()
            self.D_seen += 1
            if len(self.D_prev) < self.buf_cap:
                self.D_prev.append(clean)
            else:
                j = int(self._rng.integers(0, self.D_seen))
                if j < self.buf_cap:
                    self.D_prev[j] = clean

    def _consolidate_actor(self) -> None:
        if len(self.D_prev) < self.min_fisher:
            self.Q_W.clear()
            return
        live = [p.detach().clone() for p in self.actor.parameters()]
        anchor_w = [t.clone() for t in self.snap_prev]
        with torch.no_grad():
            for p, w in zip(self.actor.parameters(), anchor_w):
                p.copy_(w)

        M = min(len(self.D_prev), 128)
        idx = self._rng.choice(len(self.D_prev), size=M, replace=False) if len(self.D_prev) > M else np.arange(len(self.D_prev))
        st_b = torch.tensor(np.stack([self.D_prev[int(i)] for i in idx]), dtype=torch.float32)
        with torch.no_grad():
            a_samps = self.actor.get_dist(st_b).sample()
        params = dict(self.actor.named_parameters())
        p_names = list(params.keys())

        def loss_fn(p_dict, s_1, a_1):
            mean, std = torch.func.functional_call(self.actor, p_dict, (s_1.unsqueeze(0),))
            log_std = torch.log(torch.clamp(std, min=1e-6))
            lp = -0.5 * (((a_1.unsqueeze(0) - mean) / std) ** 2 + 2.0 * log_std + float(np.log(2.0 * np.pi)))
            return lp.sum()

        grads = torch.func.vmap(torch.func.grad(loss_fn), in_dims=(None, 0, 0))(params, st_b, a_samps)
        raw_f = [torch.mean(grads[k].detach() ** 2, dim=0) for k in p_names]
        scale = max(float(torch.cat([t.reshape(-1) for t in raw_f]).mean().item()), 1e-8)
        imp = [torch.clamp(t / scale, max=50.0) for t in raw_f]

        with torch.no_grad():
            for p, w in zip(self.actor.parameters(), live):
                p.copy_(w)
        self.anchors.append((anchor_w, imp))
        if len(self.anchors) > self.max_anchors:
            self.anchors.pop(0)
        self.num_consolidations += 1
        self.Q_W.clear()
        self.D_prev.clear()
        self.D_seen = 0

    def _ewc_penalty(self) -> torch.Tensor:
        if (not self.use_ewc) or (not self.anchors) or self.lambda_actor <= 0.0:
            return torch.tensor(0.0)
        R = len(self.anchors)
        tot = torch.tensor(0.0)
        for aw, iw in self.anchors:
            pen = torch.tensor(0.0)
            n_p = 0
            for p, p0, fm in zip(self.actor.parameters(), aw, iw):
                pen = pen + torch.sum(fm * (p - p0) ** 2)
                n_p += p.numel()
            tot = tot + (pen / max(n_p, 1))
        return 0.5 * self.lambda_actor * (tot / R)

    @torch.no_grad()
    def select_action(self, state: np.ndarray, deterministic: bool = False):
        st = torch.from_numpy(state).unsqueeze(0)
        dist = self.actor.get_dist(st)
        a = dist.mean if deterministic else dist.sample()
        lp = float(dist.log_prob(a).sum(dim=-1).item())
        val = float(self.critic(st).item()) * self.ret_rms.std + self.ret_rms.mean
        return a.squeeze(0).numpy(), lp, val

    def _update(self, states, acts, old_lps, rewards, values, dones, next_val):
        N_tr = len(rewards)
        rew = np.asarray(rewards, dtype=np.float64)
        val = np.asarray(values, dtype=np.float64)
        dn = np.asarray(dones, dtype=np.float64)
        adv = np.zeros(N_tr, dtype=np.float64)
        last = 0.0
        for t in reversed(range(N_tr)):
            vn = next_val if t == N_tr - 1 else val[t + 1]
            nt = 1.0 - dn[t]
            delta = rew[t] + self.gamma * vn * nt - val[t]
            last = delta + self.gamma * self.gae_lambda * nt * last
            adv[t] = last
        ret = adv + val
        self.ret_rms.update(ret)
        ret_n = torch.tensor((ret - self.ret_rms.mean) / self.ret_rms.std, dtype=torch.float32)
        adv_t = torch.tensor((adv - np.mean(adv)) / (np.std(adv) + 1e-8), dtype=torch.float32)
        st_t = torch.tensor(np.stack(states), dtype=torch.float32)
        ac_t = torch.tensor(np.stack(acts), dtype=torch.float32)
        lp_t = torch.tensor(np.asarray(old_lps), dtype=torch.float32)

        for _ in range(self.ppo_epochs):
            new_lp, ent = self.actor.evaluate_actions(st_t, ac_t)
            ratio = torch.exp(torch.clamp(new_lp - lp_t, -10.0, 10.0))
            loss_a = -torch.min(ratio * adv_t, torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv_t).mean() - self.c2_ent * ent.mean()
            if self.use_ewc:
                loss_a = loss_a + self._ewc_penalty()
            self.opt_actor.zero_grad()
            loss_a.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            self.opt_actor.step()

            loss_v = self.c1_vf * torch.mean((self.critic(st_t) - ret_n) ** 2)
            self.opt_critic.zero_grad()
            loss_v.backward()
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            self.opt_critic.step()

    @torch.no_grad()
    def evaluate_heldout(self, regime: str, eval_seed: int, n_episodes: int = 8) -> dict:
        ev_env = make_eval_env_from(self.env, eval_seed)
        rates, qos_l = [], []
        for _ in range(n_episodes):
            obs, state = ev_env.reset_regime(regime, reset_fading=True)
            ep_r, ep_q = 0.0, 0.0
            for _ in range(self.T_ep):
                act, _, _ = self.select_action(state, deterministic=True)
                bs_a, ris_as = self._split_and_exec_action(act, obs["ris"], ev_env)
                obs, state, _, info = ev_env.step(bs_a, ris_as, use_prepared_ris=False, compute_drift_feat=False)
                ep_r += info["gross_rate_gbps"]
                ep_q += 1.0 if info["qos_satisfied"] else 0.0
            rates.append(ep_r / self.T_ep)
            qos_l.append(ep_q / self.T_ep)
        q_sat = float(np.mean(qos_l))
        return {"mean_rate": float(np.mean(rates)), "qos_sat": q_sat, "qos_outage_pct": float(100.0 * (1.0 - q_sat))}

    def run_sequence(self, seq: List[str], episodes_per_phase: int) -> dict:
        t0 = time.perf_counter()
        eval_eps = int(self.cfg["experiments"].get("eval_suite_episodes", 8))
        eval_history = {}
        obs, state = self.env.reset_regime(seq[0], reset_fading=True)
        self.detector.reset()
        global_ep = 0
        for p_idx, reg in enumerate(seq):
            if p_idx > 0:
                if p_idx == 1:
                    eval_history["pre_T_A"] = self.evaluate_heldout("T_A", REGIME_SEED_BASE["T_A"] + self.seed, eval_eps)
                elif p_idx == 2:
                    eval_history["end_T_B"] = self.evaluate_heldout(seq[1], REGIME_SEED_BASE[seq[1]] + self.seed, eval_eps)
                    eval_history["zeroshot_T_A"] = self.evaluate_heldout("T_A", REGIME_SEED_BASE["T_A"] + self.seed, eval_eps)
                obs, state = self.env.transition_regime(reg, continuous_crossing=True)
            for ep in range(episodes_per_phase):
                global_ep += 1
                sts, acs, lps, rws, vls, dns = [], [], [], [], [], []
                ep_viol_cnt = np.zeros(self.env.U, dtype=np.float64)
                drift_ep = False
                for slot in range(self.T_ep):
                    act, lp, vl = self.select_action(state, deterministic=False)
                    bs_a, ris_as = self._split_and_exec_action(act, obs["ris"], self.env)
                    next_obs, next_state, rw, info = self.env.step(
                        bs_a, ris_as, use_prepared_ris=False, compute_drift_feat=self.use_ewc
                    )
                    ep_viol_cnt += (info["se_per_ue"] < self.env.r_min).astype(np.float64)
                    sts.append(state); acs.append(act); lps.append(lp)
                    rws.append(rw); vls.append(vl); dns.append(1.0 if slot == self.T_ep - 1 else 0.0)
                    if self.use_ewc:
                        _, trig = self.detector.update(info["drift_feat"], allow_trigger=(global_ep > self.warmup_ep), chi_T=info["chi_T"])
                        if trig:
                            drift_ep = True
                            if self.use_pd_qos:
                                self.kappa_vec[:] = float(self.env.kappa)
                                self.env.kappa_vec = self.kappa_vec.copy()
                            self._consolidate_actor()
                        else:
                            self._push_clean_state(state)
                    obs, state = next_obs, next_state
                if self.use_pd_qos:
                    k0 = float(self.env.kappa)
                    self.kappa_vec = np.clip(
                        0.92 * self.kappa_vec + 0.08 * k0 + self.qos_dual_lr * (ep_viol_cnt / self.T_ep - self.qos_target),
                        self.qos_kmin, self.qos_kmax,
                    )
                    self.env.kappa_vec = self.kappa_vec.copy()
                if self.use_ewc and (not drift_ep):
                    self.snap_prev = self.snap_curr
                    self.snap_curr = [p.detach().clone() for p in self.actor.parameters()]
                with torch.no_grad():
                    nv = float(self.critic(torch.from_numpy(state).unsqueeze(0)).item()) * self.ret_rms.std + self.ret_rms.mean
                self._update(sts, acs, lps, rws, vls, dns, nv)
                if ep >= 1:
                    obs, state = self.env.advance_macro_episode()
        eval_history["final_T_A"] = self.evaluate_heldout("T_A", REGIME_SEED_BASE["T_A"] + self.seed, eval_eps)
        return {
            "eval_history": eval_history,
            "total_time_s": time.perf_counter() - t0,
            "param_count": self.param_count,
            "num_consolidations": self.num_consolidations,
        }
