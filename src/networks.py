"""CTDE Multi-Agent Neural Network Architectures for Physics-Informed Continual MAPPO.

All actors (BS Agent 0 and STAR-RIS Agents 1..K) use compact, well-conditioned 2-layer MLPs
with LayerNorm + Tanh + orthogonal initialization. Because the physics-informed action space
is compact and N-independent (12 dims for BS, 24 dims per STAR-RIS), there is ZERO H < 4N rank
bottleneck at N=64, sub-millisecond inference on CPU/ONNX, and fast convergence near AO/SCA!
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal


def _ortho_init(layer: nn.Linear, gain: float = math.sqrt(2.0)) -> None:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0.0)


class RunningMeanStd:
    """Welford running mean/variance tracker for stable value/return normalization."""

    def __init__(self, eps: float = 1e-4):
        self.mean: float = 0.0
        self.var: float = 1.0
        self.count: float = eps

    def update(self, x: np.ndarray) -> None:
        arr = np.asarray(x, dtype=np.float64).reshape(-1)
        if arr.size == 0:
            return
        batch_mean = float(np.mean(arr))
        batch_var = float(np.var(arr))
        batch_count = float(arr.size)

        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + (delta ** 2) * self.count * batch_count / tot_count
        self.mean = new_mean
        self.var = m2 / tot_count
        self.count = tot_count

    @property
    def std(self) -> float:
        return math.sqrt(max(self.var, 1e-6))


class GaussianMLPActor(nn.Module):
    """Decentralized Continuous Gaussian Actor (used for BS Agent 0 and STAR-RIS Agents 1..K).

    Supports bounded zero-initialized residual policies (v5):
      mean(o_t) = residual_bound * tanh(mean_head(h))  if residual_bound > 0 else mean_head(h)
    with final linear layer initialized near zero (init_gain = 0.01) so Episode 0 begins directly
    on the Blind Heuristic manifold a_t = a_heur(o_t) + Delta a_t!
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dim: int = 128,
        init_log_std: float = -0.5,
        init_gain: float = 0.1,
        residual_bound: float = 0.0,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.residual_bound = float(residual_bound)
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
        )
        self.mean_head = nn.Linear(hidden_dim, act_dim)
        self.log_std = nn.Parameter(torch.full((act_dim,), init_log_std))

        for m in self.net:
            if isinstance(m, nn.Linear):
                _ortho_init(m, gain=math.sqrt(2.0))
        _ortho_init(self.mean_head, gain=float(init_gain))

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.net(obs)
        raw_mean = self.mean_head(h)
        if self.residual_bound > 0.0:
            mean = self.residual_bound * torch.tanh(raw_mean / self.residual_bound)
        else:
            mean = raw_mean
        std = torch.exp(torch.clamp(self.log_std, -3.0, 0.5)).expand_as(mean)
        return mean, std

    def get_dist(self, obs: torch.Tensor) -> Normal:
        mean, std = self.forward(obs)
        return Normal(mean, std)

    def evaluate_actions(self, obs: torch.Tensor, actions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        dist = self.get_dist(obs)
        log_prob = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return log_prob, entropy


class CentralizedCritic(nn.Module):
    """Centralized Value Network V_psi(s_t) under CTDE."""

    def __init__(self, state_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.state_dim = state_dim
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        for m in self.net:
            if isinstance(m, nn.Linear):
                gain = 1.0 if m.out_features == 1 else math.sqrt(2.0)
                _ortho_init(m, gain=gain)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state).squeeze(-1)


def count_model_parameters(
    bs_actor: nn.Module, ris_actors: List[nn.Module], critic: nn.Module
) -> Dict[str, int]:
    """Exact single-source-of-truth parameter count across all actors and centralized critic."""
    p_bs = sum(p.numel() for p in bs_actor.parameters())
    p_ris_each = [sum(p.numel() for p in m.parameters()) for m in ris_actors]
    p_critic = sum(p.numel() for p in critic.parameters())
    return {
        "bs_actor": p_bs,
        "ris_actor_each": p_ris_each[0] if p_ris_each else 0,
        "ris_actors_total": sum(p_ris_each),
        "critic": p_critic,
        "total": p_bs + sum(p_ris_each) + p_critic,
    }
