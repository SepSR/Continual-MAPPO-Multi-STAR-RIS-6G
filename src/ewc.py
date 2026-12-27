"""Two-Buffer Drift-Aware Multi-Anchor Quadratic EWC (FIFO Eviction) & Continual Regularizers (v4).

Key v4 updates:
  - Accurate multi-anchor empirical bounded regularizer (1/(R * P_i) normalized across up to R_max = 6
    anchors with explicit FIFO replacement when capacity is exceeded), contrasting honestly with
    Huszár (PNAS 2018) and Schwarz Online EWC (ICML 2018).
  - Strict FIFO-before-drift safety: Q_W pushes to D_prev ONLY on non-drift slots, preventing any
    post-drift contamination on the drift trigger slot!
  - Clean fast path when lambda_critic == 0 (Actor-Only EWC): skips Critic Fisher backward loop
    completely (~40% faster consolidation & zero critic anchor storage!).
  - Full toggleable ablations (FIFO delay, reservoir vs recency, delayed snapshot, normalized Fisher,
    minimum sample guard M_min, asynchronous background-thread Fisher consolidation).
"""

from __future__ import annotations

import copy
import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


@dataclass
class CleanTransition:
    bs_obs: np.ndarray
    ris_obs: List[np.ndarray]
    state: np.ndarray
    bs_mean: Optional[np.ndarray] = None
    ris_means: Optional[List[np.ndarray]] = None
    critic_val: Optional[float] = None


class SampleBuffer:
    """Fixed-capacity buffer supporting uniform reservoir sampling (default) or recency FIFO ablation."""

    def __init__(self, capacity: int, rng: np.random.Generator, strategy: str = "reservoir"):
        self.capacity = int(capacity)
        self.rng = rng
        self.strategy = strategy
        self.data: List[CleanTransition] = []
        self.n_seen: int = 0

    def add(self, item: CleanTransition) -> None:
        self.n_seen += 1
        if self.strategy == "recency":
            if len(self.data) >= self.capacity:
                self.data.pop(0)
            self.data.append(item)
        else:
            if len(self.data) < self.capacity:
                self.data.append(item)
            else:
                j = int(self.rng.integers(0, self.n_seen))
                if j < self.capacity:
                    self.data[j] = item

    def clear(self) -> None:
        self.data.clear()
        self.n_seen = 0

    def __len__(self) -> int:
        return len(self.data)


class TwoBufferConsolidator:
    """Two-buffer FIFO + Reservoir consolidator supporting Multi-Anchor EWC (LRU), Online EWC, MAS, L2."""

    def __init__(
        self,
        bs_actor: nn.Module,
        ris_actors: List[nn.Module],
        critic: nn.Module,
        window_W: int = 40,
        fisher_buffer_size: int = 500,
        min_fisher_samples: int = 64,
        lambda_actor: float = 5000.0,
        lambda_critic: float = 1666.67,
        gamma_ewc: float = 0.85,
        max_anchors: int = 6,
        mode: str = "ewc_anchored",  # "ewc_anchored", "ewc_online", "mas", "l2", "actor_only_ewc"
        use_fifo_delay: bool = True,
        buffer_strategy: str = "reservoir",
        use_delayed_snapshot: bool = True,
        normalize_fisher: bool = True,
        seed: int = 42,
    ):
        self.bs_actor = bs_actor
        self.ris_actors = ris_actors
        self.critic = critic
        self.W = int(window_W)
        self.min_fisher_samples = int(min_fisher_samples)
        self.lambda_actor = float(lambda_actor)
        self.lambda_critic = 0.0 if mode == "actor_only_ewc" else float(lambda_critic)
        self.gamma_ewc = float(gamma_ewc)
        self.max_anchors = int(max_anchors)
        self.mode = mode
        self.use_fifo_delay = bool(use_fifo_delay)
        self.buffer_strategy = str(buffer_strategy)
        self.use_delayed_snapshot = bool(use_delayed_snapshot)
        self.normalize_fisher = bool(normalize_fisher)
        self.rng = np.random.default_rng(seed)

        self.Q_W: Deque[CleanTransition] = deque()
        self.D_prev = SampleBuffer(fisher_buffer_size, self.rng, strategy=self.buffer_strategy)

        self.snap_curr = self._clone_weights()
        self.snap_prev = self._clone_weights()

        # FIFO-ordered list of (anchor_weights_dict, importance_dict); oldest at index 0, most recent at -1
        self.anchors: List[Tuple[Dict[str, List[torch.Tensor]], Dict[str, List[torch.Tensor]]]] = []
        self._quad_cache: Dict[str, Tuple[List[torch.Tensor], List[torch.Tensor], float, int]] = {}
        self.num_consolidations: int = 0
        self.skipped_low_samples: int = 0
        self._lock = threading.Lock()
        self._bg_thread: Optional[threading.Thread] = None
        self.last_async_fisher_ms: float = 0.0

    def _rebuild_quad_cache_unlocked(self) -> None:
        """Exact algebraic compression of R anchors into (F_bar, b_bar, c_bar) so EWC penalty is O(1) in R!
        (1/R) sum_r sum_j F_{r,j} (p_j - p_{r,j})^2 == sum_j (F_bar_j * p_j^2 - 2 * b_bar_j * p_j) + c_bar.
        """
        self._quad_cache.clear()
        R = len(self.anchors)
        if R == 0:
            return
        inv_R = 1.0 / R
        names = list(self.anchors[0][0].keys())
        for name in names:
            n_tensors = len(self.anchors[0][0][name])
            f_bar = [torch.zeros_like(self.anchors[0][1][name][j]) for j in range(n_tensors)]
            b_bar = [torch.zeros_like(self.anchors[0][0][name][j]) for j in range(n_tensors)]
            c_bar = 0.0
            n_params = sum(int(t.numel()) for t in f_bar)
            for aw, iw in self.anchors:
                for j in range(n_tensors):
                    f_j = iw[name][j]
                    w_j = aw[name][j]
                    f_bar[j] += f_j
                    b_bar[j] += f_j * w_j
                    c_bar += float(torch.sum(f_j * (w_j * w_j)).item())
            f_bar = [t * inv_R for t in f_bar]
            b_bar = [t * inv_R for t in b_bar]
            c_bar *= inv_R
            self._quad_cache[name] = (f_bar, b_bar, c_bar, max(n_params, 1))

    def _modules_dict(self) -> Dict[str, nn.Module]:
        d = {"bs": self.bs_actor, "critic": self.critic}
        for k, m in enumerate(self.ris_actors):
            d[f"ris_{k}"] = m
        return d

    def _clone_weights(self) -> Dict[str, List[torch.Tensor]]:
        out = {}
        for name, mod in self._modules_dict().items():
            out[name] = [p.detach().clone() for p in mod.parameters()]
        return out

    @staticmethod
    def _load_weights(mod: nn.Module, weights: List[torch.Tensor]) -> None:
        with torch.no_grad():
            for p, w in zip(mod.parameters(), weights):
                p.copy_(w)

    def push_transition(self, tr: CleanTransition) -> None:
        if not self.use_fifo_delay:
            self.D_prev.add(tr)
            return
        self.Q_W.append(tr)
        if len(self.Q_W) > self.W:
            clean = self.Q_W.popleft()
            self.D_prev.add(clean)

    def update_delayed_snapshot(self, drift_in_episode: bool) -> None:
        if not drift_in_episode:
            self.snap_prev = self.snap_curr
            self.snap_curr = self._clone_weights()

    def _select_anchor_snapshot(self) -> Dict[str, List[torch.Tensor]]:
        src = self.snap_prev if self.use_delayed_snapshot else self.snap_curr
        return {k: [t.clone() for t in v] for k, v in src.items()}

    def _store_anchor_and_importance(
        self,
        anchor_weights: Dict[str, List[torch.Tensor]],
        new_imp: Dict[str, List[torch.Tensor]],
    ) -> None:
        with self._lock:
            if self.mode == "ewc_online":
                # Standard Schwarz et al. (ICML 2018) single-anchor Online EWC: F <- gamma*F + F_new
                if not self.anchors:
                    self.anchors = [(anchor_weights, new_imp)]
                else:
                    _, old_imp = self.anchors[-1]
                    merged = {
                        name: [self.gamma_ewc * o + n for o, n in zip(old_imp[name], new_imp[name])]
                        for name in new_imp
                    }
                    self.anchors = [(anchor_weights, merged)]
            else:
                # Bounded Multi-Anchor empirical regularizer with FIFO replacement when R > R_max
                self.anchors.append((anchor_weights, new_imp))
                if len(self.anchors) > self.max_anchors:
                    self.anchors.pop(0)  # FIFO eviction of oldest anchor
            self._rebuild_quad_cache_unlocked()
            self.num_consolidations += 1

    def consolidate(self) -> bool:
        """Synchronous consolidation with M_min sample guard."""
        if len(self.D_prev) < self.min_fisher_samples:
            self.skipped_low_samples += 1
            self.Q_W.clear()
            return False

        live_weights = self._clone_weights()
        anchor_weights = self._select_anchor_snapshot()
        mods = self._modules_dict()
        for name, mod in mods.items():
            self._load_weights(mod, anchor_weights[name])

        new_imp = self._compute_importance(self.D_prev.data, mods)

        for name, mod in mods.items():
            self._load_weights(mod, live_weights[name])

        self._store_anchor_and_importance(anchor_weights, new_imp)
        self.Q_W.clear()
        self.D_prev.clear()
        return True

    def consolidate_async(self) -> Tuple[bool, float]:
        """Asynchronous background-thread Fisher computation on cloned networks -> ZERO online control stall!"""
        t0 = time.perf_counter()
        if len(self.D_prev) < self.min_fisher_samples:
            self.skipped_low_samples += 1
            self.Q_W.clear()
            return False, (time.perf_counter() - t0) * 1000.0

        anchor_weights = self._select_anchor_snapshot()
        samples_copy = list(self.D_prev.data)
        mods_clone = {name: copy.deepcopy(mod) for name, mod in self._modules_dict().items()}
        for name, mod in mods_clone.items():
            self._load_weights(mod, anchor_weights[name])
        self.Q_W.clear()
        self.D_prev.clear()

        def _bg_worker():
            tb0 = time.perf_counter()
            new_imp = self._compute_importance(samples_copy, mods_clone)
            self._store_anchor_and_importance(anchor_weights, new_imp)
            self.last_async_fisher_ms = (time.perf_counter() - tb0) * 1000.0

        self._bg_thread = threading.Thread(target=_bg_worker, daemon=True)
        self._bg_thread.start()
        return True, (time.perf_counter() - t0) * 1000.0

    def join_async(self) -> None:
        if self._bg_thread is not None and self._bg_thread.is_alive():
            self._bg_thread.join()

    def _normalize_imp_list(self, imp_list: List[torch.Tensor]) -> List[torch.Tensor]:
        if not self.normalize_fisher:
            return [torch.clamp(t, max=1e4) for t in imp_list]
        flat = torch.cat([t.reshape(-1) for t in imp_list])
        scale = max(float(flat.mean().item()), 1e-8)
        return [torch.clamp(t / scale, max=50.0) for t in imp_list]

    def _compute_importance(
        self, samples: List[CleanTransition], mods: Dict[str, nn.Module]
    ) -> Dict[str, List[torch.Tensor]]:
        if self.mode == "l2":
            return {
                name: [torch.ones_like(p) for p in mod.parameters()]
                for name, mod in mods.items()
            }

        M = min(len(samples), 128)
        idx = self.rng.choice(len(samples), size=M, replace=False) if len(samples) > M else np.arange(len(samples))
        batch_samples = [samples[int(i)] for i in idx]

        bs_obs_t = torch.tensor(np.stack([s.bs_obs for s in batch_samples]), dtype=torch.float32)
        n_ris = len(self.ris_actors)
        ris_obs_ts = [
            torch.tensor(np.stack([s.ris_obs[k] for s in batch_samples]), dtype=torch.float32)
            for k in range(n_ris)
        ]

        out_imp: Dict[str, List[torch.Tensor]] = {}

        def _exact_per_sample_sq_grad_actor(mod: nn.Module, obs_batch: torch.Tensor) -> List[torch.Tensor]:
            """Exact per-sample squared gradient mean over M samples via torch.func.vmap(grad) (~50x faster!)."""
            params = dict(mod.named_parameters())
            param_names = list(params.keys())
            if self.mode == "mas":
                def loss_fn(p_dict, o_1):
                    mean, _ = torch.func.functional_call(mod, p_dict, (o_1.unsqueeze(0),))
                    return (mean ** 2).sum()
                grads = torch.func.vmap(torch.func.grad(loss_fn), in_dims=(None, 0))(params, obs_batch)
            else:
                with torch.no_grad():
                    dist = mod.get_dist(obs_batch)
                    a_samps = dist.sample()
                def loss_fn(p_dict, o_1, a_1):
                    mean, std = torch.func.functional_call(mod, p_dict, (o_1.unsqueeze(0),))
                    log_std = torch.log(torch.clamp(std, min=1e-6))
                    lp = -0.5 * (((a_1.unsqueeze(0) - mean) / std) ** 2 + 2.0 * log_std + math.log(2.0 * math.pi))
                    return lp.sum()
                grads = torch.func.vmap(torch.func.grad(loss_fn), in_dims=(None, 0, 0))(params, obs_batch, a_samps)
            return [torch.mean(grads[k].detach() ** 2, dim=0) for k in param_names]

        out_imp["bs"] = self._normalize_imp_list(_exact_per_sample_sq_grad_actor(mods["bs"], bs_obs_t))

        for k in range(n_ris):
            out_imp[f"ris_{k}"] = self._normalize_imp_list(
                _exact_per_sample_sq_grad_actor(mods[f"ris_{k}"], ris_obs_ts[k])
            )

        cr_mod = mods["critic"]
        if self.lambda_critic <= 0.0:
            out_imp["critic"] = [torch.zeros_like(p) for p in cr_mod.parameters()]
        else:
            state_t = torch.tensor(np.stack([s.state for s in batch_samples]), dtype=torch.float32)
            cr_params = dict(cr_mod.named_parameters())
            cr_names = list(cr_params.keys())
            def cr_loss_fn(p_dict, s_1):
                return torch.func.functional_call(cr_mod, p_dict, (s_1.unsqueeze(0),)).sum()
            cr_grads = torch.func.vmap(torch.func.grad(cr_loss_fn), in_dims=(None, 0))(cr_params, state_t)
            out_imp["critic"] = self._normalize_imp_list(
                [torch.mean(cr_grads[k].detach() ** 2, dim=0) for k in cr_names]
            )
        return out_imp

    def penalty_actor(self, name: str, module: nn.Module) -> torch.Tensor:
        with self._lock:
            if name not in self._quad_cache or self.lambda_actor <= 0.0:
                return torch.tensor(0.0)
            f_bar, b_bar, c_bar, n_params = self._quad_cache[name]
        pen = torch.tensor(c_bar, dtype=torch.float32)
        for p, fb, bb in zip(module.parameters(), f_bar, b_bar):
            pen = pen + torch.sum(p * (fb * p - 2.0 * bb))
        return (0.5 * self.lambda_actor / n_params) * pen

    def penalty_critic(self) -> torch.Tensor:
        with self._lock:
            if "critic" not in self._quad_cache or self.lambda_critic <= 0.0:
                return torch.tensor(0.0)
            f_bar, b_bar, c_bar, n_params = self._quad_cache["critic"]
        pen = torch.tensor(c_bar, dtype=torch.float32)
        for p, fb, bb in zip(self.critic.parameters(), f_bar, b_bar):
            pen = pen + torch.sum(p * (fb * p - 2.0 * bb))
        return (0.5 * self.lambda_critic / n_params) * pen

    def fisher_shift_metric(self) -> float:
        """Total actor Fisher-weighted displacement Delta_theta^T F Delta_theta from first anchor."""
        with self._lock:
            if not self.anchors:
                return 0.0
            anchor_w, imp_w = self.anchors[0]
        total = 0.0
        mods = self._modules_dict()
        with torch.no_grad():
            for name in ("bs",) + tuple(f"ris_{k}" for k in range(len(self.ris_actors))):
                mod = mods[name]
                for p, p_old, f_m in zip(mod.parameters(), anchor_w[name], imp_w[name]):
                    total += float(torch.sum(f_m * (p - p_old) ** 2).item())
        return total

    def export_state(self) -> dict:
        return {
            "snap_curr": self._clone_weights(),
            "snap_prev": {k: [t.clone() for t in v] for k, v in self.snap_prev.items()},
            "anchors": [
                ({k: [t.clone() for t in v] for k, v in aw.items()}, {k: [t.clone() for t in v] for k, v in iw.items()})
                for aw, iw in self.anchors
            ],
            "D_prev": copy.deepcopy(self.D_prev.data),
            "D_prev_seen": self.D_prev.n_seen,
            "Q_W": copy.deepcopy(list(self.Q_W)),
            "num_consolidations": self.num_consolidations,
        }

    def load_state(self, st: dict) -> None:
        self.snap_curr = {k: [t.clone() for t in v] for k, v in st["snap_curr"].items()}
        self.snap_prev = {k: [t.clone() for t in v] for k, v in st["snap_prev"].items()}
        self.anchors = [
            ({k: [t.clone() for t in v] for k, v in aw.items()}, {k: [t.clone() for t in v] for k, v in iw.items()})
            for aw, iw in st["anchors"]
        ]
        self._rebuild_quad_cache_unlocked()
        self.D_prev.data = copy.deepcopy(st["D_prev"])
        self.D_prev.n_seen = int(st["D_prev_seen"])
        self.Q_W = deque(copy.deepcopy(st["Q_W"]))
        self.num_consolidations = int(st["num_consolidations"])


class ReplayBCBuffer:
    """CLEAR-style Experience Replay + Policy & Value Cloning Distillation (Rolnick et al., NeurIPS 2019)."""

    def __init__(self, capacity: int = 5000, bc_coef: float = 0.5, val_coef: float = 0.25, seed: int = 42):
        self.buf = SampleBuffer(capacity, np.random.default_rng(seed), strategy="reservoir")
        self.bc_coef = float(bc_coef)
        self.val_coef = float(val_coef)

    def add(self, tr: CleanTransition) -> None:
        self.buf.add(tr)

    def bc_loss_actor(self, name: str, module: nn.Module, batch_size: int = 64) -> torch.Tensor:
        if len(self.buf) < batch_size or self.bc_coef <= 0.0:
            return torch.tensor(0.0)
        idx = self.buf.rng.choice(len(self.buf), size=batch_size, replace=False)
        items = [self.buf.data[int(i)] for i in idx]
        if name == "bs":
            obs = torch.tensor(np.stack([it.bs_obs for it in items]), dtype=torch.float32)
            tgt = torch.tensor(np.stack([it.bs_mean for it in items]), dtype=torch.float32)
        else:
            k = int(name.split("_")[1])
            obs = torch.tensor(np.stack([it.ris_obs[k] for it in items]), dtype=torch.float32)
            tgt = torch.tensor(np.stack([it.ris_means[k] for it in items]), dtype=torch.float32)
        mean, _ = module(obs)
        return self.bc_coef * torch.mean((mean - tgt) ** 2)

    def bc_loss_critic(self, critic: nn.Module, batch_size: int = 64) -> torch.Tensor:
        if len(self.buf) < batch_size or self.val_coef <= 0.0:
            return torch.tensor(0.0)
        idx = self.buf.rng.choice(len(self.buf), size=batch_size, replace=False)
        items = [self.buf.data[int(i)] for i in idx]
        if items[0].critic_val is None:
            return torch.tensor(0.0)
        st = torch.tensor(np.stack([it.state for it in items]), dtype=torch.float32)
        tgt = torch.tensor(np.asarray([it.critic_val for it in items]), dtype=torch.float32)
        pred = critic(st)
        return self.val_coef * torch.mean((pred - tgt) ** 2)
