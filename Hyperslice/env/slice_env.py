
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from config import Config
from .users import URLLCUser, mMTCDevice


class SliceEnv(gym.Env):
    """5G network slice resource allocation environment.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        cfg: Config,
        fl_profiler: Any = None,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.fl_profiler = fl_profiler
        self._seed = seed if seed is not None else cfg.seed
        self.rng = np.random.default_rng(self._seed)

        # Create users 
        self.urllc_users: List[URLLCUser] = [
            URLLCUser(
                uid=i,
                rng=np.random.default_rng(self.rng.integers(0, 2**31)),
                latency_budget=cfg.urllc_latency_budget_slots,
                history_len=cfg.fl_history_len,
            )
            for i in range(cfg.n_urllc_users)
        ]
        self.mmtc_devices: List[mMTCDevice] = [
            mMTCDevice(
                uid=cfg.n_urllc_users + i,
                rng=np.random.default_rng(self.rng.integers(0, 2**31)),
                battery_budget=cfg.mmtc_battery_budget,
                history_len=cfg.fl_history_len,
            )
            for i in range(cfg.n_mmtc_devices)
        ]
        self.all_users = self.urllc_users + self.mmtc_devices  # type: ignore[list-item]

        #  Spaces 
        self.action_space = spaces.Box(
            low=np.array([0.0], dtype=np.float32),
            high=np.array([1.0], dtype=np.float32),
            dtype=np.float32,
        )
        obs_dim = self._obs_dim()
        self.observation_space = spaces.Box(
            low=-np.ones(obs_dim, dtype=np.float32),
            high=np.ones(obs_dim, dtype=np.float32) * 2.0,
            dtype=np.float32,
        )

        #  Episode bookkeeping 
        self.slot: int = 0
        self.current_urllc_frac: float = 0.5
        self.fl_rounds_done: int = 0
        self.fl_predictions: np.ndarray = np.zeros(
            cfg.total_users, dtype=np.float32
        )

        #  Per-episode accumulators 
        self.ep_urllc_delivered: int = 0
        self.ep_urllc_dropped: int = 0
        self.ep_mmtc_delivered: int = 0
        self.ep_mmtc_dropped: int = 0

    #  Observation dimension 
    def _obs_dim(self) -> int:
        """Compute observation vector length from config."""
        urllc_agg = 4
        urllc_per = self.cfg.n_urllc_users * 6
        mmtc_agg = 4
        mmtc_top10 = min(self.cfg.n_mmtc_devices, 10) * 6
        fl_dim = self.cfg.total_users if self.fl_profiler is not None else 0
        return urllc_agg + urllc_per + mmtc_agg + mmtc_top10 + fl_dim

    # ── Gym API ────────────────────────────────────────────────────────
    def reset(
        self,
        *,
        seed: int | None = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset environment to initial state."""
        super().reset(seed=seed)
        if seed is not None:
            self._seed = seed
        self.rng = np.random.default_rng(self._seed)

        for u in self.urllc_users:
            u.reset(np.random.default_rng(self.rng.integers(0, 2**31)))
        for d in self.mmtc_devices:
            d.reset(np.random.default_rng(self.rng.integers(0, 2**31)))

        self.slot = 0
        self.current_urllc_frac = 0.5
        self.fl_rounds_done = 0
        self.fl_predictions = np.zeros(self.cfg.total_users, dtype=np.float32)
        self.ep_urllc_delivered = 0
        self.ep_urllc_dropped = 0
        self.ep_mmtc_delivered = 0
        self.ep_mmtc_dropped = 0

        return self._build_obs(), {}

    def step(
        self, action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Execute one TTI (1 ms time slot).
        """
        urllc_frac = float(np.clip(action[0], 0.0, 1.0))
        self.current_urllc_frac = urllc_frac
        n_prb = self.cfg.n_resource_blocks
        urllc_rbs = int(round(urllc_frac * n_prb))
        mmtc_rbs = n_prb - urllc_rbs

        # 1. Generate traffic & update channels
        for u in self.urllc_users:
            u.generate_traffic(self.slot)
            u.update_channel()
        for d in self.mmtc_devices:
            d.generate_traffic(self.slot)
            d.update_channel()

        # 2. Intra-slice scheduling
        urllc_del, urllc_drop = self._schedule_urllc(urllc_rbs)
        mmtc_del, mmtc_drop = self._schedule_mmtc(mmtc_rbs)

        self.ep_urllc_delivered += urllc_del
        self.ep_urllc_dropped += urllc_drop
        self.ep_mmtc_delivered += mmtc_del
        self.ep_mmtc_dropped += mmtc_drop

        # 3. FL profiler integration
        if (
            self.fl_profiler is not None
            and self.slot > 0
            and self.slot % self.cfg.fl_aggregation_interval == 0
        ):
            self.fl_profiler.federated_round(self.all_users)
            self.fl_rounds_done += 1
        if self.fl_profiler is not None:
            self.fl_predictions = self.fl_profiler.get_predictions(self.all_users)

        # 4. Reward
        reward = self._compute_reward(
            urllc_del, urllc_drop, mmtc_del, mmtc_drop, urllc_rbs, mmtc_rbs
        )

        self.slot += 1
        terminated = self.slot >= self.cfg.episode_slots
        truncated = False

        info = {
            "urllc_delivered": urllc_del,
            "urllc_dropped": urllc_drop,
            "mmtc_delivered": mmtc_del,
            "mmtc_dropped": mmtc_drop,
            "urllc_frac": urllc_frac,
            "fl_rounds": self.fl_rounds_done,
            "slot": self.slot,
        }
        if terminated:
            total_urllc = self.ep_urllc_delivered + self.ep_urllc_dropped
            info["ep_urllc_reliability"] = (
                self.ep_urllc_delivered / max(total_urllc, 1)
            )
            total_mmtc = self.ep_mmtc_delivered + self.ep_mmtc_dropped
            info["ep_mmtc_delivery"] = (
                self.ep_mmtc_delivered / max(total_mmtc, 1)
            )

        return self._build_obs(), reward, terminated, truncated, info

    # ── Intra-slice schedulers ─────────────────────────────────────────
    def _schedule_urllc(self, total_rbs: int) -> Tuple[int, int]:
        """Proportional-fair URLLC scheduler weighted by CQI × priority × queue.
        """
        if total_rbs == 0:
            # Still need to age-out expired packets
            total_del = 0
            total_drop = 0
            for u in self.urllc_users:
                _, dr, _ = u.serve(0, self.slot)
                total_drop += dr
            return total_del, total_drop

        # Compute weights
        weights = np.zeros(len(self.urllc_users), dtype=np.float64)
        for i, u in enumerate(self.urllc_users):
            queue_len = len(u.buffer)
            weights[i] = u.cqi * u.qos_priority * (1.0 + queue_len)

        total_w = weights.sum()
        if total_w < 1e-12:
            # Equal split
            per_user = total_rbs // len(self.urllc_users)
            allocations = [per_user] * len(self.urllc_users)
        else:
            fracs = weights / total_w
            allocations_f = fracs * total_rbs
            allocations = [int(a) for a in allocations_f]
            # Distribute remainder to highest-weight users
            remainder = total_rbs - sum(allocations)
            indices = np.argsort(-weights)
            for idx in indices[:remainder]:
                allocations[idx] += 1

        total_del = 0
        total_drop = 0
        for i, u in enumerate(self.urllc_users):
            d, dr, _ = u.serve(allocations[i], self.slot)
            total_del += d
            total_drop += dr
        return total_del, total_drop

    def _schedule_mmtc(self, total_rbs: int) -> Tuple[int, int]:
        """Urgency-weighted mMTC scheduler.
        """
        if total_rbs == 0:
            # Still tick pending devices to check for timeouts
            total_del = 0
            total_drop = 0
            for d in self.mmtc_devices:
                de, dr = d.serve(False)
                total_del += de
                total_drop += dr
            return total_del, total_drop

        # Score and sort
        scores: List[Tuple[float, int]] = []
        for i, d in enumerate(self.mmtc_devices):
            if not d.pending:
                scores.append((0.0, i))
                continue
            urgent_bonus = 2.0 if d.urgent else 0.0
            wait_ratio = min(d.wait_time / 50.0, 1.0)
            batt_stress = 1.0 - (d.battery / max(d.battery_budget, 1e-9))
            score = d.qos_priority + urgent_bonus + wait_ratio + batt_stress
            scores.append((score, i))

        scores.sort(key=lambda x: x[0], reverse=True)
        allocated_set = set()
        for score, idx in scores[:total_rbs]:
            if score > 0:
                allocated_set.add(idx)

        total_del = 0
        total_drop = 0
        for i, d in enumerate(self.mmtc_devices):
            de, dr = d.serve(i in allocated_set)
            total_del += de
            total_drop += dr
        return total_del, total_drop

    #  Reward computation 
    def _compute_reward(
        self,
        urllc_del: int,
        urllc_drop: int,
        mmtc_del: int,
        mmtc_drop: int,
        urllc_rbs: int,
        mmtc_rbs: int,
    ) -> float:
        """Multi-objective reward combining reliability, delivery, efficiency, fairness.

        R = w_urllc × (1 − drop_rate_urllc − 0.5) × 2
          + w_mmtc  × (1 − drop_rate_mmtc  − 0.5) × 2
          + w_eff   × mean_slice_utilisation
          + w_fair  × Jain_fairness_index
        """
        cfg = self.cfg

        # URLLC drop rate (this slot)
        urllc_total = urllc_del + urllc_drop
        urllc_drop_rate = urllc_drop / max(urllc_total, 1)
        r_urllc = (1.0 - urllc_drop_rate - 0.5) * 2.0

        # mMTC drop rate (this slot)
        mmtc_total = mmtc_del + mmtc_drop
        mmtc_drop_rate = mmtc_drop / max(mmtc_total, 1)
        r_mmtc = (1.0 - mmtc_drop_rate - 0.5) * 2.0

        # Efficiency: fraction of allocated RBs actually used
        urllc_used = sum(
            len(u.buffer) == 0 and u.total_delivered > 0
            for u in self.urllc_users
        )
        # Approximate utilisation as (delivered traffic exists / allocated > 0)
        urllc_util = urllc_del / max(urllc_rbs, 1)
        mmtc_util = mmtc_del / max(mmtc_rbs, 1)
        mean_util = float(np.clip((urllc_util + mmtc_util) / 2.0, 0.0, 1.0))

        # Jain's fairness index across all user throughputs
        throughputs = []
        for u in self.urllc_users:
            tp = u.total_delivered / max(self.slot + 1, 1)
            throughputs.append(tp)
        for d in self.mmtc_devices:
            tp = d.total_delivered / max(self.slot + 1, 1)
            throughputs.append(tp)
        tp_arr = np.array(throughputs, dtype=np.float64)
        n = len(tp_arr)
        sum_tp = tp_arr.sum()
        sum_sq = (tp_arr ** 2).sum()
        jain = (sum_tp ** 2) / (n * sum_sq) if sum_sq > 1e-12 else 1.0
        jain = float(np.clip(jain, 0.0, 1.0))

        reward = (
            cfg.w_urllc_sla * r_urllc
            + cfg.w_mmtc_delivery * r_mmtc
            + cfg.w_efficiency * mean_util
            + cfg.w_fairness * jain
        )
        return float(reward)

    #  Observation builder
    def _build_obs(self) -> np.ndarray:
        """Assemble the full observation vector."""
        parts: List[np.ndarray] = []

        # URLLC aggregate (4)
        if self.urllc_users:
            mean_queue = float(np.mean([len(u.buffer) for u in self.urllc_users]) / 20.0)
            mean_cqi = float(np.mean([u.cqi for u in self.urllc_users]) / 15.0)
            total_gen = sum(u.total_generated for u in self.urllc_users)
            total_drop = sum(u.total_dropped for u in self.urllc_users)
            agg_drop = total_drop / max(total_gen, 1)
        else:
            mean_queue = 0.0
            mean_cqi = 0.0
            agg_drop = 0.0
        parts.append(
            np.array(
                [mean_queue, mean_cqi, agg_drop, self.current_urllc_frac],
                dtype=np.float32,
            )
        )

        # Per-URLLC user (n_urllc × 6)
        for u in self.urllc_users:
            parts.append(u.get_state())

        # mMTC aggregate (4)
        if self.mmtc_devices:
            pending_ratio = float(
                np.mean([1.0 if d.pending else 0.0 for d in self.mmtc_devices])
            )
            avg_batt = float(
                np.mean([d.battery / max(d.battery_budget, 1e-9) for d in self.mmtc_devices])
            )
            total_gen_m = sum(d.total_generated for d in self.mmtc_devices)
            total_drop_m = sum(d.total_dropped for d in self.mmtc_devices)
            agg_drop_m = total_drop_m / max(total_gen_m, 1)
        else:
            pending_ratio = 0.0
            avg_batt = 1.0
            agg_drop_m = 0.0
        mmtc_frac = 1.0 - self.current_urllc_frac
        parts.append(
            np.array(
                [pending_ratio, avg_batt, agg_drop_m, mmtc_frac],
                dtype=np.float32,
            )
        )

        # Top-10 mMTC by urgency (10 × 6)
        scores_idx = []
        for i, d in enumerate(self.mmtc_devices):
            pend_val = 1.0 if d.pending else 0.0
            wait_norm = min(d.wait_time / 50.0, 1.0)
            scores_idx.append((pend_val + wait_norm, i))
        scores_idx.sort(key=lambda x: x[0], reverse=True)
        top_k = min(10, len(self.mmtc_devices))
        for rank in range(top_k):
            _, idx = scores_idx[rank]
            parts.append(self.mmtc_devices[idx].get_state())
        # Pad if fewer than 10 devices
        for _ in range(10 - top_k):
            parts.append(np.zeros(6, dtype=np.float32))

        # FL predictions (n_total)
        if self.fl_profiler is not None:
            parts.append(self.fl_predictions.astype(np.float32))

        obs = np.concatenate(parts, dtype=np.float32)
        return obs
