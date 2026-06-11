
from __future__ import annotations

from collections import deque
from typing import Tuple

import numpy as np


class URLLCUser:
    """Single URLLC user equipment with per-user traffic personality.
    """

    def __init__(
        self,
        uid: int,
        rng: np.random.Generator,
        latency_budget: int = 1,
        history_len: int = 20,
    ) -> None:
        self.uid = uid
        self.rng = rng
        self.latency_budget = latency_budget

        # ── Per-user traffic personality (set once at init) ────────────
        self.mean_arrival_rate: float = float(rng.uniform(0.15, 0.55))
        self.mean_pkt_size_rb: int = int(rng.integers(1, 5))  # 1-4 RBs
        self.qos_priority: float = float(rng.uniform(0.5, 1.0))

        # ── State variables ────────────────────────────────────────────
        self.buffer: deque = deque()  # each entry: (arrival_slot, size_rb)
        self.cqi: int = int(rng.integers(5, 12))  # initial CQI
        self.total_delivered: int = 0
        self.total_dropped: int = 0
        self.total_generated: int = 0
        self.cumulative_delay: float = 0.0
        self.cumulative_served: int = 0

        # ── FL demand history ──────────────────────────────────────────
        self.demand_history: deque = deque(
            np.zeros(history_len, dtype=np.float32).tolist(), maxlen=history_len
        )

    # ── Traffic generation (called once per TTI before serve) ──────────
    def generate_traffic(self, slot: int) -> None:
        """Generate Poisson-distributed packet arrivals for this TTI."""
        n_arrivals = int(self.rng.poisson(self.mean_arrival_rate))
        for _ in range(n_arrivals):
            self.buffer.append((slot, self.mean_pkt_size_rb))
        self.total_generated += n_arrivals
        self.demand_history.append(float(n_arrivals))

    # ── Channel evolution ──────────────────────────────────────────────
    def update_channel(self) -> None:
        """Markov random-walk CQI: ±1 per TTI, clipped to [1, 15]."""
        step = int(self.rng.choice([-1, 0, 1]))
        self.cqi = int(np.clip(self.cqi + step, 1, 15))

    # ── Serving ────────────────────────────────────────────────────────
    def serve(self, rbs: int, slot: int) -> Tuple[int, int, float]:
        """Serve packets from buffer within the RB budget.
        """
        # Step 1 — drop expired packets
        dropped = 0
        surviving: deque = deque()
        for arrival_slot, size_rb in self.buffer:
            age = slot - arrival_slot
            if age > self.latency_budget:
                dropped += 1
            else:
                surviving.append((arrival_slot, size_rb))
        self.buffer = surviving
        self.total_dropped += dropped

        # Step 2 — serve head-of-line
        delivered = 0
        remaining_rbs = rbs
        total_delay = 0.0
        still_queued: deque = deque()
        for arrival_slot, size_rb in self.buffer:
            if size_rb <= remaining_rbs:
                remaining_rbs -= size_rb
                delivered += 1
                total_delay += float(slot - arrival_slot)
            else:
                still_queued.append((arrival_slot, size_rb))
        # packets we didn't reach also stay
        self.buffer = still_queued
        self.total_delivered += delivered
        self.cumulative_delay += total_delay
        self.cumulative_served += delivered
        mean_delay = total_delay / delivered if delivered > 0 else 0.0
        return delivered, dropped, mean_delay

    # ── Observation vector ─────────────────────────────────────────────
    def get_state(self) -> np.ndarray:
        """Return a 6-element float32 observation vector.

        Elements:
            0 : normalised queue length  (queue_len / 20, clipped)
            1 : normalised CQI           (cqi / 15)
            2 : QoS priority             (already in [0.5, 1.0])
            3 : demand intensity          (mean_arrival_rate / 0.55)
            4 : running drop rate         (dropped / generated)
            5 : normalised mean delay     (cum_delay / cum_served, /latency_budget)
        """
        queue_len = len(self.buffer)
        norm_queue = float(np.clip(queue_len / 20.0, 0.0, 1.0))
        norm_cqi = self.cqi / 15.0
        norm_demand = self.mean_arrival_rate / 0.55
        drop_rate = (
            self.total_dropped / max(self.total_generated, 1)
        )
        avg_delay = (
            (self.cumulative_delay / max(self.cumulative_served, 1))
            / max(self.latency_budget, 1)
        )
        norm_delay = float(np.clip(avg_delay, 0.0, 1.0))
        return np.array(
            [norm_queue, norm_cqi, self.qos_priority, norm_demand, drop_rate, norm_delay],
            dtype=np.float32,
        )

    def reset(self, rng: np.random.Generator | None = None) -> None:
        """Reset runtime state for a new episode (personality is kept)."""
        if rng is not None:
            self.rng = rng
        self.buffer.clear()
        self.cqi = int(self.rng.integers(5, 12))
        self.total_delivered = 0
        self.total_dropped = 0
        self.total_generated = 0
        self.cumulative_delay = 0.0
        self.cumulative_served = 0
        self.demand_history.clear()
        for _ in range(self.demand_history.maxlen):  # type: ignore[arg-type]
            self.demand_history.append(0.0)


class mMTCDevice:
    """Single mMTC IoT device with battery model and urgency-based serving.
    """

    def __init__(
        self,
        uid: int,
        rng: np.random.Generator,
        battery_budget: float = 1000.0,
        history_len: int = 20,
    ) -> None:
        self.uid = uid
        self.rng = rng

        # ── Per-device personality ─────────────────────────────────────
        self.report_period: int = int(rng.integers(5, 41))  # 5-40 slots
        self.energy_per_tx: float = float(rng.uniform(0.5, 2.5))
        self.emergency_prob: float = float(rng.uniform(0.001, 0.01))
        self.qos_priority: float = float(rng.uniform(0.3, 0.8))

        # ── Runtime state ──────────────────────────────────────────────
        self.battery: float = battery_budget
        self.battery_budget: float = battery_budget
        self.pending: bool = False
        self.urgent: bool = False
        self.wait_time: int = 0
        self.total_delivered: int = 0
        self.total_dropped: int = 0
        self.total_generated: int = 0
        self.cqi: int = int(rng.integers(3, 10))
        self.slots_since_last_report: int = 0

        # ── FL demand history ──────────────────────────────────────────
        self.demand_history: deque = deque(
            np.zeros(history_len, dtype=np.float32).tolist(), maxlen=history_len
        )

    # ── Traffic generation ─────────────────────────────────────────────
    def generate_traffic(self, slot: int) -> None:
        """Generate periodic reports and sporadic emergency alerts."""
        if self.battery <= 0:
            self.demand_history.append(0.0)
            return

        generated = 0
        self.slots_since_last_report += 1

        # Periodic report
        if self.slots_since_last_report >= self.report_period:
            self.pending = True
            self.slots_since_last_report = 0
            generated += 1

        # Sporadic emergency
        if self.rng.random() < self.emergency_prob:
            self.pending = True
            self.urgent = True
            generated += 1

        if self.pending:
            self.wait_time += 1
        self.total_generated += generated
        self.demand_history.append(float(generated))

    #  Channel evolution 
    def update_channel(self) -> None:
        """Markov random-walk CQI: ±1 per TTI, clipped to [1, 15]."""
        step = int(self.rng.choice([-1, 0, 1]))
        self.cqi = int(np.clip(self.cqi + step, 1, 15))

    #  Serving 
    def serve(self, allocated: bool) -> Tuple[int, int]:
        
        if not self.pending:
            return 0, 0

        if not allocated:
            # Packet remains pending; drop if waited too long (50 slots)
            if self.wait_time > 50:
                self.pending = False
                self.urgent = False
                self.wait_time = 0
                self.total_dropped += 1
                return 0, 1
            return 0, 0

        # Attempt transmission — costs energy
        cost = self.energy_per_tx * (1.5 if self.urgent else 1.0)
        self.battery -= cost
        if self.battery <= 0:
            self.battery = 0.0
            self.pending = False
            self.urgent = False
            self.wait_time = 0
            self.total_dropped += 1
            return 0, 1

        self.total_delivered += 1
        self.pending = False
        self.urgent = False
        self.wait_time = 0
        return 1, 0

    #  Observation vector 
    def get_state(self) -> np.ndarray:
        """Return a 6-element float32 observation vector.

        Elements:
            0  pending flag             (0 or 1)
            1 normalised battery level (battery / budget)
            2  normalised CQI           (cqi / 15)
            3 QoS priority             (in [0.3, 0.8])
            4normalised wait time     (wait / 50, clipped)
            5  running drop rate        (dropped / generated)
        """
        pending_f = 1.0 if self.pending else 0.0
        norm_batt = self.battery / max(self.battery_budget, 1e-9)
        norm_cqi = self.cqi / 15.0
        norm_wait = float(np.clip(self.wait_time / 50.0, 0.0, 1.0))
        drop_rate = self.total_dropped / max(self.total_generated, 1)
        return np.array(
            [pending_f, norm_batt, norm_cqi, self.qos_priority, norm_wait, drop_rate],
            dtype=np.float32,
        )

    def reset(self, rng: np.random.Generator | None = None) -> None:
        """Reset runtime state for a new episode (personality is kept)."""
        if rng is not None:
            self.rng = rng
        self.battery = self.battery_budget
        self.pending = False
        self.urgent = False
        self.wait_time = 0
        self.total_delivered = 0
        self.total_dropped = 0
        self.total_generated = 0
        self.cqi = int(self.rng.integers(3, 10))
        self.slots_since_last_report = 0
        self.demand_history.clear()
        for _ in range(self.demand_history.maxlen):  # type: ignore[arg-type]
            self.demand_history.append(0.0)
