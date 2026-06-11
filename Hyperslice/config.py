

from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    """Immutable configuration container for the entire HyperSlice project.

    """

    # ── Radio Environment ──────────────────────────────────────────────
    n_resource_blocks: int = 100
    episode_slots: int = 2000
    n_urllc_users: int = 5
    n_mmtc_devices: int = 30
    urllc_latency_budget_slots: int = 1
    mmtc_battery_budget: float = 1000.0

    # ── Federated Learning Demand Profiler ─────────────────────────────
    fl_aggregation_interval: int = 100
    fl_local_epochs: int = 5
    fl_lr: float = 0.01
    fl_history_len: int = 20

    # ── PPO Agent (Stable-Baselines3) ──────────────────────────────────
    ppo_learning_rate: float = 3e-4
    ppo_n_steps: int = 1024
    ppo_batch_size: int = 64
    ppo_n_epochs: int = 10
    ppo_gamma: float = 0.99
    ppo_gae_lambda: float = 0.95
    ppo_ent_coef: float = 0.01
    ppo_total_timesteps: int = 300_000

    # ── Reward Weights ─────────────────────────────────────────────────
    w_urllc_sla: float = 3.0
    w_mmtc_delivery: float = 1.5
    w_efficiency: float = 0.5
    w_fairness: float = 0.3

    # ── Reproducibility ───────────────────────────────────────────────
    seed: int = 42

    @property
    def total_users(self) -> int:
        """Total number of user entities managed by the FL profiler."""
        return self.n_urllc_users + self.n_mmtc_devices
