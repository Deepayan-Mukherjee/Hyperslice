

from __future__ import annotations

import argparse
import os
import pickle
from typing import Any, Dict, List, Optional

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from config import Config
from env.slice_env import SliceEnv
from fl.profiler import FLProfiler


class EvalCallback(BaseCallback):
    """Custom callback that runs deterministic evaluation episodes.
    """

    def __init__(
        self,
        eval_env_fn: Any,
        eval_freq: int = 10,
        verbose: int = 1,
    ) -> None:
        super().__init__(verbose)
        self.eval_env_fn = eval_env_fn
        self.eval_freq = eval_freq
        self.rollout_count = 0
        self.history: Dict[str, List[float]] = {
            "timesteps": [],
            "urllc_reliability": [],
            "mmtc_delivery": [],
            "reward": [],
        }

    def _on_rollout_end(self) -> None:
        """Called after each rollout collection."""
        self.rollout_count += 1
        if self.rollout_count % self.eval_freq != 0:
            return

        env = self.eval_env_fn()
        obs, _ = env.reset()
        total_reward = 0.0
        done = False
        info: Dict[str, Any] = {}
        while not done:
            action, _ = self.model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            done = terminated or truncated

        urllc_rel = info.get("ep_urllc_reliability", 0.0)
        mmtc_del = info.get("ep_mmtc_delivery", 0.0)
        fl_rounds = info.get("fl_rounds", 0)
        ts = self.num_timesteps

        self.history["timesteps"].append(float(ts))
        self.history["urllc_reliability"].append(float(urllc_rel))
        self.history["mmtc_delivery"].append(float(mmtc_del))
        self.history["reward"].append(float(total_reward))

        if self.verbose:
            print(
                f"  [Eval @ {ts:>7d} steps]  "
                f"URLLC rel={urllc_rel:.4f}  "
                f"mMTC del={mmtc_del:.4f}  "
                f"reward={total_reward:>8.1f}  "
                f"FL rounds={fl_rounds}"
            )

    def _on_step(self) -> bool:
        """Required by BaseCallback; always returns True to continue."""
        return True


def make_env(
    cfg: Config, use_fl: bool, seed: int | None = None
) -> SliceEnv:
    """Factory function to create a SliceEnv with optional FL profiler.
    """
    profiler = None
    if use_fl:
        device = "cpu"
        try:
            import torch

            if torch.cuda.is_available():
                device = "cuda"
        except ImportError:
            pass
        profiler = FLProfiler(n_users=cfg.total_users, cfg=cfg, device=device)
    return SliceEnv(cfg=cfg, fl_profiler=profiler, seed=seed)


def train(
    cfg: Config,
    use_fl: bool = True,
    timesteps: int | None = None,
    out_dir: str = "outputs",
) -> str:
    """Run PPO training and save the model + history.
    """
    total_ts = timesteps if timesteps is not None else cfg.ppo_total_timesteps
    os.makedirs(out_dir, exist_ok=True)

    suffix = "fl" if use_fl else "nofl"
    model_path = os.path.join(out_dir, f"ppo_hyperslice_{suffix}")
    history_path = os.path.join(out_dir, f"train_history_{suffix}.pkl")

    print(f"\n{'='*60}")
    print(f"  HyperSlice PPO Training — {'FL enabled' if use_fl else 'NO FL (ablation)'}")
    print(f"  Timesteps: {total_ts:,}")
    print(f"{'='*60}\n")

    # Training env (wrapped in Monitor + DummyVecEnv)
    def env_factory():
        e = make_env(cfg, use_fl=use_fl, seed=cfg.seed)
        return Monitor(e)

    vec_env = DummyVecEnv([env_factory])

    # Eval env factory (fresh seed)
    def eval_env_factory():
        return make_env(cfg, use_fl=use_fl, seed=cfg.seed + 1000)

    callback = EvalCallback(eval_env_fn=eval_env_factory, eval_freq=10, verbose=1)

    model = PPO(
        "MlpPolicy",
        vec_env,
        learning_rate=cfg.ppo_learning_rate,
        n_steps=cfg.ppo_n_steps,
        batch_size=cfg.ppo_batch_size,
        n_epochs=cfg.ppo_n_epochs,
        gamma=cfg.ppo_gamma,
        gae_lambda=cfg.ppo_gae_lambda,
        ent_coef=cfg.ppo_ent_coef,
        policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
        verbose=0,
        seed=cfg.seed,
    )

    model.learn(total_timesteps=total_ts, callback=callback)
    model.save(model_path)
    print(f"\n  Model saved to {model_path}.zip")

    with open(history_path, "wb") as f:
        pickle.dump(callback.history, f)
    print(f"  History saved to {history_path}")

    vec_env.close()
    return model_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HyperSlice PPO Training")
    parser.add_argument(
        "--no-fl", action="store_true", help="Disable FL profiler (ablation)"
    )
    parser.add_argument(
        "--timesteps", type=int, default=None, help="Override total timesteps"
    )
    parser.add_argument(
        "--out-dir", type=str, default="outputs", help="Output directory"
    )
    args = parser.parse_args()

    cfg = Config()
    train(cfg, use_fl=not args.no_fl, timesteps=args.timesteps, out_dir=args.out_dir)
