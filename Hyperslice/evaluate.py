

from __future__ import annotations

import argparse
import os
import pickle
from typing import Any, Callable, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import PPO

from config import Config
from env.slice_env import SliceEnv
from train import make_env


#  Baseline agent factories

def static_agent(fraction: float) -> Callable[[np.ndarray], np.ndarray]:
    """Return an agent function that always allocates a fixed URLLC fraction."""
    action = np.array([fraction], dtype=np.float32)

    def agent(_obs: np.ndarray) -> np.ndarray:
        return action

    agent.__name__ = f"Static {fraction:.0%}"  # type: ignore[attr-defined]
    return agent


def random_agent(seed: int = 123) -> Callable[[np.ndarray], np.ndarray]:
    """Return an agent that picks a uniform-random allocation each slot."""
    rng = np.random.default_rng(seed)

    def agent(_obs: np.ndarray) -> np.ndarray:
        return np.array([rng.uniform(0.0, 1.0)], dtype=np.float32)

    agent.__name__ = "Random"  # type: ignore[attr-defined]
    return agent


# Episode runner 

def run_episode(
    env: SliceEnv,
    agent: Any,
    is_sb3: bool = False,
) -> Dict[str, Any]:
    """Run a single evaluation episode and collect per-slot traces.
    """
    obs, _ = env.reset()
    total_reward = 0.0
    slot_urllc_drops: List[float] = []
    slot_mmtc_drops: List[float] = []
    slot_alloc: List[float] = []
    info: Dict[str, Any] = {}

    done = False
    while not done:
        if is_sb3:
            action, _ = agent.predict(obs, deterministic=True)
        else:
            action = agent(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        done = terminated or truncated

        # Per-slot metrics
        u_total = info["urllc_delivered"] + info["urllc_dropped"]
        slot_urllc_drops.append(
            info["urllc_dropped"] / max(u_total, 1)
        )
        m_total = info["mmtc_delivered"] + info["mmtc_dropped"]
        slot_mmtc_drops.append(
            info["mmtc_dropped"] / max(m_total, 1)
        )
        slot_alloc.append(info["urllc_frac"])

    return {
        "urllc_reliability": info.get("ep_urllc_reliability", 0.0),
        "mmtc_delivery": info.get("ep_mmtc_delivery", 0.0),
        "reward": total_reward,
        "slot_urllc_drops": np.array(slot_urllc_drops, dtype=np.float32),
        "slot_mmtc_drops": np.array(slot_mmtc_drops, dtype=np.float32),
        "slot_alloc": np.array(slot_alloc, dtype=np.float32),
    }


# Multi-episode evaluation

def evaluate_agent(
    cfg: Config,
    agent: Any,
    name: str,
    n_episodes: int = 5,
    use_fl: bool = False,
    is_sb3: bool = False,
) -> Dict[str, Any]:
    """Evaluate an agent over multiple episodes and aggregate results.
    """
    rels, dels, rews = [], [], []
    last_result: Dict[str, Any] = {}

    for ep in range(n_episodes):
        env = make_env(cfg, use_fl=use_fl, seed=cfg.seed + 2000 + ep)
        result = run_episode(env, agent, is_sb3=is_sb3)
        rels.append(result["urllc_reliability"])
        dels.append(result["mmtc_delivery"])
        rews.append(result["reward"])
        last_result = result

    return {
        "name": name,
        "urllc_rel_mean": float(np.mean(rels)),
        "urllc_rel_std": float(np.std(rels)),
        "mmtc_del_mean": float(np.mean(dels)),
        "mmtc_del_std": float(np.std(dels)),
        "reward_mean": float(np.mean(rews)),
        "reward_std": float(np.std(rews)),
        "last_trace": last_result,
    }


# Plotting

def plot_comparison_bar(
    results: List[Dict[str, Any]], out_dir: str
) -> str:
    """Grouped bar chart comparing agents on three metrics.
    """
    names = [r["name"] for r in results]
    metrics = ["urllc_rel_mean", "mmtc_del_mean", "reward_mean"]
    labels = ["URLLC Reliability", "mMTC Delivery", "Mean Reward (÷100)"]
    n_agents = len(names)
    n_metrics = len(metrics)
    x = np.arange(n_agents, dtype=np.float64)
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 5))
    colours = ["#2563eb", "#16a34a", "#f59e0b"]

    for j, (metric, label, colour) in enumerate(zip(metrics, labels, colours)):
        vals = []
        errs = []
        for r in results:
            v = r[metric]
            if metric == "reward_mean":
                v /= 100.0
                errs.append(r["reward_std"] / 100.0)
            else:
                errs.append(r.get(metric.replace("mean", "std"), 0.0))
            vals.append(v)
        ax.bar(
            x + j * width,
            vals,
            width,
            yerr=errs,
            label=label,
            color=colour,
            alpha=0.85,
            capsize=3,
        )

    ax.set_xticks(x + width)
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel("Score")
    ax.set_title("HyperSlice: Agent Comparison")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    path = os.path.join(out_dir, "comparison_bar.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path}")
    return path


def plot_timeseries(
    results: List[Dict[str, Any]], out_dir: str
) -> str:
    """Per-slot traces of drop rates and allocation fraction.
    """
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)

    # Plot up to 3 agents
    colours = ["#2563eb", "#dc2626", "#16a34a", "#f59e0b"]
    for i, r in enumerate(results[:4]):
        trace = r["last_trace"]
        slots = np.arange(len(trace["slot_urllc_drops"]), dtype=np.int32)

        # Smooth with rolling mean for readability
        window = 50
        def smooth(arr: np.ndarray) -> np.ndarray:
            if len(arr) < window:
                return arr
            kernel = np.ones(window, dtype=np.float64) / window
            return np.convolve(arr, kernel, mode="same").astype(np.float32)

        axes[0].plot(
            slots, smooth(trace["slot_urllc_drops"]),
            color=colours[i % len(colours)], alpha=0.8, label=r["name"], linewidth=0.8,
        )
        axes[1].plot(
            slots, smooth(trace["slot_mmtc_drops"]),
            color=colours[i % len(colours)], alpha=0.8, label=r["name"], linewidth=0.8,
        )
        axes[2].plot(
            slots, smooth(trace["slot_alloc"]),
            color=colours[i % len(colours)], alpha=0.8, label=r["name"], linewidth=0.8,
        )

    axes[0].set_ylabel("URLLC Drop Rate")
    axes[0].set_title("Per-Slot Performance Traces (smoothed, window=50)")
    axes[0].legend(fontsize=7, loc="upper right")
    axes[0].grid(alpha=0.3)

    axes[1].set_ylabel("mMTC Drop Rate")
    axes[1].legend(fontsize=7, loc="upper right")
    axes[1].grid(alpha=0.3)

    axes[2].set_ylabel("URLLC Alloc Fraction")
    axes[2].set_xlabel("Slot (TTI)")
    axes[2].legend(fontsize=7, loc="upper right")
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    path = os.path.join(out_dir, "timeseries.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path}")
    return path


def plot_alloc_distribution(
    results: List[Dict[str, Any]], out_dir: str
) -> str:
    """Histogram of URLLC allocation fractions for intelligent agents.
    """
    fig, ax = plt.subplots(figsize=(8, 4))
    colours = ["#2563eb", "#dc2626", "#16a34a", "#f59e0b"]

    for i, r in enumerate(results):
        trace = r["last_trace"]
        allocs = trace["slot_alloc"]
        ax.hist(
            allocs, bins=40, alpha=0.5, label=r["name"],
            color=colours[i % len(colours)], density=True,
        )

    ax.set_xlabel("URLLC Allocation Fraction")
    ax.set_ylabel("Density")
    ax.set_title("Distribution of URLLC Resource Allocation")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()

    path = os.path.join(out_dir, "alloc_distribution.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path}")
    return path


def plot_training_history(history_path: str, out_dir: str) -> str:
    """Plot training curves from a pickled history dict.
    """
    with open(history_path, "rb") as f:
        history = pickle.load(f)

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

    ts = history["timesteps"]
    axes[0].plot(ts, history["urllc_reliability"], "b-", linewidth=1)
    axes[0].set_ylabel("URLLC Reliability")
    axes[0].set_title("Training Progress")
    axes[0].axhline(y=0.99999, color="r", linestyle="--", alpha=0.5, label="SLA target")
    axes[0].legend(fontsize=7)
    axes[0].grid(alpha=0.3)

    axes[1].plot(ts, history["mmtc_delivery"], "g-", linewidth=1)
    axes[1].set_ylabel("mMTC Delivery Rate")
    axes[1].grid(alpha=0.3)

    axes[2].plot(ts, history["reward"], "orange", linewidth=1)
    axes[2].set_ylabel("Episode Reward")
    axes[2].set_xlabel("Timesteps")
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    path = os.path.join(out_dir, "training_curve.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path}")
    return path


# Main evaluation routine

def evaluate(
    cfg: Config,
    model_path: str,
    use_fl: bool = True,
    out_dir: str = "outputs",
    n_episodes: int = 5,
) -> List[Dict[str, Any]]:
    """Full evaluation pipeline: load model, run baselines, generate plots.
    """
    os.makedirs(out_dir, exist_ok=True)

    # Load trained model
    zip_path = model_path if model_path.endswith(".zip") else model_path + ".zip"
    print(f"\n  Loading model from {zip_path}")
    model = PPO.load(zip_path)
    agent_name = "HyperSlice+FL" if use_fl else "HyperSlice (no FL)"

    print(f"\n{'='*60}")
    print(f"  Evaluation — {n_episodes} episodes per agent")
    print(f"{'='*60}\n")

    all_results = []

    # Trained PPO agent
    print(f"  Evaluating: {agent_name}")
    r = evaluate_agent(
        cfg, model, agent_name, n_episodes=n_episodes, use_fl=use_fl, is_sb3=True
    )
    all_results.append(r)

    # Baselines (no FL)
    baselines = [
        ("Static 50%", static_agent(0.50)),
        ("Static 70%", static_agent(0.70)),
        ("Random", random_agent(seed=cfg.seed + 5000)),
    ]
    for name, agent in baselines:
        print(f"  Evaluating: {name}")
        r = evaluate_agent(
            cfg, agent, name, n_episodes=n_episodes, use_fl=False, is_sb3=False
        )
        all_results.append(r)

    # Generate plots
    print()
    plot_comparison_bar(all_results, out_dir)
    plot_timeseries(all_results, out_dir)
    plot_alloc_distribution(all_results, out_dir)

    # Print summary table
    print(f"\n{'='*70}")
    print(f"  {'Agent':<22s} {'URLLC Rel':>12s} {'mMTC Del':>12s} {'Reward':>12s}")
    print(f"  {'-'*22} {'-'*12} {'-'*12} {'-'*12}")
    for r in all_results:
        print(
            f"  {r['name']:<22s} "
            f"{r['urllc_rel_mean']:>10.4f}±{r['urllc_rel_std']:.3f}"
            f"{r['mmtc_del_mean']:>10.4f}±{r['mmtc_del_std']:.3f}"
            f"{r['reward_mean']:>10.1f}±{r['reward_std']:.1f}"
        )
    print(f"{'='*70}\n")

    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HyperSlice Evaluation")
    parser.add_argument(
        "--model",
        type=str,
        default="outputs/ppo_hyperslice_fl",
        help="Path to saved PPO model",
    )
    parser.add_argument(
        "--no-fl", action="store_true", help="Model was trained without FL"
    )
    parser.add_argument(
        "--out-dir", type=str, default="outputs", help="Output directory"
    )
    parser.add_argument(
        "--episodes", type=int, default=5, help="Episodes per agent"
    )
    args = parser.parse_args()

    cfg = Config()
    evaluate(
        cfg,
        model_path=args.model,
        use_fl=not args.no_fl,
        out_dir=args.out_dir,
        n_episodes=args.episodes,
    )
