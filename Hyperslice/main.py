
from __future__ import annotations

import argparse
import os
import sys


def main() -> None:
    """Parse CLI arguments and orchestrate training → evaluation pipeline."""
    parser = argparse.ArgumentParser(
        description="HyperSlice: AI-driven 5G Network Slice Resource Allocation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Quick demo run (20k timesteps)",
    )
    parser.add_argument(
        "--no-fl",
        action="store_true",
        help="Disable FL profiler (ablation mode)",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Skip training; evaluate existing model only",
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=None,
        help="Override total training timesteps",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Path to pre-trained model (for --eval-only)",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="outputs",
        help="Output directory for models and plots",
    )
    args = parser.parse_args()

    from config import Config
    from train import train
    from evaluate import evaluate, plot_training_history

    cfg = Config()
    use_fl = not args.no_fl
    suffix = "fl" if use_fl else "nofl"
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    # Resolve timesteps
    timesteps = args.timesteps
    if args.demo and timesteps is None:
        timesteps = 20_000

    #  Training
    if args.eval_only:
        model_path = args.model
        if model_path is None:
            model_path = os.path.join(out_dir, f"ppo_hyperslice_{suffix}")
        if not os.path.exists(model_path + ".zip") and not os.path.exists(model_path):
            print(f"ERROR: Model not found at {model_path}(.zip)")
            sys.exit(1)
    else:
        model_path = train(
            cfg, use_fl=use_fl, timesteps=timesteps, out_dir=out_dir
        )

    #  Training curve plot 
    history_path = os.path.join(out_dir, f"train_history_{suffix}.pkl")
    if os.path.exists(history_path):
        print("\n  Plotting training history...")
        plot_training_history(history_path, out_dir)

    # Evaluation 
    results = evaluate(
        cfg, model_path=model_path, use_fl=use_fl, out_dir=out_dir
    )

    #  Final summary
    print("\n" + "=" * 60)
    print("  FINAL SUMMARY")
    print("=" * 60)
    print(f"  Mode:           {'FL-augmented' if use_fl else 'No FL (ablation)'}")
    print(f"  Output dir:     {out_dir}/")
    print(f"  Model:          {model_path}.zip")
    print()
    print(f"  {'Agent':<22s} {'URLLC Rel':>10s} {'mMTC Del':>10s} {'Reward':>10s}")
    print(f"  {'─'*22} {'─'*10} {'─'*10} {'─'*10}")
    for r in results:
        print(
            f"  {r['name']:<22s} "
            f"{r['urllc_rel_mean']:>10.4f} "
            f"{r['mmtc_del_mean']:>10.4f} "
            f"{r['reward_mean']:>10.1f}"
        )
    print()
    print("  Generated plots:")
    for fname in [
        "comparison_bar.png",
        "timeseries.png",
        "alloc_distribution.png",
        "training_curve.png",
    ]:
        fpath = os.path.join(out_dir, fname)
        status = "✓" if os.path.exists(fpath) else "✗"
        print(f"    {status} {fpath}")
    print("=" * 60)


if __name__ == "__main__":
    main()
