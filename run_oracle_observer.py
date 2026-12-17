"""Oracle-observer ceiling: hand-coded direction token, worker trains.

The observer sends a token encoding the quadrant of the resource relative
to the worker (see villages/training/oracle.py); the worker policy trains
normally with PPO. This measures how well the worker can do when the
message is perfect, so a learned observer can be compared against it.

    python run_oracle_observer.py --steps 500000 --spawn-min 5 --spawn-max 10
"""
import argparse

import torch

import config
from villages.training.ppo import Trainer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=500_000)
    parser.add_argument("--envs", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--entropy-coef", type=float, default=0.02)
    parser.add_argument("--spawn-min", type=int, default=5)
    parser.add_argument("--spawn-max", type=int, default=10)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = ("cuda" if torch.cuda.is_available() else "cpu") \
        if args.device == "auto" else args.device
    print(f"device: {device}; oracle observer, worker training, "
          f"spawn {args.spawn_min}..{args.spawn_max}")
    trainer = Trainer(device=device, n_envs=args.envs, lr=args.lr,
                      seed=args.seed, entropy_coef=args.entropy_coef,
                      stage="full", spawn_min=args.spawn_min,
                      spawn_max=args.spawn_max, oracle_observer=True)
    last = []
    while trainer.global_step < args.steps:
        trainer.train_iteration()
        stats, trainer.episode_stats = trainer.episode_stats, []
        if stats:
            last = stats
            mean = {k: sum(s[k] for s in stats) / len(stats) for k in stats[0]}
            print(f"step {trainer.global_step:>8}  "
                  f"reward {mean['reward']:7.2f}  stock {mean['stock']:5.1f}  "
                  f"walls {mean['walls']:5.1f}  "
                  f"enclosed {mean['enclosed']:5.1f}", flush=True)
    if last:
        final = sum(s["reward"] for s in last) / len(last)
        print(f"final reward: {final:.2f}")
    return final if last else None


if __name__ == "__main__":
    main()
