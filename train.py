"""Train the observer/worker pair with PPO.

    python train.py                          full run, GPU if available
    python train.py --stage harvest          fixed layout first (curriculum)
    python train.py --steps 200000           shorter run
    python train.py --resume checkpoints/final.pt

Checkpoints (start/mid/final) go to checkpoints/, metrics to runs/log.csv.
"""
import argparse
import csv
import os
import time

import torch

import config
from villages.training.checkpoints import (checkpoint_files, load_checkpoint,
                                           save_checkpoint)
from villages.training.ppo import Trainer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=2_000_000,
                        help="environment steps (all envs combined)")
    parser.add_argument("--envs", type=int, default=16)
    parser.add_argument("--rollout", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--stage", choices=("start", "harvest", "full"),
                        default="full",
                        help="start = spawn near resource, harvest reward "
                             "only; harvest = fixed layout; full = "
                             "randomised layout every episode")
    parser.add_argument("--entropy-coef", type=float, default=0.01,
                        help="PPO entropy bonus coefficient")
    parser.add_argument("--spawn-min", type=int, default=None,
                        help="worker spawns at least this many tiles "
                             "(Chebyshev) from its own resource")
    parser.add_argument("--spawn-max", type=int, default=None,
                        help="worker spawns at most this many tiles "
                             "(Chebyshev) from its own resource")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", default="checkpoints")
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()

    device = ("cuda" if torch.cuda.is_available() else "cpu") \
        if args.device == "auto" else args.device
    print(f"device: {device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))
    trainer = Trainer(device=device, n_envs=args.envs,
                      rollout_steps=args.rollout, lr=args.lr, seed=args.seed,
                      entropy_coef=args.entropy_coef, stage=args.stage,
                      spawn_min=args.spawn_min, spawn_max=args.spawn_max)
    if args.resume:
        step = load_checkpoint(args.resume, trainer.observer, trainer.worker,
                               trainer.observer_opt, trainer.worker_opt,
                               device=device)
        trainer.global_step = step
        print(f"resumed from {args.resume} at step {step}")

    files = checkpoint_files(args.out)
    save_checkpoint(files["start"], trainer.observer, trainer.worker,
                    trainer.observer_opt, trainer.worker_opt,
                    trainer.global_step)
    os.makedirs("runs", exist_ok=True)
    log_path = os.path.join("runs", "log.csv")
    new_log = not os.path.exists(log_path)
    log_file = open(log_path, "a", newline="")
    writer = csv.writer(log_file)
    if new_log:
        writer.writerow(["step", "episodes", "mean_reward", "mean_stock",
                         "mean_walls", "mean_enclosed", "observer_loss",
                         "worker_loss", "observer_entropy", "worker_entropy",
                         "steps_per_sec"])

    target = trainer.global_step + args.steps
    mid_saved = False
    start_time = time.time()
    start_step = trainer.global_step
    while trainer.global_step < target:
        result = trainer.train_iteration()
        stats = trainer.episode_stats
        trainer.episode_stats = []
        elapsed = time.time() - start_time
        sps = (trainer.global_step - start_step) / max(elapsed, 1e-9)
        if stats:
            mean = {k: sum(s[k] for s in stats) / len(stats)
                    for k in stats[0]}
            print(f"step {trainer.global_step:>8}  "
                  f"reward {mean['reward']:7.2f}  stock {mean['stock']:5.1f}  "
                  f"walls {mean['walls']:5.1f}  enclosed {mean['enclosed']:5.1f}  "
                  f"loss o/w {result['observer']['loss']:.3f}/"
                  f"{result['worker']['loss']:.3f}  "
                  f"entropy o/w {result['observer']['entropy']:.3f}/"
                  f"{result['worker']['entropy']:.3f}  {sps:.0f} steps/s",
                  flush=True)
            writer.writerow([trainer.global_step, len(stats), mean["reward"],
                             mean["stock"], mean["walls"], mean["enclosed"],
                             result["observer"]["loss"],
                             result["worker"]["loss"],
                             result["observer"]["entropy"],
                             result["worker"]["entropy"], round(sps)])
            log_file.flush()
        if not mid_saved and trainer.global_step >= start_step + args.steps // 2:
            save_checkpoint(files["mid"], trainer.observer, trainer.worker,
                            trainer.observer_opt, trainer.worker_opt,
                            trainer.global_step)
            mid_saved = True
            print(f"saved {files['mid']}")
    save_checkpoint(files["final"], trainer.observer, trainer.worker,
                    trainer.observer_opt, trainer.worker_opt,
                    trainer.global_step)
    log_file.close()
    print(f"done at step {trainer.global_step}; saved {files['final']}")


if __name__ == "__main__":
    main()
