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
                                           load_checkpoint_meta,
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
    parser.add_argument("--entropy-coef-obs", type=float, default=None,
                        help="observer entropy bonus (default: same as "
                             "--entropy-coef)")
    parser.add_argument("--msg-len", type=int, default=None,
                        help="message length override (default config)")
    parser.add_argument("--vocab-size", type=int, default=None,
                        help="vocabulary size override (default config)")
    parser.add_argument("--log-csv", default=None,
                        help="also write one CSV row per log line to "
                             "this path")
    parser.add_argument("--shaping-coef", type=float, default=0.0,
                        help="potential-based distance shaping, annealed "
                             "to 0 by end of run (default off)")
    parser.add_argument("--channel", choices=("rl", "gumbel"),
                        default="rl",
                        help="gumbel = Gumbel-softmax straight-through "
                             "message, worker loss trains observer")
    parser.add_argument("--gumbel-tau", type=float, default=1.0)
    parser.add_argument("--message-pathway", action="store_true",
                        help="dedicated message embedding after CNN + "
                             "steps-since-message input")
    parser.add_argument("--no-message", action="store_true",
                        help="zero the worker message input (control)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", default="checkpoints")
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()

    device = ("cuda" if torch.cuda.is_available() else "cpu") \
        if args.device == "auto" else args.device
    print(f"device: {device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))
    resume_meta = load_checkpoint_meta(args.resume) if args.resume else {}
    trainer = Trainer(device=device, n_envs=args.envs,
                      rollout_steps=args.rollout, lr=args.lr, seed=args.seed,
                      entropy_coef=args.entropy_coef, stage=args.stage,
                      spawn_min=args.spawn_min, spawn_max=args.spawn_max,
                      entropy_coef_obs=args.entropy_coef_obs,
                      msg_len=args.msg_len or resume_meta.get("msg_len"),
                      vocab_size=args.vocab_size or resume_meta.get("vocab_size"),
                      shaping_coef=args.shaping_coef,
                      channel=args.channel if args.channel != "rl"
                      else resume_meta.get("channel", "rl"),
                      gumbel_tau=args.gumbel_tau,
                      message_pathway=args.message_pathway
                      or bool(resume_meta.get("message_pathway")),
                      no_message=args.no_message
                      or bool(resume_meta.get("no_message")))
    if args.resume:
        step = load_checkpoint(args.resume, trainer.observer, trainer.worker,
                               trainer.observer_opt, trainer.worker_opt,
                               device=device)
        trainer.global_step = step
        print(f"resumed from {args.resume} at step {step}")

    files = checkpoint_files(args.out)
    meta = {"msg_len": trainer.msg_len, "vocab_size": trainer.vocab_size,
            "spawn_min": args.spawn_min, "spawn_max": args.spawn_max,
            "shaping_coef": args.shaping_coef, "channel": trainer.channel,
            "message_pathway": trainer.message_pathway,
            "no_message": trainer.no_message}
    save_checkpoint(files["start"], trainer.observer, trainer.worker,
                    trainer.observer_opt, trainer.worker_opt,
                    trainer.global_step, meta=meta)
    os.makedirs("runs", exist_ok=True)
    log_path = os.path.join("runs", "log.csv")
    new_log = not os.path.exists(log_path)
    log_file = open(log_path, "a", newline="")
    writer = csv.writer(log_file)
    if new_log:
        writer.writerow(["step", "episodes", "mean_reward", "mean_stock",
                         "mean_walls", "mean_enclosed", "observer_loss",
                         "worker_loss", "observer_entropy", "worker_entropy",
                         "steps_per_sec", "shaping_reward", "listener_kl"])

    extra_writer = None
    extra_file = None
    if args.log_csv:
        os.makedirs(os.path.dirname(os.path.abspath(args.log_csv)),
                    exist_ok=True)
        extra_file = open(args.log_csv, "w", newline="")
        extra_writer = csv.writer(extra_file)
        extra_writer.writerow(["step", "reward", "stock", "walls",
                               "enclosed", "observer_entropy",
                               "worker_entropy", "shaping_reward",
                               "listener_kl"])
    target = trainer.global_step + args.steps
    trainer.total_steps_target = target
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
                  f"{result['worker']['entropy']:.3f}  "
                  f"shaping {mean.get('shaping', 0.0):.2f} "
                  f"(coef {result['shaping_coef']:.3f})  "
                  f"listener-KL {result['listener_kl']:.3f}  "
                  f"{sps:.0f} steps/s",
                  flush=True)
            writer.writerow([trainer.global_step, len(stats), mean["reward"],
                             mean["stock"], mean["walls"], mean["enclosed"],
                             result["observer"]["loss"],
                             result["worker"]["loss"],
                             result["observer"]["entropy"],
                             result["worker"]["entropy"], round(sps),
                             mean.get("shaping", 0.0),
                             result["listener_kl"]])
            log_file.flush()
            if extra_writer is not None:
                extra_writer.writerow(
                    [trainer.global_step, mean["reward"], mean["stock"],
                     mean["walls"], mean["enclosed"],
                     result["observer"]["entropy"],
                     result["worker"]["entropy"],
                     mean.get("shaping", 0.0), result["listener_kl"]])
                extra_file.flush()
        if not mid_saved and trainer.global_step >= start_step + args.steps // 2:
            save_checkpoint(files["mid"], trainer.observer, trainer.worker,
                            trainer.observer_opt, trainer.worker_opt,
                            trainer.global_step, meta=meta)
            mid_saved = True
            print(f"saved {files['mid']}")
    save_checkpoint(files["final"], trainer.observer, trainer.worker,
                    trainer.observer_opt, trainer.worker_opt,
                    trainer.global_step, meta=meta)
    log_file.close()
    if extra_file is not None:
        extra_file.close()
    print(f"done at step {trainer.global_step}; saved {files['final']}")


if __name__ == "__main__":
    main()
