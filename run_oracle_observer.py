"""Oracle-observer ceiling: DESIGNED protocol, not emergent language.

Without --codebook-seed: hand-coded quadrant token (legacy ceiling).
With --codebook-seed N: scripted observer sends a direction token
(8 compass + here, distance bucket in second token at vocab 8) under a
random token-to-direction permutation fixed by the seed; the worker is
never told the mapping and must learn it. Message interval is 1 step
in codebook mode, so the worker sees a fresh direction token every
step. All outputs are labelled DESIGNED PROTOCOL.

    python run_oracle_observer.py --codebook-seed 0 --message-pathway \
        --resume checkpoints/gstart/final.pt --steps 2000000 \
        --out checkpoints/oracle0 --log-csv runs/oracle0.csv
"""
import argparse
import csv
import os

import torch

import config
from villages.training.checkpoints import (checkpoint_files,
                                           load_checkpoint,
                                           load_checkpoint_meta,
                                           save_checkpoint)
from villages.training.ppo import Trainer

LABEL = "DESIGNED PROTOCOL (scripted oracle observer, not emergent)"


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
    parser.add_argument("--codebook-seed", type=int, default=None,
                        help="designed-protocol direction codebook seed")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--out", default=None,
                        help="checkpoint dir (start/mid/final)")
    parser.add_argument("--log-csv", default=None)
    parser.add_argument("--shaping-coef", type=float, default=0.0)
    parser.add_argument("--message-pathway", action="store_true")
    parser.add_argument("--msg-len", type=int, default=None)
    parser.add_argument("--vocab-size", type=int, default=None)
    args = parser.parse_args()

    device = ("cuda" if torch.cuda.is_available() else "cpu") \
        if args.device == "auto" else args.device
    print(f"{LABEL}\ndevice: {device}; codebook-seed={args.codebook_seed} "
          f"spawn {args.spawn_min}..{args.spawn_max} "
          f"message interval: "
          f"{1 if args.codebook_seed is not None else config.MESSAGE_INTERVAL}")
    resume_meta = load_checkpoint_meta(args.resume) if args.resume else {}
    trainer = Trainer(
        device=device, n_envs=args.envs, lr=args.lr, seed=args.seed,
        entropy_coef=args.entropy_coef, stage="full",
        spawn_min=args.spawn_min, spawn_max=args.spawn_max,
        oracle_observer=True, oracle_codebook_seed=args.codebook_seed,
        shaping_coef=args.shaping_coef,
        message_pathway=args.message_pathway
        or bool(resume_meta.get("message_pathway")),
        msg_len=args.msg_len or resume_meta.get("msg_len"),
        vocab_size=args.vocab_size or resume_meta.get("vocab_size"))
    if args.resume:
        trainer.global_step = load_checkpoint(
            args.resume, trainer.observer, trainer.worker,
            trainer.observer_opt, trainer.worker_opt, device=device)
        print(f"resumed from {args.resume} at step {trainer.global_step}")
    target = trainer.global_step + args.steps
    trainer.total_steps_target = target
    meta = {"msg_len": trainer.msg_len, "vocab_size": trainer.vocab_size,
            "spawn_min": args.spawn_min, "spawn_max": args.spawn_max,
            "shaping_coef": args.shaping_coef, "channel": "oracle",
            "message_pathway": trainer.message_pathway,
            "no_message": False,
            "oracle_codebook_seed": args.codebook_seed,
            "message_interval": 1 if args.codebook_seed is not None
            else config.MESSAGE_INTERVAL,
            "designed_protocol": True}
    files = checkpoint_files(args.out) if args.out else None
    if files:
        save_checkpoint(files["start"], trainer.observer, trainer.worker,
                        trainer.observer_opt, trainer.worker_opt,
                        trainer.global_step, meta=meta)
    writer = log_file = None
    if args.log_csv:
        os.makedirs(os.path.dirname(os.path.abspath(args.log_csv)),
                    exist_ok=True)
        log_file = open(args.log_csv, "w", newline="")
        writer = csv.writer(log_file)
        writer.writerow(["step", "reward", "stock", "walls", "enclosed",
                         "shaping_reward", "listener_kl"])
    mid_saved = False
    start_step = trainer.global_step
    last = []
    while trainer.global_step < target:
        result = trainer.train_iteration()
        stats, trainer.episode_stats = trainer.episode_stats, []
        if stats:
            last = stats
            mean = {k: sum(s[k] for s in stats) / len(stats)
                    for k in stats[0]}
            print(f"[{LABEL}] step {trainer.global_step:>8}  "
                  f"reward {mean['reward']:7.2f}  stock {mean['stock']:5.1f}"
                  f"  walls {mean['walls']:5.1f}  "
                  f"enclosed {mean['enclosed']:5.1f}  "
                  f"listener-KL {result['listener_kl']:.3f}", flush=True)
            if writer:
                writer.writerow([trainer.global_step, mean["reward"],
                                 mean["stock"], mean["walls"],
                                 mean["enclosed"],
                                 mean.get("shaping", 0.0),
                                 result["listener_kl"]])
                log_file.flush()
        if files and not mid_saved and \
                trainer.global_step >= start_step + args.steps // 2:
            save_checkpoint(files["mid"], trainer.observer, trainer.worker,
                            trainer.observer_opt, trainer.worker_opt,
                            trainer.global_step, meta=meta)
            mid_saved = True
    if files:
        save_checkpoint(files["final"], trainer.observer, trainer.worker,
                        trainer.observer_opt, trainer.worker_opt,
                        trainer.global_step, meta=meta)
        print(f"saved {files['final']}")
    if log_file:
        log_file.close()
    if last:
        final = sum(s["reward"] for s in last) / len(last)
        print(f"final reward: {final:.2f}  [{LABEL}]")
        return final
    return None


if __name__ == "__main__":
    main()
