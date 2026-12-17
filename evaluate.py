"""Evaluate a trained checkpoint (no training happens here).

Runs greedy episodes and reports reward / stock / walls / enclosed per
village, the token-meaning table from the message log, and optionally the
scrambled-message ablation: if reward collapses when the worker receives
random messages, the code the observer invented is carrying information.

  python evaluate.py --checkpoint checkpoints/full/final.pt
  python evaluate.py --checkpoint checkpoints/full/final.pt --ablation --render
"""
import argparse

import numpy as np
import torch

import config
from villages.env.environment import VillagesEnv
from villages.env.grid import zone_of
from villages.training.analysis import message_purity, token_meaning_table
from villages.training.checkpoints import load_checkpoint
from villages.training.networks import ObserverPolicy, WorkerPolicy


def run_episodes(observer, worker, episodes, seed, training_layout=True,
                 scramble=False, render=False, spawn_min=None,
                 spawn_max=None):
    rng = np.random.default_rng(seed)
    totals = {v: {"reward": 0.0, "stock": 0, "walls": 0, "enclosed": 0}
              for v in range(config.N_VILLAGES)}
    log = []
    view = None
    if render:
        from villages.render.pygame_view import PygameView
        view = PygameView()
    for ep in range(episodes):
        env = VillagesEnv(training=training_layout,
                          spawn_min=spawn_min, spawn_max=spawn_max)
        obs = env.reset(seed=seed + ep)
        for step in range(config.MAX_STEPS):
            actions = {}
            with torch.no_grad():
                for v in range(config.N_VILLAGES):
                    o = obs[f"v{v}_observer"]
                    logits, _ = observer({
                        "map": torch.as_tensor(o["map"]).unsqueeze(0),
                        "last_message": torch.as_tensor(
                            o["last_message"]).unsqueeze(0),
                        "step": torch.as_tensor(o["step"]).unsqueeze(0)})
                    if step % config.MESSAGE_INTERVAL == 0:
                        message = logits.argmax(dim=-1)[0].numpy()
                        actions[f"v{v}_observer"] = message
                        sx, sy = env.resources.position_of(v)
                        log.append((tuple(int(t) for t in message),
                                    config.TASKS[0], zone_of(sx, sy)))
                    w = obs[f"v{v}_worker"]
                    message = (rng.integers(0, config.VOCAB_SIZE,
                                            size=config.MSG_LEN)
                               if scramble else w["message"])
                    wlogits, _ = worker({
                        "patch": torch.as_tensor(w["patch"]).unsqueeze(0),
                        "message": torch.as_tensor(
                            np.asarray(message, dtype=np.int64)).unsqueeze(0),
                        "position": torch.as_tensor(
                            w["position"]).unsqueeze(0),
                        "village_stock": torch.as_tensor(
                            w["village_stock"]).unsqueeze(0)})
                    actions[f"v{v}_worker"] = int(wlogits.argmax(dim=-1))
            obs, rewards, done, info = env.step(actions)
            for v in range(config.N_VILLAGES):
                totals[v]["reward"] += rewards[f"v{v}_worker"]
            if view is not None:
                view.draw(env)
        for v in range(config.N_VILLAGES):
            totals[v]["stock"] += info["village_stock"][v]
            totals[v]["walls"] += info["wall_count"][v]
            totals[v]["enclosed"] += info["enclosed_count"][v]
    for v in totals:
        for key in totals[v]:
            totals[v][key] /= episodes
    return totals, log


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--ablation", action="store_true",
                        help="also run with scrambled messages")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--spawn-min", type=int, default=None,
                        help="worker spawns at least this many tiles "
                             "(Chebyshev) from its own resource")
    parser.add_argument("--spawn-max", type=int, default=None,
                        help="worker spawns at most this many tiles "
                             "(Chebyshev) from its own resource")
    args = parser.parse_args()

    observer, worker = ObserverPolicy(), WorkerPolicy()
    step = load_checkpoint(args.checkpoint, observer, worker)
    observer.eval()
    worker.eval()
    print(f"checkpoint {args.checkpoint} (trained {step:,} steps), "
          f"{args.episodes} greedy episodes, randomised layout")

    totals, log = run_episodes(observer, worker, args.episodes, args.seed,
                               render=args.render,
                               spawn_min=args.spawn_min,
                               spawn_max=args.spawn_max)
    for v in range(config.N_VILLAGES):
        t = totals[v]
        print(f"village {v}: reward {t['reward']:.2f}  stock {t['stock']:.1f}"
              f"  walls {t['walls']:.1f}  enclosed {t['enclosed']:.1f}")
    print("\ntoken meaning (message -> most common resource zone, purity):")
    table = token_meaning_table(log)
    purity = message_purity(table)
    for message, counts in sorted(table.items()):
        (task, zone), n = counts.most_common(1)[0]
        print(f"  {message}: {task} zone {zone}  "
              f"purity {purity[message]:.2f}  n={sum(counts.values())}")
    if purity:
        print(f"mean message purity: {sum(purity.values()) / len(purity):.2f}")

    if args.ablation:
        scrambled, _ = run_episodes(observer, worker, args.episodes,
                                    args.seed, scramble=True,
                                    spawn_min=args.spawn_min,
                                    spawn_max=args.spawn_max)
        for v in range(config.N_VILLAGES):
            print(f"ablation village {v}: reward "
                  f"{totals[v]['reward']:.2f} -> {scrambled[v]['reward']:.2f} "
                  f"with scrambled messages")


if __name__ == "__main__":
    main()
