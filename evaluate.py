"""Evaluate a trained checkpoint (no training happens here).

Reports greedy and sampled modes side by side, the token-meaning table
sorted by usage with usage-weighted purity, and optionally the
scrambled-message ablation (uniform random messages, at least 50
episodes, both modes) with the ablation gap as a single number: if reward
collapses when the worker receives random messages, the code the observer
invented is carrying information.

msg_len / vocab_size / spawn range default to the values stored in the
checkpoint at training time, so evaluation matches training.

  python evaluate.py --checkpoint checkpoints/full/final.pt
  python evaluate.py --checkpoint checkpoints/full/final.pt --ablation
  python evaluate.py --checkpoint checkpoints/full/final.pt --sample
"""
import argparse

import numpy as np
import torch

import config
from villages.env.environment import VillagesEnv
from villages.env.grid import zone_of
from villages.training.analysis import message_purity, token_meaning_table
from villages.training.checkpoints import (load_checkpoint,
                                           load_checkpoint_meta)
from villages.training.networks import ObserverPolicy, WorkerPolicy


def _pick(logits, sample, generator):
    if sample:
        probs = torch.softmax(logits, dim=-1)
        flat = probs.reshape(-1, probs.shape[-1])
        picked = torch.multinomial(flat, 1, generator=generator)
        return picked.reshape(probs.shape[:-1])
    return logits.argmax(dim=-1)


def run_episodes(observer, worker, episodes, seed, training_layout=True,
                 scramble=False, render=False, spawn_min=None,
                 spawn_max=None, sample=False, msg_len=None,
                 vocab_size=None):
    """Run episodes in parallel envs with batched policy forwards.

    Same semantics as one env at a time (same seeds per episode), just
    faster: 200 ablation episodes no longer take minutes.
    """
    msg_len = config.MSG_LEN if msg_len is None else msg_len
    vocab_size = config.VOCAB_SIZE if vocab_size is None else vocab_size
    rng = np.random.default_rng(seed)
    generator = torch.Generator().manual_seed(seed)
    totals = {v: {"reward": 0.0, "stock": 0, "walls": 0, "enclosed": 0}
              for v in range(config.N_VILLAGES)}
    log = []
    view = None
    if render:
        from villages.render.pygame_view import PygameView
        view = PygameView()
    envs, obs_list = [], []
    for ep in range(episodes):
        env = VillagesEnv(training=training_layout,
                          spawn_min=spawn_min, spawn_max=spawn_max,
                          msg_len=msg_len, vocab_size=vocab_size)
        obs_list.append(env.reset(seed=seed + ep))
        envs.append(env)
    infos = [None] * episodes
    for step in range(config.MAX_STEPS):
        actions_list = [dict() for _ in range(episodes)]
        with torch.no_grad():
            if step % config.MESSAGE_INTERVAL == 0:
                maps, lasts, steps = [], [], []
                for obs in obs_list:
                    for v in range(config.N_VILLAGES):
                        o = obs[f"v{v}_observer"]
                        maps.append(o["map"]); lasts.append(o["last_message"])
                        steps.append(o["step"])
                logits, _ = observer({
                    "map": torch.as_tensor(np.asarray(maps)),
                    "last_message": torch.as_tensor(np.asarray(lasts)),
                    "step": torch.as_tensor(np.asarray(steps))})
                messages = _pick(logits, sample, generator).numpy()
                i = 0
                for ep, env in enumerate(envs):
                    for v in range(config.N_VILLAGES):
                        message = messages[i]; i += 1
                        actions_list[ep][f"v{v}_observer"] = message
                        sx, sy = env.resources.position_of(v)
                        log.append((tuple(int(t) for t in message),
                                    config.TASKS[0], zone_of(sx, sy)))
            patches, msgs, poss, stocks = [], [], [], []
            for obs in obs_list:
                for v in range(config.N_VILLAGES):
                    w = obs[f"v{v}_worker"]
                    patches.append(w["patch"])
                    msgs.append(rng.integers(0, vocab_size, size=msg_len)
                                if scramble else w["message"])
                    poss.append(w["position"]); stocks.append(w["village_stock"])
            wlogits, _ = worker({
                "patch": torch.as_tensor(np.asarray(patches)),
                "message": torch.as_tensor(
                    np.asarray(msgs, dtype=np.int64)),
                "position": torch.as_tensor(np.asarray(poss)),
                "village_stock": torch.as_tensor(np.asarray(stocks))})
            wactions = _pick(wlogits, sample, generator).numpy()
        i = 0
        for ep, env in enumerate(envs):
            for v in range(config.N_VILLAGES):
                actions_list[ep][f"v{v}_worker"] = int(wactions[i]); i += 1
            obs_list[ep], rewards, done, infos[ep] = env.step(actions_list[ep])
            for v in range(config.N_VILLAGES):
                totals[v]["reward"] += rewards[f"v{v}_worker"]
        if view is not None:
            view.draw(envs[0])
    for info in infos:
        for v in range(config.N_VILLAGES):
            totals[v]["stock"] += info["village_stock"][v]
            totals[v]["walls"] += info["wall_count"][v]
            totals[v]["enclosed"] += info["enclosed_count"][v]
    for v in totals:
        for key in totals[v]:
            totals[v][key] /= episodes
    return totals, log


def mean_reward(totals):
    return sum(t["reward"] for t in totals.values()) / len(totals)


def report_mode(name, totals, scrambled=None):
    line = f"{name:>8}: "
    line += "  ".join(
        f"v{v} reward {t['reward']:.2f} stock {t['stock']:.1f} "
        f"walls {t['walls']:.1f} enclosed {t['enclosed']:.1f}"
        for v, t in sorted(totals.items()))
    print(line)
    if scrambled is not None:
        gap = mean_reward(totals) - mean_reward(scrambled)
        print(f"{'':>8}  scrambled reward {mean_reward(scrambled):.2f}  "
              f"ablation gap: {gap:.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--ablation", action="store_true",
                        help="also run with scrambled messages "
                             "(uniform random, at least 50 episodes)")
    parser.add_argument("--sample", action="store_true",
                        help="report sampled mode alongside greedy "
                             "(both are always reported; this flag is "
                             "accepted for explicitness)")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--spawn-min", type=int, default=None,
                        help="default: value stored in the checkpoint")
    parser.add_argument("--spawn-max", type=int, default=None,
                        help="default: value stored in the checkpoint")
    parser.add_argument("--msg-len", type=int, default=None,
                        help="message length (checkpoint value wins)")
    parser.add_argument("--vocab-size", type=int, default=None,
                        help="vocabulary size (checkpoint value wins)")
    args = parser.parse_args()

    meta = load_checkpoint_meta(args.checkpoint)
    # Training values stored in the checkpoint always win for msg/vocab,
    # so evaluation can never silently use different shapes than training.
    msg_len = meta.get("msg_len", args.msg_len)
    vocab_size = meta.get("vocab_size", args.vocab_size)
    spawn_min = args.spawn_min if args.spawn_min is not None \
        else meta.get("spawn_min")
    spawn_max = args.spawn_max if args.spawn_max is not None \
        else meta.get("spawn_max")
    episodes = max(args.episodes, 50) if args.ablation else args.episodes

    observer = ObserverPolicy(msg_len, vocab_size)
    worker = WorkerPolicy(msg_len, vocab_size)
    step = load_checkpoint(args.checkpoint, observer, worker)
    observer.eval()
    worker.eval()
    print(f"checkpoint {args.checkpoint} (trained {step:,} steps), "
          f"{episodes} episodes/mode, randomised layout, "
          f"msg_len={msg_len or config.MSG_LEN} "
          f"vocab={vocab_size or config.VOCAB_SIZE} "
          f"spawn={spawn_min}..{spawn_max}")

    common = dict(spawn_min=spawn_min, spawn_max=spawn_max,
                  msg_len=msg_len, vocab_size=vocab_size)
    results = {}
    for name, sample in (("greedy", False), ("sampled", True)):
        totals, log = run_episodes(observer, worker, episodes, args.seed,
                                   render=args.render and not sample,
                                   sample=sample, **common)
        scrambled = None
        if args.ablation:
            scrambled, _ = run_episodes(observer, worker, episodes,
                                        args.seed, scramble=True,
                                        sample=sample, **common)
        results[name] = (totals, log, scrambled)
        report_mode(name, totals, scrambled)

    print("\ntoken meaning (greedy, sorted by usage):")
    table = token_meaning_table(results["greedy"][1])
    purity = message_purity(table)
    total_uses = sum(sum(c.values()) for c in table.values())
    weighted = 0.0
    for message, counts in sorted(
            table.items(), key=lambda kv: -sum(kv[1].values())):
        (task, zone), _ = counts.most_common(1)[0]
        n = sum(counts.values())
        weighted += purity[message] * n
        print(f"  {message}: {task} zone {zone}  "
              f"purity {purity[message]:.2f}  n={n}")
    if total_uses:
        print(f"usage-weighted purity: {weighted / total_uses:.2f}")


if __name__ == "__main__":
    main()
