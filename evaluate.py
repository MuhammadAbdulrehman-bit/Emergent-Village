"""Evaluate a trained checkpoint (no training happens here).

Reports greedy and sampled modes side by side (at least 100 episodes per
mode), token-meaning tables for both modes sorted by usage, purity
against the absolute resource zone AND the relative direction/distance
from worker to resource, mutual information between message and relative
direction (bits, with maximum possible and a shuffled control), and
optionally two ablations in both modes:

  uniform scramble: worker receives uniform-random messages
  shuffle control:  worker receives the observer's own messages drawn
                    from a different step/episode (statistics preserved,
                    correspondence destroyed) -- the stricter test

msg_len / vocab_size / spawn range default to the values stored in the
checkpoint at training time, so evaluation matches training.

  python evaluate.py --checkpoint checkpoints/full/final.pt --ablation
"""
import argparse

import numpy as np
import torch

import config
from villages.env.environment import VillagesEnv
from villages.env.grid import zone_of
from villages.training.analysis import (meaning_table, message_entropy_bits,
                                        message_purity, mutual_information,
                                        purity_lift, relative_label,
                                        shuffled_mi, weighted_purity)
from villages.training.checkpoints import (load_checkpoint,
                                           load_checkpoint_meta)
from villages.training.networks import ObserverPolicy, WorkerPolicy

BATCH_ENVS = 25


def _pick(logits, sample, generator):
    if sample:
        probs = torch.softmax(logits, dim=-1)
        flat = probs.reshape(-1, probs.shape[-1])
        picked = torch.multinomial(flat, 1, generator=generator)
        return picked.reshape(probs.shape[:-1])
    return logits.argmax(dim=-1)


def _worker_pos(env, village):
    for agent in env.agents:
        if agent.role == "worker" and agent.village == village:
            return agent.position
    return (0, 0)


def run_episodes(observer, worker, episodes, seed, training_layout=True,
                 scramble=False, render=False, spawn_min=None,
                 spawn_max=None, sample=False, msg_len=None,
                 vocab_size=None, shuffle_pool=None, compute_listener_kl=True,
                 oracle_codebook_seed=None):
    """Run episodes in parallel envs (batched policy forwards).

    scramble: False = real messages; True/"uniform" = uniform-random
    messages; "shuffle" = pool message redrawn every step;
    "shuffle_interval" = pool message redrawn only at message
    boundaries and held for MESSAGE_INTERVAL steps, like a real one;
    ("constant", message) = one fixed message all episode;
    "swap" = cross-village swap, each worker gets the other village's
    observer message from the same episode.

    Log entries: (message, task, zone, relative_label, distance).
    """
    msg_len = config.MSG_LEN if msg_len is None else msg_len
    vocab_size = config.VOCAB_SIZE if vocab_size is None else vocab_size
    rng = np.random.default_rng(seed)
    generator = torch.Generator().manual_seed(seed)
    totals = {v: {"reward": 0.0, "stock": 0, "walls": 0, "enclosed": 0,
                  "listener_kl": 0.0}
              for v in range(config.N_VILLAGES)}
    log = []
    kl_sum, kl_n = 0.0, 0
    held = {}   # (ep, village) -> interval-matched shuffled message
    done_eps = 0
    while done_eps < episodes:
        batch = min(BATCH_ENVS, episodes - done_eps)
        envs, obs_list = [], []
        for ep in range(batch):
            env = VillagesEnv(
                training=training_layout, spawn_min=spawn_min,
                spawn_max=spawn_max, msg_len=msg_len,
                vocab_size=vocab_size,
                message_interval=1 if oracle_codebook_seed is not None
                else None)
            obs_list.append(env.reset(seed=seed + done_eps + ep))
            envs.append(env)
        infos = [None] * batch
        for step in range(config.MAX_STEPS):
            actions_list = [dict() for _ in range(batch)]
            with torch.no_grad():
                if oracle_codebook_seed is not None:
                    # DESIGNED PROTOCOL: scripted observer, fresh token
                    # every step (message interval 1).
                    from villages.training.oracle import codebook_message
                    for ep, env in enumerate(envs):
                        for v in range(config.N_VILLAGES):
                            message = codebook_message(
                                env, v, oracle_codebook_seed, msg_len,
                                vocab_size)
                            actions_list[ep][f"v{v}_observer"] = message
                            sx, sy = env.resources.position_of(v)
                            wx, wy = _worker_pos(env, v)
                            log.append((
                                tuple(int(t) for t in message),
                                config.TASKS[0], zone_of(sx, sy),
                                relative_label((wx, wy), (sx, sy)),
                                max(abs(wx - sx), abs(wy - sy))))
                elif step % config.MESSAGE_INTERVAL == 0:
                    maps, lasts, steps = [], [], []
                    for obs in obs_list:
                        for v in range(config.N_VILLAGES):
                            o = obs[f"v{v}_observer"]
                            maps.append(o["map"])
                            lasts.append(o["last_message"])
                            steps.append(o["step"])
                    logits, _ = observer({
                        "map": torch.as_tensor(np.asarray(maps)),
                        "last_message": torch.as_tensor(np.asarray(lasts)),
                        "step": torch.as_tensor(np.asarray(steps))})
                    messages = _pick(logits, sample, generator).numpy()
                    i = 0
                    for ep, env in enumerate(envs):
                        for v in range(config.N_VILLAGES):
                            message = messages[i]
                            i += 1
                            actions_list[ep][f"v{v}_observer"] = message
                            sx, sy = env.resources.position_of(v)
                            wx, wy = _worker_pos(env, v)
                            log.append((
                                tuple(int(t) for t in message),
                                config.TASKS[0], zone_of(sx, sy),
                                relative_label((wx, wy), (sx, sy)),
                                max(abs(wx - sx), abs(wy - sy))))
                patches, msgs, poss, stocks, sinces = [], [], [], [], []
                for ep, obs in enumerate(obs_list):
                    for v in range(config.N_VILLAGES):
                        w = obs[f"v{v}_worker"]
                        patches.append(w["patch"])
                        if scramble == "shuffle_interval" and shuffle_pool:
                            if (step % config.MESSAGE_INTERVAL == 0
                                    or (ep, v) not in held):
                                held[(ep, v)] = shuffle_pool[
                                    rng.integers(len(shuffle_pool))]
                            msgs.append(held[(ep, v)])
                        elif scramble == "shuffle" and shuffle_pool:
                            msgs.append(shuffle_pool[
                                rng.integers(len(shuffle_pool))])
                        elif isinstance(scramble, tuple) \
                                and scramble[0] == "constant":
                            msgs.append(np.asarray(scramble[1],
                                                   dtype=np.int64))
                        elif scramble == "swap":
                            msgs.append(obs[f"v{1 - v}_worker"]["message"])
                        elif scramble:
                            msgs.append(rng.integers(0, vocab_size,
                                                     size=msg_len))
                        else:
                            msgs.append(w["message"])
                        poss.append(w["position"])
                        stocks.append(w["village_stock"])
                        sinces.append(w.get("steps_since_message",
                                            np.zeros(1, dtype=np.float32)))
                worker_obs = {
                    "patch": torch.as_tensor(np.asarray(patches)),
                    "message": torch.as_tensor(
                        np.asarray(msgs, dtype=np.int64)),
                    "position": torch.as_tensor(np.asarray(poss)),
                    "steps_since_message": torch.as_tensor(
                        np.asarray(sinces, dtype=np.float32)),
                    "village_stock": torch.as_tensor(np.asarray(stocks))}
                wlogits, _ = worker(worker_obs)
                if (compute_listener_kl and step % config.MESSAGE_INTERVAL == 0
                    and len(msgs) > 1):
                    # Listener metric: KL(true-msg dist || shuffled-msg)
                    shuffled_obs = dict(worker_obs)
                    shuffled_obs["message"] = torch.roll(
                        worker_obs["message"], shifts=1, dims=0)
                    slogits, _ = worker(shuffled_obs)
                    p_ = torch.softmax(wlogits, dim=-1)
                    q_ = torch.softmax(slogits, dim=-1)
                    kl = (p_ * (torch.log(p_ + 1e-9)
                                - torch.log(q_ + 1e-9))).sum(-1)
                    kl_sum += float(kl.sum()); kl_n += int(kl.numel())
                wactions = _pick(wlogits, sample, generator).numpy()
            i = 0
            for ep, env in enumerate(envs):
                for v in range(config.N_VILLAGES):
                    actions_list[ep][f"v{v}_worker"] = int(wactions[i])
                    i += 1
                obs_list[ep], rewards, done, infos[ep] = env.step(
                    actions_list[ep])
                for v in range(config.N_VILLAGES):
                    totals[v]["reward"] += rewards[f"v{v}_worker"]
        for info in infos:
            for v in range(config.N_VILLAGES):
                totals[v]["stock"] += info["village_stock"][v]
                totals[v]["walls"] += info["wall_count"][v]
                totals[v]["enclosed"] += info["enclosed_count"][v]
        done_eps += batch
    for v in totals:
        for key in totals[v]:
            totals[v][key] /= episodes
        totals[v]["listener_kl"] = kl_sum / kl_n if kl_n else 0.0
    return totals, log


def mean_reward(totals):
    return sum(t["reward"] for t in totals.values()) / len(totals)


def report_mode(name, totals, uniform=None, shuffled=None):
    line = f"{name:>8}: "
    line += "  ".join(
        f"v{v} reward {t['reward']:.2f} stock {t['stock']:.1f} "
        f"walls {t['walls']:.1f} enclosed {t['enclosed']:.1f}"
        for v, t in sorted(totals.items()))
    print(line)
    print(f"{'':>8}  listener KL (true vs shuffled message): "
          f"{totals[0].get('listener_kl', 0.0):.3f}")
    if uniform is not None:
        print(f"{'':>8}  uniform-scramble reward "
              f"{mean_reward(uniform):.2f}  ablation gap: "
              f"{mean_reward(totals) - mean_reward(uniform):.2f}")
    if shuffled is not None:
        print(f"{'':>8}  shuffle-control reward "
              f"{mean_reward(shuffled):.2f}  ablation gap (shuffle): "
              f"{mean_reward(totals) - mean_reward(shuffled):.2f}")


def report_language(name, log, seed):
    """Token table + purity/lift + MI, restricted to distance >= 3
    (worker cannot see the resource in its 5x5 patch there)."""
    far = [e for e in log if len(e) > 4 and e[4] >= 3]
    print(f"\ntoken meaning ({name}, sorted by usage, "
          f"distance>=3 only, n={len(far)}/{len(log)}):")
    zone_table = meaning_table(far, 2)
    rel_table = meaning_table(far, 3)
    zone_purity = message_purity(zone_table)
    rel_purity = message_purity(rel_table)
    for message, counts in sorted(
            rel_table.items(), key=lambda kv: -sum(kv[1].values())):
        rel, _ = counts.most_common(1)[0]
        zone = zone_table[message].most_common(1)[0][0]
        n = sum(counts.values())
        print(f"  {message}: {rel}  rel-purity {rel_purity[message]:.2f}"
              f"  zone {zone} purity {zone_purity[message]:.2f}  n={n}")
    for label, table in (("zone", zone_table), ("relative", rel_table)):
        wp, baseline, lift = purity_lift(table)
        print(f"usage-weighted purity ({label}): {wp:.2f}  "
              f"majority baseline {baseline:.2f}  lift {lift:.2f}x")
    entropy, distinct = message_entropy_bits(far)
    print(f"distinct messages used: {distinct}  "
          f"message entropy: {entropy:.3f} bits")
    pairs = [(entry[0], entry[3]) for entry in far]
    mi, maximum = mutual_information(pairs)
    control = shuffled_mi(pairs, np.random.default_rng(seed))
    print(f"mutual information message<->relative direction: "
          f"{mi:.3f} bits (max possible {maximum:.3f}, "
          f"shuffled control {control:.3f}, "
          f"chance-corrected {mi - control:.3f})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=False, default=None)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--ablation", action="store_true",
                        help="uniform-scramble + shuffle-control "
                             "ablations, at least 100 episodes/mode")
    parser.add_argument("--sample", action="store_true",
                        help="report sampled mode alongside greedy "
                             "(both are always reported; this flag is "
                             "accepted for explicitness)")
    parser.add_argument("--render", action="store_true",
                        help="open the pygame viewer (view.py) on this "
                             "checkpoint instead of evaluating")
    parser.add_argument("--spawn-min", type=int, default=None,
                        help="default: value stored in the checkpoint")
    parser.add_argument("--spawn-max", type=int, default=None,
                        help="default: value stored in the checkpoint")
    parser.add_argument("--msg-len", type=int, default=None,
                        help="message length (checkpoint value wins)")
    parser.add_argument("--vocab-size", type=int, default=None,
                        help="vocabulary size (checkpoint value wins)")
    parser.add_argument("--no-message", action="store_true",
                        help="zero worker message input (control)")
    parser.add_argument("--oracle-codebook-seed", type=int, default=None,
                        help="DESIGNED PROTOCOL scripted observer seed "
                             "(default: checkpoint meta)")
    parser.add_argument("--codebook-matrix", default=None,
                        help="comma-separated checkpoints for codebook "
                             "seeds 0,1,2; prints worker x observer "
                             "comprehension matrix (DESIGNED PROTOCOL)")
    parser.add_argument("--message-pathway", action="store_true",
                        help="dedicated message embedding architecture "
                             "(default: checkpoint value)")
    args = parser.parse_args()

    if args.render:
        # Link to the GUI: view.py's EmergentBackend loads the same
        # checkpoint/env; greedy/sampled toggles inside the viewer.
        import view
        backend = view.EmergentBackend(
            checkpoint=args.checkpoint, spawn_min=args.spawn_min,
            spawn_max=args.spawn_max)
        view.App(backend, view.default_args(seed=args.seed)).run()
        return

    if args.codebook_matrix:
        label = "DESIGNED PROTOCOL (scripted oracle, not emergent)"
        paths = [p.strip() for p in args.codebook_matrix.split(",")]
        if len(paths) != 3:
            parser.error("--codebook-matrix needs 3 checkpoints "
                         "(seeds 0,1,2)")
        episodes = max(args.episodes, 100)
        print(f"[{label}] cross-village comprehension matrix, sampled "
              f"{episodes} episodes/cell")
        print("worker\\observer  seed0   seed1   seed2")
        for worker_seed, path in enumerate(paths):
            m = load_checkpoint_meta(path)
            o = ObserverPolicy(m.get("msg_len"), m.get("vocab_size"))
            w = WorkerPolicy(m.get("msg_len"), m.get("vocab_size"),
                             message_pathway=bool(
                                 m.get("message_pathway")))
            load_checkpoint(path, o, w)
            o.eval(); w.eval()
            row = []
            for observer_seed in range(3):
                totals_, _ = run_episodes(
                    o, w, episodes, args.seed, sample=True,
                    spawn_min=m.get("spawn_min", 5),
                    spawn_max=m.get("spawn_max", 10),
                    msg_len=m.get("msg_len"),
                    vocab_size=m.get("vocab_size"),
                    oracle_codebook_seed=observer_seed)
                row.append(mean_reward(totals_))
            print(f"seed{worker_seed}           "
                  + "  ".join(f"{r:6.2f}" for r in row))
        return
    if not args.checkpoint:
        parser.error("--checkpoint is required (or --codebook-matrix)")
    meta = load_checkpoint_meta(args.checkpoint)
    msg_len = meta.get("msg_len", args.msg_len)
    vocab_size = meta.get("vocab_size", args.vocab_size)
    spawn_min = args.spawn_min if args.spawn_min is not None \
        else meta.get("spawn_min")
    spawn_max = args.spawn_max if args.spawn_max is not None \
        else meta.get("spawn_max")
    episodes = max(args.episodes, 100)

    observer = ObserverPolicy(msg_len, vocab_size)
    worker = WorkerPolicy(
        msg_len, vocab_size,
        message_pathway=args.message_pathway
        or bool(meta.get("message_pathway")),
        no_message=args.no_message or bool(meta.get("no_message")))
    step = load_checkpoint(args.checkpoint, observer, worker)
    observer.eval()
    worker.eval()
    print(f"checkpoint {args.checkpoint} (trained {step:,} steps), "
          f"{episodes} episodes/mode, randomised layout, "
          f"msg_len={msg_len or config.MSG_LEN} "
          f"vocab={vocab_size or config.VOCAB_SIZE} "
          f"spawn={spawn_min}..{spawn_max} "
          f"shaping_coef={meta.get('shaping_coef', 0)} "
          f"channel={meta.get('channel', 'rl')} "
          f"message_pathway={worker.message_pathway} "
          f"no_message={worker.no_message}")

    common = dict(spawn_min=spawn_min, spawn_max=spawn_max,
                  msg_len=msg_len, vocab_size=vocab_size)
    oracle_seed = args.oracle_codebook_seed
    if oracle_seed is None:
        oracle_seed = meta.get("oracle_codebook_seed")
    if oracle_seed is not None:
        label = "DESIGNED PROTOCOL (scripted oracle, not emergent)"
        print(f"[{label}] codebook-seed={oracle_seed} sampled "
              f"{episodes} episodes")
        true_totals, true_log = run_episodes(
            observer, worker, episodes, args.seed, sample=True,
            oracle_codebook_seed=oracle_seed, **common)
        pool = [entry[0] for entry in true_log]
        shuffled_totals, _ = run_episodes(
            observer, worker, episodes, args.seed, sample=True,
            oracle_codebook_seed=oracle_seed, scramble="shuffle",
            shuffle_pool=pool, **common)
        wrong_totals, _ = run_episodes(
            observer, worker, episodes, args.seed, sample=True,
            oracle_codebook_seed=oracle_seed + 1, **common)
        for name_, totals_ in (("true-codebook", true_totals),
                               ("shuffled-message", shuffled_totals),
                               ("wrong-codebook", wrong_totals)):
            print(f"  [{label}] {name_}: reward "
                  f"{mean_reward(totals_):.2f}  gap vs true: "
                  f"{mean_reward(true_totals) - mean_reward(totals_):.2f}")
        return
    results = {}
    for name, sample in (("greedy", False), ("sampled", True)):
        totals, log = run_episodes(observer, worker, episodes, args.seed,
                                   sample=sample, **common)
        uniform = shuffled = None
        if args.ablation:
            pool = [entry[0] for entry in log]
            uniform, _ = run_episodes(observer, worker, episodes,
                                      args.seed, scramble="uniform",
                                      sample=sample, **common)
            shuffled, _ = run_episodes(observer, worker, episodes,
                                       args.seed, scramble="shuffle",
                                       shuffle_pool=pool,
                                       sample=sample, **common)
        results[name] = (totals, log)
        report_mode(name, totals, uniform, shuffled)
        if args.ablation and name == "sampled":
            pool = [entry[0] for entry in log]
            true_reward = mean_reward(totals)
            print("  extra sampled ablations (100 episodes each):")
            extra = [("interval-matched shuffle",
                      dict(scramble="shuffle_interval",
                           shuffle_pool=pool)),
                     ("cross-village swap", dict(scramble="swap"))]
            from collections import Counter
            for message, _ in Counter(pool).most_common(3):
                extra.append((f"constant message {message}",
                              dict(scramble=("constant", message))))
            for label, kw in extra:
                ablated, _ = run_episodes(
                    observer, worker, episodes, args.seed, sample=True,
                    **common, **kw)
                reward = mean_reward(ablated)
                print(f"    {label}: reward {reward:.2f}  "
                      f"ablation gap: {true_reward - reward:.2f}")
    for name in ("greedy", "sampled"):
        report_language(name, results[name][1], args.seed)


if __name__ == "__main__":
    main()
