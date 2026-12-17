"""Hand-coded worker baseline: walk to the resource, harvest, repeat.

Proves the environment is solvable and gives the reward a competent
non-learning worker achieves, so a trained policy stuck near -5 is a
learning problem, not an environment problem. The scripted worker cheats
(it reads the true resource position); it is a ceiling check, not an agent.

    python run_scripted_worker.py [--seed N] [--episodes N] [--training]
"""
import argparse
from collections import deque

import config
from villages.env import agents as ag
from villages.env.environment import VillagesEnv

from villages.env.grid import DIRECTIONS
MOVE = {delta: action for delta, action in zip(DIRECTIONS, ag.MOVE_ACTIONS)}


def next_action(env, village):
    worker = ag.get_agent(env.agents, village, "worker")
    target = env.resources.position_of(village)
    if worker.position == target:
        return ag.HARVEST if env.resources.stock_of(village) > 0 else ag.NO_OP
    # BFS to the resource tile, avoiding walls and other agents.
    blocked = {a.position for a in ag.active_agents(env.agents)
               if a is not worker}
    queue = deque([worker.position])
    parent = {worker.position: None}
    while queue:
        x, y = queue.popleft()
        if (x, y) == target:
            node = (x, y)
            while parent[node] != worker.position:
                node = parent[node]
            return MOVE[(node[0] - worker.x, node[1] - worker.y)]
        for nx, ny in env.grid.neighbours4(x, y):
            if (nx, ny) in parent or (nx, ny) in blocked:
                continue
            if env.grid.is_wall(nx, ny):
                continue
            parent[(nx, ny)] = (x, y)
            queue.append((nx, ny))
    return ag.NO_OP   # unreachable


def run_episode(seed, training=False):
    env = VillagesEnv(training=training)
    env.reset(seed=seed)
    totals = [0.0] * config.N_VILLAGES
    for _ in range(config.MAX_STEPS):
        actions = {f"v{v}_worker": next_action(env, v)
                   for v in range(config.N_VILLAGES)}
        _, rewards, done, info = env.step(actions)
        for v in range(config.N_VILLAGES):
            totals[v] += rewards[f"v{v}_worker"]
    return totals, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--training", action="store_true",
                        help="randomised resource layout each episode")
    args = parser.parse_args()
    layout = "randomised" if args.training else "fixed"
    print(f"scripted worker, {args.episodes} episodes, {layout} layout")
    grand = [0.0] * config.N_VILLAGES
    for ep in range(args.episodes):
        totals, info = run_episode(args.seed + ep, training=args.training)
        for v in range(config.N_VILLAGES):
            grand[v] += totals[v]
            print(f"episode {ep} village {v}: reward {totals[v]:.2f}  "
                  f"stock {info['village_stock'][v]}  "
                  f"walls {info['wall_count'][v]}  "
                  f"enclosed {info['enclosed_count'][v]}")
    for v in range(config.N_VILLAGES):
        print(f"village {v} mean episode reward: "
              f"{grand[v] / args.episodes:.2f}  (idle/random baseline ~ -5.00)")


if __name__ == "__main__":
    main()
