"""Run one full episode with random actions and print the outcome.

    python run_random_episode.py            headless
    python run_random_episode.py --render   draw it with pygame
    python run_random_episode.py --seed 7   choose the seed
"""
import argparse

import numpy as np

import config
from villages.env.agents import N_WORKER_ACTIONS
from villages.env.environment import VillagesEnv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()

    env = VillagesEnv()
    env.reset(seed=args.seed)
    rng = np.random.default_rng(args.seed)
    view = None
    if args.render:
        from villages.render.pygame_view import PygameView
        view = PygameView(env)

    done = False
    total_reward = [0.0] * config.N_VILLAGES
    info = None
    while not done:
        actions = {}
        for v in range(config.N_VILLAGES):
            actions[f"v{v}_observer"] = rng.integers(0, config.VOCAB_SIZE,
                                                     config.MSG_LEN)
            actions[f"v{v}_worker"] = int(rng.integers(0, N_WORKER_ACTIONS))
        _, rewards, done, info = env.step(actions)
        for v in range(config.N_VILLAGES):
            total_reward[v] += rewards[f"v{v}_worker"]
        if view is not None:
            view.draw()
    if view is not None:
        view.close()

    print(f"episode finished after {info['step']} steps (seed {args.seed})")
    for v in range(config.N_VILLAGES):
        print(f"village {v} ({config.RESOURCES[v]}): "
              f"stock={info['village_stock'][v]} "
              f"spot_stock={info['spot_stock'][v]} "
              f"walls={info['wall_count'][v]} "
              f"enclosed={info['enclosed_count'][v]} "
              f"total_reward={total_reward[v]:.2f} "
              f"last_message={list(info['last_message'][v])}")


if __name__ == "__main__":
    main()
