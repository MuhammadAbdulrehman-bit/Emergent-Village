"""TEST: Environment API
SPEC: reset() gives observations for active agents; step() returns obs,
rewards, done; episode ends at MAX_STEPS; same seed gives same start; runs
with no pygame window.
"""
import sys

import numpy as np

from _helpers import check
import config as c
from villages.env.environment import VillagesEnv

ACTIVE_IDS = {"v0_observer", "v0_worker", "v1_observer", "v1_worker"}

env = VillagesEnv()
obs = env.reset(seed=0)
check(set(obs) == ACTIVE_IDS, "reset must give observations for active agents only")
check(obs["v0_observer"]["map"].shape == (5, c.GRID_H, c.GRID_W),
      "observer observation must contain the full map")
patch = 2 * c.WORKER_VIEW_RADIUS + 1
check(obs["v0_worker"]["patch"].shape == (6, patch, patch),
      "worker observation must be the local patch")
check("pygame" not in sys.modules, "environment must run with no pygame imported")

# Agents spawn distinct, near their own spot.
positions = [a.position for a in env.agents if a.active]
check(len(set(positions)) == len(positions), "agents must not share a tile")
for a in env.agents:
    if a.active:
        sx, sy = env.resources.position_of(a.village)
        check(max(abs(a.x - sx), abs(a.y - sy)) <= c.SPAWN_RADIUS,
              f"{a.id} spawned too far from its spot")

# step() returns obs, rewards, done, info; message reaches the worker.
actions = {"v0_observer": [3, 4], "v0_worker": 0,
           "v1_observer": [5, 6], "v1_worker": 0}
obs, rewards, done, info = env.step(actions)
check(set(obs) == ACTIVE_IDS and set(rewards) == ACTIVE_IDS,
      "step must return obs and rewards for active agents")
check(not done, "episode must not end on step 1")
check(list(obs["v0_worker"]["message"]) == [3, 4],
      "worker must receive its observer's message")
check(list(obs["v1_worker"]["message"]) == [5, 6],
      "each worker receives only its own village's message")
check(rewards["v0_observer"] == rewards["v0_worker"] == c.R_STEP,
      "quiet step reward is R_STEP, shared by the village")
for key in ("step", "village_stock", "enclosed_count", "wall_count",
            "last_message"):
    check(key in info, f"info must expose {key}")
check(info["step"] == 1, "info step must count steps")

# Message interval is enforced through the env: a new message next step is
# refused and the previous one stays active.
obs, _, _, _ = env.step({"v0_observer": [7, 7], "v0_worker": 0})
check(list(obs["v0_worker"]["message"]) == [3, 4],
      "message inside MESSAGE_INTERVAL must not replace the active one")

# Same seed gives the same start (training layout and spawns).
def start(seed):
    e = VillagesEnv(training=True)
    e.reset(seed=seed)
    return ([e.resources.position_of(v) for v in range(c.N_VILLAGES)],
            [a.position for a in e.agents if a.active])

check(start(11) == start(11), "same seed must give the same start")
check(start(11) != start(12) or start(12) != start(13),
      "different seeds should vary the training start")

# A full episode ends exactly at MAX_STEPS.
env = VillagesEnv()
env.reset(seed=0)
rng = np.random.default_rng(0)
done = False
steps = 0
while not done:
    actions = {}
    for v in range(c.N_VILLAGES):
        actions[f"v{v}_observer"] = rng.integers(0, c.VOCAB_SIZE, c.MSG_LEN)
        actions[f"v{v}_worker"] = int(rng.integers(0, 10))
    obs, rewards, done, info = env.step(actions)
    steps += 1
    check(steps <= c.MAX_STEPS, "episode ran past MAX_STEPS")
check(steps == c.MAX_STEPS and info["step"] == c.MAX_STEPS,
      "episode must end at MAX_STEPS")
obs, rewards, done, info = env.step({})
check(done and all(r == 0.0 for r in rewards.values()),
      "stepping a finished episode stays done with zero reward")

print("env api OK")
