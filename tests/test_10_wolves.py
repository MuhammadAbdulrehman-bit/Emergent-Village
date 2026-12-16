"""TEST: Wolves (later)
SPEC: With WOLVES_ENABLED wolves spawn, chase nearest agent, cannot pass
walls, catching gives a penalty; with it off there are none.
"""
import numpy as np

from _helpers import check
import config as c
from villages.env import agents as ag
from villages.env import wolves as wolf_mod
from villages.env.environment import VillagesEnv
from villages.env.grid import Grid

# Off by default: no wolves anywhere.
check(c.WOLVES_ENABLED is False, "wolves must start off in config")
env = VillagesEnv()
obs = env.reset(seed=0)
check(env.wolves == [] and obs["v0_observer"]["map"][4].sum() == 0,
      "with wolves off there must be none")

# Enabled: wolves spawn away from workers, visible in observations.
env = VillagesEnv(wolves_enabled=True)
obs = env.reset(seed=0)
check(len(env.wolves) == c.N_WOLVES, "wolves must spawn when enabled")
workers = [a for a in env.agents if a.role == "worker"]
for wolf in env.wolves:
    check(env.grid.is_empty(*wolf.position), "wolf must spawn on a free tile")
    for w in workers:
        check(max(abs(wolf.x - w.x), abs(wolf.y - w.y))
              >= c.WOLF_SPAWN_MIN_DISTANCE, "wolf spawned too close to a worker")
check(obs["v0_observer"]["map"][4].sum() == c.N_WOLVES,
      "observer must see wolves on the map")

# Chase: a wolf moves one tile toward its nearest worker.
grid = Grid()
agents = ag.make_agents()
worker = ag.get_agent(agents, 0, "worker")
worker.x, worker.y = 10, 10
other = ag.get_agent(agents, 1, "worker")
other.x, other.y = 30, 30
wolf = wolf_mod.Wolf(10, 5)
caught = wolf_mod.move_wolves(grid, [wolf], [worker, other])
check(wolf.position == (10, 6) and not caught,
      "wolf must step toward the nearest worker")

# Cannot pass walls: a wall row with one gap forces the long way round,
# and a fully walled-in worker is unreachable (wolf stays put).
grid = Grid()
for x in range(0, 20):
    grid.set_wall(x, 8, 0)
wolf = wolf_mod.Wolf(10, 5)
wolf_mod.move_wolves(grid, [wolf], [worker, other])
check(not grid.is_wall(*wolf.position) and wolf.y < 8,
      "wolf must not pass through walls")
for _ in range(30):
    wolf_mod.move_wolves(grid, [wolf], [worker, other])
    check(not grid.is_wall(*wolf.position), "wolf entered a wall tile")
check(wolf.position == (10, 10),
      "wolf must reach the worker through the only gap in the wall row")
grid = Grid()
for tile in [(9, 10), (11, 10), (10, 9), (10, 11)]:
    grid.set_wall(*tile, 0)
wolf = wolf_mod.Wolf(10, 5)
caught = wolf_mod.move_wolves(grid, [wolf], [worker, other])
check(wolf.position == (10, 5) and not caught,
      "walled-in worker is unreachable; wolf stays put")

# Catching gives a penalty and respawns the worker near its spot.
env = VillagesEnv(wolves_enabled=True)
env.reset(seed=0)
worker0 = ag.get_agent(env.agents, 0, "worker")
env.wolves = [wolf_mod.Wolf(worker0.x, worker0.y + 1)]
obs, rewards, done, info = env.step({"v0_worker": 0, "v1_worker": 0})
check(rewards["v0_worker"] == c.R_STEP + c.WOLF_PENALTY,
      "catching must give exactly WOLF_PENALTY on top of the step cost")
check(rewards["v0_observer"] == rewards["v0_worker"],
      "penalty is shared by the village")
sx, sy = env.resources.position_of(0)
check(max(abs(worker0.x - sx), abs(worker0.y - sy)) <= c.SPAWN_RADIUS,
      "caught worker must respawn near its resource spot")

print("wolves OK")
