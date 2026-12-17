"""TEST: Agent roles
SPEC: Observer sees the whole map and can only send messages. Worker sees a
5x5 patch and can move/harvest/build. Third slot exists but is inactive.
"""
import numpy as np

from _helpers import check
import config as c
from villages.env.grid import Grid
from villages.env.resources import Resources
from villages.env import agents as ag

agents = ag.make_agents()

# Slots: every village has every role; only the first ACTIVE slots are on.
check(len(agents) == c.N_VILLAGES * c.AGENT_SLOTS_PER_VILLAGE, "wrong slot count")
for v in range(c.N_VILLAGES):
    for slot, role in enumerate(c.ROLES):
        a = ag.get_agent(agents, v, role)
        check(a.id == f"v{v}_{role}", "agent id format wrong")
        check(a.active == (slot < c.ACTIVE_AGENTS_PER_VILLAGE),
              f"{a.id} active flag wrong")
trader = ag.get_agent(agents, 0, "trader")
check(not trader.active and trader.position is None,
      "third slot exists but must stay inactive with no position")
check(len(ag.active_agents(agents)) == c.N_VILLAGES * c.ACTIVE_AGENTS_PER_VILLAGE,
      "wrong number of active agents")

# Worker action space: no-op, 4 moves, harvest, 4 builds. The observer has
# no such actions -- its only action is a message (see test_05).
check(ag.N_WORKER_ACTIONS == 10, "worker must have actions 0-9")
check(ag.NO_OP == 0 and ag.MOVE_ACTIONS == (1, 2, 3, 4)
      and ag.HARVEST == 5 and ag.BUILD_ACTIONS == (6, 7, 8, 9),
      "worker action numbering wrong")

# Set up a small world by hand.
grid = Grid()
res = Resources()
res.reset(grid, np.random.default_rng(c.SEED))
grid.set_wall(3, 3, 0)
grid.set_wall(20, 20, 1)
worker0 = ag.get_agent(agents, 0, "worker")
worker0.x, worker0.y = 9, 13          # next to village 0's spot at (9, 12)
worker1 = ag.get_agent(agents, 1, "worker")
worker1.x, worker1.y = 22, 22

# Observer sees the whole map.
obs = ag.observer_observation(grid, res, agents, 0, [1, 2], step=0)
check(obs["map"].shape == (5, c.GRID_H, c.GRID_W), "observer must see the full map")
check(obs["map"][0, 3, 3] == 1.0, "own wall missing from observer map")
check(obs["map"][1, 20, 20] == 1.0, "other village's wall missing from observer map")
check(obs["map"][2, 12, 9] == 1.0, "full resource stock missing from observer map")
check(obs["map"][3, 13, 9] == 1.0 and obs["map"][3, 22, 22] == 1.0,
      "worker positions missing from observer map")
check(list(obs["last_message"]) == [1, 2], "observer must see its last message")
check(obs["step"].shape == (1,), "observer must see the step counter")

# Worker sees only a 5x5 patch -- never the full map, never a zone id.
wobs = ag.worker_observation(grid, res, agents, worker0, [4, 5])
size = 2 * c.WORKER_VIEW_RADIUS + 1
check(wobs["patch"].shape == (6, size, size), "worker patch must be 5x5")
check("map" not in wobs and "zone" not in wobs, "worker must not get map or zone")
centre = c.WORKER_VIEW_RADIUS
check(wobs["patch"][2, centre - 1, centre] == 1.0,
      "resource spot above the worker must be in its patch")
check(wobs["patch"][:, :, :].sum() < 5, "worker patch must not contain the whole map")
check(list(wobs["message"]) == [4, 5], "worker must receive the latest message")
check(np.allclose(wobs["position"], [9 / (c.GRID_W - 1), 13 / (c.GRID_H - 1)]),
      "worker position must be normalised to 0..1")

# Patch channels: own wall, other wall, other agent, out of bounds.
grid.set_wall(9, 14, 0)
grid.set_wall(8, 13, 1)
wobs = ag.worker_observation(grid, res, agents, worker0, [0, 0])
check(wobs["patch"][0, centre + 1, centre] == 1.0, "own wall missing from patch")
check(wobs["patch"][1, centre, centre - 1] == 1.0, "other wall missing from patch")
worker0.x, worker0.y = 0, 0
wobs = ag.worker_observation(grid, res, agents, worker0, [0, 0])
check(wobs["patch"][4, 0, 0] == 1.0, "out of bounds must be marked in the patch")
check(wobs["patch"][4, centre, centre] == 0.0, "own tile is not out of bounds")

print("agents OK")
