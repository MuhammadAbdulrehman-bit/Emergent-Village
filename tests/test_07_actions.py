"""TEST: Worker actions
SPEC: Move respects edges and walls; harvest only on a resource tile; build
places a wall tile; invalid actions do nothing.
"""
import numpy as np

from _helpers import check
import config as c
from villages.env.grid import Grid
from villages.env.resources import Resources
from villages.env import agents as ag

UP, DOWN, LEFT, RIGHT = ag.MOVE_ACTIONS
BUILD_UP, BUILD_DOWN, BUILD_LEFT, BUILD_RIGHT = ag.BUILD_ACTIONS


def fresh():
    grid = Grid()
    res = Resources()
    res.reset(grid, np.random.default_rng(c.SEED))
    agents = ag.make_agents()
    worker = ag.get_agent(agents, 0, "worker")
    worker.x, worker.y = 15, 15
    return grid, res, agents, worker


# Movement: 1-4 move up/down/left/right.
grid, res, agents, worker = fresh()
for action, expected in [(UP, (15, 14)), (DOWN, (15, 15)),
                         (LEFT, (14, 15)), (RIGHT, (15, 15))]:
    events = ag.apply_worker_action(grid, res, agents, worker, action)
    check(events["moved"] and worker.position == expected,
          f"move {action} should land on {expected}")

# Move respects edges: walking off the map leaves the worker in place.
worker.x, worker.y = 0, 0
for action in (UP, LEFT):
    events = ag.apply_worker_action(grid, res, agents, worker, action)
    check(not events["moved"] and worker.position == (0, 0),
          "moving off the edge must do nothing")
worker.x, worker.y = c.GRID_W - 1, c.GRID_H - 1
for action in (DOWN, RIGHT):
    events = ag.apply_worker_action(grid, res, agents, worker, action)
    check(not events["moved"] and worker.position == (c.GRID_W - 1, c.GRID_H - 1),
          "moving off the edge must do nothing")

# Move respects walls and other agents.
grid, res, agents, worker = fresh()
grid.set_wall(15, 14, 1)
events = ag.apply_worker_action(grid, res, agents, worker, UP)
check(not events["moved"] and worker.position == (15, 15),
      "moving into a wall must do nothing")
other = ag.get_agent(agents, 1, "worker")
other.x, other.y = 15, 16
events = ag.apply_worker_action(grid, res, agents, worker, DOWN)
check(not events["moved"] and worker.position == (15, 15),
      "moving into another agent must do nothing")

# Harvest only on the village's own resource tile.
grid, res, agents, worker = fresh()
events = ag.apply_worker_action(grid, res, agents, worker, ag.HARVEST)
check(events["harvested"] == 0 and res.village_stock[0] == 0,
      "harvest off the spot must do nothing")
worker.x, worker.y = res.position_of(1)
events = ag.apply_worker_action(grid, res, agents, worker, ag.HARVEST)
check(events["harvested"] == 0, "harvest on the other village's spot must fail")
worker.x, worker.y = res.position_of(0)
events = ag.apply_worker_action(grid, res, agents, worker, ag.HARVEST)
check(events["harvested"] == 1 and res.village_stock[0] == 1,
      "harvest on own spot must move 1 unit to village stock")

# Build places a wall tile in the chosen direction, costing WALL_COST.
grid, res, agents, worker = fresh()
res.village_stock[0] = c.WALL_COST
events = ag.apply_worker_action(grid, res, agents, worker, BUILD_RIGHT)
check(events["wall_placed"] and grid.is_wall(16, 15)
      and grid.wall_owner_at(16, 15) == 0, "build right must place an owned wall")
check(res.village_stock[0] == 0, "build must cost WALL_COST")
check(not events["wall_connected"], "isolated wall is not connected")
res.village_stock[0] = c.WALL_COST
events = ag.apply_worker_action(grid, res, agents, worker, BUILD_DOWN)
check(events["wall_placed"] and events["wall_connected"],
      "wall diagonal to own wall counts as connected")

# Build fails without stock, onto walls/resources/agents, off the map.
grid, res, agents, worker = fresh()
events = ag.apply_worker_action(grid, res, agents, worker, BUILD_UP)
check(not events["wall_placed"] and grid.is_empty(15, 14),
      "build without stock must do nothing")
res.village_stock[0] = 10
grid.set_wall(15, 14, 1)
check(not ag.apply_worker_action(grid, res, agents, worker, BUILD_UP)["wall_placed"],
      "build onto a wall must do nothing")
worker.x, worker.y = 9, 13
check(not ag.apply_worker_action(grid, res, agents, worker, BUILD_UP)["wall_placed"],
      "build onto a resource tile must do nothing")
other = ag.get_agent(agents, 1, "worker")
other.x, other.y = 9, 14
check(not ag.apply_worker_action(grid, res, agents, worker, BUILD_DOWN)["wall_placed"],
      "build onto an agent must do nothing")
worker.x, worker.y = 0, 5
check(not ag.apply_worker_action(grid, res, agents, worker, BUILD_LEFT)["wall_placed"],
      "build off the map must do nothing")
check(res.village_stock[0] == 10, "failed builds must not deduct stock")

# Invalid actions do nothing; the observer cannot act at all.
grid, res, agents, worker = fresh()
res.village_stock[0] = 10
for bad in (ag.N_WORKER_ACTIONS, -1, 99, "up", None, 1.5):
    events = ag.apply_worker_action(grid, res, agents, worker, bad)
    check(not any(events.values()) and worker.position == (15, 15),
          f"invalid action {bad!r} must do nothing")
observer = ag.get_agent(agents, 0, "observer")
observer.x, observer.y = 15, 15
for action in (UP, ag.HARVEST, BUILD_UP):
    events = ag.apply_worker_action(grid, res, agents, observer, action)
    check(not any(events.values()) and observer.position == (15, 15),
          "observer must have no move/harvest/build action")
events = ag.apply_worker_action(grid, res, agents, worker, ag.NO_OP)
check(not any(events.values()) and worker.position == (15, 15), "no-op does nothing")

print("actions OK")
