"""TEST: Resources
SPEC: Spots use RESOURCE_POSITIONS; in training the layout is re-drawn per
episode within MIN_RESOURCE_DISTANCE and EDGE_MARGIN; each village's agents
spawn within SPAWN_RADIUS of its own spot; harvest lowers stock, stock
regrows, never below 0 or above max.
"""
import numpy as np

from _helpers import check
import config as c
from villages.env.grid import Grid
from villages.env.resources import Resources


def fresh(training=False, seed=c.SEED):
    grid = Grid()
    res = Resources()
    res.reset(grid, np.random.default_rng(seed), training=training)
    return grid, res


def chebyshev(a, b):
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


# Fixed layout: spots use RESOURCE_POSITIONS, marked on the grid with owner.
grid, res = fresh()
for v in range(c.N_VILLAGES):
    expected = c.RESOURCE_POSITIONS[c.RESOURCES[v]]
    check(res.position_of(v) == expected, f"village {v} spot must use RESOURCE_POSITIONS")
    check(grid.is_resource(*expected) and grid.resource_owner_at(*expected) == v,
          f"village {v} spot must be marked on the grid")
    check(res.stock_of(v) == c.RESOURCE_STOCK, "spot starts at full stock")
    check(res.village_stock[v] == 0, "village stock starts empty")
    check(res.spot_at(*expected).village == v, "spot_at must find the spot")
check(res.spot_at(0, 0) is None, "spot_at on an empty tile is None")

# Training layout: re-drawn per episode, respecting margin and distance.
layouts = set()
for seed in range(50):
    grid, res = fresh(training=True, seed=seed)
    positions = [res.position_of(v) for v in range(c.N_VILLAGES)]
    layouts.add(tuple(positions))
    for (x, y) in positions:
        check(c.EDGE_MARGIN <= x < c.GRID_W - c.EDGE_MARGIN,
              "training spot too close to the left/right edge")
        check(c.EDGE_MARGIN <= y < c.GRID_H - c.EDGE_MARGIN,
              "training spot too close to the top/bottom edge")
    check(chebyshev(positions[0], positions[1]) >= c.MIN_RESOURCE_DISTANCE,
          "training spots closer than MIN_RESOURCE_DISTANCE")
check(len(layouts) > 1, "training layout must actually vary between episodes")

# Same seed, same episode: identical layout and spawn tiles.
def episode(seed):
    grid, res = fresh(training=True, seed=seed)
    rng = np.random.default_rng(seed)
    spawns = [res.spawn_positions(grid, v, c.ACTIVE_AGENTS_PER_VILLAGE, rng)
              for v in range(c.N_VILLAGES)]
    return [res.position_of(v) for v in range(c.N_VILLAGES)], spawns

check(episode(7) == episode(7), "same seed must give the same layout and spawns")

# Spawning: within SPAWN_RADIUS of the village's own spot, distinct, free.
grid, res = fresh()
occupied = []
for v in range(c.N_VILLAGES):
    spawns = res.spawn_positions(grid, v, c.ACTIVE_AGENTS_PER_VILLAGE,
                                  np.random.default_rng(1), occupied=occupied)
    check(len(spawns) == c.ACTIVE_AGENTS_PER_VILLAGE, "wrong number of spawn tiles")
    check(len(set(spawns)) == len(spawns), "agents must not share a spawn tile")
    for tile in spawns:
        check(chebyshev(tile, res.position_of(v)) <= c.SPAWN_RADIUS,
              "spawn tile outside SPAWN_RADIUS of its own spot")
        check(grid.is_empty(*tile), "spawn tile must be free (no wall/resource)")
        check(tile not in occupied, "spawn tile already occupied")
    occupied.extend(spawns)

# Harvest: only on the village's own spot, moves 1 unit to village stock.
grid, res = fresh()
spot0, spot1 = res.position_of(0), res.position_of(1)
check(res.harvest(0, *spot0), "harvest on own spot should work")
check(res.stock_of(0) == c.RESOURCE_STOCK - 1, "harvest must lower spot stock by 1")
check(res.village_stock[0] == 1, "harvested unit goes to village stock")
check(not res.harvest(0, *spot1), "cannot harvest the other village's spot")
check(not res.harvest(0, 0, 0), "cannot harvest off the spot")
check(res.stock_of(1) == c.RESOURCE_STOCK, "failed harvest must not change stock")

# Stock never goes below 0.
for _ in range(c.RESOURCE_STOCK - 1):
    check(res.harvest(0, *spot0), "harvest should work while stock remains")
check(res.stock_of(0) == 0, "spot should be empty now")
check(not res.harvest(0, *spot0), "harvest from an empty spot must fail")
check(res.stock_of(0) == 0, "stock must never go below 0")

# Regrowth: +1 every RESOURCE_REGROW_EVERY steps, never above max.
res.regrow(c.RESOURCE_REGROW_EVERY - 1)
check(res.stock_of(0) == 0, "no regrowth before the interval")
res.regrow(c.RESOURCE_REGROW_EVERY)
check(res.stock_of(0) == 1, "spot regrows +1 at the interval")
check(res.stock_of(1) == c.RESOURCE_STOCK, "regrowth must not exceed max stock")
res.regrow(2 * c.RESOURCE_REGROW_EVERY)
check(res.stock_of(0) == 2, "spot keeps regrowing each interval")

# Spending village stock (build cost) fails when stock is too low.
check(res.spend(0, c.WALL_COST), "spending available village stock should work")
check(res.village_stock[0] == c.RESOURCE_STOCK - c.WALL_COST, "spend must deduct")
check(not res.spend(1, 1), "cannot spend stock the village does not have")

print("resources OK")
