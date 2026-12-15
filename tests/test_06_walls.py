"""TEST: Walls
SPEC: Wall costs WALL_COST native resource; fails without resource; blocks
movement; walls of different villages cannot overlap or sit on another
village's wall or resource; connection check and enclosed-area flood fill
correct on a hand-made example.
"""
import numpy as np

from _helpers import check
import config as c
from villages.env.grid import Grid
from villages.env.resources import Resources
from villages.env import walls


def fresh(stock0=0, stock1=0):
    grid = Grid()
    res = Resources()
    res.reset(grid, np.random.default_rng(c.SEED))
    res.village_stock[0] = stock0
    res.village_stock[1] = stock1
    return grid, res


# Placement costs WALL_COST from the village stock.
grid, res = fresh(stock0=c.WALL_COST)
check(walls.place_wall(grid, res, 0, 5, 5), "wall with enough stock should be placed")
check(grid.is_wall(5, 5) and grid.wall_owner_at(5, 5) == 0, "wall owner wrong")
check(res.village_stock[0] == 0, "wall must cost exactly WALL_COST")

# Fails without resource, and the failed attempt changes nothing.
check(not walls.place_wall(grid, res, 0, 6, 5), "wall without stock must fail")
check(grid.is_empty(6, 5), "failed wall must not appear on the grid")
check(res.village_stock[0] == 0, "failed wall must not change stock")

# Walls block movement; empty tiles and resource tiles do not.
check(walls.is_blocked(grid, 5, 5), "wall tile must block movement")
check(not walls.is_blocked(grid, 6, 5), "empty tile must not block movement")
check(walls.is_blocked(grid, -1, 0), "off the map must block movement")
check(walls.is_blocked(grid, c.GRID_W, 0), "off the map must block movement")

# No overlap: not on another village's wall, not on own wall, not on a
# resource spot, not on an occupied tile, not off the map.
grid, res = fresh(stock0=10, stock1=10)
check(walls.place_wall(grid, res, 0, 5, 5), "setup wall should be placed")
check(not walls.place_wall(grid, res, 1, 5, 5),
      "wall must not sit on another village's wall")
check(not walls.place_wall(grid, res, 0, 5, 5), "wall must not overlap own wall")
for v in range(c.N_VILLAGES):
    spot = c.RESOURCE_POSITIONS[c.RESOURCES[v]]
    check(not walls.place_wall(grid, res, 0, *spot),
          "wall must not sit on a resource spot")
    check(not walls.place_wall(grid, res, 1, *spot),
          "wall must not sit on a resource spot")
check(not walls.place_wall(grid, res, 0, 7, 7, occupied=[(7, 7)]),
      "wall must not be placed on an occupied tile")
check(not walls.place_wall(grid, res, 0, -1, 0), "wall off the map must fail")
check(not walls.place_wall(grid, res, 0, 0, c.GRID_H), "wall off the map must fail")
check(res.village_stock[0] == 10 - c.WALL_COST,
      "only the successful wall may deduct stock")
check(res.village_stock[1] == 10, "failed walls must not deduct stock")

# Connection check: 8-neighbourhood own wall, or the map edge.
grid, res = fresh(stock0=10, stock1=10)
check(not walls.is_connected(grid, 0, 10, 10), "isolated wall tile is not connected")
walls.place_wall(grid, res, 0, 10, 10)
check(walls.is_connected(grid, 0, 11, 10), "touching own wall (side) is connected")
check(walls.is_connected(grid, 0, 11, 11), "touching own wall (diagonal) is connected")
check(not walls.is_connected(grid, 0, 12, 10), "two tiles away is not connected")
walls.place_wall(grid, res, 1, 20, 20)
check(not walls.is_connected(grid, 0, 21, 20),
      "touching only the other village's wall is not connected")
check(walls.is_connected(grid, 0, 0, 15), "touching the map edge is connected")
check(walls.is_connected(grid, 0, c.GRID_W - 1, 15), "touching the map edge is connected")
check(walls.is_connected(grid, 0, 15, 0), "touching the map edge is connected")
check(walls.is_connected(grid, 0, 15, c.GRID_H - 1), "touching the map edge is connected")

# Hand-made enclosure: a 5x5 ring of village 0 walls around a 3x3 interior.
grid, res = fresh(stock0=100, stock1=100)
ring = [(x, y) for y in range(10, 15) for x in range(10, 15)
        if x in (10, 14) or y in (10, 14)]
for tile in ring:
    check(walls.place_wall(grid, res, 0, *tile), f"ring wall {tile} should be placed")
interior = {(x, y) for y in range(11, 14) for x in range(11, 14)}
check(walls.enclosed_tiles(grid, 0) == interior,
      "ring must enclose exactly its 3x3 interior")
check(walls.enclosed_count(grid, 0) == 9, "enclosed count must be 9")
# The other village's flood fill passes through village 0's walls.
check(walls.enclosed_count(grid, 1) == 0,
      "village 0's walls must not enclose territory for village 1")

# A gap in the ring lets the flood in: nothing is enclosed.
grid.clear(12, 10)
check(walls.enclosed_count(grid, 0) == 0, "ring with a gap encloses nothing")

# Diagonal contact still seals: flood moves 4-directionally, so it cannot
# slip between two diagonally touching walls.
grid, res = fresh(stock0=100)
for tile in [(10, 10), (11, 10), (12, 10), (10, 11), (12, 11),
             (10, 12), (11, 12), (12, 13), (11, 13), (10, 13)]:
    walls.place_wall(grid, res, 0, *tile)
check(walls.enclosed_tiles(grid, 0) == {(11, 11)},
      "diagonally sealed pocket must count as enclosed")

# No walls, no territory.
grid, res = fresh()
check(walls.enclosed_count(grid, 0) == 0, "empty map encloses nothing")
check(walls.enclosed_count(grid, 1) == 0, "empty map encloses nothing")

print("walls OK")
