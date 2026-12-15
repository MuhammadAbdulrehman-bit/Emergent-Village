"""TEST: Grid
SPEC: One shared square map, no preassigned village regions; every tile maps
to a zone id (4x4 zones over the whole map).
"""
from collections import Counter

from _helpers import check
import config as c
from villages.env.grid import Grid, Tile, NO_OWNER, zone_of

g = Grid()

# One shared square map, sized from config, starting completely empty
# (no preassigned village regions).
check(g.width == c.GRID_W and g.height == c.GRID_H, "grid size must come from config")
check(g.width == g.height, "map should be a full square")
check(all(g.tile_at(x, y) == Tile.EMPTY
          for y in range(g.height) for x in range(g.width)),
      "fresh grid must be all empty")
check(g.wall_count(0) == 0 and g.wall_count(1) == 0, "no walls on a fresh grid")

# Every tile maps to a valid zone id, zones are equal-sized.
zones = Counter(zone_of(x, y) for y in range(c.GRID_H) for x in range(c.GRID_W))
check(set(zones) == set(range(c.ZONES_X * c.ZONES_Y)), "every zone id must be used")
check(len(set(zones.values())) == 1, "zones must all cover the same number of tiles")
check(zone_of(0, 0) == 0, "top-left tile is zone 0")
check(zone_of(c.GRID_W - 1, 0) == c.ZONES_X - 1, "top-right tile is the last zone in row 0")
check(zone_of(0, c.GRID_H - 1) == (c.ZONES_Y - 1) * c.ZONES_X,
      "bottom-left tile starts the last zone row")
check(zone_of(c.GRID_W - 1, c.GRID_H - 1) == c.ZONES_X * c.ZONES_Y - 1,
      "bottom-right tile is the last zone")
check(g.zone_of(3, 5) == zone_of(3, 5), "Grid.zone_of must agree with zone_of()")

# Off-map tiles are rejected.
for bad in [(-1, 0), (0, -1), (c.GRID_W, 0), (0, c.GRID_H)]:
    try:
        zone_of(*bad)
        check(False, f"zone_of{bad} should raise")
    except ValueError:
        pass
    check(not g.in_bounds(*bad), f"{bad} should be out of bounds")

# Walls and resources carry an owner and cannot overlap anything.
check(g.set_resource(9, 12, 0), "placing a resource on an empty tile should work")
check(g.is_resource(9, 12) and g.resource_owner_at(9, 12) == 0, "resource owner wrong")
check(not g.set_wall(9, 12, 1), "wall must not go on a resource tile")
check(g.set_wall(5, 5, 0), "placing a wall on an empty tile should work")
check(g.is_wall(5, 5) and g.wall_owner_at(5, 5) == 0, "wall owner wrong")
check(not g.set_wall(5, 5, 1), "another village's wall must not overlap")
check(not g.set_resource(5, 5, 1), "resource must not go on a wall tile")
check(g.wall_owner_at(9, 12) == NO_OWNER, "resource tile has no wall owner")
check(g.walls_of(0) == [(5, 5)] and g.wall_count(0) == 1, "walls_of/wall_count wrong")
check(g.walls_of(1) == [] and g.wall_count(1) == 0, "village 1 has no walls yet")

# Neighbour helpers stay on the map.
check(len(g.neighbours4(0, 0)) == 2, "corner has 2 orthogonal neighbours")
check(len(g.neighbours8(0, 0)) == 3, "corner has 3 neighbours with diagonals")
check(len(g.neighbours4(10, 10)) == 4, "interior tile has 4 orthogonal neighbours")
check(len(g.neighbours8(10, 10)) == 8, "interior tile has 8 neighbours")

# Reset returns to a clean shared map.
g.reset()
check(g.tile_at(5, 5) == Tile.EMPTY and g.tile_at(9, 12) == Tile.EMPTY,
      "reset must clear walls and resources")
check(g.wall_count(0) == 0, "reset must clear wall ownership")

print("grid OK")
