"""Wall placement rules and territory (enclosure) logic.

A wall costs WALL_COST from the village stock and can only go on an empty,
unoccupied tile -- so walls of different villages can never overlap, and no
wall can sit on a resource spot. Walls block movement.

Territory: a tile is enclosed for village v if it cannot be reached from the
open map without crossing v's walls. Computed by flood fill from the map
border, treating only v's walls (and the map edge) as blocking; other
villages' walls and resource tiles do not block the fill.
"""
from collections import deque

import config


def can_place(grid, resources, village, x, y, occupied=()):
    """True if village may build a wall on (x, y) right now."""
    return (grid.is_empty(x, y)
            and (x, y) not in occupied
            and resources.village_stock[village] >= config.WALL_COST)


def place_wall(grid, resources, village, x, y, occupied=()):
    """Build village's wall on (x, y), paying WALL_COST. Returns success."""
    if not can_place(grid, resources, village, x, y, occupied):
        return False
    if not grid.set_wall(x, y, village):
        return False
    resources.spend(village, config.WALL_COST)
    return True


def is_blocked(grid, x, y):
    """True if an agent cannot walk onto (x, y): a wall, or off the map."""
    return not grid.in_bounds(x, y) or grid.is_wall(x, y)


def is_connected(grid, village, x, y):
    """True if a wall at (x, y) touches (8-neighbourhood) another wall of
    the same village or the map edge."""
    if x == 0 or y == 0 or x == grid.width - 1 or y == grid.height - 1:
        return True
    return any(grid.wall_owner_at(nx, ny) == village
               for nx, ny in grid.neighbours8(x, y))


def enclosed_tiles(grid, village):
    """Set of (x, y) tiles enclosed by village's walls.

    Flood fill from every border tile that is not one of village's walls,
    moving 4-directionally through anything except village's walls. Tiles
    never reached -- and not village's own wall tiles -- are enclosed.
    """
    reached = set()
    queue = deque()
    border = ([(x, 0) for x in range(grid.width)]
              + [(x, grid.height - 1) for x in range(grid.width)]
              + [(0, y) for y in range(grid.height)]
              + [(grid.width - 1, y) for y in range(grid.height)])
    for tile in border:
        if tile not in reached and grid.wall_owner_at(*tile) != village:
            reached.add(tile)
            queue.append(tile)
    while queue:
        x, y = queue.popleft()
        for nx, ny in grid.neighbours4(x, y):
            if (nx, ny) not in reached and grid.wall_owner_at(nx, ny) != village:
                reached.add((nx, ny))
                queue.append((nx, ny))
    return {(x, y)
            for y in range(grid.height)
            for x in range(grid.width)
            if (x, y) not in reached and grid.wall_owner_at(x, y) != village}


def enclosed_count(grid, village):
    return len(enclosed_tiles(grid, village))
