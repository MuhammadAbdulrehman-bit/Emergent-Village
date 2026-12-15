"""Tile storage, zone mapping and coordinate helpers.

One full square map shared by everyone: there are no preassigned village
regions. A village's territory is whatever it walls off (see walls.py).

Coordinates are (x, y) with the origin at the top-left. Arrays are indexed
[y, x] so they line up with image/screen rows.
"""
from enum import IntEnum

import numpy as np

import config


class Tile(IntEnum):
    EMPTY = 0
    RESOURCE = 1
    WALL = 2


NO_OWNER = -1

# (dx, dy): up, down, left, right -- matches the worker action order.
DIRECTIONS = ((0, -1), (0, 1), (-1, 0), (1, 0))


def zone_of(x, y):
    """Zone id for a tile. Analysis/logging only; never given to the worker."""
    if not (0 <= x < config.GRID_W and 0 <= y < config.GRID_H):
        raise ValueError(f"tile ({x}, {y}) is off the map")
    zone_w = config.GRID_W // config.ZONES_X
    zone_h = config.GRID_H // config.ZONES_Y
    return (y // zone_h) * config.ZONES_X + (x // zone_w)


class Grid:
    """The shared map: tile types plus wall/resource ownership per tile."""

    def __init__(self, width=config.GRID_W, height=config.GRID_H):
        self.width = width
        self.height = height
        self.tiles = np.zeros((height, width), dtype=np.int8)
        self.wall_owner = np.full((height, width), NO_OWNER, dtype=np.int8)
        self.resource_owner = np.full((height, width), NO_OWNER, dtype=np.int8)

    def reset(self):
        self.tiles.fill(Tile.EMPTY)
        self.wall_owner.fill(NO_OWNER)
        self.resource_owner.fill(NO_OWNER)

    def in_bounds(self, x, y):
        return 0 <= x < self.width and 0 <= y < self.height

    def _require_in_bounds(self, x, y):
        if not self.in_bounds(x, y):
            raise ValueError(f"tile ({x}, {y}) is off the map")

    def tile_at(self, x, y):
        self._require_in_bounds(x, y)
        return Tile(self.tiles[y, x])

    def is_empty(self, x, y):
        return self.in_bounds(x, y) and self.tiles[y, x] == Tile.EMPTY

    def is_wall(self, x, y):
        return self.in_bounds(x, y) and self.tiles[y, x] == Tile.WALL

    def is_resource(self, x, y):
        return self.in_bounds(x, y) and self.tiles[y, x] == Tile.RESOURCE

    def wall_owner_at(self, x, y):
        """Village id owning the wall at (x, y), or NO_OWNER."""
        if not self.is_wall(x, y):
            return NO_OWNER
        return int(self.wall_owner[y, x])

    def resource_owner_at(self, x, y):
        """Village id owning the resource spot at (x, y), or NO_OWNER."""
        if not self.is_resource(x, y):
            return NO_OWNER
        return int(self.resource_owner[y, x])

    def set_resource(self, x, y, village):
        """Mark (x, y) as village's resource spot. Only on an empty tile."""
        self._require_in_bounds(x, y)
        if self.tiles[y, x] != Tile.EMPTY:
            return False
        self.tiles[y, x] = Tile.RESOURCE
        self.resource_owner[y, x] = village
        return True

    def set_wall(self, x, y, village):
        """Place village's wall on (x, y). Only on an empty tile, so walls of
        different villages can never overlap or sit on a resource spot."""
        self._require_in_bounds(x, y)
        if self.tiles[y, x] != Tile.EMPTY:
            return False
        self.tiles[y, x] = Tile.WALL
        self.wall_owner[y, x] = village
        return True

    def clear(self, x, y):
        self._require_in_bounds(x, y)
        self.tiles[y, x] = Tile.EMPTY
        self.wall_owner[y, x] = NO_OWNER
        self.resource_owner[y, x] = NO_OWNER

    def walls_of(self, village):
        """All (x, y) wall tiles owned by village."""
        ys, xs = np.nonzero((self.tiles == Tile.WALL) & (self.wall_owner == village))
        return list(zip(xs.tolist(), ys.tolist()))

    def wall_count(self, village):
        return int(np.count_nonzero(
            (self.tiles == Tile.WALL) & (self.wall_owner == village)))

    def neighbours4(self, x, y):
        """In-bounds orthogonal neighbours of (x, y)."""
        return [(x + dx, y + dy) for dx, dy in DIRECTIONS
                if self.in_bounds(x + dx, y + dy)]

    def neighbours8(self, x, y):
        """In-bounds neighbours of (x, y), diagonals included."""
        result = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                if self.in_bounds(x + dx, y + dy):
                    result.append((x + dx, y + dy))
        return result

    def zone_of(self, x, y):
        return zone_of(x, y)
