"""Resource spots, stock, regrowth and random layout.

Village i owns resource type RESOURCES[i], with one spot tile per village.
Evaluation/demo uses the fixed RESOURCE_POSITIONS; in training (when
RANDOMIZE_RESOURCES_IN_TRAINING is on) positions are re-drawn every episode
with MIN_RESOURCE_DISTANCE between spots and EDGE_MARGIN from the edge.

All randomness comes from the single seeded generator passed in by the
environment -- never global random -- so the same seed gives the same episode.
"""
from dataclasses import dataclass

import config


@dataclass
class ResourceSpot:
    village: int
    resource_type: str
    x: int
    y: int
    stock: int


def _chebyshev(a, b):
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


class Resources:
    """The villages' resource spots plus each village's harvested stock."""

    def __init__(self):
        self.spots = []          # one ResourceSpot per village, index = village
        self.village_stock = [0] * config.N_VILLAGES

    def reset(self, grid, rng, training=False):
        """Place the spots on a fresh grid and refill all stock.

        training=True re-draws positions (if config allows); otherwise the
        fixed RESOURCE_POSITIONS layout is used.
        """
        if training and config.RANDOMIZE_RESOURCES_IN_TRAINING:
            positions = self._random_positions(rng)
        else:
            positions = [config.RESOURCE_POSITIONS[config.RESOURCES[v]]
                         for v in range(config.N_VILLAGES)]
        self.spots = []
        for village, (x, y) in enumerate(positions):
            if not grid.set_resource(x, y, village):
                raise ValueError(f"resource spot ({x}, {y}) is not on an empty tile")
            self.spots.append(ResourceSpot(
                village=village,
                resource_type=config.RESOURCES[village],
                x=x, y=y,
                stock=config.RESOURCE_STOCK,
            ))
        self.village_stock = [0] * config.N_VILLAGES
        return self.spots

    def _random_positions(self, rng):
        positions = []
        while len(positions) < config.N_VILLAGES:
            x = int(rng.integers(config.EDGE_MARGIN,
                                 config.GRID_W - config.EDGE_MARGIN))
            y = int(rng.integers(config.EDGE_MARGIN,
                                 config.GRID_H - config.EDGE_MARGIN))
            if all(_chebyshev((x, y), other) >= config.MIN_RESOURCE_DISTANCE
                   for other in positions):
                positions.append((x, y))
        return positions

    def position_of(self, village):
        spot = self.spots[village]
        return spot.x, spot.y

    def stock_of(self, village):
        """Units left in village's spot."""
        return self.spots[village].stock

    def spot_at(self, x, y):
        """The spot on tile (x, y), or None."""
        for spot in self.spots:
            if spot.x == x and spot.y == y:
                return spot
        return None

    def harvest(self, village, x, y):
        """Take 1 unit from village's own spot into its village stock.

        Only works standing on that village's spot tile with stock left.
        Returns True if a unit was harvested.
        """
        spot = self.spots[village]
        if (x, y) != (spot.x, spot.y) or spot.stock <= 0:
            return False
        spot.stock -= 1
        self.village_stock[village] += 1
        return True

    def spend(self, village, amount):
        """Pay amount from village stock (e.g. WALL_COST to build)."""
        if self.village_stock[village] < amount:
            return False
        self.village_stock[village] -= amount
        return True

    def regrow(self, step):
        """+1 stock per spot every RESOURCE_REGROW_EVERY steps, capped."""
        if step <= 0 or step % config.RESOURCE_REGROW_EVERY != 0:
            return
        for spot in self.spots:
            spot.stock = min(config.RESOURCE_STOCK, spot.stock + 1)

    def spawn_positions(self, grid, village, count, rng, occupied=(),
                        radius=None, min_radius=0, max_radius=None):
        """count distinct free tiles whose Chebyshev distance from the
        village's spot is between min_radius and max_radius inclusive
        (defaults: within SPAWN_RADIUS, as before).

        Free means empty on the grid (no wall, no resource spot), inside
        the map, and not in occupied, so agents never share a tile.
        """
        if max_radius is None:
            max_radius = config.SPAWN_RADIUS if radius is None else radius
        if not 0 <= min_radius <= max_radius:
            raise ValueError(
                f"need 0 <= spawn-min <= spawn-max, got "
                f"{min_radius}..{max_radius}")
        sx, sy = self.position_of(village)
        taken = set(occupied)
        candidates = [
            (x, y)
            for y in range(sy - max_radius, sy + max_radius + 1)
            for x in range(sx - max_radius, sx + max_radius + 1)
            if min_radius <= max(abs(x - sx), abs(y - sy)) <= max_radius
            and grid.is_empty(x, y) and (x, y) not in taken
        ]
        if len(candidates) < count:
            raise ValueError(
                f"only {len(candidates)} free spawn tiles for village {village}, "
                f"need {count}")
        order = rng.permutation(len(candidates))
        return [candidates[i] for i in order[:count]]
