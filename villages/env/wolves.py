"""Wolves (later phase, off unless WOLVES_ENABLED).

Wolves spawn on free tiles away from the workers, chase the nearest worker
one tile per step along a shortest path that cannot pass walls, and catch
a worker by landing on its tile. The environment applies WOLF_PENALTY to
that village and respawns the worker near its resource spot.
"""
from collections import deque
from dataclasses import dataclass

import config


@dataclass
class Wolf:
    x: int
    y: int

    @property
    def position(self):
        return self.x, self.y


def spawn_wolves(grid, rng, workers, count=config.N_WOLVES):
    candidates = [
        (x, y)
        for y in range(grid.height) for x in range(grid.width)
        if grid.is_empty(x, y)
        and all(max(abs(x - w.x), abs(y - w.y))
                >= config.WOLF_SPAWN_MIN_DISTANCE for w in workers)
    ]
    if len(candidates) < count:
        raise ValueError("not enough free tiles to spawn wolves")
    order = rng.permutation(len(candidates))
    return [Wolf(*candidates[i]) for i in order[:count]]


def _next_step(grid, start, goal):
    """First tile on a shortest wall-avoiding path from start to goal."""
    if start == goal:
        return start
    queue = deque([start])
    parent = {start: None}
    while queue:
        x, y = queue.popleft()
        for nx, ny in grid.neighbours4(x, y):
            if (nx, ny) in parent or grid.is_wall(nx, ny):
                continue
            parent[(nx, ny)] = (x, y)
            if (nx, ny) == goal:
                node = (nx, ny)
                while parent[node] != start:
                    node = parent[node]
                return node
            queue.append((nx, ny))
    return start   # goal unreachable (walled in): stay put


def move_wolves(grid, wolves, workers):
    """Move each wolf one tile toward its nearest worker.
    Returns the list of workers caught this step."""
    caught = []
    for wolf in wolves:
        target = min(workers, key=lambda w: max(abs(w.x - wolf.x),
                                                abs(w.y - wolf.y)))
        wolf.x, wolf.y = _next_step(grid, wolf.position, target.position)
        for worker in workers:
            if worker.position == wolf.position and worker not in caught:
                caught.append(worker)
    return caught
