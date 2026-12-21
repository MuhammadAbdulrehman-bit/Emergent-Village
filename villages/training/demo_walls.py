"""Scripted demo staging for wall building (NOT learned behaviour).

For presentation only: the worker first harvests, then places blocks
one at a time in random order on a ring around a 4x4 interior holding
its resource (blocks sit 2-3 tiles from the supply, never adjacent),
pausing to harvest between blocks, and closes the final gap last.
Labelled scripted wherever used; the trained policy is not doing this.
"""
from collections import deque

import numpy as np

import config
from villages.env import agents as ag
from villages.env.grid import DIRECTIONS

MOVE = {d: a for d, a in zip(DIRECTIONS, ag.MOVE_ACTIONS)}
BUILD = {d: a for d, a in zip(DIRECTIONS, ag.BUILD_ACTIONS)}


def ring_cells(resource, avoid=()):
    """Perimeter around a 4x4 interior containing the resource.

    Chooses the interior offset whose ring/interior avoids other
    agents/resources (an observer standing on the ring would block
    building and leave a leak)."""
    rx, ry = resource
    best = None
    for ox in (2, 1, 3, 0):
        for oy in (2, 1, 3, 0):
            x0 = min(max(rx - ox, 1), config.GRID_W - 6)
            y0 = min(max(ry - oy, 1), config.GRID_H - 6)
            cells = []
            for x in range(x0 - 1, x0 + 5):
                cells += [(x, y0 - 1), (x, y0 + 4)]
            for y in range(y0, y0 + 4):
                cells += [(x0 - 1, y), (x0 + 4, y)]
            interior = {(x, y) for x in range(x0, x0 + 4)
                        for y in range(y0, y0 + 4)}
            if resource not in interior:
                continue
            bad = sum(1 for a in avoid if a in cells or a in interior)
            if best is None or bad < best[0]:
                best = (bad, cells, (x0, y0))
    return best[1], best[2]


class DemoWallPlanner:
    def __init__(self, env, village, seed=0, harvest_between=14):
        self.village = village
        self.harvest_between = harvest_between
        resource = env.resources.position_of(village)
        avoid = [a.position for a in ag.active_agents(env.agents)
                 if a.role != "worker" or a.village != village]
        avoid += [env.resources.position_of(v)
                  for v in range(config.N_VILLAGES) if v != village]
        cells, self.interior = ring_cells(resource, avoid)
        rng = np.random.default_rng(seed + village)
        x0, y0 = self.interior
        corners = [(x0 - 1, y0 - 1), (x0 + 4, y0 - 1),
                   (x0 - 1, y0 + 4), (x0 + 4, y0 + 4)]
        sides = [c for c in cells if c not in corners]
        # Corners first (only buildable from outside), then random
        # scattered side blocks; the ring closes gradually.
        self.targets = ([corners[i] for i in rng.permutation(4)]
                        + [sides[i] for i in rng.permutation(len(sides))])
        self.built = 0
        self.since_build = harvest_between  # harvest first

    def _path_action(self, env, worker, goals):
        blocked = {a.position for a in ag.active_agents(env.agents)
                   if a is not worker}
        queue = deque([worker.position])
        parent = {worker.position: None}
        while queue:
            x, y = queue.popleft()
            if (x, y) in goals and (x, y) != worker.position:
                node = (x, y)
                while parent[node] != worker.position:
                    node = parent[node]
                return MOVE[(node[0] - worker.x, node[1] - worker.y)]
            for nx, ny in env.grid.neighbours4(x, y):
                if (nx, ny) in parent or (nx, ny) in blocked:
                    continue
                if env.grid.is_wall(nx, ny):
                    continue
                parent[(nx, ny)] = (x, y)
                queue.append((nx, ny))
        return ag.NO_OP

    def action(self, env):
        worker = ag.get_agent(env.agents, self.village, "worker")
        resource = env.resources.position_of(self.village)
        stock = env.resources.village_stock[self.village]
        # Drop targets already walled (by either village).
        resources = {env.resources.position_of(v)
                     for v in range(config.N_VILLAGES)}
        self.targets = [c for c in self.targets
                        if not env.grid.is_wall(*c)
                        and c not in resources]
        want_build = (self.targets and stock >= 1
                      and self.since_build >= self.harvest_between)
        if want_build:
            # Prefer building from inside the ring so the worker is
            # never sealed out; final gap closes from inside too.
            x0, y0 = self.interior
            inside = {(x, y) for x in range(x0, x0 + 4)
                      for y in range(y0, y0 + 4)}
            # Corners can only be built from outside; allow outside
            # stands early, require inside stands for the last blocks
            # so the worker is never sealed out.
            inside_only = len(self.targets) <= 8
            for cell in self.targets[:1]:
                for dx, dy in DIRECTIONS:
                    stand = (cell[0] - dx, cell[1] - dy)
                    if stand == worker.position and \
                            (stand in inside or not inside_only):
                        self.since_build = 0
                        self.built += 1
                        return BUILD[(dx, dy)]
            stands = set()
            for cell in self.targets[:1]:
                for dx, dy in DIRECTIONS:
                    stand = (cell[0] - dx, cell[1] - dy)
                    if stand in inside or not inside_only:
                        stands.add(stand)
            if worker.position in stands:
                # Adjacent target exists but handled above; move aside.
                pass
            return self._path_action(env, worker, stands)
        self.since_build += 1
        if worker.position == resource:
            return ag.HARVEST if env.resources.stock_of(
                self.village) > 0 else ag.NO_OP
        return self._path_action(env, worker, {resource})
