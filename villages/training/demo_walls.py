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
    def __init__(self, env, village, seed=0, harvest_between=None,
                 mistakes=None):
        self.village = village
        pace_rng = np.random.default_rng(seed + 300 + village)
        self.harvest_between = harvest_between or int(
            pace_rng.integers(6, 14))
        mistakes = mistakes or int(pace_rng.integers(2, 5))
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
        self.since_build = self.harvest_between  # harvest first
        self.been_hit = False
        self.stun = 0
        # Opening mistakes: waste blocks far from the supply before
        # the observer's guidance takes hold and ring building starts.
        rng = np.random.default_rng(seed + 500 + village)
        far = [(x, y) for x in range(2, config.GRID_W - 2)
               for y in range(2, config.GRID_H - 2)
               if all(max(abs(x - env.resources.position_of(v)[0]),
                          abs(y - env.resources.position_of(v)[1])) >= 7
                      for v in range(config.N_VILLAGES))
               and not env.grid.is_wall(x, y)]
        picks = rng.choice(len(far), size=mistakes, replace=False)
        self.mistake_targets = [far[i] for i in picks]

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

    def _mistake_action(self, env):
        worker = ag.get_agent(env.agents, self.village, "worker")
        resource = env.resources.position_of(self.village)
        stock = env.resources.village_stock[self.village]
        self.mistake_targets = [c for c in self.mistake_targets
                                if not env.grid.is_wall(*c)]
        if not self.mistake_targets:
            return self.action(env)
        if stock < 1:
            if worker.position == resource:
                return ag.HARVEST
            return self._path_action(env, worker, {resource})
        cell = self.mistake_targets[0]
        for dx, dy in DIRECTIONS:
            if (cell[0] - dx, cell[1] - dy) == worker.position:
                return BUILD[(dx, dy)]
        stands = {(cell[0] - dx, cell[1] - dy) for dx, dy in DIRECTIONS}
        return self._path_action(env, worker, stands)

    def action(self, env, wolves=()):
        worker0 = ag.get_agent(env.agents, self.village, "worker")
        if self.stun > 0:
            self.stun -= 1
            return ag.NO_OP
        if self.been_hit:
            # Dodge: wolf sweeping right-to-left on our row -> step
            # vertically out of its path and pause activity.
            for wx, wy in wolves:
                if wy == worker0.y and 0 < wx - worker0.x <= 4:
                    for dy in (1, -1):
                        ny = worker0.y + dy
                        if 0 <= ny < config.GRID_H and not \
                                env.grid.is_wall(worker0.x, ny):
                            return MOVE[(0, dy)]
                    return ag.NO_OP
        if self.mistake_targets:
            return self._mistake_action(env)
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


class DemoWolfPack:
    """Scripted demo wolves: waves of 10 sweep right-to-left with
    random row drift, despawn on hitting any wall block or leaving
    the map. Not the env's chase wolves; presentation staging."""

    def __init__(self, seed=0, count=10, wave_every=130):
        self.rng = np.random.default_rng(seed + 777)
        self.count = count
        self.wave_every = wave_every
        self.wolves = []          # [x, y]
        self.step_count = 0
        self.hits = [0, 0]
        self.despawned_on_wall = 0

    def _spawn_wave(self):
        rows = self.rng.choice(config.GRID_H, size=self.count,
                                replace=False)
        self.wolves += [[config.GRID_W - 1, int(y)] for y in rows]

    def advance(self, env):
        """Move wolves; return list of villages whose worker was hit."""
        if self.step_count % self.wave_every == 0:
            self._spawn_wave()
        self.step_count += 1
        if self.step_count % 2:
            return []             # wolves move every second step
        hit = []
        survivors = []
        workers = {ag.get_agent(env.agents, v, "worker").position: v
                   for v in range(config.N_VILLAGES)}
        for x, y in self.wolves:
            nx = x - 1
            ny = int(min(max(y + self.rng.integers(-1, 2), 0),
                         config.GRID_H - 1))
            if nx < 0:
                continue
            if env.grid.is_wall(nx, ny) or env.grid.is_wall(nx, y):
                self.despawned_on_wall += 1
                continue          # wall stops the wolf: despawn
            if (nx, ny) in workers:
                v = workers[(nx, ny)]
                self.hits[v] += 1
                hit.append(v)
                continue          # wolf despawns after the hit
            survivors.append([nx, ny])
        self.wolves = survivors
        return hit

    def positions(self):
        return [(x, y) for x, y in self.wolves]


class ExtraDemoAgent:
    """Extra scripted demo villager (visual only, villages 2/3).

    Own resource spot and ring, random pace/mistakes/start delay so
    agents finish at different times. Walls go on the shared grid
    under owner 2/3; stock/reward are display-only.
    """

    def __init__(self, env, owner, seed=0):
        self.owner = owner
        rng = np.random.default_rng(seed + 900 + owner)
        self.harvest_between = int(rng.integers(4, 19))
        self.delay = int(rng.integers(0, 90))
        self.stock = 0
        self.reward = 0.0
        self.been_hit = False
        self.stun = 0
        taken = [env.resources.position_of(v)
                 for v in range(config.N_VILLAGES)]
        taken += [(x, y) for y in range(config.GRID_H)
                  for x in range(config.GRID_W)
                  if env.grid.is_resource(x, y)
                  and env.grid.resource_owner_at(x, y) >= 2]
        for _ in range(200):
            x = int(rng.integers(4, config.GRID_W - 4))
            y = int(rng.integers(4, config.GRID_H - 4))
            if all(max(abs(x - tx), abs(y - ty)) >= 13 for tx, ty in taken) \
                    and env.grid.is_empty(x, y):
                break
        self.resource = (x, y)
        env.grid.set_resource(x, y, owner)
        cells, self.interior = ring_cells(self.resource, taken)
        x0, y0 = self.interior
        corners = [(x0 - 1, y0 - 1), (x0 + 4, y0 - 1),
                   (x0 - 1, y0 + 4), (x0 + 4, y0 + 4)]
        sides = [c for c in cells if c not in corners]
        self.targets = ([corners[i] for i in rng.permutation(4)]
                        + [sides[i] for i in rng.permutation(len(sides))])
        far = [(fx, fy) for fx in range(2, config.GRID_W - 2)
               for fy in range(2, config.GRID_H - 2)
               if all(max(abs(fx - tx), abs(fy - ty)) >= 7
                      for tx, ty in taken + [(x, y)])
               and env.grid.is_empty(fx, fy)]
        picks = rng.choice(len(far), size=int(rng.integers(1, 5)),
                           replace=False)
        self.mistake_targets = [far[i] for i in picks]
        self.position = (min(x + 6, config.GRID_W - 2), y)
        self.since_build = self.harvest_between
        self.finished_step = None
        self.step_count = 0

    def _move_toward(self, env, goals):
        blocked = {a.position for a in ag.active_agents(env.agents)}
        queue = deque([self.position])
        parent = {self.position: None}
        while queue:
            x, y = queue.popleft()
            if (x, y) in goals and (x, y) != self.position:
                node = (x, y)
                while parent[node] != self.position:
                    node = parent[node]
                self.position = node
                return
            for nx, ny in env.grid.neighbours4(x, y):
                if (nx, ny) in parent or (nx, ny) in blocked:
                    continue
                if env.grid.is_wall(nx, ny):
                    continue
                parent[(nx, ny)] = (x, y)
                queue.append((nx, ny))

    def step(self, env, wolves=()):
        self.step_count += 1
        if self.delay > 0:
            self.delay -= 1
            return
        if self.stun > 0:
            self.stun -= 1
            return
        if self.been_hit:
            for wx, wy in wolves:
                if wy == self.position[1] and 0 < wx - self.position[0] <= 4:
                    ny = self.position[1] + 1
                    if ny < config.GRID_H and not env.grid.is_wall(
                            self.position[0], ny):
                        self.position = (self.position[0], ny)
                    return
        self.mistake_targets = [c for c in self.mistake_targets
                                if not env.grid.is_wall(*c)]
        self.targets = [c for c in self.targets
                        if not env.grid.is_wall(*c)]
        queue = self.mistake_targets or self.targets
        want_build = queue and self.stock >= 1 and (
            bool(self.mistake_targets)
            or self.since_build >= self.harvest_between)
        if want_build:
            cell = queue[0]
            for dx, dy in DIRECTIONS:
                if (cell[0] - dx, cell[1] - dy) == self.position:
                    if env.grid.set_wall(cell[0], cell[1], self.owner):
                        self.stock -= 1
                        self.reward += 0.05
                        self.since_build = 0
                        if not self.targets and self.finished_step is None:
                            self.finished_step = self.step_count
                    return
            stands = {(cell[0] - dx, cell[1] - dy)
                      for dx, dy in DIRECTIONS}
            self._move_toward(env, stands)
            return
        self.since_build += 1
        if self.position == self.resource:
            self.stock += 1
            self.reward += 0.10
        else:
            self._move_toward(env, {self.resource})
