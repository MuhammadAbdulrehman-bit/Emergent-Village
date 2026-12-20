"""Agent state, per-role observations and action spaces.

Each village has AGENT_SLOTS_PER_VILLAGE slots indexed by ROLES
(observer, worker, trader). Only the first ACTIVE_AGENTS_PER_VILLAGE are
active; the trader slot exists but stays inactive -- no actions, no
observations -- and nothing here breaks when it is activated later.

Hard rules: the observer's only action is sending a message (it has no
move/harvest/build), and the worker never sees the full map or a zone id --
only a (2*WORKER_VIEW_RADIUS+1)^2 patch, its own coordinates, the latest
message from its observer, and the village stock.
"""
from dataclasses import dataclass

import numpy as np

import config
from villages.env.grid import DIRECTIONS

# Worker actions: 0 no-op, 1-4 move, 5 harvest, 6-9 build.
# Direction order matches grid.DIRECTIONS: up, down, left, right.
NO_OP = 0
MOVE_ACTIONS = (1, 2, 3, 4)
HARVEST = 5
BUILD_ACTIONS = (6, 7, 8, 9)
N_WORKER_ACTIONS = 10


def agent_id(village, role):
    return f"v{village}_{role}"


@dataclass
class Agent:
    village: int
    role: str
    slot: int
    active: bool
    x: int = None
    y: int = None

    @property
    def id(self):
        return agent_id(self.village, self.role)

    @property
    def position(self):
        return None if self.x is None else (self.x, self.y)


def make_agents():
    """All slots for all villages; only the first ACTIVE_AGENTS_PER_VILLAGE
    slots per village are active."""
    agents = []
    for village in range(config.N_VILLAGES):
        for slot, role in enumerate(config.ROLES):
            agents.append(Agent(
                village=village, role=role, slot=slot,
                active=slot < config.ACTIVE_AGENTS_PER_VILLAGE))
    return agents


def active_agents(agents):
    return [a for a in agents if a.active]


def get_agent(agents, village, role):
    for a in agents:
        if a.village == village and a.role == role:
            return a
    raise KeyError(agent_id(village, role))


def observer_observation(grid, resources, agents, village, last_message, step, wolves=()):
    """Full map as channels, plus the observer's last message and step.

    Channels: own walls, other village's walls, resource stock (normalised
    by RESOURCE_STOCK at each spot tile), worker positions.
    """
    channels = np.zeros((5, grid.height, grid.width), dtype=np.float32)
    for v in range(config.N_VILLAGES):
        channel = 0 if v == village else 1
        for (x, y) in grid.walls_of(v):
            channels[channel, y, x] = 1.0
        spot = resources.spots[v]
        channels[2, spot.y, spot.x] = spot.stock / config.RESOURCE_STOCK
    for a in active_agents(agents):
        if a.role == "worker" and a.position is not None:
            channels[3, a.y, a.x] = 1.0
    for wolf in wolves:
        channels[4, wolf.y, wolf.x] = 1.0
    return {
        "map": channels,
        "last_message": np.asarray(last_message, dtype=np.int64),
        "step": np.array([step / config.MAX_STEPS], dtype=np.float32),
    }


def worker_observation(grid, resources, agents, agent, message, wolves=(),
                       steps_since_message=0):
    """Local patch, own normalised coordinates, latest message, stock.

    Patch channels: own walls, other village's walls, resource stock
    (normalised), other agents, out of bounds. The worker never receives
    the full map or a zone id.
    """
    radius = config.WORKER_VIEW_RADIUS
    size = 2 * radius + 1
    patch = np.zeros((6, size, size), dtype=np.float32)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            x, y = agent.x + dx, agent.y + dy
            py, px = dy + radius, dx + radius
            if not grid.in_bounds(x, y):
                patch[4, py, px] = 1.0
                continue
            owner = grid.wall_owner_at(x, y)
            if owner == agent.village:
                patch[0, py, px] = 1.0
            elif owner != -1:
                patch[1, py, px] = 1.0
            spot = resources.spot_at(x, y)
            if spot is not None:
                patch[2, py, px] = spot.stock / config.RESOURCE_STOCK
    for wolf in wolves:
        dx, dy = wolf.x - agent.x, wolf.y - agent.y
        if abs(dx) <= radius and abs(dy) <= radius:
            patch[5, dy + radius, dx + radius] = 1.0
    for other in active_agents(agents):
        if other is agent or other.position is None:
            continue
        dx, dy = other.x - agent.x, other.y - agent.y
        if abs(dx) <= radius and abs(dy) <= radius:
            patch[3, dy + radius, dx + radius] = 1.0
    return {
        "patch": patch,
        "position": np.array([agent.x / (config.GRID_W - 1),
                              agent.y / (config.GRID_H - 1)], dtype=np.float32),
        "message": np.asarray(message, dtype=np.int64),
        "steps_since_message": np.array(
            [min(steps_since_message, config.MESSAGE_INTERVAL)
             / config.MESSAGE_INTERVAL], dtype=np.float32),
        "village_stock": np.array(
            [resources.village_stock[agent.village] / config.RESOURCE_STOCK],
            dtype=np.float32),
    }


def apply_worker_action(grid, resources, agents, agent, action):
    """Execute one worker action; return what happened this step.

    Invalid actions (wrong role, unknown action id) do nothing. Moving into
    a wall, the map edge or another agent leaves the worker where it is.
    Events: harvested (0/1), wall_placed, wall_connected, moved.
    """
    from villages.env import walls

    events = {"harvested": 0, "wall_placed": False,
              "wall_connected": False, "moved": False}
    if agent.role != "worker" or not agent.active:
        return events
    if not isinstance(action, (int, np.integer)) or isinstance(action, bool):
        return events
    occupied = [a.position for a in active_agents(agents)
                if a is not agent and a.position is not None]
    if action in MOVE_ACTIONS:
        dx, dy = DIRECTIONS[action - MOVE_ACTIONS[0]]
        nx, ny = agent.x + dx, agent.y + dy
        if not walls.is_blocked(grid, nx, ny) and (nx, ny) not in occupied:
            agent.x, agent.y = nx, ny
            events["moved"] = True
    elif action == HARVEST:
        if resources.harvest(agent.village, agent.x, agent.y):
            events["harvested"] = 1
    elif action in BUILD_ACTIONS:
        dx, dy = DIRECTIONS[action - BUILD_ACTIONS[0]]
        nx, ny = agent.x + dx, agent.y + dy
        if walls.place_wall(grid, resources, agent.village, nx, ny,
                            occupied=occupied):
            events["wall_placed"] = True
            events["wall_connected"] = walls.is_connected(
                grid, agent.village, nx, ny)
    return events
