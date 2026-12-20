"""The environment: ties grid, resources, walls, agents, messages and
rewards together. Runs headless -- no pygame imports here.

reset(seed=None) returns observations for all ACTIVE agents.
step(actions) takes a dict keyed by agent id ("v0_observer", "v0_worker",
...) and returns observations, rewards, done, info. The episode ends at
MAX_STEPS. Same seed gives the same episode: one seeded generator drives
layout and spawning.

Wolves and trading are OFF in this phase; the hooks below are where they
will attach later.
"""
import numpy as np

import config
from villages.comms.messages import MessageChannel
from villages.env import agents as ag
from villages.env import rewards as reward_mod
from villages.env import walls
from villages.env.grid import Grid
from villages.env.resources import Resources
from villages.env import wolves as wolf_mod


class VillagesEnv:
    def __init__(self, training=False, wolves_enabled=None,
                 spawn_radius=None, harvest_only=False,
                 spawn_min=None, spawn_max=None,
                 msg_len=None, vocab_size=None, message_interval=None):
        self.spawn_radius = spawn_radius
        self.spawn_min = spawn_min
        self.spawn_max = spawn_max
        self.harvest_only = harvest_only
        self.training = training
        self.wolves_enabled = (config.WOLVES_ENABLED
                               if wolves_enabled is None else wolves_enabled)
        self.wolves = []
        self._rng = None
        self.grid = Grid()
        self.resources = Resources()
        self.agents = ag.make_agents()
        self.channels = [MessageChannel(msg_len, vocab_size,
                                       interval=message_interval)
                         for _ in range(config.N_VILLAGES)]
        self.step_count = 0
        self.done = False
        self._enclosed = {v: set() for v in range(config.N_VILLAGES)}

    def reset(self, seed=None):
        rng = np.random.default_rng(config.SEED if seed is None else seed)
        self._rng = rng
        self.grid.reset()
        self.resources.reset(self.grid, rng, training=self.training)
        self.agents = ag.make_agents()
        occupied = []
        for village in range(config.N_VILLAGES):
            active = [a for a in self.agents
                      if a.village == village and a.active]
            for agent in active:
                if (agent.role == "worker"
                        and self.spawn_min is not None
                        and self.spawn_max is not None):
                    # Worker spawns spawn_min..spawn_max tiles (Chebyshev)
                    # from its own resource, so it cannot simply see it.
                    spawns = self.resources.spawn_positions(
                        self.grid, village, 1, rng, occupied=occupied,
                        min_radius=self.spawn_min,
                        max_radius=self.spawn_max)
                else:
                    spawns = self.resources.spawn_positions(
                        self.grid, village, 1, rng, occupied=occupied,
                        radius=self.spawn_radius)
                agent.x, agent.y = spawns[0]
                occupied.append(spawns[0])
        workers = [a for a in self.agents if a.role == "worker"]
        self.wolves = (wolf_mod.spawn_wolves(self.grid, rng, workers)
                       if self.wolves_enabled else [])
        for channel in self.channels:
            channel.reset()
        self.step_count = 0
        self.done = False
        self._enclosed = {v: walls.enclosed_tiles(self.grid, v)
                          for v in range(config.N_VILLAGES)}
        return self._observations()

    def step(self, actions):
        if self.done:
            return self._observations(), self._zero_rewards(), True, self._info()
        # Observers first: a message offered this step is what the worker
        # receives this step, if the send interval allows it.
        for village in range(config.N_VILLAGES):
            observer = ag.get_agent(self.agents, village, "observer")
            if observer.id in actions:
                self.channels[village].send(self.step_count,
                                            actions[observer.id])
        events = {}
        for village in range(config.N_VILLAGES):
            worker = ag.get_agent(self.agents, village, "worker")
            events[village] = ag.apply_worker_action(
                self.grid, self.resources, self.agents, worker,
                actions.get(worker.id, ag.NO_OP))
        self._wolves_step(events)
        self._trade_hook()
        self.step_count += 1
        self.resources.regrow(self.step_count)
        # Enclosure can only change when a wall is placed; skip the flood
        # fill on other steps (it is the expensive part of a step).
        if any(events[v]["wall_placed"] for v in range(config.N_VILLAGES)):
            enclosed_after = {v: walls.enclosed_tiles(self.grid, v)
                              for v in range(config.N_VILLAGES)}
        else:
            enclosed_after = self._enclosed
        rewards = reward_mod.compute_rewards(
            events, self._enclosed, enclosed_after,
            harvest_only=self.harvest_only)
        self._enclosed = enclosed_after
        self.done = self.step_count >= config.MAX_STEPS
        return self._observations(), rewards, self.done, self._info()

    def _observations(self):
        obs = {}
        for agent in ag.active_agents(self.agents):
            if agent.role == "observer":
                obs[agent.id] = ag.observer_observation(
                    self.grid, self.resources, self.agents, agent.village,
                    self.channels[agent.village].last_message,
                    self.step_count, wolves=self.wolves)
            elif agent.role == "worker":
                obs[agent.id] = ag.worker_observation(
                    self.grid, self.resources, self.agents, agent,
                    self.channels[agent.village].last_message,
                    wolves=self.wolves,
                    steps_since_message=self.channels[agent.village]
                    .steps_since_last(self.step_count))
        return obs

    def _zero_rewards(self):
        return {a.id: 0.0 for a in ag.active_agents(self.agents)}

    def _info(self):
        return {
            "step": self.step_count,
            "village_stock": list(self.resources.village_stock),
            "spot_stock": [self.resources.stock_of(v)
                           for v in range(config.N_VILLAGES)],
            "enclosed_count": [len(self._enclosed[v])
                               for v in range(config.N_VILLAGES)],
            "wall_count": [self.grid.wall_count(v)
                           for v in range(config.N_VILLAGES)],
            "last_message": [self.channels[v].last_message.copy()
                             for v in range(config.N_VILLAGES)],
            "wolves": [w.position for w in self.wolves],
        }

    def _wolves_step(self, events):
        if not self.wolves_enabled or not self.wolves:
            return
        workers = [a for a in self.agents if a.role == "worker"]
        for worker in wolf_mod.move_wolves(self.grid, self.wolves, workers):
            events[worker.village]["wolf_catches"] = \
                events[worker.village].get("wolf_catches", 0) + 1
            occupied = [a.position for a in ag.active_agents(self.agents)
                        if a is not worker]
            (worker.x, worker.y), = self.resources.spawn_positions(
                self.grid, worker.village, 1, self._rng, occupied=occupied)

    def _trade_hook(self):
        if config.TRADE_ENABLED:
            raise NotImplementedError("trading is a later phase")
