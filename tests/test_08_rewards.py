"""TEST: Rewards
SPEC: Harvest, connected wall tile, enclosed tiles and step cost match
config.py; both agents of a village get the same reward.
"""
from _helpers import check
import config as c
from villages.env import rewards

# Each term matches config.py exactly, and nothing else is added.
check(rewards.village_reward() == c.R_STEP, "quiet step is exactly R_STEP")
check(rewards.village_reward(harvested=1) == c.R_STEP + c.R_HARVEST,
      "harvest term must match R_HARVEST")
check(rewards.village_reward(connected_walls=1) == c.R_STEP + c.R_WALL_CONNECTED,
      "connected wall term must match R_WALL_CONNECTED")
check(rewards.village_reward(newly_enclosed=9) == c.R_STEP + 9 * c.R_TERRITORY_TILE,
      "territory term must match R_TERRITORY_TILE per tile")
check(rewards.village_reward(harvested=1, connected_walls=1, newly_enclosed=9)
      == c.R_STEP + c.R_HARVEST + c.R_WALL_CONNECTED + 9 * c.R_TERRITORY_TILE,
      "terms must add up with no extra shaping")

# Both agents of a village get the same reward; villages are independent.
events = {0: {"harvested": 1, "wall_connected": True},
          1: {"harvested": 0, "wall_connected": False}}
before = {0: set(), 1: {(1, 1), (2, 2)}}
after = {0: {(5, 5), (6, 6), (7, 7)}, 1: {(1, 1), (2, 2)}}
r = rewards.compute_rewards(events, before, after)
check(set(r) == {"v0_observer", "v0_worker", "v1_observer", "v1_worker"},
      "rewards only for active agents, keyed by agent id")
check(r["v0_observer"] == r["v0_worker"], "village 0 agents must share the reward")
check(r["v1_observer"] == r["v1_worker"], "village 1 agents must share the reward")
check(r["v0_worker"] == c.R_STEP + c.R_HARVEST + c.R_WALL_CONNECTED
      + 3 * c.R_TERRITORY_TILE, "newly enclosed tiles must be rewarded")
check(r["v1_worker"] == c.R_STEP, "no events and no new territory is just R_STEP")

# Territory already enclosed last step is not rewarded again; losing
# enclosure is not penalised beyond the step cost.
r = rewards.compute_rewards({0: {}, 1: {}},
                            {0: {(5, 5)}, 1: set()},
                            {0: {(5, 5)}, 1: set()})
check(r["v0_worker"] == c.R_STEP, "old territory must not be rewarded twice")
r = rewards.compute_rewards({0: {}, 1: {}},
                            {0: {(5, 5), (6, 6)}, 1: set()},
                            {0: set(), 1: set()})
check(r["v0_worker"] == c.R_STEP, "lost territory adds no penalty term")

# An unconnected wall earns no wall term.
r = rewards.compute_rewards(
    {0: {"harvested": 0, "wall_placed": True, "wall_connected": False}, 1: {}},
    {0: set(), 1: set()}, {0: set(), 1: set()})
check(r["v0_worker"] == c.R_STEP, "unconnected wall must earn no wall reward")

print("rewards OK")
