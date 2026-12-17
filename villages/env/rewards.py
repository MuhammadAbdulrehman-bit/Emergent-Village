"""Reward computation. Shared by both agents of a village.

Per step: R_STEP, plus R_HARVEST per unit harvested, R_WALL_CONNECTED per
connected wall tile placed, and R_TERRITORY_TILE per tile that became newly
enclosed. No other terms -- no extra reward shaping.
"""
import config
from villages.env.agents import agent_id


def village_reward(harvested=0, connected_walls=0, newly_enclosed=0,
                   wolf_catches=0):
    return (config.R_STEP
            + config.R_HARVEST * harvested
            + config.R_WALL_CONNECTED * connected_walls
            + config.R_TERRITORY_TILE * newly_enclosed
            + config.WOLF_PENALTY * wolf_catches)


def compute_rewards(events_by_village, enclosed_before, enclosed_after,
                    harvest_only=False):
    """Per-agent rewards for one step.

    events_by_village: {village: events dict from apply_worker_action}
    enclosed_before/after: {village: set of enclosed tiles}
    Both active agents of a village receive the same reward.
    """
    rewards = {}
    for village in range(config.N_VILLAGES):
        events = events_by_village.get(village, {})
        newly = len(enclosed_after[village] - enclosed_before[village])
        if harvest_only:
            # Curriculum stage "start": only the harvest term matters.
            reward = village_reward(harvested=events.get("harvested", 0))
        else:
            reward = village_reward(
                harvested=events.get("harvested", 0),
                connected_walls=1 if events.get("wall_connected") else 0,
                newly_enclosed=newly,
                wolf_catches=events.get("wolf_catches", 0),
            )
        for role in config.ROLES[:config.ACTIVE_AGENTS_PER_VILLAGE]:
            rewards[agent_id(village, role)] = reward
    return rewards
