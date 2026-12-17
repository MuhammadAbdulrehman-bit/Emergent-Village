"""TEST: Spawn distance range
SPEC: With spawn_min/spawn_max set (full stage, randomised layouts), every
worker spawns on a free in-map tile whose Chebyshev distance from its own
resource is between spawn_min and spawn_max inclusive, over many seeds.
"""
from _helpers import check
import config as c
from villages.env import agents as ag
from villages.env.environment import VillagesEnv

for spawn_min, spawn_max in [(5, 8), (8, 12), (3, 3), (10, 15)]:
    for seed in range(200):
        env = VillagesEnv(training=True, spawn_min=spawn_min,
                          spawn_max=spawn_max)
        env.reset(seed=seed)
        positions = []
        for v in range(c.N_VILLAGES):
            worker = ag.get_agent(env.agents, v, "worker")
            sx, sy = env.resources.position_of(v)
            dist = max(abs(worker.x - sx), abs(worker.y - sy))
            check(spawn_min <= dist <= spawn_max,
                  f"seed {seed} village {v}: spawn distance {dist} "
                  f"outside {spawn_min}..{spawn_max}")
            check(env.grid.in_bounds(worker.x, worker.y),
                  "worker spawned outside the map")
            check(env.grid.is_empty(worker.x, worker.y),
                  "worker spawned on a non-free tile")
            positions.append(worker.position)
        check(len(set(positions)) == len(positions),
              "workers must not share a tile")

# Invalid ranges are refused.
for bad in [(8, 5), (-1, 5)]:
    try:
        VillagesEnv(training=True, spawn_min=bad[0],
                    spawn_max=bad[1]).reset(seed=0)
        check(False, f"range {bad} must be refused")
    except ValueError:
        pass

print("spawn distance OK")
