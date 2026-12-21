"""TEST: scripted demo wall staging
SPEC: blocks placed gradually in random order on a ring 2-3 tiles from
the supply, enclosing a 4x4 interior by episode end; labelled scripted.
"""
from _helpers import check
from villages.env.environment import VillagesEnv
from villages.training.demo_walls import DemoWallPlanner, ring_cells

cells, interior = ring_cells((16, 16))
check(len(cells) == 20, "4x4 interior ring must have 20 cells")
check(all(max(abs(x - 16), abs(y - 16)) >= 2 for x, y in cells),
      "blocks must not sit adjacent to the supply")

for seed in (1000, 2026, 777, 4242, 9001):
    env = VillagesEnv(training=True, spawn_min=5, spawn_max=10,
                      message_interval=1)
    env.reset(seed=seed)
    planners = [DemoWallPlanner(env, v, seed) for v in range(2)]
    walls_at_100 = None
    for step in range(500):
        _, _, _, info = env.step(
            {f"v{v}_worker": planners[v].action(env) for v in range(2)})
        if step == 100:
            walls_at_100 = list(info["wall_count"])
    check(all(w <= 8 for w in walls_at_100),
          f"seed {seed}: walls must appear gradually, {walls_at_100} at 100")
    check(info["wall_count"] == [20, 20]
          and info["enclosed_count"] == [16, 16],
          f"seed {seed}: ring must enclose 4x4=16, got {info}")
    check(all(s > 20 for s in info["village_stock"]),
          f"seed {seed}: worker must keep harvesting, {info}")

print("demo walls OK")
