"""TEST: Pygame render
SPEC: With SDL_VIDEODRIVER=dummy one frame of a fresh env draws without
error and does not change env state.
"""
import copy

import numpy as np

from _helpers import check
import config as c
from villages.env.environment import VillagesEnv
from villages.render.pygame_view import PygameView

env = VillagesEnv()
env.reset(seed=0)
# Put a wall down so the frame has something of every kind to draw.
env.grid.set_wall(5, 5, 0)
env.grid.set_wall(25, 25, 1)

tiles_before = env.grid.tiles.copy()
owners_before = env.grid.wall_owner.copy()
positions_before = [a.position for a in env.agents]
stock_before = list(env.resources.village_stock)
step_before = env.step_count

view = PygameView(env)
try:
    view.draw()
    check(view.screen.get_size() == (c.GRID_W * c.CELL_PX, c.GRID_H * c.CELL_PX),
          "window must be GRID_W x GRID_H cells")
finally:
    view.close()

check(np.array_equal(env.grid.tiles, tiles_before), "drawing must not change tiles")
check(np.array_equal(env.grid.wall_owner, owners_before),
      "drawing must not change wall ownership")
check([a.position for a in env.agents] == positions_before,
      "drawing must not move agents")
check(env.resources.village_stock == stock_before, "drawing must not change stock")
check(env.step_count == step_before, "drawing must not advance the env")

print("render OK")
