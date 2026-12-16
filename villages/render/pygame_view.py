"""Pygame viewer: resources, both villages' agents, village-coloured walls.

Drawing only -- reads env state, never changes it. This is the only place
pygame is imported; the environment itself runs headless.
"""
import pygame

import config

BACKGROUND = (24, 26, 32)
GRID_LINE = (44, 48, 58)
RESOURCE_COLOURS = {"wood": (46, 160, 67), "stone": (140, 148, 158)}
VILLAGE_COLOURS = [(230, 126, 34), (52, 120, 246)]   # village 0 orange, 1 blue
OBSERVER_RING = (240, 240, 240)
WOLF_COLOUR = (200, 30, 30)


class PygameView:
    def __init__(self, env, cell_px=config.CELL_PX, caption="Emergent Villages"):
        self.env = env
        self.cell_px = cell_px
        pygame.init()
        self.screen = pygame.display.set_mode(
            (config.GRID_W * cell_px, config.GRID_H * cell_px))
        pygame.display.set_caption(caption)

    def draw(self):
        env, cell = self.env, self.cell_px
        self.screen.fill(BACKGROUND)
        for x in range(config.GRID_W):
            pygame.draw.line(self.screen, GRID_LINE,
                             (x * cell, 0), (x * cell, config.GRID_H * cell))
        for y in range(config.GRID_H):
            pygame.draw.line(self.screen, GRID_LINE,
                             (0, y * cell), (config.GRID_W * cell, y * cell))
        # Resource spots.
        for spot in env.resources.spots:
            colour = RESOURCE_COLOURS.get(spot.resource_type, (200, 200, 200))
            pygame.draw.rect(self.screen, colour,
                             (spot.x * cell, spot.y * cell, cell, cell))
        # Walls, coloured by village.
        for village in range(config.N_VILLAGES):
            for (x, y) in env.grid.walls_of(village):
                pygame.draw.rect(self.screen, VILLAGE_COLOURS[village],
                                 (x * cell, y * cell, cell, cell))
        # Wolves: dark red squares (only when wolves are enabled).
        for wolf in getattr(env, "wolves", []):
            pygame.draw.rect(self.screen, WOLF_COLOUR,
                             (wolf.x * cell + cell // 4, wolf.y * cell + cell // 4,
                              cell // 2, cell // 2))
        # Agents: worker filled circle, observer ringed circle.
        for agent in env.agents:
            if not agent.active or agent.position is None:
                continue
            centre = (agent.x * cell + cell // 2, agent.y * cell + cell // 2)
            pygame.draw.circle(self.screen, VILLAGE_COLOURS[agent.village],
                               centre, cell // 3)
            if agent.role == "observer":
                pygame.draw.circle(self.screen, OBSERVER_RING,
                                   centre, cell // 3, width=2)
        pygame.display.flip()

    def close(self):
        pygame.quit()
