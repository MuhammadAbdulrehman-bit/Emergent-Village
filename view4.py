#!/usr/bin/env python3
"""4 villages: a scripted observer gives orders, each worker LEARNS to follow them.
Keep this file next to view.py, then run:  python view4.py
Keys: TAB learning tab | Space pause | Up/Down speed | N new episode | C forget learning
"""
import random
import pygame
import view as V

V.VILLAGE_COLORS[:] = [(255, 150, 40), (170, 100, 245), (60, 200, 110), (50, 160, 255)]
NAMES = V.VILLAGE_NAMES
ORDERS = ["UP", "DOWN", "LEFT", "RIGHT"]
MOVES = [(0, -1), (0, 1), (-1, 0), (1, 0)]
RATES = [.20, .14, .10, .07]      # learning rate per agent, so curves differ


class Village:
    def __init__(self, i):
        self.i = i
        self.ox, self.oy = (i % 2) * 16, (i // 2) * 16
        self.forget()

    def forget(self):
        self.q = [[0.0] * 4 for _ in range(4)]   # q[order][move]
        self.updates = 0
        self.recent, self.curve = [], [0.0]      # kept across episodes

    def reset(self, rng):
        ox, oy = self.ox, self.oy
        self.res = (ox + 3, oy + 3)
        self.pos = (ox + rng.randint(2, 13), oy + rng.randint(2, 13))
        a, b = range(7, 13), range(8, 12)
        self.todo = ([(ox + x, oy + 7) for x in a] + [(ox + 12, oy + y) for y in b]
                     + [(ox + x, oy + 12) for x in reversed(a)]
                     + [(ox + 7, oy + y) for y in reversed(b)])
        self.walls, self.wood, self.reward, self.order = set(), 0, 0.0, None

    @property
    def accuracy(self):
        return self.curve[-1]

    def step(self, rng):
        if not self.todo:
            self.order = None
            return
        if self.wood == 0 and self.pos != self.res:
            goal = self.res
        elif self.wood == 0:
            self.wood = 4
            goal = self.todo[0]
        else:
            goal = self.todo[0]
        dx, dy = goal[0] - self.pos[0], goal[1] - self.pos[1]
        if dx or dy:
            # observer: scripted order
            o = (3 if dx > 0 else 2) if abs(dx) >= abs(dy) and dx else (1 if dy > 0 else 0)
            self.order = o
            # worker: Q-learning (explores a lot early, less later)
            if rng.random() < max(.03, 1 - self.updates / 500):
                a = rng.randrange(4)
            else:
                a = max(range(4), key=lambda k: self.q[o][k])
            r = 1.0 if a == o else -0.2
            self.q[o][a] += RATES[self.i] * (r - self.q[o][a])
            self.updates += 1
            self.recent = (self.recent + [a == o])[-60:]
            self.curve.append(100 * sum(self.recent) / len(self.recent))
            self.reward += .02 if a == o else -.01
            x, y = self.pos[0] + MOVES[a][0], self.pos[1] + MOVES[a][1]
            self.pos = (min(self.ox + 15, max(self.ox, x)), min(self.oy + 15, max(self.oy, y)))
        if self.wood and self.todo and self.pos == self.todo[0]:
            self.walls.add(self.todo.pop(0))
            self.wood -= 1
            self.reward += .2


class Four(V.Backend):
    checkpoints = ["learning"]
    ep_len = 500

    def __init__(self):
        self.vs = [Village(i) for i in range(4)]

    def load_checkpoint(self, name):
        pass

    def reset(self, seed):
        self.rng, self.t = random.Random(seed), 0
        for v in self.vs:
            v.reset(self.rng)

    def step(self, greedy):
        self.t += 1
        for v in self.vs:
            v.step(self.rng)
        return None, self.t >= self.ep_len


class App4(V.App):
    tab = False

    def new_episode(self, same_seed):
        if not same_seed:
            self.episode += 1
            self.seed += 1
        self.be.reset(self.seed)
        self.finished, self.acc = False, 0.0

    def advance(self):
        _, done = self.be.step(False)
        if done:
            self.finished, self.end_t = True, self.t

    def update(self, dt):
        self.t += dt
        if not self.paused and not self.finished:
            self.acc += dt * V.SPEEDS[self.speed_i]
            while self.acc >= 1 and not self.finished:
                self.advance()
                self.acc -= 1
        for t in self.toasts:
            t[1] -= dt
        self.toasts = [t for t in self.toasts if t[1] > 0]
        if self.finished and not self.paused and self.t - self.end_t > 2:
            self.new_episode(False)

    def on_key(self, k):
        if k == pygame.K_TAB:
            self.tab = not self.tab
        elif k == pygame.K_c:
            for v in self.be.vs:
                v.forget()
            self.new_episode(True)
            self.toast("learning cleared")
        elif k in (pygame.K_ESCAPE, pygame.K_SPACE, pygame.K_UP, pygame.K_DOWN,
                   pygame.K_n, pygame.K_s, pygame.K_v):
            super().on_key(k)

    def graph(self, v, rect, labels=False):
        r = pygame.Rect(rect)
        V.rrect(self.screen, r, (20, 22, 29), 6)
        for pct in (25, 50, 75, 100):
            y = r.bottom - 3 - pct / 100 * (r.h - 6)
            pygame.draw.line(self.screen, (48, 52, 68), (r.x, y), (r.right, y))
            if labels:
                self.txt(f"{pct}%", self.f_small, V.TXT_DIM, (r.x + 4, y + 1))
        data = v.curve[::max(1, len(v.curve) // r.w)] + [v.accuracy]
        pts = [(r.x + i / max(1, len(data) - 1) * (r.w - 4),
                r.bottom - 3 - p / 100 * (r.h - 6)) for i, p in enumerate(data)]
        pygame.draw.lines(self.screen, V.VILLAGE_COLORS[v.i], False, pts, 2)

    def draw_map(self):
        ts, s = self.tile, self.screen
        s.blit(self.bg, (V.MARGIN, V.MARGIN))
        at = lambda p: (V.MARGIN + p[0] * ts, V.MARGIN + p[1] * ts)
        mid = self.map_w // 2 + V.MARGIN
        pygame.draw.line(s, (20, 30, 24), (mid, V.MARGIN), (mid, V.MARGIN + self.map_h), 3)
        pygame.draw.line(s, (20, 30, 24), (V.MARGIN, mid), (V.MARGIN + self.map_w, mid), 3)
        for v in self.be.vs:
            col = V.VILLAGE_COLORS[v.i]
            self.txt(NAMES[v.i], self.f_smallb, col, at((v.ox + .4, v.oy + .3)))
            for p in v.walls:
                s.blit(self.wall_sprites[v.i], at(p))
            s.blit(self.tree_sprites[v.i], at(v.res))
            x, y = at((v.pos[0] + .5, v.pos[1] + .5))
            V.draw_person(s, x, y, ts * 1.3, col, walk=self.t * 9)
            if v.order is not None:
                self.txt(ORDERS[v.order], self.f_smallb, V.TXT, (x, y - ts), "midbottom")

    def draw_panel(self):
        x, w, y = self.panel_x, V.PANEL_W, V.MARGIN
        self.card(x, y, w, 50)
        state = "PAUSED" if self.paused else f"{V.SPEEDS[self.speed_i]}/s"
        self.txt(f"Episode {self.episode}   step {self.be.t}/500   {state}",
                 self.f_medb, V.TXT, (x + 14, y + 6))
        self.txt("TAB learning   Space pause   Up/Down speed   N new   C forget",
                 self.f_small, V.TXT_DIM, (x + 14, y + 29))
        h = (self.H - 2 * V.MARGIN - 50 - 4 * 6) // 4
        y += 56
        for v in self.be.vs:
            col = V.VILLAGE_COLORS[v.i]
            self.card(x, y, w, h)
            pygame.draw.rect(self.screen, col, (x, y + 10, 5, h - 20), border_radius=3)
            self.txt(NAMES[v.i], self.f_medb, col, (x + 14, y + 6))
            order = ORDERS[v.order] if v.order is not None else "DONE"
            self.txt(f"observer says: {order}", self.f_small, V.TXT, (x + w - 14, y + 9), "topright")
            stats = [("REWARD", f"{v.reward:+.1f}"), ("WOOD", v.wood),
                     ("WALLS", f"{len(v.walls)}/20"), ("FOLLOWS", f"{v.accuracy:.0f}%")]
            for i, (lab, val) in enumerate(stats):
                bx = x + 14 + i * 100
                self.txt(lab, self.f_small, V.TXT_DIM, (bx, y + 29))
                self.txt(str(val), self.f_medb, V.TXT, (bx, y + 43))
            self.graph(v, (x + 14, y + 65, w - 28, max(20, h - 73)))
            y += h + 6

    def draw_learning_tab(self):
        cw, ch = (self.W - 48) // 2, (self.H - 90) // 2
        self.txt("LEARNING: % of observer orders followed (last 60 moves). TAB to go back",
                 self.f_medb, V.TXT, (16, 14))
        for v in self.be.vs:
            x, y = 16 + (v.i % 2) * (cw + 16), 48 + (v.i // 2) * (ch + 16)
            self.card(x, y, cw, ch)
            self.txt(f"{NAMES[v.i]}   now {v.accuracy:.0f}%   {v.updates} moves learned from",
                     self.f_medb, V.VILLAGE_COLORS[v.i], (x + 14, y + 10))
            self.graph(v, (x + 14, y + 38, cw - 28, ch - 52), labels=True)

    def draw_overlays(self):
        for i, (msg, _) in enumerate(self.toasts):
            self.txt(msg, self.f_medb, V.TXT, (28, self.H - 40 - i * 22))

    def draw(self):
        self.screen.fill(V.BG)
        if self.tab:
            self.draw_learning_tab()
        else:
            self.draw_map()
            self.draw_panel()
        if self.rec is not None:
            self.rec.push(self.screen, self.t)
        self.draw_overlays()


if __name__ == "__main__":
    App4(Four(), V.default_args()).run()