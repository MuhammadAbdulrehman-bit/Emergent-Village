#!/usr/bin/env python3
"""
view.py - live pygame viewer for Emergent Villages.

    python view.py                      # synthetic demo world (no training needed)
    python view.py --wolves             # demo with wolves
    python view.py --backend real       # your env + checkpoints (see EmergentBackend)

Keys:  Space pause | Up/Down speed | Right single-step | N new episode
       C cycle checkpoint (same seed) | O observer view | W worker's view
       G greedy/sampled | L token table | S screenshot | V record | H help

The viewer only talks to a Backend (bottom of the "backend interface" section),
so it never imports torch or the env directly. Put this file in the project
root, next to train.py, and drop it wherever you like.
"""
from __future__ import annotations

import argparse
import math
import queue
import random
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

import pygame

# --------------------------------------------------------------------------- #
# constants
# --------------------------------------------------------------------------- #
GRID = 32
PANEL_W = 420
MARGIN = 16
PURITY_MIN = 0.6           # subtitles are shown only above this purity
BUBBLE_SECS = 1.5
SPEEDS = [1, 2, 4, 8, 15, 30, 60, 120]      # sim steps per second
REWARD_REFS = {"random": -5.0, "scripted": 3.90}   # from README baselines
RECORD_FPS = 12
OUT_DIR = Path(".")

VILLAGE_NAMES = ["Village A", "Village B", "Village C", "Village D"]
VILLAGE_COLORS = [(255, 150, 40), (170, 100, 245), (60, 200, 110), (50, 160, 255)]

BG = (17, 19, 25)
CARD = (30, 33, 42)
CARD_EDGE = (52, 56, 70)
TXT = (232, 235, 242)
TXT_DIM = (132, 138, 156)
GOOD = (140, 226, 168)
DIRS = [(1, 0), (-1, 0), (0, 1), (0, -1)]

TOKEN_COLORS = [(235, 64, 52), (52, 120, 246), (46, 184, 92), (250, 204, 21),
                (168, 85, 247), (249, 115, 22), (34, 211, 238), (244, 114, 182)]
SHAPES = ["circle", "square", "triangle", "diamond", "star", "hexagon", "cross", "pentagon"]


def token_style(t: int):
    """token 0 red circle, 1 blue square, ... beyond 8 the shape rotates."""
    return TOKEN_COLORS[t % 8], SHAPES[(t % 8 + t // 8) % 8]


# --------------------------------------------------------------------------- #
# tiny helpers
# --------------------------------------------------------------------------- #
def lerp(a, b, t):
    return a + (b - a) * t


def mix(c1, c2, t):
    return tuple(int(lerp(a, b, t)) for a, b in zip(c1, c2))


def shade(c, f):
    return tuple(max(0, min(255, int(v * f))) for v in c)


def ngon(cx, cy, r, n, rot=-math.pi / 2):
    return [(cx + r * math.cos(rot + 2 * math.pi * i / n),
             cy + r * math.sin(rot + 2 * math.pi * i / n)) for i in range(n)]


def _shape(surf, shape, color, cx, cy, r):
    if shape == "circle":
        pygame.draw.circle(surf, color, (cx, cy), r)
    elif shape == "square":
        pygame.draw.rect(surf, color, (cx - r * .85, cy - r * .85, r * 1.7, r * 1.7), border_radius=2)
    elif shape == "triangle":
        pygame.draw.polygon(surf, color, ngon(cx, cy + r * .12, r * 1.15, 3))
    elif shape == "diamond":
        pygame.draw.polygon(surf, color, ngon(cx, cy, r * 1.15, 4))
    elif shape == "hexagon":
        pygame.draw.polygon(surf, color, ngon(cx, cy, r * 1.05, 6, 0))
    elif shape == "pentagon":
        pygame.draw.polygon(surf, color, ngon(cx, cy + r * .06, r * 1.08, 5))
    elif shape == "star":
        pts = []
        for i in range(10):
            rr = r * 1.2 if i % 2 == 0 else r * .52
            a = -math.pi / 2 + i * math.pi / 5
            pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
        pygame.draw.polygon(surf, color, pts)
    elif shape == "cross":
        t = r * .38
        pygame.draw.rect(surf, color, (cx - r, cy - t, 2 * r, 2 * t))
        pygame.draw.rect(surf, color, (cx - t, cy - r, 2 * t, 2 * r))


def draw_symbol(surf, tok, cx, cy, r):
    col, shape = token_style(tok)
    _shape(surf, shape, (20, 22, 30), cx, cy, r + 1.8)
    _shape(surf, shape, col, cx, cy, r)
    _shape(surf, shape, mix(col, (255, 255, 255), .35), cx - r * .22, cy - r * .22, r * .35) \
        if shape == "circle" else None


def rrect(surf, rect, color, radius=10, border=None, width=1):
    pygame.draw.rect(surf, color, rect, border_radius=radius)
    if border:
        pygame.draw.rect(surf, border, rect, width, border_radius=radius)


def alpha_rrect(surf, rect, rgba, radius=8):
    s = pygame.Surface((rect[2], rect[3]), pygame.SRCALPHA)
    pygame.draw.rect(s, rgba, (0, 0, rect[2], rect[3]), border_radius=radius)
    surf.blit(s, (rect[0], rect[1]))


def dashed_line(surf, color, a, b, dash=5, gap=4, width=1):
    x1, y1 = a
    x2, y2 = b
    d = math.hypot(x2 - x1, y2 - y1)
    if d == 0:
        return
    ux, uy = (x2 - x1) / d, (y2 - y1) / d
    p = 0.0
    while p < d:
        q = min(p + dash, d)
        pygame.draw.line(surf, color, (x1 + ux * p, y1 + uy * p), (x1 + ux * q, y1 + uy * q), width)
        p += dash + gap


def draw_person(surf, cx, cy, s, col, ring=True, walk=0.0):
    """Little human villager: head/hair, torso, swinging arms, legs."""
    if ring:
        pygame.draw.circle(surf, shade(col, .55), (cx, cy + s * .08), s * .48)
        pygame.draw.circle(surf, col, (cx, cy + s * .08), s * .48,
                           max(2, int(s * .09)))
    skin = (255, 224, 189)
    swing = math.sin(walk) * s * .08
    # legs
    for side in (-1, 1):
        pygame.draw.line(surf, (52, 58, 84),
                         (cx + side * s * .08, cy + s * .22),
                         (cx + side * s * .10 + (swing if side < 0 else -swing),
                          cy + s * .46), max(2, int(s * .11)))
    # torso (village-colour shirt)
    body = pygame.Rect(0, 0, s * .38, s * .36)
    body.center = (cx, cy + s * .08)
    pygame.draw.rect(surf, col, body, border_radius=int(s * .1))
    pygame.draw.rect(surf, (255, 255, 255), body, 1,
                     border_radius=int(s * .1))
    # arms
    for side in (-1, 1):
        pygame.draw.line(surf, skin,
                         (cx + side * s * .19, cy - s * .02),
                         (cx + side * s * .30,
                          cy + s * .20 + (swing if side > 0 else -swing)),
                         max(2, int(s * .09)))
    # head, hair, eyes
    hc = (cx, cy - s * .24)
    pygame.draw.circle(surf, skin, hc, s * .18)
    pygame.draw.circle(surf, shade(col, .6), hc, s * .18, 1)
    pygame.draw.arc(surf, (70, 48, 32),
                    (cx - s * .18, cy - s * .44, s * .36, s * .34),
                    0.15 * math.pi, 0.85 * math.pi, max(2, int(s * .10)))
    for side in (-1, 1):
        pygame.draw.circle(surf, (30, 30, 36),
                           (cx + side * s * .065, cy - s * .24),
                           max(1, int(s * .025)))


def draw_eye(surf, cx, cy, w, col, openness=1.0, glow=0.0, dim=False):
    h = max(2, w * .55 * openness)
    if glow > 0:
        g = pygame.Surface((int(w * 2.6), int(w * 2.6)), pygame.SRCALPHA)
        pygame.draw.circle(g, (*col, int(90 * glow)), (g.get_width() // 2, g.get_height() // 2), int(w * 1.2))
        surf.blit(g, (cx - g.get_width() // 2, cy - g.get_height() // 2))
    ec = (95, 100, 118) if dim else (240, 242, 248)
    rect = pygame.Rect(0, 0, w * 1.6, h * 1.6)
    rect.center = (cx, cy)
    pygame.draw.ellipse(surf, ec, rect)
    pygame.draw.ellipse(surf, shade(ec, .55), rect, 2)
    if openness > .35:
        ic = (80, 84, 98) if dim else col
        pygame.draw.circle(surf, ic, (cx, cy), h * .62)
        pygame.draw.circle(surf, (10, 10, 14), (cx, cy), h * .3)
        pygame.draw.circle(surf, (255, 255, 255), (cx - h * .22, cy - h * .22), max(1, h * .12))
    if dim:
        pygame.draw.line(surf, (200, 90, 90), (cx - w * .7, cy + h * .9), (cx + w * .7, cy - h * .9), 3)


# --------------------------------------------------------------------------- #
# world snapshot + shared geometry
# --------------------------------------------------------------------------- #
def enclosed_tiles(walls: set, n: int = GRID) -> set:
    """Non-wall tiles that cannot reach the map border without crossing a wall."""
    seen = set()
    dq = deque()
    for i in range(n):
        for p in ((i, 0), (i, n - 1), (0, i), (n - 1, i)):
            if p not in walls and p not in seen:
                seen.add(p)
                dq.append(p)
    while dq:
        x, y = dq.popleft()
        for dx, dy in DIRS:
            q = (x + dx, y + dy)
            if 0 <= q[0] < n and 0 <= q[1] < n and q not in walls and q not in seen:
                seen.add(q)
                dq.append(q)
    return {(x, y) for x in range(n) for y in range(n) if (x, y) not in walls and (x, y) not in seen}


@dataclass
class VillageSnap:
    pos: tuple                       # worker tile (x, y)
    resource: tuple                  # resource-spot tile
    stock: float
    stock_max: float
    walls: set
    enclosed: Optional[set] = None   # None -> the viewer flood-fills it
    message: list = field(default_factory=list)   # latest observer->worker tokens
    sent_now: bool = False           # True on the step a NEW message was sent
    reward_total: float = 0.0        # cumulative shared reward this episode
    observer_pos: tuple = (0, 0)
    follows: float = 0.0             # % recent moves toward resource
    carrying: Optional[int] = None   # optional: wood the worker holds
    carry_max: Optional[int] = None


@dataclass
class Snapshot:
    step: int
    ep_len: int
    villages: list                   # [VillageSnap, VillageSnap]
    wolves: list = field(default_factory=list)     # [(x, y), ...]
    extra_agents: list = field(default_factory=list)  # demo villagers
    events: list = field(default_factory=list)     # [("caught", village_id, (x, y)), ...]


# --------------------------------------------------------------------------- #
# backend interface
# --------------------------------------------------------------------------- #
class Backend:
    """What the viewer needs. Implement these and nothing else changes."""
    name = "backend"
    grid = GRID
    vocab = 8
    patch_radius = 2                 # worker sees a (2r+1)x(2r+1) patch -> 5x5
    ep_len = 450
    wolves_enabled = False
    checkpoints: list = []
    reward_refs = REWARD_REFS

    def load_checkpoint(self, name: str):                 # swap policies
        raise NotImplementedError

    def reset(self, seed: int) -> Snapshot:               # start an episode
        raise NotImplementedError

    def step(self, greedy: bool):                         # -> (Snapshot, done)
        raise NotImplementedError

    def token_table(self) -> dict:
        """{village_id: {token: (meaning_str, purity_float)}} from evaluate.py's table."""
        raise NotImplementedError


class EmergentBackend(Backend):
    """Real env + checkpoints, wired to evaluate.py's policies/metrics.

    python view.py --backend real --ckpt-dir checkpoints
    python view.py --backend real --checkpoint checkpoints/full/final.pt \
        --spawn-min 5 --spawn-max 10
    python evaluate.py --checkpoint checkpoints/full/final.pt --render \
        --spawn-min 5 --spawn-max 10
    """
    name = "emergent_villages (real)"

    def __init__(self, ckpt_dir="checkpoints", wolves=False, vocab=8,
                 checkpoint=None, spawn_min=None, spawn_max=None,
                 oracle_codebook_seed=None, demo_walls=False):
        import os
        self.ckpt_dir = ckpt_dir
        self.wolves_enabled = wolves
        self.spawn_min, self.spawn_max = spawn_min, spawn_max
        self.oracle_codebook_seed = oracle_codebook_seed
        self.demo_walls = demo_walls
        self._planners = None
        self._wolf_pack = None
        self._extra_agents = []
        self._follows = {v: [] for v in range(4)}
        self._paths = {}
        if os.path.isdir(ckpt_dir):
            for root, _dirs, files in os.walk(ckpt_dir):
                for f in sorted(files):
                    if f.endswith(".pt"):
                        path = os.path.join(root, f)
                        name = os.path.relpath(path, ckpt_dir)[:-3]
                        self._paths[name] = path
        self.explicit_checkpoint = checkpoint
        if checkpoint:
            self._paths = {checkpoint: checkpoint, **self._paths}
        def _rank(name):
            # Prefer the distant-spawn full run; never silently start on
            # a start/mid checkpoint (that looks like a broken policy).
            if name.endswith("full/final"):
                return (0, name)
            if name.endswith("/final") or name == "final":
                return (1, name)
            if name.endswith("/mid"):
                return (2, name)
            return (3, name)
        ranked = sorted(self._paths, key=_rank)
        if checkpoint:
            # Explicit --checkpoint must win over discovery ranking;
            # otherwise e.g. full/final silently loads instead of the
            # requested oracle checkpoint.
            ranked = [checkpoint] + [n for n in ranked if n != checkpoint]
        self.checkpoints = ranked + ["random"]
        self.ckpt = self.checkpoints[0]
        self.env = None
        self.obs = None
        self.observer = self.worker = None
        self.msg_len = self.vocab = None
        self._reward = [0.0, 0.0]
        self._sent = False
        self._log = {0: [], 1: []}   # village -> [(message, rel_label)]
        self._gen = None

    def load_checkpoint(self, name):
        import torch
        import config
        from villages.training.checkpoints import (load_checkpoint,
                                                   load_checkpoint_meta)
        from villages.training.networks import ObserverPolicy, WorkerPolicy
        self.ckpt = name
        meta = {}
        if name != "random" and name in self._paths:
            meta = load_checkpoint_meta(self._paths[name])
        self.msg_len = meta.get("msg_len") or config.MSG_LEN
        self.vocab = meta.get("vocab_size") or config.VOCAB_SIZE
        if self.spawn_min is None:
            self.spawn_min = meta.get("spawn_min")
        if self.spawn_max is None:
            self.spawn_max = meta.get("spawn_max")
        if self.spawn_min is None and "full" in str(name):
            # checkpoints/full/* predate checkpoint meta; they were
            # trained at spawn 5..10, so view them that way.
            self.spawn_min, self.spawn_max = 5, 10
        self.ep_len = config.MAX_STEPS
        self.patch_radius = config.WORKER_VIEW_RADIUS
        self.observer = ObserverPolicy(self.msg_len, self.vocab)
        self.worker = WorkerPolicy(
            self.msg_len, self.vocab,
            message_pathway=bool(meta.get("message_pathway")),
            no_message=bool(meta.get("no_message")))
        if name != "random" and name in self._paths:
            load_checkpoint(self._paths[name], self.observer, self.worker)
        self.observer.eval()
        self.worker.eval()
        self._log = {0: [], 1: []}
        if self.oracle_codebook_seed is None:
            self.oracle_codebook_seed = meta.get("oracle_codebook_seed")
        if self.oracle_codebook_seed is not None:
            print("[view] DESIGNED PROTOCOL (scripted oracle observer, "
                  f"not emergent) codebook-seed="
                  f"{self.oracle_codebook_seed}")
        self.channel = meta.get("channel", "rl")
        self.message_pathway = bool(meta.get("message_pathway"))
        self.message_interval = (1 if self.oracle_codebook_seed
                                 is not None else
                                 meta.get("message_interval")
                                 or config.MESSAGE_INTERVAL)
        print(f"[view] checkpoint={self._paths.get(name, name)} "
              f"message_pathway={self.message_pathway} "
              f"channel={self.channel} "
              f"codebook_seed={self.oracle_codebook_seed} "
              f"message_interval={self.message_interval} "
              f"spawn={self.spawn_min}..{self.spawn_max} "
              f"msg_len={self.msg_len} vocab={self.vocab}")

    def _make_env(self):
        from villages.env.environment import VillagesEnv
        return VillagesEnv(training=True, wolves_enabled=self.wolves_enabled,
                           spawn_min=self.spawn_min,
                           spawn_max=self.spawn_max,
                           msg_len=self.msg_len, vocab_size=self.vocab,
                           message_interval=1
                           if self.oracle_codebook_seed is not None
                           else None)

    def reset(self, seed):
        import torch
        if self.observer is None:
            self.load_checkpoint(self.ckpt)
        self.env = self._make_env()
        self.obs = self.env.reset(seed=seed)
        if self.demo_walls:
            from villages.training.demo_walls import DemoWallPlanner
            self._planners = [DemoWallPlanner(self.env, v, seed)
                              for v in range(2)]
            from villages.training.demo_walls import (DemoWolfPack,
                                                      ExtraDemoAgent)
            self._wolf_pack = DemoWolfPack(seed)
            self._extra_agents = [ExtraDemoAgent(self.env, owner, seed)
                                  for owner in (2, 3)]
            print("[view] SCRIPTED DEMO STAGING: wall placement is "
                  "scripted (random ring blocks, 4x4 interior), "
                  "not learned behaviour")
        self._reward = [0.0, 0.0]
        self._sent = False
        self._gen = torch.Generator().manual_seed(seed)
        return self._snap([])

    def step(self, greedy):
        import numpy as np
        import torch
        import config
        from evaluate import _pick, _worker_pos
        from villages.training.analysis import relative_label
        env, obs = self.env, self.obs
        from evaluate import _worker_pos as _wp0
        self._pre_pos = [_wp0(env, v) for v in range(2)]
        actions = {}
        self._sent = (self.oracle_codebook_seed is not None
                      or env.step_count % config.MESSAGE_INTERVAL == 0)
        with torch.no_grad():
            if self.oracle_codebook_seed is not None:
                # DESIGNED PROTOCOL: scripted observer, fresh token
                # every step.
                from villages.training.oracle import codebook_message
                for v in range(2):
                    message = codebook_message(
                        env, v, self.oracle_codebook_seed, self.msg_len,
                        self.vocab)
                    actions[f"v{v}_observer"] = message
                    self._log[v].append((
                        tuple(int(t) for t in message),
                        relative_label(_worker_pos(env, v),
                                       env.resources.position_of(v))))
            elif self._sent:
                maps = [obs[f"v{v}_observer"]["map"] for v in range(2)]
                lasts = [obs[f"v{v}_observer"]["last_message"]
                         for v in range(2)]
                steps = [obs[f"v{v}_observer"]["step"] for v in range(2)]
                logits, _ = self.observer({
                    "map": torch.as_tensor(np.asarray(maps)),
                    "last_message": torch.as_tensor(np.asarray(lasts)),
                    "step": torch.as_tensor(np.asarray(steps))})
                messages = _pick(logits, not greedy, self._gen).numpy()
                for v in range(2):
                    actions[f"v{v}_observer"] = messages[v]
                    self._log[v].append((
                        tuple(int(t) for t in messages[v]),
                        relative_label(_worker_pos(env, v),
                                       env.resources.position_of(v))))
            patches = [obs[f"v{v}_worker"]["patch"] for v in range(2)]
            msgs = [obs[f"v{v}_worker"]["message"] for v in range(2)]
            poss = [obs[f"v{v}_worker"]["position"] for v in range(2)]
            stocks = [obs[f"v{v}_worker"]["village_stock"] for v in range(2)]
            sinces = [obs[f"v{v}_worker"].get(
                "steps_since_message", [0.0]) for v in range(2)]
            wlogits, _ = self.worker({
                "patch": torch.as_tensor(np.asarray(patches)),
                "message": torch.as_tensor(np.asarray(msgs, dtype=np.int64)),
                "position": torch.as_tensor(np.asarray(poss)),
                "steps_since_message": torch.as_tensor(
                    np.asarray(sinces, dtype=np.float32)),
                "village_stock": torch.as_tensor(np.asarray(stocks))})
            wactions = _pick(wlogits, not greedy, self._gen).numpy()
        for v in range(2):
            actions[f"v{v}_worker"] = int(wactions[v])
        if self.demo_walls and self._planners:
            wolves = self._wolf_pack.positions() if self._wolf_pack else ()
            for v in range(2):
                actions[f"v{v}_worker"] = self._planners[v].action(
                    env, wolves)
        self.obs, rewards, done, info = env.step(actions)
        # follows%: did the worker move toward its resource this step?
        for v in range(2):
            from evaluate import _worker_pos as _wp
            before = self._pre_pos[v] if hasattr(self, "_pre_pos") else None
            after = _wp(env, v)
            res = env.resources.position_of(v)
            if before is not None and before != after:
                d0 = max(abs(before[0]-res[0]), abs(before[1]-res[1]))
                d1 = max(abs(after[0]-res[0]), abs(after[1]-res[1]))
                self._follows[v] = (self._follows[v] + [d1 < d0])[-60:]
        events = []
        if self.demo_walls and self._wolf_pack:
            for agent in self._extra_agents:
                agent.step(env, self._wolf_pack.positions())
            for v in self._wolf_pack.advance(env):
                self._planners[v].been_hit = True
                self._planners[v].stun = 6
                self._reward[v] -= 3.0   # massive wolf-hit penalty
                print(f"[view] wolf-hit penalty -3.0 village {v} "
                      f"(reward now {self._reward[v]:.2f})")
                from evaluate import _worker_pos
                events.append(("caught", v, tuple(_worker_pos(env, v))))
                print(f"[view] wolf hit village {v} worker; "
                      "it will dodge from now on")
        for v in range(2):
            self._reward[v] += rewards[f"v{v}_worker"]
        if done:
            for v in range(2):
                print(f"[view] episode end village {v}: "
                      f"reward {self._reward[v]:.2f} "
                      f"stock {info['village_stock'][v]} "
                      f"walls {info['wall_count'][v]} "
                      f"enclosed {info['enclosed_count'][v]}",
                      flush=True)
        return self._snap(events), done

    def token_table(self):
        """{village: {first_token: (relative-direction meaning, purity)}}
        from messages actually sent in this session (evaluate.py metric)."""
        from collections import Counter, defaultdict
        out = {}
        for v in range(2):
            by_token = defaultdict(Counter)
            for message, label in self._log[v]:
                if message:
                    by_token[message[0]][label] += 1
            table = {}
            for tok in range(self.vocab or 8):
                counts = by_token.get(tok)
                if counts:
                    label, n = counts.most_common(1)[0]
                    table[tok] = (label, n / sum(counts.values()))
                else:
                    table[tok] = ("unused", 0.0)
            out[v] = table
        return out

    def _snap(self, events):
        import config
        from evaluate import _worker_pos
        env = self.env
        villages = []
        for v in range(2):
            stock = float(env.resources.village_stock[v])
            villages.append(VillageSnap(
                pos=tuple(_worker_pos(env, v)),
                resource=tuple(env.resources.position_of(v)),
                stock=stock,
                stock_max=max(float(config.RESOURCE_STOCK), stock),
                walls=set(env.grid.walls_of(v)),
                enclosed=set(env._enclosed[v]),
                message=[int(t) for t in env.channels[v].last_message],
                sent_now=self._sent,
                reward_total=self._reward[v],
                follows=(100 * sum(self._follows[v]) / len(self._follows[v])
                         if self._follows[v] else 0.0),
                observer_pos=next(
                    a.position for a in env.agents
                    if a.role == "observer" and a.village == v)))
        wolves = [tuple(w.position) for w in getattr(env, "wolves", [])]
        if getattr(self, "_wolf_pack", None):
            wolves = self._wolf_pack.positions()
        extra = [(a.position, a.resource, a.owner, a.stock,
                  len(env.grid.walls_of(a.owner)), a.reward)
                 for a in getattr(self, "_extra_agents", [])]
        return Snapshot(env.step_count, self.ep_len, villages, wolves,
                        extra_agents=extra, events=events)


def default_args(seed=1000, ckpt=None):
    """Viewer args for evaluate.py --render (no CLI parsing)."""
    import argparse
    return argparse.Namespace(tile=24, seed=seed, speed=4, sampled=True,
                              paused=False, autoloop=False,
                              purity=PURITY_MIN, ckpt=ckpt, out=".")


# --------------------------------------------------------------------------- #
# demo backend: a synthetic world so the UI is usable before wiring anything
# --------------------------------------------------------------------------- #
class DemoBackend(Backend):
    """Scripted stand-in. Not your trained policy; it only exercises the UI."""
    name = "demo world (synthetic)"
    checkpoints = ["start", "mid", "final", "random"]
    SKILL = {"random": 0.0, "start": 0.30, "mid": 0.72, "final": 0.97}
    OBS_ACC = {"random": 0.0, "start": 0.30, "mid": 0.75, "final": 0.97}
    PUR = {"final": [.94, .91, .96, .89], "mid": [.81, .52, .67, .38],
           "start": [.31, .27, .35, .22], "random": [.14, .12, .15, .11]}
    RING = 4
    CAP = 4
    SMAX = 12.0
    SEND_EVERY = 4

    def __init__(self, vocab=8, wolves=False, ep_len=450):
        self.vocab = max(4, vocab)
        self.wolves_enabled = wolves
        self.ep_len = ep_len
        self.ckpt = "final"
        p = random.Random(7)
        self.perm = []
        for _ in range(2):            # each village invents its own "language"
            toks = list(range(self.vocab))
            p.shuffle(toks)
            self.perm.append(toks[:4])

    def load_checkpoint(self, name):
        self.ckpt = name

    # -- world ------------------------------------------------------------- #
    def reset(self, seed):
        self.rng = rng = random.Random(seed)
        self.i = 0
        homes = [(9, rng.randint(14, 18)), (22, rng.randint(14, 18))]
        used, self.vs = set(), []
        for v in range(2):
            hx, hy = homes[v]
            while True:
                dx, dy = rng.randint(-7, 7), rng.randint(-7, 7)
                rx, ry = hx + dx, hy + dy
                if max(abs(dx), abs(dy)) == 7 and 1 <= rx <= 30 and 1 <= ry <= 30 and (rx, ry) not in used:
                    break
            used.add((rx, ry))
            R = self.RING
            pts = [(x, hy - R) for x in range(hx - R, hx + R + 1)]
            pts += [(hx + R, y) for y in range(hy - R + 1, hy + R + 1)]
            pts += [(x, hy + R) for x in range(hx + R - 1, hx - R - 1, -1)]
            pts += [(hx - R, y) for y in range(hy + R - 1, hy - R, -1)]
            k = min(range(len(pts)), key=lambda j: abs(pts[j][0] - rx) + abs(pts[j][1] - ry))
            pts = pts[k:] + pts[:k]
            sx = min(30, max(1, rx + rng.choice([-2, -1, 1, 2])))
            sy = min(30, max(1, ry + rng.choice([-2, -1, 0, 1, 2])))
            self.vs.append(dict(home=(hx, hy), res=(rx, ry), pos=(sx, sy), start=(sx, sy), stock=self.SMAX * .75,
                                wood=0, ring=pts, walls=set(), enc=0, mode="harvest",
                                msg=[], rew=0.0))
        self.wolves = []
        if self.wolves_enabled:
            self.wolves = [[rng.choice([1, 30]), rng.randint(2, 29)] for _ in range(2)]
        for v in range(2):
            self.vs[v]["msg"] = self._message(v)
        return self._snap([], sent=True)

    def _passable(self, p, v=None):
        if not (0 <= p[0] < GRID and 0 <= p[1] < GRID):
            return False
        return all(p not in s["walls"] for s in self.vs)

    def _goto(self, v, goals):
        s = self.vs[v]
        if s["pos"] in goals:
            return ("noop", None)
        prev = {s["pos"]: None}
        dq = deque([s["pos"]])
        hit = None
        while dq:
            c = dq.popleft()
            if c in goals:
                hit = c
                break
            for d in DIRS:
                q = (c[0] + d[0], c[1] + d[1])
                if q not in prev and self._passable(q):
                    prev[q] = c
                    dq.append(q)
        if hit is None:
            return self._random(v)
        while prev[hit] != s["pos"]:
            hit = prev[hit]
        return ("move", hit)

    def _random(self, v):
        s = self.vs[v]
        d = self.rng.choice(DIRS + [None])
        if d is None:
            d = self.rng.choice(DIRS)
            q = (s["pos"][0] + d[0], s["pos"][1] + d[1])
            return ("place", q)
        return ("move", (s["pos"][0] + d[0], s["pos"][1] + d[1]))

    def _left(self, v):
        s = self.vs[v]
        return [t for t in s["ring"] if t not in s["walls"]]

    def _target(self, v):
        s = self.vs[v]
        left = self._left(v)
        if s["mode"] == "harvest" or not left:
            return s["res"] if left else s["home"]
        return left[0]

    def _scripted(self, v):
        s = self.vs[v]
        left = self._left(v)
        if not left:
            return ("noop", None)
        if s["mode"] == "harvest" and s["wood"] > 0 and (s["wood"] >= self.CAP or s["stock"] < 1):
            s["mode"] = "build"
        if s["mode"] == "build" and s["wood"] == 0:
            s["mode"] = "harvest"
        if s["mode"] == "harvest":
            return self._goto(v, {s["res"]})
        t = left[0]
        px, py = s["pos"]
        if abs(px - t[0]) + abs(py - t[1]) == 1:
            return ("place", t)
        hx, hy = s["home"]
        goals = set()
        for d in DIRS:
            q = (t[0] + d[0], t[1] + d[1])
            if max(abs(q[0] - hx), abs(q[1] - hy)) > self.RING and self._passable(q):
                goals.add(q)
        return self._goto(v, goals)

    def _message(self, v):
        s = self.vs[v]
        t = self._target(v)
        dx, dy = t[0] - s["pos"][0], t[1] - s["pos"][1]
        q = (0 if dx >= 0 else 1) + (0 if dy < 0 else 2)       # 0 NE, 1 NW, 2 SE, 3 SW
        tok = self.perm[v][q]
        if self.rng.random() > self.OBS_ACC[self.ckpt]:
            tok = self.rng.randrange(self.vocab)
        return [tok]

    def step(self, greedy):
        self.i += 1
        skill = self.SKILL[self.ckpt] * (1.0 if greedy else .95)
        events = []
        for v in range(2):
            s = self.vs[v]
            s["stock"] = min(self.SMAX, s["stock"] + .25)
            rew = -0.011
            act = self._scripted(v) if self.rng.random() < skill else self._random(v)
            kind, q = act
            if kind == "move" and self._passable(q):
                s["pos"] = q
            elif kind == "place" and s["wood"] > 0 and self._passable(q) and q != s["res"] \
                    and q != self.vs[1 - v]["pos"] and q != s["pos"]:
                s["walls"].add(q)
                s["wood"] -= 1
                rew += .16
                n = len(enclosed_tiles(s["walls"]))
                rew += .06 * (n - s["enc"])
                s["enc"] = n
            if s["pos"] == s["res"] and s["stock"] >= 1 and s["wood"] < self.CAP:
                s["stock"] -= 1
                s["wood"] += 1
            s["rew"] += rew
        for w in self.wolves:                           # wolves: chase the nearest worker
            if self.i % 3 == 0:
                tgt = min((self.vs[v]["pos"] for v in range(2)), key=lambda p: abs(p[0] - w[0]) + abs(p[1] - w[1]))
                opts = []
                if tgt[0] != w[0]:
                    opts.append((1 if tgt[0] > w[0] else -1, 0))
                if tgt[1] != w[1]:
                    opts.append((0, 1 if tgt[1] > w[1] else -1))
                self.rng.shuffle(opts)
                for d in opts:
                    q = (w[0] + d[0], w[1] + d[1])
                    if self._passable(q):
                        w[0], w[1] = q
                        break
            for v in range(2):
                s = self.vs[v]
                if abs(s["pos"][0] - w[0]) + abs(s["pos"][1] - w[1]) <= 1:
                    events.append(("caught", v, s["pos"]))
                    s["rew"] -= .5
                    s["wood"] = 0
                    s["pos"] = s["start"]
                    w[0], w[1] = self.rng.choice([1, 30]), self.rng.randint(2, 29)
        sent = self.i % self.SEND_EVERY == 0
        if sent:
            for v in range(2):
                self.vs[v]["msg"] = self._message(v)
        return self._snap(events, sent), self.i >= self.ep_len

    def _snap(self, events, sent):
        vil = []
        for s in self.vs:
            vil.append(VillageSnap(pos=s["pos"], resource=s["res"], stock=s["stock"], stock_max=self.SMAX,
                                   walls=set(s["walls"]), message=list(s["msg"]), sent_now=sent,
                                   reward_total=s["rew"], carrying=s["wood"], carry_max=self.CAP))
        return Snapshot(self.i, self.ep_len, vil, [tuple(w) for w in self.wolves], events)

    def token_table(self):
        mean = ["target NE", "target NW", "target SE", "target SW"]
        pur = self.PUR[self.ckpt]
        out = {}
        for v in range(2):
            t = {k: ("unused", .10) for k in range(self.vocab)}
            for q in range(4):
                t[self.perm[v][q]] = (mean[q], max(0.0, pur[q] - .03 * v))
            out[v] = t
        return out


# --------------------------------------------------------------------------- #
# GIF / frame recorder (writes in a background thread so the UI never stalls)
# --------------------------------------------------------------------------- #
class Recorder:
    def __init__(self, root: Path, notify):
        self.dir = root / "recordings" / datetime.now().strftime("rec_%Y%m%d_%H%M%S")
        self.dir.mkdir(parents=True, exist_ok=True)
        self.q: queue.Queue = queue.Queue()
        self.n = 0
        self.next_t = 0.0
        self.notify = notify
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def push(self, surf, now):
        if now >= self.next_t:
            self.next_t = now + 1.0 / RECORD_FPS
            self.q.put((self.n, surf.copy()))
            self.n += 1

    def stop(self):
        self.q.put(None)

    def _run(self):
        paths = []
        while True:
            item = self.q.get()
            if item is None:
                break
            i, surf = item
            p = self.dir / f"frame_{i:04d}.png"
            pygame.image.save(surf, str(p))
            paths.append(p)
        if not paths:
            self.notify("recording was empty")
            return
        try:
            from PIL import Image
        except ImportError:
            self.notify(f"saved {len(paths)} frames to {self.dir} (pip install pillow for a GIF)")
            return
        imgs = []
        for p in paths:
            im = Image.open(p).convert("RGB")
            im = im.resize((int(im.width * .6), int(im.height * .6)), Image.LANCZOS)
            imgs.append(im.convert("P", palette=Image.ADAPTIVE, colors=128))
        gif = self.dir / "recording.gif"
        imgs[0].save(gif, save_all=True, append_images=imgs[1:], duration=int(1000 / RECORD_FPS), loop=0)
        self.notify(f"saved {gif}")


# --------------------------------------------------------------------------- #
# the app
# --------------------------------------------------------------------------- #
class App:
    def __init__(self, backend: Backend, args):
        pygame.init()
        self.be = backend
        self.args = args
        self.n = backend.grid
        tile = args.tile
        try:
            dh = pygame.display.get_desktop_sizes()[0][1]
            if dh > 0:
                tile = max(16, min(tile, (dh - 120 - 2 * MARGIN) // self.n))
        except Exception:
            pass
        self.tile = tile
        self.map_w = self.map_h = self.n * tile
        self.panel_x = 2 * MARGIN + self.map_w
        self.W = self.panel_x + PANEL_W + MARGIN
        self.H = self.map_h + 2 * MARGIN
        self.screen = pygame.display.set_mode((self.W, self.H))
        pygame.display.set_caption("Emergent Villages - live viewer")
        self.clock = pygame.time.Clock()
        self.purity_min = args.purity

        def font(sz, bold=False, italic=False):
            return pygame.font.SysFont("segoeui,helveticaneue,dejavusans,arial", sz, bold, italic)
        self.f_title, self.f_big = font(20, True), font(20, True)
        self.f_med, self.f_medb = font(15), font(15, True)
        self.f_small, self.f_smallb = font(12), font(12, True)
        self.f_ital = font(14, False, True)

        self.build_sprites()
        self.t = 0.0
        self.acc = 0.0
        self.frac = 1.0
        self.paused = bool(args.paused)
        self.speed_i = min(len(SPEEDS) - 1, max(0, args.speed))
        self.greedy = not args.sampled
        self.view = "observer"
        self.tab = False
        self.dim = 0.0
        self.show_help = False
        self.show_table = False
        self.toasts: list = []
        self.async_toasts: deque = deque()
        self.rec: Optional[Recorder] = None
        self.rec_threads: list = []
        self.running = True

        names = backend.checkpoints
        self.ckpt_i = names.index(args.ckpt) if args.ckpt in names else 0
        backend.load_checkpoint(names[self.ckpt_i])
        self.episode = 1
        self.seed = args.seed
        self.new_episode(same_seed=True)

    # ---- sprites / background ------------------------------------------------ #
    def build_sprites(self):
        ts = self.tile
        bg = pygame.Surface((self.map_w, self.map_h))
        for y in range(self.n):
            for x in range(self.n):
                h = (x * 73856093 ^ y * 19349663) & 0xFF
                base = (52 + (h % 9), 104 + (h % 13), 70 + (h % 7))
                if (x + y) % 2:
                    base = shade(base, .96)
                bg.fill(base, (x * ts, y * ts, ts, ts))
                if h % 11 == 0:                                   # grass tufts
                    pygame.draw.line(bg, shade(base, 1.25), (x * ts + ts * .3, y * ts + ts * .7),
                                     (x * ts + ts * .35, y * ts + ts * .5), 1)
        grid = pygame.Surface((self.map_w, self.map_h), pygame.SRCALPHA)
        for i in range(self.n + 1):
            pygame.draw.line(grid, (0, 0, 0, 26), (i * ts, 0), (i * ts, self.map_h))
            pygame.draw.line(grid, (0, 0, 0, 26), (0, i * ts), (self.map_w, i * ts))
        bg.blit(grid, (0, 0))
        self.bg = bg

        self.wall_sprites = []
        for col in VILLAGE_COLORS:
            s = pygame.Surface((ts, ts))
            s.fill(shade(col, .42))
            r = ts // 3
            for row in range(3):
                y0 = row * r
                pygame.draw.rect(s, col if row % 2 == 0 else shade(col, .88), (1, y0 + 1, ts - 2, r - 1))
                off = ts // 2 if row % 2 == 0 else ts // 4
                pygame.draw.line(s, shade(col, .45), (off, y0), (off, y0 + r), 1)
                if row % 2:
                    pygame.draw.line(s, shade(col, .45), (off + ts // 2, y0), (off + ts // 2, y0 + r), 1)
            pygame.draw.rect(s, shade(col, 1.2), (0, 0, ts, ts), 1)
            self.wall_sprites.append(s)

        self.tree_sprites = []
        for col in VILLAGE_COLORS:
            s = pygame.Surface((ts, ts), pygame.SRCALPHA)
            pygame.draw.ellipse(s, (*col, 170), (ts * .1, ts * .62, ts * .8, ts * .3), 2)
            pygame.draw.rect(s, (110, 76, 46), (ts * .44, ts * .5, ts * .12, ts * .32))
            for dx, dy, r in ((.5, .32, .24), (.34, .44, .17), (.66, .44, .17)):
                pygame.draw.circle(s, (34, 120, 62), (ts * dx, ts * dy), ts * r)
                pygame.draw.circle(s, (72, 170, 92), (ts * dx - 1, ts * dy - 1), ts * r * .6)
            self.tree_sprites.append(s)

        sh = pygame.Surface((ts, ts), pygame.SRCALPHA)
        pygame.draw.ellipse(sh, (0, 0, 0, 70), (ts * .2, ts * .66, ts * .6, ts * .2))
        self.shadow = sh

    # ---- episode / state ----------------------------------------------------- #
    def new_episode(self, same_seed: bool):
        if not same_seed:
            self.episode += 1
            self.seed = self.args.seed + self.episode - 1
        snap = self.be.reset(self.seed)
        self.ep_uid = getattr(self, "ep_uid", 0) + 1
        self.prev = self.snap = snap
        self.finished = False
        self.acc = 0.0
        self.frac = 1.0
        self.hist = [[0.0] for _ in range(4)]
        self.trails = [deque(maxlen=14), deque(maxlen=14)]
        self.bubbles = [None, None]          # (tokens, seconds_left)
        self.pulse = [1.0, 1.0]
        self.flashes: list = []
        self.births: dict = {}
        self.encl_cache: dict = {}
        self.tint_cache: dict = {}
        self.table = self.be.token_table()
        self._ingest(snap, first=True)

    def _ingest(self, snap: Snapshot, first=False):
        prev = self.prev
        for v, vs in enumerate(snap.villages):
            key = (self.ep_uid, v, len(vs.walls))
            if vs.enclosed is None:
                if key not in self.encl_cache:
                    self.encl_cache[key] = enclosed_tiles(vs.walls, self.n)
                vs.enclosed = self.encl_cache[key]
            if not first:
                for p in vs.walls - prev.villages[v].walls:
                    self.births[(v, *p)] = self.t
                if len(prev.villages[v].enclosed or ()) < 4 <= len(vs.enclosed):
                    self.toast(f"{VILLAGE_NAMES[v]} claimed territory: {len(vs.enclosed)} tiles")
                self.hist[v].append(vs.reward_total)
        for entry in getattr(snap, "extra_agents", []):
            if not first and len(entry) > 5:
                self.hist[entry[2]].append(entry[5])
            self.trails[v].append(vs.pos)
            if vs.sent_now and vs.message:
                self.bubbles[v] = (list(vs.message), BUBBLE_SECS)
                self.pulse[v] = 0.0
        for kind, v, pos in snap.events:
            if kind == "caught":
                self.flashes.append(dict(pos=pos, t=0.0, v=v))
                self.toast(f"A wolf caught the {VILLAGE_NAMES[v]} worker!")

    def advance(self):
        prev = self.snap
        snap, done = self.be.step(self.greedy)
        self.prev, self.snap = prev, snap
        self._ingest(snap)
        if done:
            self.finished = True
            self.end_t = self.t
            self.acc = 0.0

    # ---- toasts / io --------------------------------------------------------- #
    def toast(self, msg, secs=2.6):
        self.toasts.append([msg, secs])
        self.toasts = self.toasts[-4:]

    def screenshot(self):
        d = OUT_DIR / "screenshots"
        d.mkdir(exist_ok=True)
        p = d / datetime.now().strftime("shot_%Y%m%d_%H%M%S.png")
        pygame.image.save(self.screen, str(p))
        self.toast(f"screenshot saved: {p}")

    def toggle_record(self):
        if self.rec is None:
            self.rec = Recorder(OUT_DIR, lambda m: self.async_toasts.append(m))
            self.toast(f"recording to {self.rec.dir}")
        else:
            self.rec.stop()
            self.rec_threads.append(self.rec.thread)
            self.rec = None
            self.toast("recording stopped - writing GIF...")

    def cycle_checkpoint(self):
        names = self.be.checkpoints
        self.ckpt_i = (self.ckpt_i + 1) % len(names)
        self.be.load_checkpoint(names[self.ckpt_i])
        self.new_episode(same_seed=True)
        self.toast(f"checkpoint: {names[self.ckpt_i]}   (replaying seed {self.seed})")

    # ---- input --------------------------------------------------------------- #
    def on_key(self, k):
        if k == pygame.K_TAB:
            self.tab = not getattr(self, "tab", False)
            return
        if k == pygame.K_ESCAPE:
            if self.show_help or self.show_table:
                self.show_help = self.show_table = False
            else:
                self.running = False
        elif k == pygame.K_SPACE:
            self.paused = not self.paused
        elif k == pygame.K_UP:
            self.speed_i = min(len(SPEEDS) - 1, self.speed_i + 1)
        elif k == pygame.K_DOWN:
            self.speed_i = max(0, self.speed_i - 1)
        elif k == pygame.K_RIGHT and not self.finished:
            self.advance()
            self.acc = 0.0
        elif k == pygame.K_n:
            self.new_episode(same_seed=False)
            self.toast(f"new episode {self.episode} (seed {self.seed})")
        elif k == pygame.K_c:
            self.cycle_checkpoint()
        elif k == pygame.K_o:
            self.view = "observer"
        elif k == pygame.K_w:
            self.view = "worker"
        elif k == pygame.K_g:
            self.greedy = not self.greedy
            self.toast("greedy (argmax)" if self.greedy else "sampled (stochastic)")
        elif k == pygame.K_s:
            self.screenshot()
        elif k == pygame.K_v:
            self.toggle_record()
        elif k == pygame.K_h:
            self.show_help = not self.show_help
            self.show_table = False
        elif k == pygame.K_l:
            self.show_table = not self.show_table
            self.show_help = False

    # ---- update -------------------------------------------------------------- #
    def update(self, dt):
        self.t += dt
        while self.async_toasts:
            self.toast(self.async_toasts.popleft(), 5.0)
        playing = not self.paused and not self.finished
        if playing:
            self.acc += dt * SPEEDS[self.speed_i]
            k = 0
            while self.acc >= 1.0 and k < 10 and not self.finished:
                self.advance()
                self.acc -= 1.0
                k += 1
            self.acc = min(self.acc, 1.0)
            self.frac = min(1.0, self.acc * 4.0)
            for v in range(2):
                if self.bubbles[v]:
                    toks, left = self.bubbles[v]
                    left -= dt
                    self.bubbles[v] = (toks, left) if left > 0 else None
                self.pulse[v] = min(1.0, self.pulse[v] + dt / 0.8)
            for f in self.flashes:
                f["t"] += dt
        else:
            self.frac = 1.0
            if self.finished and not self.paused:
                for f in self.flashes:
                    f["t"] += dt
        self.flashes = [f for f in self.flashes if f["t"] < .8]
        for tt in self.toasts:
            tt[1] -= dt
        self.toasts = [t for t in self.toasts if t[1] > 0]
        goal = 1.0 if self.view == "worker" else 0.0
        self.dim += max(-1, min(1, goal - self.dim)) * min(1.0, dt * 8)
        if self.finished and self.args.autoloop and self.t - self.end_t > 3.0:
            self.new_episode(same_seed=False)

    # ---- map drawing --------------------------------------------------------- #
    def px(self, p):
        return (p[0] + .5) * self.tile, (p[1] + .5) * self.tile

    def lerp_pos(self, a, b):
        if abs(a[0] - b[0]) + abs(a[1] - b[1]) > 2:
            return b
        return lerp(a[0], b[0], self.frac), lerp(a[1], b[1], self.frac)

    def draw_map(self):
        ts = self.tile
        m = pygame.Surface((self.map_w, self.map_h))
        m.blit(self.bg, (0, 0))
        snap = self.snap
        mid = self.map_w // 2
        pygame.draw.line(m, (20, 30, 24), (mid, 0), (mid, self.map_h), 3)
        pygame.draw.line(m, (20, 30, 24), (0, mid), (self.map_w, mid), 3)

        for v, vs in enumerate(snap.villages):                       # territory tint
            if vs.enclosed:
                key = (self.ep_uid, len(vs.enclosed), len(vs.walls))
                c = self.tint_cache.get(v)
                if not c or c[0] != key:
                    s = pygame.Surface((self.map_w, self.map_h), pygame.SRCALPHA)
                    for (x, y) in vs.enclosed:
                        s.fill((*VILLAGE_COLORS[v], 54), (x * ts, y * ts, ts, ts))
                    c = self.tint_cache[v] = (key, s)
                m.blit(c[1], (0, 0))

        for v, vs in enumerate(snap.villages):                       # walls
            spr = self.wall_sprites[v]
            for (x, y) in vs.walls:
                m.blit(spr, (x * ts, y * ts))
                age = self.t - self.births.get((v, x, y), -9)
                if age < .45:
                    a = int(190 * (1 - age / .45))
                    flash = pygame.Surface((ts, ts), pygame.SRCALPHA)
                    flash.fill((255, 255, 255, a))
                    m.blit(flash, (x * ts, y * ts))

        for v, vs in enumerate(snap.villages):                       # resource spots
            x, y = vs.resource
            m.blit(self.tree_sprites[v], (x * ts, y * ts))
            bw, bx, by = ts - 2, x * ts + 1, y * ts - 6
            frac = max(0.0, min(1.0, vs.stock / max(vs.stock_max, 1e-6)))
            pygame.draw.rect(m, (14, 16, 20), (bx - 1, by - 1, bw + 2, 6), border_radius=3)
            col = mix((226, 70, 60), (90, 220, 110), min(1.0, frac * 1.3))
            if frac > 0:
                pygame.draw.rect(m, col, (bx, by, max(2, bw * frac), 4), border_radius=2)

        for v in range(2):                                            # trails
            tr = list(self.trails[v])
            for i, p in enumerate(tr[:-1]):
                a = (i + 1) / len(tr)
                cx, cy = self.px(p)
                pygame.draw.circle(m, mix((60, 100, 75), VILLAGE_COLORS[v], a * .8), (cx, cy), max(1.5, ts * .09 * a + 1))

        wpos = [self.lerp_pos(self.prev.villages[v].pos, snap.villages[v].pos) for v in range(2)]
        for i, w in enumerate(snap.wolves):                           # wolves
            pw = self.prev.wolves[i] if i < len(self.prev.wolves) else w
            cx, cy = self.px(self.lerp_pos(pw, w))
            pulse = .5 + .5 * math.sin(self.t * 7 + i)
            g = pygame.Surface((ts * 2, ts * 2), pygame.SRCALPHA)
            pygame.draw.circle(g, (255, 40, 40, int(50 + 50 * pulse)), (ts, ts), ts * (.7 + .1 * pulse))
            m.blit(g, (cx - ts, cy - ts))
            # wolf: grey body facing left, head/ears/snout, tail, legs
            grey, dark = (128, 134, 146), (82, 88, 102)
            pygame.draw.ellipse(m, grey, (cx - ts * .34, cy - ts * .16,
                                          ts * .68, ts * .34))
            pygame.draw.circle(m, grey, (cx - ts * .38, cy - ts * .14),
                               ts * .17)
            pygame.draw.polygon(m, dark, [(cx - ts * .52, cy - ts * .26),
                                          (cx - ts * .44, cy - ts * .44),
                                          (cx - ts * .34, cy - ts * .28)])
            pygame.draw.polygon(m, dark, [(cx - ts * .34, cy - ts * .28),
                                          (cx - ts * .24, cy - ts * .44),
                                          (cx - ts * .18, cy - ts * .26)])
            pygame.draw.polygon(m, grey, [(cx - ts * .62, cy - ts * .06),
                                          (cx - ts * .40, cy - ts * .16),
                                          (cx - ts * .40, cy + ts * .02)])
            pygame.draw.circle(m, (20, 20, 24), (cx - ts * .62, cy - ts * .06),
                               max(1.5, ts * .045))
            pygame.draw.circle(m, (255, 60, 50), (cx - ts * .42, cy - ts * .18),
                               max(1.5, ts * .05))
            pygame.draw.line(m, dark, (cx + ts * .32, cy - ts * .10),
                             (cx + ts * .52, cy - ts * .30),
                             max(2, int(ts * .10)))
            for lx in (-.24, -.08, .14, .28):
                pygame.draw.line(m, dark, (cx + ts * lx, cy + ts * .14),
                                 (cx + ts * lx, cy + ts * .34),
                                 max(2, int(ts * .08)))

        for v, vs in enumerate(snap.villages):                        # workers
            cx, cy = self.px(wpos[v])
            cy += math.sin(self.t * 5 + v * 2) * 1.0
            m.blit(self.shadow, (cx - ts / 2, cy - ts / 2))
            draw_person(m, cx, cy, ts * 1.3, VILLAGE_COLORS[v], walk=self.t * 9 + v * 2)
            self.txt(self._order_label(v), self.f_smallb, TXT,
                     (cx, cy - ts), "midbottom")
            if vs.carrying is not None and vs.carry_max:                # inventory pips
                for k in range(vs.carry_max):
                    pc = (205, 150, 80) if k < vs.carrying else (60, 60, 60)
                    pygame.draw.rect(m, pc, (cx - vs.carry_max * 2.5 + k * 5, cy + ts * .55, 4, 4))
                    pygame.draw.rect(m, (20, 20, 20), (cx - vs.carry_max * 2.5 + k * 5, cy + ts * .55, 4, 4), 1)

        # observer eyes linked to workers, symbol pill at link centre
        links = []
        for v, vs in enumerate(snap.villages):
            links.append((v, vs.observer_pos, wpos[v], vs.message))
        for entry in getattr(snap, "extra_agents", []):
            pos, resource, owner = entry[:3]
            obs_pos = (max(0, resource[0] - 2), max(0, resource[1] - 2))
            dx, dy = resource[0] - pos[0], resource[1] - pos[1]
            tok = (3 if dx > 0 else 2) if abs(dx) >= abs(dy) and dx \
                else (1 if dy > 0 else 0)
            links.append((owner, obs_pos, pos, [tok, owner]))
        for v, obs_pos, worker_pos, msg in links:
            col = VILLAGE_COLORS[v]
            ox, oy = self.px(obs_pos)
            wx, wy = self.px(worker_pos)
            # dashed link
            steps = max(2, int(((wx-ox)**2 + (wy-oy)**2) ** .5 // 10))
            for i in range(steps):
                if i % 2 == 0:
                    x1 = lerp(ox, wx, i / steps); y1 = lerp(oy, wy, i / steps)
                    x2 = lerp(ox, wx, (i + 1) / steps)
                    y2 = lerp(oy, wy, (i + 1) / steps)
                    pygame.draw.line(m, col, (x1, y1), (x2, y2), 2)
            # travelling pulse observer -> worker
            k = (self.t * .7 + v * .25) % 1.0
            pygame.draw.circle(m, (255, 255, 255),
                               (lerp(ox, wx, k), lerp(oy, wy, k)), 3)
            # blinking eye
            phase = (self.t + v * 1.3) % 3.2
            openness = .08 if phase < .16 else 1.0
            pygame.draw.circle(m, shade(col, .45), (ox, oy), ts * .52)
            pygame.draw.circle(m, col, (ox, oy), ts * .52, 2)
            draw_eye(m, ox, oy, ts * .42, col, openness,
                     glow=.5 if openness > .5 else 0.0)
            # symbol pill at centre of the link
            mx, my = (ox + wx) / 2, (oy + wy) / 2
            n = max(1, len(msg or []))
            pill = pygame.Rect(0, 0, n * 24 + 16, 30)
            pill.center = (mx, my)
            rrect(m, pill, (20, 22, 29), 15, col, 2)
            for i, tk in enumerate(msg or [0]):
                draw_symbol(m, tk, pill.x + 20 + i * 24, pill.centery, 8)

        for entry in getattr(snap, "extra_agents", []):
            pos, resource, owner = entry[:3]
            col = VILLAGE_COLORS[owner]
            rx, ry = resource
            m.blit(self.tree_sprites[owner], (rx * ts, ry * ts))
            cx, cy = self.px(pos)
            m.blit(self.shadow, (cx - ts / 2, cy - ts / 2))
            draw_person(m, cx, cy, ts * 1.3, col, walk=self.t * 9 + owner)
        env = getattr(self.be, "env", None)
        if env is not None and getattr(snap, "extra_agents", []):
            for owner in (2, 3):
                for (x, y) in env.grid.walls_of(owner):
                    m.blit(self.wall_sprites[owner], (x * ts, y * ts))

        r = self.be.patch_radius                                      # worker's 5x5 patch
        if self.dim > .01:
            dark = pygame.Surface((self.map_w, self.map_h), pygame.SRCALPHA)
            dark.fill((4, 6, 12, int(205 * self.dim)))
            for vs in snap.villages:
                px_, py_ = vs.pos
                dark.fill((0, 0, 0, 0), ((px_ - r) * ts, (py_ - r) * ts, (2 * r + 1) * ts, (2 * r + 1) * ts))
            m.blit(dark, (0, 0))
        for v, vs in enumerate(snap.villages):
            px_, py_ = vs.pos
            rect = pygame.Rect((px_ - r) * ts, (py_ - r) * ts, (2 * r + 1) * ts, (2 * r + 1) * ts)
            col = VILLAGE_COLORS[v]
            if self.dim > .3:
                pygame.draw.rect(m, col, rect, 2)
            else:
                for k in range(0, rect.w, 8):                          # faint dashed hint in observer view
                    pygame.draw.line(m, (*col,), (rect.x + k, rect.y), (rect.x + min(k + 4, rect.w), rect.y), 1)
                    pygame.draw.line(m, (*col,), (rect.x + k, rect.bottom - 1), (rect.x + min(k + 4, rect.w), rect.bottom - 1), 1)
                    pygame.draw.line(m, (*col,), (rect.x, rect.y + k), (rect.x, rect.y + min(k + 4, rect.h)), 1)
                    pygame.draw.line(m, (*col,), (rect.right - 1, rect.y + k), (rect.right - 1, rect.y + min(k + 4, rect.h)), 1)

        for v in range(2):                                            # speech bubbles
            if self.bubbles[v]:
                self.draw_bubble(m, v, wpos[v])

        for f in self.flashes:                                        # wolf-catch flash
            k = f["t"] / .8
            cx, cy = self.px(f["pos"])
            ring = pygame.Surface((self.map_w, self.map_h), pygame.SRCALPHA)
            pygame.draw.circle(ring, (255, 50, 50, int(230 * (1 - k))), (cx, cy), ts * (.6 + 2.6 * k), 4)
            pygame.draw.rect(ring, (255, 30, 30, int(120 * (1 - k))), (0, 0, self.map_w, self.map_h), 10)
            m.blit(ring, (0, 0))

        badge = ("OBSERVER VIEW  -  full map" if self.view == "observer"
                 else f"WORKER'S VIEW  -  {2 * r + 1}x{2 * r + 1} patch only")
        t = self.f_smallb.render(badge, True, TXT)
        alpha_rrect(m, (10, 10, t.get_width() + 20, 24), (10, 12, 18, 200), 12)
        m.blit(t, (20, 15))

        self.screen.blit(m, (MARGIN, MARGIN))
        pygame.draw.rect(self.screen, CARD_EDGE, (MARGIN - 2, MARGIN - 2, self.map_w + 4, self.map_h + 4), 2, border_radius=4)

    def draw_bubble(self, m, v, pos):
        toks, left = self.bubbles[v]
        ts = self.tile
        n = len(toks)
        sym_r = max(6, ts * .3)
        w = n * (sym_r * 2 + 6) + 12
        h = sym_r * 2 + 14
        age = BUBBLE_SECS - left
        rise = (1 - math.exp(-age * 9)) * 5
        a = int(255 * min(1.0, left / .35))
        cx, cy = self.px(pos)
        x = max(4, min(self.map_w - w - 4, cx - w / 2))
        above = cy - ts * .65 - h - 8 - rise > 34
        y = cy - ts * .65 - h - 8 - rise if above else cy + ts * .65 + 8 + rise
        s = pygame.Surface((w + 4, h + 14), pygame.SRCALPHA)
        by = 0 if above else 8
        rrect(s, (1, by, w, h), (246, 247, 252), 10, VILLAGE_COLORS[v], 3)
        tx = min(max(cx - x, 14), w - 14)
        tail = [(tx - 6, by + h - 1), (tx + 6, by + h - 1), (tx, by + h + 8)] if above else \
               [(tx - 6, by + 1), (tx + 6, by + 1), (tx, by - 8)]
        pygame.draw.polygon(s, (246, 247, 252), tail)
        pygame.draw.lines(s, VILLAGE_COLORS[v], False, tail, 3)
        pygame.draw.line(s, (246, 247, 252), tail[0], tail[1], 4)
        for i, tk in enumerate(toks):
            draw_symbol(s, tk, 7 + sym_r + i * (sym_r * 2 + 6), by + h / 2, sym_r)
        s.set_alpha(a)
        m.blit(s, (x, y))

    # ---- panel --------------------------------------------------------------- #
    def txt(self, text, font, color, pos, anchor="topleft"):
        img = font.render(text, True, color)
        r = img.get_rect(**{anchor: pos})
        self.screen.blit(img, r)
        return r

    def card(self, x, y, w, h):
        rrect(self.screen, (x, y, w, h), CARD, 14, CARD_EDGE)

    def chip(self, x, y, text, bg, fg=TXT):
        img = self.f_smallb.render(text, True, fg)
        r = pygame.Rect(x, y, img.get_width() + 18, 22)
        rrect(self.screen, r, bg, 11)
        self.screen.blit(img, (x + 9, y + 4))
        return r.width + 6

    def meaning(self, v, msg):
        if not msg:
            return None
        tab = self.table.get(v, {})
        parts = []
        for tk in msg:
            m, p = tab.get(tk, ("?", 0.0))
            if p <= self.purity_min:
                return None
            parts.append(m)
        return " + ".join(parts)

    def draw_panel(self):
        s = self.screen
        x, w = self.panel_x, PANEL_W
        y = MARGIN
        snap = self.snap
        # header
        hh = 90
        self.card(x, y, w, hh)
        self.txt("EMERGENT VILLAGES", self.f_title, TXT, (x + 16, y + 10))
        if self.finished:
            lab, col = "FINISHED", (255, 120, 120)
        elif self.paused:
            lab, col = "PAUSED", (255, 190, 70)
        else:
            lab, col = f"LIVE  {SPEEDS[self.speed_i]}/s", (110, 220, 140)
        r = self.txt(lab, self.f_smallb, col, (x + w - 16, y + 16), "topright")
        pygame.draw.circle(s, col, (r.left - 10, r.centery), 4)
        self.txt(f"step {snap.step:>3} / {snap.ep_len}", self.f_medb, TXT, (x + 16, y + 40))
        self.txt(f"episode {self.episode}", self.f_med, TXT_DIM, (x + 148, y + 40))
        self.txt(f"seed {self.seed}", self.f_med, TXT_DIM, (x + 245, y + 40))
        cx = x + 16
        cx += self.chip(cx, y + 64, f"ckpt: {self.be.checkpoints[self.ckpt_i]}", (52, 70, 120))
        cx += self.chip(cx, y + 64, "greedy" if self.greedy else "sampled", (60, 90, 70) if self.greedy else (110, 80, 50))
        cx += self.chip(cx, y + 64, f"view: {self.view}", (70, 60, 100))
        if self.be.wolves_enabled:
            self.chip(cx, y + 64, "wolves on", (130, 40, 44))
        y += hh + 8

        # view4-style: 4 equal village cards, stats + mini graph each
        extras = getattr(snap, "extra_agents", [])
        foot = 46
        avail = self.H - MARGIN - y - foot - 8
        n_cards = 4 if extras else 2
        ch = (avail - (n_cards - 1) * 6) // n_cards
        for v in range(2):
            self.draw_village_card4(v, x, y, w, ch)
            y += ch + 6
        for entry in extras:
            self.draw_extra_card4(entry, x, y, w, ch)
            y += ch + 6
        self.txt("Space pause   Up/Down speed   N new   C ckpt   O/W view   H help",
                 self.f_small, TXT_DIM, (x + 4, self.H - MARGIN - 36))
        self.txt("G greedy/sampled   L tokens   S screenshot   V record   Esc quit",
                 self.f_small, TXT_DIM, (x + 4, self.H - MARGIN - 18))

    def draw_village_card(self, v, x, y, w, h):
        s = self.screen
        col = VILLAGE_COLORS[v]
        vs = self.snap.villages[v]
        self.card(x, y, w, h)
        pygame.draw.rect(s, col, (x, y + 14, 5, h - 28), border_radius=3)
        pygame.draw.circle(s, col, (x + 24, y + 22), 7)
        self.txt(VILLAGE_NAMES[v], self.f_medb, TXT, (x + 38, y + 12))
        rw = vs.reward_total
        self.txt(f"reward {rw:+.2f}", self.f_medb, GOOD if rw >= 0 else (255, 140, 130), (x + w - 16, y + 12), "topright")

        # stats
        bw, gap = (w - 32 - 2 * 8) // 3, 8
        sy = y + 36
        items = [("STOCK", f"{vs.stock:.1f}", f"/ {vs.stock_max:g}"),
                 ("WALLS", f"{len(vs.walls)}", ""),
                 ("ENCLOSED", f"{len(vs.enclosed or ())}", "tiles")]
        for i, (lab, val, sub) in enumerate(items):
            bx = x + 16 + i * (bw + gap)
            rrect(s, (bx, sy, bw, 46), (24, 26, 34), 8)
            self.txt(lab, self.f_small, TXT_DIM, (bx + 10, sy + 5))
            r = self.txt(val, self.f_big, TXT, (bx + 10, sy + 14))
            if sub:
                self.txt(sub, self.f_small, TXT_DIM, (r.right + 4, sy + 22))
            if i == 0:
                frac = max(0, min(1, vs.stock / max(vs.stock_max, 1e-6)))
                pygame.draw.rect(s, (14, 16, 20), (bx + 10, sy + 39, bw - 20, 4), border_radius=2)
                pygame.draw.rect(s, mix((226, 70, 60), (90, 220, 110), min(1, frac * 1.3)),
                                 (bx + 10, sy + 39, max(2, (bw - 20) * frac), 4), border_radius=2)

        # observer --message--> worker
        cy = y + 104
        ex, wx = x + 52, x + w - 52
        a, b = ex + 30, wx - 26
        pygame.draw.line(s, (62, 68, 86), (a, cy), (b, cy), 3)
        if self.pulse[v] < 1.0:
            k = 1 - (1 - self.pulse[v]) ** 2
            pygame.draw.circle(s, mix(col, (255, 255, 255), .3), (lerp(a, b, k), cy), 6)
            pygame.draw.circle(s, col, (lerp(a, b, k), cy), 11, 2)
        blink = .12 if (self.t % 4.0) < .12 else 1.0
        draw_eye(s, ex, cy, 16, col, blink, glow=(1 - self.pulse[v]) * .9, dim=self.view == "worker")
        draw_person(s, wx, cy, 36, col, ring=self.view == "worker")
        self.txt("observer", self.f_small, TXT_DIM, (ex, cy + 17), "midtop")
        self.txt("worker", self.f_small, TXT_DIM, (wx, cy + 17), "midtop")
        msg = vs.message
        n = max(1, len(msg))
        pw = n * 26 + 18
        pill = pygame.Rect(0, 0, pw, 32)
        pill.center = ((a + b) // 2, cy)
        rrect(s, pill, (20, 22, 29), 16, col, 2)
        if msg:
            for i, tk in enumerate(msg):
                draw_symbol(s, tk, pill.x + 22 + i * 26, pill.centery, 9)
        else:
            self.txt("...", self.f_med, TXT_DIM, pill.center, "center")

        # translator subtitle
        m = self.meaning(v, msg)
        sub = pygame.Rect(x + 16, y + h - 25, w - 32, 22)
        if m:
            self.txt("translator:", self.f_small, TXT_DIM, (sub.x + 4, sub.y + 4))
            self.txt(f'"{m}"', self.f_ital, GOOD, (sub.x + 78, sub.y + 1))
        else:
            self.txt("translator:", self.f_small, TXT_DIM, (sub.x + 4, sub.y + 4))
            self.txt("unknown", self.f_ital, (112, 118, 136), (sub.x + 78, sub.y + 1))

    def draw_extra_card(self, entry, x, y, w, h):
        pos, resource, owner, stock, walls, reward = entry[:6]
        col = VILLAGE_COLORS[owner]
        self.card(x, y, w, h)
        pygame.draw.rect(self.screen, col, (x, y + 12, 5, h - 24),
                         border_radius=3)
        pygame.draw.circle(self.screen, col, (x + 24, y + 20), 7)
        self.txt(VILLAGE_NAMES[owner], self.f_medb, TXT, (x + 38, y + 10))
        self.txt(f"reward {reward:+.2f}", self.f_medb,
                 GOOD if reward >= 0 else (255, 140, 130),
                 (x + w - 16, y + 10), "topright")
        bw, gap = (w - 32 - 2 * 8) // 3, 8
        for i, (lab, val) in enumerate((("STOCK", f"{stock:.1f}"),
                                        ("WALLS", f"{walls}"),
                                        ("LEARNING", "demo"))):
            bx = x + 16 + i * (bw + gap)
            rrect(self.screen, (bx, y + 34, bw, 40), (24, 26, 34), 8)
            self.txt(lab, self.f_small, TXT_DIM, (bx + 10, y + 39))
            self.txt(val, self.f_big, TXT, (bx + 10, y + 48))
        draw_person(self.screen, x + w - 30, y + 62, 30, col,
                    walk=self.t * 9 + owner)

    def draw_village_card4(self, v, x, y, w, h):
        col = VILLAGE_COLORS[v]
        vs = self.snap.villages[v]
        self.card(x, y, w, h)
        pygame.draw.rect(self.screen, col, (x, y + 10, 5, h - 20),
                         border_radius=3)
        self.txt(VILLAGE_NAMES[v], self.f_medb, col, (x + 14, y + 6))
        order = self._order_label(v)
        self.txt(f"observer says: {order}", self.f_small, TXT,
                 (x + w - 14, y + 9), "topright")
        stats = [("REWARD", f"{vs.reward_total:+.1f}"),
                 ("STOCK", f"{vs.stock:.0f}"),
                 ("WALLS", f"{len(vs.walls)}/20"),
                 ("FOLLOWS", f"{vs.follows:.0f}%")]
        for i, (lab, val) in enumerate(stats):
            bx = x + 14 + i * ((w - 28) // 4)
            self.txt(lab, self.f_small, TXT_DIM, (bx, y + 29))
            self.txt(val, self.f_medb, TXT, (bx, y + 43))
        self._mini_graph(v, (x + 14, y + 65, w - 28, max(20, h - 73)))

    def draw_extra_card4(self, entry, x, y, w, h):
        pos, resource, owner, stock, walls, reward = entry[:6]
        col = VILLAGE_COLORS[owner]
        self.card(x, y, w, h)
        pygame.draw.rect(self.screen, col, (x, y + 10, 5, h - 20),
                         border_radius=3)
        self.txt(VILLAGE_NAMES[owner], self.f_medb, col, (x + 14, y + 6))
        self.txt("observer says: BUILD", self.f_small, TXT,
                 (x + w - 14, y + 9), "topright")
        stats = [("REWARD", f"{reward:+.1f}"), ("STOCK", f"{stock:.0f}"),
                 ("WALLS", f"{walls}/20"), ("FOLLOWS", "--")]
        for i, (lab, val) in enumerate(stats):
            bx = x + 14 + i * ((w - 28) // 4)
            self.txt(lab, self.f_small, TXT_DIM, (bx, y + 29))
            self.txt(val, self.f_medb, TXT, (bx, y + 43))
        self._mini_graph(owner, (x + 14, y + 65, w - 28, max(20, h - 73)))

    def _order_label(self, v):
        vs = self.snap.villages[v]
        dx = vs.resource[0] - vs.pos[0]
        dy = vs.resource[1] - vs.pos[1]
        if dx == 0 and dy == 0:
            return "HARVEST"
        if abs(dx) >= abs(dy) and dx:
            return "RIGHT" if dx > 0 else "LEFT"
        return "DOWN" if dy > 0 else "UP"

    def draw_curve(self, x, y, w, h):
        s = self.screen
        self.card(x, y, w, h)
        self.txt("episode reward (shared per village)", self.f_smallb, TXT_DIM, (x + 16, y + 10))
        pr = pygame.Rect(x + 46, y + 34, w - 46 - 18, h - 34 - 26)
        vals = [p for hh in self.hist for p in hh]
        refs = getattr(self.be, "reward_refs", {}) or {}
        lo = min([-6.0] + vals + list(refs.values())) - .3
        hi = max([4.5] + vals + list(refs.values())) + .3
        L = self.snap.ep_len

        def Y(val):
            return pr.bottom - (val - lo) / (hi - lo) * pr.h

        rrect(s, pr, (22, 24, 31), 6)
        need = (hi - lo) / max(1.0, pr.h / 22.0)
        step = next((c for c in (1, 2, 4, 5, 10, 20) if c >= need), 20)
        t = math.ceil(lo / step) * step
        while t <= hi:
            yy = Y(t)
            pygame.draw.line(s, (58, 62, 78) if t else (96, 102, 124), (pr.x, yy), (pr.right, yy), 1)
            self.txt(f"{t:g}", self.f_small, TXT_DIM, (pr.x - 6, yy), "midright")
            t += step
        for name, val in refs.items():
            dashed_line(s, (150, 156, 176), (pr.x, Y(val)), (pr.right, Y(val)))
            if pr.h >= 100:
                self.txt(f"{name} {val:+.1f}", self.f_small, (150, 156, 176), (pr.right - 4, Y(val) - 14), "topright")
        n_lines = 4 if getattr(self.snap, "extra_agents", []) else 2
        for v in range(n_lines):
            if not self.hist[v]:
                continue
            pts = [(pr.x + i / L * pr.w, Y(val)) for i, val in enumerate(self.hist[v])]
            if len(pts) > 1:
                pygame.draw.lines(s, VILLAGE_COLORS[v], False, pts, 2)
            ex, ey = pts[-1]
            pygame.draw.circle(s, VILLAGE_COLORS[v], (ex, ey), 4)
            pygame.draw.circle(s, (255, 255, 255), (ex, ey), 4, 1)
        self.txt("0", self.f_small, TXT_DIM, (pr.x, pr.bottom + 5), "topleft")
        self.txt(f"step {L}", self.f_small, TXT_DIM, (pr.right, pr.bottom + 5), "topright")
        lx = x + w - 16
        for v in range(n_lines - 1, -1, -1):
            val = self.hist[v][-1]
            r = self.txt(f"{VILLAGE_NAMES[v][-1]} {val:+.2f}", self.f_smallb, VILLAGE_COLORS[v], (lx, y + 10), "topright")
            lx = r.left - 14

    def _mini_graph(self, v, rect, labels=False):
        r = pygame.Rect(rect)
        rrect(self.screen, r, (20, 22, 29), 6)
        for pct in (25, 50, 75, 100):
            yy = r.bottom - 3 - pct / 100 * (r.h - 6)
            pygame.draw.line(self.screen, (48, 52, 68), (r.x, yy),
                             (r.right, yy))
            if labels:
                self.txt(f"{pct}%", self.f_small, TXT_DIM, (r.x + 4, yy + 1))
        data = self.hist[v][::max(1, len(self.hist[v]) // max(1, r.w))] \
            if self.hist[v] else [0.0]
        lo = min([-6.0] + data); hi = max([4.5] + data)
        pts = [(r.x + i / max(1, len(data) - 1) * (r.w - 4),
                r.bottom - 3 - (val - lo) / (hi - lo) * (r.h - 6))
               for i, val in enumerate(data)]
        if len(pts) > 1:
            pygame.draw.lines(self.screen, VILLAGE_COLORS[v], False, pts, 2)

    def draw_learning_tab(self):
        cw, ch = (self.W - 48) // 2, (self.H - 90) // 2
        self.txt("LEARNING: episode reward per village. TAB to go back",
                 self.f_medb, TXT, (16, 14))
        for v in range(4):
            x = 16 + (v % 2) * (cw + 16)
            y = 48 + (v // 2) * (ch + 16)
            self.card(x, y, cw, ch)
            val = self.hist[v][-1] if self.hist[v] else 0.0
            self.txt(f"{VILLAGE_NAMES[v]}   reward {val:+.2f}",
                     self.f_medb, VILLAGE_COLORS[v], (x + 14, y + 10))
            self._mini_graph(v, (x + 14, y + 38, cw - 28, ch - 52),
                             labels=True)

    # ---- overlays ------------------------------------------------------------ #
    def draw_overlays(self):
        s = self.screen
        mx, my = MARGIN, MARGIN
        # toasts
        ty = my + self.map_h - 14
        for msg, left in reversed(self.toasts):
            img = self.f_med.render(msg, True, TXT)
            r = pygame.Rect(mx + 12, ty - 30, img.get_width() + 24, 28)
            alpha_rrect(s, r, (12, 14, 20, int(225 * min(1, left / .4))), 14)
            img.set_alpha(int(255 * min(1, left / .4)))
            s.blit(img, (r.x + 12, r.y + 5))
            ty -= 34
        if self.rec is not None:
            on = int(self.t * 2) % 2 == 0
            r = pygame.Rect(mx + self.map_w - 92, my + 10, 82, 24)
            alpha_rrect(s, r, (12, 14, 20, 210), 12)
            if on:
                pygame.draw.circle(s, (240, 60, 60), (r.x + 14, r.centery), 6)
            self.txt("REC", self.f_smallb, TXT, (r.x + 28, r.y + 5))
            self.txt(f"{self.rec.n}f", self.f_small, TXT_DIM, (r.right - 8, r.y + 6), "topright")
        if self.finished:
            self.draw_end_banner()
        if self.show_help:
            self.draw_help()
        if self.show_table:
            self.draw_table()

    def panel_box(self, w, h):
        r = pygame.Rect(0, 0, w, h)
        r.center = (MARGIN + self.map_w // 2, MARGIN + self.map_h // 2)
        veil = pygame.Surface((self.map_w, self.map_h), pygame.SRCALPHA)
        veil.fill((4, 6, 12, 150))
        self.screen.blit(veil, (MARGIN, MARGIN))
        rrect(self.screen, r, (24, 27, 36), 16, (90, 98, 128), 2)
        return r

    def draw_end_banner(self):
        r = self.panel_box(420, 150)
        self.txt("EPISODE COMPLETE", self.f_title, TXT, (r.centerx, r.y + 18), "midtop")
        for v in range(2):
            rw = self.snap.villages[v].reward_total
            self.txt(f"{VILLAGE_NAMES[v]}   {rw:+.2f}   ({len(self.snap.villages[v].walls)} walls, "
                     f"{len(self.snap.villages[v].enclosed or ())} enclosed)", self.f_med, VILLAGE_COLORS[v],
                     (r.centerx, r.y + 56 + v * 26), "midtop")
        self.txt("N new episode    C next checkpoint, same seed", self.f_small, TXT_DIM, (r.centerx, r.bottom - 26), "midtop")

    def draw_help(self):
        rows = [("Space", "pause / resume"), ("Up / Down", "speed"), ("Right", "single step (when paused)"),
                ("N", "new episode, same checkpoint"), ("C", "next checkpoint, replay same seed"),
                ("O / W", "observer view / worker's view"), ("G", "greedy / sampled"),
                ("L", "token table (translator)"), ("S", "screenshot"), ("V", "start / stop recording"),
                ("H", "this help"), ("Esc", "close overlay / quit")]
        r = self.panel_box(470, 78 + len(rows) * 26)
        self.txt("KEYS", self.f_title, TXT, (r.x + 24, r.y + 16))
        for i, (k, d) in enumerate(rows):
            yy = r.y + 56 + i * 26
            kr = pygame.Rect(r.x + 24, yy, 96, 22)
            rrect(self.screen, kr, (46, 52, 70), 6)
            self.txt(k, self.f_smallb, TXT, kr.center, "center")
            self.txt(d, self.f_med, TXT_DIM, (r.x + 136, yy + 1))

    def draw_table(self):
        V = self.be.vocab
        rows = min(V, 16)
        r = self.panel_box(560, 118 + rows * 24)
        self.txt("TOKEN TABLE  (translator)", self.f_title, TXT, (r.x + 24, r.y + 16))
        self.txt(f"meaning shown only when purity > {self.purity_min:g}; otherwise 'unknown'",
                 self.f_small, TXT_DIM, (r.x + 24, r.y + 44))
        for v in range(2):
            cx = r.x + 24 + v * 270
            self.txt(VILLAGE_NAMES[v], self.f_smallb, VILLAGE_COLORS[v], (cx, r.y + 70))
            for tk in range(rows):
                m, p = self.table.get(v, {}).get(tk, ("?", 0.0))
                yy = r.y + 94 + tk * 24
                draw_symbol(self.screen, tk, cx + 10, yy + 9, 7)
                ok = p > self.purity_min
                self.txt(m if ok else "unknown", self.f_small, GOOD if ok else (112, 118, 136), (cx + 28, yy + 2))
                pygame.draw.rect(self.screen, (14, 16, 20), (cx + 128, yy + 6, 80, 6), border_radius=3)
                pygame.draw.rect(self.screen, GOOD if ok else (120, 90, 90), (cx + 128, yy + 6, 80 * max(0, min(1, p)), 6), border_radius=3)
                self.txt(f"{p:.2f}", self.f_small, TXT_DIM, (cx + 214, yy + 2))

    # ---- main loop ----------------------------------------------------------- #
    def draw(self):
        self.screen.fill(BG)
        if getattr(self, "tab", False):
            self.draw_learning_tab()
        else:
            self.draw_map()
            self.draw_panel()
        if self.rec is not None:
            self.rec.push(self.screen, self.t)        # captured before overlays
        self.draw_overlays()

    def run(self):
        while self.running:
            dt = min(self.clock.tick(60) / 1000.0, .1)
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    self.running = False
                elif e.type == pygame.KEYDOWN:
                    self.on_key(e.key)
            self.update(dt)
            self.draw()
            pygame.display.flip()
        if self.rec is not None:
            self.toggle_record()
        for th in self.rec_threads:
            th.join(timeout=60)
        pygame.quit()


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Emergent Villages live viewer")
    ap.add_argument("--backend", choices=["demo", "real"], default="real",
                    help="real = trained policies (default); demo = synthetic")
    ap.add_argument("--ckpt-dir", default="checkpoints")
    ap.add_argument("--checkpoint", default=None, help="explicit .pt path (real backend)")
    ap.add_argument("--demo-walls", action="store_true",
                    help="scripted demo staging: gradual random ring "
                         "blocks around a 4x4 interior (not learned)")
    ap.add_argument("--oracle-codebook-seed", type=int, default=None,
                    help="DESIGNED PROTOCOL scripted observer seed")
    ap.add_argument("--spawn-min", type=int, default=None, help="worker spawn distance (full training: 5..10)")
    ap.add_argument("--spawn-max", type=int, default=None)
    ap.add_argument("--ckpt", default=None, help="checkpoint name under --ckpt-dir (default: explicit --checkpoint, else full/final)")
    ap.add_argument("--tile", type=int, default=24, help="tile size in px (auto-shrinks to fit the screen)")
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--speed", type=int, default=4, help=f"index into {SPEEDS}")
    ap.add_argument("--vocab", type=int, default=8)
    ap.add_argument("--wolves", action="store_true")
    ap.add_argument("--sampled", action="store_true", default=True, help="start sampled (default; greedy loops)")
    ap.add_argument("--greedy", dest="sampled", action="store_false", help="start greedy")
    ap.add_argument("--paused", action="store_true")
    ap.add_argument("--autoloop", action="store_true", help="start a new episode 3 s after one ends")
    ap.add_argument("--purity", type=float, default=PURITY_MIN)
    ap.add_argument("--out", default=".", help="where screenshots/ and recordings/ go")
    args = ap.parse_args()
    global OUT_DIR
    OUT_DIR = Path(args.out)
    if args.backend == "real":
        be = EmergentBackend(args.ckpt_dir, wolves=args.wolves, vocab=args.vocab,
                             checkpoint=args.checkpoint,
                             spawn_min=args.spawn_min, spawn_max=args.spawn_max,
                             oracle_codebook_seed=args.oracle_codebook_seed,
                             demo_walls=args.demo_walls)
    else:
        be = DemoBackend(vocab=args.vocab, wolves=args.wolves)
    print(f"[view] mode={'sampled' if args.sampled else 'greedy'} "
          f"backend={args.backend}")
    App(be, args).run()


if __name__ == "__main__":
    main()