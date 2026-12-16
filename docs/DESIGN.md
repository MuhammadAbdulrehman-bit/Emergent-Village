# Emergent Villages: Design

A multi-agent RL simulation in which agents invent a message code. In each
village an OBSERVER sees the whole map but can only send messages, and a
WORKER acts but sees only a small local patch. Nobody defines what the
messages mean. Both share one reward, so a language has to emerge if it
helps. Stack: PyTorch + pygame. All numbers live in `config.py`.

## Hard rules

1. The observer has no move/harvest/build. Its only action is a message.
2. The worker never sees the full map: only its local patch, its own (x, y),
   and the latest message. It never receives a zone id.
3. The environment never interprets message tokens. They are plain integers
   0..VOCAB_SIZE-1 with no hardcoded meanings.
4. No pygame imports outside `villages/render/`. The env runs headless.
5. All numbers come from `config.py`; no magic numbers.
6. One full square map shared by everyone. No preassigned village regions;
   territory is whatever a village walls off.
7. Walls of different villages never overlap or sit on another village's wall.
8. Same seed, same episode: one seeded generator, no global random.
9. Wolves and trading are off by default; hooks exist, behaviour is opt-in.

## World

Tiles are empty, resource, or wall (wall carries an owner id). The map edge
acts as a wall for the enclosure check. Village i owns RESOURCES[i], one spot
each: fixed positions for eval/demo, re-drawn per episode in training
respecting MIN_RESOURCE_DISTANCE and EDGE_MARGIN. A spot holds at most
RESOURCE_STOCK and regrows +1 every RESOURCE_REGROW_EVERY steps. Agents spawn
on free tiles within SPAWN_RADIUS of their own spot. No shared tiles, no
walking onto walls; walking into a wall, the edge, or another agent means
staying put.

## Agents

Slots are (observer, worker, trader); only the first
ACTIVE_AGENTS_PER_VILLAGE are active. The trader is inactive but the code
must not break when it is activated later.

- Observer observation: full-map channels (own walls, other walls, resource
  stock, worker positions, wolves) + last message + step counter. A new
  message is accepted only every MESSAGE_INTERVAL steps; the previous one
  stays active in between.
- Worker observation: local patch channels (own walls, other walls,
  resource, other agents, out-of-bounds, wolves), own (x, y) normalised to
  0..1, latest message, village stock.
- Worker actions: 0 no-op, 1-4 move up/down/left/right, 5 harvest (only on
  its own village's resource tile with stock > 0; one unit into the shared
  village stock, no carrying), 6-9 build up/down/left/right (costs WALL_COST;
  fails if stock is low, the tile is not empty, is a resource tile, is
  occupied, or is off the map).

## Communication

A message is MSG_LEN tokens, each 0..VOCAB_SIZE-1. The worker receives the
latest message of its own village only. The message is the only
observer-to-worker channel; there is no hidden shared state.

## Territory

A tile is enclosed for village v if it is unreachable from the open map
through non-wall tiles without crossing v's walls (the edge is a barrier):
flood fill from the map border treating only v's walls and the edge as
blocking. Open question: under this literal rule a pocket sealed against
the map edge does not count as enclosed; territory needs a fully closed
ring. A wall is "connected" if it touches (8-neighbourhood) a same-village
wall or the map edge.

## Reward

Shared per village, exactly these terms, no extra shaping:
R_STEP + R_HARVEST per unit harvested + R_WALL_CONNECTED per connected wall
placed + R_TERRITORY_TILE per newly enclosed tile. With wolves enabled,
WOLF_PENALTY per catch is added.

## Environment API

`villages/env/environment.py`: `reset(seed=None)` returns observations for
active agents; `step(actions)` takes a dict keyed by agent id
("v0_observer", "v0_worker", ...) and returns obs, rewards, done, info.
Episodes end at MAX_STEPS. Info exposes step, village stock, enclosed
count, wall count, last message per village, and wolf positions.
Observations are numpy arrays/dicts, PyTorch-ready.

## Training (Phase 2)

PPO with parameters shared across villages. The observer policy reads the
full map and outputs token logits; it is trained only on accepted-message
steps, with reward summed over the message interval. The worker policy
reads its patch plus the message and outputs action logits. Curriculum:
`--stage harvest` (fixed spots) then `--stage full` (randomised spots).
Checkpoints: start/mid/final per stage. See `train.py` and the README.

## Wolves (later phase, off by default)

With WOLVES_ENABLED (or `VillagesEnv(wolves_enabled=True)`), N_WOLVES wolves
spawn on free tiles at least WOLF_SPAWN_MIN_DISTANCE from any worker, chase
the nearest worker one tile per step along a shortest path that cannot pass
walls, and catch a worker by landing on its tile: the village takes
WOLF_PENALTY and the worker respawns near its resource spot. Wolves are
visible in both observations. Trading remains a hook only.

## Analysis

`villages/training/analysis.py` + `evaluate.py`: token-meaning table from a
(message, task, zone) log, message purity, and the scrambled-message
ablation as the causal test that the code carries information.
