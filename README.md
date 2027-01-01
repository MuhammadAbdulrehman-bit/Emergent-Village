# Emergent Village

Emergent language in multi-agent reinforcement learning. Two villages share
one 32×32 grid. In each village an **observer** sees the whole map but can
only send discrete message tokens, and a **worker** acts (move, harvest,
build walls) while seeing only a 5×5 patch around itself. Nobody defines what
the tokens mean: the environment treats them as plain integers, so any code
the pair uses has to be learned from the shared reward (harvest resources,
build walls, enclose territory).

Design rules are in `docs/DESIGN.md`; every tunable number lives in
`config.py` (vocab size 8, message length 2, a message every 5 steps by
default).

![Emergent Village random-episode run (random baseline, not trained agent)](docs/screenshot.svg)

## Stack

Python, PyTorch (observer/worker policies, PPO), NumPy, pygame (viewer).
`requirements.txt` also lists gymnasium, pettingzoo, matplotlib, pyyaml,
tqdm and tensorboard, though the core training path only imports torch,
numpy and pygame.

## Setup

```bash
python -m venv venv
# activate the venv, then:
pip install -r requirements.txt
# For an NVIDIA GPU, install the CUDA build of torch instead of the CPU one:
# pip install torch --index-url https://download.pytorch.org/whl/cu124
```

No environment variables or API keys are needed.

## Run

```bash
python run_tests.py                  # spec test suite in tests/
python run_random_episode.py         # one random-action episode (baseline)
python run_random_episode.py --render
python view.py --backend demo        # synthetic demo viewer (see below)
python view.py --backend real --checkpoint <path-to-.pt>   # trained policies
```

`view.py` defaults to `--backend real` and looks for
`checkpoints/full/final.pt`, which is **not** in this repo — train first or
pass `--checkpoint`. The repo does ship a few early checkpoints under
`run_s0_harvest/` and `run_s0_full/`.

## Train

Two-stage curriculum: stage `harvest` fixes the resource spots so the worker
learns to move and harvest; stage `full` randomises them each episode, so the
observer's message has to carry information the worker cannot see. A third
stage, `start`, spawns workers next to their resource with harvest-only
reward.

```bash
python train.py --steps 32768 --envs 16                     # smoke run
python train.py --stage harvest --steps 1000000 --envs 32 --out checkpoints/harvest
python train.py --stage full --steps 2000000 --envs 32 \
    --resume checkpoints/harvest/final.pt --out checkpoints/full
```

Checkpoints (`start|mid|final.pt`) go to the `--out` directory; metrics are
appended to `runs/log.csv` (plot with `python plot_training.py runs/log.csv`).
Useful flags: `--channel gumbel` (Gumbel-softmax straight-through message
channel instead of REINFORCE-style PPO on tokens), `--no-message` (control
run with the worker's message input zeroed), `--message-pathway`,
`--spawn-min/--spawn-max`, `--msg-len`, `--vocab-size`, `--device`.

## Evaluate

```bash
python evaluate.py --checkpoint checkpoints/full/final.pt --ablation
python evaluate.py --checkpoint checkpoints/full/final.pt --render
```

Reports greedy-episode reward/stock/walls/enclosed, a token-meaning table
(which message accompanies which relative resource direction, and how pure
that mapping is), and — with `--ablation` — the scrambled-message control: if
reward collapses when the worker receives random messages, the learned code
is carrying information.

## Scripted baselines and demos (not learned)

These are hand-coded diagnostics. They are **designed/scripted, not emergent
or learned behaviour**, and must not be presented as results of training:

- `view.py --backend demo` — a synthetic stand-in world ("DemoBackend") that
  only exercises the viewer UI. Its workers follow a scripted
  harvest/build routine, its "messages" come from a fixed direction-to-token
  permutation, and its purity/skill numbers are hardcoded. The optional
  `--wolves` demo wolves are likewise scripted chasers.
- `run_oracle_observer.py` — trains the worker while the observer is replaced
  by a hand-coded oracle (`villages/training/oracle.py`) whose token encodes
  the resource's quadrant relative to the worker. A ceiling check for how
  well the worker can do with a perfect message; not part of the
  emergent-language setup.
- `run_scripted_worker.py` — a hand-coded BFS worker that reads the true
  resource position and harvests. Proves the environment is solvable and
  sets a non-learning reward ceiling.

## Structure

- `config.py` — all world/training constants
- `villages/env/` — grid, resources, walls/territory, agents, rewards,
  wolves, environment step logic
- `villages/comms/` — message validity and send interval
- `villages/training/` — observer/worker networks, PPO, checkpoints,
  analysis, oracle baseline
- `villages/render/` — pygame renderer (drawing only; the env runs headless)
- `train.py`, `evaluate.py`, `view.py`, `plot_training.py` — entry points
- `tests/` — spec tests, run via `python run_tests.py [name]`

## Limitations / not wired

- The third agent slot (trader) is reserved in config but inactive; trading
  is not implemented (`TRADE_ENABLED = False`).
- Wolves exist in the environment but are off by default
  (`WOLVES_ENABLED = False`); they are an opt-in later phase, not part of
  the base training setup.
- Whether a useful code actually emerges depends on the training run; use
  the token table and scrambled-message ablation in `evaluate.py` to check,
  rather than assuming it from reward alone.
- Training is compute-hungry: the default run is 2,000,000 steps across
  parallel envs and is meant for a GPU.
