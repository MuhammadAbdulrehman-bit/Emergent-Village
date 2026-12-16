# Emergent Village

Emergent language in multi-agent RL: in each of two villages an **observer**
sees the whole map but can only send messages, and a **worker** acts but sees
only a 5x5 patch. Nobody defines what the message tokens mean. Both share one
reward — harvest resources, build walls, enclose territory — so if a code
helps, a code has to emerge.

PyTorch + pygame. Design rules live in [docs/DESIGN.md](docs/DESIGN.md);
every number lives in `config.py`.

## Setup

```powershell
python -m venv venv
venv\Scripts\activate
# CUDA build for an NVIDIA GPU (plain `pip install torch` is CPU-only):
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install numpy pygame
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## Run

```powershell
python run_tests.py                 # full spec suite
python run_random_episode.py        # one random-action episode
python run_random_episode.py --render
```

## Train

Two-stage curriculum. Stage 1 fixes the resource spots so the worker learns
to move and harvest; stage 2 randomises them each episode, so the observer's
message has to carry information the worker cannot see.

```powershell
python train.py --steps 32768 --envs 16                       # smoke run
python train.py --stage harvest --steps 1000000 --envs 32 --out checkpoints/harvest
python train.py --stage full --steps 2000000 --envs 32 --resume checkpoints/harvest/final.pt --out checkpoints/full
```

Checkpoints land in `checkpoints/<stage>/start|mid|final.pt`, metrics in
`runs/log.csv`. Watch `stock` climb first, then `walls` / `enclosed`.

## Evaluate

```powershell
python evaluate.py --checkpoint checkpoints/full/final.pt --ablation
python evaluate.py --checkpoint checkpoints/full/final.pt --render
```

Reports greedy-episode reward/stock/walls/enclosed, a token-meaning table
(which message goes with which resource zone, and how pure that mapping is),
and the scrambled-message ablation: if reward collapses when the worker
receives random messages, the invented code is carrying information.

## Layout

- `villages/env/` — grid, resources, walls/territory, agents, rewards,
  wolves (off by default), environment
- `villages/comms/` — message validity and send interval
- `villages/training/` — observer/worker policies, PPO, checkpoints, analysis
- `villages/render/` — pygame viewer (drawing only)
- `tests/` — spec tests, run with `python run_tests.py [name]`
