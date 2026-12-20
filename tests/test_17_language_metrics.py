"""TEST: language metrics + view.py link
SPEC: relative direction/distance meanings, MI in bits with max and
shuffled control, shuffle-control ablation pool, token tables in both
modes, >=100 episodes/mode, view.py EmergentBackend wired to real env.
"""
import os
import tempfile

from _helpers import check
import numpy as np

from villages.training.analysis import (mutual_information,
                                        relative_direction, relative_label,
                                        shuffled_mi)
check(relative_direction((5, 5), (9, 5)) == ("E", "mid"), "east mid")
check(relative_direction((5, 5), (5, 1)) == ("N", "mid"), "north mid")
check(relative_direction((5, 5), (12, 12)) == ("SE", "far"), "SE far")
check(relative_direction((5, 5), (6, 6)) == ("SE", "near"), "SE near")
check(relative_label((5, 5), (5, 5)) == "here near", "on resource")

# Perfect code: MI = 1 bit = max; shuffled control ~0.
pairs = [((i % 2, 6), "E far" if i % 2 else "W far") for i in range(200)]
mi, maximum = mutual_information(pairs)
check(abs(mi - 1.0) < 1e-9 and abs(maximum - 1.0) < 1e-9,
      f"perfect code MI must be 1/1 bits, got {mi}/{maximum}")
check(shuffled_mi(pairs, np.random.default_rng(0)) < 0.05,
      "shuffled MI control must be near zero")
# Useless code: same message for both directions -> MI 0.
pairs = [((6, 6), "E far" if i % 2 else "W far") for i in range(200)]
check(mutual_information(pairs)[0] == 0.0, "constant message MI must be 0")

# run_episodes: log carries relative labels; shuffle pool is used.
import torch
import evaluate as ev
from villages.training.networks import ObserverPolicy, WorkerPolicy
o, w = ObserverPolicy(), WorkerPolicy()
o.eval(); w.eval()
totals, log = ev.run_episodes(o, w, 2, 1000, sample=True,
                              spawn_min=5, spawn_max=10)
check(log and len(log[0]) == 4 and " " in log[0][3],
      f"log must carry relative labels: {log[:1]}")
pool = [entry[0] for entry in log]
totals2, _ = ev.run_episodes(o, w, 2, 1000, sample=True,
                             scramble="shuffle", shuffle_pool=pool,
                             spawn_min=5, spawn_max=10)
check(set(totals2) == {0, 1}, "shuffle-control run must complete")

# view.py backend: real env/checkpoint, snapshot + token table.
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import view
from villages.training.checkpoints import save_checkpoint
with tempfile.TemporaryDirectory() as tmp:
    ckpt = os.path.join(tmp, "final.pt")
    save_checkpoint(ckpt, o, w, torch.optim.Adam(o.parameters()),
                    torch.optim.Adam(w.parameters()), 0)
    be = view.EmergentBackend(checkpoint=ckpt, spawn_min=5, spawn_max=10)
    be.load_checkpoint(be.checkpoints[0])
    snap = be.reset(1000)
    check(len(snap.villages) == 2 and snap.villages[0].pos is not None,
          "backend reset must return a 2-village snapshot")
    for _ in range(12):
        snap, done = be.step(greedy=False)
    check(snap.step == 12, f"backend must step the real env, at {snap.step}")
    table = be.token_table()
    check(set(table) == {0, 1} and len(table[0]) == be.vocab,
          f"token table must cover both villages/vocab: {table}")

print("language metrics OK")

# view.py defaults must show the trained policy, not demo/start ckpt.
import inspect
src = inspect.getsource(view.main)
check('default="real"' in src, "view.py must default to the real backend")
check('default="full/final"' in src,
      "view.py must default to checkpoints/full/final")
