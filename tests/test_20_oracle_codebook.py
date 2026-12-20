"""TEST: oracle codebook (DESIGNED protocol, not emergent)
SPEC: --codebook-seed permutation mapping, worker never told; resume/
steps/out/log-csv/shaping/pathway flags; message every step; oracle
evaluation true/shuffled/wrong; seed 0/1/2 comprehension matrix;
viewer oracle mode; designed-protocol labelling.
"""
import contextlib
import io
import os
import subprocess
import sys
import tempfile

from _helpers import check
import numpy as np
import torch
from villages.env.environment import VillagesEnv
from villages.training.oracle import (codebook_message,
                                      codebook_permutation,
                                      direction_index)
from villages.training.networks import ObserverPolicy, WorkerPolicy

# Permutation: deterministic per seed, differs across seeds, bijective.
check((codebook_permutation(0, 8) == codebook_permutation(0, 8)).all(),
      "codebook permutation must be deterministic")
check(not (codebook_permutation(0, 8) == codebook_permutation(1, 8)).all(),
      "different seeds must give different mappings")
check(sorted(codebook_permutation(2, 8).tolist()) == list(range(8)),
      "codebook mapping must be a permutation")
check(direction_index((0, 0), (5, 0)) == 0
      and direction_index((0, 0), (0, -5)) == 6
      and direction_index((2, 2), (2, 2)) == 8,
      "direction index: E=0, N=6, here=8")

# Message every step in codebook training env (interval 1).
from villages.training.ppo import Trainer
trainer = Trainer(device="cpu", n_envs=2, rollout_steps=4,
                  oracle_codebook_seed=0, message_pathway=True,
                  shaping_coef=0.05, stage="full", spawn_min=5,
                  spawn_max=10)
check(trainer.envs[0].channels[0].interval == 1,
      "codebook mode must send a fresh token every step")
result = trainer.train_iteration()
check("listener_kl" in result, "oracle training logs listener KL")

# run_oracle_observer flags: resume + out + log-csv + pathway + label.
with tempfile.TemporaryDirectory() as tmp:
    start = os.path.join(tmp, "start.pt")
    o, w = ObserverPolicy(), WorkerPolicy(message_pathway=True)
    from villages.training.checkpoints import (load_checkpoint_meta,
                                               save_checkpoint)
    save_checkpoint(start, o, w, torch.optim.Adam(o.parameters()),
                    torch.optim.Adam(w.parameters()), 100,
                    meta={"msg_len": 2, "vocab_size": 8,
                          "message_pathway": True})
    out_dir = os.path.join(tmp, "oracle0")
    log_csv = os.path.join(tmp, "oracle0.csv")
    proc = subprocess.run(
        [sys.executable, "run_oracle_observer.py", "--codebook-seed", "0",
         "--message-pathway", "--shaping-coef", "0.05",
         "--resume", start, "--steps", "8192", "--envs", "16",
         "--out", out_dir, "--log-csv", log_csv],
        capture_output=True, text=True, timeout=300)
    check(proc.returncode == 0, f"oracle script failed:\n{proc.stderr}")
    check("DESIGNED PROTOCOL" in proc.stdout
          and "final reward:" in proc.stdout,
          f"oracle output must be labelled designed:\n{proc.stdout}")
    meta = load_checkpoint_meta(os.path.join(out_dir, "final.pt"))
    check(meta.get("oracle_codebook_seed") == 0
          and meta.get("designed_protocol") is True
          and meta.get("message_interval") == 1,
          f"oracle checkpoint meta wrong: {meta}")
    check(os.path.exists(log_csv), "oracle --log-csv must write")

    # Oracle evaluation: true / shuffled / wrong, labelled, sampled.
    import evaluate as ev
    calls = []
    fake_totals = {v: {"reward": 1.0, "stock": 1, "walls": 0,
                       "enclosed": 0, "listener_kl": 0.1}
                   for v in range(2)}
    fake_log = [((1, 2), "harvest", 1, "E far", 5)] * 10
    def fake_run(observer_, worker_, episodes, seed, **kw):
        calls.append(kw)
        return fake_totals, fake_log
    real_run, real_argv = ev.run_episodes, sys.argv
    ev.run_episodes = fake_run
    sys.argv = ["evaluate.py", "--checkpoint",
                os.path.join(out_dir, "final.pt")]
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            ev.main()
    finally:
        ev.run_episodes, sys.argv = real_run, real_argv
    out = buf.getvalue()
    for needle in ("DESIGNED PROTOCOL", "true-codebook",
                   "shuffled-message", "wrong-codebook"):
        check(needle in out, f"oracle evaluate missing {needle}:\n{out}")
    seeds = [c.get("oracle_codebook_seed") for c in calls]
    check(seeds == [0, 0, 1], f"true/shuffled/wrong seeds wrong: {seeds}")
    check(all(c.get("sample") for c in calls),
          "oracle evaluation must be sampled")

    # Comprehension matrix across seeds 0,1,2.
    calls.clear()
    ev.run_episodes = fake_run
    sys.argv = ["evaluate.py", "--codebook-matrix",
                ",".join([os.path.join(out_dir, "final.pt")] * 3)]
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            ev.main()
    finally:
        ev.run_episodes, sys.argv = real_run, real_argv
    out = buf.getvalue()
    check("comprehension matrix" in out and "seed0" in out
          and "seed2" in out, f"matrix output wrong:\n{out}")
    check(len(calls) == 9, f"matrix must run 9 cells: {len(calls)}")

    # Viewer oracle mode: scripted observer messages reach the env.
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import view
    backend = view.EmergentBackend(
        checkpoint=os.path.join(out_dir, "final.pt"),
        spawn_min=5, spawn_max=10, oracle_codebook_seed=0)
    backend.load_checkpoint(backend.checkpoints[0])
    backend.reset(seed=1)
    snap, done = backend.step(greedy=False)
    check(backend.oracle_codebook_seed == 0
          and backend.env.channels[0].interval == 1,
          "viewer oracle mode must use scripted observer, interval 1")
    check(len(backend._log[0]) >= 1, "viewer must log oracle messages")

print("oracle codebook OK")
