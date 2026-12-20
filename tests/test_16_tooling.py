"""TEST: Phase 5 tooling
SPEC: separate observer entropy coef; msg-len/vocab overrides saved in the
checkpoint and used by evaluation; evaluate spawn defaults from the
checkpoint; --log-csv rows; oracle quadrant token; plot_training PNGs;
evaluate ablation gap / usage-sorted token table / weighted purity /
greedy+sampled modes with >=50-episode ablation.
"""
import csv
import os
import subprocess
import sys
import tempfile

from _helpers import check
import config as c

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(*args):
    return subprocess.run([sys.executable, *args], cwd=ROOT,
                          capture_output=True, text=True, timeout=600)


# Oracle quadrant token: bit0 = right, bit1 = below.
from villages.training.oracle import oracle_message, quadrant_token
check(quadrant_token((5, 5), (9, 9)) == 3, "oracle SE quadrant")
check(quadrant_token((5, 5), (1, 9)) == 2, "oracle SW quadrant")
check(quadrant_token((5, 5), (9, 1)) == 1, "oracle NE quadrant")
check(quadrant_token((5, 5), (1, 1)) == 0, "oracle NW quadrant")

# Separate entropy coefs + msg/vocab overrides reach the trainer/env.
from villages.training.ppo import Trainer
trainer = Trainer(device="cpu", n_envs=2, rollout_steps=8,
                  entropy_coef=0.02, entropy_coef_obs=0.2,
                  msg_len=3, vocab_size=5, stage="full",
                  spawn_min=5, spawn_max=10)
check(trainer.entropy_coef == 0.02 and trainer.entropy_coef_obs == 0.2,
      "observer entropy coef must be separate from worker's")
check(trainer.observer.msg_len == 3 and trainer.observer.vocab_size == 5,
      "observer policy must use msg/vocab overrides")
check(trainer.worker.msg_len == 3 and trainer.worker.vocab_size == 5,
      "worker policy must use msg/vocab overrides")
obs = trainer.obs[0]
check(obs["v0_worker"]["message"].shape == (3,),
      "env messages must use the overridden length")
result = trainer.train_iteration()
check("entropy" in result["observer"] and "entropy" in result["worker"],
      "both entropies must be reported")

# Checkpoint meta round-trip; evaluate defaults spawn/msg/vocab from it.
import torch
from villages.training.checkpoints import (load_checkpoint_meta,
                                           save_checkpoint)
from villages.training.networks import ObserverPolicy, WorkerPolicy
with tempfile.TemporaryDirectory() as tmp:
    ckpt = os.path.join(tmp, "m.pt")
    o, w = ObserverPolicy(3, 5), WorkerPolicy(3, 5)
    save_checkpoint(ckpt, o, w, torch.optim.Adam(o.parameters()),
                    torch.optim.Adam(w.parameters()), 123,
                    meta={"msg_len": 3, "vocab_size": 5,
                          "spawn_min": 5, "spawn_max": 10})
    meta = load_checkpoint_meta(ckpt)
    check(meta == {"msg_len": 3, "vocab_size": 5,
                   "spawn_min": 5, "spawn_max": 10},
          f"checkpoint meta must round-trip, got {meta}")
    # Ablation wiring (>=50 episodes, both modes, scrambled) is checked
    # with run_episodes stubbed: really running 200 episodes here would
    # blow the test timeout on CPU. A real small evaluate runs below.
    import contextlib
    import io
    import evaluate as ev
    calls = []
    fake_totals = {v: {"reward": -1.0, "stock": 10, "walls": 1,
                       "enclosed": 0} for v in range(c.N_VILLAGES)}
    fake_log = ([((1, 2, 3), c.TASKS[0], 4, 'E far', 5)] * 30
                + [((0, 0, 0), c.TASKS[0], 7, 'W far', 6)] * 10)
    def fake_run(observer, worker, episodes, seed, **kw):
        calls.append((episodes, kw))
        return fake_totals, fake_log
    real_run, real_argv = ev.run_episodes, sys.argv
    ev.run_episodes = fake_run
    sys.argv = ["evaluate.py", "--checkpoint", ckpt, "--ablation",
                "--episodes", "5"]
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            ev.main()
    finally:
        ev.run_episodes, sys.argv = real_run, real_argv
    out_text = buf.getvalue()
    check(len(calls) == 10 and all(ep == 100 for ep, _ in calls),
          f"ablation must run >=100 episodes in both modes: {calls}")
    check([kw.get("scramble", False) for _, kw in calls] == [False, "uniform", "shuffle", False, "uniform", "shuffle",
           "shuffle_interval", "swap", ("constant", (1, 2, 3)),
           ("constant", (0, 0, 0))]
          and [kw["sample"] for _, kw in calls] == [False, False, False, True, True, True, True, True, True, True],
          f"ablation must scramble in greedy and sampled modes: {calls}")
    check(all(kw["spawn_min"] == 5 and kw["spawn_max"] == 10
              and kw["msg_len"] == 3 and kw["vocab_size"] == 5
              for _, kw in calls),
          f"evaluate must default to checkpoint values: {calls}")
    check("100 episodes/mode" in out_text
          and "msg_len=3" in out_text and "vocab=5" in out_text
          and "spawn=5..10" in out_text,
          f"evaluate header must show checkpoint values:\n{out_text}")
    check("greedy" in out_text and "sampled" in out_text,
          "evaluate must report greedy and sampled side by side")
    check(out_text.count("ablation gap:") == 6 and out_text.count("ablation gap (shuffle):") == 2,
          "ablation gap single number in both modes")
    check("usage-weighted purity (relative):" in out_text and "mutual information" in out_text,
          "weighted purity must be reported")
    ns = [int(line.rsplit("n=", 1)[1]) for line in out_text.splitlines()
          if line.startswith("  (") and "n=" in line]
    check(ns == [30, 10, 30, 10],
          f"token table must be sorted by usage, got {ns}")
# --log-csv writes one row per log line with the required columns.
with tempfile.TemporaryDirectory() as tmp:
    log_csv = os.path.join(tmp, "log.csv")
    out = run("train.py", "--stage", "start", "--steps", "8192",
              "--envs", "16", "--entropy-coef-obs", "0.1",
              "--msg-len", "3", "--vocab-size", "5",
              "--log-csv", log_csv, "--out", os.path.join(tmp, "ckpt"))
    check(out.returncode == 0, f"train failed: {out.stderr[-500:]}")
    with open(log_csv, newline="") as f:
        rows = list(csv.DictReader(f))
    check(rows and list(rows[0]) == ["step", "reward", "stock", "walls",
                                     "enclosed", "observer_entropy",
                                     "worker_entropy", "shaping_reward",
                                     "listener_kl"],
          f"log-csv columns wrong: {rows[:1]}")
    meta = load_checkpoint_meta(os.path.join(tmp, "ckpt", "final.pt"))
    check(meta.get("msg_len") == 3 and meta.get("vocab_size") == 5,
          "train must save msg/vocab overrides in the checkpoint")

    # plot_training reads CSVs and saves both PNGs in results/.
    results = os.path.join(tmp, "results")
    out = run("plot_training.py", log_csv, "--out-dir", results)
    check(out.returncode == 0, f"plot failed: {out.stderr[-500:]}")
    for name in ("reward.png", "observer_entropy.png"):
        path = os.path.join(results, name)
        check(os.path.exists(path)
              and open(path, "rb").read(8) == b"\x89PNG\r\n\x1a\n",
              f"{name} must be a real PNG")

# Oracle observer script trains the worker and prints a final reward.
out = run("run_oracle_observer.py", "--steps", "8192", "--envs", "16")
check(out.returncode == 0, f"oracle failed: {out.stderr[-500:]}")
check("final reward:" in out.stdout,
      f"oracle must print final reward:\n{out.stdout[-300:]}")

print("tooling OK")
