"""TEST: extra sampled ablations + no-message resume compatibility
SPEC: interval-matched shuffle (held MESSAGE_INTERVAL steps), constant
message, cross-village swap, each behind --ablation sampled 100 eps
with reward gap printed; --no-message resumes legacy checkpoint.
"""
import contextlib
import io
import os
import sys
import tempfile

from _helpers import check
import config
import evaluate as ev
import torch
from villages.training.networks import ObserverPolicy, WorkerPolicy

observer, worker = ObserverPolicy(), WorkerPolicy()
observer.eval(); worker.eval()
seen = []
real_forward = worker.forward
def capture(obs):
    seen.append(obs["message"].clone().numpy())
    return real_forward(obs)
worker.forward = capture
pool = [(1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 6), (7, 7), (0, 0)]

# Interval-matched shuffle: held within each interval.
seen.clear()
ev.run_episodes(observer, worker, 1, 5, sample=True, spawn_min=5,
                spawn_max=10, scramble="shuffle_interval",
                shuffle_pool=pool, compute_listener_kl=False)
for start in range(0, 50, config.MESSAGE_INTERVAL):
    block = seen[start:start + config.MESSAGE_INTERVAL]
    check(all((m == block[0]).all() for m in block),
          f"interval shuffle must hold message for {config.MESSAGE_INTERVAL} steps")
check(any(not (seen[i] == seen[i + config.MESSAGE_INTERVAL]).all()
          for i in range(0, 50, config.MESSAGE_INTERVAL)),
      "interval shuffle must redraw at boundaries")

# Constant message: same fixed message every step, both villages.
seen.clear()
ev.run_episodes(observer, worker, 1, 5, sample=True, spawn_min=5,
                spawn_max=10, scramble=("constant", (3, 3)), compute_listener_kl=False)
check(all((m == 3).all() for m in seen),
      "constant ablation must send the fixed message always")

# Cross-village swap: worker msgs are the other village's, same episode.
seen.clear()
_, log = ev.run_episodes(observer, worker, 1, 5, sample=True,
                         spawn_min=5, spawn_max=10, scramble="swap", compute_listener_kl=False)
first_pair = [log[0][0], log[1][0]]   # v0, v1 observer messages, step 0
# Message sent at step 0 reaches workers at step 1.
check(tuple(seen[1][0]) == first_pair[1]
      and tuple(seen[1][1]) == first_pair[0],
      f"swap must exchange village messages: {seen[1]} vs {first_pair}")
worker.forward = real_forward

# --ablation wiring: extra sampled runs + gaps printed.
from villages.training.checkpoints import save_checkpoint
with tempfile.TemporaryDirectory() as tmp:
    ckpt = os.path.join(tmp, "m.pt")
    o, w = ObserverPolicy(), WorkerPolicy()
    save_checkpoint(ckpt, o, w, torch.optim.Adam(o.parameters()),
                    torch.optim.Adam(w.parameters()), 7,
                    meta={"msg_len": 2, "vocab_size": 8, "spawn_min": 5,
                          "spawn_max": 10})
    fake_totals = {v: {"reward": 1.0, "stock": 1, "walls": 0,
                       "enclosed": 0, "listener_kl": 0.1}
                   for v in range(2)}
    fake_log = [((6, 6), "harvest", 1, "E far", 5)] * 30 \
        + [((3, 6), "harvest", 1, "W far", 5)] * 20 \
        + [((7, 6), "harvest", 1, "N far", 5)] * 10
    calls = []
    def fake_run(observer_, worker_, episodes, seed, **kw):
        calls.append(kw)
        return fake_totals, fake_log
    real_run, real_argv = ev.run_episodes, sys.argv
    ev.run_episodes = fake_run
    sys.argv = ["evaluate.py", "--checkpoint", ckpt, "--ablation"]
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            ev.main()
    finally:
        ev.run_episodes, sys.argv = real_run, real_argv
    out = buf.getvalue()
    for needle in ("interval-matched shuffle", "cross-village swap",
                   "constant message (6, 6)", "constant message (3, 6)",
                   "constant message (7, 6)"):
        check(needle in out, f"missing {needle} in:\n{out}")
    extra = [c for c in calls if c.get("scramble") in
             ("shuffle_interval", "swap")
             or isinstance(c.get("scramble"), tuple)]
    check(len(extra) == 5 and all(c.get("sample") for c in extra),
          f"extra ablations must be 5 sampled runs: {calls}")

    # --no-message resumes a legacy (full/final-style) checkpoint:
    # architecture unchanged, only the embedding is zeroed.
    from villages.training.checkpoints import load_checkpoint
    from villages.training.ppo import Trainer
    trainer = Trainer(device="cpu", n_envs=2, rollout_steps=4,
                      no_message=True, stage="full", spawn_min=5,
                      spawn_max=10)
    step = load_checkpoint(ckpt, trainer.observer, trainer.worker,
                           trainer.observer_opt, trainer.worker_opt)
    check(step == 7 and trainer.worker.no_message
          and not trainer.worker.message_pathway,
          "no-message must resume legacy checkpoint architecture")

print("ablations OK")
