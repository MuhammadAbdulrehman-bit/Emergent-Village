"""TEST: training aids behind flags, off by default
SPEC: --shaping-coef potential shaping annealed + logged separately +
stored/printed; --channel gumbel straight-through gradient to observer;
--message-pathway dedicated embedding + steps-since-message; metrics
(chance-corrected MI, distinct/entropy, purity lift, distance>=3,
listener KL); --no-message control. Default reward/eval unchanged.
"""
import os
import subprocess
import sys
import tempfile

from _helpers import check
import numpy as np
import torch

# Shaping math + anneal + separate logging.
from villages.training.ppo import Trainer, potential_shaping
check(abs(potential_shaping(5, 4) - (5 - 0.99 * 4)) < 1e-9,
      "F = gamma*Phi(s')-Phi(s), Phi=-distance")
t = Trainer(device="cpu", n_envs=2, rollout_steps=8, shaping_coef=0.1,
            stage="full", spawn_min=5, spawn_max=10)
t.total_steps_target = 100
check(abs(t.shaping_coef_current - 0.1) < 1e-9, "shaping starts at coef")
t.global_step = 50
check(abs(t.shaping_coef_current - 0.05) < 1e-9, "shaping anneals linearly")
t.global_step = 100
check(t.shaping_coef_current == 0.0, "shaping anneals to 0")
t.global_step = 0
result = t.train_iteration()
check("listener_kl" in result and "shaping_coef" in result,
      "training must log listener KL and shaping coef")
check(t.channel == "rl" and not t.message_pathway and not t.no_message,
      "aids off by default")

# Gumbel: worker loss gradient reaches observer parameters.
g = Trainer(device="cpu", n_envs=2, rollout_steps=8, channel="gumbel",
            stage="full", spawn_min=5, spawn_max=10)
check(g.message_pathway, "gumbel implies message pathway")
before = [p.detach().clone() for p in g.observer.parameters()]
g.train_iteration()
changed = any(not torch.equal(a, b) for a, b in
              zip(before, g.observer.parameters()))
check(changed, "gumbel update must change observer parameters")

# Message pathway: dedicated embedding, steps-since input, soft message.
from villages.env.environment import VillagesEnv
from villages.training.networks import WorkerPolicy
env = VillagesEnv(training=True, spawn_min=5, spawn_max=10)
obs = env.reset(seed=1)["v0_worker"]
check("steps_since_message" in obs, "worker obs carries steps-since")
net = WorkerPolicy(message_pathway=True)
check(hasattr(net, "message_embedding"), "dedicated embedding layer")
batch = {k: torch.as_tensor(v).unsqueeze(0) for k, v in obs.items()}
check(net(batch)[0].shape == (1, 10), "pathway forward shape")
batch["message_soft"] = torch.softmax(torch.randn(1, 2, 8), dim=-1)
check(net(batch)[0].shape == (1, 10), "soft message forward shape")

# No-message: embedding zeroed, output invariant to message tokens.
nm = WorkerPolicy(message_pathway=True, no_message=True)
nm.eval()
b1 = {k: torch.as_tensor(v).unsqueeze(0) for k, v in obs.items()}
b2 = dict(b1)
b2["message"] = torch.tensor([[7, 7]])
with torch.no_grad():
    check(torch.allclose(nm(b1)[0], nm(b2)[0]),
          "no-message worker must ignore message tokens")

# Metrics: entropy/distinct, purity lift, chance-corrected MI.
from villages.training.analysis import (meaning_table,
                                        message_entropy_bits,
                                        mutual_information, purity_lift,
                                        shuffled_mi)
log = [((i % 2, 6), "harvest", 1, "E far" if i % 2 else "W far", 5)
       for i in range(200)]
entropy, distinct = message_entropy_bits(log)
check(distinct == 2 and abs(entropy - 1.0) < 1e-9,
      f"entropy/distinct wrong: {entropy}/{distinct}")
wp, baseline, lift = purity_lift(meaning_table(log, 3))
check(wp == 1.0 and abs(baseline - 0.5) < 1e-9 and abs(lift - 2.0) < 1e-9,
      f"purity lift wrong: {wp}/{baseline}/{lift}")
pairs = [(e[0], e[3]) for e in log]
mi, _ = mutual_information(pairs)
corrected = mi - shuffled_mi(pairs, np.random.default_rng(0))
check(corrected > 0.9, f"chance-corrected MI must stay high: {corrected}")

# evaluate prints shaping/channel from checkpoint meta; distance>=3 +
# listener KL in output (stubbed run_episodes, wiring only).
import contextlib
import io
import evaluate as ev
from villages.training.checkpoints import save_checkpoint
from villages.training.networks import ObserverPolicy
with tempfile.TemporaryDirectory() as tmp:
    ckpt = os.path.join(tmp, "m.pt")
    o, w = ObserverPolicy(), WorkerPolicy(message_pathway=True,
                                         no_message=True)
    save_checkpoint(ckpt, o, w, torch.optim.Adam(o.parameters()),
                    torch.optim.Adam(w.parameters()), 7,
                    meta={"msg_len": 2, "vocab_size": 8, "spawn_min": 5,
                          "spawn_max": 10, "shaping_coef": 0.05,
                          "channel": "gumbel", "message_pathway": True,
                          "no_message": True})
    fake_totals = {v: {"reward": 0.0, "stock": 1, "walls": 0,
                       "enclosed": 0, "listener_kl": 0.25}
                   for v in range(2)}
    fake_log = log[:40]
    real_run, real_argv = ev.run_episodes, sys.argv
    ev.run_episodes = lambda *a, **k: (fake_totals, fake_log)
    sys.argv = ["evaluate.py", "--checkpoint", ckpt]
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            ev.main()
    finally:
        ev.run_episodes, sys.argv = real_run, real_argv
    out = buf.getvalue()
    for needle in ("shaping_coef=0.05", "channel=gumbel",
                   "message_pathway=True", "no_message=True",
                   "chance-corrected", "distinct messages used",
                   "message entropy", "lift", "distance>=3",
                   "listener KL"):
        check(needle in out, f"evaluate output missing {needle}:\n{out}")

print("training aids OK")
