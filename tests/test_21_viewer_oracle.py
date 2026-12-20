"""TEST: viewer backend reproduces evaluate.py oracle behaviour
SPEC: explicit --checkpoint wins over discovery; pathway/interval/spawn
from checkpoint meta; headless 20 episodes oracle_smoke seed0 mean
reward > +2 and seed1 mean reward < 0 (when checkpoint present).
"""
import os
import tempfile

from _helpers import check
import torch
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import view
from villages.training.checkpoints import save_checkpoint
from villages.training.networks import ObserverPolicy, WorkerPolicy

# Explicit checkpoint must not be overridden by full/final discovery.
with tempfile.TemporaryDirectory() as tmp:
    for sub in ("full", "oracle_smoke"):
        os.makedirs(os.path.join(tmp, sub))
        o, w = ObserverPolicy(), WorkerPolicy(message_pathway=True)
        save_checkpoint(
            os.path.join(tmp, sub, "final.pt"), o, w,
            torch.optim.Adam(o.parameters()),
            torch.optim.Adam(w.parameters()), 1,
            meta={"msg_len": 2, "vocab_size": 8, "spawn_min": 5,
                  "spawn_max": 10, "message_pathway": True,
                  "channel": "oracle", "oracle_codebook_seed": 0,
                  "message_interval": 1, "designed_protocol": True})
    explicit = os.path.join(tmp, "oracle_smoke", "final.pt")
    backend = view.EmergentBackend(ckpt_dir=tmp, checkpoint=explicit,
                                   oracle_codebook_seed=0)
    check(backend.ckpt == explicit and backend.checkpoints[0] == explicit,
          f"explicit checkpoint must load first, got {backend.ckpt}")
    backend.load_checkpoint(backend.ckpt)
    check(backend.message_pathway and backend.message_interval == 1
          and backend.spawn_min == 5 and backend.spawn_max == 10
          and backend.channel == "oracle",
          "viewer must take pathway/interval/spawn/channel from meta")
    backend.reset(seed=1000)
    check(backend.env.channels[0].interval == 1,
          "viewer env must use scripted-observer interval 1")

# Real oracle checkpoint: headless reward assertions.
ckpt = os.path.join("checkpoints", "oracle_smoke", "final.pt")
if os.path.exists(ckpt):
    for seed, bound, sign in ((0, 2.0, 1), (1, 0.0, -1)):
        backend = view.EmergentBackend(checkpoint=ckpt,
                                       oracle_codebook_seed=seed)
        backend.load_checkpoint(backend.ckpt)
        rewards = []
        for ep in range(20):
            backend.reset(seed=1000 + ep)
            done = False
            while not done:
                snap, done = backend.step(greedy=False)
            rewards.extend(backend._reward)
        mean = sum(rewards) / len(rewards)
        print(f"oracle_smoke viewer seed{seed}: mean reward {mean:.2f}")
        check(mean * sign > bound * sign,
              f"viewer seed{seed} mean reward {mean:.2f} violates bound")
else:
    print("checkpoints/oracle_smoke/final.pt absent here; "
          "reward assertions run where the checkpoint exists")

print("viewer oracle OK")
