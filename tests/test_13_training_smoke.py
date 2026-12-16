"""TEST: Training smoke test
SPEC: A few hundred headless steps run without error and losses are finite.
"""
import math

from _helpers import check
from villages.training.ppo import Trainer

trainer = Trainer(device="cpu", n_envs=4, rollout_steps=64, seed=0)
for _ in range(3):
    result = trainer.train_iteration()
    for role in ("observer", "worker"):
        for name, value in result[role].items():
            check(math.isfinite(value),
                  f"{role} {name} must be finite, got {value}")
check(trainer.global_step == 3 * 4 * 64, "global step must count env steps")

print("training smoke OK")
