"""TEST: Checkpoints
SPEC: Save then load gives identical weights; step count stored;
start/mid/final files created in checkpoints/.
"""
import os
import shutil
import tempfile

import torch

from _helpers import check
from villages.training.checkpoints import (checkpoint_files, load_checkpoint,
                                           save_checkpoint)
from villages.training.networks import ObserverPolicy, WorkerPolicy

tmp = tempfile.mkdtemp()
try:
    observer, worker = ObserverPolicy(), WorkerPolicy()
    o_opt = torch.optim.Adam(observer.parameters(), lr=3e-4)
    w_opt = torch.optim.Adam(worker.parameters(), lr=3e-4)

    files = checkpoint_files(os.path.join(tmp, "checkpoints"))
    check(set(files) == {"start", "mid", "final"},
          "start/mid/final checkpoint paths must exist")
    for name, step in (("start", 0), ("mid", 5000), ("final", 10000)):
        save_checkpoint(files[name], observer, worker, o_opt, w_opt, step)
        check(os.path.exists(files[name]), f"{name} checkpoint file not created")

    # Load into fresh networks: weights identical, step count stored.
    observer2, worker2 = ObserverPolicy(), WorkerPolicy()
    step = load_checkpoint(files["final"], observer2, worker2)
    check(step == 10000, "step count must be stored and restored")
    for (n1, p1), (n2, p2) in zip(observer.state_dict().items(),
                                  observer2.state_dict().items()):
        check(n1 == n2 and torch.equal(p1, p2),
              f"observer weight {n1} differs after load")
    for (n1, p1), (n2, p2) in zip(worker.state_dict().items(),
                                  worker2.state_dict().items()):
        check(n1 == n2 and torch.equal(p1, p2),
              f"worker weight {n1} differs after load")
    check(load_checkpoint(files["start"], observer2, worker2) == 0,
          "start checkpoint step must be 0")
finally:
    shutil.rmtree(tmp)

print("checkpoints OK")
