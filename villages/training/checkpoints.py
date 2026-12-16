"""Save/load training checkpoints: both policies, both optimisers and the
global step count, so training can resume exactly where it stopped."""
import os

import torch


def save_checkpoint(path, observer, worker, observer_opt, worker_opt, step):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save({
        "step": step,
        "observer": observer.state_dict(),
        "worker": worker.state_dict(),
        "observer_opt": observer_opt.state_dict(),
        "worker_opt": worker_opt.state_dict(),
    }, path)
    return path


def load_checkpoint(path, observer, worker, observer_opt=None, worker_opt=None,
                    device="cpu"):
    data = torch.load(path, map_location=device, weights_only=True)
    observer.load_state_dict(data["observer"])
    worker.load_state_dict(data["worker"])
    if observer_opt is not None:
        observer_opt.load_state_dict(data["observer_opt"])
    if worker_opt is not None:
        worker_opt.load_state_dict(data["worker_opt"])
    return data["step"]


def checkpoint_files(directory):
    """The standard start/mid/final checkpoint paths for a run."""
    return {name: os.path.join(directory, f"{name}.pt")
            for name in ("start", "mid", "final")}
