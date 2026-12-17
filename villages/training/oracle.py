"""Oracle observer: hand-coded direction token, for ceiling checks only.

Token 0..3 in the first message slot encodes the quadrant of the resource
relative to the worker: bit 0 = resource is to the right (dx >= 0),
bit 1 = resource is below (dy >= 0). Remaining tokens are 0. This is a
diagnostic baseline -- it shows how well the worker can do when the
message is perfect -- not part of the emergent-language setup.
"""
import numpy as np

import config
from villages.env import agents as ag


def quadrant_token(worker_pos, resource_pos):
    dx = resource_pos[0] - worker_pos[0]
    dy = resource_pos[1] - worker_pos[1]
    return (1 if dx >= 0 else 0) + (2 if dy >= 0 else 0)


def oracle_message(env, village, msg_len=None):
    msg_len = config.MSG_LEN if msg_len is None else msg_len
    worker = ag.get_agent(env.agents, village, "worker")
    message = np.zeros(msg_len, dtype=np.int64)
    message[0] = quadrant_token(worker.position,
                                env.resources.position_of(village))
    return message
