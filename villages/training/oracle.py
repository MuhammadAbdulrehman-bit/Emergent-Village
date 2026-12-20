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


# --- Codebook oracle: DESIGNED protocol, not emergent -------------------
# A scripted observer sends one token encoding direction (8 compass +
# "here", distance bucket when vocabulary allows) under a random
# token-to-direction permutation fixed by --codebook-seed. The worker
# is never told the mapping; it must learn what each token means.
# Every output using this must be labelled a designed protocol.

def codebook_permutation(seed, size):
    return np.random.default_rng(seed).permutation(size)


def direction_index(worker_pos, resource_pos):
    """0..7 compass (E,SE,S,SW,W,NW,N,NE), 8 = here."""
    dx = resource_pos[0] - worker_pos[0]
    dy = resource_pos[1] - worker_pos[1]
    if dx == 0 and dy == 0:
        return 8
    import math
    angle = math.atan2(dy, dx)
    return int(round(angle / (math.pi / 4))) % 8


def distance_bucket(worker_pos, resource_pos):
    d = max(abs(resource_pos[0] - worker_pos[0]),
            abs(resource_pos[1] - worker_pos[1]))
    return 0 if d <= 2 else (1 if d <= 6 else 2)   # near / mid / far


def codebook_message(env, village, seed, msg_len=None, vocab_size=None):
    """Designed-protocol message for one village (see module note)."""
    msg_len = config.MSG_LEN if msg_len is None else msg_len
    vocab_size = config.VOCAB_SIZE if vocab_size is None else vocab_size
    worker = ag.get_agent(env.agents, village, "worker")
    resource = env.resources.position_of(village)
    direction = direction_index(worker.position, resource)
    bucket = distance_bucket(worker.position, resource)
    message = np.zeros(msg_len, dtype=np.int64)
    if vocab_size >= 27:
        symbol = (8 * 3 if direction == 8 else direction * 3 + bucket)
        message[0] = codebook_permutation(seed, 27)[symbol]
    elif vocab_size >= 9:
        message[0] = codebook_permutation(seed, 9)[direction]
        if msg_len > 1:
            message[1] = codebook_permutation(seed + 1000, 3)[bucket] \
                if direction != 8 else codebook_permutation(
                    seed + 1000, 3)[0]
    elif msg_len > 1:
        # vocab 8 cannot hold 9 symbols in one token: token 0 is the
        # permuted direction, token 1 the permuted bucket (3 = here).
        message[0] = codebook_permutation(seed, 8)[direction % 8]
        state = 3 if direction == 8 else bucket
        message[1] = codebook_permutation(seed + 1000, 4)[state]
    else:
        message[0] = codebook_permutation(seed, 8)[direction % 8]
    return message
