"""Message validity and send-interval logic.

A message is MSG_LEN integer tokens, each in 0..VOCAB_SIZE-1. The
environment never interprets tokens -- they are plain integers, and any
meaning has to emerge from training. The message is the only channel from
observer to worker: no hidden shared state.

A new message is accepted only every MESSAGE_INTERVAL steps; between those
steps the previous message stays active.
"""
import numpy as np

import config


def validate_message(message, msg_len=None, vocab_size=None):
    msg_len = config.MSG_LEN if msg_len is None else msg_len
    vocab_size = config.VOCAB_SIZE if vocab_size is None else vocab_size
    """Return message as an int64 array, or raise ValueError if invalid."""
    tokens = np.asarray(message)
    if tokens.shape != (msg_len,):
        raise ValueError(
            f"message must have {msg_len} tokens, got shape {tokens.shape}")
    if not np.issubdtype(tokens.dtype, np.integer):
        raise ValueError("message tokens must be integers")
    if tokens.min() < 0 or tokens.max() >= vocab_size:
        raise ValueError(f"message tokens must be in 0..{vocab_size - 1}")
    return tokens.astype(np.int64)


class MessageChannel:
    """One village's observer-to-worker channel."""

    def __init__(self, msg_len=None, vocab_size=None, interval=None):
        self.msg_len = config.MSG_LEN if msg_len is None else msg_len
        self.vocab_size = (config.VOCAB_SIZE if vocab_size is None
                           else vocab_size)
        self.interval = (config.MESSAGE_INTERVAL if interval is None
                         else interval)
        self.reset()

    def reset(self):
        self.last_message = np.zeros(self.msg_len, dtype=np.int64)
        self._last_sent_step = None

    def steps_since_last(self, step):
        if self._last_sent_step is None:
            return self.interval
        return step - self._last_sent_step

    def can_send(self, step):
        return (self._last_sent_step is None
                or step - self._last_sent_step >= self.interval)

    def send(self, step, message):
        """Offer a message at this step. Returns True if it was accepted;
        if the interval has not elapsed the previous message stays active."""
        tokens = validate_message(message, self.msg_len, self.vocab_size)
        if not self.can_send(step):
            return False
        self.last_message = tokens
        self._last_sent_step = step
        return True
