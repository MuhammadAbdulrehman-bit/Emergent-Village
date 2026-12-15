"""TEST: Messages
SPEC: Observer sends MSG_LEN tokens below VOCAB_SIZE; worker receives the
latest one; sending only every MESSAGE_INTERVAL steps; env never interprets
tokens.
"""
import numpy as np

from _helpers import check
import config as c
from villages.comms.messages import MessageChannel, validate_message

# Validity: MSG_LEN integer tokens, each below VOCAB_SIZE.
msg = validate_message([0, c.VOCAB_SIZE - 1])
check(msg.shape == (c.MSG_LEN,) and msg.dtype == np.int64, "valid message rejected")
for bad in ([1], [1, 2, 3], [0, c.VOCAB_SIZE], [-1, 0], [0.5, 1], [[1, 2]]):
    try:
        validate_message(bad)
        check(False, f"invalid message {bad} should raise")
    except ValueError:
        pass

# First message is accepted immediately; worker receives the latest one.
channel = MessageChannel()
check(list(channel.last_message) == [0] * c.MSG_LEN, "channel starts with zeros")
check(channel.send(0, [3, 4]), "first message should be accepted")
check(list(channel.last_message) == [3, 4], "worker must receive the latest message")

# Sending only every MESSAGE_INTERVAL steps; in between, the previous
# message stays active and new offers are refused, not queued.
for step in range(1, c.MESSAGE_INTERVAL):
    check(not channel.can_send(step), f"step {step} is inside the interval")
    check(not channel.send(step, [7, 7]), f"message at step {step} must be refused")
    check(list(channel.last_message) == [3, 4],
          "previous message must stay active inside the interval")
check(channel.can_send(c.MESSAGE_INTERVAL), "interval elapsed, sending allowed")
check(channel.send(c.MESSAGE_INTERVAL, [7, 7]), "message after interval accepted")
check(list(channel.last_message) == [7, 7], "latest message must replace the old")

# Tokens are plain integers: every token in range is equally acceptable,
# nothing is special-cased or interpreted.
for token in range(c.VOCAB_SIZE):
    fresh = MessageChannel()
    check(fresh.send(0, [token, token]), f"token {token} must be accepted")
    check(list(fresh.last_message) == [token, token], "tokens must pass through as-is")

# Channels are per-village: one village's message never reaches the other.
a, b = MessageChannel(), MessageChannel()
a.send(0, [1, 1])
check(list(b.last_message) == [0] * c.MSG_LEN, "messages must not leak between villages")

# Reset clears the message and the interval.
a.reset()
check(list(a.last_message) == [0] * c.MSG_LEN, "reset must clear the message")
check(a.can_send(0), "reset must clear the send interval")

print("messages OK")
