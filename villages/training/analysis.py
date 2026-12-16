"""Language analysis: what do the invented messages correlate with?

A log entry is (message, task, zone): the message the observer sent, what
the worker was doing, and which zone the relevant tile was in. The
token-meaning table counts, per message, how often each (task, zone)
occurred; a message that reliably means one thing has high purity.

The scrambled-message ablation replaces each message with a random other
message: if performance collapses, the worker was really using the
language; if nothing changes, it was ignoring it.
"""
from collections import Counter, defaultdict

import numpy as np


def token_meaning_table(log):
    """{message_tuple: Counter({(task, zone): count})} from a log of
    (message, task, zone) entries."""
    table = defaultdict(Counter)
    for message, task, zone in log:
        table[tuple(int(t) for t in message)][(task, zone)] += 1
    return dict(table)


def message_purity(table):
    """{message: fraction of its uses that are its most common meaning}."""
    return {message: counts.most_common(1)[0][1] / sum(counts.values())
            for message, counts in table.items()}


def scramble_messages(messages, rng):
    """A shuffled copy of messages, so each worker gets a wrong message."""
    order = rng.permutation(len(messages))
    return [messages[i] for i in order]


def run_ablation(evaluate, messages, rng, repeats=1):
    """Compare evaluate(messages) against evaluate(scrambled messages).

    evaluate takes a list of messages and returns a score (higher better).
    Returns {"normal": score, "scrambled": mean scrambled score}.
    """
    normal = evaluate(list(messages))
    scrambled = [evaluate(scramble_messages(messages, rng))
                 for _ in range(repeats)]
    return {"normal": normal, "scrambled": float(np.mean(scrambled))}
