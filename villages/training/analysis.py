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


DIRECTIONS_8 = ["E", "SE", "S", "SW", "W", "NW", "N", "NE"]


def relative_direction(worker_pos, resource_pos):
    """(direction, distance_bucket) from worker to its resource.

    Direction is the nearest of 8 compass points (y grows downward, so
    dy > 0 is S); "here" when the worker stands on the resource.
    Bucket by Chebyshev distance: near <=2 (inside the 5x5 patch),
    mid 3..6, far >=7.
    """
    dx = resource_pos[0] - worker_pos[0]
    dy = resource_pos[1] - worker_pos[1]
    dist = max(abs(dx), abs(dy))
    bucket = "near" if dist <= 2 else "mid" if dist <= 6 else "far"
    if dx == 0 and dy == 0:
        return "here", bucket
    angle = np.arctan2(dy, dx)  # 0 = E, pi/2 = S (y down)
    idx = int(round(angle / (np.pi / 4))) % 8
    return DIRECTIONS_8[idx], bucket


def relative_label(worker_pos, resource_pos):
    direction, bucket = relative_direction(worker_pos, resource_pos)
    return f"{direction} {bucket}"


def meaning_table(log, index):
    """{message: Counter(meaning)} using log entry field `index`.

    Log entries are (message, task, zone, relative_label).
    """
    table = defaultdict(Counter)
    for entry in log:
        table[tuple(int(t) for t in entry[0])][entry[index]] += 1
    return dict(table)


def weighted_purity(table):
    purity = message_purity(table)
    total = sum(sum(c.values()) for c in table.values())
    if not total:
        return 0.0
    return sum(purity[m] * sum(c.values())
               for m, c in table.items()) / total


def _entropy_bits(counts):
    total = sum(counts)
    return -sum((c / total) * np.log2(c / total) for c in counts if c)


def mutual_information(pairs):
    """MI in bits between message and meaning, from (message, meaning)
    pairs. Also returns the maximum possible given the marginals,
    min(H(message), H(meaning))."""
    if not pairs:
        return 0.0, 0.0
    joint = Counter(pairs)
    msg_counts = Counter(m for m, _ in pairs)
    mean_counts = Counter(y for _, y in pairs)
    n = len(pairs)
    mi = sum((c / n) * np.log2((c * n) / (msg_counts[m] * mean_counts[y]))
             for (m, y), c in joint.items())
    maximum = min(_entropy_bits(msg_counts.values()),
                  _entropy_bits(mean_counts.values()))
    return float(mi), float(maximum)


def shuffled_mi(pairs, rng):
    """MI control: meanings permuted against messages (same marginals,
    correspondence destroyed). Near zero if the real MI is real."""
    if not pairs:
        return 0.0
    meanings = [y for _, y in pairs]
    order = rng.permutation(len(meanings))
    shuffled = [(pairs[i][0], meanings[order[i]]) for i in range(len(pairs))]
    return mutual_information(shuffled)[0]


def message_entropy_bits(log):
    """Entropy of the message distribution, bits; distinct count too."""
    counts = Counter(entry[0] for entry in log)
    return _entropy_bits(counts.values()), len(counts)


def purity_lift(table):
    """Usage-weighted purity as lift over majority-class baseline.

    Baseline = fraction of all uses belonging to the single most common
    meaning overall (what always guessing that meaning would score).
    Returns (weighted_purity, baseline, lift_ratio).
    """
    total = sum(sum(c.values()) for c in table.values())
    if not total:
        return 0.0, 0.0, 0.0
    overall = Counter()
    for counts in table.values():
        overall.update(counts)
    baseline = overall.most_common(1)[0][1] / total
    wp = weighted_purity(table)
    return wp, baseline, (wp / baseline if baseline else 0.0)
