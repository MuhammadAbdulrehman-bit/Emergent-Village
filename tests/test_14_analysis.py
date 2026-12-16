"""TEST: Language analysis
SPEC: From a fake log of (message, task, zone) the token-meaning table is
correct; scrambled-message ablation runs.
"""
import numpy as np

from _helpers import check
from villages.training.analysis import (message_purity, run_ablation,
                                        scramble_messages,
                                        token_meaning_table)

log = [
    ((1, 2), "harvest", 5),
    ((1, 2), "harvest", 5),
    ((1, 2), "harvest", 6),
    ((3, 4), "build", 9),
    ((3, 4), "build", 9),
    ([5, 6], "harvest", 0),
]
table = token_meaning_table(log)
check(table[(1, 2)][("harvest", 5)] == 2, "meaning counts wrong")
check(table[(1, 2)][("harvest", 6)] == 1, "meaning counts wrong")
check(table[(3, 4)] == {("build", 9): 2}, "meaning counts wrong")
check(table[(5, 6)] == {("harvest", 0): 1}, "list messages must be handled")

purity = message_purity(table)
check(purity[(3, 4)] == 1.0, "single-meaning message must have purity 1")
check(abs(purity[(1, 2)] - 2 / 3) < 1e-9, "purity must be the majority share")

# Scrambled ablation: same messages, shuffled; a score that depends on the
# right message reaching the right worker must drop.
messages = [(i, i) for i in range(8)]
scrambled = scramble_messages(messages, np.random.default_rng(0))
check(sorted(scrambled) == sorted(messages), "scrambling must keep the messages")

def evaluate(msgs):
    return sum(1 for i, m in enumerate(msgs) if m == (i, i))

result = run_ablation(evaluate, messages, np.random.default_rng(1), repeats=5)
check(result["normal"] == 8, "normal score must use unscrambled messages")
check(result["scrambled"] < result["normal"],
      "scrambled messages must score worse when meaning matters")

print("analysis OK")
