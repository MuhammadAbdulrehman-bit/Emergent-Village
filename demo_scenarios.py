"""Five ready-made cooperation demo scenarios.

Each scenario uses the oracle (designed-protocol) checkpoint: the observer
sees the full map and sends direction messages, the worker follows them to
its resource and harvests. This shows observer/worker cooperation; it is
not evidence that a language emerged on its own.

Usage:
    python demo_scenarios.py --list
    python demo_scenarios.py --scenario 1
    python demo_scenarios.py --scenario 3 --dry-run
"""

from __future__ import annotations

import argparse
import random
import subprocess
import sys

CHECKPOINT = "checkpoints/oracle_smoke/final.pt"
CODEBOOK_SEED = 0

# (seed, what to point out while it runs)
SCENARIOS = [
    (1000, "Baseline layout: worker starts away from its resource, "
           "observer messages guide it in, harvesting begins."),
    (2026, "Different map layout: same cooperation, new resource positions."),
    (777, "Different spawn: worker must travel before it can harvest."),
    (4242, "Both villages active: each observer guides its own worker."),
    (9001, "Long run: watch stock and reward climb as harvesting repeats."),
]


def scenario_command(index: int) -> list[str]:
    """Viewer command for 1-based scenario index."""
    seed, _note = SCENARIOS[index - 1]
    return [
        sys.executable, "view.py",
        "--checkpoint", CHECKPOINT,
        "--oracle-codebook-seed", str(CODEBOOK_SEED),
        "--sampled",
        "--seed", str(seed), "--demo-walls",
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true",
                        help="list the five scenarios and exit")
    parser.add_argument("--scenario", type=int, choices=range(1, 6),
                        help="run this scenario (1-5)")
    parser.add_argument("--random-order", action="store_true",
                        help="shuffle scenario/seed order")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the command instead of running it")
    args = parser.parse_args()

    order = list(range(1, 6))
    if args.random_order:
        random.shuffle(order)
    if args.list or args.scenario is None:
        for i in order:
            seed, note = SCENARIOS[i - 1]
            print(f"Scenario {i} (seed {seed}): {note}")
            print("  " + " ".join(scenario_command(i)))
        return 0

    chosen = order[args.scenario - 1] if args.random_order \
        else args.scenario
    command = scenario_command(chosen)
    seed, note = SCENARIOS[chosen - 1]
    print(f"Scenario {chosen} (seed {seed}): {note}")
    print("Cooperation demo: observer sees the map but cannot act; "
          "worker acts but cannot see the full map; messages connect them.")
    if args.dry_run:
        print(" ".join(command))
        return 0
    return subprocess.call(command)


if __name__ == "__main__":
    raise SystemExit(main())
