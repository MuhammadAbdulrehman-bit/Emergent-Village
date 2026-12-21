"""SPEC: five cooperation demo scenarios, each a viewer command using the
oracle checkpoint with a distinct seed; --list and --dry-run work without
pygame or a checkpoint present."""

import subprocess
import sys

import demo_scenarios


def test_five_distinct_seeds():
    seeds = [seed for seed, _ in demo_scenarios.SCENARIOS]
    assert len(seeds) == 5
    assert len(set(seeds)) == 5


def test_commands_use_oracle_checkpoint_and_seed():
    for i, (seed, _note) in enumerate(demo_scenarios.SCENARIOS, start=1):
        cmd = demo_scenarios.scenario_command(i)
        assert "view.py" in cmd
        assert demo_scenarios.CHECKPOINT in cmd
        assert cmd[cmd.index("--seed") + 1] == str(seed)
        assert cmd[cmd.index("--oracle-codebook-seed") + 1] == "0"
        assert "--sampled" in cmd


def test_list_and_dry_run():
    out = subprocess.run(
        [sys.executable, "demo_scenarios.py", "--list"],
        capture_output=True, text=True, check=True).stdout
    assert out.count("Scenario ") == 5
    out = subprocess.run(
        [sys.executable, "demo_scenarios.py", "--scenario", "3", "--dry-run"],
        capture_output=True, text=True, check=True).stdout
    assert "--seed 777" in out


if __name__ == "__main__":
    test_five_distinct_seeds()
    test_commands_use_oracle_checkpoint_and_seed()
    test_list_and_dry_run()
    print("demo scenarios OK")
