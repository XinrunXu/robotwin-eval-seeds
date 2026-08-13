#!/usr/bin/env python3
"""Validate RoboTwin release manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def _validate(path: Path, expected_setting: str) -> set[str]:
    raw = path.read_bytes()
    data = json.loads(raw)
    assert data["schema_version"] == "robotwin-eval-seeds.v1"
    assert data["benchmark"] == "RoboTwin 2.0"
    assert data["setting"] == expected_setting
    assert data["instruction_type"] == "unseen"
    assert data["task_count"] == 50
    assert data["seeds_per_task"] == 100

    tasks = data["tasks"]
    instructions = data["instructions"]
    task_configs = data["task_configs"]
    assert len(tasks) == 50
    assert set(tasks) == set(instructions) == set(task_configs)

    total = 0
    for task_name, seeds in tasks.items():
        assert task_configs[task_name] == expected_setting
        assert len(seeds) == 100
        assert len(set(seeds)) == 100
        assert all(isinstance(seed, int) for seed in seeds)
        task_instructions = instructions[task_name]
        assert len(task_instructions) == 100
        for seed in seeds:
            instruction = task_instructions[str(seed)]
            assert isinstance(instruction, str) and instruction.strip()
        total += len(seeds)
    assert total == 5000

    print(
        f"PASS {expected_setting}: tasks=50 seeds=5000 instructions=5000 "
        f"sha256={hashlib.sha256(raw).hexdigest()}"
    )
    return set(tasks)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--clean",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "manifests/demo_clean.json",
    )
    parser.add_argument(
        "--randomized",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "manifests/demo_randomized.json",
    )
    args = parser.parse_args()

    clean_tasks = _validate(args.clean, "demo_clean")
    randomized_tasks = _validate(args.randomized, "demo_randomized")
    assert clean_tasks == randomized_tasks
    print("PASS cross-setting task coverage: 50/50")


if __name__ == "__main__":
    main()
