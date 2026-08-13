#!/usr/bin/env python3
"""Generate cached RoboTwin seed lists using the official scripted expert check."""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import copy
import json
import multiprocessing
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from hal.robotwin.environment import (
    RoboTwinEnvironment,
    RoboTwinSeedRejectedError,
)
from scripts import agent_eval_runtime
from scripts.eval_robotwin_agent import _select_tasks, _task_entries

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DRIVER_CONFIG = REPO_ROOT / "dev/robotwin_agent_eval_motus_pi05_scheme_a.json"
DEFAULT_OUTPUT = REPO_ROOT / "artifacts/robotwin_expert_seeds_demo_clean.json"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _resolve(path: Path) -> Path:
    path = path.expanduser()
    return path.resolve() if path.is_absolute() else (REPO_ROOT / path).resolve()


def _load_manifest(
    path: Path,
    *,
    start_seed: int,
    instruction_type: str,
) -> dict[str, Any]:
    payload = agent_eval_runtime.load_json(path)
    if payload:
        payload.setdefault("tasks", {})
        payload.setdefault("task_configs", {})
        payload.setdefault("instructions", {})
        payload.setdefault("next_seed", {})
        payload.setdefault("rejected", {})
        payload.setdefault("errors", {})
        existing_type = payload.get("instruction_type")
        if existing_type is not None and existing_type != instruction_type:
            raise RuntimeError(
                f"manifest instruction_type {existing_type!r} does not match "
                f"{instruction_type!r}"
            )
        payload["instruction_type"] = instruction_type
        return payload
    return {
        "schema_version": "AgenticVLA.robotwin_expert_seeds.v1",
        "updated_at": _utc_now(),
        "start_seed": start_seed,
        "tasks": {},
        "task_configs": {},
        "instruction_type": instruction_type,
        "instructions": {},
        "next_seed": {},
        "rejected": {},
        "errors": {},
    }


def _write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    manifest["updated_at"] = _utc_now()
    agent_eval_runtime.atomic_write_json(path, manifest)


def _validate_candidate(
    robotwin_base: dict[str, Any],
    task: dict[str, Any],
    candidate: int,
    episode_index: int,
    instruction_type: str,
    instruction_count: int,
) -> tuple[str, str | None, str | None]:
    robotwin = copy.deepcopy(robotwin_base)
    robotwin.update(
        {
            "task_name": task["task_name"],
            "task_config": task["task_config"],
            "instruction": task["instruction"],
        }
    )
    environment = RoboTwinEnvironment(
        robotwin_config=robotwin,
        evaluation_config={
            "seed": candidate,
            "episode_index": episode_index,
            "instruction": task["instruction"],
        },
    )
    try:
        episode_info = environment.validate_expert_seed()
        from description.utils.generate_episode_instructions import (
            generate_episode_descriptions,
        )

        info = episode_info.get("info", {})
        descriptions = generate_episode_descriptions(
            task["task_name"],
            [info],
            instruction_count,
        )
        if (
            not descriptions
            or instruction_type not in descriptions[0]
            or not descriptions[0][instruction_type]
        ):
            raise RuntimeError(
                f"no {instruction_type!r} instructions for "
                f"{task['task_name']} seed={candidate}"
            )
        instruction = str(np.random.choice(descriptions[0][instruction_type]))
    except RoboTwinSeedRejectedError as exc:
        return "rejected", str(exc), None
    except Exception as exc:
        return "error", f"{type(exc).__name__}: {exc}", None
    finally:
        environment.close()
    return "accepted", None, instruction


def _configure_worker_gpu(gpu_ids: tuple[str, ...]) -> None:
    """Bind each spawned worker to one physical GPU before SAPIEN imports."""
    identity = multiprocessing.current_process()._identity
    worker_index = (identity[-1] - 1) if identity else 0
    gpu_id = gpu_ids[worker_index % len(gpu_ids)]
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id
    print(
        f"[seed-worker] pid={os.getpid()} gpu={gpu_id}",
        flush=True,
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Select RoboTwin seeds accepted by the official scripted expert."
    )
    parser.add_argument("--driver-config", type=Path, default=DEFAULT_DRIVER_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--task", action="append", default=[])
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument(
        "--instruction-type",
        choices=("seen", "unseen"),
        default="unseen",
    )
    parser.add_argument("--start-seed", type=int, default=100000)
    parser.add_argument("--max-candidates-per-task", type=int, default=10000)
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of tasks to scan concurrently in isolated spawn processes.",
    )
    parser.add_argument(
        "--gpus",
        default=None,
        help=(
            "Comma-separated physical GPU ids assigned round-robin to spawn workers "
            "(example: 0,1). Omit to inherit CUDA_VISIBLE_DEVICES."
        ),
    )
    parser.add_argument("--resume", action="store_true")
    return parser


def main() -> int:
    args = _parser().parse_args()
    if args.count <= 0:
        raise SystemExit("--count must be positive")
    if args.max_candidates_per_task < args.count:
        raise SystemExit("--max-candidates-per-task must be at least --count")
    if args.workers <= 0:
        raise SystemExit("--workers must be positive")
    gpu_ids = (
        tuple(item.strip() for item in args.gpus.split(",") if item.strip())
        if args.gpus
        else ()
    )
    if args.gpus and not gpu_ids:
        raise SystemExit("--gpus must contain at least one GPU id")

    config_path = _resolve(args.driver_config)
    output_path = _resolve(args.output)
    if output_path.exists() and not args.resume:
        raise SystemExit(f"{output_path} exists; pass --resume or choose another output")
    base_config = agent_eval_runtime.load_json(config_path)
    tasks = _select_tasks(_task_entries(base_config), args.task)
    robotwin_base = copy.deepcopy(base_config.get("robotwin") or {})
    source = Path(str(robotwin_base.get("source_path", ""))).expanduser()
    robotwin_base["source_path"] = str(
        source.resolve() if source.is_absolute() else (REPO_ROOT / source).resolve()
    )
    manifest = _load_manifest(
        output_path,
        start_seed=args.start_seed,
        instruction_type=args.instruction_type,
    )

    states: list[dict[str, Any]] = []
    for task in tasks:
        name = task["task_name"]
        existing_config = manifest["task_configs"].get(name)
        if existing_config is not None and existing_config != task["task_config"]:
            raise RuntimeError(
                f"{name}: manifest task_config {existing_config!r} does not match "
                f"{task['task_config']!r}"
            )
        manifest["task_configs"][name] = task["task_config"]
        accepted = list(manifest["tasks"].get(name, []))
        instructions = manifest["instructions"].setdefault(name, {})
        backfill = [
            seed for seed in accepted if not str(instructions.get(str(seed), "")).strip()
        ]
        candidate = int(manifest["next_seed"].get(name, args.start_seed))
        print(f"\n{name}: have {len(accepted)}/{args.count}, next seed {candidate}")
        if len(accepted) < args.count or backfill:
            states.append(
                {
                    "task": task,
                    "accepted": accepted,
                    "backfill": backfill,
                    "candidate": candidate,
                    "tried": 0,
                }
            )

    _write_manifest(output_path, manifest)
    pending = iter(states)
    active: dict[
        futures.Future[tuple[str, str | None, str | None]],
        dict[str, Any],
    ] = {}
    context = multiprocessing.get_context("spawn")

    with futures.ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=context,
        initializer=_configure_worker_gpu if gpu_ids else None,
        initargs=(gpu_ids,) if gpu_ids else (),
    ) as executor:

        def submit(state: dict[str, Any]) -> None:
            backfill = state["backfill"]
            candidate = backfill[0] if backfill else state["candidate"]
            episode_index = (
                state["accepted"].index(candidate)
                if backfill
                else len(state["accepted"])
            )
            future = executor.submit(
                _validate_candidate,
                robotwin_base,
                state["task"],
                candidate,
                episode_index,
                args.instruction_type,
                args.count,
            )
            active[future] = state

        while len(active) < args.workers:
            try:
                submit(next(pending))
            except StopIteration:
                break

        while active:
            done, _ = futures.wait(active, return_when=futures.FIRST_COMPLETED)
            failure: str | None = None
            for future in done:
                state = active.pop(future)
                task = state["task"]
                name = task["task_name"]
                is_backfill = bool(state["backfill"])
                candidate = (
                    state["backfill"][0] if is_backfill else state["candidate"]
                )
                outcome, reason, instruction = future.result()

                if outcome == "accepted":
                    manifest["instructions"].setdefault(name, {})[
                        str(candidate)
                    ] = instruction
                    if is_backfill:
                        state["backfill"].pop(0)
                        display = "instruction backfilled"
                    else:
                        state["accepted"].append(candidate)
                        manifest["tasks"][name] = list(state["accepted"])
                        display = f"accepted {len(state['accepted'])}/{args.count}"
                elif outcome == "rejected":
                    if is_backfill:
                        state["backfill"].pop(0)
                        state["accepted"].remove(candidate)
                        manifest["tasks"][name] = list(state["accepted"])
                        manifest["instructions"].setdefault(name, {}).pop(
                            str(candidate),
                            None,
                        )
                        display = "removed after backfill rejection"
                    else:
                        display = "rejected"
                    manifest["rejected"].setdefault(name, {})[str(candidate)] = reason
                else:
                    if is_backfill:
                        state["backfill"].pop(0)
                        state["accepted"].remove(candidate)
                        manifest["tasks"][name] = list(state["accepted"])
                        manifest["instructions"].setdefault(name, {}).pop(
                            str(candidate),
                            None,
                        )
                        display = "removed after backfill error"
                    else:
                        display = "error"
                    manifest["errors"].setdefault(name, {})[str(candidate)] = reason

                if not is_backfill:
                    state["candidate"] += 1
                    state["tried"] += 1
                    manifest["next_seed"][name] = state["candidate"]
                _write_manifest(output_path, manifest)
                print(f"{name} seed {candidate}: {display}", flush=True)

                if len(state["accepted"]) >= args.count and not state["backfill"]:
                    continue
                if state["tried"] >= args.max_candidates_per_task:
                    failure = (
                        f"{name}: found only {len(state['accepted'])} expert-valid "
                        f"seeds after {state['tried']} candidates"
                    )
                    break
                submit(state)

            if failure is not None:
                for future in active:
                    future.cancel()
                raise RuntimeError(failure)

            while len(active) < args.workers:
                try:
                    submit(next(pending))
                except StopIteration:
                    break

    _write_manifest(output_path, manifest)
    print(f"\nWrote expert seed manifest: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
