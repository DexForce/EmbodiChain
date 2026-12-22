# ----------------------------------------------------------------------------
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------

"""Collect one training run (one task, one method, one seed) into one record.

``start <run dir> [--resumed-from <checkpoint>]``
    Call it right before the training command. Appends the start time, the
    code version and the state of the GPU that ``trainer.device`` of
    ``<run dir>/agent.yaml`` is on to ``<run dir>/start.json``, and the step
    of the checkpoint the training resumes from.

``last <run dir> [<run dir of a continuation> ...]``
    Prints the last evaluated checkpoint, the one the parameter sweep runs on.

``record <run dir> [<run dir of a continuation> ...]``
    Call it after the checkpoints were evaluated with ``score_worlds``. Writes
    ``<run dir>/run_record.json`` from::

        start.json                               start of each training process, code, machine
        train.rc                                 exit code of the training process
        outputs/*/configs/{train,gym}.yaml       the settings the trainer saved
        outputs/*/checkpoints/*_step_<steps>.pt  steps (file name) and save time (file time)
        outputs/*/logs/**/events.out.tfevents.*  the trainer's log (tb_summary)
        tests/*.json, sweep/*.json               the evaluations of score_worlds

A run directory is the working directory the training command was started in,
so the trainer's own ``outputs/<exp_name>_<stamp>/`` lies inside it. A resumed
run is either started again in the same directory (``start`` is called again)
or continued in a second directory that is passed after the first. The
training time of a checkpoint is its file time minus the start time of its
process, plus the training time of the checkpoint that process resumed from.
A process whose start names no checkpoint is taken to continue from the last
checkpoint before the first one it saved.
Make the record where the files were written, or copy them with their times.

Run: python -m scripts.benchmark.rl.training_runs.collect_run record <run dir>
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import time
from typing import Any

from .tb_summary import summarize_files

__all__ = [
    "RECORD_SCHEMA",
    "budget_steps",
    "build_record",
    "checkpoint_files",
    "code_state",
    "gather",
    "gpu_state",
    "main",
    "record_start",
    "step_of",
    "steps_per_update",
]

RECORD_SCHEMA = 1
#: ``(record key, distribution names tried in order)`` of the recorded versions.
_PACKAGES = (
    ("embodichain", ("embodichain",)),
    ("dexsim", ("dexsim_engine", "dexsim")),
    ("torch", ("torch",)),
    ("warp-lang", ("warp-lang",)),
    ("newton", ("newton",)),
    ("mujoco", ("mujoco",)),
    ("mujoco-warp", ("mujoco-warp",)),
)
#: Exit codes of a training process that was stopped from outside.
_STOP_CODES = (143, 137, 130, -15, -9, -2)


def step_of(path: Path) -> int:
    """Return the environment-step count in a checkpoint or result file name."""
    match = re.search(r"_step_(\d+)", path.name)
    if match is None:
        raise ValueError(f"{path.name} carries no '_step_<steps>' in its name.")
    return int(match.group(1))


def checkpoint_files(output: Path) -> list[Path]:
    """Return the periodic checkpoints of one trainer output directory, by step.

    The ``*_best_step_*`` copies that in-trainer evaluation saves are not part
    of the schedule and are left out.
    """
    return sorted(
        (
            path
            for path in (output / "checkpoints").glob("*_step_*.pt")
            if "_best_step_" not in path.name
        ),
        key=step_of,
    )


def _rollouts_per_update(trainer: Mapping[str, Any]) -> int:
    """Return the rollouts one update of the differentiable trainer collects.

    ``FullBPTTStrategy`` and ``CheckpointedBPTTStrategy`` accumulate the
    gradient of ``gradient_accumulation_steps`` rollouts into one update; the
    other rollout modes do not read the setting.
    """
    mode = str(trainer.get("rollout_mode", "segmented")).strip().lower()
    if mode not in ("complete", "full_bptt", "checkpointed_bptt", "checkpointed"):
        return 1
    return int(trainer.get("gradient_accumulation_steps") or 1)


def steps_per_update(trainer: Mapping[str, Any], on_policy: bool | None = None) -> int:
    """Return the environment steps one update of a trainer config collects.

    ``num_envs`` times the rollout length, as ``embodichain.learning.rl.train``
    reads it for a Gym task: ``update_horizon``, else ``segment_length``, else
    16 for the differentiable trainer; ``buffer_size``, else ``rollout_steps``,
    else 2048 for the on-policy trainer. The differentiable trainer collects
    ``gradient_accumulation_steps`` rollouts per update in the rollout modes
    ``complete`` and ``checkpointed_bptt``.

    Args:
        trainer: The ``trainer`` block of a training config.
        on_policy: Whether the on-policy trainer runs the config. ``None``
            when that is not known: the length the config names is taken, and
            the result is 0 when it names none.
    """
    horizon = trainer.get("update_horizon") or trainer.get("segment_length")
    buffer = trainer.get("buffer_size") or trainer.get("rollout_steps")
    if on_policy or (on_policy is None and not horizon):
        length = int(buffer or (2048 if on_policy else 0))
    else:
        length = int(horizon or 16) * _rollouts_per_update(trainer)
    return int(trainer["num_envs"]) * length


def budget_steps(trainer: Mapping[str, Any], on_policy: bool | None = False) -> int:
    """Return the environment steps the training of a Gym task runs for.

    As ``embodichain.learning.rl.train`` computes them: the differentiable
    trainer stops at ``total_timesteps`` if the config has it and after
    ``iterations`` updates otherwise. The on-policy trainer runs
    ``iterations`` rollouts and does not read ``total_timesteps``.

    Args:
        trainer: The ``trainer`` block of a training config.
        on_policy: Whether the on-policy trainer runs the config. ``None``
            when that is not known: ``total_timesteps`` counts if the config
            has it, and the rollout length is the one the config names.
    """
    total = trainer.get("total_timesteps")
    if total is not None and not on_policy:
        return int(total)
    return int(trainer.get("iterations", 250)) * steps_per_update(trainer, on_policy)


def code_state(commit: str | None = None) -> dict[str, Any]:
    """Return the commit of the imported EmbodiChain checkout and package versions.

    Args:
        commit: Commit to record when EmbodiChain is not imported from a git
            checkout (for example a copied source tree).
    """
    state: dict[str, Any] = {
        "commit": commit,
        "uncommitted_changes": None,
        "python": platform.python_version(),
    }
    try:
        import embodichain

        root = Path(embodichain.__file__).resolve().parent.parent

        def git(*arguments: str) -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                ["git", "-C", str(root), *arguments],
                capture_output=True,
                text=True,
                timeout=20,
            )

        head = git("rev-parse", "HEAD")
        if head.returncode == 0:
            state["commit"] = commit or head.stdout.strip()
            status = git("status", "--porcelain", "--untracked-files=no")
            state["uncommitted_changes"] = bool(status.stdout.strip())
    except Exception:
        # Not a git checkout, or no git: the commit has to come from --commit.
        pass
    for key, distributions in _PACKAGES:
        state[key] = None
        for distribution in distributions:
            try:
                state[key] = importlib.metadata.version(distribution)
                break
            except importlib.metadata.PackageNotFoundError:
                continue
    if state["dexsim"] is None:  # a build without distribution metadata
        try:
            state["dexsim"] = getattr(
                importlib.import_module("dexsim"), "__version__", None
            )
        except Exception:
            pass
    return state


def _device_uuid(ordinal: int) -> str | None:
    """Return the UUID of a PyTorch CUDA device, ``None`` if it is not known.

    The UUID names the card whatever ``CUDA_VISIBLE_DEVICES`` and the device
    order are. Asking for it starts no computation on the card.
    """
    try:
        import torch

        return str(torch.cuda.get_device_properties(ordinal).uuid)
    except Exception:
        return None


def gpu_state(device: str | None = None) -> dict[str, Any]:
    """Return the name and load of the GPU a process uses.

    The load before the training starts tells whether the card is shared; the
    timings of a run on a shared card only compare within that run.

    Args:
        device: PyTorch device of the process, such as ``trainer.device`` of a
            training config; ``None`` stands for ``"cuda"``, the first visible
            card. A device that is no CUDA device has no card.
    """
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    unknown = {
        "gpu_index": None,
        "gpu": None,
        "gpu_memory_used_mib": None,
        "gpu_utilization_pct": None,
    }
    match = re.fullmatch(r"cuda(?::(\d+))?", device or "cuda")
    if match is None:
        return unknown
    try:
        text = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,name,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout
        rows = [
            [cell.strip() for cell in line.split(",")]
            for line in text.splitlines()
            if line.strip()
        ]
        uuid = _device_uuid(int(match.group(1) or 0))
        row = None
        if uuid is not None:
            row = next((r for r in rows if r[1].lower().endswith(uuid.lower())), None)
        if row is None:
            # Without the UUID only an unambiguous setting names the card.
            row = next(
                (r for r in rows if r[0] == visible),
                rows[0] if len(rows) == 1 else None,
            )
        if row is not None:
            return {
                "gpu_index": row[0],
                "gpu": row[2],
                "gpu_memory_used_mib": int(row[3]),
                "gpu_utilization_pct": int(row[4]),
            }
    except Exception:
        pass
    return {**unknown, "gpu_index": visible or None}


def _training_device(run: Path) -> str | None:
    """Return the device ``<run>/agent.yaml`` trains on, if the file is there."""
    agent = run / "agent.yaml"
    if not agent.is_file():
        return None
    import yaml

    config = yaml.safe_load(agent.read_text(encoding="utf-8")) or {}
    # The trainer's own default.
    return str((config.get("trainer") or {}).get("device", "cpu"))


def _write_json(path: Path, content: Any) -> None:
    """Write a JSON file in one step, so a reader never sees half of it."""
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(content, indent=1), encoding="utf-8")
    os.replace(partial, path)


def record_start(
    run: Path, commit: str | None = None, resumed_from_step: int | None = None
) -> int:
    """Append the start of a training process to ``<run>/start.json``.

    Checkpoints are timed by their file times, so the start is taken from a
    file written into the same directory: a file server whose clock is off
    against this machine then does not shift the training time.

    Args:
        run: Run directory.
        commit: Commit to record when the code is not a git checkout.
        resumed_from_step: Step of the checkpoint the process resumes from,
            ``None`` for a training from scratch.

    Returns:
        The number of starts recorded for the run directory so far.
    """
    path = run / "start.json"
    entries = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    # Asked first, so that the time these queries take is not training time.
    code = code_state(commit)
    machine = gpu_state(_training_device(run))
    stamp = path.with_name("start.stamp")
    stamp.write_text("", encoding="utf-8")
    entries.append(
        {
            "epoch": stamp.stat().st_mtime,
            "host_epoch": time.time(),
            "resumed_from_step": resumed_from_step,
            "code": code,
            "machine": machine,
        }
    )
    stamp.unlink()
    _write_json(path, entries)
    return len(entries)


def _last_exit_code(run: Path) -> int | None:
    """Return the exit code of the last training process of a run directory.

    ``run_one`` writes it to ``train.rc``. The process may have ended before
    it created its output directory, in which case no segment carries it.
    """
    code_file = run / "train.rc"
    if not code_file.exists():
        return None
    words = code_file.read_text(encoding="utf-8").split()
    return int(words[0]) if words else None


def _segments(run_dirs: Sequence[Path]) -> list[dict[str, Any]]:
    """Return one entry per training process that created its output, in order.

    A start belongs to the output directory the trainer created after it; a
    start that never got as far as creating one is left out. A process that
    ended before its first checkpoint has an entry without checkpoints. The
    exit code in ``train.rc`` is the one of the last start, so only the entry
    of that start carries it.
    """
    segments: list[dict[str, Any]] = []
    for run in run_dirs:
        starts = json.loads((run / "start.json").read_text(encoding="utf-8"))

        def born(output: Path) -> float:
            # The trainer writes configs/train.yaml with its first checkpoint;
            # before that only the directories it created at its start exist.
            saved = output / "configs" / "train.yaml"
            return (saved if saved.exists() else output / "checkpoints").stat().st_mtime

        outputs = sorted(
            (p for p in (run / "outputs").iterdir() if (p / "checkpoints").is_dir()),
            key=born,
        )
        code = _last_exit_code(run)
        used: set[int] = set()
        for output in outputs:
            earlier = [
                k for k, s in enumerate(starts) if float(s["epoch"]) <= born(output)
            ]
            k = earlier[-1] if earlier else 0
            if k in used:
                raise ValueError(
                    f"{run}: two output directories follow one recorded start; "
                    "call 'start' before every training command."
                )
            used.add(k)
            checkpoints = [
                {"step": step_of(p), "path": p, "saved": p.stat().st_mtime}
                for p in checkpoint_files(output)
            ]
            segments.append(
                {
                    "run": run,
                    "output": output,
                    "start": starts[k],
                    "exit_code": code if k == len(starts) - 1 else None,
                    "checkpoints": checkpoints,
                }
            )
    return segments


def _timeline(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the checkpoints of the final run with their training time.

    A later process replaces the checkpoints it trained again, and its clock
    continues from the checkpoint it resumed from. That checkpoint is the one
    its start names; a copy of it that the process saved without training any
    further (a resumed run that was already at its budget) is the same policy
    and is left out. A start that names none is taken to continue from the
    last checkpoint before the first one the process saved.
    """
    kept: list[dict[str, Any]] = []
    for index, segment in enumerate(segments):
        segment["resumed_from_step"] = None
        if not segment["checkpoints"]:
            continue
        named = segment["start"].get("resumed_from_step")
        if named is not None and any(c["step"] == named for c in kept):
            kept = [c for c in kept if c["step"] <= named]
            added = [c for c in segment["checkpoints"] if c["step"] > named]
        else:
            first = segment["checkpoints"][0]["step"]
            kept = [c for c in kept if c["step"] < first]
            added = segment["checkpoints"]
        offset = kept[-1]["train_seconds"] if kept else 0.0
        segment["resumed_from_step"] = kept[-1]["step"] if kept else None
        start = float(segment["start"]["epoch"])
        for checkpoint in added:
            kept.append(
                {
                    **checkpoint,
                    "segment": index,
                    "train_seconds": offset + checkpoint["saved"] - start,
                }
            )
    return kept


def gather(
    run_dirs: Sequence[Path],
    *,
    tests_dir: Path | None = None,
    sweep_dir: Path | None = None,
    pass_count: int = 205,
    extra_checkpoints: int = 2,
) -> dict[str, Any]:
    """Match the evaluations of a run to the checkpoints of its training processes.

    Args:
        run_dirs: The run directory, followed by the directories of its
            continuations if they were trained elsewhere.
        tests_dir: Directory of the per-checkpoint evaluations
            (default ``<run>/tests``).
        sweep_dir: Directory of the parameter-sweep evaluations
            (default ``<run>/sweep``).
        pass_count: Successes at which an evaluation passes.
        extra_checkpoints: Evaluations after the first passing one that decide
            ``held``.

    Returns:
        ``segments``, ``checkpoints``, ``tests`` (ordered by step), ``sweeps``
        (by parameter group), the evaluation ``worlds``, ``seeds`` and
        ``gym_configs`` that occur (one each), the index ``first`` of the
        first passing evaluation and ``held``.

    Raises:
        ValueError: The run has no checkpoint or no evaluation, or its
            evaluations differ in the number of environments, the seed or the
            gym config: their success counts are then not comparable.
    """
    runs = [run.resolve() for run in run_dirs]
    home = runs[0]
    segments = _segments(runs)
    checkpoints = _timeline(segments)
    if not checkpoints:
        raise ValueError(f"{home}: no checkpoints.")

    def identity(path: Path) -> tuple[str, str]:
        # <output directory of the process>/checkpoints/<file>: a checkpoint
        # that a later process trained again has the same file name.
        return path.parent.parent.name, path.name

    by_identity = {identity(c["path"]): c for c in checkpoints}
    tests: list[dict[str, Any]] = []
    sweeps: dict[str, list[dict[str, Any]]] = {}
    worlds: set[int] = set()
    seeds: set[int] = set()
    gym_configs: set[str | None] = set()
    for directory in (tests_dir or home / "tests", sweep_dir or home / "sweep"):
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.json")):
            result = json.loads(path.read_text(encoding="utf-8"))
            checkpoint = by_identity.get(identity(Path(result["checkpoint"])))
            if checkpoint is None:
                # Replaced by a later process, or of another run.
                continue
            worlds.add(int(result["worlds"]))
            seeds.add(int(result["seed"]))
            gym_configs.add(result.get("gym_config"))
            if result.get("group"):
                sweeps.setdefault(result["group"], []).append(
                    {
                        "factor": result["factor"],
                        "step": checkpoint["step"],
                        "success": result["success"],
                        "file": path.name,
                    }
                )
                continue
            owner = segments[checkpoint["segment"]]["run"]
            tests.append(
                {
                    "step": checkpoint["step"],
                    "train_seconds": round(checkpoint["train_seconds"], 1),
                    "success": result["success"],
                    "success_rate": result["success_rate"],
                    "mean_return": result["mean_return"],
                    "mean_length": result["mean_length"],
                    "checkpoint": str(checkpoint["path"].relative_to(owner)),
                    "segment": checkpoint["segment"],
                    "file": path.name,
                    "path": checkpoint["path"],
                }
            )
    tests.sort(key=lambda t: t["step"])
    for rows in sweeps.values():
        rows.sort(key=lambda s: (s["step"], s["factor"]))
    if not tests:
        raise ValueError(f"{home}: no evaluation of any of its checkpoints.")
    for what, values in (
        ("numbers of environments", worlds),
        ("seeds", seeds),
        ("gym configs", gym_configs),
    ):
        if len(values) > 1:
            raise ValueError(
                f"{home}: its evaluations and sweeps use different {what} "
                f"({sorted(values, key=str)}), so their success counts cannot be "
                "compared. Evaluate all of them with the same settings."
            )
    first = next((i for i, t in enumerate(tests) if t["success"] >= pass_count), None)
    after = (
        tests[first + 1 : first + 1 + extra_checkpoints] if first is not None else []
    )
    held = (
        None
        if first is None or len(after) < extra_checkpoints
        else all(t["success"] >= pass_count for t in after)
    )
    return {
        "runs": runs,
        "segments": segments,
        "checkpoints": checkpoints,
        "tests": tests,
        "sweeps": sweeps,
        "worlds": worlds,
        "seeds": seeds,
        "gym_configs": gym_configs,
        "first": first,
        "held": held,
    }


def _run_end(
    *,
    budget: int,
    last_step: int,
    exit_code: int | None,
    passed: bool,
    rule_met: bool,
    later_checkpoints: int,
) -> str:
    """Name how the run ended.

    Args:
        budget: Training budget in steps, 0 when the config states none.
        last_step: Step of the last evaluated checkpoint.
        exit_code: Exit code of the last training process, if known.
        passed: Whether an evaluation passed.
        rule_met: Whether the evaluations the stop rule asks for after the
            first passing one are there.
        later_checkpoints: Checkpoints saved after the last evaluated one.

    Returns:
        ``budget``: the last evaluated checkpoint is at the budget.
        ``stopped_after_pass``: the run passed and was stopped, by the rule or
        from outside. ``failed``: the training process ended with an error
        before the budget and before the stop rule was met.
        ``stopped_before_pass``: it was stopped from outside without a pass.
    """
    if budget:
        at_budget = last_step >= budget
    else:
        # No budget in the config: the process ended by itself and its last
        # checkpoint is evaluated. (An interrupted trainer exits with 0 too.)
        at_budget = exit_code == 0 and not later_checkpoints
    if at_budget:
        return "budget"
    if rule_met:
        return "stopped_after_pass"
    if exit_code not in (None, 0, *_STOP_CODES):
        return "failed"
    return "stopped_after_pass" if passed else "stopped_before_pass"


def build_record(
    run_dirs: Sequence[Path],
    *,
    tests_dir: Path | None = None,
    sweep_dir: Path | None = None,
    pass_count: int = 205,
    extra_checkpoints: int = 2,
    commit: str | None = None,
) -> dict[str, Any]:
    """Build the record of one training run.

    The run ends with its last evaluated checkpoint. ``untested_checkpoint_steps``
    lists earlier checkpoints without an evaluation (there should be none);
    ``checkpoints_after_last_test`` counts the ones the training saved later
    (a run stopped after passing saves a few more while its last evaluations
    are running; they are not part of the run). ``held_after_pass`` says
    whether the ``extra_checkpoints`` evaluations after the first passing one
    passed as well, and is ``None`` when the run never passed or was evaluated
    for fewer checkpoints after it.

    Args:
        run_dirs: See :func:`gather`.
        tests_dir: See :func:`gather`.
        sweep_dir: See :func:`gather`.
        pass_count: See :func:`gather`.
        extra_checkpoints: See :func:`gather`.
        commit: Commit to record when ``start`` could not determine one.

    Returns:
        The record. The paths of the run's own files are relative to their
        run directory; ``train_config`` is the trainer's copy of the config
        as it ran, including a ``gym_config`` path that was absolute.
    """
    import torch
    import yaml

    gathered = gather(
        run_dirs,
        tests_dir=tests_dir,
        sweep_dir=sweep_dir,
        pass_count=pass_count,
        extra_checkpoints=extra_checkpoints,
    )
    segments, checkpoints = gathered["segments"], gathered["checkpoints"]
    tests, sweeps = gathered["tests"], gathered["sweeps"]
    saved = next(segment for segment in reversed(segments) if segment["checkpoints"])
    configs = saved["output"] / "configs"
    train_cfg = yaml.safe_load((configs / "train.yaml").read_text(encoding="utf-8"))
    gym_cfg = yaml.safe_load((configs / "gym.yaml").read_text(encoding="utf-8"))
    trainer = train_cfg["trainer"]
    payload = torch.load(checkpoints[-1]["path"], map_location="cpu", weights_only=True)
    metadata = payload.get("metadata") or {}

    num_envs = int(trainer["num_envs"])
    # The checkpoint names the trainer that wrote it.
    trainer_type = str(metadata.get("trainer") or "")
    on_policy = (
        not trainer_type.endswith("DifferentiableTrainer") if trainer_type else None
    )
    per_update = steps_per_update(trainer, on_policy)
    budget = budget_steps(trainer, on_policy)
    physics = gym_cfg.get("physics_config") or {}
    physics_dt = physics.get("physics_dt")
    substeps = (gym_cfg.get("env") or {}).get("sim_steps_per_control")

    def shape(space: Any) -> Any:
        return (space or {}).get("shape")

    passed = tests[gathered["first"]] if gathered["first"] is not None else None
    final = tests[-1]
    for test in tests:
        del test["path"]
    later = sum(c["step"] > final["step"] for c in checkpoints)
    first_start = segments[0]["start"]
    events = [
        str(path)
        for segment in segments
        for path in (segment["output"] / "logs").rglob("events.out.tfevents*")
    ]
    tested = {t["step"] for t in tests}
    return {
        "schema": RECORD_SCHEMA,
        "task": gym_cfg.get("id"),
        "algorithm": train_cfg["algorithm"]["name"],
        "seed": int(trainer["seed"]),
        "run_dirs": [run.name for run in gathered["runs"]],
        "code": first_start.get("code") or code_state(commit),
        "machine": first_start.get("machine")
        or gpu_state(str(trainer.get("device", "cpu"))),
        "code_and_machine_captured_at": "start" if "code" in first_start else "record",
        "task_settings": {
            "num_envs": num_envs,
            "episode_steps": gym_cfg.get("max_episode_steps"),
            "physics_dt": physics_dt,
            "physics_steps_per_control": substeps,
            "control_dt": physics_dt * substeps if physics_dt and substeps else None,
            "observation_shape": shape(metadata.get("observation_space")),
            "action_shape": shape(metadata.get("action_space")),
            "environment": metadata.get("environment"),
            "gym_config_sha256": metadata.get("gym_snapshot_sha256"),
        },
        "train_config": train_cfg,
        "steps_per_update": per_update,
        "budget_steps": budget,
        "checkpoint_every_steps": int(trainer.get("save_frequency_updates", 0))
        * per_update,
        "trainer_tests_enabled": bool(trainer.get("enable_eval", False)),
        "segments": [
            {
                "run_dir": segment["run"].name,
                "output_dir": str(segment["output"].relative_to(segment["run"])),
                "start_epoch": float(segment["start"]["epoch"]),
                "exit_code": segment["exit_code"],
                "resumed_from_step": segment["resumed_from_step"],
                "first_checkpoint_step": (
                    segment["checkpoints"][0]["step"]
                    if segment["checkpoints"]
                    else None
                ),
                "last_checkpoint_step": (
                    segment["checkpoints"][-1]["step"]
                    if segment["checkpoints"]
                    else None
                ),
            }
            for segment in segments
        ],
        "end": _run_end(
            budget=budget,
            last_step=final["step"],
            exit_code=_last_exit_code(gathered["runs"][-1]),
            passed=passed is not None,
            rule_met=passed is not None
            and len(tests) - 1 - gathered["first"] >= extra_checkpoints,
            later_checkpoints=later,
        ),
        "trainer_log": summarize_files(events, upto_step=final["step"]),
        "test": {
            "worlds": sorted(gathered["worlds"]),
            "seed": sorted(gathered["seeds"]),
            "gym_config": next(iter(gathered["gym_configs"])),
            "pass_count": pass_count,
            "extra_checkpoints_after_pass": extra_checkpoints,
        },
        "tests": tests,
        "untested_checkpoint_steps": sorted(
            step
            for step in {c["step"] for c in checkpoints} - tested
            if step < final["step"]
        ),
        "checkpoints_after_last_test": later,
        "first_pass": (
            {"step": passed["step"], "train_seconds": passed["train_seconds"]}
            if passed is not None
            else None
        ),
        "held_after_pass": gathered["held"],
        "last": {
            key: final[key]
            for key in (
                "step",
                "train_seconds",
                "success",
                "success_rate",
                "checkpoint",
            )
        },
        "whole_run_steps_per_s": (
            final["step"] / final["train_seconds"]
            if final["train_seconds"] > 0
            else None
        ),
        "sweeps": sweeps,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``start``, ``last`` or ``record`` command."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=("start", "last", "record"))
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--tests", type=Path, help="default <run dir>/tests")
    parser.add_argument("--sweep", type=Path, help="default <run dir>/sweep")
    parser.add_argument("--out", type=Path, help="default <run dir>/run_record.json")
    parser.add_argument("--pass-count", type=int, default=205)
    parser.add_argument("--extra-checkpoints", type=int, default=2)
    parser.add_argument("--commit", help="commit of a tree that is not a git checkout")
    parser.add_argument(
        "--resumed-from",
        type=Path,
        help="with 'start': the checkpoint the training command resumes from",
    )
    args = parser.parse_args(argv)
    options = {
        "tests_dir": args.tests,
        "sweep_dir": args.sweep,
        "pass_count": args.pass_count,
        "extra_checkpoints": args.extra_checkpoints,
    }
    if args.command == "start":
        resumed = step_of(args.resumed_from) if args.resumed_from else None
        count = record_start(args.runs[0], args.commit, resumed)
        print(f"start {count} of {args.runs[0] / 'start.json'}")
    elif args.command == "last":
        print(gather(args.runs, **options)["tests"][-1]["path"])
    else:
        record = build_record(args.runs, commit=args.commit, **options)
        out = args.out or args.runs[0] / "run_record.json"
        _write_json(out, record)
        summary = {
            "out": str(out),
            "task": record["task"],
            "algorithm": record["algorithm"],
            "seed": record["seed"],
            "segments": len(record["segments"]),
            "tests": len(record["tests"]),
            "untested": len(record["untested_checkpoint_steps"]),
            "first_pass": record["first_pass"],
            "held_after_pass": record["held_after_pass"],
            "last": record["last"],
            "end": record["end"],
            "sweeps": {group: len(rows) for group, rows in record["sweeps"].items()},
        }
        print("RECORD " + json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
