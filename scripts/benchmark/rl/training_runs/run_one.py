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

"""Run one training from start to record and stop it once it has passed.

``<run dir>`` holds ``agent.yaml``, the training config of the run, and
everything is written into it. ``--agent`` creates it from a task's agent
config (a file, or a repository-style path below
``embodichain/extensions/tasks/configs``) with the benchmark settings applied,
see :func:`prepare_agent_config`. In order:

1. ``collect_run start``: start time, code version, GPU state -> ``start.json``
2. the training command, in the background -> ``train.log``, ``outputs/``
3. while it trains, every new checkpoint is evaluated with ``score_worlds``
   -> ``tests/<checkpoint>.json``. Once an evaluation passes and
   ``--extra-checkpoints`` later checkpoints are evaluated too, the training
   is stopped. Checkpoints saved after that are not part of the run; results
   of such checkpoints that were evaluated in the same batch are moved to
   ``tests_beyond/``.
4. the parameter sweep on the last evaluated checkpoint: every body mass
   times 0.5 ... 1.5, with ``--friction`` every friction coefficient as well
   (``--sweep`` replaces both) -> ``sweep/``
5. ``collect_run record`` -> ``run_record.json``

A run that never passes trains its whole budget and has every checkpoint
evaluated. ``--resume`` continues an interrupted run in the same directory
from its last checkpoint: steps and training time carry on and evaluated
checkpoints are not evaluated again. ``--test-gpu`` puts the evaluations on
another card; without it they share the card with the training and slow it
down. ``--test-gym-config`` evaluates on another deployment of the task than
the training one, for tasks that have a deployment for evaluation. Stopping
this command stops its training and its evaluation as well.
The exit code is non-zero when a step could not run or the training failed;
a training that failed after its first checkpoint still gets its record.

Run: python -m scripts.benchmark.rl.training_runs.run_one <run dir> --agent <agent.yaml> --seed 0
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import copy
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any

from .collect_run import checkpoint_files, step_of, steps_per_update

__all__ = ["SWEEP_FACTORS", "main", "prepare_agent_config", "stop_step"]

_PACKAGE = __package__ or "scripts.benchmark.rl.training_runs"
#: Repository root, so that the child processes resolve this package from any
#: working directory.
_REPOSITORY = Path(__file__).resolve().parents[4]
SWEEP_FACTORS = "0.5,0.6,0.7,0.8,0.9,1.0,1.1,1.2,1.3,1.4,1.5"


def prepare_agent_config(
    config: dict[str, Any],
    *,
    seed: int | None = None,
    checkpoint_steps: int | None = None,
    source_dir: Path | None = None,
) -> dict[str, Any]:
    """Return the training config of one benchmark run.

    In-trainer evaluation is switched off: every checkpoint is evaluated
    outside the training process, so the training time holds no evaluation.

    Args:
        config: Agent config of the task and method.
        seed: Training seed of the run; ``None`` keeps the config's seed.
        checkpoint_steps: Environment steps between two checkpoints. It has to
            be a multiple of the steps one update collects, so that every
            method of a task can save at the same steps. A ``save_freq`` of
            the config is set to 0, since the on-policy trainer would save on
            that cadence as well. ``None`` keeps the config's checkpoint
            settings.
        source_dir: Directory of the agent config. A ``gym_config`` that is a
            file relative to it is made absolute, since the run directory is
            somewhere else.

    Returns:
        A copy of ``config`` with the settings applied.
    """
    prepared = copy.deepcopy(config)
    trainer = prepared["trainer"]
    trainer["enable_eval"] = False
    if seed is not None:
        trainer["seed"] = int(seed)
    if checkpoint_steps is not None:
        per_update = steps_per_update(trainer)
        if per_update <= 0:
            raise ValueError(
                "The trainer config names no rollout length (update_horizon, "
                "segment_length, buffer_size or rollout_steps), so "
                "--checkpoint-steps cannot be turned into updates."
            )
        if checkpoint_steps <= 0 or checkpoint_steps % per_update != 0:
            raise ValueError(
                f"--checkpoint-steps {checkpoint_steps} is not a positive multiple "
                f"of the {per_update} environment steps one update collects."
            )
        trainer["save_frequency_updates"] = checkpoint_steps // per_update
        if trainer.get("save_freq"):
            # The on-policy trainer would save on this step cadence as well.
            trainer["save_freq"] = 0
    gym_config = trainer.get("gym_config")
    if source_dir is not None and gym_config and not Path(gym_config).is_absolute():
        beside = source_dir / gym_config
        if beside.is_file():
            trainer["gym_config"] = str(beside.resolve())
    return prepared


def stop_step(
    results: Sequence[tuple[int, int]], pass_count: int, extra_checkpoints: int
) -> int | None:
    """Return the step of the checkpoint a run ends with, once it is known.

    Args:
        results: ``(step, successes)`` of the evaluated checkpoints, by step.
        pass_count: Successes at which an evaluation passes.
        extra_checkpoints: Checkpoints evaluated after the first passing one
            before the run ends.

    Returns:
        ``None`` while no evaluation has passed or fewer than
        ``extra_checkpoints`` later checkpoints are evaluated.
    """
    first = next(
        (index for index, (_, success) in enumerate(results) if success >= pass_count),
        None,
    )
    if first is None or len(results) < first + 1 + extra_checkpoints:
        return None
    return results[first + extra_checkpoints][0]


def main(argv: Sequence[str] | None = None) -> int:
    """Train, evaluate, sweep and record one run."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    train_arguments: list[str] = []
    if "--" in arguments:
        split = arguments.index("--")
        arguments, train_arguments = arguments[:split], arguments[split + 1 :]
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("run", type=Path, help="run directory")
    parser.add_argument(
        "--agent", type=Path, help="agent config to create <run dir>/agent.yaml from"
    )
    parser.add_argument("--seed", type=int, help="training seed (with --agent)")
    parser.add_argument(
        "--checkpoint-steps",
        type=int,
        help="environment steps between two checkpoints (with --agent)",
    )
    parser.add_argument("--pass-count", type=int, default=205)
    parser.add_argument("--extra-checkpoints", type=int, default=2)
    parser.add_argument(
        "--sweep", action="append", default=[], metavar="GROUP=F1,F2,..."
    )
    parser.add_argument("--no-sweep", action="store_true")
    parser.add_argument(
        "--friction",
        action="store_true",
        help="also sweep every friction coefficient (tasks with contact)",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=4,
        help="most checkpoints evaluated by one evaluation process",
    )
    parser.add_argument("--poll", type=float, default=20.0, help="seconds")
    parser.add_argument(
        "--test-gpu", help="CUDA_VISIBLE_DEVICES of the evaluation processes"
    )
    parser.add_argument(
        "--test-gym-config",
        type=Path,
        help="gym config the evaluations run on instead of the training one",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--commit", help="commit of a tree that is not a git checkout")
    args = parser.parse_args(arguments)

    run = args.run.resolve()
    agent = run / "agent.yaml"
    if args.agent is not None:
        import yaml

        from embodichain.utils.config_paths import resolve_config_path

        source = resolve_config_path(args.agent).resolve()
        prepared = prepare_agent_config(
            yaml.safe_load(source.read_text(encoding="utf-8")),
            seed=args.seed,
            checkpoint_steps=args.checkpoint_steps,
            source_dir=source.parent,
        )
        if not agent.exists():
            run.mkdir(parents=True, exist_ok=True)
            agent.write_text(
                yaml.safe_dump(prepared, sort_keys=False), encoding="utf-8"
            )
        elif yaml.safe_load(agent.read_text(encoding="utf-8")) != prepared:
            raise SystemExit(
                f"{agent} exists and differs from what --agent would write; "
                "drop --agent to run it as it is."
            )
    elif args.seed is not None or args.checkpoint_steps is not None:
        raise SystemExit("--seed and --checkpoint-steps apply together with --agent.")
    if not agent.is_file():
        raise SystemExit(f"{agent} is missing; pass --agent to create it.")

    tests, beyond = run / "tests", run / "tests_beyond"
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(
        part for part in (str(_REPOSITORY), environment.get("PYTHONPATH")) if part
    )
    test_environment = dict(environment)
    if args.test_gpu:
        test_environment["CUDA_VISIBLE_DEVICES"] = args.test_gpu
    commit = ["--commit", args.commit] if args.commit else []
    # A path relative to where run_one was started still has to be found from
    # the run directory, where the evaluation processes run.
    test_gym_config = (
        []
        if args.test_gym_config is None
        else [
            "--gym-config",
            str(
                args.test_gym_config.resolve()
                if args.test_gym_config.exists()
                else args.test_gym_config
            ),
        ]
    )

    def tool(name: str, *more: str, **options: Any) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "-m", f"{_PACKAGE}.{name}", *more],
            cwd=run,
            env=test_environment if name == "score_worlds" else environment,
            **options,
        )

    def checkpoints() -> list[Path]:
        # A resumed training that was already at its budget saves its last
        # step once more under the same name. The file saved first is the one
        # of the run, as in the record.
        first: dict[str, Path] = {}
        for checkpoint in sorted(
            (
                checkpoint
                for output in (run / "outputs").glob("*")
                for checkpoint in checkpoint_files(output)
            ),
            key=lambda path: path.stat().st_mtime,
        ):
            first.setdefault(checkpoint.name, checkpoint)
        return sorted(first.values(), key=step_of)

    def results() -> list[tuple[int, int, Path]]:
        return sorted(
            (step_of(path), int(json.loads(path.read_text())["success"]), path)
            for path in tests.glob("*.json")
        )

    existing = checkpoints()
    resumed: list[str] = []
    if args.resume:
        if not existing:
            raise SystemExit(f"--resume: no checkpoint under {run / 'outputs'}.")
        train_arguments = ["--resume", str(existing[-1]), *train_arguments]
        resumed = ["--resumed-from", str(existing[-1])]
    elif existing:
        # A second training from scratch would save checkpoints under the names
        # that are already evaluated.
        raise SystemExit(
            f"{run} already holds checkpoints; pass --resume to continue the run "
            "or start in a new directory."
        )
    # The exit code of an earlier process is not the one of this training.
    (run / "train.rc").unlink(missing_ok=True)
    if tool("collect_run", "start", ".", *commit, *resumed).returncode:
        raise SystemExit("collect_run start failed.")

    def score(targets: list[Path], directory: Path, *more: str) -> None:
        # Paths relative to the run directory keep the results free of
        # machine-specific prefixes.
        relative = [
            str(target.relative_to(run)) if target.is_relative_to(run) else str(target)
            for target in targets
        ]
        with open(run / "tests.log", "a", encoding="utf-8") as log:
            code = tool(
                "score_worlds",
                "agent.yaml",
                *relative,
                "--out-dir",
                str(directory),
                *test_gym_config,
                *more,
                stdout=log,
                stderr=subprocess.STDOUT,
            ).returncode
        if code:
            raise SystemExit(f"score_worlds failed, see {run / 'tests.log'}.")

    late: list[int] = []

    def interrupted(*_: object) -> None:
        raise SystemExit(143)

    def noted(*_: object) -> None:
        late.append(143)

    # A terminated runner has to stop its training and its evaluations too.
    # While the training is being started or stopped the signal is only noted:
    # the child has to be known, and its exit code written, before the runner
    # leaves.
    previous_handler = signal.signal(signal.SIGTERM, noted)
    try:
        end: int | None = None
        stopped = False
        training: subprocess.Popen | None = None
        trainer_code: int | None = None
        with open(run / "train.log", "a", encoding="utf-8") as train_log:
            try:
                training = subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "embodichain.learning.rl.train",
                        "--config",
                        "agent.yaml",
                        *train_arguments,
                    ],
                    cwd=run,
                    env=environment,
                    stdout=train_log,
                    stderr=subprocess.STDOUT,
                )
                signal.signal(signal.SIGTERM, interrupted)
                if late:
                    raise SystemExit(late[0])
                while True:
                    alive = training.poll() is None
                    seen = {
                        path.stem
                        for directory in (tests, beyond)
                        if directory.is_dir()
                        for path in directory.glob("*.json")
                    }
                    batch = [c for c in checkpoints() if c.stem not in seen][
                        : args.batch
                    ]
                    if batch:
                        score(batch, tests)
                    end = stop_step(
                        [(step, success) for step, success, _ in results()],
                        args.pass_count,
                        args.extra_checkpoints,
                    )
                    if end is not None:
                        if training.poll() is None:
                            training.terminate()
                            stopped = True
                        break
                    if not alive and not batch:
                        break
                    if not batch:
                        time.sleep(args.poll)
            finally:
                signal.signal(signal.SIGTERM, noted)
                if training is not None:
                    if training.poll() is None and not stopped:
                        # The runner itself was stopped or failed.
                        training.terminate()
                    try:
                        training.wait(timeout=120)
                    except subprocess.TimeoutExpired:
                        training.kill()
                        training.wait()
                    trainer_code = training.returncode
                    (run / "train.rc").write_text(f"{trainer_code}\n", encoding="utf-8")
                signal.signal(signal.SIGTERM, interrupted)
                if late:
                    raise SystemExit(late[0])

        if end is not None:
            # Results of checkpoints past the end of the run do not belong to it.
            beyond.mkdir(exist_ok=True)
            for step, _, path in results():
                if step > end:
                    path.rename(beyond / path.name)
        evaluated = results()
        if not evaluated:
            raise SystemExit(
                f"The training saved no checkpoint, see {run / 'train.log'}."
            )
        print(
            f"training exit code {trainer_code}, stopped by run_one: {stopped}, "
            f"evaluations: {len(evaluated)}, last step: {evaluated[-1][0]}",
            flush=True,
        )
        if not args.no_sweep:
            last = tool("collect_run", "last", ".", capture_output=True, text=True)
            # The path is the last line; it may hold spaces.
            lines = last.stdout.strip().splitlines()
            if last.returncode or not lines:
                raise SystemExit(f"collect_run last failed: {last.stderr.strip()}")
            sweeps = args.sweep or [f"body_mass={SWEEP_FACTORS}"] + (
                [f"geom_friction={SWEEP_FACTORS}"] if args.friction else []
            )
            score(
                [Path(lines[-1].strip())],
                run / "sweep",
                *[item for sweep in sweeps for item in ("--sweep", sweep)],
            )
        code = tool(
            "collect_run",
            "record",
            ".",
            "--pass-count",
            str(args.pass_count),
            "--extra-checkpoints",
            str(args.extra_checkpoints),
            *commit,
        ).returncode
    finally:
        signal.signal(signal.SIGTERM, previous_handler)
    record = run / "run_record.json"
    if code == 0 and record.is_file():
        if json.loads(record.read_text(encoding="utf-8")).get("end") == "failed":
            print(f"The training failed, see {run / 'train.log'}.", file=sys.stderr)
            return 1
    return code


if __name__ == "__main__":
    raise SystemExit(main())
