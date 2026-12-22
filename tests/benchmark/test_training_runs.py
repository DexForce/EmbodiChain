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

"""Unit tests for the differentiable-RL training-run records and summaries."""

from __future__ import annotations

import json
import os
import signal
import time
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import yaml

from embodichain.utils.config_paths import resolve_config_path
from scripts.benchmark.rl.training_runs import (
    collect_run,
    metric_figures,
    run_one,
    score_worlds,
    summarize_runs,
)
from scripts.benchmark.rl.training_runs.collect_run import build_record
from scripts.benchmark.rl.training_runs.tb_summary import summarize_files

_TRAIN_CONFIG = {
    "trainer": {
        "num_envs": 10,
        "seed": 3,
        "iterations": 100,
        "update_horizon": 10,
        "save_frequency_updates": 1,
        "enable_eval": False,
    },
    "algorithm": {"name": "apg"},
}
_GYM_CONFIG = {
    "id": "Stub-v1",
    "max_episode_steps": 50,
    "physics_config": {"physics_dt": 0.01},
    "env": {"sim_steps_per_control": 2},
}


def _write_run(
    run: Path,
    *,
    processes: list[tuple[float, str, dict[int, float]]],
    evaluations: dict[int, tuple[str, int]],
    exit_code: int,
    budget: int = 10_000,
    resumed_from: dict[str, int] | None = None,
    trainer_settings: dict[str, Any] | None = None,
    trainer_type: str | None = None,
) -> None:
    """Write the files one training run leaves behind, with controlled times.

    Args:
        run: Run directory.
        processes: ``(start time, output directory, {step: save time})`` of
            every training process. Like the trainer, a process that saved
            nothing leaves an empty ``checkpoints`` directory and no configs.
        evaluations: ``{step: (output directory of the checkpoint, successes)}``.
        exit_code: Exit code of the last training process.
        budget: Training budget in steps (one update collects 100).
        resumed_from: ``{output directory: step}`` of the processes whose
            start names the checkpoint they resumed from.
        trainer_settings: Further entries of the trainer config.
        trainer_type: Type name of the trainer in the checkpoint metadata.
    """
    train_config = {
        **_TRAIN_CONFIG,
        "trainer": {
            **_TRAIN_CONFIG["trainer"],
            "iterations": budget // 100,
            **(trainer_settings or {}),
        },
    }
    metadata = {"action_space": {"shape": [1]}}
    if trainer_type is not None:
        metadata["trainer"] = trainer_type
    starts = []
    for start, output, saved in processes:
        starts.append(
            {
                "epoch": start,
                "resumed_from_step": (resumed_from or {}).get(output),
                "code": {"commit": "abc"},
                "machine": {},
            }
        )
        checkpoints = run / "outputs" / output / "checkpoints"
        checkpoints.mkdir(parents=True)
        os.utime(checkpoints, (start + 1.0, start + 1.0))
        if not saved:
            continue
        configs = run / "outputs" / output / "configs"
        configs.mkdir()
        (configs / "train.yaml").write_text(yaml.safe_dump(train_config))
        (configs / "gym.yaml").write_text(yaml.safe_dump(_GYM_CONFIG))
        os.utime(configs / "train.yaml", (start + 1.0, start + 1.0))
        for step, time in saved.items():
            path = checkpoints / f"stub_step_{step}.pt"
            torch.save({"metadata": metadata}, path)
            os.utime(path, (time, time))
    (run / "start.json").write_text(json.dumps(starts))
    (run / "train.rc").write_text(f"{exit_code}\n")
    (run / "tests").mkdir()
    for step, (output, success) in evaluations.items():
        result = {
            "checkpoint": f"outputs/{output}/checkpoints/stub_step_{step}.pt",
            "worlds": 256,
            "seed": 777,
            "group": None,
            "factor": 1.0,
            "success": success,
            "success_rate": success / 256,
            "mean_return": 0.0,
            "mean_length": 50.0,
        }
        (run / "tests" / f"stub_step_{step}.json").write_text(json.dumps(result))


def test_record_of_resumed_run_continues_time_and_drops_replaced_checkpoint(
    tmp_path: Path,
) -> None:
    # The second process resumed from step 200 and trained step 300 again. The
    # evaluation of step 300 on file is still the one of the first process.
    _write_run(
        tmp_path,
        processes=[
            (1000.0, "stub_a", {100: 1010.0, 200: 1020.0, 300: 1030.0}),
            (2000.0, "stub_b", {300: 2010.0, 400: 2020.0, 500: 2030.0, 600: 2040.0}),
        ],
        evaluations={
            100: ("stub_a", 0),
            200: ("stub_a", 100),
            300: ("stub_a", 250),
            400: ("stub_b", 210),
            500: ("stub_b", 220),
        },
        exit_code=-15,
    )
    sweep = tmp_path / "sweep"
    sweep.mkdir()
    for factor, success in ((1.2, 180), (0.8, 215)):
        result = {
            "checkpoint": "outputs/stub_b/checkpoints/stub_step_500.pt",
            "worlds": 256,
            "seed": 777,
            "group": "body_mass",
            "factor": factor,
            "success": success,
        }
        (sweep / f"stub_step_500__body_mass_x{factor}.json").write_text(
            json.dumps(result)
        )

    record = build_record([tmp_path], pass_count=205, extra_checkpoints=1)

    assert [t["step"] for t in record["tests"]] == [100, 200, 400, 500]
    assert [t["train_seconds"] for t in record["tests"]] == [10.0, 20.0, 40.0, 50.0]
    assert record["untested_checkpoint_steps"] == [300]
    assert record["segments"][1]["resumed_from_step"] == 200
    assert record["first_pass"] == {"step": 400, "train_seconds": 40.0}
    assert record["held_after_pass"] is True
    assert record["last"]["step"] == 500
    assert record["checkpoints_after_last_test"] == 1
    assert record["end"] == "stopped_after_pass"
    assert record["budget_steps"] == 10_000
    assert record["checkpoint_every_steps"] == 100
    assert record["whole_run_steps_per_s"] == pytest.approx(10.0)
    assert [(s["factor"], s["success"]) for s in record["sweeps"]["body_mass"]] == [
        (0.8, 215),
        (1.2, 180),
    ]


def test_record_of_run_that_never_passes_ends_with_its_budget(tmp_path: Path) -> None:
    _write_run(
        tmp_path,
        processes=[(1000.0, "stub_a", {100: 1010.0, 200: 1020.0})],
        evaluations={100: ("stub_a", 0), 200: ("stub_a", 204)},
        exit_code=0,
        budget=200,
    )

    record = build_record([tmp_path], pass_count=205, extra_checkpoints=2)

    assert record["first_pass"] is None
    assert record["held_after_pass"] is None
    assert record["end"] == "budget"
    assert record["last"]["success"] == 204


@pytest.mark.parametrize(
    ("exit_code", "successes", "expected"),
    [
        # An interrupted trainer exits with 0 as well; 300 of 10,000 steps.
        (0, [0, 0, 0], "stopped_before_pass"),
        (1, [0, 0, 0], "failed"),
        # Crashed before the two evaluations the stop rule asks for.
        (1, [0, 0, 250], "failed"),
        # The rule was met; what the training did afterwards is not the run.
        (1, [250, 250, 250], "stopped_after_pass"),
        (-15, [0, 0, 250], "stopped_after_pass"),
    ],
)
def test_record_end_tells_a_stopped_run_from_a_failed_one(
    tmp_path: Path, exit_code: int, successes: list[int], expected: str
) -> None:
    saved = {100: 1010.0, 200: 1020.0, 300: 1030.0}
    _write_run(
        tmp_path,
        processes=[(1000.0, "stub_a", saved)],
        evaluations={
            step: ("stub_a", success) for step, success in zip(saved, successes)
        },
        exit_code=exit_code,
    )

    record = build_record([tmp_path], pass_count=205, extra_checkpoints=2)

    assert record["end"] == expected


_ON_POLICY = "embodichain.learning.rl.utils.trainer.Trainer"


@pytest.mark.parametrize(
    ("trainer_type", "rollout", "budget", "end"),
    [
        # Stops at total_timesteps: 200 of 5,000 steps were trained.
        (
            "embodichain.learning.rl.differentiable_trainer.DifferentiableTrainer",
            {"update_horizon": 10},
            5_000,
            "stopped_before_pass",
        ),
        # Runs its 2 iterations of 10 envs x 10 steps and does not read
        # total_timesteps. The rollout length is buffer_size, else
        # rollout_steps, else the trainer's default of 2048 steps.
        (_ON_POLICY, {"buffer_size": 10}, 200, "budget"),
        (_ON_POLICY, {"rollout_steps": 10}, 200, "budget"),
        (_ON_POLICY, {}, 2 * 10 * 2048, "stopped_before_pass"),
        # Without total_timesteps it runs its 2 iterations, each of them two
        # accumulated rollouts of 10 envs x 10 steps.
        (
            "embodichain.learning.rl.differentiable_trainer.DifferentiableTrainer",
            {
                "update_horizon": 10,
                "total_timesteps": None,
                "rollout_mode": "full_bptt",
                "gradient_accumulation_steps": 2,
            },
            400,
            "stopped_before_pass",
        ),
    ],
)
def test_record_budget_is_what_the_trainer_of_the_run_trains(
    tmp_path: Path, trainer_type: str, rollout: dict[str, Any], budget: int, end: str
) -> None:
    _write_run(
        tmp_path,
        processes=[(1000.0, "stub_a", {100: 1010.0, 200: 1020.0})],
        evaluations={100: ("stub_a", 0), 200: ("stub_a", 0)},
        exit_code=0,
        budget=200,
        trainer_settings={"total_timesteps": 5_000, "update_horizon": None, **rollout},
        trainer_type=trainer_type,
    )

    record = build_record([tmp_path], pass_count=205, extra_checkpoints=2)

    assert record["budget_steps"] == budget
    assert record["end"] == end


def test_summary_reads_the_record_of_a_run(tmp_path: Path) -> None:
    _write_run(
        tmp_path / "run",
        processes=[(1000.0, "stub_a", {100: 1060.0, 200: 1120.0})],
        evaluations={100: ("stub_a", 64), 200: ("stub_a", 256)},
        exit_code=0,
        budget=200,
    )
    record = build_record([tmp_path / "run"], pass_count=205, extra_checkpoints=2)
    path = tmp_path / "run_record.json"
    path.write_text(json.dumps(record))

    (row,) = summarize_runs.table(summarize_runs.load([path]))

    assert (row["task"], row["method"], row["seed"]) == ("Stub-v1", "APG", 3)
    assert (row["end"], row["tests"], row["processes"]) == ("budget", 2, 1)
    assert (row["last_success"], row["last_rate_pct"]) == (256, 100.0)
    assert row["first_pass_wall_min"] == 2.0
    # 25% at step 100 and 100% at step 200 of a 200-step budget.
    assert row["area_common_range"] == pytest.approx(0.375)
    assert row["whole_run_steps_per_s"] == round(200 / 120)


def test_start_names_the_card_of_the_training_device(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    listing = (
        "0, GPU-aaaaaaaa-0000, Card A, 10, 5\n1, GPU-bbbbbbbb-1111, Card B, 2000, 99\n"
    )
    monkeypatch.setattr(
        collect_run.subprocess,
        "run",
        lambda *arguments, **options: SimpleNamespace(stdout=listing),
    )
    # The process sees both cards, in the opposite order of the listing.
    uuids = {0: "bbbbbbbb-1111", 1: "aaaaaaaa-0000"}
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda ordinal: SimpleNamespace(uuid=uuids[ordinal]),
    )
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    first = collect_run.gpu_state("cuda:0")
    assert (first["gpu_index"], first["gpu"]) == ("1", "Card B")
    assert (first["gpu_memory_used_mib"], first["gpu_utilization_pct"]) == (2000, 99)
    assert collect_run.gpu_state("cuda:1")["gpu"] == "Card A"
    assert collect_run.gpu_state("cpu")["gpu"] is None

    # A start takes the device from the run's training config, and its time
    # after the queries, which would otherwise count as training time.
    asked: list[float] = []

    def slow_code_state(commit: str | None = None) -> dict[str, Any]:
        time.sleep(0.05)
        asked.append(time.time())
        return {"commit": commit}

    monkeypatch.setattr(collect_run, "code_state", slow_code_state)
    (tmp_path / "agent.yaml").write_text("trainer:\n  device: cuda:1\n")
    assert collect_run.record_start(tmp_path, commit="abc") == 1
    start = json.loads((tmp_path / "start.json").read_text())[0]
    assert start["machine"]["gpu"] == "Card A"
    # File times may lag the clock by a few milliseconds.
    assert start["epoch"] > asked[0] - 0.02

    # A PyTorch that tells no UUID: only an unambiguous setting names the card.
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda ordinal: SimpleNamespace()
    )
    assert collect_run.gpu_state("cuda:0")["gpu"] is None
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    assert collect_run.gpu_state("cuda:0")["gpu"] == "Card B"


def test_record_keeps_the_last_checkpoint_of_a_run_resumed_at_its_budget(
    tmp_path: Path,
) -> None:
    # The training had finished; the resumed process trained nothing and saved
    # step 200 once more under the same file name.
    _write_run(
        tmp_path,
        processes=[
            (1000.0, "stub_a", {100: 1010.0, 200: 1020.0}),
            (2000.0, "stub_b", {200: 2030.0}),
        ],
        evaluations={100: ("stub_a", 0), 200: ("stub_a", 204)},
        exit_code=0,
        budget=200,
        resumed_from={"stub_b": 200},
    )

    record = build_record([tmp_path], pass_count=205, extra_checkpoints=2)

    assert [t["step"] for t in record["tests"]] == [100, 200]
    assert [t["train_seconds"] for t in record["tests"]] == [10.0, 20.0]
    assert record["untested_checkpoint_steps"] == []
    assert record["checkpoints_after_last_test"] == 0
    assert record["segments"][1]["resumed_from_step"] == 200
    assert record["end"] == "budget"


def test_record_counts_processes_that_ended_before_their_first_checkpoint(
    tmp_path: Path,
) -> None:
    _write_run(
        tmp_path,
        processes=[
            (1000.0, "stub_a", {}),
            (2000.0, "stub_b", {100: 2010.0, 200: 2020.0}),
            (3000.0, "stub_c", {}),
        ],
        evaluations={100: ("stub_b", 0), 200: ("stub_b", 10)},
        exit_code=1,
    )

    record = build_record([tmp_path], pass_count=205, extra_checkpoints=2)

    assert [s["output_dir"] for s in record["segments"]] == [
        "outputs/stub_a",
        "outputs/stub_b",
        "outputs/stub_c",
    ]
    assert [s["last_checkpoint_step"] for s in record["segments"]] == [None, 200, None]
    assert [t["train_seconds"] for t in record["tests"]] == [10.0, 20.0]
    assert record["segments"][2]["exit_code"] == 1
    assert record["end"] == "failed"


def test_record_keeps_the_exit_code_of_a_process_without_output_to_itself(
    tmp_path: Path,
) -> None:
    _write_run(
        tmp_path,
        processes=[(1000.0, "stub_a", {100: 1010.0, 200: 1020.0})],
        evaluations={100: ("stub_a", 0), 200: ("stub_a", 10)},
        exit_code=1,
    )
    # A second process was started and failed before it created its output
    # directory; train.rc holds its exit code.
    starts = json.loads((tmp_path / "start.json").read_text())
    starts.append({**starts[0], "epoch": 2000.0, "resumed_from_step": 200})
    (tmp_path / "start.json").write_text(json.dumps(starts))

    record = build_record([tmp_path], pass_count=205, extra_checkpoints=2)

    assert [s["output_dir"] for s in record["segments"]] == ["outputs/stub_a"]
    assert record["segments"][0]["exit_code"] is None
    assert record["end"] == "failed"


@pytest.mark.parametrize(
    ("successes", "expected"),
    [
        ([0, 100, 204], None),
        ([0, 205], None),
        ([0, 205, 256], None),
        ([0, 205, 256, 256], 400),
        # The run ends two checkpoints after the first pass, whatever they score
        # and however many later checkpoints one evaluation batch covered.
        ([0, 205, 0, 0, 256, 256], 400),
    ],
)
def test_stop_step_is_two_checkpoints_after_first_pass(
    successes: list[int], expected: int | None
) -> None:
    results = [(100 * (index + 1), value) for index, value in enumerate(successes)]

    assert run_one.stop_step(results, pass_count=205, extra_checkpoints=2) == expected


@pytest.mark.parametrize(
    ("rollout", "updates"),
    [
        ({"buffer_size": 32}, 4),
        ({"rollout_steps": 32}, 4),
        ({"update_horizon": 64}, 2),
        ({"update_horizon": 16}, 8),
        # One update of these rollout modes collects two rollouts of 16 steps.
        (
            {
                "update_horizon": 16,
                "rollout_mode": "complete",
                "gradient_accumulation_steps": 2,
            },
            4,
        ),
        (
            {
                "update_horizon": 16,
                "rollout_mode": "checkpointed",
                "gradient_accumulation_steps": 2,
            },
            4,
        ),
        # The segmented trainer does not read the setting.
        ({"update_horizon": 16, "gradient_accumulation_steps": 2}, 8),
    ],
)
def test_prepare_agent_config_gives_methods_the_same_checkpoint_interval(
    rollout: dict[str, int], updates: int, tmp_path: Path
) -> None:
    (tmp_path / "env.yaml").write_text("id: Stub-v1\n")
    config = {
        "trainer": {
            "num_envs": 4096,
            "seed": 0,
            "enable_eval": True,
            "save_frequency_updates": 10,
            "save_freq": 50_000,
            "gym_config": "env.yaml",
            **rollout,
        }
    }

    prepared = run_one.prepare_agent_config(
        config, seed=3, checkpoint_steps=524_288, source_dir=tmp_path
    )

    assert prepared["trainer"]["save_frequency_updates"] == updates
    # Otherwise the on-policy trainer saves every 50,000 steps as well.
    assert prepared["trainer"]["save_freq"] == 0
    assert prepared["trainer"]["seed"] == 3
    assert prepared["trainer"]["enable_eval"] is False
    assert Path(prepared["trainer"]["gym_config"]) == (tmp_path / "env.yaml").resolve()
    assert config["trainer"]["enable_eval"] is True
    with pytest.raises(ValueError, match="multiple"):
        run_one.prepare_agent_config(config, checkpoint_steps=500_000)
    for name in rollout:
        del config["trainer"][name]
    config["trainer"].pop("rollout_mode", None)
    with pytest.raises(ValueError, match="rollout length"):
        run_one.prepare_agent_config(config, checkpoint_steps=524_288)


def _stub_run(
    monkeypatch: pytest.MonkeyPatch,
    run: Path,
    successes: list[int],
    arguments: list[str],
    *,
    training_finished: bool,
    existing: int = 0,
    saves_last_again: bool = False,
    record_end: str | None = None,
    exit_code: int = 0,
    signal_while: str | None = None,
) -> dict[str, Any]:
    """Run ``run_one.main`` with the child processes replaced.

    The fake training saves one checkpoint per entry of ``successes`` (steps
    100, 200, ...) the moment it starts; the first ``existing`` of them are
    left by an earlier process. With ``saves_last_again`` it also saves the
    last existing step once more in its own output directory, as the trainer
    does when it is resumed at its budget. The fake evaluation writes that
    many successes for the checkpoints it is given, and the fake record says
    the run ended with ``record_end``. The fakes read the command lines
    ``run_one`` builds: the tool is the module name and its options follow.
    With ``signal_while`` the runner receives SIGTERM while its training is
    being started (``"start"``) or waited for at the end (``"stop"``), and is
    expected to leave with exit code 143.
    """
    (run / "agent.yaml").write_text("trainer: {}\n")
    checkpoints = run / "outputs" / "stub_a" / "checkpoints"
    checkpoints.mkdir(parents=True)

    def save(first: int, last: int, directory: Path = checkpoints) -> None:
        for index in range(first, last):
            path = directory / f"stub_step_{100 * (index + 1)}.pt"
            path.write_text("")
            saved = 1000.0 + index if directory == checkpoints else 5000.0
            os.utime(path, (saved, saved))

    save(0, existing)
    seen: dict[str, Any] = {
        "training": None,
        "evaluation_gpus": set(),
        "scored": [],
        "deployments": [],
    }

    def deliver(moment: str) -> None:
        if signal_while == moment and not seen.get("signalled"):
            seen["signalled"] = True
            # What the interpreter does when the signal arrives right here.
            signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)

    class FakeTraining:
        def __init__(self, command: list[str], **options: Any) -> None:
            seen["training"] = command
            deliver("start")
            save(existing, len(successes))
            if saves_last_again:
                again = run / "outputs" / "stub_b" / "checkpoints"
                again.mkdir(parents=True)
                save(existing - 1, existing, again)
            self.returncode = 0 if training_finished else None

        def poll(self) -> int | None:
            return self.returncode

        def terminate(self) -> None:
            self.returncode = -15

        def wait(self, timeout: float | None = None) -> int | None:
            deliver("stop")
            return self.returncode

    def fake_tool(command: list[str], **options: Any) -> SimpleNamespace:
        tool, arguments = command[2].rsplit(".", 1)[-1], command[3:]
        if tool == "score_worlds":
            seen["evaluation_gpus"].add(options["env"].get("CUDA_VISIBLE_DEVICES"))
            seen["deployments"].append(
                arguments[arguments.index("--gym-config") + 1]
                if "--gym-config" in arguments
                else None
            )
            out = Path(arguments[arguments.index("--out-dir") + 1])
            out.mkdir(exist_ok=True)
            sweeps = [
                arguments[i + 1] for i, a in enumerate(arguments) if a == "--sweep"
            ]
            for checkpoint in arguments[1 : arguments.index("--out-dir")]:
                # Like the real tool, which runs in the run directory.
                assert (run / checkpoint).is_file(), checkpoint
                stem = Path(checkpoint).stem
                for sweep in sweeps:
                    group, factors = sweep.split("=")
                    for factor in factors.split(","):
                        (out / f"{stem}__{group}_x{factor}.json").write_text("{}")
                if not sweeps:
                    seen["scored"].append(checkpoint)
                    success = successes[run_one.step_of(Path(checkpoint)) // 100 - 1]
                    (out / f"{stem}.json").write_text(json.dumps({"success": success}))
        stdout = ""
        if tool == "collect_run" and arguments[0] == "start":
            seen["start"] = arguments
        if tool == "collect_run" and arguments[0] == "last":
            last = max((run / "tests").glob("*.json"), key=run_one.step_of)
            stdout = f"{checkpoints / last.stem}.pt\n"
        if tool == "collect_run" and arguments[0] == "record" and record_end:
            (run / "run_record.json").write_text(json.dumps({"end": record_end}))
        return SimpleNamespace(returncode=0, stdout=stdout, stderr="")

    monkeypatch.setattr(run_one.subprocess, "Popen", FakeTraining)
    monkeypatch.setattr(run_one.subprocess, "run", fake_tool)
    monkeypatch.setattr(run_one.time, "sleep", lambda seconds: None)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    handler = signal.getsignal(signal.SIGTERM)
    if signal_while is None:
        assert run_one.main([str(run), *arguments]) == exit_code
    else:
        with pytest.raises(SystemExit) as left:
            run_one.main([str(run), *arguments])
        assert left.value.code == 143
    assert signal.getsignal(signal.SIGTERM) is handler

    def steps(directory: str) -> list[int]:
        return sorted(run_one.step_of(p) for p in (run / directory).glob("*.json"))

    seen.update(
        tests=steps("tests"),
        beyond=steps("tests_beyond"),
        sweep=sorted(path.name for path in (run / "sweep").glob("*.json")),
        exit_code=int((run / "train.rc").read_text()),
    )
    return seen


def test_run_one_stops_training_after_pass_and_sweeps_its_last_checkpoint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Passes at the third of ten checkpoints while the training is running.
    run = tmp_path / "run with spaces"
    run.mkdir()
    result = _stub_run(
        monkeypatch,
        run,
        [0, 100, 210, 190, 220, 230, 240, 250, 255, 256],
        ["--friction", "--test-gpu", "2"],
        training_finished=False,
    )

    assert result["tests"] == [100, 200, 300, 400, 500]
    # The two evaluations after the pass came in one batch of four (--batch).
    assert result["beyond"] == [600, 700, 800]
    assert result["exit_code"] == -15
    # Two parameter groups times the eleven default factors.
    assert len(result["sweep"]) == 22
    assert all(name.startswith("stub_step_500__") for name in result["sweep"])
    assert {name.split("__")[1].split("_x")[0] for name in result["sweep"]} == {
        "body_mass",
        "geom_friction",
    }
    assert result["evaluation_gpus"] == {"2"}
    assert set(result["deployments"]) == {None}


def test_run_one_evaluates_and_sweeps_on_the_deployment_it_is_given(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # A file is found from the run directory, where the evaluations run; a
    # repository-style config path is passed on as it is.
    deployment = tmp_path / "env.eval.yaml"
    deployment.write_text("id: Stub-v1\n")
    monkeypatch.chdir(tmp_path)
    for given, passed in (
        ("env.eval.yaml", str(deployment)),
        ("embodichain/extensions/tasks/configs/stub/env.eval.yaml", None),
    ):
        run = tmp_path / f"run_{passed is None}"
        run.mkdir()
        result = _stub_run(
            monkeypatch,
            run,
            [256, 256, 256],
            ["--test-gym-config", given],
            training_finished=True,
        )

        # The three checkpoints in one batch, then the sweep.
        assert result["deployments"] == [passed or given] * 2
        assert len(result["sweep"]) == 11


def test_run_one_resumes_from_the_checkpoint_with_the_most_steps(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # An earlier process left the checkpoints of steps 100 to 1000.
    result = _stub_run(
        monkeypatch,
        tmp_path,
        [0] * 12,
        ["--resume", "--no-sweep"],
        training_finished=True,
        existing=10,
    )

    assert result["training"][-2] == "--resume"
    assert Path(result["training"][-1]).name == "stub_step_1000.pt"
    assert result["start"][-2:] == ["--resumed-from", result["training"][-1]]
    assert result["tests"] == [100 * (index + 1) for index in range(12)]
    assert result["beyond"] == [] and result["sweep"] == []


def test_run_one_evaluates_a_checkpoint_saved_again_only_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The training had reached its budget of three checkpoints when the runner
    # was stopped; resumed, the trainer saves step 300 once more.
    result = _stub_run(
        monkeypatch,
        tmp_path,
        [0] * 3,
        ["--resume", "--no-sweep"],
        training_finished=True,
        existing=3,
        saves_last_again=True,
    )

    assert Path(result["training"][-1]).parts[-3:] == (
        "stub_a",
        "checkpoints",
        "stub_step_300.pt",
    )
    # The files of the first process are the ones the record keeps.
    assert result["scored"] == [
        f"outputs/stub_a/checkpoints/stub_step_{step}.pt" for step in (100, 200, 300)
    ]


def test_run_one_reports_a_training_that_failed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    result = _stub_run(
        monkeypatch,
        tmp_path,
        [0] * 2,
        ["--no-sweep"],
        training_finished=True,
        record_end="failed",
        exit_code=1,
    )

    # Everything it saved is still evaluated and recorded.
    assert result["tests"] == [100, 200]


@pytest.mark.parametrize("moment", ["start", "stop"])
def test_run_one_stopped_by_a_signal_leaves_no_training_and_writes_its_exit_code(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, moment: str
) -> None:
    # The signal arrives inside the call that starts the training, or while
    # the runner waits for the training it has just told to stop.
    seen = _stub_run(
        monkeypatch,
        tmp_path,
        [0, 250, 250, 250],
        [],
        training_finished=False,
        signal_while=moment,
    )

    assert seen["signalled"]
    # The fake training was terminated, and its exit code is on file.
    assert seen["exit_code"] == -15


def test_run_one_does_not_train_from_scratch_over_existing_checkpoints(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    with pytest.raises(SystemExit, match="--resume"):
        _stub_run(
            monkeypatch, tmp_path, [0] * 3, [], training_finished=True, existing=3
        )


class _StubDynamics:
    """Parameter side of a functional dynamics with two worlds.

    Like the backend, :meth:`parameters` holds only the groups that were set,
    and ``param_spec.patch`` returns a group as one tensor over all of its
    rows, with the nominal value in the rows that were not given.
    """

    device = "cpu"
    worlds = 2

    def __init__(self) -> None:
        nominal = {
            "body_mass": torch.tensor([1.0, 2.0, 4.0]),
            "geom_friction": torch.tensor([0.5, 1.0]),
            "dof_damping": torch.tensor([0.1]),
        }

        def patch(base: Any, **groups: dict[int, torch.Tensor]) -> dict[str, Any]:
            patched = dict(base)
            for group, rows in groups.items():
                values = nominal[group].expand(self.worlds, -1).clone()
                for row, value in rows.items():
                    values[:, row] = value
                patched[group] = values
            return patched

        self.param_spec = SimpleNamespace(
            defaults=lambda groups, batched: {g: nominal[g] for g in groups},
            patch=patch,
            index=lambda group, entity: entity,
        )

    def parameters(self) -> Any:
        return MappingProxyType({})


def _stub_task(randomized: bool) -> tuple[SimpleNamespace, Any, dict[str, Any]]:
    """Return an environment, its own parameter binding and what the task set."""
    dynamics = _StubDynamics()
    own = (
        dynamics.param_spec.patch(
            dynamics.parameters(),
            # One mass and one friction coefficient drawn per world.
            body_mass={2: torch.tensor([3.0, 5.0])},
            geom_friction={0: torch.tensor([0.6, 0.9])},
        )
        if randomized
        else None
    )
    calls: list[Any] = []
    binding = SimpleNamespace(
        build_step_params=lambda overrides=None: own,
        set_physics_params=calls.append,
        calls=calls,
    )
    transition = SimpleNamespace(service=dynamics, binding=binding)
    return SimpleNamespace(_executor=transition), binding, own


def test_sweep_scales_a_group_on_top_of_what_the_task_has_set() -> None:
    env, binding, own = _stub_task(randomized=True)
    scale = score_worlds.ParameterGroupScale(env)

    assert scale.apply("body_mass", 2.0) == 3
    stepped = env._executor.binding.build_step_params()

    # The mass the task drew per world is scaled, not its nominal value, and
    # the friction it drew stays in force.
    torch.testing.assert_close(
        stepped["body_mass"], torch.tensor([[2.0, 4.0, 6.0], [2.0, 4.0, 10.0]])
    )
    assert stepped["geom_friction"] is own["geom_friction"]

    # A group the task did not set starts from its nominal values.
    assert scale.apply("dof_damping", 0.5) == 1
    stepped = env._executor.binding.build_step_params()
    torch.testing.assert_close(stepped["dof_damping"], torch.tensor([[0.05], [0.05]]))
    assert stepped["body_mass"] is own["body_mass"]
    assert stepped["geom_friction"] is own["geom_friction"]

    # The task still reaches its own binding, and gets it back afterwards.
    env._executor.binding.set_physics_params("drawn at a reset")
    assert binding.calls == ["drawn at a reset"]
    scale.restore()
    assert env._executor.binding is binding


def test_sweep_of_a_task_without_parameters_scales_the_nominal_values() -> None:
    env, _, _ = _stub_task(randomized=False)

    assert score_worlds.ParameterGroupScale(env).apply("geom_friction", 1.5) == 2
    stepped = env._executor.binding.build_step_params()

    assert set(stepped) == {"geom_friction"}
    torch.testing.assert_close(
        stepped["geom_friction"], torch.tensor([[0.75, 1.5], [0.75, 1.5]])
    )


@pytest.mark.parametrize(
    ("spelling", "other"),
    [
        (None, False),
        ("env.eval.yaml", True),
        ("{directory}/env.eval.yaml", True),
        ("env.yaml", False),
    ],
    ids=["training", "relative", "absolute", "training_spelled_out"],
)
def test_every_evaluation_runs_in_an_environment_of_its_own(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, spelling: str | None, other: bool
) -> None:
    (tmp_path / "agent.yaml").write_text("trainer: {gym_config: env.yaml}\n")
    for name in ("env.yaml", "env.eval.yaml"):
        (tmp_path / name).write_text("id: Stub-v1\n")
    monkeypatch.chdir(tmp_path)
    opened: list[SimpleNamespace] = []

    def open_runtime(config: dict[str, Any], **options: Any) -> SimpleNamespace:
        env, _, _ = _stub_task(randomized=False)
        # A task that keeps state across resets, as a curriculum does: the
        # more episodes this environment has played, the easier its starts.
        env.played = 0
        runtime = SimpleNamespace(
            env=env,
            policy=None,
            env_id="Stub-v1",
            gym_config=config["trainer"]["gym_config"],
            closed=False,
        )
        opened.append(runtime)
        return runtime

    def evaluate(policy: Any, env: Any, **options: Any) -> dict[str, Any]:
        env.played += 1
        return {"success": 100 * env.played}

    monkeypatch.setattr(score_worlds, "_register_tasks", lambda: None)
    monkeypatch.setattr(score_worlds, "_open_runtime", open_runtime)
    monkeypatch.setattr(
        score_worlds, "_close_runtime", lambda runtime: setattr(runtime, "closed", True)
    )
    monkeypatch.setattr(score_worlds, "load_checkpoint", lambda *args: None)
    monkeypatch.setattr(score_worlds, "evaluate_policy", evaluate)

    arguments = ["agent.yaml", "a_step_100.pt", "b_step_200.pt", "--out-dir", "out"]
    arguments += ["--device", "cpu", "--sweep", "body_mass=0.5,1.0"]
    if spelling:
        arguments += ["--gym-config", spelling.format(directory=tmp_path)]
    assert score_worlds.main(arguments) == 0

    results = [json.loads(p.read_text()) for p in sorted(Path("out").glob("*.json"))]
    # Two checkpoints times two factors, none of them in a used environment.
    assert len(results) == len(opened) == 4
    assert all(runtime.closed for runtime in opened)
    assert {result["success"] for result in results} == {100}
    # Another deployment than the training one has one name, however its path
    # was written; the gym config of the training has none.
    deployment = (tmp_path / "env.eval.yaml").resolve()
    named = deployment.as_posix() if other else None
    assert {result["gym_config"] for result in results} == {named}
    built = deployment if other else (tmp_path / "env.yaml").resolve()
    expected = str(built) if spelling else "env.yaml"
    assert {runtime.gym_config for runtime in opened} == {expected}


def test_a_packaged_gym_config_is_named_by_its_repository_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    name = "embodichain/extensions/tasks/configs/tasks/stub/env.eval.yaml"
    packaged = resolve_config_path(name, base_dir=tmp_path)
    monkeypatch.chdir(tmp_path)

    # The same name from every checkout, so that runs can be compared.
    assert packaged.is_absolute()
    assert score_worlds.gym_config_name(packaged) == name
    own = tmp_path / "env.eval.yaml"
    assert score_worlds.gym_config_name(Path("env.eval.yaml")) == own.as_posix()


@pytest.mark.parametrize(
    ("setting", "other", "message"),
    [
        ("worlds", 64, "numbers of environments"),
        ("seed", 1, "seeds"),
        ("gym_config", "env.eval.yaml", "gym configs"),
    ],
)
@pytest.mark.parametrize("directory", ["tests", "sweep"])
def test_record_refuses_evaluations_that_do_not_share_their_settings(
    tmp_path: Path, setting: str, other: Any, message: str, directory: str
) -> None:
    _write_run(
        tmp_path,
        processes=[(1000.0, "stub_a", {100: 1010.0, 200: 1020.0})],
        evaluations={100: ("stub_a", 60), 200: ("stub_a", 256)},
        exit_code=0,
        budget=200,
    )
    result = json.loads((tmp_path / "tests" / "stub_step_200.json").read_text())
    assert build_record([tmp_path])["test"]["gym_config"] is None
    result[setting] = other
    if directory == "sweep":
        # 60 of 64 episodes would read as 23% beside evaluations of 256.
        result.update(group="body_mass", factor=1.0, success=60)
        (tmp_path / "sweep").mkdir()
    name = "stub_step_200.json"
    (tmp_path / directory / name).write_text(json.dumps(result))

    with pytest.raises(ValueError, match=message):
        build_record([tmp_path])


def test_record_names_the_deployment_its_evaluations_ran_on(tmp_path: Path) -> None:
    _write_run(
        tmp_path,
        processes=[(1000.0, "stub_a", {100: 1010.0})],
        evaluations={100: ("stub_a", 256)},
        exit_code=0,
        budget=100,
    )
    path = tmp_path / "tests" / "stub_step_100.json"
    path.write_text(
        json.dumps({**json.loads(path.read_text()), "gym_config": "env.eval.yaml"})
    )

    assert build_record([tmp_path])["test"]["gym_config"] == "env.eval.yaml"


def test_summary_refuses_a_record_with_two_numbers_of_environments(
    tmp_path: Path,
) -> None:
    record = _record({"algorithm": {"name": "apg"}}, 0, [(100, 1.0, 60)], budget=100)
    record["test"]["worlds"] = [64, 256]
    path = tmp_path / "run_record.json"
    path.write_text(json.dumps(record))

    with pytest.raises(ValueError, match="different numbers of environments"):
        summarize_runs.load([path])


def test_summary_refuses_runs_of_a_task_evaluated_on_different_gym_configs(
    tmp_path: Path,
) -> None:
    def write(
        name: str,
        task: str,
        seed: int,
        gym_config: str | None,
        trained_on: str = "stub/env.yaml",
    ) -> Path:
        method = {"algorithm": {"name": "apg"}, "trainer": {"gym_config": trained_on}}
        record = _record(method, seed, [(1, 1.0, 256)], budget=1)
        record["task"] = task
        if gym_config:
            record["test"]["gym_config"] = gym_config
        (tmp_path / name).write_text(json.dumps(record))
        return tmp_path / name

    paths = [
        write("stub_s0.json", "Stub-v1", 0, None),
        write("stub_s1.json", "Stub-v1", 1, None),
        write("other_s0.json", "Other-v1", 0, "other/env.eval.yaml"),
    ]
    # Each task on one deployment of its own.
    assert len(summarize_runs.load(paths)) == 3

    # A reward variant evaluated on the gym config the standard runs trained
    # and were evaluated on: the same evaluation, named by one and not by the
    # others.
    variant = "stub/env.isaaclab_reward.yaml"
    paths.append(write("reward_s0.json", "Stub-v1", 0, "stub/env.yaml", variant))
    assert len(summarize_runs.load(paths)) == 4

    # A second seed of the variant, evaluated on its own gym config instead.
    more = write("reward_s1.json", "Stub-v1", 1, None, variant)
    with pytest.raises(ValueError, match="Stub-v1 trained on its deployment"):
        summarize_runs.load([*paths, more])

    # Seed 1 evaluated on full gravity is not a second seed of seed 0.
    write("stub_s1.json", "Stub-v1", 1, "stub/env.eval.yaml")
    with pytest.raises(ValueError, match="Stub-v1 were evaluated on different gym"):
        summarize_runs.load(paths)


def test_figures_of_a_task_stay_below_the_output_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    drawn: list[Path] = []
    monkeypatch.setattr(
        metric_figures,
        "draw_engine_figures",
        lambda measurements, directory: drawn.append(directory) or [],
    )
    out = tmp_path / "figures"
    names = ("../../outside", "/elsewhere/DiffStub-v1", "DiffCartPole-v1")
    files = []
    for index, name in enumerate(names):
        files.append(tmp_path / f"engine_{index}.json")
        files[-1].write_text(json.dumps({"task": name}))

    arguments = ["--out", str(out), "--engine", *map(str, files)]
    assert metric_figures.main(arguments) == 0

    assert sorted(drawn) == [
        out / "CartPole",
        out / "elsewhere_DiffStub",
        out / "outside",
    ]
    assert metric_figures._file_name("a/../../b") == "a_.._.._b"
    assert metric_figures._file_name("..") == "unnamed"
    # Two tasks that would share a directory are not drawn over each other.
    files[0].write_text(json.dumps({"task": "elsewhere_DiffStub"}))
    with pytest.raises(SystemExit, match="separate calls"):
        metric_figures.main(arguments)


def test_trainer_log_summary_leaves_out_updates_after_the_last_evaluation(
    tmp_path: Path,
) -> None:
    from torch.utils.tensorboard import SummaryWriter

    writer = SummaryWriter(str(tmp_path))
    for index in range(5):
        step, wall_time = 1000 * (index + 1), 100.0 + 10.0 * index
        writer.add_scalar("charts/SPS", 0.0, step, walltime=wall_time)
        writer.add_scalar("train/num_skipped_updates", index, step, walltime=wall_time)
        writer.add_scalar(
            "train/action_adjoint_preclip_max_norm",
            10.0**index,
            step,
            walltime=wall_time,
        )
    writer.close()
    events = list(tmp_path.glob("events.out.tfevents.*"))

    summary = summarize_files(events, upto_step=3000)

    assert summary["steps"] == 2000
    assert summary["seconds"] == pytest.approx(20.0)
    assert summary["sps"] == pytest.approx(100.0)
    assert summary["skipped"] == 2
    assert summary["grad_max"] == pytest.approx(100.0)
    assert summarize_files(events)["steps"] == 4000


def test_trainer_log_summary_takes_the_skipped_total_from_the_last_process(
    tmp_path: Path,
) -> None:
    from torch.utils.tensorboard import SummaryWriter

    # The directory of the second process sorts before the one of the first.
    for directory, first_time, skipped in (
        ("b_first", 100.0, 1),
        ("a_second", 500.0, 3),
    ):
        writer = SummaryWriter(str(tmp_path / directory))
        for index in range(2):
            wall_time = first_time + 10.0 * index
            writer.add_scalar("charts/SPS", 0.0, 1000 * (index + 1), walltime=wall_time)
            writer.add_scalar(
                "train/num_skipped_updates",
                skipped,
                1000 * (index + 1),
                walltime=wall_time,
            )
        writer.close()

    summary = summarize_files(sorted(tmp_path.rglob("events.out.tfevents.*")))

    assert summary["segments"] == 2
    assert summary["skipped"] == 3


def _record(
    method: dict[str, Any],
    seed: int,
    tests: list[tuple[int, float, int]],
    *,
    budget: int,
    sweep: dict[float, int] | None = None,
) -> dict[str, Any]:
    """Return the fields of a run record that the summary reads."""
    passed = next((t for t in tests if t[2] >= 205), None)
    return {
        "task": "Stub-v1",
        "seed": seed,
        "train_config": method,
        "budget_steps": budget,
        "end": "budget",
        "segments": [{}],
        "test": {"worlds": [256], "pass_count": 205},
        "tests": [
            {"step": step, "train_seconds": seconds, "success": success}
            for step, seconds, success in tests
        ],
        "first_pass": passed and {"step": passed[0], "train_seconds": passed[1]},
        "held_after_pass": None,
        "trainer_log": {"sps": 1000.0, "skipped": 0, "clipped": 0.25},
        "whole_run_steps_per_s": 500.0,
        "sweeps": {
            "body_mass": [
                {"factor": factor, "step": tests[-1][0], "success": success}
                for factor, success in (sweep or {}).items()
            ]
        },
    }


@pytest.mark.parametrize(
    ("train_config", "expected"),
    [
        ({"algorithm": {"name": "ppo"}}, "PPO"),
        ({"algorithm": {"name": "apg"}}, "APG"),
        (
            {"algorithm": {"name": "apg_actor_critic"}, "trainer": {}},
            "SHAC (Eager)",
        ),
        (
            {
                "algorithm": {"name": "apg_actor_critic"},
                "trainer": {"use_cuda_graph": True},
            },
            "SHAC (CG)",
        ),
        (
            {
                "algorithm": {"name": "apg_actor_critic"},
                "trainer": {"rollout_mode": "adaptive_truncated_bptt"},
            },
            "AHAC",
        ),
        (
            {
                "algorithm": {"name": "apg_actor_critic"},
                "trainer": {"adversarial_dr": {"enabled": True}},
            },
            "Grad-AdvDR",
        ),
        (
            {"algorithm": {"name": "ppo"}, "trainer": {"gym_config": "a/env.yaml"}},
            "PPO",
        ),
        (
            {
                "algorithm": {"name": "apg_actor_critic"},
                "trainer": {"gym_config": "/a/b/env.isaaclab_reward.yaml"},
            },
            "SHAC (Eager) [isaaclab_reward]",
        ),
    ],
)
def test_method_label_follows_the_training_config(
    train_config: dict[str, Any], expected: str
) -> None:
    assert summarize_runs.method_label(train_config) == expected


def test_summary_measures_methods_over_the_same_step_range(tmp_path: Path) -> None:
    ppo, apg = {"algorithm": {"name": "ppo"}}, {"algorithm": {"name": "apg"}}
    records = {
        # Reaches 100% at 1 M steps and stays: area over 0-2 M is 0.75.
        "ppo_s0": _record(
            ppo,
            0,
            [(1_000_000, 60.0, 256), (2_000_000, 120.0, 256)],
            budget=2_000_000,
            sweep={0.8: 256, 1.0: 256, 1.2: 192, 1.5: 0},
        ),
        # A larger budget; only its first 2 M steps count for the area.
        "apg_s0": _record(
            apg,
            0,
            [(2_000_000, 30.0, 0), (4_000_000, 60.0, 256)],
            budget=4_000_000,
        ),
        "apg_s1": _record(apg, 1, [(2_000_000, 30.0, 128)], budget=4_000_000),
    }
    paths = []
    for name, record in records.items():
        paths.append(tmp_path / f"{name}.json")
        paths[-1].write_text(json.dumps(record))

    rows = summarize_runs.table(summarize_runs.load(paths))
    by_run = {(row["method"], row["seed"]): row for row in rows}

    assert [(row["method"], row["seed"]) for row in rows] == [
        ("PPO", 0),
        ("APG", 0),
        ("APG", 1),
    ]
    assert by_run["PPO", 0]["area_common_range"] == pytest.approx(0.75)
    assert by_run["APG", 0]["area_common_range"] == pytest.approx(0.0)
    assert by_run["APG", 1]["area_common_range"] == pytest.approx(0.25)
    assert by_run["PPO", 0]["first_pass_step_M"] == 1.0
    assert by_run["PPO", 0]["first_pass_wall_min"] == 1.0
    assert by_run["APG", 1]["first_pass_step_M"] == ""
    # 256 -> 192 of 256 within +-20% is a drop of 25 points; x1.5 is outside.
    assert by_run["PPO", 0]["worst_drop_within_20pct_pts"] == pytest.approx(25.0)
    assert by_run["PPO", 0]["clipped_grad_max"] == 0.25
    apg_summary = summarize_runs.method_summary(rows)[1]
    assert (apg_summary["seeds"], apg_summary["passed"]) == (2, 1)
    assert apg_summary["last_rate_pct"] == pytest.approx((75.0, 50.0, 100.0))


def test_summary_keeps_the_deployments_of_one_task_and_method_apart(
    tmp_path: Path,
) -> None:
    def config(algorithm: str, gym_config: str) -> dict[str, Any]:
        return {"algorithm": {"name": algorithm}, "trainer": {"gym_config": gym_config}}

    records = {
        "apg_s0": _record(config("apg", "stub/env.yaml"), 0, [(1, 1.0, 256)], budget=1),
        "reward_s0": _record(
            config("ppo", "stub/env.isaaclab_reward.yaml"), 0, [(1, 1.0, 0)], budget=1
        ),
        "reward_s1": _record(
            config("ppo", "stub/env.isaaclab_reward.yaml"), 1, [(1, 1.0, 128)], budget=1
        ),
        "ppo_s0": _record(config("ppo", "stub/env.yaml"), 0, [(1, 1.0, 256)], budget=1),
    }
    paths = []
    for name, record in records.items():
        paths.append(tmp_path / f"{name}.json")
        paths[-1].write_text(json.dumps(record))

    summaries = summarize_runs.method_summary(
        summarize_runs.table(summarize_runs.load(paths))
    )

    # The same task, algorithm and seed 0 twice: two methods, not one of three seeds.
    assert [(item["method"], item["seeds"]) for item in summaries] == [
        ("PPO", 1),
        ("PPO [isaaclab_reward]", 2),
        ("APG", 1),
    ]
    assert summaries[1]["last_rate_pct"] == pytest.approx((25.0, 0.0, 50.0))


def test_band_keeps_the_last_value_of_a_seed_that_stopped_earlier() -> None:
    early = {"steps": np.array([1.0, 2.0, 3.0]), "rate": np.array([0.0, 50.0, 100.0])}
    late = {"steps": np.array([2.0, 4.0]), "rate": np.array([20.0, 40.0])}

    grid, mean, lowest, highest = summarize_runs.band([early, late], "steps")

    np.testing.assert_allclose(grid, [2.0, 3.0, 4.0])
    np.testing.assert_allclose(mean, [35.0, 65.0, 70.0])
    np.testing.assert_allclose(lowest, [20.0, 30.0, 40.0])
    np.testing.assert_allclose(highest, [50.0, 100.0, 100.0])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
