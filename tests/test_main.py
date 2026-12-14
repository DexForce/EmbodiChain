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

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

import embodichain.cli.list_task as list_task
import embodichain.cli.main as cli
from embodichain import __main__ as entrypoint

EXPECTED_COMMANDS = {
    "doctor",
    "new",
    "mcp",
    "analyze-workspace",
    "annotate-grasp",
    "benchmark",
    "data",
    "dataset",
    "decompose-urdf",
    "eval-policy",
    "expansion",
    "gensim",
    "affordance",
    "label-grasps",
    "list-robot",
    "list-task",
    "show-task",
    "preview-asset",
    "preview-robot",
    "preview-material",
    "preview_lerobot_data",
    "real2sim",
    "run-task",
    "run-example",
    "run-atomic-skill",
    "scene-engine",
    "scene-randomization",
    "search-scene-feasibility",
    "asset-engine",
    "task-engine",
    "task-program",
    "train-rl",
    "train-sl",
    "preview-scene",
    "workspace-cache",
}


def test_all_public_commands_are_registered() -> None:
    """Every documented public CLI should have one unified command."""
    assert {command.name for command in cli.COMMANDS} == EXPECTED_COMMANDS
    assert entrypoint.COMMANDS is cli.COMMANDS
    assert entrypoint.Command is cli.Command
    assert entrypoint.build_parser is cli.build_parser
    assert entrypoint.main is cli.main


def test_new_project_respects_existing_directory(tmp_path: Path) -> None:
    destination = tmp_path / "my_lab"
    destination.mkdir()
    readme = destination / "README.md"
    readme.write_text("original")
    with pytest.raises(SystemExit) as result:
        cli.main(["new", "project", str(destination)])
    assert result.value.code == 2
    assert readme.read_text() == "original"


def test_affordance_help_lists_labeling_and_cache_commands(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as result:
        cli.main(["affordance", "--help"])

    assert result.value.code == 0
    help_text = capsys.readouterr().out
    assert "label-grasps" in help_text
    assert "precompute-grasp-cache" in help_text


def test_workspace_cache_command_uses_dedicated_cli_adapter() -> None:
    """The workspace cache command resolves its dedicated CLI adapter."""
    command = next(
        command for command in cli.COMMANDS if command.name == "workspace-cache"
    )

    assert command.target == "embodichain.cli.workspace_cache:main"


def test_list_task_command_uses_dedicated_cli_adapter() -> None:
    """The task listing command resolves its dedicated CLI adapter."""
    command = next(command for command in cli.COMMANDS if command.name == "list-task")

    assert command.target == "embodichain.cli.list_task:main"


def test_root_help_does_not_import_command_modules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Top-level help should remain lightweight."""

    def fail_if_loaded(_: str) -> None:
        raise AssertionError("Top-level help loaded a command module")

    monkeypatch.setattr(cli, "_load_handler", fail_if_loaded)

    with pytest.raises(SystemExit) as exc_info:
        cli.main(["--help"])

    assert exc_info.value.code == 0


def test_dispatch_forwards_subcommand_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The selected command should receive all arguments after its name."""
    received: list[str] = []

    def fake_handler(argv: Sequence[str] | None = None) -> None:
        received.extend(argv or [])

    monkeypatch.setattr(cli, "_load_handler", lambda _: fake_handler)

    cli.main(["preview-asset", "--asset_path", "robot.urdf", "--headless"])

    assert received == ["--asset_path", "robot.urdf", "--headless"]


def test_run_task_dispatches_to_task_launcher(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Run-task forwards arguments to the task launcher unchanged."""
    loaded_targets: list[str] = []
    received: list[str] = []

    def fake_handler(argv: Sequence[str] | None = None) -> None:
        received.extend(argv or [])

    def load_handler(target: str):
        loaded_targets.append(target)
        return fake_handler

    monkeypatch.setattr(cli, "_load_handler", load_handler)

    cli.main(["run-task", "--gym_config", "task.yaml", "--headless"])

    assert loaded_targets == ["embodichain.lab.scripts.run_task:cli"]
    assert received == ["--gym_config", "task.yaml", "--headless"]


@pytest.mark.parametrize("layout_format", ["json", "packed"])
def test_scene_randomization_dispatch_preserves_generation_arguments(
    monkeypatch: pytest.MonkeyPatch,
    layout_format: str,
) -> None:
    """The scene layout command forwards its workspace, policy and storage options."""
    loaded_targets: list[str] = []
    received: list[str] = []
    arguments = [
        "--output_root",
        "outputs/tabletop scene",
        "--config",
        "configs/layout policy.yaml",
        "--layout-format",
        layout_format,
        "--rebuild",
    ]

    def fake_handler(argv: Sequence[str] | None = None) -> None:
        received.extend(argv or [])

    def load_handler(target: str) -> Callable[[Sequence[str] | None], None]:
        loaded_targets.append(target)
        return fake_handler

    monkeypatch.setattr(cli, "_load_handler", load_handler)

    cli.main(["scene-randomization", *arguments])

    assert loaded_targets == ["embodichain.gen_sim.scene_engine.cli.randomization:main"]
    assert received == arguments


def test_run_env_is_rejected_without_loading_a_handler(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The removed command fails before importing the launcher."""

    def fail_if_loaded(_: str) -> None:
        raise AssertionError("Removed command loaded a handler")

    monkeypatch.setattr(cli, "_load_handler", fail_if_loaded)

    with pytest.raises(SystemExit) as exc_info:
        cli.main(["run-env", "--gym_config", "task.yaml"])

    assert exc_info.value.code == 2
    assert "invalid choice: 'run-env'" in capsys.readouterr().err


def test_root_help_lists_only_the_task_launcher() -> None:
    """Public help advertises the single task execution command."""
    help_text = cli.build_parser().format_help()

    assert "run-task" in help_text
    assert "run-env" not in help_text


def test_run_task_help_uses_canonical_name(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Dispatch reaches the task launcher's complete argument parser."""
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["run-task", "--help"])

    assert exc_info.value.code == 0
    output = capsys.readouterr().out
    assert "usage: embodichain run-task" in output
    assert "--gym_config" in output
    assert "run-env" not in output


def test_list_task_table_matches_startup_summary_style(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """List-task uses the same framed summary style as environment startup."""
    list_task._print_environment_entries(
        [
            list_task._EnvironmentListEntry(
                "PickPlace-v1",
                ("manipulation", "pick_place"),
                {list_task._TASK_PROGRAM},
                {"ur5"},
                {"task.ur5.yaml"},
            )
        ]
    )

    output = capsys.readouterr().out
    assert output.startswith("╭")
    assert "EmbodiChain · Task Catalog · 1 task · 1 environment" in output
    assert output.rstrip().endswith("╯")


@pytest.mark.parametrize(
    ("terminal_width", "expected_width"),
    [(40, 80), (80, 80), (100, 100), (140, 120)],
)
def test_list_task_table_is_bounded_to_terminal_width(
    monkeypatch: pytest.MonkeyPatch,
    terminal_width: int,
    expected_width: int,
) -> None:
    """Long catalog values wrap instead of widening the terminal table."""
    monkeypatch.setattr(
        shutil,
        "get_terminal_size",
        lambda fallback=(100, 24): os.terminal_size((terminal_width, 24)),
    )
    output = list_task._format_environment_entries(
        [
            list_task._EnvironmentListEntry(
                "TaskProgramOpenDrawerWithAnIntentionallyLongEnvironmentName-v1",
                ("manipulation", "open_drawer_with_a_long_task_name"),
                {list_task._TASK_PROGRAM},
                {"dual_ur5_dh_pgi_140_80_with_additional_sensors"},
                {"task.dual_ur5_dh_pgi_140_80.with_additional_sensors.yaml"},
            )
        ]
    )

    assert max(len(line) for line in output.splitlines()) == expected_width


def test_list_task_table_uses_tty_color_without_changing_content(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TTY styling colors key columns and NO_COLOR disables those escapes."""
    entries = [
        list_task._EnvironmentListEntry(
            "PickPlace-v1",
            ("manipulation", "pick_place"),
            {list_task._TASK_PROGRAM},
            {"ur5"},
            {"task.ur5.yaml"},
        )
    ]
    monkeypatch.setattr(
        sys,
        "stdout",
        SimpleNamespace(isatty=lambda: True),
    )
    monkeypatch.delenv("NO_COLOR", raising=False)

    colored = list_task._format_environment_entries(entries)
    assert "\033[1;36m" in colored
    assert "\033[1;32m" in colored
    assert "\033[1;33m" in colored

    monkeypatch.setenv("NO_COLOR", "1")
    plain = list_task._format_environment_entries(entries)
    assert "\033[" not in plain
    assert re.sub(r"\033\[[0-9;]*m", "", colored) == plain


def test_list_task_discovers_and_prints_task_tree(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """List-task renders folder hierarchy and precise task capabilities."""
    discovery_calls: list[None] = []
    registration = ModuleType("embodichain.lab.gym.utils.registration")
    registration.discover_task_packages = lambda: discovery_calls.append(None)
    monkeypatch.setitem(
        sys.modules,
        "embodichain.lab.gym.utils.registration",
        registration,
    )
    monkeypatch.setattr(
        list_task,
        "_collect_environment_entries",
        lambda: [
            list_task._EnvironmentListEntry(
                "CartPoleRL",
                ("classic_control", "cart_pole"),
                {list_task._RL},
                {"Cart"},
                {"env.json", "env.yaml"},
            ),
            list_task._EnvironmentListEntry(
                "HandOver-v1",
                ("manipulation", "hand_over"),
                {list_task._TASK_PROGRAM},
                {"dual_ur5_dh_pgi_140_80"},
                {"task.dual_ur5_dh_pgi_140_80.yaml"},
            ),
            list_task._EnvironmentListEntry(
                "TaskProgramOpenDrawer-Franka-v1",
                ("manipulation", "open_drawer"),
                {list_task._TASK_PROGRAM},
                {"franka_panda"},
                {"task.franka.yaml"},
            ),
            list_task._EnvironmentListEntry(
                "TaskProgramOpenDrawer-v1",
                ("manipulation", "open_drawer"),
                {list_task._TASK_PROGRAM},
                {"ur5_dh_pgi_140_80"},
                {"task.ur5.yaml"},
            ),
            list_task._EnvironmentListEntry(
                "BlocksRankingRGB-v1",
                ("manipulation", "tableware", "blocks_ranking_rgb"),
                {list_task._TASK_PROGRAM},
                {"cobotmagic"},
                {"task.cobotmagic.yaml"},
            ),
            list_task._EnvironmentListEntry(
                "StackCups-v1",
                ("manipulation", "tableware", "stack_cups"),
                set(),
            ),
        ],
    )
    monkeypatch.setattr(
        shutil,
        "get_terminal_size",
        lambda fallback=(100, 24): os.terminal_size((120, 24)),
    )

    cli.main(["list-task"])

    assert discovery_calls == [None]
    output = capsys.readouterr().out
    assert output.startswith("╭")
    assert "EmbodiChain · Task Catalog · 5 tasks · 6 environments" in output
    assert output.rstrip().endswith("╯")
    assert max(len(line) for line in output.splitlines()) <= 120

    rows = [
        line.split("│") for line in output.splitlines() if len(line.split("│")) == 7
    ]
    task_column = "".join(row[1].strip() for row in rows)
    environment_column = "".join(row[2].strip() for row in rows)
    capability_column = "".join(row[4].strip() for row in rows)
    for value in (
        "classic_control/",
        "cart_pole",
        "manipulation/",
        "hand_over",
        "open_drawer",
        "tableware/",
        "blocks_ranking_rgb",
        "stack_cups",
    ):
        assert value in task_column
    for value in (
        "CartPoleRL",
        "HandOver-v1",
        "TaskProgramOpenDrawer-Franka-v1",
        "TaskProgramOpenDrawer-v1",
        "BlocksRankingRGB-v1",
        "StackCups-v1",
    ):
        assert value in environment_column
    for value in (
        "Expert Demo: Task Program",
        "Environment Only",
    ):
        assert re.sub(r"\s+", "", value) in re.sub(r"\s+", "", capability_column)


def test_list_task_help_explains_environment_only_label(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """List-task help defines the fallback capability label."""
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["list-task", "--help"])

    assert exc_info.value.code == 0
    assert "Environment Only" in capsys.readouterr().out


def test_config_environment_entries_use_task_paths_and_artifacts(
    tmp_path: Path,
) -> None:
    """Task-local configs provide hierarchy and explicit capabilities."""
    expert_task = tmp_path / "manipulation" / "pick_place"
    expert_task.mkdir(parents=True)
    (expert_task / "task.ur5.yaml").write_text(
        json.dumps(
            {
                "id": "PickPlace-v1",
                "task_program": {
                    "program": "task_program/program.yaml",
                    "integration": "task_program/integration.yaml",
                    "execution_policy": "policies/trajectory.yaml",
                },
                "embodiment": {
                    "component": "../../../components/embodiments/ur5.yaml",
                },
            }
        ),
        encoding="utf-8",
    )
    (expert_task / "env.yaml").write_text(
        "environment_id: pick_place\nphysics: default\nsimulation: {}\nenv: {}\n",
        encoding="utf-8",
    )
    (expert_task / "notes.yaml").write_text(
        "- reusable\n- metadata\n", encoding="utf-8"
    )

    rl_task = tmp_path / "classic_control" / "point_mass"
    agents = rl_task / "agents"
    agents.mkdir(parents=True)
    (agents / "ppo.json").write_text(
        json.dumps(
            {
                "trainer": {
                    "learning_env": {"name": "PointMassRL"},
                }
            }
        ),
        encoding="utf-8",
    )

    entries = list_task._config_environment_entries([tmp_path])

    expert = entries["pickplace-v1"]
    assert expert.task_path == ("manipulation", "pick_place")
    assert expert.capabilities == {list_task._TASK_PROGRAM}
    assert expert.embodiments == {"ur5"}
    assert expert.config_names == {"task.ur5.yaml"}
    assert "pick_place" not in entries
    learning = entries["pointmassrl"]
    assert learning.task_path == ("classic_control", "point_mass")
    assert learning.capabilities == {list_task._RL}
    assert learning.embodiments == set()
    assert learning.config_names == set()


def test_config_environment_entries_infer_inline_robot_embodiments(
    tmp_path: Path,
) -> None:
    """Inline robot configs expose their type or UID as the embodiment name."""
    task = tmp_path / "special" / "inline_robot"
    task.mkdir(parents=True)
    (task / "typed.json").write_text(
        json.dumps(
            {
                "id": "TypedRobot-v1",
                "robot": {"robot_type": "URRobot", "uid": "Manipulator"},
            }
        ),
        encoding="utf-8",
    )
    (task / "uid.json").write_text(
        json.dumps({"id": "UidRobot-v1", "robot": {"uid": "UR10"}}),
        encoding="utf-8",
    )

    entries = list_task._config_environment_entries([tmp_path])

    assert entries["typedrobot-v1"].embodiments == {"URRobot"}
    assert entries["uidrobot-v1"].embodiments == {"UR10"}


def test_handwritten_demo_detection_uses_environment_hooks() -> None:
    """Only task classes overriding a demo hook are handwritten demos."""
    from embodichain.extensions.tasks.manipulation.tableware.blocks_ranking_size import (
        BlocksRankingSizeEnv,
    )
    from embodichain.lab.gym.envs import EmbodiedEnv

    class HandwrittenDemoEnv(EmbodiedEnv):
        def create_demo_segments(self, **kwargs: object) -> tuple[()]:
            return ()

    assert list_task._implements_handwritten_demo(HandwrittenDemoEnv)
    assert not list_task._implements_handwritten_demo(BlocksRankingSizeEnv)


def test_subcommand_help_uses_complete_command_parser(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Subcommand help should show real arguments instead of an empty shell."""
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["asset-engine", "--help"])

    assert exc_info.value.code == 0
    output = capsys.readouterr().out
    assert "embodichain asset-engine" in output
    assert "--input_dir" in output
    assert "--output_root" in output
    assert "--category" in output


def test_preview_scene_help_includes_output_and_viser_options(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Preview Scene should expose its required path and optional Viser settings."""
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["preview-scene", "--help"])

    assert exc_info.value.code == 0
    output = capsys.readouterr().out
    assert "--usd-file" in output
    assert "--simulate" in output
    assert "--output_root" not in output
    assert "--viser" in output


def test_preview_lerobot_data_help_includes_validation_options(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The unified dataset preview exposes its path and validation arguments."""
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["preview_lerobot_data", "--help"])

    assert exc_info.value.code == 0
    output = capsys.readouterr().out
    assert "usage: embodichain preview_lerobot_data" in output
    assert "dataset_root" in output
    assert "--expect-segments" in output
    assert "--latest" in output


def test_nested_benchmark_help_uses_suite_parser(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Nested benchmark help should include suite-specific arguments."""
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["benchmark", "rl", "--help"])

    assert exc_info.value.code == 0
    output = capsys.readouterr().out
    assert "--tasks" in output
    assert "--algorithms" in output
    assert "--rebuild-report-only" in output


def test_benchmark_help_distinguishes_benchmark_domains(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Benchmark categories remain discoverable at the shared command root."""
    cli.main(["benchmark", "--help"])

    output = " ".join(capsys.readouterr().out.split())
    assert "motion-generation" in output
    assert "Motion Planning or Atomic Skills suites" in output
    assert "atomic-skill-profile" in output
    assert not re.search(r"\batomic-action\b(?!-profile)", output)
    assert "Profile individual atomic skills" in output
    assert "robotics-kinematic-solver" in output
    assert "rendering" in output


@pytest.mark.parametrize(
    ("suite_args", "expected_suite"),
    [
        ([], "motion_panda_free_space_smoke"),
        (
            ["--suite", "motion_ur5_free_space_coverage"],
            "motion_ur5_free_space_coverage",
        ),
        (["--suite", "atomic_franka_robotiq_smoke"], "atomic_franka_robotiq_smoke"),
    ],
)
def test_motion_generation_dispatch_selects_suite(
    monkeypatch: pytest.MonkeyPatch,
    suite_args: list[str],
    expected_suite: str,
) -> None:
    """The domain command forwards either family and its canonical default."""
    from embodichain.extensions.benchmarks.motion_generation import cli as run_benchmark

    received: dict[str, object] = {}

    def fake_run_all_benchmarks(**kwargs: object) -> None:
        received.update(kwargs)

    monkeypatch.setattr(run_benchmark, "run_all_benchmarks", fake_run_all_benchmarks)

    cli.main(["benchmark", "motion-generation", *suite_args, "--algorithms", "toppra"])

    assert received["suite_name"] == expected_suite
    assert received["algorithms"] == ["toppra"]


def test_atomic_skill_profile_help_uses_complete_parser(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Profiling help exposes the selected action and workload profile."""
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["benchmark", "atomic-skill-profile", "--help"])

    assert exc_info.value.code == 0
    output = capsys.readouterr().out
    assert "usage: embodichain benchmark atomic-skill-profile" in output
    assert "--action" in output
    assert "--profile" in output


@pytest.mark.parametrize("fail", [False, True])
def test_atomic_skill_profile_forwards_arguments_and_restores_argv(
    monkeypatch: pytest.MonkeyPatch,
    fail: bool,
) -> None:
    """Delegated parsing preserves arguments and restores argv on either exit."""
    from scripts.benchmark.atomic_skill import run_benchmark

    received: dict[str, object] = {}
    original_argv = ["caller", "--unrelated-option"]
    monkeypatch.setattr(sys, "argv", original_argv)

    def fake_run_action_subprocess(action_name: str, args: argparse.Namespace) -> Path:
        received.update(
            action=action_name,
            profile=args.profile,
            argv=list(sys.argv),
        )
        if fail:
            raise RuntimeError("profiling failed")
        return Path("profile.md")

    monkeypatch.setattr(
        run_benchmark, "_run_action_subprocess", fake_run_action_subprocess
    )
    forwarded = ["--action", "move_joints", "--profile", "full"]

    if fail:
        with pytest.raises(SystemExit, match="profiling failed"):
            cli.main(["benchmark", "atomic-skill-profile", *forwarded])
    else:
        cli.main(["benchmark", "atomic-skill-profile", *forwarded])

    assert received == {
        "action": "move_joints",
        "profile": "full",
        "argv": ["embodichain benchmark atomic-skill-profile", *forwarded],
    }
    assert sys.argv is original_argv


def test_atomic_skill_benchmark_name_is_rejected(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The former command is removed rather than retained as an alias."""
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["benchmark", "atomic-action", "--smoke"])

    assert exc_info.value.code == 2
    assert "invalid choice: 'atomic-action'" in capsys.readouterr().err


@pytest.mark.parametrize(
    "arguments", [["--help"], ["robotics-kinematic-solver", "--solvers", "pytorch"]]
)
def test_benchmark_dispatch_loads_extension_only_for_motion_generation(
    monkeypatch, arguments
):
    """Other benchmark commands remain usable without importing the extension."""
    import builtins
    from embodichain.cli import benchmark

    original_import = builtins.__import__

    def reject_extension(name, *args, **kwargs):
        if name == "embodichain.extensions.benchmarks" or name.startswith(
            "embodichain.extensions.benchmarks."
        ):
            raise AssertionError("An unrelated benchmark command loaded the extension")
        return original_import(name, *args, **kwargs)

    received = []
    monkeypatch.setattr(
        benchmark,
        "_run_robotics_kinematic_solver_cli",
        lambda args: received.extend(args.solvers),
    )
    monkeypatch.setattr(builtins, "__import__", reject_extension)
    benchmark.main(arguments)
    assert received == ([] if arguments == ["--help"] else ["pytorch"])


def test_kinematic_solver_help_is_lightweight_and_exposes_ssik(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Discovering benchmark flags must not initialize numerical backends."""
    import builtins

    original_import = builtins.__import__

    def reject_numeric_import(name: str, *args: object, **kwargs: object):
        if name == "torch" or name.startswith(
            "scripts.benchmark.robotics.kinematic_solver"
        ):
            raise AssertionError("Kinematic benchmark help imported a numeric backend")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", reject_numeric_import)
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["benchmark", "robotics-kinematic-solver", "--help"])
    assert exit_info.value.code == 0
    output = capsys.readouterr().out
    assert "ssik" in output and "differentiable" in output
    for flag in (
        "--ssik-smoke",
        "--ssik-models",
        "--ssik-reference",
        "--ssik-reference-artifacts",
        "--ssik-devices",
        "--ssik-quality-only",
        "--ssik-timing-only",
        "--ssik-artifact-dir",
        "--ssik-geometry-mode",
        "--ssik-axis-alignment-tolerance",
        "--ssik-srs-search",
        "--ssik-cuda-rr",
        "--ssik-rr-search",
        "--ssik-robot-e2e",
    ):
        assert flag in output
    assert "arx5" in output and "flexiv_rizon4s" in output


def test_kinematic_solver_model_and_reference_defaults_are_unspecified() -> None:
    """Unspecified algorithms inherit each selected preset without importing solvers."""
    from embodichain.cli.benchmark import _add_kinematic_solver_arguments

    parser = argparse.ArgumentParser()
    _add_kinematic_solver_arguments(parser)
    args = parser.parse_args(["--solvers", "ssik"])

    assert args.ssik_models is None
    assert args.ssik_reference_artifacts is None
    assert args.ssik_skip_reference is True
    assert args.ssik_geometry_mode is None
    assert args.ssik_axis_alignment_tolerance == 1e-5
    assert args.ssik_srs_search is None
    assert args.ssik_cuda_rr is False
    assert args.ssik_rr_search is None
    assert args.ssik_robot_e2e is False


@pytest.mark.parametrize("mode", ["quality", "timing"])
def test_kinematic_solver_dispatch_forwards_ssik_workload_options(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mode: str
) -> None:
    """The public CLI delivers typed scoped options to the unified runner."""
    received: dict[str, object] = {}
    runner = ModuleType("scripts.benchmark.robotics.kinematic_solver.run_benchmark")
    options_module = ModuleType(
        "scripts.benchmark.robotics.kinematic_solver.ssik_benchmark"
    )

    def run_benchmarks(**kwargs: object) -> None:
        received.update(kwargs)
        received["argv"] = list(sys.argv)

    runner.run_all_benchmarks = run_benchmarks
    options_module.SSIKBenchmarkOptions = lambda **kwargs: SimpleNamespace(**kwargs)
    monkeypatch.setitem(sys.modules, runner.__name__, runner)
    monkeypatch.setitem(sys.modules, options_module.__name__, options_module)
    original_argv = ["caller", "--unrelated-option"]
    monkeypatch.setattr(sys, "argv", original_argv)
    artifact_dir = tmp_path / "SSIK benchmark"
    reference_artifacts = (
        f"arx5={tmp_path / 'ARX5 reference'}",
        f"flexiv_rizon4s={tmp_path / 'Flexiv reference'}",
    )
    selected = ["ssik", "ur", "fep", "differentiable", "franka"]
    forwarded = [
        "-s",
        *selected,
        "--ssik-smoke",
        "--ssik-skip-reference",
        "--ssik-models",
        "aloha_left",
        "marvin_bare_right",
        "arx5",
        "flexiv_rizon4s",
        "--ssik-reference-artifacts",
        *reference_artifacts,
        "--ssik-devices",
        "cpu",
        "--ssik-batch-sizes",
        "1",
        "1000",
        "--ssik-baseline-variants",
        "original",
        "--ssik-scenarios",
        "wide",
        "boundary",
        "--ssik-timing-scopes",
        "resident",
        "sustained",
        "--ssik-cpu-threads",
        "2",
        "--ssik-geometry-mode",
        "near_parallel",
        "--ssik-axis-alignment-tolerance",
        "9e-6",
        "--ssik-srs-search",
        "seed_local",
        "--ssik-cuda-rr",
        "--ssik-rr-search",
        "seed_local",
        *(["--ssik-robot-e2e"] if mode == "timing" else []),
        "--ssik-artifact-dir",
        str(artifact_dir),
        f"--ssik-{mode}-only",
        "--ssik-skip-baseline" if mode == "quality" else "--ssik-skip-warp",
    ]

    cli.main(["benchmark", "robotics-kinematic-solver", *forwarded])

    assert received["selected_solvers"] == selected
    assert vars(received["ssik_options"]) == {
        "smoke": True,
        "models": ("aloha_left", "marvin_bare_right", "arx5", "flexiv_rizon4s"),
        "reference_artifacts": reference_artifacts,
        "devices": ("cpu",),
        "skip_reference": True,
        "skip_baseline": mode == "quality",
        "skip_warp": mode == "timing",
        "quality_only": mode == "quality",
        "timing_only": mode == "timing",
        "batch_sizes": (1, 1000),
        "baseline_variants": ("original",),
        "scenarios": ("wide", "boundary"),
        "timing_scopes": ("resident", "sustained"),
        "cpu_threads": 2,
        "artifact_dir": artifact_dir,
        "geometry_mode": "near_parallel",
        "axis_alignment_tolerance": 9e-6,
        "srs_search": "seed_local",
        "cuda_rr": True,
        "rr_search": "seed_local",
        "robot_e2e": mode == "timing",
    }
    assert received["argv"] == [
        "embodichain benchmark robotics-kinematic-solver",
        *forwarded,
    ]
    assert sys.argv is original_argv


@pytest.mark.parametrize(
    "flag,skip_reference",
    [(None, True), ("--ssik-reference", False), ("--ssik-skip-reference", True)],
)
def test_kinematic_reference_is_explicit_correctness_alignment(
    flag: str | None, skip_reference: bool
) -> None:
    from embodichain.cli.benchmark import _add_kinematic_solver_arguments

    parser = argparse.ArgumentParser()
    _add_kinematic_solver_arguments(parser)
    selected = [] if flag is None else [flag]
    args = parser.parse_args(["--ssik-geometry-mode", "rr", *selected])
    assert args.ssik_skip_reference is skip_reference
    assert args.ssik_geometry_mode == "rr"
