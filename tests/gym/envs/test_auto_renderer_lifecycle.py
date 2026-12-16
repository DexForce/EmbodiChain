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

"""Exercise process renderer lifetime and late Trainer cameras on real DexSim."""

from __future__ import annotations

from collections.abc import Callable
import gc
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

import pytest


def _run_batch_subprocess(
    scenario: str, tasks: tuple[str, ...], work_dir: Path
) -> dict[str, dict[str, object]]:
    report = work_dir / f"{scenario}.json"
    result = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            scenario,
            json.dumps(list(tasks)),
            str(report),
        ],
        cwd=Path(__file__).resolve().parents[3],
        env={**os.environ, "EMBODICHAIN_SIM_EXIT_PROCESS": "0"},
        text=True,
        capture_output=True,
        timeout=180 * max(1, len(tasks)),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert report.is_file(), result.stdout + result.stderr
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["scenario"] == scenario
    assert payload["tasks"] == list(tasks)
    assert all(row["cleanup_passed"] is True for row in payload["results"])
    return {row["task"]: row for row in payload["results"]}


@pytest.fixture(scope="module")
def _lifecycle_reports(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> Callable[[str], dict[str, dict[str, object]]]:
    """Run all selected tasks for each renderer mode in one subprocess."""
    reports: dict[str, dict[str, dict[str, object]]] = {}
    failures: dict[str, str] = {}

    def for_scenario(scenario: str) -> dict[str, dict[str, object]]:
        if scenario not in reports and scenario not in failures:
            try:
                tasks = tuple(
                    dict.fromkeys(
                        item.callspec.params["task"]
                        for item in request.session.items
                        if getattr(item, "obj", None)
                        is test_auto_renderer_process_lifecycle
                        and item.callspec.params["scenario"] == scenario
                    )
                )
                assert tasks, f"No selected lifecycle tasks for {scenario}."
                work_dir = tmp_path_factory.mktemp(f"renderer-{scenario}")
                reports[scenario] = _run_batch_subprocess(scenario, tasks, work_dir)
            except Exception:
                failures[scenario] = traceback.format_exc()
        assert scenario not in failures, failures[scenario]
        return reports[scenario]

    return for_scenario


@pytest.mark.subprocess_sim
@pytest.mark.gpu
@pytest.mark.parametrize(
    "scenario,task",
    [("explicit-no-render", "g1_flat")]
    + [
        ("trainer-recording", task)
        for task in (
            "go1_flat",
            "go2_flat",
            "g1_flat",
            "h1_2_flat",
            "anymal_c_flat",
            "microduck_flat",
        )
    ],
)
def test_auto_renderer_process_lifecycle(
    scenario: str,
    task: str,
    _lifecycle_reports: Callable[[str], dict[str, dict[str, object]]],
) -> None:
    entry = _lifecycle_reports(scenario)[task]
    assert entry["scenario"] == scenario
    assert entry["task"] == task
    assert entry["status"] == "passed", entry.get("error", entry)


def _run_single_scenario(scenario: str, task: str, work_dir: Path) -> dict[str, object]:
    import dexsim
    from dexsim.engine.newton_physics import teardown_newton_physics
    import torch
    from embodichain.lab.gym.envs.managers.cfg import EventCfg
    from embodichain.lab.gym.envs.managers.event_manager import EventManager
    from embodichain.lab.gym.envs.managers.record import record_camera_data
    from embodichain.lab.gym.utils.gym_utils import config_to_cfg, get_manager_modules
    from embodichain.lab.gym.utils.registration import (
        build_env,
        discover_task_packages,
        execute_init_hooks,
    )
    from embodichain.lab.sim import SimulationManager, cfg as sim_cfg
    from embodichain.learning.rl.runtime import _build_gym_environment
    from embodichain.utils.utility import load_config

    errors: list[str] = []
    cleanup_passed = True
    env = runtime = manager = None
    try:
        discover_task_packages()
        execute_init_hooks()
        importlib.import_module(
            f"embodichain.extensions.tasks.locomotion.velocity.{task}"
        )
        sim_cfg.DEFAULT_RENDERER = "auto"
        task_path = Path(
            f"extensions/src/embodichain/extensions/tasks/configs/tasks/locomotion/velocity/{task}/env.newton.yaml"
        )
        raw = load_config(task_path)
        agent = load_config(task_path.parent / "agents/ppo.newton.yaml")
        if scenario == "trainer-recording":
            event = EventCfg(
                func=record_camera_data,
                mode="interval",
                params={
                    "name": "trainer-camera",
                    "resolution": (16, 16),
                    "eye": (2, 2, 2),
                    "target": (0, 0, 0.3),
                    "save_path": str(work_dir / f"videos-{task}"),
                },
            )
            runtime = _build_gym_environment(
                {"trainer": {"gym_config": str(task_path)}},
                simulation_device=torch.device("cuda:0"),
                num_envs=2,
                headless=True,
                renderer=None,
                gpu_id=0,
                trainer_events=(event,),
            )
            env = runtime.env.unwrapped
            assert env.sim.has_native_renderer
            # Trainer initializes the same EventManager after its runtime exists.
            manager = EventManager({"record": event}, env)
            # Include the late recording cameras when budgeting the real PPO
            # batch, rather than only checking one environment can initialize.
            import math

            native_env = env.sim.get_world().get_env()
            nodes_per_env = math.ceil(
                native_env.get_active_scene_node_count() / env.num_envs
            )
            required = nodes_per_env * agent["trainer"]["num_envs"]
            assert required <= native_env.get_scene_node_capacity(), (
                task,
                native_env.get_active_scene_node_count(),
                required,
                native_env.get_scene_node_capacity(),
            )
            assert agent["trainer"]["num_envs"] == 4096
            env.sim.get_sensor("trainer-camera").update()
            assert env.sim.get_sensor("trainer-camera").get_data()["color"].shape[
                -3:-1
            ] == (16, 16)
        else:
            assert scenario == "explicit-no-render"
            config = config_to_cfg(raw, manager_modules=get_manager_modules())
            config.num_envs = 1
            config.sim_cfg.startup_summary = "off"
            config.sim_cfg.render_cfg.renderer = "no-render"
            env = build_env(raw["id"], base_env_cfg=config).unwrapped
            assert not env.sim.has_native_renderer
            assert env.sim.get_world().get_env().get_scene_node_capacity() == 131071
            assert env.sim.sim_config.scene_node_capacity == 262144
            env.reset()
            env.step(torch.zeros(env.action_space.shape, device=env.device))
    except Exception:
        errors.append(traceback.format_exc())
    finally:
        try:
            if manager is not None:
                manager.get_functor_cfg("record").func.finalize()
            if env is not None:
                env.close(exit_process=False)
        except Exception:
            cleanup_passed = False
            errors.append(traceback.format_exc())
        env = runtime = manager = None
        gc.collect()
        try:
            SimulationManager.flush_cleanup_queue()
            teardown_newton_physics()
            assert (
                not SimulationManager._instances
            ), "SimulationManager instances remain."
            assert dexsim.get_world_num() == 0, "Native Worlds remain after cleanup."
        except Exception:
            cleanup_passed = False
            errors.append(traceback.format_exc())
    record: dict[str, object] = {
        "scenario": scenario,
        "task": task,
        "status": "failed" if errors else "passed",
        "cleanup_passed": cleanup_passed,
    }
    if errors:
        record["error"] = "\n".join(errors)
    return record


def _run_batch(scenario: str, tasks: list[str], report: Path) -> int:
    results = []
    for task in tasks:
        row = _run_single_scenario(scenario, task, report.parent)
        results.append(row)
        if row["cleanup_passed"] is not True:
            break
    report.write_text(
        json.dumps({"scenario": scenario, "tasks": tasks, "results": results}),
        encoding="utf-8",
    )
    return (
        0
        if len(results) == len(tasks)
        and all(row["cleanup_passed"] is True for row in results)
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(
        _run_batch(sys.argv[1], json.loads(sys.argv[2]), Path(sys.argv[3]))
    )
