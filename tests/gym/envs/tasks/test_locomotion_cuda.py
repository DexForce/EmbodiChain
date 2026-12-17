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

"""G1/Go2 CUDA inference, partial reset, and PPO checkpoint integration tests."""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Mapping
from pathlib import Path

import gc
import json
import os
import subprocess
import sys
import traceback

import numpy as np
import pytest
import torch

from embodichain.lab.gym.utils.registration import (
    discover_task_packages,
    execute_init_hooks,
)
from embodichain.learning.rl.evaluation import (
    convert_policy_action_for_env,
    infer_policy_action,
)
from embodichain.learning.rl.runtime import build_gym_policy_runtime
from embodichain.learning.rl.utils import (
    dict_to_tensordict,
    flatten_observation_groups,
)
from scripts.benchmark.rl.locomotion_ppo import (
    _load_config,
    _build_trainer,
    _check_backend,
)

ROOT = Path(__file__).resolve().parents[4]
TASK_DIR = (
    ROOT
    / "extensions/src/embodichain/extensions/tasks/configs/tasks/locomotion/velocity"
)


def _subprocess_env() -> dict[str, str]:
    """Make repository benchmark modules available to fresh workers."""
    env = os.environ.copy()
    paths = [str(ROOT)]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    return env


def _finite(value: object) -> bool:
    """Check tensor and array leaves of a nested observation."""
    if isinstance(value, torch.Tensor):
        return bool(torch.isfinite(value).all())
    if isinstance(value, np.ndarray) and np.issubdtype(value.dtype, np.number):
        return bool(np.isfinite(value).all())
    if isinstance(value, Mapping):
        return all(_finite(child) for child in value.values())
    if isinstance(value, (tuple, list)):
        return all(_finite(child) for child in value)
    return True


@pytest.fixture(scope="module")
def _locomotion_smoke_reports(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> Callable[[str], dict[str, dict[str, object]]]:
    """Run all selected robots for each backend in one subprocess."""
    reports: dict[str, dict[str, dict[str, object]]] = {}
    failures: dict[str, str] = {}

    def for_backend(backend: str) -> dict[str, dict[str, object]]:
        if backend not in reports and backend not in failures:
            try:
                robots = tuple(
                    dict.fromkeys(
                        item.callspec.params["robot"]
                        for item in request.session.items
                        if getattr(item, "obj", None)
                        is test_locomotion_cuda_reset_step_and_partial_reset
                        and item.callspec.params["backend"] == backend
                    )
                )
                assert robots, f"No selected robots for backend={backend}."
                report_path = (
                    tmp_path_factory.mktemp(f"loco-smoke-{backend}") / "report.json"
                )
                result = subprocess.run(
                    [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "smoke-batch",
                        backend,
                        json.dumps(list(robots)),
                        str(report_path),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=max(240, 120 * len(robots)),
                    cwd=ROOT,
                    env=_subprocess_env(),
                )
                assert result.returncode == 0, result.stdout + result.stderr
                assert report_path.is_file(), result.stdout + result.stderr
                payload = json.loads(report_path.read_text(encoding="utf-8"))
                assert all(row["cleanup_passed"] is True for row in payload["results"])
                reports[backend] = {row["robot"]: row for row in payload["results"]}
            except Exception:
                failures[backend] = traceback.format_exc()
        assert backend not in failures, failures[backend]
        return reports[backend]

    return for_backend


@pytest.mark.subprocess_sim
@pytest.mark.gpu
@pytest.mark.requires_sim
@pytest.mark.requires_tasks
@pytest.mark.parametrize("robot", ["g1", "go2"])
@pytest.mark.parametrize("backend", ["default", "newton"])
def test_locomotion_cuda_reset_step_and_partial_reset(
    robot: str,
    backend: str,
    _locomotion_smoke_reports: Callable[[str], dict[str, dict[str, object]]],
) -> None:
    """Exercise each robot/backend combination sharing one process per backend."""
    entry = _locomotion_smoke_reports(backend)[robot]
    assert entry["status"] == "passed", entry.get("error", entry)


def _run_locomotion_smoke(robot: str, backend: str) -> None:
    """Check inference and selected-row reset with the official task config."""
    discover_task_packages()
    execute_init_hooks()

    config_dir = TASK_DIR / f"{robot}_flat"
    config = _load_config(config_dir, backend, 8, 24)
    runtime = build_gym_policy_runtime(
        config,
        device=torch.device("cuda:0"),
        num_envs=8,
        headless=True,
        renderer=config["trainer"].get("renderer"),
        gpu_id=0,
        seed=42,
        config_dir=config_dir,
    )
    try:
        env = runtime.env
        raw = env.unwrapped
        newton = _check_backend(env, backend)
        observation, _ = env.reset(seed=42)
        assert _finite(observation)
        runtime.policy.eval()
        with torch.inference_mode():
            for _ in range(12):
                action = infer_policy_action(
                    runtime.policy,
                    observation,
                    device=torch.device("cuda:0"),
                    num_envs=8,
                )
                assert action.shape[0] == 8
                assert _finite(action)
                observation, reward, terminated, truncated, _ = env.step(
                    convert_policy_action_for_env(env, action)
                )
                assert _finite((observation, reward))
                assert reward.shape[0] == 8
                assert terminated.shape[0] == truncated.shape[0] == 8
        before = raw._elapsed_steps.clone()
        state_fields = ("qpos", "qvel", "root_pose", "root_vel")
        before_state = {
            name: getattr(raw.robot.body_data, name).clone() for name in state_fields
        }
        if newton is not None:
            assert newton.cuda_graph_status == "captured"
        observation, _ = env.reset(
            options={"reset_ids": torch.tensor([0, 3], device=raw.device)}
        )
        assert _finite(observation)
        assert bool((raw._elapsed_steps[[0, 3]] == 0).all())
        remaining = [1, 2, 4, 5, 6, 7]
        assert torch.equal(raw._elapsed_steps[remaining], before[remaining])
        for name in state_fields:
            torch.testing.assert_close(
                getattr(raw.robot.body_data, name)[remaining],
                before_state[name][remaining],
                rtol=0,
                atol=0,
            )
    finally:
        runtime.close()


def _run_locomotion_smoke_batch(
    backend: str, robots: list[str], report_path: Path
) -> int:
    import dexsim
    from embodichain.lab.sim import SimulationManager

    results: list[dict[str, object]] = []
    for robot in robots:
        errors: list[str] = []
        cleanup_passed = True
        try:
            _run_locomotion_smoke(robot, backend)
        except Exception:
            errors.append(traceback.format_exc())
        finally:
            gc.collect()
            try:
                SimulationManager.flush_cleanup_queue()
                if backend == "newton":
                    from dexsim.engine.newton_physics import teardown_newton_physics

                    teardown_newton_physics()
                assert not SimulationManager._instances
                assert dexsim.get_world_num() == 0
            except Exception:
                cleanup_passed = False
                errors.append(traceback.format_exc())
        row: dict[str, object] = {
            "robot": robot,
            "backend": backend,
            "status": "failed" if errors else "passed",
            "cleanup_passed": cleanup_passed,
        }
        if errors:
            row["error"] = "\n".join(errors)
        results.append(row)
        if not cleanup_passed:
            break
    report_path.write_text(json.dumps({"results": results}), encoding="utf-8")
    return (
        0
        if len(results) == len(robots)
        and all(row["cleanup_passed"] is True for row in results)
        else 1
    )


@pytest.mark.subprocess_sim
@pytest.mark.gpu
@pytest.mark.requires_sim
@pytest.mark.requires_tasks
@pytest.mark.parametrize("backend", ["default", "newton"])
def test_g1_ppo_checkpoint_resume(tmp_path: Path, backend: str) -> None:
    """Train through the benchmark CLI, then resume in a separate process."""
    output = tmp_path / backend
    commands = [
        [
            sys.executable,
            "-m",
            "scripts.benchmark.rl.locomotion_ppo",
            "--backend",
            backend,
            "--output",
            str(output),
            "--envs",
            "16",
            "--steps",
            "16",
            "--warmup",
            "1",
            "--updates",
            "2",
        ],
        [sys.executable, str(Path(__file__).resolve()), "resume", backend, str(output)],
    ]
    for command in commands:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=240,
            cwd=ROOT,
            env=_subprocess_env(),
        )
        assert result.returncode == 0, result.stdout + result.stderr
    result = json.loads((output / "result.json").read_text())
    assert result["status"] == "passed"
    assert result["summary"]["ppo_sps"] > 0
    assert result["parameter_max_abs_delta"] > 0


def _resume_checkpoint(backend: str, output: Path) -> None:
    discover_task_packages()
    execute_init_hooks()

    device = torch.device("cuda:0")
    config_dir = TASK_DIR / "g1_flat"
    config = _load_config(config_dir, backend, 8, 16)
    config["trainer"]["gym_config"] = str((output / "env.yaml").resolve())
    runtime = build_gym_policy_runtime(
        config,
        device=device,
        num_envs=8,
        headless=True,
        renderer=config["trainer"].get("renderer"),
        gpu_id=0,
        seed=42,
        config_dir=config_dir,
    )
    try:
        _check_backend(runtime.env, backend)
        saved = torch.load(output / "model.pt", map_location="cpu", weights_only=False)
        assert saved["num_updates"] == 3
        assert saved["global_step"] == 16 * 16 * 3
        trainer = _build_trainer(runtime, config, output)
        runtime.policy.load_state_dict(saved["policy"])
        trainer.algorithm.optimizer.load_state_dict(saved["optimizer"])
        for actual, expected in (
            (runtime.policy.state_dict(), saved["policy"]),
            (trainer.algorithm.optimizer.state_dict(), saved["optimizer"]),
        ):
            torch.testing.assert_close(
                actual, expected, rtol=0, atol=0, check_device=False
            )
        optimizer_steps = [
            float(state["step"]) for state in saved["optimizer"]["state"].values()
        ]
        assert optimizer_steps
        runtime.policy.eval()
        observation, _ = runtime.env.reset(seed=42)
        with torch.no_grad():
            for _ in range(8):
                action = infer_policy_action(
                    runtime.policy, observation, device=device, num_envs=8
                )
                assert _finite(action)
                observation, reward, *_ = runtime.env.step(
                    convert_policy_action_for_env(runtime.env, action)
                )
                assert _finite((observation, reward))
        runtime.policy.train()
        current_observation = dict_to_tensordict(observation, device)
        trainer.collector.obs_td = current_observation
        expected_actor_obs = flatten_observation_groups(
            current_observation, runtime.policy.actor_obs_groups
        ).clone()
        expected_critic_obs = flatten_observation_groups(
            current_observation, runtime.policy.critic_obs_groups
        ).clone()
        trainer.global_step = saved["global_step"]
        trainer.num_updates = saved["num_updates"]
        trainer.best_eval_value = saved["best_eval_value"]
        summary = trainer.train(trainer.global_step + 8 * 16)
        torch.testing.assert_close(
            trainer.buffer.buffer["obs"][:, 0], expected_actor_obs, rtol=0, atol=0
        )
        torch.testing.assert_close(
            trainer.buffer.buffer["critic_obs"][:, 0],
            expected_critic_obs,
            rtol=0,
            atol=0,
        )
        losses = [
            value
            for key, value in summary["last_train_metrics"].items()
            if key.startswith("train/")
        ]
        assert losses and all(np.isfinite(value) for value in losses)
        trainer.save_checkpoint(str(output / "resumed.pt"))
        resumed = torch.load(
            output / "resumed.pt", map_location="cpu", weights_only=False
        )
        assert resumed["num_updates"] == 4
        assert resumed["global_step"] == saved["global_step"] + 8 * 16
        assert any(
            not torch.equal(saved["policy"][key], value)
            for key, value in resumed["policy"].items()
        )
        assert all(_finite(value) for value in resumed["policy"].values())
        after_steps = [
            float(state["step"]) for state in resumed["optimizer"]["state"].values()
        ]
        assert all(
            after > before
            for before, after in zip(optimizer_steps, after_steps, strict=True)
        )
    finally:
        runtime.close()


if __name__ == "__main__":
    from embodichain.lab.sim import SimulationManager

    try:
        if sys.argv[1] == "smoke-batch":
            raise SystemExit(
                _run_locomotion_smoke_batch(
                    sys.argv[2], json.loads(sys.argv[3]), Path(sys.argv[4])
                )
            )
        if sys.argv[1] == "resume":
            _resume_checkpoint(sys.argv[2], Path(sys.argv[3]))
        else:
            _run_locomotion_smoke(sys.argv[1], sys.argv[2])
    finally:
        SimulationManager.flush_cleanup_queue()
