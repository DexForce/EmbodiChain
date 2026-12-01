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

"""Qualify full task-program demonstrations through the final control."""

from __future__ import annotations
from pathlib import Path
from typing import Any
from dataclasses import replace
import json
import torch
from embodichain.lab.gym.envs.demo import DemoEpisodeResult, execute_demo_episode
from embodichain.lab.gym.envs.types import ControllerAction
from embodichain.utils.math import matrix_from_quat
from ._metrics import stack_cube_metrics
from ._policy import load as read

INSTRUCTION = "Stack the red cube on top of the blue cube."


class PhysicalEpisode:
    """Advance and measure both objects after every native control."""

    def __init__(self, env: Any) -> None:
        self.env = env
        target = env.unwrapped
        self.objects = [target.sim.get_rigid_object(uid) for uid in ("blue", "red")]
        if any(obj is None for obj in self.objects):
            raise ValueError("Missing a two-cube scene object")
        self.hands = target.robot.get_joint_ids("hand")
        self.stability: list[torch.Tensor] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self.env, name)

    def step(self, action: Any) -> Any:
        transition = self.env.step(action)
        target = self.env.unwrapped
        metrics = stack_cube_metrics(
            torch.stack([obj.get_local_pose()[:, :3] for obj in self.objects], dim=1),
            target.robot.get_qpos()[:, self.hands],
            torch.stack(
                [obj.body_data.lin_vel.norm(dim=-1) for obj in self.objects], dim=1
            ),
            torch.stack(
                [obj.body_data.ang_vel.norm(dim=-1) for obj in self.objects], dim=1
            ),
        )
        self.stability.append(metrics["stable_frame"])
        return transition


def wrist_pose_error(env: Any, wrist: dict) -> float:
    expected = torch.eye(4, device=env.device)
    expected[:3, :3] = matrix_from_quat(
        torch.tensor(wrist["quat"], dtype=torch.float32, device=env.device)[None]
    )[0]
    expected[:3, 3] = torch.tensor(wrist["pos"], device=env.device)
    actual = env.sim.get_sensor("wrist").get_local_pose(to_matrix=True)
    torch.testing.assert_close(actual, expected.expand_as(actual), atol=2e-5, rtol=0)
    return float((actual - expected).abs().max())


def run_expert(
    env: Any,
    *,
    episode_index: int,
    attempt_id: int,
    should_stop: Any,
    progress: Any = None,
) -> DemoEpisodeResult:
    """Record the grasp/place segment and require a stable stack through step 300."""
    target = env.unwrapped
    spec = target.cfg.extensions["stack_ods"]
    width = target.num_envs
    if not hasattr(target, "_stack_ods_requests"):
        target._stack_ods_requests = read(Path(spec["manifest"]))["requests"]
        target._stack_ods_cursor = spec["offset"]
        assert len(target.cfg.rigid_object) == 2
    start = target._stack_ods_cursor
    group = target._stack_ods_requests[start : start + width]
    if len(group) != width:
        raise RuntimeError("The frozen training scene pool is exhausted")
    target._stack_ods_cursor += width
    target.event_manager.get_functor_cfg("requests").func.set_requests(group)
    env.reset(seed=group[0]["seed"], options={"save_data": False})
    pose_error = wrist_pose_error(target, spec["wrist"])
    measured = PhysicalEpisode(env)
    previous = getattr(target, "_demo_no_auto_reset", False)
    target._demo_no_auto_reset = True
    try:
        result = execute_demo_episode(
            measured,
            episode_index=episode_index,
            attempt_id=attempt_id,
            instruction=INSTRUCTION,
            should_stop=should_stop,
            progress=None,
        )
        program_steps = len(measured.stability)
        if result.completed:
            # The SDK closes supervision at the end of the expert segment.
            # Hold its final robot pose to test the same full horizon as policy evaluation.
            hold = ControllerAction(target.robot.get_qpos().clone())
            while len(measured.stability) < spec["controls"] and not should_stop():
                measured.step(hold)
        accepted = (
            result.completed
            and len(measured.stability) == spec["controls"]
            and not should_stop()
        )
        stable = (
            torch.stack(measured.stability[-spec["stable_controls"] :]).all(dim=0)
            if accepted
            else torch.zeros(width, dtype=torch.bool, device=target.device)
        )
        flags = tuple(stable.tolist())
        with Path(spec["attempts"]).open("a") as out:
            out.write(
                json.dumps(
                    {
                        "offset": start,
                        "request_ids": [row["request_id"] for row in group],
                        "seeds": [row["seed"] for row in group],
                        "program_steps": program_steps,
                        "program_completed": result.completed,
                        "program_reason": result.terminal_reason,
                        "physical_steps": len(measured.stability),
                        "lengths": result.lengths,
                        "stable": flags,
                        "accepted": all(flags),
                        "wrist_pose_error": pose_error,
                    }
                )
                + "\n"
            )
        reasons = tuple(
            "success" if flag else "physical_admission_failed" for flag in flags
        )
        return replace(
            result,
            completed=all(flags),
            completed_by_env=flags,
            success=flags,
            terminal_reason=(
                "success"
                if all(flags)
                else ("interrupted" if should_stop() else "physical_admission_failed")
            ),
            terminal_reasons=reasons,
        )
    finally:
        target._demo_no_auto_reset = previous
