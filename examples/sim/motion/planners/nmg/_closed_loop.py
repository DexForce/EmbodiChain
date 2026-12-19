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

"""Measured simulation feedback through EmbodiChain's built-in online runtime."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from embodichain.utils.math import matrix_from_quat, quat_from_matrix

if TYPE_CHECKING:
    from embodichain.lab.sim import SimulationManager
    from embodichain.lab.sim.objects import Robot
    from embodichain.lab.sim.motion.planners import PlanState
    from examples.sim.motion.planners.nmg._visuals import TrajectoryMarkers

MAX_STEPS_PER_TARGET = 120
FINAL_HOLD_SECONDS = 0.5
_PERTURBATION_WAYPOINT = 1
_PERTURB_AFTER_STEPS = 4
_PERTURBATION_RAD = -0.55


@torch.no_grad()
def play_closed_loop(
    sim: SimulationManager,
    robot: Robot,
    bundle_path: Path,
    format: str,
    target_states: list[PlanState],
    modalities: list[str],
    joint_ids: Sequence[int],
    control_dt: float,
    markers: TrajectoryMarkers | None,
) -> dict[str, object]:
    """Step the exported policy online against live simulator measurements."""
    from embodichain.planning._nmg_onnx import (
        OnnxModelBundle,
        OnnxMotionRuntime,
        OnnxTaskConfig,
    )

    bundle = OnnxModelBundle.load(bundle_path)
    scene_names = tuple(robot.joint_names[index] for index in joint_ids)
    solver = robot.get_solver("arm")
    if scene_names != bundle.joint_names or solver.end_link_name != bundle.tcp_link:
        raise ValueError(
            "Online demo requires bundle joint order and TCP link to match this arm."
        )
    device = robot.device

    def offset_pose(values):
        value = torch.tensor(values, device=device, dtype=torch.float32)
        matrix = torch.eye(4, device=device)
        matrix[:3, :3] = matrix_from_quat(value[3:])
        matrix[:3, 3] = value[:3]
        return matrix

    reference_from_world = torch.linalg.inv(
        robot.get_link_pose(bundle.policy_reference_link, to_matrix=True)
        @ offset_pose(bundle.policy_reference_offset)
    )
    runtime_from_policy = torch.linalg.inv(
        torch.as_tensor(solver.get_tcp(), device=device, dtype=torch.float32)
    ) @ offset_pose(bundle.tcp_offset)
    if "position" in modalities and bool(
        (runtime_from_policy[:3, 3].abs() > 1e-8).any()
    ):
        raise ValueError(
            "Position-only targets cannot determine a translated model TCP without orientation."
        )

    def observe():
        q = robot.get_qpos(name="arm").clone()
        world_pose = robot.compute_fk(qpos=q, name="arm", to_matrix=True)
        pose = reference_from_world @ world_pose @ runtime_from_policy
        return q, pose[:, :3, 3], quat_from_matrix(pose[:, :3, :3]), world_pose

    count = len(target_states)
    xyz = torch.zeros(1, count, 3, device=device)
    quat = torch.tensor([0.0, 0.0, 0.0, 1.0], device=device).repeat(1, count, 1)
    joints = torch.zeros(1, count, bundle.num_joints, device=device)
    mask = torch.zeros(1, count, 3, dtype=torch.bool, device=device)
    for slot, (target, kind) in enumerate(zip(target_states, modalities, strict=True)):
        if kind == "joint":
            joints[:, slot] = target.qpos.to(device, torch.float32)
            mask[:, slot, 2] = True
        else:
            pose = (
                reference_from_world
                @ target.xpos.to(device, torch.float32)
                @ runtime_from_policy
            )
            xyz[:, slot] = pose[:, :3, 3]
            quat[:, slot] = quat_from_matrix(pose[:, :3, :3])
            mask[:, slot, 0] = kind in ("position", "pose")
            mask[:, slot, 1] = kind in ("orientation", "pose")

    physics_dt = sim.sim_config.physics_dt
    substeps = round(control_dt / physics_dt)
    started = sim.simulation_time
    lower, upper = robot.get_qpos_limits(name="arm").unbind(-1)
    arrivals, disturbance = [], None
    feedback_steps, injected_after_step = 0, 0
    with OnnxMotionRuntime.from_bundle(
        bundle,
        format=format,
        device=device,
        task_config=OnnxTaskConfig(
            goal_capacity=max(12, count), steps_per_goal=MAX_STEPS_PER_TARGET
        ),
    ) as runtime:
        q, tcp_pos, tcp_quat, world_pose = observe()
        runtime.reset(
            q,
            tcp_pos,
            tcp_quat,
            xyz,
            quat,
            joints,
            mask,
            torch.tensor([count], device=device),
        )
        command = runtime.step(q, tcp_pos, tcp_quat)
        for _ in range(MAX_STEPS_PER_TARGET * count):
            if not bool(command.alive[0]):
                break
            slot = int(runtime.active_goal_index[0])
            if markers is not None:
                markers.show_targets(slot, active=slot)
            robot.set_qpos(command.joint_target, joint_ids=joint_ids)
            sim.update(physics_dt, substeps)
            feedback_steps += 1
            q, tcp_pos, tcp_quat, world_pose = observe()
            if (
                disturbance is None
                and slot == _PERTURBATION_WAYPOINT
                and feedback_steps >= _PERTURB_AFTER_STEPS
            ):
                before_tip = world_pose[0, :3, 3].clone()
                displaced = q.clone()
                displaced[:, 0] += _PERTURBATION_RAD
                displaced.clamp_(lower, upper)
                zeros = torch.zeros_like(displaced)
                robot.set_state(
                    joint_ids=joint_ids,
                    qpos=displaced,
                    qvel=zeros,
                    target_qpos=displaced,
                    target_qvel=zeros,
                )
                after_q, tcp_pos, tcp_quat, world_pose = observe()
                disturbance = {
                    "waypoint": slot,
                    "time_s": sim.simulation_time - started,
                    "joint": scene_names[0],
                    "joint_delta_rad": float(displaced[0, 0] - q[0, 0]),
                    "tcp_displacement_m": float(
                        (world_pose[0, :3, 3] - before_tip).norm()
                    ),
                    "recovered": False,
                }
                q = after_q
                injected_after_step = feedback_steps
                if markers is not None:
                    markers.show_perturbation(before_tip, world_pose[0, :3, 3])
            command = runtime.step(q, tcp_pos, tcp_quat)
            if markers is not None:
                markers.record_tcp(world_pose[0, :3, 3])
            if bool(command.reached[0]):
                reached = int(command.goal_index_before[0])
                arrivals.append(
                    {
                        "waypoint": reached,
                        "modality": modalities[reached],
                        "feedback_steps": feedback_steps,
                        "time_s": sim.simulation_time - started,
                    }
                )
                if disturbance is not None and reached == disturbance["waypoint"]:
                    disturbance.update(
                        recovered=True,
                        recovery_steps=feedback_steps - injected_after_step,
                    )
                if markers is not None:
                    markers.show_targets(reached + 1)
        completed = int(runtime.reached_count[0]) == count
        if completed:
            robot.set_qpos(command.joint_target, joint_ids=joint_ids)
            sim.update(step=round(FINAL_HOLD_SECONDS / physics_dt))

    return {
        "simulation_playback": "completed" if completed else "failed",
        "playback_duration_s": sim.simulation_time - started,
        "feedback_steps": feedback_steps,
        "feedback_arrivals": arrivals,
        "perturbation": disturbance,
    }
