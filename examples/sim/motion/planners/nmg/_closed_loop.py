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

"""Measured simulation feedback through NMG's public online runtime."""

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
    """Apply public runtime commands, acknowledge measurements, and record events.

    This single-arm example maps the supplied bundle's named physical frames.
    The runtime owns goal indices, deadlines, previous actions and acceptance.
    Raw online commands have no trajectory-retiming guarantee.
    """
    from nmg.configuration import TaskConfig
    from nmg.contracts import GoalSequence, KinematicState
    from nmg.deployment import ModelBundle, NeuralMotionGenerator

    bundle = ModelBundle.load(bundle_path)
    control = bundle.control
    scene_names = tuple(robot.joint_names[index] for index in joint_ids)
    solver = robot.get_solver("arm")
    if scene_names != control.joint_names or solver.end_link_name != control.tcp_link:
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
        robot.get_link_pose(control.policy_reference_link, to_matrix=True)
        @ offset_pose(control.policy_reference_offset)
    )
    runtime_from_policy = torch.linalg.inv(
        torch.as_tensor(solver.get_tcp(), device=device, dtype=torch.float32)
    ) @ offset_pose(control.tcp_offset)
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
        return (
            KinematicState(q, pose[:, :3, 3], quat_from_matrix(pose[:, :3, :3])),
            world_pose,
        )

    count = len(target_states)
    xyz = torch.zeros(1, count, 3, device=device)
    quat = torch.zeros(1, count, 4, device=device)
    quat[..., 3] = 1
    joints = torch.zeros(1, count, len(joint_ids), device=device)
    mask = torch.zeros(1, count, 3, dtype=torch.bool, device=device)
    for slot, (target, kind) in enumerate(zip(target_states, modalities, strict=True)):
        if kind == "joint":
            joints[:, slot] = target.qpos
            mask[:, slot, 2] = True
        else:
            pose = reference_from_world @ target.xpos @ runtime_from_policy
            xyz[:, slot], quat[:, slot] = pose[:, :3, 3], quat_from_matrix(
                pose[:, :3, :3]
            )
            mask[:, slot, 0] = kind in ("position", "pose")
            mask[:, slot, 1] = kind in ("orientation", "pose")
    goals = GoalSequence(
        xyz,
        quat,
        joints,
        mask[..., 0],
        mask[..., 1],
        mask[..., 2],
        torch.tensor([count], device=device),
    )
    runtime = NeuralMotionGenerator.from_bundle(
        bundle,
        format=format,
        device=device,
        task_config=TaskConfig(
            goal_capacity=max(12, count), steps_per_goal=MAX_STEPS_PER_TARGET
        ),
    )
    physics_dt = sim.sim_config.physics_dt
    substeps = round(control_dt / physics_dt)
    started = sim.simulation_time
    lower, upper = robot.get_qpos_limits(name="arm").unbind(-1)
    arrivals, disturbance = [], None
    feedback_steps, injected_after_step = 0, 0
    try:
        state, world_pose = observe()
        runtime.start_request(goals, state)
        command = runtime.step(state)
        for _ in range(MAX_STEPS_PER_TARGET * count):
            if not bool(command.task_state.alive[0]):
                break
            slot = int(command.task_state.active_goal_index[0])
            if markers is not None:
                markers.show_targets(slot, active=slot)
            robot.set_qpos(command.joint_target, joint_ids=joint_ids)
            sim.update(physics_dt, substeps)
            feedback_steps += 1
            state, world_pose = observe()
            if (
                disturbance is None
                and slot == _PERTURBATION_WAYPOINT
                and feedback_steps >= _PERTURB_AFTER_STEPS
            ):
                before_tip = world_pose[0, :3, 3].clone()
                displaced = state.joint_position.clone()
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
                after_state, world_pose = observe()
                disturbance = {
                    "waypoint": slot,
                    "time_s": sim.simulation_time - started,
                    "joint": scene_names[0],
                    "joint_delta_rad": float(
                        displaced[0, 0] - state.joint_position[0, 0]
                    ),
                    "tcp_displacement_m": float(
                        (world_pose[0, :3, 3] - before_tip).norm()
                    ),
                    "recovered": False,
                }
                state = after_state
                injected_after_step = feedback_steps
                if markers is not None:
                    markers.show_perturbation(before_tip, world_pose[0, :3, 3])
            command = runtime.step(state, acknowledged_command_id=command.command_id)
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
        completed = int(runtime.task_state.reached_count[0]) == count
        if completed:
            robot.set_qpos(command.joint_target, joint_ids=joint_ids)
            sim.update(step=round(FINAL_HOLD_SECONDS / physics_dt))
    finally:
        runtime.close()
    return {
        "simulation_playback": "completed" if completed else "failed",
        "playback_duration_s": sim.simulation_time - started,
        "feedback_steps": feedback_steps,
        "feedback_arrivals": arrivals,
        "perturbation": disturbance,
    }
