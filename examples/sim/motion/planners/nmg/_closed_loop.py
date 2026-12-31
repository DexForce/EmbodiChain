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

"""Follow measured robot state with the official NMG single-step API."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

import torch

from embodichain.utils.math import quat_error_magnitude, quat_from_matrix

if TYPE_CHECKING:
    from embodichain.lab.sim import SimulationManager
    from embodichain.lab.sim.objects import Robot
    from embodichain.lab.sim.motion.planners import NeuralPlanner, PlanState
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
    planner: NeuralPlanner,
    target_states: list[PlanState],
    modalities: list[str],
    joint_ids: Sequence[int],
    constraints: dict[str, float | list[float]],
    markers: TrajectoryMarkers | None,
) -> dict[str, object]:
    """Step the exported policy online against live simulator measurements."""
    from embodichain.extensions.models.policy.nmg import NeuralMotionGenerator

    model = planner.provider
    if not isinstance(model, NeuralMotionGenerator):
        raise TypeError("The feedback example requires the official NMG provider")
    bundle = model.bundle
    scene_names = tuple(robot.joint_names[index] for index in joint_ids)
    if scene_names != bundle.joint_names:
        raise ValueError(
            "Online demo requires the bundle joint order to match this arm."
        )
    device = robot.device
    # PiPER's solver ends at link6, fixed to the model's gripper_base.
    reference_from_world, runtime_from_policy = planner.scene_transforms("arm")
    if "position" in modalities and bool(
        (runtime_from_policy[:3, 3].abs() > 1e-8).any()
    ):
        raise ValueError(
            "Position-only targets cannot determine a translated model TCP without orientation."
        )

    def observe() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        q = robot.get_qpos(name="arm").clone()
        world_pose = robot.compute_fk(qpos=q, name="arm", to_matrix=True)
        pose = reference_from_world @ world_pose @ runtime_from_policy
        return q, pose[:, :3, 3], quat_from_matrix(pose[:, :3, :3]), world_pose

    targets: list[dict[str, torch.Tensor]] = []
    for target, kind in zip(target_states, modalities, strict=True):
        if kind == "joint":
            targets.append(
                {"target_joint_position": target.qpos.to(device, torch.float32)}
            )
            continue
        pose = (
            reference_from_world
            @ target.xpos.to(device, torch.float32)
            @ runtime_from_policy
        )
        goal = {}
        if kind in ("position", "pose"):
            goal["target_position"] = pose[:, :3, 3]
        if kind in ("orientation", "pose"):
            goal["target_quaternion"] = quat_from_matrix(pose[:, :3, :3])
        targets.append(goal)

    physics_dt = sim.sim_config.physics_dt
    started = sim.simulation_time
    lower, upper = robot.get_qpos_limits(name="arm").unbind(-1)
    arrivals, disturbance = [], None
    feedback_steps, injected_after_step = 0, 0
    # The host decides when a measured pose has settled and changes the target.
    # Carry the command history across normal waypoint transitions.
    cfg = model.task_config
    q, tcp_pos, tcp_quat, world_pose = observe()
    state = model.init_state(q)
    last_velocity = robot.get_qvel(name="arm").clone()
    peak_velocity = last_velocity.abs()
    peak_acceleration = torch.zeros_like(last_velocity)

    def advance() -> None:
        nonlocal last_velocity
        sim.update(step=1)
        measured = robot.get_qvel(name="arm")
        torch.maximum(peak_velocity, measured.abs(), out=peak_velocity)
        acceleration = (measured - last_velocity).abs() / physics_dt
        torch.maximum(peak_acceleration, acceleration, out=peak_acceleration)
        last_velocity = measured.clone()

    for _ in range(MAX_STEPS_PER_TARGET * len(targets)):
        slot = len(arrivals)
        goal = targets[slot]
        command, state = model.step(
            observation={
                "joint_position": q,
                "tcp_position": tcp_pos,
                "tcp_quaternion": tcp_quat,
            },
            target={**goal, "stop_required": True},
            state=state,
            velocity_limit=constraints["velocity"],
            acceleration_limit=constraints["acceleration"],
            sample_dt=physics_dt,
        )
        if markers is not None:
            markers.show_targets(slot, active=slot)
        # Run the policy once per control tick, then advance the unchanged
        # physics clock once for each drive target.
        for position, velocity in zip(
            command.joint_position_samples.unbind(1),
            command.joint_velocity_samples.unbind(1),
            strict=True,
        ):
            robot.set_state(
                joint_ids=joint_ids, target_qpos=position, target_qvel=velocity
            )
            advance()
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
                "tcp_displacement_m": float((world_pose[0, :3, 3] - before_tip).norm()),
                "recovered": False,
            }
            q = after_q
            # The injected displacement also reset the drive targets. Restart
            # interpolation there while retaining the policy action history.
            state = replace(state, previous_joint_target=q, joint_velocity=zeros)
            last_velocity = zeros
            injected_after_step = feedback_steps
            if markers is not None:
                markers.show_perturbation(before_tip, world_pose[0, :3, 3])
        if markers is not None:
            markers.record_tcp(world_pose[0, :3, 3])
        settled = state.joint_velocity.abs().amax() <= cfg.stop_velocity_tolerance_rad_s
        if "target_joint_position" in goal:
            settled &= (
                q - goal["target_joint_position"]
            ).abs().amax() <= cfg.joint_tolerance_rad
        if "target_position" in goal:
            settled &= (
                tcp_pos - goal["target_position"]
            ).norm() <= cfg.position_tolerance_m
        if "target_quaternion" in goal:
            settled &= (
                quat_error_magnitude(tcp_quat, goal["target_quaternion"])[0]
                <= cfg.orientation_tolerance_rad
            )
        if not bool(settled):
            continue
        arrivals.append(
            {
                "waypoint": slot,
                "modality": modalities[slot],
                "feedback_steps": feedback_steps,
                "time_s": sim.simulation_time - started,
            }
        )
        if disturbance is not None and slot == disturbance["waypoint"]:
            disturbance.update(
                recovered=True, recovery_steps=feedback_steps - injected_after_step
            )
        if markers is not None:
            markers.show_targets(slot + 1)
        if len(arrivals) == len(targets):
            break

    completed = len(arrivals) == len(targets)
    if completed:
        robot.set_state(
            joint_ids=joint_ids,
            target_qpos=q,
            target_qvel=torch.zeros_like(q),
        )
        for _ in range(round(FINAL_HOLD_SECONDS / physics_dt)):
            advance()

    return {
        "simulation_playback": "completed" if completed else "failed",
        "playback_duration_s": sim.simulation_time - started,
        "feedback_steps": feedback_steps,
        "measured_peak_velocity_rad_s": peak_velocity[0].tolist(),
        "measured_peak_acceleration_rad_s2": peak_acceleration[0].tolist(),
        "feedback_arrivals": arrivals,
        "perturbation": disturbance,
    }
