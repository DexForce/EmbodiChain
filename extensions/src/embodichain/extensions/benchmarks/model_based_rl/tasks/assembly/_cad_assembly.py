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

"""Managed CAD assembly with arm servo targets and free workpiece dynamics."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from math import pi
from pathlib import Path
from typing import TYPE_CHECKING, Any

import gymnasium as gym
import numpy as np
import torch

from embodichain.lab.gym.envs.differentiable_env import DifferentiableEnv
from embodichain.lab.sim.cfg import RobotCfg
from embodichain.lab.sim.objects import Robot
from embodichain.utils.math import matrix_from_quat

from ._automate import automate_pose_test, removal_reward, stroke
from ._cad_contact import GearContact, carrier_rotation

if TYPE_CHECKING:
    from dexsim.engine.newton_physics import FunctionalSolverState

__all__ = ["CADAssemblyEnv"]

_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "assembly"
_Memory = dict[str, torch.Tensor]


def _interpolate(data: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Interpolate 1 mm Cartesian servo knots on [-3, 79] mm."""
    t = (z * 1000 + 3).clamp(0, 82)
    k = t.long().clamp(max=81)
    return torch.lerp(
        data[k], data[k + 1], (t - k).view(len(t), *([1] * (data.ndim - 1)))
    )


def _yaw(pose: torch.Tensor) -> torch.Tensor:
    w, x, y, z = pose[:, 3:].unbind(1)
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _wrap(angle: torch.Tensor) -> torch.Tensor:
    return torch.atan2(angle.sin(), angle.cos())


def _grip_force(
    pose: torch.Tensor, position: torch.Tensor, normal_force: torch.Tensor
) -> torch.Tensor:
    """Sum each side's normal force over the last interval's contact manifold."""
    with torch.no_grad():
        local = (position - pose[:, None, :3]) @ carrier_rotation(pose)
        mask = (local.abs().amax(-1) < 0.017) & (local[..., 0].abs() < 0.009)
        side = local[..., 1]
        masks = torch.stack((mask & (side > 0.006), mask & (side < -0.006)), 2)
    return torch.where(masks, normal_force[..., None], 0.0).sort(1).values.sum(1)


def _gear_reward(
    axial: torch.Tensor,
    lateral: torch.Tensor,
    tilt: torch.Tensor,
    angle: torch.Tensor,
    force: torch.Tensor,
    progress: torch.Tensor,
    seated: torch.Tensor,
) -> torch.Tensor:
    err = axial + lateral + 0.012 * tilt + 0.01 * angle
    objective = (
        2 * torch.exp(-60 * err)
        + 3 * torch.exp(-350 * err)
        + 5 * torch.exp(-1500 * err)
    )
    # A two-pad product avoids the host scalar read in ProdBackward during capture.
    normalized = force / (force + 1)
    support = normalized[:, 0] * normalized[:, 1]
    return 1.5 * torch.exp(-1150 * lateral - 24 * tilt) + support * (
        1 + objective + progress.clamp(-1, 1) + 2 * seated.float()
    )


class CADAssemblyEnv(DifferentiableEnv):
    """Pregrasped carrier controlled through two independent finger joints.

    The five policy outputs specify lateral position, signed axial feed, yaw
    and finger closure. Only contact moves the free carrier. Each 10 ms servo
    command spans ten distinct CAD evaluations at the current physical pose.
    """

    _task: str
    _interval_control = True
    _supports_replay = True

    @property
    def _model_dir(self) -> Path:
        arm = "gear" if self._task in ("automate", "disassemble") else self._task
        return _CONFIG / f"diff_{arm}"

    @staticmethod
    def _component_seed(name: str, seed: int) -> int:
        # The benchmark defines held-out streams by the unmodified Torch seed.
        return (
            seed
            if name == "differentiation"
            else DifferentiableEnv._component_seed(name, seed)
        )

    def _declare_robot(self, **kwargs: Any) -> Robot:
        if not self._managed or self.cfg.differentiation.mode != "dynamics":
            raise ValueError("CAD assembly requires managed dynamics differentiation.")
        robot = self.cfg.robot
        if (
            not isinstance(robot, RobotCfg)
            or robot.source is not None
            or robot.urdf_cfg is not None
            or robot.fpath
        ):
            raise ValueError("CAD assembly owns the arm and pad URDF.")
        robot.fpath = str(self._model_dir / "arm.urdf")
        return super()._declare_robot(**kwargs)

    def _setup_robot(self, **kwargs: Any) -> Robot:
        self.active_joint_ids = list(range(self.robot.dof))
        self._removal = self._task == "disassemble"
        self._automate = self._task in ("automate", "disassemble")
        self.single_action_space = gym.spaces.Box(-1.0, 1.0, (5,), dtype=np.float32)
        size = 2 * self.robot.dof + 29 + 2 * int(self._removal)
        self.single_observation_space = gym.spaces.Box(
            -np.inf, np.inf, (size,), dtype=np.float32
        )
        return self.robot

    def _setup_differentiation(self) -> None:
        from ._contact_assets import contact_root

        view = self.dynamics_view
        if (
            self.cfg.sim_steps_per_control != 10
            or self.sim_cfg.physics_dt != 0.001
            or self.sim_cfg.physics_cfg.num_substeps != 1
        ):
            raise ValueError(
                "CAD assembly needs ten 1 ms physics intervals per control."
            )
        self._setup_arm()
        root = contact_root("automate" if self._automate else "gear")
        if self._automate:
            from ._automate_surface import AutoMateContact

            self._parts = AutoMateContact(root, self.num_envs, self.device)
            if not self._removal:
                from ._automate_score import AutoMateScore

                self._score = AutoMateScore(
                    root / "automate_p0.npz", self._parts.names, self._parts.index
                )
                self._fingers = view.body_local_indices(("left_finger", "right_finger"))
        else:
            self._parts = GearContact(root, self.num_envs, self.device)
        parts = self._parts
        self._features = torch.stack(
            (
                parts.travel * 20,
                torch.zeros_like(parts.travel),
                parts.points[..., 0].abs().amax(1) * 40,
                parts.points[..., 1].abs().amax(1) * 40,
            ),
            1,
        )

    def _setup_arm(self) -> None:
        """Bind the arm reference, free carrier and external wrench slot."""
        view = self.dynamics_view
        with np.load(self._model_dir / "reference.npz", allow_pickle=False) as ref:
            joints = tuple(ref["joints"].tolist())
            if joints != tuple(view.controlled_joints):
                raise ValueError(
                    "The assembly controller requires arm joints followed by the two fingers."
                )
            self._knots, self._targets, self._correction = (
                torch.as_tensor(ref[k], device=self.device, dtype=torch.float32)
                for k in ("knots", "targets", "correction")
            )
        self._arm_q = view.joint_qpos_indices(joints)
        self._arm_v = view.joint_dof_indices(joints)
        self._lo, self._hi = view.joint_limits(joints)
        self._q, self._v, _ = view.free_joint_addresses("carrier")
        self._slot = view.body_wrench_slot("carrier")
        self._origins = view.world_origins()
        self._goal = self._origins + self._origins.new_tensor([0.47, 0.0, 0.068])
        options = (self.cfg.extensions or {}).get("cad", {})
        self._evaluation = bool(options.get("evaluation", False))
        self._budget = int(options.get("curriculum_steps", 0))

    @contextmanager
    def evaluation_mode(self) -> Iterator[None]:
        """Evaluate the full insertion stroke regardless of the training schedule."""
        previous = self._evaluation
        try:
            self._evaluation = True
            yield
        finally:
            self._evaluation = previous

    def _training_ticks(self) -> torch.Tensor:
        if self._started and not self._evaluation:
            return self._task_state["training_ticks"]
        return torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

    def _carrier(
        self, state: FunctionalSolverState
    ) -> tuple[torch.Tensor, torch.Tensor]:
        view = self.dynamics_view
        return (
            view.qpos(state)[:, self._q : self._q + 7],
            view.qvel(state)[:, self._v : self._v + 6],
        )

    def _initial_physical_state(
        self,
        ids: torch.Tensor,
        rng: torch.Generator | None,
        base: FunctionalSolverState,
    ) -> FunctionalSolverState:
        # Draw all rows for both selected-row and branchless reset. Row index
        # determines the part and is invariant over the entire run.
        x = self.dynamics_view.empty_mujoco_state()
        r = torch.rand(self.num_envs, 4, device=self.device, generator=rng)
        scale = 1.0
        if self._task == "automate" and self._budget and not self._evaluation:
            scale = (
                0.25 + 1.5 * self._training_ticks() * self.num_envs / self._budget
            ).clamp_max(1.0)
        z = (
            0.0001 * r[:, 0]
            if self._removal
            else (self._parts.travel + 0.001) * scale + 0.0002 * r[:, 0]
        )
        radius = 0.00008 if self._removal else 0.00055 * scale
        xy = (r[:, 1:3] - 0.5) * (
            radius[:, None] if isinstance(radius, torch.Tensor) else radius
        )
        adjust = _interpolate(self._correction, z)[:, :2]
        q = _interpolate(self._knots, z) + (xy[:, :, None] * adjust).sum(1)
        x[:, self._arm_q] = torch.cat((q, q.new_full((self.num_envs, 2), 0.008)), 1)
        x[:, self._q : self._q + 3] = self._goal + torch.cat((xy, z[:, None]), 1)
        x[:, self._q + 3] = 1.0
        # Paired hook below consumes the same draw before any control step.
        self._reset_z = z[ids]
        return self._functional_state_from_mujoco(x)

    def _initial_task_state(
        self, ids: torch.Tensor, rng: torch.Generator | None
    ) -> _Memory:
        z = self._reset_z
        zero = torch.zeros_like(z)
        clock = torch.zeros_like(ids, dtype=torch.int32)
        memory = {
            "command": torch.stack((z, zero), 1),
            "turn": zero,
            "peak": zero,
            "held": clock,
            "clock": clock,
            "previous": z.new_zeros((len(ids), 5)),
        }
        if self._automate:
            memory["ever"] = torch.zeros_like(ids, dtype=torch.bool)
            if self._removal:
                phase = (
                    2
                    * pi
                    * torch.rand(self.num_envs, device=self.device, generator=rng)[ids]
                )
                memory["carry"] = 0.00045 * torch.stack((phase.cos(), phase.sin()), 1)
                memory["carry_steps"] = clock
            else:
                memory["training_ticks"] = self._training_ticks()[ids]
                memory["history"] = z.new_zeros((len(ids), 10, 3))
        else:
            memory["phase_steps"] = clock
        return memory

    def _arm_target(
        self, action: torch.Tensor, command: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._automate:
            z, angle = stroke(command, action, self._parts.travel, self._removal)
        else:
            z = (command[:, 0] - 0.001 * action[:, 2]).clamp(-0.001, 0.077)
            angle = (command[:, 1] + 0.009 * action[:, 3]).clamp(-0.14, 0.14)
        xyz = torch.cat((0.0012 * action[:, :2], -angle[:, None]), 1)
        q = _interpolate(self._targets, z) + (
            xyz[:, :, None] * _interpolate(self._correction, z)
        ).sum(1)
        finger = 0.005 + 0.0015 * action[:, 4:5]
        target = torch.cat((q, finger, finger), 1).clamp(self._lo, self._hi)
        return target, torch.stack((z, angle), 1)

    def _map_interval_action(
        self,
        state: FunctionalSolverState,
        action: torch.Tensor,
        task: _Memory,
        interval: int,
    ) -> tuple[_Memory, _Memory]:
        if interval == 0:
            # Temporary reductions only live inside the current control step.
            target, command = self._arm_target(action.clamp(-1, 1), task["command"])
            task = dict(task, target=target, command=command)
        pose, velocity = self._carrier(state)
        wrench, depth = self._parts.contact(pose, velocity, self._goal)
        task["peak"] = torch.maximum(task["peak"], depth.detach())
        if self._removal:
            cost = torch.tanh(
                torch.nn.functional.softplus((depth - 0.00054) / 0.00009) / 3
            ).square()
            task["violation"] = cost if interval == 0 else task["violation"] + cost
        return {
            "target": task["target"],
            "wrench": self.dynamics_view.body_wrench_tensor(self._slot, wrench),
        }, task

    def _observe(self, state: FunctionalSolverState, task: _Memory) -> torch.Tensor:
        pose, velocity = self._carrier(state)
        view = self.dynamics_view
        z, angle = task["command"].unbind(1)
        command = torch.stack((z * 20, angle / 6, task["turn"] / 6), 1)
        cols = (
            view.qpos(state)[:, self._arm_q],
            pose[:, :3] - self._origins,
            pose[:, 3:],
            view.qvel(state)[:, self._arm_v],
            velocity,
            (pose[:, :3] - self._goal) * 100,
            command,
            task["previous"],
            task["clock"][:, None] / self.max_episode_steps,
            self._features,
        )
        if self._removal:
            cols += (task["carry"] / 0.00045,)
        return torch.cat(cols, 1)

    def _midpoint(self, state: FunctionalSolverState) -> torch.Tensor:
        positions, quat = self.dynamics_view.body_poses(state, self._fingers)
        left, right = positions.unbind(1)
        a, b = matrix_from_quat(quat)[..., 2].unbind(1)
        return 0.5 * (left + right + 0.0445 * (a + b)) - self._goal

    def _evaluate_transition(
        self,
        previous: FunctionalSolverState,
        action: torch.Tensor,
        successor: FunctionalSolverState,
        task: _Memory,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, _Memory, dict[str, Any]]:
        a = action.clamp(-1, 1)
        old, _ = self._carrier(previous)
        pose, _ = self._carrier(successor)
        offset = pose[:, :3] - self._goal
        z = offset[:, 2]
        lateral = offset[:, :2].norm(dim=1)
        tilt = 2 * pose[:, 4:6].norm(dim=1)
        turn = -_wrap(_yaw(pose) - _yaw(old))
        rotation = task["turn"] + turn
        angle = _wrap(rotation).abs()
        axial = (z - self._parts.travel - 0.002).abs() if self._removal else z.abs()
        contacts = self.dynamics_view.contacts(successor)
        force = _grip_force(pose, contacts.pos, contacts.normal_force)
        peak = task["peak"]
        if self._automate:
            peak = torch.maximum(peak, self._parts.peak_depth(pose, self._goal))
        grip = (force > 0.05).all(1)
        aligned = (lateral < 0.00065) & (tilt < 0.045)
        engaged = (z >= self._parts.travel) if self._removal else (axial < 0.0008)
        seated = aligned & engaged & (angle < 0.05)
        valid = seated & grip & (peak < 0.0008)
        held = torch.where(valid, task["held"] + 1, 0)
        clock = task["clock"] + 1
        done = clock >= self.max_episode_steps
        success = done & (held >= 8)
        memory = {
            "command": task["command"],
            "turn": rotation,
            "peak": peak,
            "held": held,
            "clock": clock,
            "previous": a,
        }
        info = {
            "success": success,
            "terminal_task_success": success,
            "near": grip,
            "lifted": aligned,
            "reached": seated,
            "height": (z if self._removal else self._parts.travel - z).detach(),
            "finite": torch.isfinite(self.dynamics_view.mujoco_state(successor)).all(1),
            "peak_um": peak * 1e6,
            "error_mm": lateral.detach() * 1000,
            "turn_rad": rotation.detach(),
            "axial_mm": axial.detach() * 1000,
        }
        if self._automate:
            rot = carrier_rotation(pose)
            with torch.no_grad():
                ref, height, error = automate_pose_test(
                    offset,
                    rot,
                    self._parts.offset,
                    self._parts.travel,
                    removal=self._removal,
                )
                memory["ever"] = task["ever"] | ref
                info.update(
                    isaac_valid=ref,
                    isaac_z_mm=1000 * height,
                    isaac_error_mm=1000 * error,
                    reference_ever=done & memory["ever"],
                    reference_final=done & ref,
                )
            if self._removal:
                reward, bonus, on_target = removal_reward(
                    old,
                    pose,
                    self._goal,
                    self._parts.travel,
                    task["carry"],
                    force,
                    turn,
                    angle,
                    lateral,
                    tilt,
                    axial,
                    held,
                    task["violation"],
                    peak,
                )
                memory["carry"] = task["carry"]
                memory["carry_steps"] = torch.where(
                    on_target, task["carry_steps"] + 1, 0
                )
                info.update(
                    carry_target=task["carry"],
                    carry_bonus=bonus.detach(),
                    carry_success=success & (memory["carry_steps"] >= 8),
                )
            else:
                # At reset, seed all ten history entries with that row's first
                # midpoint. Only the current position carries a gradient.
                with torch.no_grad():
                    history = torch.where(
                        (task["clock"] == 0)[:, None, None],
                        self._midpoint(previous)[:, None, :],
                        task["history"],
                    )
                tip = self._midpoint(successor)
                root = offset + (self._parts.offset - rot @ self._parts.offset)
                sdf = self._score.surface(root, rot)
                imitation = self._score.imitation(history, tip)
                memory["training_ticks"] = task["training_ticks"] + 1
                memory["history"] = torch.cat(
                    (history[:, 1:], tip.detach()[:, None]), 1
                )
                info.update(isaac_sdf=sdf.detach(), isaac_imitation=imitation.detach())
                reward = sdf + imitation + ref.float()
        else:
            # Tooth-period equivalence is a separate diagnostic. Absolute yaw
            # defines success even on the 40-tooth gear.
            pitch = 2 * pi / 40
            phase = rotation - pitch * torch.round(rotation / pitch)
            matched = grip & aligned & engaged & (peak < 0.0008) & (phase.abs() < 0.05)
            memory["phase_steps"] = torch.where(matched, task["phase_steps"] + 1, 0)
            info["gear_phase_success"] = done & (memory["phase_steps"] >= 8)
            reward = _gear_reward(
                axial,
                lateral,
                tilt,
                angle,
                force,
                (old[:, 2] - pose[:, 2]) * 1000,
                seated,
            )
        if self._task != "automate":
            reward = (
                reward
                - 0.035 * (a - task["previous"]).square().sum(1)
                - 0.003 * a.square().sum(1)
            )
        if self._removal:
            reward = reward + bonus
        return reward, torch.zeros_like(done), done, memory, info
