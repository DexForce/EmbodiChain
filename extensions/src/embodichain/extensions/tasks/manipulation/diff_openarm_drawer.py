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

"""Differentiable OpenArm joint-position control of the lower Sektion drawer."""

# Task equations adapted from Isaac Lab v3.0.0 (BSD-3-Clause); robot and cabinet
# geometry adapted from OpenArm (Apache-2.0) and IsaacGymEnvs (BSD-3-Clause).
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import gymnasium as gym
import numpy as np
import torch

from embodichain.lab.gym.envs.differentiable_env import DifferentiableEnv
from embodichain.lab.gym.utils.registration import register_env
from embodichain.lab.sim.cfg import (
    NewtonCollisionPropertiesCfg,
    NewtonRigidBodyMaterialCfg,
    RigidBodyPhysicsCfg,
    RobotCfg,
)
from embodichain.lab.sim.objects import Robot

if TYPE_CHECKING:
    from dexsim.engine.newton_physics import FunctionalSolverState

__all__ = ["DiffOpenArmDrawerEnv"]

_TASK_CONFIG_DIR = (
    Path(__file__).resolve().parent.parent
    / "configs"
    / "tasks"
    / "manipulation"
    / "diff_openarm_drawer"
)
_OPENARM_URDF = _TASK_CONFIG_DIR / "openarm.urdf"
_SEKTION_URDF = _TASK_CONFIG_DIR / "sektion_cabinet.urdf"


def _quat_xyzw_to_mat(q: torch.Tensor) -> torch.Tensor:
    """Convert `(..., 4)` XYZW quaternions into `(..., 3, 3)` rotation matrices."""
    qn = q / torch.linalg.vector_norm(q, dim=-1, keepdim=True).clamp_min(1.0e-8)
    x, y, z, w = qn.unbind(dim=-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return torch.stack(
        (
            torch.stack(
                (1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)), dim=-1
            ),
            torch.stack(
                (2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)), dim=-1
            ),
            torch.stack(
                (2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)), dim=-1
            ),
        ),
        dim=-2,
    )


def _soft_gate(
    value: torch.Tensor,
    threshold: float,
    ideal: float,
) -> torch.Tensor:
    """Smooth sigmoid counterpart of an Isaac Lab threshold gate."""
    width = (ideal - threshold) / 4.0
    return torch.sigmoid((value - threshold) / width)


@register_env("DiffOpenArmDrawer-v1", supports_rl=True, supports_handwritten_demo=False)
class DiffOpenArmDrawerEnv(DifferentiableEnv):
    """Open the lower Sektion cabinet drawer with a 7-DOF OpenArm + parallel gripper.

    Ported from the Isaac Lab v3 OpenArm drawer formulation onto the managed
    :class:`DifferentiableEnv` contract so ``embodichain train-rl`` runs paired
    CG-SHAC, eager SHAC, AHAC, and PPO on the exact same scene.
    """

    _supports_replay = True

    _ARM_JOINT_NAMES: tuple[str, ...] = (
        "openarm_joint1",
        "openarm_joint2",
        "openarm_joint3",
        "openarm_joint4",
        "openarm_joint5",
        "openarm_joint6",
        "openarm_joint7",
        "openarm_finger_joint1",
        "openarm_finger_joint2",
    )
    _CABINET_JOINT_NAMES: tuple[str, ...] = (
        "drawer_bottom_joint",
        "drawer_top_joint",
        "door_left_joint",
        "door_right_joint",
    )
    _HOME_VALUES: tuple[float, ...] = (
        1.57,
        0.0,
        -1.57,
        1.57,
        0.0,
        0.0,
        0.0,
        0.044,
        0.044,
    )
    _RESET_SOFT_SCALE: float = 0.5
    _TCP_OFFSET_Z: float = 0.1931 - 0.003
    _HANDLE_ORIGIN_XZ: tuple[float, float] = (0.222, 0.005)
    _FINGER_HEIGHT: float = 0.075
    _FINGER_Y: float = 0.005
    _OPENING: float = 0.044
    _APERTURE: float = 0.088

    def _setup_scene(self, **kwargs: Any) -> None:
        if self.cfg.sim_cfg.ground_plane_attrs is None:
            self.cfg.sim_cfg.ground_plane_attrs = RigidBodyPhysicsCfg(
                collision_props=NewtonCollisionPropertiesCfg(
                    condim=3,
                    contype=2,
                    conaffinity=1,
                ),
                material_props=NewtonRigidBodyMaterialCfg(
                    static_friction=1.0,
                    dynamic_friction=1.0,
                    solref=(0.005, 1.0),
                ),
            )
        super()._setup_scene(**kwargs)

    def _declare_robot(self, **kwargs: Any) -> Robot:
        if not self._managed or self.cfg.differentiation.mode != "dynamics":
            raise ValueError(
                "DiffOpenArmDrawer-v1 requires managed dynamics differentiation."
            )
        robot_cfg = self.cfg.robot
        assert isinstance(robot_cfg, RobotCfg)
        if (
            robot_cfg.source is not None
            or robot_cfg.urdf_cfg is not None
            or robot_cfg.fpath
        ):
            raise ValueError("DiffOpenArmDrawer-v1 owns its OpenArm URDF.")
        robot_cfg.fpath = str(_OPENARM_URDF)
        return super()._declare_robot(**kwargs)

    def _setup_interactive_objects(self) -> None:
        if len(self.cfg.articulation) != 1 or self.cfg.articulation[0].uid != "sektion":
            raise ValueError(
                "DiffOpenArmDrawer-v1 requires a single 'sektion' cabinet articulation."
            )
        cabinet = self.cfg.articulation[0]
        if cabinet.fpath:
            raise ValueError("DiffOpenArmDrawer-v1 owns its Sektion cabinet URDF.")
        cabinet.fpath = str(_SEKTION_URDF)
        super()._setup_interactive_objects()

    def _setup_robot(self, **kwargs: Any) -> Robot:
        del kwargs
        self.active_joint_ids = list(range(self.robot.dof))
        self.single_action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(8,), dtype=np.float32
        )
        self.single_observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(31,), dtype=np.float32
        )
        return self.robot

    @staticmethod
    def _resolve_mj_id(mj_model: Any, obj_type: int, count: int, name: str) -> int:
        import mujoco

        exact = int(mujoco.mj_name2id(mj_model, obj_type, name))
        if exact >= 0:
            return exact
        matches = [
            idx
            for idx in range(count)
            if (full := mujoco.mj_id2name(mj_model, obj_type, idx) or "") == name
            or full.endswith(f"_{name}")
            or full.endswith(f"/{name}")
            or f"/{name}_" in full
        ]
        if len(matches) != 1:
            names = [mujoco.mj_id2name(mj_model, obj_type, i) for i in range(count)]
            raise KeyError(
                f"Expected unique match for {name!r}, found {matches} in {names}"
            )
        return matches[0]

    def _init_sim_state(self, **kwargs: Any) -> None:
        super()._init_sim_state(**kwargs)
        import mujoco

        service = self._executor.service
        assert service is not None
        adjoint = service.adjoint
        inner = adjoint._inner
        mj_model = adjoint._model
        self._nq = int(mj_model.nq)
        self._nv = int(mj_model.nv)
        self._nu = int(mj_model.nu)
        self._bodies_per_world = int(inner.model.body_count) // self.num_envs
        body_to_nw = inner.mjc_body_to_newton.numpy()[0]

        all_joint_names = self._ARM_JOINT_NAMES + self._CABINET_JOINT_NAMES
        jids = {
            nm: self._resolve_mj_id(
                mj_model, mujoco.mjtObj.mjOBJ_JOINT, int(mj_model.njnt), nm
            )
            for nm in all_joint_names
        }
        arm_qadrs = [
            int(mj_model.jnt_qposadr[jids[nm]]) for nm in self._ARM_JOINT_NAMES
        ]
        arm_dadrs = [int(mj_model.jnt_dofadr[jids[nm]]) for nm in self._ARM_JOINT_NAMES]
        self._arm_qadr = torch.tensor(arm_qadrs, dtype=torch.long, device=self.device)
        self._arm_dadr = torch.tensor(arm_dadrs, dtype=torch.long, device=self.device)
        self._drawer_qadr = int(mj_model.jnt_qposadr[jids["drawer_bottom_joint"]])
        self._drawer_dadr = int(mj_model.jnt_dofadr[jids["drawer_bottom_joint"]])

        self._home = torch.tensor(
            self._HOME_VALUES, dtype=torch.float32, device=self.device
        )
        arm_ranges = torch.as_tensor(
            np.asarray(
                [mj_model.jnt_range[jids[nm]] for nm in self._ARM_JOINT_NAMES],
                dtype=np.float32,
            ),
            device=self.device,
        )
        lo, hi = arm_ranges.unbind(dim=-1)
        mid = 0.5 * (lo + hi)
        span = self._RESET_SOFT_SCALE * (hi - lo)
        self._reset_lo = mid - span
        self._reset_hi = mid + span

        # Resolve declared actuator slots for each position-driven joint.
        declared = self.cfg.differentiation.actuator_names
        model_act_names = service.param_spec.actuator_names
        jid_to_pos_slot: dict[int, int] = {}
        for slot_idx, act_name in enumerate(declared):
            a = model_act_names.index(act_name)
            if float(mj_model.actuator_biasprm[a, 1]) >= 0.0:
                continue
            jid = int(mj_model.actuator_trnid[a, 0])
            jid_to_pos_slot[jid] = slot_idx
        self._arm_pos_slots = tuple(
            jid_to_pos_slot[jids[nm]] for nm in self._ARM_JOINT_NAMES
        )

        # Resolve local Newton body indices for hand, fingers, and lower drawer.
        def _local_body(name: str) -> int:
            mj_bid = self._resolve_mj_id(
                mj_model, mujoco.mjtObj.mjOBJ_BODY, int(mj_model.nbody), name
            )
            return int(body_to_nw[mj_bid]) % self._bodies_per_world

        self._hand_body = _local_body("openarm_link7")
        self._left_body = _local_body("openarm_left_finger")
        self._right_body = _local_body("openarm_right_finger")
        self._drawer_body = _local_body("drawer_bottom")

        with torch.no_grad():
            preview_rng = torch.Generator(device=self.device).manual_seed(0)
            custom_phys = self._initial_physical_state(
                self._all_env_ids, preview_rng, self._executor.initial
            )
            if custom_phys is not None:
                self._state = custom_phys
            self._task_state = self._initial_task_state(self._all_env_ids, preview_rng)
            self._obs = self._observe(self._state, self._task_state)

    def _initial_physical_state(
        self,
        ids: torch.Tensor,
        rng: torch.Generator | None,
        base: FunctionalSolverState,
    ) -> FunctionalSolverState | None:
        if not hasattr(self, "_arm_qadr"):
            return None
        del ids, base
        delta = torch.empty(
            (self.num_envs, 9), dtype=torch.float32, device=self.device
        ).uniform_(-0.1, 0.1, generator=rng)
        q_arm = (self._home + delta).clamp(min=self._reset_lo, max=self._reset_hi)
        st = torch.zeros(
            (self.num_envs, self._nq + self._nv),
            dtype=torch.float32,
            device=self.device,
        )
        st[:, self._arm_qadr] = q_arm
        return self._functional_state_from_mujoco(st)

    def _initial_task_state(
        self, ids: torch.Tensor, rng: torch.Generator | None
    ) -> dict[str, torch.Tensor]:
        del rng
        return {
            "prev_action": torch.zeros(
                (int(ids.numel()), 8), dtype=torch.float32, device=self.device
            )
        }

    def _map_action(
        self, state: FunctionalSolverState, action: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        del state
        arm_cmd = self._home[:7] + action[:, :7]
        fingers = 0.5 * self._OPENING * (1.0 + action[:, 7:8].clamp(-1.0, 1.0))
        arm9 = torch.cat((arm_cmd, fingers, fingers), dim=-1)

        zeros = torch.zeros((self.num_envs,), dtype=action.dtype, device=action.device)
        slot_map = {slot: arm9[:, idx] for idx, slot in enumerate(self._arm_pos_slots)}
        cols = [slot_map.get(s, zeros) for s in range(self._nu)]
        return {"target": torch.stack(cols, dim=-1)}

    def _body_pos_rot(
        self, state: FunctionalSolverState, local_body: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bq = state.physical["body_q"].view(self.num_envs, self._bodies_per_world, 7)[
            :, local_body
        ]
        return bq[:, :3], _quat_xyzw_to_mat(bq[:, 3:7])

    def _handle_offset(
        self,
        hand_p: torch.Tensor,
        hand_r: torch.Tensor,
        drawer_p: torch.Tensor,
        drawer_r: torch.Tensor,
    ) -> torch.Tensor:
        tcp = hand_p + self._TCP_OFFSET_Z * hand_r[:, :, 2]
        handle = (
            drawer_p
            + self._HANDLE_ORIGIN_XZ[0] * drawer_r[:, :, 0]
            + self._HANDLE_ORIGIN_XZ[1] * drawer_r[:, :, 2]
        )
        return handle - tcp

    def _observe(
        self, state: FunctionalSolverState, task: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        if not hasattr(self, "_arm_qadr"):
            return torch.zeros(
                (self.num_envs, 31), dtype=torch.float32, device=self.device
            )
        mj = state.history["mujoco_state"]
        qpos = mj[:, : self._nq]
        qvel = mj[:, self._nq :]
        hand_p, hand_r = self._body_pos_rot(state, self._hand_body)
        drawer_p, drawer_r = self._body_pos_rot(state, self._drawer_body)
        offset = self._handle_offset(hand_p, hand_r, drawer_p, drawer_r)
        return torch.cat(
            (
                qpos[:, self._arm_qadr] - self._home,
                qvel[:, self._arm_dadr],
                qpos[:, self._drawer_qadr : self._drawer_qadr + 1],
                qvel[:, self._drawer_dadr : self._drawer_dadr + 1],
                offset,
                task["prev_action"],
            ),
            dim=-1,
        )

    def _evaluate_transition(
        self,
        previous: FunctionalSolverState,
        action: torch.Tensor,
        successor: FunctionalSolverState,
        task: dict[str, torch.Tensor],
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        dict[str, torch.Tensor],
        dict[str, Any],
    ]:
        del previous
        mj = successor.history["mujoco_state"]
        qpos = mj[:, : self._nq]
        qvel = mj[:, self._nq :]
        drawer = qpos[:, self._drawer_qadr]
        q_arm = qpos[:, self._arm_qadr]
        v_arm = qvel[:, self._arm_dadr]

        hand_p, hand_r = self._body_pos_rot(successor, self._hand_body)
        left_p, left_r = self._body_pos_rot(successor, self._left_body)
        right_p, right_r = self._body_pos_rot(successor, self._right_body)
        drawer_p, drawer_r = self._body_pos_rot(successor, self._drawer_body)

        offset = self._handle_offset(hand_p, hand_r, drawer_p, drawer_r)
        distance2 = offset.square().sum(dim=-1)
        distance = torch.sqrt(distance2 + 1.0e-12)
        reach = (1.0 + _soft_gate(distance, 0.2, 0.0)) / (1.0 + distance2).square()

        # Align hand Z with drawer Y and hand X with -drawer Z (Isaac Lab handle frame).
        z_align = (hand_r[:, :, 2] * drawer_r[:, :, 1]).sum(dim=-1)
        a_align = -(hand_r[:, :, 0] * drawer_r[:, :, 2]).sum(dim=-1)
        orient = 0.5 * (z_align * z_align.abs() + a_align * a_align.abs())

        handle_z = drawer_p[:, 2] + self._HANDLE_ORIGIN_XZ[1]
        left_z = (
            left_p[:, 2]
            + self._FINGER_HEIGHT * left_r[:, 2, 2]
            - self._FINGER_Y * left_r[:, 2, 1]
        )
        right_z = (
            right_p[:, 2]
            + self._FINGER_HEIGHT * right_r[:, 2, 2]
            + self._FINGER_Y * right_r[:, 2, 1]
        )
        half = 0.5 * self._APERTURE
        around = _soft_gate(handle_z - right_z, 0.0, half) * _soft_gate(
            left_z - handle_z, 0.0, half
        )
        approach = around * (
            0.08 - (left_z - handle_z).abs() - (right_z - handle_z).abs()
        )
        grasp = _soft_gate(distance, 0.03, 0.0) * (
            self._APERTURE - q_arm[:, 7] - q_arm[:, 8]
        )
        stages = 0.5 * _soft_gate(drawer, 0.01, 0.4) + around * (
            _soft_gate(drawer, 0.2, 0.4) + _soft_gate(drawer, 0.3, 0.4)
        )
        score = (
            2.0 * reach
            + 0.5 * orient
            + 5.0 * approach
            + 0.125 * around
            + 0.5 * grasp
            + 7.5 * (1.0 + around) * drawer
            + stages
        )
        cost = 0.01 * (action - task["prev_action"]).square().sum(
            dim=-1
        ) + 0.0001 * v_arm.square().sum(dim=-1)
        reward = (score - cost) / 60.0

        terminated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        truncated = torch.zeros_like(terminated)
        next_task = {"prev_action": action}
        info: dict[str, Any] = {
            "opening": drawer.detach(),
            "success": (drawer > 0.3).detach(),
        }
        return reward, terminated, truncated, next_task, info
