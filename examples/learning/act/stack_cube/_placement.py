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

"""Measured-grasp placement expert and ACT rollout adapter."""

from __future__ import annotations
from collections import deque
from pathlib import Path
from typing import Any
import math
import torch
from scipy.spatial.transform import Rotation
from ._metrics import stack_cube_metrics
from ._policy import CAMS, Transform, new_policy, sha

CUBE_EDGE = 0.0468


class PhysicalTrace:
    """Use the same task predicate as the final ACT evaluation at every control."""

    def __init__(self, env: Any, observation: dict, stable_controls: int) -> None:
        self.env = env
        self.obs = observation
        self.rows: list[torch.Tensor] = []
        cfg = env.unwrapped
        self.objects = [cfg.sim.get_rigid_object(uid) for uid in ("blue", "red")]
        assert all(o is not None for o in self.objects)
        self.hands = cfg.robot.get_joint_ids("hand")
        self.stable_controls = stable_controls
        self.streak = torch.zeros(cfg.num_envs, dtype=torch.long, device=cfg.device)
        self.start_red_z = self.objects[1].get_local_pose()[:, 2].clone()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.env, name)

    def step(self, action):
        transition = self.env.step(action)
        self.obs = transition[0]
        target = self.env.unwrapped
        m = stack_cube_metrics(
            torch.stack([obj.get_local_pose()[:, :3] for obj in self.objects], dim=1),
            target.robot.get_qpos()[:, self.hands],
            torch.stack(
                [o.body_data.lin_vel.norm(dim=-1) for o in self.objects], dim=1
            ),
            torch.stack(
                [o.body_data.ang_vel.norm(dim=-1) for o in self.objects], dim=1
            ),
        )
        self.streak = torch.where(m["stable_frame"], self.streak + 1, 0)
        self.rows.append(
            torch.cat(
                (
                    m["positions"].flatten(1),
                    self.obs["robot"]["eef_state"],
                    m["xy_errors"],
                    m["height_errors"],
                    m["released"][:, None],
                    m["stable_frame"][:, None],
                    (self.streak >= self.stable_controls)[:, None],
                ),
                dim=1,
            )
        )
        return transition


def rotvec(matrices: torch.Tensor) -> torch.Tensor:
    """Return arena-frame rotation vectors through the native controller convention."""
    value = Rotation.from_matrix(matrices.detach().cpu().numpy()).as_rotvec()
    return torch.as_tensor(value, device=matrices.device, dtype=matrices.dtype)


def clamp_norm(value: torch.Tensor, limit: float) -> torch.Tensor:
    return value * (limit / value.norm(dim=-1, keepdim=True).clamp_min(limit))


class Policy:
    """Reuse the frozen RGB/proprioceptive ACT input and action convention."""

    def __init__(self, protocol: dict) -> None:
        norm = Path(protocol["norm"])
        weights = Path(protocol["checkpoint"])
        assert sha(norm) == protocol["norm_sha256"]
        assert sha(weights) == protocol["checkpoint_sha256"]
        self.policy = new_policy()
        self.policy.load_state_dict(
            torch.load(weights, map_location="cpu", weights_only=True)
        )
        self.policy.eval()
        self.transform = Transform(norm)
        self.period = protocol["query_period"]
        self.chunk = None

    def action(self, obs: dict, tick: int, *, origin: int = 0) -> torch.Tensor:
        offset = (tick - origin) % self.period
        if offset == 0:
            images = [rgb_array(obs, cam) for cam in CAMS]
            state = obs["robot"]["eef_state"]
            torch.set_float32_matmul_precision("high")
            batch = self.transform.inputs(
                images, state, state.new_full((len(state),), tick)
            )
            self.chunk = (
                self.policy.predict_action_chunk(batch) * self.transform.std["actions"]
                + self.transform.mean["actions"]
            )
            torch.set_float32_matmul_precision("highest")
            assert torch.isfinite(self.chunk).all()
        return self.chunk[:, offset].contiguous()


def rgb_array(obs: dict, camera: str) -> torch.Tensor:
    rgb = obs["sensor"][camera]["color"][..., :3]
    if rgb.is_floating_point():
        rgb = (rgb * 255 if rgb.max() <= 1 else rgb).clamp(0, 255)
    return rgb.to(torch.uint8)


class Placement:
    """Continue a measured grasp with bounded lift, alignment, descent and release requests."""

    def __init__(self, trace: PhysicalTrace, protocol: dict) -> None:
        self.trace = trace
        self.env = trace.env.unwrapped
        self.arm = self.env.action_manager.get_term("arm")
        desc = self.arm.descriptor.metadata
        assert self.arm.descriptor.contract == "eef_pose.relative_substep_dls@1"
        self.pos_scale = desc["translation_scale"]
        self.rot_scale = desc["rotation_scale"]
        n = self.env.num_envs
        device = self.env.device
        self.stage = torch.zeros(n, dtype=torch.int64, device=device)
        self.switched_at = self.stage.clone()
        self.released_at = self.stage.clone()
        self.near_target = self.stage.clone()
        self.hold_rotation = torch.eye(3, device=device).repeat(n, 1, 1)
        self.rotation_goal = self.hold_rotation.clone()
        self.anchor_xy = torch.zeros(n, 2, device=device)
        self.target_z = torch.zeros(n, device=device)
        self.history = deque(maxlen=protocol["grasp_consecutive_controls"])
        self.initial_red_z = trace.start_red_z
        self.qual_window = protocol["grasp_consecutive_controls"]

    def poses(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        blue, red = self.trace.objects
        return (
            blue.get_local_pose(to_matrix=True),
            red.get_local_pose(to_matrix=True),
            self.arm._compute_pose(self.env.robot.get_qpos()),
        )

    def grasp(self, observation: dict) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        blue, red, tcp = self.poses()
        relative = torch.linalg.solve(tcp, red)
        fingers = observation["robot"]["eef_state"][:, -2:].abs()
        passed = (
            (red[:, 2, 3] > self.initial_red_z + 0.038)
            & (relative[:, :3, 3].norm(dim=-1) < 0.055)
            & ((fingers > 0.012) & (fingers < 0.034)).all(-1)
        )
        self.history.append((passed.clone(), relative[:, :3, 3].clone()))
        if len(self.history) < self.qual_window:
            return torch.zeros_like(passed), (blue, red, tcp)
        flags, positions = map(torch.stack, zip(*self.history))
        invariant = (positions - positions[-1:]).norm(dim=-1).amax(dim=0) < 0.0035
        return flags.all(0) & invariant, (blue, red, tcp)

    def start(
        self,
        mask: torch.Tensor,
        tick: int,
        poses: tuple[torch.Tensor, ...],
    ) -> None:
        """Fix the approach orientation and record the real handoff control index."""
        if not mask.any():
            return
        blue, red, _ = poses
        assert (self.stage[mask] == 0).all()
        byaw = torch.atan2(blue[:, 1, 0], blue[:, 0, 0])
        ryaw = torch.atan2(red[:, 1, 0], red[:, 0, 0])
        quadrant = math.pi / 2
        yaw = byaw + ((ryaw - byaw) / quadrant).round() * quadrant
        rotation = torch.zeros_like(self.rotation_goal)
        cs, sn = yaw.cos(), yaw.sin()
        rotation[:, 0, 0], rotation[:, 0, 1] = cs, -sn
        rotation[:, 1, 0], rotation[:, 1, 1] = sn, cs
        rotation[:, 2, 2] = 1
        self.rotation_goal[mask] = rotation[mask]
        self.hold_rotation[mask] = red[mask, :3, :3]
        self.anchor_xy[mask] = red[mask, :2, 3]
        minimum = blue[:, 2, 3] + CUBE_EDGE + 0.075
        self.target_z[mask] = torch.maximum(red[mask, 2, 3], minimum[mask])
        self.stage[mask] = 1
        self.switched_at[mask] = tick

    def action(
        self, action: torch.Tensor, tick: int, poses: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        blue, red, tcp = poses
        grip = self.trace.obs["robot"]["eef_state"][:, -2:].abs()
        output = action.clone()
        holding = (self.stage > 0) & (self.stage < 4)
        separated = ((tcp[:, :3, 3] - red[:, :3, 3]).norm(dim=-1) > 0.073) | (
            grip.amax(-1) > 0.036
        )
        self.stage[holding & separated] = 5
        self.stage[(self.stage == 1) & (red[:, 2, 3] >= self.target_z - 0.005)] = 2
        planar = (red[:, :2, 3] - blue[:, :2, 3]).norm(dim=-1)
        angular = rotvec(self.rotation_goal @ red[:, :3, :3].mT).norm(dim=-1)
        self.stage[(self.stage == 2) & (planar < 0.009) & (angular < 0.14)] = 3

        goal_z = blue[:, 2, 3] + CUBE_EDGE + 0.002
        ready = (
            (self.stage == 3)
            & (planar < 0.009)
            & ((red[:, 2, 3] - goal_z).abs() < 0.0035)
            & (angular < 0.14)
        )
        self.near_target = torch.where(ready, self.near_target + 1, 0)
        releasing = self.near_target >= 3
        self.released_at[releasing] = tick
        self.stage[releasing] = 4

        target = red.clone()
        lifting = self.stage == 1
        align_descend = (self.stage == 2) | (self.stage == 3)
        target[lifting, :2, 3] = self.anchor_xy[lifting]
        target[lifting, :3, :3] = self.hold_rotation[lifting]
        target[lifting | (self.stage == 2), 2, 3] = self.target_z[
            lifting | (self.stage == 2)
        ]
        target[align_descend, :2, 3] = blue[align_descend, :2, 3]
        target[align_descend, :3, :3] = self.rotation_goal[align_descend]
        target[self.stage == 3, 2, 3] = goal_z[self.stage == 3]

        # The current measured TCP-to-cube transform follows the actual grasp.
        # Convert the desired object pose to a TCP pose before applying native
        # arena-relative scaling. No simulator pose is overwritten.
        desired_tcp = target @ torch.linalg.solve(red, tcp)
        position = clamp_norm(desired_tcp[:, :3, 3] - tcp[:, :3, 3], 0.008)
        rotation = clamp_norm(rotvec(desired_tcp[:, :3, :3] @ tcp[:, :3, :3].mT), 0.075)
        active = self.stage > 0
        output[active] = 0
        moving = active & (self.stage < 4)
        output[moving, :3] = position[moving] / self.pos_scale
        output[moving, 3:6] = rotation[moving] / self.rot_scale
        output[moving, 6] = -1
        output[self.stage >= 4, 6] = 1
        retreat = (
            (self.stage == 4)
            & (tick >= self.released_at + 10)
            & (tick < self.released_at + 30)
        )
        output[retreat, 2] = 0.004 / self.pos_scale
        assert torch.isfinite(output).all()
        return output.contiguous()


def reset_trace(env: Any, group: list[dict], spec: dict) -> PhysicalTrace:
    env.unwrapped.event_manager.get_functor_cfg("requests").func.set_requests(group)
    obs, _ = env.reset(seed=group[0]["seed"], options={"save_data": False})
    return PhysicalTrace(env, obs, spec["stable_controls"])
