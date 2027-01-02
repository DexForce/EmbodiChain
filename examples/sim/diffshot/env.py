# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers.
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

"""Stage-1 vectorized DexUni basketball environment for Unitree G1."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import torch

from embodichain.lab.visualization import VisualizationCfg
from embodichain.utils.math import matrix_from_quat

from .scene import (
    DiffShotSceneCfg,
    DiffShotSceneHandles,
    G1_HAND_LINK_NAMES,
    build_diffshot_scene,
    make_g1_posture_qpos,
)
from .scoring import (
    ShotScoreTracker,
    sample_shooting_spots,
    solve_ballistic_velocity,
    solve_bank_shot_velocity,
    solve_pass_velocity,
)

__all__ = ["DiffShotBasketballEnv", "DiffShotStepTelemetry"]


@dataclass
class DiffShotStepTelemetry:
    """Batched GPU telemetry returned by one step of :class:`DiffShotBasketballEnv`."""

    ball_pos: torch.Tensor
    ball_lin_vel: torch.Tensor
    robot_root_pose: torch.Tensor | None
    hoop_rel_robot: torch.Tensor | None
    hand_ball_contact: torch.Tensor
    foot_ground_contact: torch.Tensor
    ball_rim_contact: torch.Tensor
    ball_backboard_contact: torch.Tensor
    scoring: dict[str, torch.Tensor]


class DiffShotBasketballEnv:
    """Vectorized DexUni basketball environment supporting multi-spot & catch-and-shoot.

    Designed as the Stage-1 physics foundation that Stages 2 & 3 can directly
    wrap for HOI motion tracking and target-conditioned RL training.
    """

    def __init__(
        self,
        cfg: DiffShotSceneCfg | None = None,
        *,
        visualization: VisualizationCfg | None = None,
    ) -> None:
        self.cfg = cfg or DiffShotSceneCfg()
        self.handles: DiffShotSceneHandles = build_diffshot_scene(
            self.cfg, visualization=visualization
        )
        self.sim = self.handles.sim
        try:
            self.device = torch.device(self.sim.device)
            self.num_envs = self.cfg.num_envs
            self.hoop = self.cfg.hoop
            self.score_tracker = ShotScoreTracker(
                self.num_envs, self.hoop, device=self.device
            )
            self._rim_center = torch.tensor(
                self.hoop.rim_center, dtype=torch.float32, device=self.device
            )
            self._hold_qpos: torch.Tensor | None = None
            if self.handles.robot is not None:
                self._hold_qpos = self.handles.default_qpos.unsqueeze(0).repeat(
                    self.num_envs, 1
                )
                self._posture_cache: dict[str, torch.Tensor] = {
                    name: torch.tensor(
                        make_g1_posture_qpos(self.handles.joint_names, name),  # type: ignore[arg-type]
                        dtype=torch.float32,
                        device=self.device,
                    )
                    for name in ("standing", "ready_shoot", "catch")
                }
            else:
                self._posture_cache = {}
            self.step_count = 0
        except Exception:
            self.sim.close()
            raise

    def close(self) -> None:
        """Close the underlying simulation manager and release native resources."""
        self.sim.close()

    def __enter__(self) -> DiffShotBasketballEnv:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _resolve_env_ids(
        self, env_ids: Sequence[int] | torch.Tensor | None
    ) -> list[int]:
        if env_ids is None:
            return list(range(self.num_envs))
        if isinstance(env_ids, torch.Tensor):
            return [int(i) for i in env_ids.detach().cpu().tolist()]
        return [int(i) for i in env_ids]

    def _set_robot_pose_and_posture(
        self,
        root_pose: torch.Tensor,
        posture: Literal["standing", "ready_shoot", "catch"],
        env_ids: list[int],
    ) -> None:
        robot = self.handles.robot
        if robot is None:
            return
        qpos = self._posture_cache[posture].unsqueeze(0).repeat(len(env_ids), 1)
        if self._hold_qpos is not None:
            self._hold_qpos[env_ids] = qpos
        robot.set_state(
            env_ids=env_ids,
            root_pose=root_pose.to(device=self.device, dtype=torch.float32),
            qpos=qpos,
            target_qpos=qpos,
            clear_dynamics=True,
        )

    def _set_ball_state(
        self,
        pos: torch.Tensor,
        lin_vel: torch.Tensor | None = None,
        ang_vel: torch.Tensor | None = None,
        env_ids: list[int] | None = None,
    ) -> None:
        ids = self._resolve_env_ids(env_ids)
        n = len(ids)
        pose = torch.zeros((n, 7), dtype=torch.float32, device=self.device)
        pose[:, :3] = pos.to(device=self.device, dtype=torch.float32)
        pose[:, 6] = 1.0  # identity xyzw quaternion
        self.handles.basketball.set_local_pose(pose, env_ids=ids)
        lv = (
            torch.zeros((n, 3), dtype=torch.float32, device=self.device)
            if lin_vel is None
            else lin_vel.to(device=self.device, dtype=torch.float32)
        )
        av = (
            torch.zeros((n, 3), dtype=torch.float32, device=self.device)
            if ang_vel is None
            else ang_vel.to(device=self.device, dtype=torch.float32)
        )
        self.handles.basketball.set_velocity(lin_vel=lv, ang_vel=av, env_ids=ids)

    def reset_multi_spot(
        self,
        env_ids: Sequence[int] | torch.Tensor | None = None,
        *,
        radius_range: tuple[float, float] = (2.2, 4.6),
        angle_range_deg: tuple[float, float] = (-58.0, 58.0),
        deterministic_grid: bool = True,
        posture: Literal["standing", "ready_shoot", "catch"] = "ready_shoot",
        ball_forward_offset: float = 0.34,
        ball_height: float = 1.18,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Place Unitree G1 at arbitrary court spots facing the hoop with ball ready."""
        ids = self._resolve_env_ids(env_ids)
        root_pose, radii, azimuth = sample_shooting_spots(
            len(ids),
            self.hoop,
            radius_range=radius_range,
            angle_range_deg=angle_range_deg,
            deterministic_grid=deterministic_grid,
            generator=generator,
            device=self.device,
        )
        self._set_robot_pose_and_posture(root_pose, posture, ids)

        # Place basketball directly in front of each robot along its forward +X axis.
        rot = matrix_from_quat(root_pose[:, 3:7])
        forward_xy = rot[:, :2, 0]
        ball_pos = torch.zeros((len(ids), 3), dtype=torch.float32, device=self.device)
        ball_pos[:, :2] = root_pose[:, :2] + ball_forward_offset * forward_xy
        ball_pos[:, 2] = float(ball_height)
        self._set_ball_state(ball_pos, env_ids=ids)
        self.score_tracker.reset(ids)
        self.step_count = 0
        return radii, azimuth

    def reset_catch_and_shoot(
        self,
        env_ids: Sequence[int] | torch.Tensor | None = None,
        *,
        radius_range: tuple[float, float] = (2.6, 4.2),
        angle_range_deg: tuple[float, float] = (-35.0, 35.0),
        deterministic_grid: bool = True,
        pass_distance: float = 2.0,
        pass_lateral_offset: float = 0.85,
        pass_height: float = 1.10,
        flight_time: float = 0.65,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Place G1 in catching posture and toss the basketball into its hands."""
        ids = self._resolve_env_ids(env_ids)
        root_pose, radii, azimuth = sample_shooting_spots(
            len(ids),
            self.hoop,
            radius_range=radius_range,
            angle_range_deg=angle_range_deg,
            deterministic_grid=deterministic_grid,
            generator=generator,
            device=self.device,
        )
        self._set_robot_pose_and_posture(root_pose, "catch", ids)

        # Compute catching target directly in front of G1's outstretched hands.
        rot = matrix_from_quat(root_pose[:, 3:7])
        forward = rot[:, :, 0]
        left = rot[:, :, 1]
        catch_target = root_pose[:, :3] + 0.34 * forward
        catch_target[:, 2] = 1.12

        # Passer stands ahead and slightly to the side of the robot.
        passer_pos = (
            root_pose[:, :3] + pass_distance * forward + pass_lateral_offset * left
        )
        passer_pos[:, 2] = float(pass_height)

        pass_vel = solve_pass_velocity(
            passer_pos, catch_target, flight_time=flight_time
        )
        self._set_ball_state(passer_pos, lin_vel=pass_vel, env_ids=ids)
        self.score_tracker.reset(ids)
        self.step_count = 0
        return {
            "radii": radii,
            "azimuth": azimuth,
            "passer_pos": passer_pos,
            "catch_target": catch_target,
            "pass_vel": pass_vel,
        }

    def launch_ballistic_shot(
        self,
        start_pos: torch.Tensor,
        *,
        style: Literal["swish", "bank", "rim_miss"] = "swish",
        entry_angle_deg: float = 52.0,
        effective_restitution: float = 0.72,
        backspin_rad_s: float = 10.0,
        env_ids: Sequence[int] | torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Place the basketball at ``start_pos`` and launch toward the hoop."""
        ids = self._resolve_env_ids(env_ids)
        p0 = start_pos.to(device=self.device, dtype=torch.float32).reshape(len(ids), 3)
        if style == "swish":
            target = self._rim_center.unsqueeze(0).expand(len(ids), 3)
            vel, flight_t = solve_ballistic_velocity(
                p0, target, entry_angle_deg=entry_angle_deg
            )
        elif style == "bank":
            vel, flight_t = solve_bank_shot_velocity(
                p0,
                self.hoop,
                entry_angle_deg=entry_angle_deg,
                effective_restitution=effective_restitution,
            )
        elif style == "rim_miss":
            # Deliberately aim 0.27 m wide of rim center to test miss detection.
            target = self._rim_center.unsqueeze(0).repeat(len(ids), 1)
            target[:, 1] += 0.27
            vel, flight_t = solve_ballistic_velocity(
                p0, target, entry_angle_deg=entry_angle_deg
            )
        else:
            raise ValueError(f"Unsupported shot style: {style!r}")

        # Add natural shooter's backspin orthogonal to the horizontal flight plane.
        horiz = vel[:, :2]
        horiz_norm = torch.linalg.norm(horiz, dim=-1, keepdim=True).clamp(min=1e-5)
        dir_xy = horiz / horiz_norm
        ang_vel = torch.zeros_like(vel)
        ang_vel[:, 0] = dir_xy[:, 1] * float(backspin_rad_s)
        ang_vel[:, 1] = -dir_xy[:, 0] * float(backspin_rad_s)

        self._set_ball_state(p0, lin_vel=vel, ang_vel=ang_vel, env_ids=ids)
        self.score_tracker.reset(ids)
        return vel, flight_t

    def _read_contact_flag(self, key: str) -> torch.Tensor:
        sensor = self.handles.contact_sensors.get(key)
        if sensor is None:
            return torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        sensor.update()
        data = sensor.get_data()
        if "is_valid" in data.keys():
            valid = data["is_valid"].to(device=self.device, dtype=torch.bool)
            return valid.reshape(self.num_envs, -1).any(dim=-1)
        if "impulse" in data.keys():
            imp = data["impulse"].to(device=self.device)
            return imp.reshape(self.num_envs, -1).abs().sum(dim=-1) > 1e-5
        return torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def get_hand_midpoint(self) -> torch.Tensor | None:
        """Return world/arena midpoint between G1's left and right hands ``(N, 3)``."""
        robot = self.handles.robot
        if robot is None:
            return None
        left_pose = robot.get_link_pose(G1_HAND_LINK_NAMES[0])
        right_pose = robot.get_link_pose(G1_HAND_LINK_NAMES[1])
        return 0.5 * (left_pose[:, :3] + right_pose[:, :3])

    def step(
        self,
        joint_targets: torch.Tensor | None = None,
        *,
        render_final_step: bool = False,
        clamp_target_qpos: bool = True,
    ) -> DiffShotStepTelemetry:
        """Advance one 50 Hz DexUni control step and return batched telemetry."""
        robot = self.handles.robot
        if robot is not None:
            targets = self._hold_qpos if joint_targets is None else joint_targets
            if targets is not None:
                robot.set_qpos(
                    targets.to(device=self.device, dtype=torch.float32),
                    target=True,
                    clamp_target_qpos=clamp_target_qpos,
                )

        self.sim.update(step=1, render_final_step=render_final_step)
        self.step_count += 1

        ball_pose = self.handles.basketball.get_local_pose()
        ball_pos = ball_pose[:, :3]
        ball_vel = self.handles.basketball.body_data.lin_vel

        rim_contact = self._read_contact_flag("ball_rim")
        bb_contact = self._read_contact_flag("ball_backboard")
        hand_contact = self._read_contact_flag("hand_ball")
        foot_contact = self._read_contact_flag("foot_ground")

        scoring = self.score_tracker.update(
            ball_pos,
            ball_vel,
            rim_contact=rim_contact,
            backboard_contact=bb_contact,
        )

        robot_root_pose = robot.get_local_pose() if robot is not None else None
        hoop_rel_robot = None
        if robot_root_pose is not None:
            delta = self._rim_center.unsqueeze(0) - robot_root_pose[:, :3]
            rot = matrix_from_quat(robot_root_pose[:, 3:7])
            hoop_rel_robot = torch.bmm(
                rot.transpose(1, 2), delta.unsqueeze(-1)
            ).squeeze(-1)

        return DiffShotStepTelemetry(
            ball_pos=ball_pos,
            ball_lin_vel=ball_vel,
            robot_root_pose=robot_root_pose,
            hoop_rel_robot=hoop_rel_robot,
            hand_ball_contact=hand_contact,
            foot_ground_contact=foot_contact,
            ball_rim_contact=rim_contact,
            ball_backboard_contact=bb_contact,
            scoring=scoring,
        )
