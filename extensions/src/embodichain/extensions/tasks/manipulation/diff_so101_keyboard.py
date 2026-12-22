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

"""Type a short string on a keyboard with the SO-101 arm, following the Isaac Lab task."""

# Task equations adapted from Isaac Lab v3.0.0 (BSD-3-Clause); arm parameters
# from the SO-101 system identification data (Apache-2.0).
from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, Any
import xml.etree.ElementTree as ET

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F

from embodichain.lab.gym.envs.differentiable_env import DifferentiableEnv
from embodichain.lab.gym.utils.registration import register_env
from embodichain.lab.sim.cfg import (
    NewtonCollisionPropertiesCfg,
    NewtonRigidBodyMaterialCfg,
    RigidBodyPhysicsCfg,
)

if TYPE_CHECKING:
    from dexsim.engine.newton_physics import FunctionalSolverState
    from embodichain.lab.sim.objects import Robot

__all__ = ["DiffSo101KeyboardEnv"]

_TASK_CONFIG_DIR = (
    Path(__file__).resolve().parent.parent
    / "configs"
    / "tasks"
    / "manipulation"
    / "diff_so101_keyboard"
)
_ARM_URDF = _TASK_CONFIG_DIR / "so101.urdf"
_KEYBOARDS = _TASK_CONFIG_DIR / "keyboards.npz"


def _quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Multiply WXYZ quaternions."""
    u, v = a[..., 1:], b[..., 1:]
    w, t = a[..., :1], b[..., :1]
    return torch.cat(
        (
            w * t - (u * v).sum(-1, keepdim=True),
            w * v + t * u + torch.linalg.cross(u, v),
        ),
        -1,
    )


def _quat_conj(a: torch.Tensor) -> torch.Tensor:
    return torch.cat((a[..., :1], -a[..., 1:]), -1)


def _rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate vectors by WXYZ quaternions of the same leading shape."""
    cross = torch.linalg.cross(q[..., 1:], v)
    return v + 2 * (q[..., :1] * cross + torch.linalg.cross(q[..., 1:], cross))


def _quat_from_rotvec(rotvec: torch.Tensor) -> torch.Tensor:
    angle = torch.sqrt((rotvec * rotvec).sum(-1, keepdim=True) + 1e-12)
    half = 0.5 * angle
    scale = torch.where(angle > 1e-4, half.sin() / angle, 0.5 - angle * angle / 48.0)
    return torch.cat((half.cos(), rotvec * scale), -1)


def _rotvec_from_quat(q: torch.Tensor) -> torch.Tensor:
    q = torch.where(q[..., :1] < 0, -q, q)
    xyz = q[..., 1:]
    sin_half = torch.sqrt((xyz * xyz).sum(-1, keepdim=True) + 1e-12)
    half = torch.atan2(sin_half, q[..., :1].clamp(-1.0, 1.0))
    scale = torch.where(sin_half > 1e-4, 2.0 * half / sin_half, 2.0)
    return xyz * scale


def _quat_from_rpy(rpy: tuple[float, float, float]) -> list[float]:
    """WXYZ quaternion of a URDF roll-pitch-yaw origin."""
    (sr, cr), (sp, cp), (sy, cy) = ((math.sin(a / 2), math.cos(a / 2)) for a in rpy)
    return [
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ]


def _soft_gate(
    value: torch.Tensor, threshold: float | torch.Tensor, ideal: float | torch.Tensor
) -> torch.Tensor:
    """Sigmoid counterpart of a threshold test, about 0.98 at ``ideal``."""
    return torch.sigmoid((value - threshold) * 4.0 / (ideal - threshold))


def _numbers(text: str) -> tuple[float, ...]:
    return tuple(float(x) for x in text.split())


@register_env("DiffSo101Keyboard-v1", supports_rl=True, supports_handwritten_demo=False)
class DiffSo101KeyboardEnv(DifferentiableEnv):
    """Edit a typed buffer into a target string of one to five keys.

    The six arm joints follow position targets of ``0.02 * action`` relative to
    the joint positions at the start of a control step. The 108 keys are owned
    by the task: every key is a spring-loaded slider with travel stops,
    advanced at every physics interval together with a compliant contact
    between the two spherical fingertips and the key tops and case. Each
    contact force acts on the key and, as an equal and opposite wrench, on the
    arm. A key is typed when it travels through the middle of its stroke, and
    Backspace erases the last character. An episode succeeds when the typed
    buffer equals the target string.

    The default reward adds credit for the travel of the next key to the Isaac
    Lab reward and uses smooth versions of its joint power and speed limit
    terms. ``env.extensions.isaaclab_reward`` selects the Isaac Lab reward.
    """

    _supports_replay = True
    _interval_control = True

    JOINTS: tuple[str, ...] = (
        "shoulder_pan",
        "shoulder_lift",
        "elbow_flex",
        "wrist_flex",
        "wrist_roll",
        "gripper",
    )
    #: Links carrying the fixed and the moving fingertip.
    TIP_LINKS: tuple[str, str] = ("gripper", "moving_jaw_so101_v1")
    #: Fingertip sphere centres in their link frames.
    TIP_OFFSETS: tuple[tuple[float, ...], ...] = (
        (-0.0079, -0.000218121, -0.0981274),
        (-0.006802, -0.076604, 0.0189),
    )
    TIP_RADIUS: float = 0.005
    CONTACT_STIFFNESS: float = 2400.0
    CONTACT_DAMPING: float = 4.0
    CONTACT_FORCE_LIMIT: float = 80.0
    #: Keyboard origin in the arena frame; the case height is sampled.
    KEYBOARD_ORIGIN: tuple[float, float, float] = (0.285, 0.0, 0.0)
    #: Start height of the fixed fingertip above the next key.
    HOVER_HEIGHT: float = 0.02
    ACTION_SCALE: float = 0.02
    #: Number of start states drawn at a full reset and reused by later resets.
    START_BANK: int = 8192
    #: Joint speed and contact force that end an episode.
    SPEED_LIMIT: float = 30.0
    FORCE_LIMIT: float = 20.0

    def _setup_scene(self, **kwargs: Any) -> None:
        if self.cfg.sim_cfg.ground_plane_attrs is None:
            self.cfg.sim_cfg.ground_plane_attrs = RigidBodyPhysicsCfg(
                collision_props=NewtonCollisionPropertiesCfg(
                    condim=3, contype=2, conaffinity=1
                ),
                material_props=NewtonRigidBodyMaterialCfg(
                    static_friction=1.0, dynamic_friction=1.0, solref=(0.02, 1.0)
                ),
            )
        super()._setup_scene(**kwargs)

    def _declare_robot(self, **kwargs: Any) -> Robot:
        robot = self.cfg.robot
        if robot.source is not None or robot.urdf_cfg is not None or robot.fpath:
            raise ValueError("DiffSo101Keyboard-v1 owns its SO-101 URDF.")
        robot.fpath = str(_ARM_URDF)
        return super()._declare_robot(**kwargs)

    def _setup_robot(self, **kwargs: Any) -> Robot:
        del kwargs
        self.single_action_space = gym.spaces.Box(
            -1.0, 1.0, shape=(6,), dtype=np.float32
        )
        self.single_observation_space = gym.spaces.Box(
            -np.inf, np.inf, shape=(1422,), dtype=np.float32
        )
        return self.robot

    def _setup_differentiation(self) -> None:
        view = self.dynamics_view

        def new(value: Any) -> torch.Tensor:
            return torch.as_tensor(
                np.asarray(value), dtype=torch.float32, device=self.device
            )

        self._q_index = view.joint_qpos_indices(self.JOINTS)
        self._v_index = view.nq + view.joint_dof_indices(self.JOINTS)
        self._lower, self._upper = view.joint_limits(self.JOINTS)
        self._tip_slots = torch.tensor(
            [view.body_wrench_slot(name) for name in self.TIP_LINKS],
            device=self.device,
        )
        self._dt = float(self.sim.sim_config.physics_dt)

        # Joint frames and fingertip link centres of mass, as written in the URDF.
        root = ET.parse(_ARM_URDF).getroot()
        joints = {joint.get("name"): joint for joint in root.iter("joint")}
        links = {link.get("name"): link for link in root.iter("link")}
        origins = [joints[name].find("origin") for name in self.JOINTS]
        self._joint_pos = new([_numbers(o.get("xyz")) for o in origins])
        self._joint_quat = new(
            [_quat_from_rpy(_numbers(o.get("rpy"))) for o in origins]
        )
        self._joint_axis = new(
            [_numbers(joints[name].find("axis").get("xyz")) for name in self.JOINTS]
        )
        self._tip_com = new(
            [
                _numbers(links[name].find("inertial/origin").get("xyz"))
                for name in self.TIP_LINKS
            ]
        )[None]
        robot = self.cfg.robot
        roll, pitch, yaw = (math.radians(angle) for angle in robot.init_rot)
        self._base_pos = new(robot.init_pos)[None]
        self._base_quat = new(_quat_from_rpy((roll, pitch, yaw)))[None]
        if roll or pitch:
            raise ValueError("DiffSo101Keyboard-v1 expects an upright arm base.")

        drive = robot.joint_drive_props

        def gain(values: Any) -> torch.Tensor:
            """Per-joint drive setting, written as one value or by joint name."""
            return new(
                [
                    values[name] if isinstance(values, dict) else values
                    for name in self.JOINTS
                ]
            )

        self._kp = gain(drive.stiffness)
        self._kd = gain(drive.damping)
        self._effort = gain(drive.max_effort)

        # Per key: centre[3], rotation[4], half size[3], mass, lower and upper
        # stop, spring stiffness and damping, spring force limit.
        with np.load(_KEYBOARDS) as data:
            self._boards = new(data["keys"])
            self._cases = new(data["case"])
            self._backspace = int(data["backspace"])
        self._tips = new(self.TIP_OFFSETS)[None]
        self._tip_axis = F.normalize(self._tips[:, 0], dim=-1)
        self._origin = new(self.KEYBOARD_ORIGIN)
        self._hover = new((0.0, 0.0, self.HOVER_HEIGHT))
        self._up = new((0.0, 0.0, 1.0))
        self._eye3 = torch.eye(3, device=self.device)
        self._eye5 = torch.eye(5, device=self.device)
        self._id5 = torch.arange(5, device=self.device)
        self._id108 = torch.arange(108, device=self.device)
        self._bank: dict[str, torch.Tensor] | None = None
        self._fresh: dict[str, torch.Tensor] = {}
        self._scene_of: tuple[torch.Tensor, tuple[torch.Tensor, ...]] | None = None
        self._isaaclab_reward = bool(
            (self.cfg.extensions or {}).get("isaaclab_reward", False)
        )

    # ------------------------------------------------------------------
    # Arm kinematics and keyboard geometry
    # ------------------------------------------------------------------

    def _forward(
        self, q: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return fingertip link poses, joint anchors and joint axes for ``q``."""
        n = q.shape[0]
        pos = self._base_pos.expand(n, -1)
        quat = self._base_quat.expand(n, -1)
        anchors, axes, frames = [], [], []
        for i in range(6):
            pos = pos + _rotate(quat, self._joint_pos[i].expand(n, -1))
            quat = _quat_mul(quat, self._joint_quat[i].expand(n, -1))
            axis = self._joint_axis[i]
            anchors.append(pos)
            axes.append(_rotate(quat, axis.expand(n, -1)))
            half = q[:, i : i + 1] / 2
            quat = _quat_mul(quat, torch.cat((half.cos(), axis * half.sin()), 1))
            frames.append(quat)
        link_pos = torch.stack(anchors[4:], 1)
        link_quat = torch.stack(frames[4:], 1)
        tips = link_pos + _rotate(link_quat, self._tips.expand(n, -1, -1))
        return tips, link_pos, link_quat, torch.stack(anchors, 1), torch.stack(axes, 1)

    def _tip_jacobian(
        self, tips: torch.Tensor, anchors: torch.Tensor, axes: torch.Tensor
    ) -> torch.Tensor:
        """Linear velocity of each fingertip per unit joint speed, ``(B, 2, 6, 3)``."""
        return torch.linalg.cross(axes[:, None], tips[:, :, None, :] - anchors[:, None])

    def _solve_start(
        self, q: torch.Tensor, goal: torch.Tensor, updates: torch.Tensor
    ) -> torch.Tensor:
        """Move the fixed fingertip towards ``goal`` with one to four damped steps.

        The last two steps also pitch the finger 45 degrees down in the null
        space of the position task.
        """
        for i in range(4):
            tips, _, link_quat, anchors, axes = self._forward(q)
            tip, frame = tips[:, 0], link_quat[:, 0]
            jac = self._tip_jacobian(tips, anchors, axes)[:, 0, :5].transpose(1, 2)
            spin = axes[:, :5].transpose(1, 2)
            jac_t = jac.transpose(1, 2)
            pinv = jac_t @ torch.linalg.inv_ex(jac @ jac_t + 0.0025 * self._eye3)[0]
            dq = pinv @ (goal - tip).unsqueeze(-1)
            if i >= 2:
                if i == 2:
                    finger = _rotate(frame, self._tip_axis.expand_as(tip))
                    wanted = torch.cat(
                        (
                            F.normalize(finger[:, :2], dim=-1),
                            -torch.ones_like(tip[:, :1]),
                        ),
                        1,
                    ) * (0.5**0.5)
                    turn = F.normalize(torch.linalg.cross(finger, wanted), dim=-1)
                    angle = (finger * wanted).sum(-1, keepdim=True).clamp(-1, 1).acos()
                    target = _quat_mul(_quat_from_rotvec(turn * angle), frame)
                error = _rotvec_from_quat(_quat_mul(target, _quat_conj(frame)))
                spin_t = spin.transpose(1, 2)
                dr = (
                    spin_t
                    @ torch.linalg.inv_ex(spin @ spin_t + 0.0025 * self._eye3)[0]
                    @ error.unsqueeze(-1)
                )
                dq = dq + (self._eye5 - pinv @ jac) @ dr
            moved = (q[:, :5] + dq.squeeze(-1).clamp(-0.2, 0.2)).clamp(
                self._lower[:5], self._upper[:5]
            )
            q = torch.cat((torch.where(updates > i, moved, q[:, :5]), q[:, 5:6]), 1)
        return q

    def _scene(self, layout: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Key table, case, key centres, case centre, deck rotation and normal.

        ``layout`` holds the keyboard index, case height, roll and yaw offset.
        The result is kept for the intervals of one control step, which all
        receive the same layout tensor.
        """
        if self._scene_of is not None and self._scene_of[0] is layout:
            return self._scene_of[1]
        ids = layout[:, 0].long()
        keys = self._boards.index_select(0, ids)
        case = self._cases.index_select(0, ids)
        roll = layout[:, 2] / 2
        yaw = (layout[:, 3] - torch.pi / 2) / 2
        c, s = roll.cos(), roll.sin()
        a, b = yaw.cos(), yaw.sin()
        quat = torch.stack((a * c, a * s, b * s, b * c), 1)
        origin = self._origin + layout[:, 1:2] * self._up
        deck = _quat_mul(quat, case[:, 3:7].roll(1, 1))
        normal = _rotate(deck, self._up.expand_as(origin))
        centers = origin[:, None] + _rotate(
            quat[:, None].expand(-1, 108, -1), keys[:, :, :3]
        )
        base = origin + _rotate(quat, case[:, :3])
        scene = (keys, case, centers, base, deck, normal)
        self._scene_of = (layout, scene)
        return scene

    def _key_contact(
        self,
        q: torch.Tensor,
        v: torch.Tensor,
        z: torch.Tensor,
        zd: torch.Tensor,
        scene: tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Advance the keys one physics interval.

        Returns the wrenches on the two fingertip links, the key positions and
        speeds after the interval, and the larger fingertip load.
        """
        keys, case, centers, base, deck, normal = scene
        n = q.shape[0]
        tips, link_pos, link_quat, anchors, axes = self._forward(q)
        com = link_pos + _rotate(link_quat, self._tip_com.expand(n, -1, -1))
        jac = self._tip_jacobian(tips, anchors, axes)
        vel = (jac[:, :, :5] * v[:, None, :5, None]).sum(2)
        vel = torch.stack((vel[:, 0], vel[:, 1] + jac[:, 1, 5] * v[:, 5:6]), 1)
        to_deck = _quat_conj(deck)[:, None]
        local = _rotate(to_deck.expand(-1, 2, -1), tips - base[:, None])
        approach = (vel * normal[:, None]).sum(-1)
        # Each fingertip can overlap at most four neighbouring key tops.
        with torch.no_grad():
            tops = _rotate(to_deck.expand(-1, 108, -1), centers - base[:, None])
            side = (local[:, :, None, :2] - tops[:, None, :, :2]).abs() - keys[
                :, None, :, 7:9
            ]
            near = (
                side.relu()
                .square()
                .sum(-1)
                .topk(4, dim=2, largest=False)
                .indices.flatten(1)
            )
        pick = near[:, :, None].expand(-1, -1, 3)
        top = tops.gather(1, pick)
        half = keys[:, :, 7:10].gather(1, pick)
        offset = local[:, :, None, :].expand(-1, 2, 4, 3).reshape(n, 8, 3) - top
        gap2 = (offset[:, :, :2].abs() - half[:, :, :2]).relu().square().sum(-1)
        radius2 = self.TIP_RADIUS**2
        reach = (radius2 - gap2).clamp_min(1.0e-12).sqrt()
        overlap = reach + half[:, :, 2] + z.gather(1, near) - offset[:, :, 2]
        closing = approach[:, :, None].expand(-1, 2, 4).reshape(n, 8) - zd.gather(
            1, near
        )
        force = torch.where(
            (gap2 < radius2) & (overlap > 0),
            (self.CONTACT_STIFFNESS * overlap - self.CONTACT_DAMPING * closing).clamp(
                0.0, self.CONTACT_FORCE_LIMIT
            ),
            0.0,
        )
        pressing = torch.zeros_like(z).scatter_add(1, near, force)
        depth = case[:, None, 9] + self.TIP_RADIUS - local[:, :, 2]
        over_case = (local[:, :, :2].abs() < case[:, None, 7:9] + self.TIP_RADIUS).all(
            2
        )
        case_force = torch.where(
            over_case & (depth > 0),
            (self.CONTACT_STIFFNESS * depth - self.CONTACT_DAMPING * approach).clamp(
                0.0, self.CONTACT_FORCE_LIMIT
            ),
            0.0,
        )
        load = force.view(n, 2, 4).sum(2) + case_force
        push = load[:, :, None] * normal[:, None]
        wrench = torch.cat((push, torch.linalg.cross(tips - com, push)), 2)
        # Semi-implicit Euler with an implicit spring and hard travel stops.
        mass, low, high, kp, kd, cap = keys[:, :, 10:].unbind(2)
        dt = self._dt
        external = -pressing - 9.81 * mass * normal[:, 2:3]
        speed = (mass * zd + dt * (external - kp * z)) / (mass + dt * kd + dt * dt * kp)
        spring = (-kp * (z + dt * speed) - kd * speed).clamp(-cap, cap)
        speed = zd + dt * (external + spring) / mass
        z_next = (z + dt * speed).clamp(low, high)
        speed = torch.where((z_next <= low) | (z_next >= high), 0.0, speed)
        return wrench, z_next, speed, load.max(1, keepdim=True).values

    # ------------------------------------------------------------------
    # Typing state
    # ------------------------------------------------------------------

    @staticmethod
    def _prefix(target: torch.Tensor, typed: torch.Tensor) -> torch.Tensor:
        """Number of leading characters of ``typed`` that match ``target``."""
        match = (target == typed) & (target >= 0)
        return match.float().cumprod(1).sum(1, keepdim=True)

    def _stroke(self, layout: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Lower stop and actuation level of every key."""
        keys = self._boards.index_select(0, layout[:, 0].long())
        low = keys[:, :, 11]
        return low, (low + keys[:, :, 12]) * 0.5

    def _next_key_potential(
        self,
        target: torch.Tensor,
        typed: torch.Tensor,
        z: torch.Tensor,
        low: torch.Tensor,
        level: torch.Tensor,
    ) -> torch.Tensor:
        """Travel of the key of the next edit towards its actuation level."""
        count = (target >= 0).sum(1)
        have = (typed >= 0).sum(1)
        prefix = self._prefix(target, typed).squeeze(1).long()
        remaining = count + have - 2 * prefix
        letter = target.gather(1, prefix.clamp(0, 4)[:, None]).squeeze(1).long()
        key = torch.where(have > prefix, self._backspace, letter).clamp_min(0)[:, None]
        gate = _soft_gate(z.gather(1, key), level.gather(1, key), low.gather(1, key))
        weight = 2.0 + 50.0 * (remaining == 1)
        potential = weight * torch.minimum(gate, 1.0 - gate).squeeze(1)
        # No next key exists when the buffer already matches.
        return torch.where(remaining == 0, 0.0, potential)

    def _draw_starts(
        self, n: int, rng: torch.Generator | None
    ) -> dict[str, torch.Tensor]:
        """Sample keyboards, strings and arm poses above the key of the next edit."""

        def rand(k: int) -> torch.Tensor:
            return torch.rand((n, k), device=self.device, generator=rng)

        def keys() -> torch.Tensor:
            index = (107 * rand(5)).floor()
            return index + (index >= self._backspace).float()

        layout = torch.cat(
            (
                (19 * rand(1)).floor(),
                0.025 + 0.035 * rand(1),
                0.75 * rand(1),
                0.2 * rand(1) - 0.1,
            ),
            1,
        )
        length = 1 + (rand(1) * 5).floor()
        typed_length = (rand(1) * 6).floor()
        target = torch.where(self._id5 < length, keys(), -1.0)
        candidate = torch.where((rand(5) < 0.5) & (target >= 0), target, keys())
        # A start never equals the target, including a one-letter target.
        solved = (
            (typed_length == length) & (self._id5 == length - 1) & (candidate == target)
        )
        other = (candidate + 1).remainder(108)
        candidate = torch.where(
            solved, other + (other == self._backspace).float(), candidate
        )
        typed = torch.where(self._id5 < typed_length, candidate, -1.0)
        prefix = self._prefix(target, typed)
        following = target.gather(1, prefix.long().clamp_max(4))
        following = torch.where(typed_length > prefix, self._backspace, following)
        centers = self._scene(layout)[2]
        goal = centers.gather(1, following.long()[:, :, None].expand(-1, 1, 3))
        goal = goal.squeeze(1) + self._hover
        q = (0.5 * rand(6) - 0.25).clamp(self._lower, self._upper)
        q = self._solve_start(q, goal, 1 + (rand(1) * 4).floor())

        def zeros(k: int) -> torch.Tensor:
            return torch.zeros((n, k), device=self.device)

        return {
            "q": q,
            "keys": zeros(108),
            "key_speed": zeros(108),
            "keys_before": zeros(108),
            "load": zeros(1),
            "command": q.clone(),
            "target": target,
            "typed": typed,
            "high": prefix,
            "low": prefix.clone(),
            "layout": layout,
            "steps": zeros(1),
            "action": zeros(6),
        }

    # ------------------------------------------------------------------
    # DifferentiableEnv hooks
    # ------------------------------------------------------------------

    def _initial_physical_state(
        self,
        ids: torch.Tensor,
        rng: torch.Generator | None,
        base: FunctionalSolverState,
    ) -> FunctionalSolverState | None:
        del base
        full = ids.numel() == self.num_envs
        if self._bank is None or (full and not self.graph_capture_mode):
            # The start solve is kept out of captured steps.
            self._bank = self._draw_starts(self.START_BANK, rng)
        rows = torch.randint(
            self.START_BANK, (self.num_envs,), device=self.device, generator=rng
        )
        self._fresh = {k: v.index_select(0, rows) for k, v in self._bank.items()}
        state = self.dynamics_view.empty_mujoco_state()
        state[:, self._q_index] = self._fresh["q"]
        return self._functional_state_from_mujoco(state)

    def _initial_task_state(
        self, ids: torch.Tensor, rng: torch.Generator | None
    ) -> dict[str, torch.Tensor]:
        del rng
        return {k: v.index_select(0, ids) for k, v in self._fresh.items() if k != "q"}

    def _map_interval_action(
        self,
        state: FunctionalSolverState,
        action: torch.Tensor,
        task: dict[str, torch.Tensor],
        interval: int,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        x = self.dynamics_view.mujoco_state(state)
        q, v = x[:, self._q_index], x[:, self._v_index]
        if interval == 0:
            command = q + self.ACTION_SCALE * action
            task = {**task, "command": command, "keys_before": task["keys"]}
        pair, z, zd, load = self._key_contact(
            q, v, task["keys"], task["key_speed"], self._scene(task["layout"])
        )
        wrench = pair.new_zeros(
            (self.num_envs, self.dynamics_view.num_movable_bodies, 6)
        ).index_copy(1, self._tip_slots, pair)
        control = {"target": task["command"], "wrench": wrench}
        return control, {**task, "keys": z, "key_speed": zd, "load": load}

    def _observe(
        self, state: FunctionalSolverState, task: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        x = self.dynamics_view.mujoco_state(state)
        _, _, centers, _, _, normal = self._scene(task["layout"])
        tops = centers + normal[:, None] * task["keys"][:, :, None]
        to_base = _quat_conj(self._base_quat)[:, None].expand(self.num_envs, 108, -1)
        local = _rotate(to_base, tops - self._base_pos)
        words = torch.cat((task["target"], task["typed"]), 1)[:, :, None]
        return torch.cat(
            (
                (words == self._id108).flatten(1).float(),
                task["action"],
                x[:, self._q_index],
                x[:, self._v_index],
                local.flatten(1).clamp(-2.0, 2.0),
            ),
            1,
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
        x = self.dynamics_view.mujoco_state(successor)
        q, v = x[:, self._q_index], x[:, self._v_index]
        target, typed = task["target"], task["typed"]
        before, after = task["keys_before"], task["keys"]
        low, level = self._stroke(task["layout"])

        # Apply the keys that passed their actuation level, Backspace first.
        pressed = (after < level) & (before >= level) & (task["steps"] > 0)
        length = (typed >= 0).sum(1, keepdim=True)
        erased = pressed[:, self._backspace : self._backspace + 1].long()
        length = (length - erased).clamp_min(0)
        buffer = torch.where(self._id5 < length, typed, -1.0)
        letters = pressed & (self._id108 != self._backspace)
        slot = length + letters.long().cumsum(1) - 1
        slot = torch.where(letters & (slot < 5), slot, 5)
        # Characters beyond the buffer go to a discarded padding column.
        buffer = F.pad(buffer, (0, 1), value=-1.0).scatter(
            1, slot, self._id108.expand_as(slot).float()
        )[:, :5]
        prefix = self._prefix(target, buffer)

        progress = (prefix > task["high"]).float() - (prefix < task["low"]).float()
        complete = (buffer == target).all(1)
        torque = (self._kp * (task["command"] - q) - self._kd * v).clamp(
            -self._effort, self._effort
        )
        speed = v.abs().amax(1)
        if self._isaaclab_reward:
            # Isaac Lab reward: no credit for key travel, absolute joint power, and
            # a hard speed limit penalty that is left out on the time-limit step.
            power = (torque * v).abs().sum(1)
            power = torch.where(power.isfinite(), power, torch.zeros_like(power))
            timeout = task["steps"][:, 0] + 1.0 >= self.max_episode_steps
            reward = 0.04 * (
                2.0 * progress.squeeze(1)
                + 50.0 * complete
                - 0.0005 * power
                - 10.0 * ((speed > self.SPEED_LIMIT) & ~timeout)
            )
        else:
            travel = self._next_key_potential(
                target, buffer, after, low, level
            ) - self._next_key_potential(target, typed, before, low, level)
            power = ((torque * v).square() + 1e-12).sqrt().sum(1)
            too_fast = _soft_gate(speed / self.SPEED_LIMIT, 1.0, 1.1)
            reward = 0.04 * (
                travel
                + 2.0 * progress.squeeze(1)
                + 50.0 * complete
                - 0.0005 * power
                - 10.0 * too_fast
            )
        abnormal = (speed > self.SPEED_LIMIT) | (task["load"][:, 0] > self.FORCE_LIMIT)

        next_task = {
            **task,
            "typed": buffer,
            "high": torch.maximum(prefix, task["high"]),
            "low": torch.minimum(prefix, task["low"]),
            "steps": task["steps"] + 1.0,
            "action": action,
        }
        edits = (target >= 0).sum(1) + (buffer >= 0).sum(1) - 2 * prefix.squeeze(1)
        info = {"success": complete.detach(), "edits_left": edits.detach()}
        return reward, complete | abnormal, torch.zeros_like(complete), next_task, info
