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

"""Shared implementation of the differentiable Kuka-Allegro object tasks.

Quaternions are ``(x, y, z, w)`` as in :mod:`embodichain.utils.math`, except in
the MuJoCo state and the start-state bank, which store ``(w, x, y, z)``.
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import TYPE_CHECKING, Any

import gymnasium as gym
import numpy as np
import torch

from embodichain.extensions.benchmarks.model_based_rl.tasks.free_object_manipulation._diff_hand import (
    HandChain,
    quat_angle,
)
from embodichain.extensions.benchmarks.model_based_rl.tasks._smooth_reward import (
    soft_gate,
)
from embodichain.lab.gym.envs.differentiable_env import DifferentiableEnv
from embodichain.lab.sim.cfg import RobotCfg
from embodichain.lab.sim.objects import Robot

if TYPE_CHECKING:
    from dexsim.engine.newton_physics import FunctionalSolverState

__all__ = ["DiffKukaAllegroEnv", "KUKA_ASSETS", "KUKA_URDF", "rotate"]

#: Directory holding the arm URDF and the object data shared by the Kuka tasks.
KUKA_ASSETS = (
    Path(__file__).resolve().parent.parent
    / "configs"
    / "free_object_manipulation"
    / "diff_kuka_allegro_lift"
)
KUKA_URDF = KUKA_ASSETS / "kuka_allegro.urdf"

_FINGERS: tuple[str, ...] = ("index", "middle", "ring", "thumb")
_JOINTS: tuple[str, ...] = tuple(f"iiwa7_joint_{i}" for i in range(1, 8)) + tuple(
    f"{f}_joint_{i}" for f in _FINGERS for i in range(4)
)
#: Bodies whose poses are observed: the palm and the four fingertip sensors.
_SITES: tuple[str, ...] = ("palm_link",) + tuple(f"{f}_biotac_tip" for f in _FINGERS)
#: Links whose contacts with the object are the fingertip forces.
_TIPS: tuple[str, ...] = tuple(f"{f}_link_3" for f in _FINGERS)
#: Joint speed above which the episode ends, in rad/s.
_SPEED_LIMITS: tuple[float, ...] = (
    1.7104,
    1.7104,
    1.7453,
    2.2689,
    2.4435,
    3.1416,
    3.1416,
) + (9.52,) * 16
#: Width of each feature group in one observation frame: object orientation,
#: command, previous action, joint positions, joint velocities, site poses,
#: fingertip forces and object surface points.
_FRAME: tuple[int, ...] = (4, 7, 23, 23, 23, 35, 12, 192)
_FRAMES = 5
#: The sixteen object shapes of the source task as (kind, a, b, c): a box by its
#: half extents, a sphere by its radius, a capsule by radius and half length of
#: its axis, a cone by base radius and height (base at z = 0).
_BOX, _SPHERE, _CAPSULE, _CONE = 0, 1, 2, 3
_SHAPES: tuple[tuple[int, float, float, float], ...] = (
    (_BOX, 0.025, 0.05, 0.05),
    (_BOX, 0.025, 0.025, 0.05),
    (_BOX, 0.0125, 0.05, 0.05),
    (_BOX, 0.0125, 0.025, 0.05),
    (_BOX, 0.0125, 0.0125, 0.05),
    (_BOX, 0.005, 0.05, 0.05),
    (_SPHERE, 0.05, 0.0, 0.0),
    (_SPHERE, 0.025, 0.0, 0.0),
    (_CAPSULE, 0.04, 0.0125, 0.0),
    (_CAPSULE, 0.04, 0.005, 0.0),
    (_CAPSULE, 0.04, 0.05, 0.0),
    (_CAPSULE, 0.025, 0.05, 0.0),
    (_CAPSULE, 0.025, 0.1, 0.0),
    (_CAPSULE, 0.01, 0.1, 0.0),
    (_CONE, 0.05, 0.1, 0.0),
    (_CONE, 0.025, 0.1, 0.0),
)
#: Distance within which a contact point counts as lying on a collider, in metres.
_TOUCH = 0.003
_GRAVITY = 9.81
#: Episodes remembered for each start state when weighting the draw.
_RECORD = 10


def rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate vectors by quaternions, broadcasting the leading dimensions."""
    u, w = q[..., :3], q[..., 3:]
    c = torch.linalg.cross(u, v)
    return v + 2.0 * (w * c + torch.linalg.cross(u, c))


def _unrotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return rotate(torch.cat((-q[..., :3], q[..., 3:]), dim=-1), v)


def _floats(text: str | None) -> list[float]:
    return [float(x) for x in (text or "0 0 0").split()]


def _rpy_quat(rpy: list[float]) -> list[float]:
    (sr, cr), (sp, cp), (sy, cy) = ((math.sin(a / 2), math.cos(a / 2)) for a in rpy)
    return [
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    ]


def _euler_quat(angles: torch.Tensor) -> torch.Tensor:
    """Roll, pitch and yaw about the fixed axes as ``(x, y, z, w)`` quaternions."""
    a, b, c = (0.5 * angles).cos().unbind(-1)
    u, v, w = (0.5 * angles).sin().unbind(-1)
    return torch.stack(
        (
            u * b * c - a * v * w,
            a * v * c + u * b * w,
            a * b * w - u * v * c,
            a * b * c + u * v * w,
        ),
        dim=-1,
    )


def _surface_distance(
    local: torch.Tensor, kind: torch.Tensor, size: torch.Tensor
) -> torch.Tensor:
    """Signed distance of points to the surface of each world's object.

    Args:
        local: Points in the object frame shaped ``(B, C, 3)``.
        kind: Shape kind of each world shaped ``(B,)``.
        size: Shape parameters of each world shaped ``(B, 3)``.

    Returns:
        Distances shaped ``(B, C)``, negative inside the object.
    """
    kind = kind[:, None]
    size = size[:, None]
    a, b = size[..., 0], size[..., 1]
    over = local.abs() - size
    box = over.clamp_min(0.0).norm(dim=-1) + over.amax(dim=-1).clamp_max(0.0)
    radial = local[..., :2].norm(dim=-1)
    z = local[..., 2]
    sphere = local.norm(dim=-1) - a
    capsule = torch.hypot(radial, z - torch.maximum(torch.minimum(z, b), -b)) - a
    # The cone is the base half space cut by its lateral surface.
    cone = torch.maximum(-z, (radial * b + z * a - a * b) / torch.hypot(a, b))
    return torch.where(
        kind == _BOX,
        box,
        torch.where(
            kind == _SPHERE, sphere, torch.where(kind == _CAPSULE, capsule, cone)
        ),
    )


class DiffKukaAllegroEnv(DifferentiableEnv):
    """Move an object to a commanded pose with a Kuka arm and an Allegro hand.

    The arm, hand, table and objects follow the Isaac Lab Kuka-Allegro lift task:
    twenty-three position-controlled joints driven by joint position increments,
    a new target pose every four to six seconds, and a five-frame observation
    history of joint state, palm and fingertip poses, fingertip contact forces
    and points on the object surface. Every world holds all objects listed in the
    scene; it works with one of them and keeps the others parked in the air away
    from the arm, so worlds differ in the object they handle. An episode counts
    as a success when the object is held by the thumb and another finger within
    5 cm of the target (and within 0.5 rad of it for reorientation).

    Episodes start from a bank of collision-free states. As in the source task,
    each start state keeps the outcome of its last ten episodes and is drawn
    most often when about half of them succeeded.

    ``env.extensions.kuka_allegro.evaluation`` set to true selects full gravity,
    noise-free observations and the held-out start states; otherwise gravity
    grows with the success of the batch and observations carry noise.

    ``env.extensions.isaaclab_reward`` selects the reward of the Isaac Lab
    task. The default reward replaces its hard conditions with soft gates, so
    that it has a gradient where the Isaac Lab reward is flat: the fingertip
    force thresholds, the gain over the best error that pays a step, and the
    joint speed limit, which Isaac Lab charges once when it ends the episode.
    Setting ``env.extensions.dense_lift`` to true on the lift task enables
    opt-in smooth reach/lift potential progress, opposed-finger force
    engagement, and a broad-range held-target term so analytic gradients guide
    grasping and full-gravity lifting smoothly.
    With ``isaaclab_reward`` the best error is kept as in Isaac Lab: it moves
    only on a paid step, to the error of that step.
    """

    _supports_replay = True

    #: Whether the target orientation counts for progress and success.
    _REORIENT: bool = False
    #: Sign of each observed site quaternion. The body frames of the source
    #: model compose to the negated quaternion of the same rotation for some
    #: bodies, and the observation keeps that convention.
    _SITE_QUAT_SIGNS: tuple[float, ...] = (-1.0, 1.0, 1.0, 1.0, -1.0)
    _STATE_DIM: int = _FRAMES * sum(_FRAME)

    def _declare_robot(self, **kwargs: Any) -> Robot:
        if not self._managed or self.cfg.differentiation.mode != "dynamics":
            raise ValueError(
                "The Kuka-Allegro tasks require managed dynamics differentiation."
            )
        robot_cfg = self.cfg.robot
        assert isinstance(robot_cfg, RobotCfg)
        if (
            robot_cfg.source is not None
            or robot_cfg.urdf_cfg is not None
            or robot_cfg.fpath
        ):
            raise ValueError("The Kuka-Allegro tasks own their arm URDF.")
        robot_cfg.fpath = str(KUKA_URDF)
        return super()._declare_robot(**kwargs)

    def _observation_dim(self) -> int:
        return self._STATE_DIM

    def _setup_robot(self, **kwargs: Any) -> Robot:
        del kwargs
        self.active_joint_ids = list(range(self.robot.dof))
        self.single_action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(len(_JOINTS),), dtype=np.float32
        )
        self.single_observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(self._observation_dim(),), dtype=np.float32
        )
        return self.robot

    def _setup_differentiation(self) -> None:
        view = self.dynamics_view
        device = self.device
        if view.controlled_joints != _JOINTS:
            raise ValueError(
                "The Kuka-Allegro tasks drive the arm joints, then the hand joints."
            )
        extensions = self.cfg.extensions or {}
        options = extensions.get("kuka_allegro") or {}
        self._evaluation = bool(options.get("evaluation", False))
        self._isaaclab_reward = bool(extensions.get("isaaclab_reward", False))
        self._dense_lift = bool(extensions.get("dense_lift", False))

        def new(values: Any) -> torch.Tensor:
            return torch.tensor(values, dtype=torch.float32, device=device)

        num = self.num_envs
        self._nq = view.nq
        self._arm_q = view.joint_qpos_indices(_JOINTS)
        self._arm_v = view.nq + view.joint_dof_indices(_JOINTS)
        self._origins = view.world_origins(0)
        self._substep = self.step_dt / self.cfg.sim_steps_per_control

        # Objects of the scene, and the one each world works with.
        objects = sorted(
            (int(match.group(1)), cfg)
            for cfg in self.cfg.rigid_object
            if (match := re.fullmatch(r"object_(\d\d)", cfg.uid))
        )
        if not objects:
            raise ValueError("The scene holds no rigid object named object_NN.")
        count = len(objects)
        self._which = torch.arange(num, device=device) % count
        shape = torch.tensor([k for k, _ in objects], device=device)[self._which]
        address = [view.free_joint_addresses(cfg.uid) for _, cfg in objects]
        seven = torch.arange(7, device=device)
        starts = torch.tensor([a[0] for a in address], device=device)
        self._object_q = starts[self._which, None] + seven
        self._object_v = (
            view.nq
            + torch.tensor([a[1] for a in address], device=device)[self._which, None]
            + seven[:6]
        )
        self._park_q = (starts[:, None] + seven).flatten()
        park = new([[*cfg.init_pos, 1.0, 0.0, 0.0, 0.0] for _, cfg in objects])
        park = park.expand(num, count, 7).clone()
        park[..., :3] += self._origins[:, None]
        self._park = park.flatten(1)

        # Body masses by wrench slot, for the force that holds parked objects
        # in place and scales gravity during the curriculum.
        links = [
            link.get("name") for link in ET.parse(KUKA_URDF).getroot().iter("link")
        ]
        mass = torch.zeros(num, view.num_movable_bodies, device=device)
        live = torch.zeros_like(mass)
        for name in links:
            slot = view.body_wrench_slot(name)
            mass[:, slot] = view.body_mass(name)
            live[:, slot] = 1.0
        self._object_slots = [view.body_wrench_slot(cfg.uid) for _, cfg in objects]
        self._object_mass = new([view.body_mass(cfg.uid) for _, cfg in objects])
        for index, slot in enumerate(self._object_slots):
            mass[:, slot] = self._object_mass[index]
            live[:, slot] = (self._which == index).float()
        self._slot_mass, self._live = mass, live

        data = np.load(KUKA_ASSETS / "kuka_objects.npz")
        ids = [k for k, _ in objects]
        self._points = new(data["points"])[shape]
        bank = data["eval_states" if self._evaluation else "train_states"]
        self._bank = new(bank[ids])
        # Outcomes of the last episodes started from each state. The extra row
        # takes the writes of worlds that did not finish an episode.
        states = count * self._bank.shape[1]
        self._outcomes = torch.zeros(states + 1, _RECORD, device=device)
        self._cursor = torch.zeros(states, dtype=torch.long, device=device)
        self._played = torch.zeros_like(self._cursor)
        self._weights = torch.ones(count, self._bank.shape[1], device=device)
        self._reset_row = torch.zeros(num, dtype=torch.long, device=device)
        # Rollouts replayed from checkpoints must draw the same start states,
        # so the weights then change only when a checkpoint is taken.
        self._checkpointed = False
        table = new([_SHAPES[k] for k in ids])[self._which]
        self._kind, self._size = table[:, 0].long(), table[:, 1:]
        # A point inside every shape: the cone frame sits on its base.
        self._centre = torch.zeros(num, 3, device=device)
        self._centre[:, 2] = torch.where(
            self._kind == _CONE, 0.25 * self._size[:, 1], 0.0
        )

        self._chain = HandChain(KUKA_URDF, _SITES + _TIPS, _JOINTS, device)
        self._site_signs = new(self._SITE_QUAT_SIGNS).view(1, -1, 1)
        self._load_tip_colliders()

        self._limits = new(_SPEED_LIMITS)
        self._goal_low = new([-0.7, -0.25, 0.55])
        self._goal_span = new([0.4, 0.5, 0.4])
        self._goal_angles = new([6.28, 6.28, 0.0])
        self._threshold = new([0.0025, 0.015])
        self._reset_x = view.empty_mujoco_state()

        spec = self.differentiation_spec
        self._randomized = bool(spec.physics_params)
        if self._randomized and view.position_actuator_indices(_JOINTS) != tuple(
            range(len(_JOINTS))
        ):
            raise ValueError("Actuator gains are randomized in joint order.")

    def _load_tip_colliders(self) -> None:
        """Read the box and the capsule of each fingertip link from the URDF."""
        root = ET.parse(KUKA_URDF).getroot()
        links = {link.get("name"): link for link in root.iter("link")}
        boxes, capsules = [], []
        for tip in _TIPS:
            for collision in links[tip].iter("collision"):
                origin = collision.find("origin")
                centre = _floats(origin.get("xyz"))
                turn = _rpy_quat(_floats(origin.get("rpy")))
                geometry = collision.find("geometry")[0]
                if geometry.tag == "box":
                    half = [0.5 * x for x in _floats(geometry.get("size"))]
                    boxes.append(centre + turn + half)
                else:
                    radius = float(geometry.get("radius"))
                    # The URDF length spans both caps.
                    half = 0.5 * float(geometry.get("length")) - radius
                    capsules.append(centre + turn + [radius, half])
        if len(boxes) != len(_TIPS) or len(capsules) != len(_TIPS):
            raise ValueError("Each fingertip link needs one box and one capsule.")
        self._tip_box = torch.tensor(boxes, dtype=torch.float32, device=self.device)
        self._tip_capsule = torch.tensor(
            capsules, dtype=torch.float32, device=self.device
        )

    # ------------------------------------------------------------------ #
    # Reset
    # ------------------------------------------------------------------ #

    def _random(self, rng: torch.Generator | None, *shape: int) -> torch.Tensor:
        return torch.rand(
            (self.num_envs, *shape),
            dtype=torch.float32,
            device=self.device,
            generator=rng,
        )

    def _randomize_physics(self, rng: torch.Generator | None) -> None:
        """Draw object mass, collider friction and actuator gains for each world."""
        nominal = self.default_physics_params(batched=True)
        scale = 0.2 + 2.3 * self._random(rng)
        params: dict[str, torch.Tensor] = {}
        for name, value in nominal.items():
            if name.startswith("mass_"):
                params[name] = value * scale
            elif name.startswith("friction_"):
                params[name] = 0.5 + 0.5 * self._random(rng)
            else:
                params[name] = value * (0.5 + 1.5 * self._random(rng))
        self.set_physics_params(params)
        for index, slot in enumerate(self._object_slots):
            self._slot_mass[:, slot] = self._object_mass[index] * scale

    def _initial_physical_state(
        self,
        ids: torch.Tensor,
        rng: torch.Generator | None,
        base: FunctionalSolverState,
    ) -> FunctionalSolverState | None:
        del ids, base
        edges = self._weights[self._which].cumsum(dim=1)
        draw = self._random(rng, 1) * edges[:, -1:]
        pick = torch.searchsorted(edges, draw).squeeze(1)
        pick = pick.clamp_max(self._bank.shape[1] - 1)
        self._reset_row = self._which * self._bank.shape[1] + pick
        rows = self._bank[self._which, pick]
        st = self.dynamics_view.empty_mujoco_state()
        st[:, self._arm_q] = rows[:, :23]
        st[:, self._park_q] = self._park
        pose = rows[:, 23:30].clone()
        pose[:, :3] += self._origins
        st.scatter_(1, self._object_q, pose)
        # The first observation frame of the episode is built from this state.
        self._reset_x = st
        return self._functional_state_from_mujoco(st)

    def _record_outcomes(
        self, row: torch.Tensor, success: torch.Tensor, done: torch.Tensor
    ) -> None:
        """Store the outcome of finished episodes against their start states."""
        states = self._cursor.shape[0]
        slot = torch.where(done, row, torch.full_like(row, states))
        counts = torch.zeros(states + 1, dtype=torch.long, device=self.device)
        counts.index_add_(0, slot, torch.ones_like(slot))
        order = torch.argsort(slot, stable=True)
        slot = slot[order]
        # Several episodes of one state finishing together fill consecutive
        # entries; those beyond the record length are dropped, oldest first.
        offset = torch.arange(len(slot), device=self.device)
        offset = offset - (counts.cumsum(0) - counts)[slot]
        offset = offset - (counts[slot] - _RECORD).clamp(min=0)
        slot = torch.where(
            (offset >= 0) & (slot < states), slot, torch.full_like(slot, states)
        )
        entry = (self._cursor[slot.clamp(max=states - 1)] + offset) % _RECORD
        self._outcomes[slot, entry] = success[order].float()
        written = counts[:states].clamp(max=_RECORD)
        self._cursor.add_(written).remainder_(_RECORD)
        self._played.add_(written).clamp_(max=_RECORD)

    def _update_weights(self) -> None:
        """Weight each start state by how close its success rate is to one half."""
        rate = self._outcomes[:-1].sum(dim=1) / self._played.clamp(min=1)
        weight = ((rate + 1.0e-4) * (1.0 - rate + 1.0e-4)).sqrt().clamp_min(1.0e-4)
        self._weights.copy_(weight.view_as(self._weights))

    def capture_checkpoint_state(
        self,
    ) -> tuple[tuple[torch.Tensor, ...], dict[str, Any]]:
        tensors, metadata = super().capture_checkpoint_state()
        if not self._replaying:
            self._checkpointed = True
            self._update_weights()
        metadata["start_weights"] = self._weights.clone()
        # The record is part of the state: a rollout that is run again from a
        # checkpoint, as the warmup of a CUDA graph is, counts its episodes once.
        metadata["start_record"] = (
            self._outcomes.clone(),
            self._cursor.clone(),
            self._played.clone(),
        )
        return tensors, metadata

    def restore_checkpoint_state(
        self, state_tensors: tuple[torch.Tensor, ...], metadata: dict[str, Any]
    ) -> torch.Tensor:
        self._weights.copy_(metadata["start_weights"])
        record = (self._outcomes, self._cursor, self._played)
        for buffer, saved in zip(record, metadata["start_record"], strict=True):
            buffer.copy_(saved)
        return super().restore_checkpoint_state(state_tensors, metadata)

    def _command(
        self, rng: torch.Generator | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Draw a target pose and the time it stays active for every world."""
        position = self._goal_low + self._random(rng, 3) * self._goal_span
        angles = (self._random(rng, 3) - 0.5) * self._goal_angles
        return (
            torch.cat((position, _euler_quat(angles)), dim=1),
            4.0 + 2.0 * self._random(rng),
        )

    def _initial_task_state(
        self, ids: torch.Tensor, rng: torch.Generator | None
    ) -> dict[str, torch.Tensor]:
        num = self.num_envs
        device = self.device
        if self._randomized and not self._started:
            self._randomize_physics(rng)
        previous = getattr(self, "_task_state", None) if self._started else None
        if previous is None:
            start = 1.0 if self._evaluation else 0.0
            level = torch.full((num,), 10.0 * start, device=device)
            stage = torch.full((num,), start, device=device)
        else:
            level, stage = previous["level"], previous["stage"]
        goal, countdown = self._command(rng)
        x = self._reset_x
        q, v, position, quat, _ = self._split(x)
        site_pos, site_quat = self._sites(q, v)
        zeros = torch.zeros(num, 23, device=device)
        frame = self._frame(
            q,
            v,
            position,
            quat,
            site_pos,
            site_quat,
            torch.zeros(num, 4, 3, device=device),
            zeros,
            goal,
            stage,
            rng,
        )
        state = {
            "history": frame[:, None].expand(num, _FRAMES, frame.shape[1]).clone(),
            "goal": goal,
            "countdown": countdown,
            "best": torch.full((num, 2), torch.inf, device=device),
            "success": torch.zeros(num, dtype=torch.bool, device=device),
            "steps": torch.zeros(num, dtype=torch.long, device=device),
            "row": self._reset_row,
            "level": level,
            "stage": stage,
            # Fraction of gravity this episode runs under.
            "gravity": stage.clone(),
        }
        return {key: value[ids] for key, value in state.items()}

    # ------------------------------------------------------------------ #
    # Step
    # ------------------------------------------------------------------ #

    def _split(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Joint positions and velocities, then the object position in the arena
        frame, its orientation and its linear velocity."""
        pose = x.gather(1, self._object_q)
        return (
            x[:, self._arm_q],
            x[:, self._arm_v],
            pose[:, :3] - self._origins,
            pose[:, 3:].roll(-1, dims=1),
            x.gather(1, self._object_v[:, :3]),
        )

    def _sites(
        self, q: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        position, quat, _, _ = self._chain.tips(q, v)
        count = len(_SITES)
        return position[:, :count], quat[:, :count] * self._site_signs

    def _map_action(
        self, state: FunctionalSolverState, action: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        x = self.dynamics_view.mujoco_state(state)
        gravity = self._task_state["gravity"]
        wrench = torch.zeros(
            self.num_envs, self._slot_mass.shape[1], 6, device=self.device
        )
        # Parked objects carry their full weight; the arm and the object in use
        # carry the part of gravity the curriculum has not switched on yet.
        wrench[..., 2] = (
            _GRAVITY * self._slot_mass * (1.0 - gravity[:, None] * self._live)
        )
        return {"target": x[:, self._arm_q] + 0.1 * action, "wrench": wrench}

    def _observe(
        self, state: FunctionalSolverState, task: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        del state
        return torch.cat(
            [group.flatten(1) for group in task["history"].split(_FRAME, dim=2)], dim=1
        )

    def _frame(
        self,
        q: torch.Tensor,
        v: torch.Tensor,
        position: torch.Tensor,
        quat: torch.Tensor,
        site_pos: torch.Tensor,
        site_quat: torch.Tensor,
        force: torch.Tensor,
        action: torch.Tensor,
        goal: torch.Tensor,
        stage: torch.Tensor,
        rng: torch.Generator | None,
    ) -> torch.Tensor:
        """One observation frame; noise grows with the curriculum stage."""

        def noisy(value: torch.Tensor, scale: float) -> torch.Tensor:
            if self._evaluation:
                return value
            noise = 2.0 * self._random(rng, *value.shape[1:]) - 1.0
            return value + noise * (scale * stage).view(-1, *([1] * (value.ndim - 1)))

        cloud = rotate(quat[:, None], self._points) + position[:, None]
        return torch.cat(
            (
                noisy(quat, 0.03),
                goal,
                action,
                noisy(q, 0.1),
                noisy(v, 0.2),
                noisy(torch.cat((site_pos, site_quat), dim=2).flatten(1), 0.01).clamp(
                    -2.0, 2.0
                ),
                force.flatten(1).clamp(-20.0, 20.0),
                noisy(cloud.flatten(1), 0.01).clamp(-2.0, 2.0),
            ),
            dim=1,
        )

    def _finger_forces(
        self,
        state: FunctionalSolverState,
        q: torch.Tensor,
        v: torch.Tensor,
        position: torch.Tensor,
        quat: torch.Tensor,
        linear: torch.Tensor,
    ) -> torch.Tensor:
        """Normal force of the object on each fingertip link.

        A contact counts when its point lies on the fingertip colliders and on
        the object. Contacts are found at the start of the last physics step, so
        the bodies are moved back by one step of their velocity before the test.

        Returns:
            Forces shaped ``(num_envs, 4, 3)`` pointing from the object to the finger.
        """
        contacts = self.dynamics_view.contacts(state)
        normal = contacts.normal
        point = contacts.pos.detach() - self._origins[:, None]
        slack = _TOUCH + contacts.dist.detach().abs()
        active = normal.detach().abs().sum(dim=-1) > 0.0
        dt = self._substep
        q0, v0 = q.detach(), v.detach()
        tips = len(_SITES)
        link_pos, link_quat, _, _ = self._chain.tips(q0 - dt * v0, v0)
        link_pos, link_quat = link_pos[:, tips:, None], link_quat[:, tips:, None]
        local = _unrotate(link_quat, point[:, None] - link_pos)

        box = self._tip_box[None, :, None]
        in_box = _unrotate(box[..., 3:7], local - box[..., :3])
        on_tip = (in_box.abs() <= box[..., 7:] + slack[:, None, :, None]).all(dim=-1)
        capsule = self._tip_capsule[None, :, None]
        along = _unrotate(capsule[..., 3:7], local - capsule[..., :3])
        half = capsule[..., 8]
        axial = along[..., 2] - torch.maximum(torch.minimum(along[..., 2], half), -half)
        on_tip = on_tip | (
            torch.hypot(along[..., :2].norm(dim=-1), axial)
            <= capsule[..., 7] + slack[:, None]
        )

        start = (position - dt * linear).detach()
        quat = quat.detach()
        on_object = (
            _surface_distance(
                _unrotate(quat[:, None], point - start[:, None]), self._kind, self._size
            ).abs()
            <= slack
        )
        centre = start + rotate(quat, self._centre)
        outward = ((point - centre[:, None]) * normal.detach()).sum(dim=-1).sign()
        vector = (contacts.normal_force * outward)[..., None] * normal
        valid = (active & on_object)[:, None] & on_tip
        return (valid[..., None] * vector[:, None]).sum(dim=2)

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
        rng = self.get_generator("differentiation")
        x = self.dynamics_view.mujoco_state(successor)
        q, v, position, quat, linear = self._split(x)
        site_pos, site_quat = self._sites(q, v)
        force = self._finger_forces(successor, q, v, position, quat, linear)
        goal, stage = task["goal"], task["stage"]

        reach = (site_pos - position[:, None]).norm(dim=2).amax(dim=1)
        distance = (position - goal[:, :3]).norm(dim=1)
        angle = quat_angle(quat, goal[:, 3:])
        error = torch.stack((distance, angle), dim=1)
        grip = force.norm(dim=2)
        speed = v.abs()

        def held(threshold: float) -> torch.Tensor:
            return (grip[:, 3] > threshold) & (grip[:, :3] > threshold).any(dim=1)

        def soft_held(threshold: float) -> torch.Tensor:
            gate = soft_gate(grip, threshold, 2.0 * threshold)
            # Written out: the gradient of ``prod`` reads a value back from the
            # device, which a CUDA graph capture does not allow.
            free = 1.0 - gate[:, :3]
            return gate[:, 3] * (1.0 - free[:, 0] * free[:, 1] * free[:, 2])

        hit = held(0.01) & (distance < 0.05)
        if self._REORIENT:
            hit = hit & (angle < 0.5)
        hit = hit.detach()

        # A new command has no earlier error; its first sample seeds the record.
        fresh = torch.isinf(task["best"])
        record = torch.where(fresh, error, task["best"])
        gain = record - error
        progress = soft_held(0.1)[:, None] * soft_gate(
            gain, self._threshold, 2.0 * self._threshold
        )
        progress = torch.where(fresh, torch.zeros_like(progress), progress)
        # The record only moves down, smoothly once the gain is positive.
        ramp = (gain / (0.25 * self._threshold)).clamp(0.0, 1.0)
        best = record - progress * gain * (ramp * (2.0 - ramp))

        unsafe = soft_gate((speed / self._limits).amax(dim=1), 1.0, 1.1)
        grasp = soft_held(0.01)
        near = 1.0 - torch.tanh(distance / 0.05)
        reward = (
            -0.01 * action.square().sum(dim=1)
            - 50.0 * unsafe
            + 0.05 * (1.0 - torch.tanh(reach / 0.4)) * (0.1 + 0.9 * soft_held(1.0))
            + grasp
            + 0.025 * soft_gate(grip, 0.01, 0.02).sum(dim=1)
            + 5.0 * progress[:, 0]
        )
        if self._REORIENT:
            reward = (
                reward
                + 10.0 * progress[:, 1]
                + 10.0 * grasp * near * (1.0 - torch.tanh(angle / 0.5))
            )
        elif self._dense_lift:
            prev_x = self.dynamics_view.mujoco_state(previous)
            pq, pv, ppos, _, _ = self._split(prev_x)
            psites, _ = self._sites(pq, pv)
            prev_reach = (psites - ppos[:, None]).norm(dim=2).amax(dim=1)
            prev_dist = (ppos - goal[:, :3]).norm(dim=1)
            f_thumb = grip[:, 3] / (grip[:, 3] + 0.5)
            f_other = grip[:, :3].amax(dim=1) / (grip[:, :3].amax(dim=1) + 0.5)
            reward = (
                reward
                + 10.0 * grasp * near.square()
                + 20.0 * (prev_reach - reach) * (1.0 - grasp.detach())
                + 120.0 * grasp * (prev_dist - distance)
                + 0.5 * f_thumb * f_other
                + 6.0 * grasp * (1.0 - torch.tanh(distance / 0.20))
            )
        else:
            reward = reward + 10.0 * grasp * near.square()
        reward = reward / 30.0

        success = task["success"] | hit
        steps = task["steps"] + 1
        px, py, pz = position.detach().unbind(dim=1)
        abnormal = (speed.detach() > self._limits).any(dim=1)
        terminated = (
            (px < -1.5)
            | (px > 0.5)
            | (py.abs() > 2.0)
            | (pz < 0.3 * (1.0 - stage))
            | (pz > 2.0)
            | abnormal
        )
        truncated = steps >= self.max_episode_steps
        done = terminated | truncated

        if self._isaaclab_reward:
            # The Isaac Lab reward: the same terms with hard conditions. A step
            # makes progress when the object is held and the error beats the
            # record by the full threshold, and only then does the record
            # move. The speed limit is charged on the step it ends the episode,
            # unless the time limit ends it as well.
            grasp = held(0.01).float()
            progress = held(0.1)[:, None] & (error < record - self._threshold)
            best = torch.where(progress, error, record)
            reward = (
                -0.01 * action.square().sum(dim=1)
                - 50.0 * (abnormal & ~truncated)
                + 0.05 * (1.0 - torch.tanh(reach / 0.4)) * (0.1 + 0.9 * held(1.0))
                + grasp
                + 0.1 * (grip > 0.01).float().mean(dim=1)
                + 5.0 * progress[:, 0]
            )
            if self._REORIENT:
                reward = (
                    reward
                    + 10.0 * progress[:, 1]
                    + 10.0 * grasp * near * (1.0 - torch.tanh(angle / 0.5))
                )
            else:
                reward = reward + 10.0 * grasp * near.square()
            reward = reward * self.step_dt

        if not self._replaying:
            self._record_outcomes(task["row"], success, done)
            if not self._checkpointed:
                self._update_weights()

        level = task["level"]
        if not self._evaluation:
            # Finished episodes move their world one level up or down; gravity
            # follows the mean level once a tenth of the way is covered.
            level = (level + done.float() * (2.0 * success.float() - 1.0)).clamp(
                0.0, 10.0
            )
            fraction = level.mean() / 10.0
            stage = torch.where(fraction < 0.1, stage, fraction.expand_as(stage))

        countdown = task["countdown"] - self.step_dt
        renew = (countdown <= 0.0) & ~done
        new_goal, new_countdown = self._command(rng)
        goal = torch.where(renew[:, None], new_goal, goal)
        best = torch.where(renew[:, None], torch.full_like(best, torch.inf), best)
        countdown = torch.where(renew, new_countdown, countdown)

        frame = self._frame(
            q, v, position, quat, site_pos, site_quat, force, action, goal, stage, rng
        )
        next_task = {
            "history": torch.cat((task["history"][:, 1:], frame[:, None]), dim=1),
            "goal": goal,
            "countdown": countdown,
            "best": best,
            "success": success,
            "steps": steps,
            "row": task["row"],
            "level": level,
            "stage": stage,
            "gravity": task["gravity"],
        }
        info: dict[str, Any] = {
            "distance": distance.detach(),
            "angle": angle.detach(),
            "grip": grip.detach().amax(dim=1),
            "level": level,
            "abnormal": abnormal,
            "success": success,
        }
        return reward, terminated, truncated, next_task, info
