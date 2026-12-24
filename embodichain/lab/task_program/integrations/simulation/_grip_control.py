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

"""Resolve gravity load and balanced pad compression for parallel-jaw teams."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import torch

from embodichain.lab.sim.atomic_skills import JointPositionTarget, JointPositionPayload
from embodichain.lab.task_program.runtime.parallel_executor import ParallelSafetyError

from ._wrench_control import _WrenchControl

if TYPE_CHECKING:
    from tensordict import TensorDict
    from embodichain.lab.sim.atomic_skills import (
        PlanningContext,
        ResolvedSkillRequest,
        RuntimeCommandFrame,
    )
    from embodichain.lab.sim.atomic_skills.primitives._team_transport import (
        _LoadSharing,
    )
    from ._avoidance_world import _World

__all__: list[str] = []


def _allocate(
    load: _LoadSharing,
    gravity_n: float,
    limits: np.ndarray | None = None,
    *,
    vertical: np.ndarray | None = None,
) -> np.ndarray | None:
    """Minimize weighted effort subject to vertical force and moment balance.

    Parallel opposing jaw normals cancel locally. Each pair reserves enough
    tangential capacity for its share plus a common per-pad squeeze preload.
    A collinear beam has only two independent balance equations.
    """
    if not np.isfinite(gravity_n) or gravity_n <= 0:
        return None
    points = np.array([c.object_to_eef for c in load.carriers]).reshape(-1, 4, 4)[
        :, :3, 3
    ]
    r = points - np.asarray(load.com_m)
    # Gravity is vertical in the arena. Express that axis in the load
    # frame so roll and pitch moments remain correct for tilted loads.
    if vertical is None:
        vertical = np.array([0.0, 0.0, 1.0])
    matrix = np.vstack((np.ones(len(points)), np.cross(r, vertical).T))
    rhs = np.array([gravity_n, 0.0, 0.0, 0.0])
    weights = np.array([c.weight for c in load.carriers])
    maximum = np.array([c.max_normal_n for c in load.carriers])
    if limits is not None:
        maximum = np.minimum(maximum, limits)
    if np.any(maximum < load.preload_n):
        return None
    capacity = 2 * load.friction * (maximum - load.preload_n) / load.reserve
    if capacity.sum() < gravity_n - 1e-8:
        return None
    # Solve the weighted equality problem once for the usual interior case.
    root = np.sqrt(weights)
    x = root * np.linalg.lstsq(matrix * root, rhs, rcond=1e-10)[0]
    if np.max(np.abs(matrix @ x - rhs)) > 1e-7:
        return None
    if np.any(x < -1e-8) or np.any(x > capacity + 1e-8):
        from scipy.optimize import minimize

        # Remove redundant moment rows before the bounded solve.
        basis, singular, _ = np.linalg.svd(matrix, full_matrices=False)
        projection = basis[:, singular > singular[0] * 1e-10].T
        a, b = projection @ matrix, projection @ rhs
        result = minimize(
            lambda f: 0.5 * np.dot(f, f / weights),
            x.clip(0.0, capacity),
            jac=lambda f: f / weights,
            method="SLSQP",
            bounds=list(zip(np.zeros_like(x), capacity, strict=True)),
            constraints={"type": "eq", "fun": lambda f: a @ f - b, "jac": lambda f: a},
            options={"ftol": 1e-10, "maxiter": 64},
        )
        if not result.success:
            return None
        x = result.x
    if (
        not np.isfinite(x).all()
        or np.max(np.abs(matrix @ x - rhs)) > 1e-7
        or np.any(x < -1e-8)
        or np.any(x > capacity + 1e-8)
    ):
        return None
    return x.clip(0.0, capacity)


def _internal_projector(load: _LoadSharing) -> tuple[np.ndarray, np.ndarray]:
    """Project jaw-axis imbalances onto the zero-net-wrench subspace."""
    poses = np.array([c.object_to_eef for c in load.carriers]).reshape(-1, 4, 4)
    axes = poses[:, :3, 1]
    arms = poses[:, :3, 3] - np.asarray(load.com_m)
    grasp = np.concatenate((axes, np.cross(arms, axes)), axis=1).T
    return axes, np.eye(len(poses)) - np.linalg.pinv(grasp, rcond=1e-8) @ grasp


class _GripControl:
    """One invocation's calibrated grip setpoints and native contact feedback."""

    def __init__(
        self,
        world: _World,
        context: PlanningContext,
        request: ResolvedSkillRequest,
        load: _LoadSharing,
        stroke: torch.Tensor,
    ) -> None:
        from embodichain.lab.sim.sensors.contact.sensor import (
            ArticulationContactFilterCfg,
            ContactSensorCfg,
        )

        self.load = load
        self.targets = []
        specs = []
        entity = request.goal.semantics.entity_id
        for slot in load.slots:
            grasp = request.binding.endpoint(slot, "grasp")
            self.targets.append(grasp.require_target(JointPositionTarget))
            spec = world.payloads.get((grasp.task_state_key, entity))
            if spec is None or len(set(spec.contacts)) != 2 or len(spec.contacts) != 2:
                raise ParallelSafetyError(
                    "Group transport requires two explicit pads per carrier"
                )
            specs.append(spec)
        body = specs[0].body
        links: dict[str, list[str]] = {}
        for spec in specs:
            pads = links.setdefault(spec.robot, [])
            if spec.body != body or set(pads).intersection(spec.contacts):
                raise ParallelSafetyError(
                    "Require distinct pads on a single shared payload"
                )
            pads.extend(spec.contacts)
        sim = world.sim
        uid = f"team_grip_{body}"
        declarations = [
            ArticulationContactFilterCfg(articulation_uid=name, link_name_list=pads)
            for name, pads in links.items()
        ]
        sensor = sim.get_sensor(uid) if uid in sim.get_sensor_uid_list() else None
        if sensor is None:
            sensor = sim.add_sensor(
                ContactSensorCfg(
                    uid=uid,
                    rigid_uid_list=[body],
                    articulation_cfg_list=declarations,
                    max_contacts_per_env=max(64, 32 * len(specs)),
                )
            )
        elif (
            sensor.cfg.rigid_uid_list != [body]
            or [
                (x.articulation_uid, x.link_name_list)
                for x in sensor.cfg.articulation_cfg_list
            ]
            != list(links.items())
            or not sensor.cfg.filter_need_both_actor
        ):
            raise ParallelSafetyError("Incompatible team contact sensor")
        self.axes, self.projector = _internal_projector(load)
        self.body_index = len(world.robots) + list(world.bodies).index(body)
        self.control_dt = context.require_control_dt()
        self.wrists = []
        for spec, slot in zip(specs, load.slots, strict=True):
            target = request.binding.endpoint(slot, "motion").require_target(
                JointPositionTarget
            )
            owner, frame = world._bindings[spec]
            chain = world.chains[owner]
            local = [
                chain.columns.tolist().index(int(j))
                for j in world.columns[list(target.joint_ids)]
            ]
            self.wrists.append((target.control_part, owner, chain, frame, local))
        self.offsets = np.zeros((len(context.env_ids), len(specs)))
        self.bias: dict[str, torch.Tensor] = {}
        self.sensor = sensor
        self.dt = sensor.get_impulse_duration(sim.sim_config.physics_dt)
        self.rows = context.env_ids
        self.body_ids = sensor.get_actor_ids(body)[self.rows]
        self.pad_ids = torch.stack(
            [sensor.get_actor_ids(s.robot, s.contacts) for s in specs], dim=1
        )[self.rows]
        gravity = np.asarray(sim.sim_config.physics_cfg.gravity)
        if not np.allclose(gravity[:2], 0.0) or gravity[2] >= 0:
            raise ValueError("Vertical load sharing requires downward gravity")
        mass = world.bodies[body].get_mass()[self.rows].detach().cpu().tolist()
        self.gravity = gravity
        self.stroke = stroke
        coeffs = np.array([c.stiffness_n_m for c in load.carriers])
        contacts = np.array([c.contact_position_m for c in load.carriers])
        limits = np.minimum(
            (contacts - stroke.detach().cpu().numpy()) * coeffs,
            [c.max_normal_n for c in load.carriers],
        )
        ref = context.last_qpos
        self.wrench = None
        if load.carriers[0].patch_half_extents_m is not None:
            if (
                not sensor.normal_impulse_available
                or not sensor.contact_capabilities.friction
            ):
                raise ParallelSafetyError(
                    "Patch transport requires native normal and tangential impulses"
                )
            self.wrench = _WrenchControl(
                load,
                world.bodies[body],
                self.rows,
                mass,
                limits,
                gravity,
                self.control_dt,
            )
            self.nominal_n = self.wrench.squeeze
            self.support = ref.new_tensor(self.wrench.support)
            self.valid = torch.as_tensor(self.wrench.valid, device=ref.device)
        else:
            vertical = (
                world.bodies[body]
                .get_local_pose(True)[self.rows, 2, :3]
                .detach()
                .cpu()
                .numpy()
            )
            keys = [
                (m, tuple(row), tuple(axis))
                for m, row, axis in zip(mass, limits, vertical, strict=True)
            ]
            solutions = {
                k: _allocate(
                    load,
                    -gravity[2] * k[0],
                    np.asarray(k[1]),
                    vertical=np.asarray(k[2]),
                )
                for k in set(keys)
            }
            self.valid = torch.tensor(
                [solutions[k] is not None for k in keys], device=ref.device
            )
            share = np.stack(
                [
                    solutions[k] if solutions[k] is not None else np.zeros(len(specs))
                    for k in keys
                ]
            )
            self.support = ref.new_tensor(share)
            self.support_kg = share / (-gravity[2])
            points = np.array([c.object_to_eef for c in load.carriers]).reshape(
                -1, 4, 4
            )
            # Normalize by load so the allowed line-of-action error is in
            # metres and is independent of object mass. Failed rows never run.
            self.support_center = (
                share @ (points[:, :3, 3] - np.asarray(load.com_m))
            ) / np.maximum(share.sum(axis=1, keepdims=True), 1e-12)
            self.nominal_n = load.preload_n + load.reserve * share / (2 * load.friction)
        self.maximum_n = limits
        self.desired = ref.new_tensor(self.nominal_n)
        self.limit = ref.new_tensor(self.maximum_n)
        self.stiffness = ref.new_tensor(coeffs)
        self.contact = ref.new_tensor(contacts)
        self.filtered = self.desired.clone()
        self.measured = torch.zeros_like(self.pad_ids, dtype=ref.dtype)
        self.trim = torch.zeros_like(self.desired)
        self.faults = torch.zeros_like(self.rows)
        self.lost = torch.zeros_like(self.valid)

    def commands(self, active: torch.Tensor) -> tuple[torch.Tensor, dict]:
        # On resume the observed arm state already includes the last trim.
        self.offsets.fill(0.0)
        self.bias.clear()
        active &= self.valid & ~self.lost
        return self.contact - self.desired / self.stiffness, {
            **(
                {"wrench": self.wrench.begin(active)} if self.wrench is not None else {}
            ),
            "support_n": self.support.tolist(),
            "normal_target_n": self.desired.tolist(),
            "feasible": self.valid.tolist(),
            "sensor": self.sensor.cfg.uid,
            "admittance_m_ns": self.load.admittance_m_ns,
            "grip_lost": self.lost.tolist(),
            "measurement": (
                "normal_and_friction"
                if self.wrench is not None
                else (
                    "normal"
                    if self.sensor.normal_impulse_available
                    else "total_impulse_magnitude"
                )
            ),
        }

    def supports_path(self, i: int, poses: np.ndarray, *, start: int) -> bool:
        """Reject infeasible sampled load paths before dispatch."""
        if self.wrench is not None:
            return self.wrench.plan(i, poses, start)
        rotation = poses[:, :3, :3]
        com = poses[:, :3, 3] + rotation @ np.asarray(self.load.com_m)
        acceleration = (
            np.diff(np.pad(com, ((1, 1), (0, 0)), mode="edge"), n=2, axis=0)
            / self.control_dt**2
        )
        demand = (acceleration - self.gravity)[:, None, :] * self.support_kg[i, :, None]
        axes = self.axes @ rotation.transpose(0, 2, 1)
        axial = np.sum(demand * axes, axis=-1)
        tangent = np.linalg.norm(demand - axial[..., None] * axes, axis=-1)
        weak = self.nominal_n[i] - np.abs(axial) * 0.5
        strong = self.nominal_n[i] + np.abs(axial) * 0.5
        return bool(
            np.all(tangent <= 2 * self.load.friction * weak + 1e-6)
            and np.all(strong <= self.maximum_n[i] + 1e-6)
            # Allow 10 micrometres of measured pose noise at a replan.
            and np.all(
                np.linalg.norm(rotation[:, :2] @ self.support_center[i], axis=1) <= 1e-5
            )
        )

    def still_touching(self) -> torch.Tensor:
        """Require physical detachment before the final retreat command."""
        self.sensor.update()
        data = self.sensor.get_data()
        a, b = data["user_ids"][self.rows].unbind(-1)
        pad = torch.where(a == self.body_ids, b, torch.where(b == self.body_ids, a, -1))
        hits = (pad[:, :, None, None] == self.pad_ids[:, None]).any(dim=(2, 3))
        return (hits & data["is_valid"][self.rows]).any(
            1
        ) | self.sensor.get_latest_contact_loss_mask()[self.rows]

    def observe(
        self,
        active: torch.Tensor,
        poses: np.ndarray,
        actual: np.ndarray,
        *,
        at_lift: bool,
        index: int,
    ) -> None:
        """Sum pad/body impulses from the latest physics interval in batch."""
        self.sensor.update()
        data = self.sensor.get_data()
        if self.wrench is not None:
            self.measured, invalid, sliding, twists = self.wrench.observe(
                data,
                self.rows,
                self.body_ids,
                self.pad_ids,
                self.dt,
                poses[:, self.body_index],
                index,
                active,
            )
            self.lost |= active & invalid
            self._apply_bias(poses, actual, twists)
        else:
            self._observe_axial(active, poses, actual, data)
        # A jaw pair gets one symmetric correction. Differential commands would
        # translate the payload and fight the other wrists.
        self.filtered.lerp_(self.measured.mean(-1), 0.25)
        self.trim = torch.clamp(0.4 * (self.desired - self.filtered), min=-1.0, max=1.0)
        if self.wrench is None:
            required = self.support[..., None] / (2 * self.load.friction)
        else:
            # Tilted pads support part of the weight through their normal.
            # Only the tangential share consumes friction capacity.
            required = self.wrench.required_normal
        missing = (self.measured < required.clamp_min(0.05)).any(dim=(1, 2))
        overload = (self.measured.amax(-1) > self.limit).any(dim=1)
        fault = missing | overload
        if self.wrench is not None:
            fault |= sliding
        self.faults = torch.where(active & fault, self.faults + 1, 0)
        self.lost |= active & (
            (self.faults >= 3)
            | (missing & at_lift)
            | self.sensor.get_latest_contact_loss_mask()[self.rows]
        )

    def _observe_axial(
        self,
        active: torch.Tensor,
        poses: np.ndarray,
        actual: np.ndarray,
        data: TensorDict,
    ) -> None:
        a, b = data["user_ids"][self.rows].unbind(-1)
        other = torch.where(
            a == self.body_ids, b, torch.where(b == self.body_ids, a, -1)
        )
        pairs = other[:, :, None, None] == self.pad_ids[:, None]
        valid = data["is_valid"][self.rows] & data["impulse_valid"][self.rows]
        values = data["impulse"][self.rows]
        impulses = torch.where(valid & torch.isfinite(values), values.abs(), 0.0)
        forces = pairs * impulses[:, :, None, None] / self.dt
        self.measured = forces.sum(1)
        positions = torch.where(valid[:, :, None], data["position"][self.rows], 0.0)
        centers = torch.einsum("bcnp,bcd->bnpd", forces, positions) / self.measured[
            ..., None
        ].clamp_min(1e-8)
        self._balance(centers, poses, actual, active)

    def _balance(
        self,
        centers: torch.Tensor,
        poses: np.ndarray,
        actual: np.ndarray,
        active: torch.Tensor,
    ) -> None:
        """Relieve opposing wrist forces without commanding an external wrench.

        Infer the direction between pads from the measured centers of pressure.
        A small integrated compliance moves each carrier along its jaw axis.
        Bound the entire correction together to preserve the projection.
        """
        axes = self.axes @ poses[:, self.body_index, :3, :3].transpose(0, 2, 1)
        gap = centers[:, :, 1] - centers[:, :, 0]
        signed = (gap * gap.new_tensor(axes)).sum(-1).sign()
        difference = (self.measured[:, :, 0] - self.measured[:, :, 1]) * signed
        good = active & (self.measured > 0.05).all(dim=(1, 2))
        imbalance = torch.where(good[:, None], difference, 0.0).detach().cpu().numpy()
        internal = imbalance @ self.projector.T
        self.offsets -= self.control_dt * self.load.admittance_m_ns * internal
        self.offsets /= np.maximum(
            1.0, np.max(np.abs(self.offsets), axis=1, keepdims=True) / 0.001
        )
        twists = np.zeros((*self.offsets.shape, 6))
        twists[..., :3] = self.offsets[..., None] * self.axes
        self._apply_bias(poses, actual, twists)

    def _apply_bias(
        self, poses: np.ndarray, actual: np.ndarray, twists: np.ndarray
    ) -> None:
        """Convert object-axis corrections at the TCP to root-frame link twists."""
        import pinocchio as pin

        body = poses[:, self.body_index]
        for j, (part, owner, chain, frame, local) in enumerate(self.wrists):
            delta = np.zeros((len(actual), len(local)))
            for i, q in enumerate(actual):
                if not twists[i, j].any():
                    continue
                pin.computeJointJacobians(chain.model, chain.data, q[chain.columns])
                jac = pin.getFrameJacobian(
                    chain.model, chain.data, frame, pin.LOCAL_WORLD_ALIGNED
                )[:, local]
                root = poses[i, owner]
                rotation = root[:3, :3].T @ body[i, :3, :3]
                velocity, omega = twists[i, j].reshape(2, 3) @ rotation.T
                if self.wrench is not None:
                    point = self.wrench.model.tcp[j] + self.wrench.model.com
                    tcp = rotation @ point + root[:3, :3].T @ (
                        body[i, :3, 3] - root[:3, 3]
                    )
                    link = pin.updateFramePlacement(
                        chain.model, chain.data, frame
                    ).translation
                    velocity += np.cross(omega, link - tcp)
                delta[i] = np.linalg.solve(
                    jac.T @ jac + 1e-5 * np.eye(len(local)),
                    jac.T @ np.r_[velocity, omega],
                )
            self.bias[part] = self.desired.new_tensor(np.clip(delta, -0.006, 0.006))

    def adjust(self, frame: RuntimeCommandFrame) -> RuntimeCommandFrame:
        correction = (
            torch.minimum(self.desired + self.trim, self.limit) - self.desired
        ) / self.stiffness
        by_part = {target.control_part: i for i, target in enumerate(self.targets)}
        commands = []
        for cmd in frame.commands:
            i = by_part.get(cmd.target.control_part)
            if i is not None:
                pos = torch.maximum(
                    self.stroke[:, i, None],
                    cmd.payload.positions - correction[:, i, None],
                )
                cmd = replace(
                    cmd,
                    payload=JointPositionPayload(
                        positions=pos, velocities=cmd.payload.velocities
                    ),
                )
            elif cmd.target.control_part in self.bias:
                pos = cmd.payload.positions + self.bias[cmd.target.control_part]
                cmd = replace(
                    cmd,
                    payload=JointPositionPayload(
                        positions=pos, velocities=cmd.payload.velocities
                    ),
                )
            commands.append(cmd)
        return replace(frame, commands=tuple(commands))
