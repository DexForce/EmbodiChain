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

"""Dual Franka pulls a marked cloth across a static round guide."""

from __future__ import annotations

import json
from copy import copy
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

RUNTIME = Path(os.environ["TRI_NDM"]) / "scripts/gs_world_tabletop/runtime"
sys.path[:0] = [
    str(RUNTIME / "dual-franka-cloth-nmg"),
    str(RUNTIME / "dual-franka-cloth-laydown"),
    str(RUNTIME / "dual-franka-cloth-drape"),
]
from embodichain.lab.sim.diff._newton_soft_contacts import (
    _newton_particle_cylinder_contact_geometry,
)

from dual_policy import DualNMG
from laydown import EdgeScene, State, newton, smoother, torch, wp
from cloth_scene import Dynamics
from drape_scene import TABLE, LX
from table_surface import add_reading_top
from wp_vbd.surface_joint_scene import export_model
from wp_vbd.surface_joint_runtime import SurfaceJointExampleSolver

DEVICE = "cuda:0"
RADIUS = 0.026
LENGTH = 0.58
ROD_Z = TABLE + 0.002
PARTICLE_R = 0.0018
STEPS = 36
REFERENCE = (0.100, 0.003, 0.020)  # pull, elevation, right-minus-left x, meters
DESIRED = (0.138, 0.010, 0.000)


def attach_geometry(candidates, oracle, cylinder, x, points, normals):
    """Put the EmbodiChain particle VJP on the NDM soft snapshot rows."""
    rows = candidates.soft
    selected = torch.where((rows.shape == cylinder) & (rows.feature_size == 1))[0]
    if len(selected) == 0:
        return candidates, 0
    local = rows.ports.local_points
    model = oracle.query_model
    p, n = _newton_particle_cylinder_contact_geometry(
        model,
        x[0, : model.particle_count],
        rows.corners[selected, 0],
        cylinder,
        local[selected, 0],
        rows.normal[selected],
        gap=oracle.pipeline.soft_contact_gap,
    )
    ports = copy(rows.ports)
    ports.local_points = local.index_copy(
        0,
        selected,
        torch.stack((p if points else p.detach(), local[selected, 1]), dim=1),
    )
    soft = copy(rows)
    soft.ports = ports
    soft.normal = rows.normal.index_copy(0, selected, n if normals else n.detach())
    snapshot = copy(candidates)
    snapshot.soft = soft
    snapshot.normal = torch.cat((snapshot.rigid.normal, soft.normal))
    return snapshot, len(selected)


def axial_frame(state, particles):
    """Separate the common symmetry direction along the guide."""
    y = state.x[:, :particles, 1:2]
    delta = torch.nn.functional.pad((y - y.detach()).mean(1, keepdim=True), (1, 1))
    return shift_frame(state, particles, -delta), delta


def shift_frame(state, particles, translation):
    x = torch.cat((state.x[:, :particles] + translation, state.x[:, particles:]), dim=1)
    history = {**state.history, "pin_x_prev": state.history["pin_x_prev"] + translation}
    return State(x, state.q, state.v, state.omega, history)


class RodCloth(EdgeScene):
    def __init__(self, grips):
        self.grips = np.asarray(grips)
        self.nx, self.ny = 12, 10
        self.count = (self.nx + 1) * (self.ny + 1)
        self.dx = np.linspace(0, LX, self.nx + 1)
        self.y = np.linspace(self.grips[0, 1], self.grips[1, 1], self.ny + 1)
        self.triangles = self.make_triangles()
        self.rod_x = float(self.grips[:, 0].mean()) + 0.186
        self.track_gradients = (False, False)
        self.implicit_adjoint = False
        self.transport_guide_axis = False
        self.bridge_calls = []
        self.retries = 0
        Dynamics.__init__(self, hz=90)

    def centers(self, *, rest):
        lead = self.grips[0] + np.linspace(0, 1, self.ny + 1)[:, None] * (
            self.grips[1] - self.grips[0]
        )
        xyz = np.broadcast_to(lead, (self.nx + 1, self.ny + 1, 3)).copy()
        xyz[:, :, 0] += self.dx[:, None]
        if rest:
            xyz[:, :, 2] = self.grips[:, 2].mean()
        else:
            # Build the starting drape in material arc length, then let NDM
            # settle it. Keep a separate flat mesh for the elastic rest pose.
            radius = RADIUS + PARTICLE_R + 0.00045
            floor = TABLE + PARTICLE_R + 0.00045
            crown = ROD_Z + radius
            travel = self.rod_x - lead[:, 0]
            elevated = np.clip(self.dx[:, None] / travel[None, :], 0.0, 1.0)
            xyz[:, :, 2] += elevated * (crown - lead[None, :, 2])
            over = np.maximum(self.dx[:, None] - travel[None, :], 0.0)
            end_angle = np.arccos(np.clip((floor - ROD_Z) / radius, -1, 1))
            angle = np.minimum(over / radius, end_angle)
            on_rod = over > 0
            xyz[:, :, 0] = np.where(
                on_rod,
                self.rod_x
                + radius * np.sin(angle)
                + np.maximum(over - radius * end_angle, 0.0),
                xyz[:, :, 0],
            )
            xyz[:, :, 2] = np.where(
                on_rod, ROD_Z + radius * np.cos(angle), xyz[:, :, 2]
            )
        return xyz.reshape(-1, 3).astype(np.float32)

    def make(self, *, pinned=True, sides=None):
        sides = (0, 1) if sides is None and pinned else tuple(sides or ())
        b = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        b.default_shape_cfg.ke = 1.05e4
        b.default_shape_cfg.kd = 5.0
        b.default_shape_cfg.mu = 0.30
        add_reading_top(b)
        cfg = b.default_shape_cfg.copy()
        cfg.mu = 0.36
        rod = b.add_shape_cylinder(
            -1,
            xform=wp.transform(
                (self.rod_x, 0.0, ROD_Z),
                wp.quat_from_axis_angle(wp.vec3(1, 0, 0), -np.pi / 2),
            ),
            radius=RADIUS,
            half_height=LENGTH / 2,
            cfg=cfg,
            label="Round guide",
            color=(0.72, 0.43, 0.18),
        )
        b.add_cloth_mesh(
            pos=wp.vec3(0),
            rot=wp.quat_identity(),
            scale=1.0,
            vel=wp.vec3(0),
            vertices=self.centers(rest=True).tolist(),
            indices=self.triangles.reshape(-1).tolist(),
            density=0.23,
            tri_ke=325.0,
            tri_ka=325.0,
            tri_kd=0.03,
            edge_ke=0.00024,
            edge_kd=0.000055,
            particle_radius=PARTICLE_R,
            color=(0.12, 0.59, 0.71),
        )
        # Pin only the two corners of the leading edge. Every trailing
        # material point remains free to slide and deform around the rod.
        pins = [0 if side == 0 else self.ny for side in sides]
        for pin in pins:
            b.particle_mass[pin] = 0.0
            b.particle_flags[pin] = 0
        model = b.finalize(device=DEVICE)
        model.soft_contact_ke, model.soft_contact_kd, model.soft_contact_mu = (
            1.05e4,
            5.0,
            0.30,
        )
        scene = export_model(
            model, self.options, "review.cloth_over_rod", newton, self.dt, DEVICE
        )
        scene.metadata.update(
            detection_motion_budget=0.025,
            bounded_motion_forecast_target_only=True,
            compact_numerical_diagnostics=True,
            joint_tree_coarse_modes="scalar_tree_twelve_columns_v307",
            independent_object_motion_modes=True,
            contact_aware_warm_start=True,
            force_aware_material_anticipation=True,
            soft_tangent_support_scale=6.0,
        )
        native = model.state()
        native.particle_q.assign(self.centers(rest=False))
        runtime = SurfaceJointExampleSolver(
            self.network, scene, self.dt, wp, newton, model, native
        )
        runtime.refresh_control(model.control())
        scene.geometry_oracle = runtime.oracle
        return SimpleNamespace(
            runtime=runtime,
            scene=scene,
            start=runtime.read(native),
            edges=sides,
            rod=rod,
            side_ids=torch.tensor(sides, device=DEVICE, dtype=torch.long),
            offset=torch.zeros((len(sides), 3), device=DEVICE, dtype=torch.float64),
        )

    def advance(self, world, state, pin=None, dt=None):
        if pin is not None:
            x = state.x.index_copy(1, world.scene.fixed_particle_ids, pin[None])
            state = State(x, state.q, state.v, state.omega, state.history)
        implicit = (
            self.implicit_adjoint and torch.is_grad_enabled() and state.x.requires_grad
        )
        axial_shift = None
        if implicit and self.transport_guide_axis:
            # Away from the guide's caps, both the table top and support
            # cylinder are invariant under world-y translation.
            if bool(
                (
                    state.x[0, : self.count, 1].detach().abs()
                    < LENGTH / 2 - 2 * PARTICLE_R
                ).all()
            ):
                state, axial_shift = axial_frame(state, self.count)
        with torch.no_grad():
            candidates = world.runtime.oracle.query(state.detach())
        if (
            any(self.track_gradients)
            and torch.is_grad_enabled()
            and state.x.requires_grad
        ):
            candidates, count = attach_geometry(
                candidates,
                world.runtime.oracle,
                world.rod,
                state.x,
                *self.track_gradients,
            )
            self.bridge_calls.append(count)
        world.scene.candidates = candidates
        world.scene.candidate_kind = candidates.relation_kind
        dt = self.dt if dt is None else dt
        if implicit:
            from wp_vbd.accepted_surface_adjoint import accepted_surface_step

            output, info = accepted_surface_step(self.network, world.scene, state, dt)
            if axial_shift is not None:
                output = shift_frame(output, self.count, axial_shift)
            return output, info
        return self.network(world.scene, state, dt, learned=True)

    def contact_frame(self, world, state):
        soft = world.scene.candidates.soft
        points, _, depth = soft.geometry(state, world.scene.body_com, jacobian=False)
        keep = (soft.shape == world.rod) & (depth[0] > 0.0)
        locations = points[0, keep, 0].detach().cpu().numpy()
        normals = soft.normal[keep].detach().cpu().numpy()
        return np.concatenate((locations, normals), axis=1)


class RodRollout:
    def __init__(self, arms: Path, steps: int = STEPS):
        self.policy = DualNMG(arms, device=DEVICE, tracking=0.78)
        self.steps = steps
        with torch.no_grad():
            self.grip = self.policy.pose(self.policy.q0)
        self.d = RodCloth(self.grip.cpu().numpy())
        self.initial = self.d.world.start.clone()
        with torch.no_grad():
            for i in range(9):
                self.initial = self.d.advance_grips(
                    self.d.world, self.initial, self.grip
                )

    def reference(self, theta, u):
        along = smoother(u / 0.78)
        split = theta.new_tensor([-0.5, 0.5]) * theta[2] * along
        x = -theta[0] * along + split
        z = theta[1] * (4 * along * (1 - along))
        z = z + (TABLE + 0.003 - self.grip[:, 2]) * smoother((u - 0.48) / 0.35)
        y = torch.zeros_like(x)
        if len(theta) == 4:
            y = y + theta[3] * smoother((u - 0.56) / 0.39)
        return self.grip + torch.stack((x, y, z), dim=-1)

    def run(self, theta, *, geometry=(False, False), record=False, history=None):
        state = self.initial.clone()
        q, last = self.policy.q0, self.policy.last0
        rows, controls = [], []
        self.d.track_gradients = geometry
        self.d.bridge_calls.clear()
        for i in range(self.steps):
            target = self.reference(theta, (i + 1) / self.steps)
            q, last, action = self.policy.act(target, (q, last, False), i)
            grip = self.policy.pose(q)
            try:
                state = self.d.advance_grips(
                    self.d.world, state, grip, strict=theta.requires_grad
                )
            except RuntimeError as exc:
                raise RuntimeError(
                    f"Rejected rod rollout at step {i+1}/{self.steps}"
                ) from exc
            controls.append(action)
            if history is not None:
                history.append((state.x, state.v))
            if record:
                rows.append(self.frame(self.d.world, state, q, grip, (0.0, 0.0)))
        return state, q, last, controls, rows

    def frame(self, world, state, joints, grips, opening):
        return (
            self.d.canvas(world, state),
            joints.detach().cpu().numpy().copy(),
            grips.detach().cpu().numpy().copy(),
            np.asarray(opening),
            self.d.contact_frame(world, state),
        )

    def summarize(self, state, q, rows):
        cloth = self.d.canvas(self.d.world, state)
        return dict(
            rod_x=self.d.rod_x,
            rod_z=ROD_Z,
            rod_radius=RADIUS,
            rod_length=LENGTH,
            nx=self.d.nx,
            ny=self.d.ny,
            hz=self.d.hz,
            leading_x_m=float(cloth[: self.d.ny + 1, 0].mean()),
            trailing_x_m=float(cloth[-self.d.ny - 1 :, 0].mean()),
            trailing_span_x_mm=float(1000 * np.ptp(cloth[-self.d.ny - 1 :, 0])),
            highest_z_m=float(cloth[:, 2].max()),
            min_final_rod_margin_m=float(self.d.rod_x - RADIUS - cloth[:, 0].max()),
            contact_frames=sum(len(row[-1]) > 0 for row in rows),
            contact_rows=sum(len(row[-1]) for row in rows),
            final_grips_m=self.policy.pose(q).detach().cpu().tolist(),
        )

    @torch.no_grad()
    def replay(self, theta):
        return self.release_rollout(theta, record=True)

    def release_rollout(self, theta, *, geometry=(False, False), record=False):
        state, q, _, _, rows = self.run(theta, geometry=geometry, record=record)
        world = self.d.world
        grip = self.policy.pose(q)
        for _ in range(14):
            state = self.d.advance_grips(world, state, grip, strict=theta.requires_grad)
            if record:
                rows.append(self.frame(world, state, q, grip, (0.0, 0.0)))
        for sides, frames, opening in (((1,), 13, (1.0, 0.0)), ((), 49, (1.0, 1.0))):
            world = self.d.make(sides=sides)
            state = State(state.x, state.q, state.v, state.omega, world.start.history)
            for _ in range(frames):
                state = self.d.advance_grips(
                    world, state, grip, strict=theta.requires_grad
                )
                if record:
                    rows.append(self.frame(world, state, q, grip, opening))
        return state, q, rows


def save(out, model, state, q, rows):
    counts = np.array([len(frame[-1]) for frame in rows], dtype=np.int32)
    offsets = np.r_[0, counts.cumsum()]
    contacts = np.concatenate([frame[-1] for frame in rows], axis=0)
    np.savez_compressed(
        out / "tape.npz",
        cloth=np.asarray([r[0] for r in rows]),
        joint=np.asarray([r[1] for r in rows]),
        grips=np.asarray([r[2] for r in rows]),
        opening=np.asarray([r[3] for r in rows]),
        contacts=contacts,
        contact_offsets=offsets,
        triangles=model.d.triangles,
        initial=model.d.canvas(model.d.world, model.initial),
        final=state.x[0, : model.d.count].detach().cpu().numpy(),
    )
    metrics = model.summarize(state, q, rows)
    (out / "run.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics), flush=True)
