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

"""Import a compiled source scene into EmbodiChain's Newton World."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import mujoco
import newton
import numpy as np
from dexsim.engine.newton_physics.backend_registry import get_newton_backend

from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import NewtonPhysicsCfg, RenderCfg
from embodichain.lab.visualization import VisualizationCfg

if TYPE_CHECKING:
    from ._motion_lab import LiveMotionLab


def _solver_name(label: str) -> str:
    # Newton's MuJoCo serializer uses underscores for hierarchy separators.
    return label.replace("/", "_")


class NativeScene:
    """Step imported MJCF through SimulationManager and expose live source-order state."""

    def __init__(
        self,
        xml: Path,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        dt: float,
        *,
        display: LiveMotionLab | None = None,
    ) -> None:
        self.source_model = model
        self.source_data = data
        self._initial_qpos = data.qpos.copy()
        self._initial_qvel = data.qvel.copy()
        self.dt = dt
        imported = newton.ModelBuilder()
        imported.add_mjcf(
            str(xml),
            ctrl_direct=True,
            parse_visuals=False,
            parse_sites=False,
            convert_3d_hinge_to_ball_joints=False,
        )
        self.sim = SimulationManager(
            SimulationManagerCfg(
                device="cpu",
                headless=True,
                visualization=VisualizationCfg(backend="none"),
                enable_ground_plane=False,
                startup_summary="off",
                num_envs=1,
                render_cfg=(
                    display.render_cfg
                    if display is not None
                    else RenderCfg(renderer="no-render")
                ),
                physics_cfg=NewtonPhysicsCfg(
                    physics_dt=dt,
                    num_substeps=1,
                    use_cuda_graph=False,
                    solver_cfg={
                        "solver_type": "dexuni",
                        "joint_mode": "dynamic",
                        "contact_mode": "auto",
                        "mujoco_joints": tuple(range(imported.joint_count)),
                        "mujoco_options": {
                            "use_mujoco_cpu": True,
                            "solver": mujoco.mjtSolver(model.opt.solver)
                            .name.removeprefix("mjSOL_")
                            .lower(),
                        },
                    },
                ),
            )
        )
        try:
            self.backend = get_newton_backend(self.sim.get_world())
            builder = self.backend.builder
            # The general MJCF reader registers Newton's callbacks, while
            # DexUni owns its separately versioned schema. This fresh import
            # has one world and no index offsets to remap.
            for key in (
                "mujoco:actuator",
                "mujoco:tendon",
                "mujoco:tendon_joint",
                "mujoco:tendon_wrap",
            ):
                if (
                    key in builder.custom_frequencies
                    and key in imported.custom_frequencies
                ):
                    imported.custom_frequencies[key] = builder.custom_frequencies[key]
            key = "mujoco:actuator_trnid"
            authored, destination = (
                imported.custom_attributes[key],
                builder.custom_attributes[key],
            )
            if (authored.dtype, authored.frequency, authored.assignment) != (
                destination.dtype,
                destination.frequency,
                destination.assignment,
            ):
                raise RuntimeError(
                    "The installed DexUni actuator schema is incompatible"
                )
            imported.custom_attributes[key] = replace(
                destination, values=authored.values
            )
            builder.add_world(imported)
            self.joint_labels = tuple(builder.joint_label)
            self.source_joints = self._match_joints(builder.joint_label)
            self._seed_builder(builder)
            if display is not None:
                display.bind(self.sim, model, data)
            self.sim.prepare()
            solver = self.backend.mujoco_solver
            diagnostics = self.backend.get_solver_diagnostics() or {}
            self.dispatch = diagnostics.get("features", {}).get("backend")
            if self.backend.solver_type != "dexuni" or self.dispatch != "pure_mujoco":
                raise RuntimeError(
                    f"DexUni did not dispatch the complete rigid scene: {self.dispatch!r}"
                )
            if solver is None or not solver.use_mujoco_cpu:
                raise RuntimeError("Expected DexUni rigid CPU dispatch")
            self.model, self.data = solver.mj_model, solver.mj_data
            self.control = self.backend.control.mujoco.ctrl
            if self.control.shape != (model.nu,) or self.model.nu != model.nu:
                raise ValueError(
                    f"Scene actuator count differs: source {model.nu}, "
                    f"Newton {self.model.nu}, control {self.control.shape}"
                )
            self._bind_solver(solver)
            self._ctrl_buffer = self.control.numpy()
            self.motor = None
            self.previous_torque = np.zeros(model.nu)
            # A newly compiled solver still has XML qpos0. Seed its internal
            # data from the prepared World before the actor's first read.
            self.reset()
        except BaseException:
            # Record the failure before native World teardown on SDK versions
            # which exit the process when unwinding their last World.
            import traceback

            traceback.print_exc()
            self.close()
            raise

    def _match_joints(self, labels: list[str]) -> tuple[tuple[int, int, str], ...]:
        source = self.source_model
        reverse = {}
        for body in range(1, source.nbody):
            count = source.body_jntnum[body]
            if count == 0:
                continue
            first = source.body_jntadr[body]
            sources = [source.joint(i) for i in range(first, first + count)]
            if count > 1 and any(
                int(joint.type[0]) != int(mujoco.mjtJoint.mjJNT_HINGE)
                for joint in sources
            ):
                raise ValueError("A joint stack must contain only revolute joints")
            suffix = "_".join(joint.name.replace("-", "_") for joint in sources)
            matching = [
                index
                for index, label in enumerate(labels)
                if label.endswith("/" + suffix)
            ]
            if len(matching) != 1:
                raise ValueError(
                    f"Expected one imported joint for {suffix}: {matching}"
                )
            row = matching[0]
            for axis, joint in enumerate(sources):
                name = _solver_name(labels[row])
                if count > 1:
                    name += f"_ang{axis}"
                reverse[joint.id] = (row, axis, name)
        return tuple(reverse[i] for i in range(source.njnt))

    def _seed_builder(self, builder) -> None:
        source = self.source_model
        data = self.source_data
        for i, (row, axis, _) in enumerate(self.source_joints):
            joint = source.joint(i)
            source_q = int(joint.qposadr[0])
            source_v = int(joint.dofadr[0])
            q = int(builder.joint_q_start[row])
            v = int(builder.joint_qd_start[row])
            kind = int(joint.type[0])
            if kind == int(mujoco.mjtJoint.mjJNT_FREE):
                pose = data.qpos[source_q : source_q + 7]
                twist = data.qvel[source_v : source_v + 6].copy()
                rotation = np.empty(9)
                mujoco.mju_quat2Mat(rotation, pose[3:])
                twist[3:] = rotation.reshape(3, 3) @ twist[3:]
                builder.joint_q[q : q + 7] = pose[[0, 1, 2, 4, 5, 6, 3]].tolist()
                builder.joint_qd[v : v + 6] = twist.tolist()
            elif kind in (
                int(mujoco.mjtJoint.mjJNT_HINGE),
                int(mujoco.mjtJoint.mjJNT_SLIDE),
            ):
                builder.joint_q[q + axis] = float(
                    data.qpos[source_q] - source.qpos0[source_q]
                )
                builder.joint_qd[v + axis] = float(data.qvel[source_v])
            else:
                raise ValueError(f"Unsupported source joint type for {joint.name}")

    def _bind_solver(self, solver) -> None:
        dest_q = np.empty(self.source_model.nq, dtype=np.intp)
        dest_v = np.empty(self.source_model.nv, dtype=np.intp)
        mapped_joints = []
        for i, (_, _, name) in enumerate(self.source_joints):
            src = self.source_model.joint(i)
            dst = self.model.joint(name)
            mapped_joints.append(dst.id)
            q, v = (
                (7, 6)
                if int(src.type[0]) == int(mujoco.mjtJoint.mjJNT_FREE)
                else (1, 1)
            )
            dest_q[src.qposadr[0] : src.qposadr[0] + q] = dst.qposadr[0] + np.arange(q)
            dest_v[src.dofadr[0] : src.dofadr[0] + v] = dst.dofadr[0] + np.arange(v)
        self._q, self._v = dest_q, dest_v
        # The loader retains XML actuator order in its direct-control rows.
        solver_to_source = solver.mjc_actuator_to_newton_idx.numpy()
        self._actuator = np.argsort(solver_to_source)
        if not np.array_equal(
            np.sort(solver_to_source), np.arange(self.source_model.nu)
        ):
            raise ValueError(
                "Newton imported a non-direct or unsupported actuator mapping"
            )
        self._motor_joints = self.model.actuator_trnid[self._actuator, 0]
        expected = np.asarray(mapped_joints)[self.source_model.actuator_trnid[:, 0]]
        if not np.array_equal(self._motor_joints, expected):
            raise ValueError(
                "Newton actuator targets do not match the authored joint mapping"
            )
        self._motor_pos = self.model.jnt_qposadr[self._motor_joints]
        self._motor_vel = self.model.jnt_dofadr[self._motor_joints]

    def install_bam(
        self,
        model,
        vin_drop_gain: float,
        min_voltage: float,
        *,
        velocity_scale: np.ndarray | float = 1.0,
        friction_scale: np.ndarray | float = 1.0,
    ) -> None:
        """Attach the source actuator model to Newton's rigid-body state."""
        self.motor = model
        self.vin_drop_gain = vin_drop_gain
        self.min_voltage = min_voltage
        self.velocity_scale = velocity_scale
        self.friction_scale = friction_scale

    def reset(self) -> None:
        """Restore the prepared initial state, including native solver history."""
        self.backend.reset_state(reset_clock=True)
        # The CPU solver normally pushes reset coordinates on its first step.
        # The actor and BAM both need those coordinates before that step.
        self.data.qpos[self._q] = self._initial_qpos
        self.data.qvel[self._v] = self._initial_qvel
        self.data.time = 0.0
        mujoco.mj_forward(self.model, self.data)
        self.previous_torque.fill(0.0)
        self.refresh()

    def _bam_torque(self, target: np.ndarray, motor_dt: float) -> np.ndarray:
        motor = self.motor
        data = self.data
        actuator = motor.actuator
        q = data.qpos[self._motor_pos]
        qvel = data.qvel[self._motor_vel]
        nominal = actuator.vin
        actuator.vin = max(
            nominal - self.vin_drop_gain * np.abs(self.previous_torque).sum(),
            self.min_voltage,
        )
        try:
            scaled_vel = self.velocity_scale * qvel
            command = actuator.compute_control(target, q, scaled_vel, motor_dt)
            torque = actuator.compute_torque(command, True, q, scaled_vel)
        finally:
            actuator.vin = nominal
        self.previous_torque[:] = torque
        external = (
            data.qfrc_constraint[self._motor_vel] - data.qfrc_bias[self._motor_vel]
        )
        friction_constraint = (
            data.efc_type == mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF.value
        )
        friction_ids = data.efc_id[friction_constraint]
        friction_force = data.efc_force[friction_constraint]
        # MuJoCo friction constraints index velocity DOFs, not joints.
        friction = np.bincount(
            friction_ids, weights=friction_force, minlength=self.model.nv
        )
        external -= friction[self._motor_vel]
        frictionloss, damping = motor.compute_frictions(
            data.qfrc_actuator[self._motor_vel], external, qvel
        )
        self.model.dof_frictionloss[self._motor_vel] = (
            self.friction_scale * frictionloss
        )
        self.model.dof_damping[self._motor_vel] = damping
        return torque

    def advance(self, target: np.ndarray, steps: int = 1) -> None:
        """Hold one actuator command across the native physics steps."""
        if self.motor is None:
            control = np.asarray(target, dtype=np.float32)
        else:
            self._ctrl_buffer[:] = self._bam_torque(target, self.dt * steps)
            control = self._ctrl_buffer
        self.control.assign(control)
        self.sim.update(step=steps, render_final_step=False)

    def refresh(self) -> None:
        """Publish a native state to source-order sensors and rendering without integrating it."""
        self.source_data.qpos[:] = self.data.qpos[self._q]
        self.source_data.qvel[:] = self.data.qvel[self._v]
        self.source_data.time = self.data.time
        mujoco.mj_forward(self.source_model, self.source_data)

    def close(self) -> None:
        """Destroy the owning EmbodiChain World."""
        self.sim.destroy(exit_process=False)
        SimulationManager.flush_cleanup_queue()
