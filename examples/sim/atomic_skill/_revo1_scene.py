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

"""Mesh scene, playback and physical checks shared by Revo1 pickup and place."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from embodichain.extensions.robots.brainco.revo1.grasp import revo1_right_hand_cfg
from embodichain.lab.sim import SimulationManager, VisualMaterialCfg
from embodichain.lab.sim.atomic_skills import (
    Affordance,
    AtomicSkillEngine,
    CompiledTrajectory,
    ObjectSemantics,
    SkillInvocation,
)
from embodichain.lab.sim.cfg import RigidBodyPhysicsCfg, RigidObjectCfg
from embodichain.lab.sim.sensors import ArticulationContactFilterCfg, ContactSensorCfg
from embodichain.lab.sim.shapes import CubeCfg, MeshCfg, MeshCollisionCfg
from embodichain.utils.math import matrix_from_quat
from examples.sim.atomic_skill.revo1_gripper import Revo1Gripper
from examples.sim.atomic_skill.support import (
    _compile_demo,
    create_tutorial_simulation,
    prepare_tutorial_scene,
    replay_trajectory,
)

__all__ = ["Revo1Scene"]

_SUPPORT = (0.55, 0.0, 0.18)
_CAMERA = ((1.18, 0.32, 0.56), (0.48, 0.035, 0.30), (0.0, 0.0, 1.0))
# Frame the hand and the lift above the support. Place needs the wider view
# to include the transfer and retreat.
_PICKUP_CAMERA = ((1.03, -0.20, 0.63), (0.55, 0.0, 0.335), (0.0, 0.0, 1.0))


def _scene(sim: SimulationManager, gripper: Revo1Gripper):
    import trimesh

    robot = sim.add_robot(gripper.robot_cfg)

    x, y, z = _SUPPORT
    mesh = trimesh.Trimesh(gripper.mesh_vertices, gripper.mesh_triangles, process=False)
    # Position the mesh origin so its bounds rest on the support, even when
    # the mesh is exported in a frame away from its geometric center.
    origin = np.array([x, y, z]) - np.r_[mesh.bounds.mean(0)[:2], mesh.bounds[0, 2]]
    collision = (
        MeshCollisionCfg()
        if mesh.is_convex
        else MeshCollisionCfg(
            approximation="convex_decomposition", max_hulls=16, acd_method="coacd"
        )
    )
    table_size = [0.16, 0.44, 0.05]
    table_center = [x, y + 0.06, z - 0.025]
    support = sim.add_rigid_object(
        RigidObjectCfg(
            uid="table",
            shape=CubeCfg(size=table_size),
            init_pos=table_center,
            body_type="kinematic",
        )
    )
    obj = sim.add_rigid_object(
        RigidObjectCfg(
            uid="object",
            shape=MeshCfg(
                vertices=gripper.mesh_vertices,
                triangles=gripper.mesh_triangles,
                collision=collision,
                visual_material=VisualMaterialCfg(
                    uid="object_orange",
                    base_color=[1.0, 0.32, 0.035, 1.0],
                    roughness=0.55,
                ),
            ),
            init_pos=(origin + [0.0, 0.0, 0.001]).tolist(),
            attrs=RigidBodyPhysicsCfg.from_dict(
                {
                    "mass_props": {"mass": 0.1},
                    # Resolve small rolling contacts after release.
                    "rigid_props": {
                        "min_position_iters": 16,
                        "min_velocity_iters": 4,
                        "angular_damping": 0.2,
                        "linear_damping": 0.2,
                    },
                    "material_props": {"static_friction": 0.8, "dynamic_friction": 0.8},
                }
            ),
        )
    )
    sensor = sim.add_sensor(
        ContactSensorCfg(
            uid="contacts",
            rigid_uid_list=[obj.uid, support.uid],
            articulation_cfg_list=[
                ArticulationContactFilterCfg(
                    articulation_uid=robot.uid, link_name_list=[]
                )
            ],
            filter_need_both_actor=True,
            max_contacts_per_env=256,
        )
    )
    sim.prepare()
    return (
        robot,
        obj,
        sensor,
        origin,
        dict(table_z=z, table_center=table_center, table_size=table_size),
    )


class Revo1Scene:
    """Set up a supported mesh and verify the motion during playback."""

    def __init__(
        self,
        args: argparse.Namespace,
        gripper: Revo1Gripper,
        *,
        pre_grasp_distance: float,
    ) -> None:
        self.args = args
        self.out = Path(getattr(args, "output_dir", f"/tmp/atomic-skill/{args.skill}"))
        self.out.mkdir(parents=True, exist_ok=True)
        self.sim = create_tutorial_simulation(args, default_num_substeps=4)
        self.gripper = gripper
        robot, obj, sensor, origin, self.table = _scene(self.sim, gripper)
        self.robot, self.obj, self.sensor = robot, obj, sensor
        self.obj_semantics = ObjectSemantics(Affordance(), {}, obj.uid, label="object")
        arm_ids = robot.get_joint_ids("arm")
        self.driven = arm_ids + robot.get_joint_ids("eef")
        hand = revo1_right_hand_cfg()
        self.obj_id = sensor.get_actor_ids(obj.uid)
        self.table_id = sensor.get_actor_ids("table")
        self.groups = [
            sensor.get_actor_ids(robot.uid, group) for group in hand.contact_groups
        ]
        self.trace = []
        self.phases = []
        self.place_target = origin.copy()
        # The robot preset already contains the pregrasp, including mimic joints.
        q = robot.get_qpos().clone()
        pre = q.new_tensor(gripper.object_from_tcp)
        pre[:3, 3] += q.new_tensor(origin) - pre_grasp_distance * pre[:3, 2]
        ok, start = robot.compute_ik(pre[None], joint_seed=q[:, arm_ids], name="arm")
        if not bool(ok.all()):
            raise RuntimeError("Pregrasp is outside the arm workspace")
        q[:, arm_ids] = start
        robot.set_state(qpos=q, clear_dynamics=True)
        robot.set_qpos(q[:, self.driven], joint_ids=self.driven)
        self.sim.update(step=40)
        self.start = obj.get_local_pose(to_matrix=True)[0].clone()
        sensor.reset()
        self.sim.disable_gizmo(robot.uid)

    def release_pose(self, offset_y: float) -> torch.Tensor:
        """Map the supported object pose to the palm using the measured grip."""
        self.place_target[1] = float(self.start[1, 3]) + offset_y
        # The mesh minimum already sets the resting height. An extra vertical
        # offset can leave the object unsupported when the fingers open.
        release = self.start.new_tensor(self.gripper.measured_object_from_tcp)
        release[:3, 3] += release.new_tensor(self.place_target)
        return release

    @staticmethod
    def retreat_pose(release: torch.Tensor) -> torch.Tensor:
        """Back out along palm Z while clearing the table edge."""
        retreat = release.clone()
        retreat[:3, 3] -= 0.08 * release[:3, 2]
        retreat[2, 3] += 0.03
        return retreat

    def execute(self, engine: AtomicSkillEngine, *skills: SkillInvocation) -> None:
        """Compile once and stop playback on failed physical checks."""
        run = getattr(self.args, "run", None)
        try:
            context = engine.initial_context(control_dt=self.sim.sim_config.physics_dt)
            compiled = _compile_demo(engine, self.args, skills, context)
            if not bool(compiled.plan_success.all()):
                raise RuntimeError(
                    f"Could not plan {self.args.skill} for candidate {self.gripper.candidate_id}"
                )
            wait = self._play(compiled)
            phase = "hold" if self.args.skill == "pickup" else "settle"
            for _ in range(120):
                self.sim.update(step=1)
                self._record(phase, self.robot.get_qpos(target=True))
            self._save()
            result = _verify(self.out, self.args.skill)
        except Exception as exc:
            if self.trace:
                self._save()
            self._report({"success": False, "reason": str(exc)}, run)
            raise
        self._report(result, run)
        if not result["success"]:
            raise RuntimeError(
                f"Physical checks failed. See {self.out / 'result.json'}"
            )
        if wait:
            self.sim.wait_for_input("Press Enter to exit...")

    def _play(self, compiled: CompiledTrajectory) -> bool:
        path = compiled.trajectory
        phases = []
        for plan in compiled.skill_plans:
            for segment in plan.segments:
                phases.extend(
                    [f"{plan.skill_id}.{segment.name}"] * segment.waypoint_count
                )
        if len(phases) != path.waypoint_count:
            raise ValueError("Skill phases must cover the complete trajectory.")
        lifted = compiled.segment(0, "lift").stop - 1
        released = (
            compiled.segment(1, "release").stop - 1
            if self.args.skill == "place"
            else None
        )

        last_step = self.sim.physics_step_index

        def observe(i: int, count: int) -> None:
            nonlocal last_step
            # Adjacent skills share their endpoint at zero elapsed time.
            # Count each physical measurement once, including at these joins.
            if self.sim.physics_step_index != last_step:
                self._record(phases[i], path.positions[:, i])
                last_step = self.sim.physics_step_index
            contacts = self.trace[-1][-1]
            if i == lifted:
                height = float(self.trace[-1][1][2, 3] - self.start[2, 3])
                if (
                    height < 0.06
                    or not bool(contacts[:2].all())
                    or bool(contacts[3:].any())
                ):
                    raise RuntimeError(
                        "Object did not lift with opposing finger contact"
                    )
            elif i == released:
                if not bool(contacts[3]) or bool(contacts[[2, 4, 5]].any()):
                    raise RuntimeError("The object was not released onto the support")

        wait = prepare_tutorial_scene(
            self.sim, self.args, "Press Enter to grasp the object..."
        )
        if self.sim.viewer is not None:
            self.sim.viewer.set_look_at(
                *(np.asarray(v, dtype=np.float32) for v in _CAMERA)
            )

        replay_trajectory(
            self.sim,
            self.robot,
            path,
            self.args,
            compiled=compiled,
            video_prefix=f"revo1_{self.args.skill}",
            hold_steps=1,
            hold_sim_steps=1,
            record_fps=50,
            look_at=_PICKUP_CAMERA if self.args.skill == "pickup" else _CAMERA,
            on_trajectory_step=observe,
        )
        return wait

    def _report(self, result, run):
        if "place.release" in self.phases:
            # Preserve the transport evidence even if a later release check aborts.
            result["pre_release"] = _pre_release(self.out, self.gripper.mesh_vertices)
        text = json.dumps(result, indent=2, allow_nan=False)
        (self.out / "result.json").write_text(text + "\n")
        print(text, flush=True)
        if run is not None:
            for record in run.replays:
                record.update(
                    measured_task_success=result["success"],
                    candidate_id=self.gripper.candidate_id,
                    result_path=str(self.out / "result.json"),
                )
                run.write_replay(record)

    def _record(self, phase, q):
        self.sensor.update()
        data = self.sensor.get_data()
        a, b = data["user_ids"].unbind(-1)
        measured = data["impulse_valid"] & torch.isfinite(data["impulse"])
        valid = data["is_valid"] & measured & (data["impulse"] > 0)
        missing = self.sensor.get_latest_contact_loss_mask() | (
            data["is_valid"] & ~measured
        ).any(1)
        other = torch.where(a == self.obj_id, b, torch.where(b == self.obj_id, a, -1))
        on_table = (other == self.table_id) & valid
        robot_table = valid & ((a == self.table_id) | (b == self.table_id)) & ~on_table
        groups = [
            ((other[:, :, None] == ids[:, None, :]) & valid[:, :, None]).any((1, 2))
            for ids in self.groups
        ]
        touching = valid & ((a == self.obj_id) | (b == self.obj_id)) & ~on_table
        evidence = torch.stack(
            [*groups, touching.any(1), on_table.any(1), robot_table.any(1), missing],
            dim=1,
        )
        self.phases.append(phase)
        self.trace.append(
            (
                self.robot.body_data.body_link_pose[0].clone(),
                self.obj.get_local_pose(to_matrix=True)[0].clone(),
                self.robot.get_qpos()[0].clone(),
                q[0, self.driven].clone(),
                evidence[0],
            )
        )

    def _save(self) -> None:
        """Write measured frames separately from controller targets."""
        link, obj, q, targets, contact = [
            torch.stack(items) for items in zip(*self.trace)
        ]
        pose = torch.eye(4, device=link.device).expand(*link.shape[:2], 4, 4).clone()
        pose[:, :, :3, :3] = matrix_from_quat(link[:, :, 3:])
        pose[:, :, :3, 3] = link[:, :, :3]
        np.savez_compressed(
            self.out / "trajectory.npz",
            world_from_link=pose.cpu().numpy(),
            link_names=self.robot.link_names,
            world_from_object=obj.cpu().numpy(),
            dt_s=self.sim.sim_config.physics_dt,
            phase=self.phases,
            robot_urdf=str(self.robot.cfg.fpath),
            qpos=q.cpu().numpy(),
            targets=targets.cpu().numpy(),
            joint_names=self.robot.joint_names,
            driven_joint_ids=self.driven,
            contacts=contact.cpu().numpy(),
            contact_names=[
                "thumb",
                "fingers",
                "robot_object",
                "object_table",
                "robot_table",
                "missing",
            ],
            candidate_id=self.gripper.candidate_id,
            object_from_tcp=self.gripper.object_from_tcp,
            hand_joint_names=self.gripper.joint_names,
            pregrasp_qpos=self.gripper.pregrasp_qpos,
            contact_qpos=self.gripper.contact_qpos,
            target_qpos=self.gripper.target_qpos,
            place_target=self.place_target,
            **self.table,
        )


def _pre_release(out: Path, vertices: np.ndarray) -> dict:
    """Measure transport through the last sample before opening the hand."""
    with np.load(out / "trajectory.npz", allow_pickle=False) as data:
        phases = data["phase"]
        carry = phases == "place.approach"
        if not carry.any():
            return {"complete_evidence": False}
        contacts = data["contacts"][carry]
        thumb, fingers, touching, table, robot_table, missing = contacts.T
        poses = data["world_from_object"][carry]
        if not np.isfinite(poses).all():
            return {"complete_evidence": False}
        pose = poses[-1]
        # Use the transformed mesh minimum. A tilted object's origin can sit
        # above the requested height even when one edge is on the table.
        bottom = (vertices @ pose[2, :3]).min() + pose[2, 3]
        xy_error = np.linalg.norm(pose[:2, 3] - data["place_target"][:2])
        return dict(
            complete_evidence=not missing.any(),
            carry_frames=len(touching),
            opposing_contact_frames=int((thumb & fingers & ~missing).sum()),
            unsupported_loss_frames=int((~touching & ~table & ~missing).sum()),
            robot_table_frames=int(robot_table.sum()),
            supported=bool(table[-1]),
            mesh_gap_mm=float((bottom - data["table_z"]) * 1000),
            xy_error_mm=float(xy_error * 1000),
            tilt_deg=float(np.degrees(np.arccos(np.clip(pose[2, 2], -1, 1)))),
        )


def _verify(out: Path, skill: str) -> dict:
    """Require a supported start and a held lift or stable hands-off finish."""
    with np.load(out / "trajectory.npz", allow_pickle=False) as data:
        obj, phases = data["world_from_object"], data["phase"]
        thumb, fingers, touching, table, robot_table, missing = data["contacts"].T
        lift = np.flatnonzero(phases == "pick_up.lift")[-1]
        xyz = obj[:, :3, 3]
        lift_m = xyz[lift, 2] - xyz[0, 2]
        checks = {
            "complete_evidence": not missing.any()
            and np.isfinite(obj).all()
            and np.isfinite(data["qpos"]).all(),
            "robot_clear_of_table": not robot_table.any(),
            "supported_start": table[0] and not touching[0],
            "lift": lift_m >= 0.06
            and thumb[lift]
            and fingers[lift]
            and not table[lift],
        }
        dt = float(data["dt_s"])
        result = dict(
            skill=skill,
            candidate_id=int(data["candidate_id"]),
            frames=len(obj),
            dt_s=dt,
            start_m=xyz[0].tolist(),
            end_m=xyz[-1].tolist(),
            lift_mm=float(lift_m * 1000),
            robot_table_frames=int(robot_table.sum()),
        )
        if skill == "pickup":
            held = phases == "hold"
            height = xyz[held, 2] - xyz[0, 2]
            checks["hold"] = (thumb & fingers & ~table)[
                held
            ].all() and height.min() >= 0.06
            result.update(
                hold_s=float(held.sum() * dt),
                min_hold_lift_mm=float(height.min() * 1000),
            )
        else:
            release = np.flatnonzero(phases == "place.release")[0]
            supported = np.flatnonzero(table[lift : release + 1])
            touchdown = lift + int(supported[0]) if len(supported) else release
            tail = phases == "settle"
            target = data["place_target"]
            xy_error = np.linalg.norm(xyz[:, :2] - target[:2], axis=1)
            tilt = np.rad2deg(np.arccos(np.clip(obj[:, 2, 2], -1, 1)))
            drift = np.linalg.norm(xyz[tail] - xyz[-1], axis=1)
            checks.update(
                carry=touching[lift:touchdown].all() and xy_error[touchdown] < 0.01,
                release=not touching[tail].any() and table[tail].all(),
                placement=xy_error[tail].max() < 0.01
                and abs(xyz[tail, 2] - target[2]).max() < 0.002,
                upright_and_still=tilt[tail].max() < 5 and drift.max() < 0.001,
            )
            result.update(
                target_m=target.tolist(),
                travel_mm=float(np.linalg.norm(xyz[-1, :2] - xyz[0, :2]) * 1000),
                xy_error_mm=float(xy_error[-1] * 1000),
                tilt_deg=float(tilt[-1]),
                settle_s=float(tail.sum() * dt),
                max_settle_drift_mm=float(drift.max() * 1000),
            )
        return dict(
            success=all(checks.values()),
            checks={k: bool(v) for k, v in checks.items()},
            **result,
        )
