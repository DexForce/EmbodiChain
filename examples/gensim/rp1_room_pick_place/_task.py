# ----------------------------------------------------------------------------
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------
"""Replay the H1 parallel-jaw geometry on RP1 with its pinned PartyMimic actor."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from hashlib import file_digest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from embodichain.extensions.models.policy.partymimic import (
    PartyMimicPolicy,
    PartyMimicState,
    sparse5_window,
)
from embodichain.utils import configclass
from embodichain.extensions.playground.scenarios.partymimic._reference import (
    Reference,
    make_reference,
)
from embodichain.extensions.playground.scenarios.partymimic._scene import write_mjcf

from ._scene_inputs import CONTROL_DT, object_parts, smooth, table_geom

ARMS = (
    "shoulder_pitch",
    "shoulder_roll",
    "shoulder_yaw",
    "elbow",
    "wrist_roll",
    "wrist_yaw",
    "wrist_pitch",
)

PHYSICS_DT = 0.002
POLICY_DIGEST = "aa30fd54a1a2601aa9e4c9b6e81fb4700cac2810a00f5e133c1710c8f2213688"
RP1_ASSET_REVISION = "47f1f97d3c41b437c695d65d813e4412afdf19f1"
TORSO_SHA256 = "49884688768d95db6031cb81c0b8f29a8c834a36d87266b9c7cd8a116ffdd351"


def num(x):
    return " ".join(f"{v:.11g}" for v in x)


def add_stock_jaw(xml, wrist, h1_wrist, letter, offset):
    mount = ET.SubElement(wrist, "body", name=f"{letter}_h1_mount", pos=num(offset))
    mount.append(deepcopy(h1_wrist.find(f'geom[@name="{letter}_gripper_base"]')))
    ref_site = h1_wrist.find(f'site[@name="{letter}_grasp"]')
    if ref_site is not None:
        mount.append(deepcopy(ref_site))
    act = xml.find("actuator")
    for digit in ("plus", "minus"):
        name = f"{letter}_jaw_{digit}"
        part = deepcopy(h1_wrist.find(f'body[@name="{name}"]'))
        mount.append(part)
        joint = f"{letter}_slide_{digit}"
        # The original H1 GripperDrive uses the same position-damping law and effort cap.
        ET.SubElement(
            act,
            "position",
            name=joint,
            joint=joint,
            kp="1600",
            kv="7",
            ctrllimited="true",
            ctrlrange="0 .062",
            forcelimited="true",
            forcerange="-45 45",
        )


def assemble(
    layout: dict, policy: PartyMimicPolicy, robot: Path, physics_dt: float, assets: Path
) -> tuple[str, str, Reference]:
    ref = make_reference("walk", robot, policy)
    with TemporaryDirectory(prefix="rp1-jaw-model-") as tmp:
        path = Path(tmp) / "robot.xml"
        write_mjcf(robot, path, "walk", ref, policy, payload_kg=0.0, hand_model="proxy")
        xml = ET.parse(path).getroot()
    h1 = ET.parse(assets / "configs" / "grippers.xml").getroot()
    options = xml.find("option")
    options.attrib.update(
        timestep=str(physics_dt),
        cone="elliptic",
        impratio="10",
        noslip_iterations="2",
        ls_iterations="50",
    )
    world = xml.find("worldbody")
    for side, letter, off in (
        ("right", "r", [0.066, 0.02781, -0.00007]),
        ("left", "l", [0.066, -0.02792, -0.00041]),
    ):
        wrist = world.find(f'.//body[@name="{side}_wrist_pitch_link"]')
        for g in list(wrist.findall("geom")):
            if g.get("class") == "visual" and g.get("type") in ("box", "capsule"):
                wrist.remove(g)
        add_stock_jaw(
            xml, wrist, h1.find(f'.//body[@name="{letter}_wrist_z_link"]'), letter, off
        )
    # The PartyMimic source uses relative mesh files under its own meshdir.
    # Make mesh paths unambiguous for the previously authored prop colliders.
    compiler = xml.find("compiler")
    meshdir = Path(compiler.get("meshdir"))
    torso_mesh = robot.parent / "meshes/waist_yaw_link.STL"
    with torso_mesh.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != TORSO_SHA256:
            raise ValueError(f"Unexpected RP1 torso mesh at {torso_mesh}")
    torso = xml.find("asset/mesh[@file='meshes/waist_yaw_link.STL']")
    torso.set("name", "waist_yaw_link")
    torso.set("file", str(torso_mesh))
    for mesh in xml.findall("asset/mesh"):
        raw = Path(mesh.attrib["file"])
        mesh.set("file", str((meshdir / raw).resolve()))
    compiler.attrib.pop("meshdir", None)
    table_geom(world, "dining", layout["layout"]["table"])
    table_geom(world, "coffee", layout["layout"]["extra_tables"]["table2"])
    for key, box in layout["colliders"].items():
        table_geom(world, key, box)
    object_parts(xml, world, layout, "object", "target", assets)
    object_parts(xml, world, layout, "receptacle", "container", assets)
    xml.set("model", "RP1_H1_Parallel_Jaw")
    render_xml = ET.tostring(xml, encoding="unicode")
    # Contact replay does not need color-only meshes. Link inertias are already explicit.
    for body in world.iter("body"):
        if body.find("inertial") is None:
            continue
        for g in list(body.findall("geom")):
            if g.get("class") == "visual" and "mesh" in g.attrib:
                body.remove(g)
    used = {g.get("mesh") for g in world.iter("geom") if g.get("mesh")}
    for mesh in list(xml.findall("asset/mesh")):
        if mesh.get("name", Path(mesh.attrib["file"]).stem) not in used:
            xml.find("asset").remove(mesh)
    return render_xml, ET.tostring(xml, encoding="unicode"), ref


@configclass
class Settings:
    stance_x: float = 0.49
    stance_y: float = 2.455
    stance_yaw: float = 90.0
    grip_yaw: float = 0.0
    grip_height_offset: float = 0.0
    palm_depth_offset: float = 0.0
    stiffness: float = 275.0
    damping: float = 10.0
    sync_history: bool = True
    approach_steps: int = 108
    close_steps: int = 36
    grip_settle_steps: int = 42
    lift_steps: int = 60
    accept_steps: int = 43
    fruit_top: bool = True
    safe_ready: bool = False
    vertical_carton: bool = False
    physics_dt: float = PHYSICS_DT
    carry_solver: str = "h1"


class JawTask:
    def __init__(
        self,
        case: str,
        s: Settings,
        layout: dict,
        actor_path: Path,
        robot: Path,
        assets: Path,
    ) -> None:
        self.case = case
        self.s = s
        with actor_path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != POLICY_DIGEST:
                raise ValueError(f"Unexpected PartyMimic actor at {actor_path}")
        self.policy = actor = PartyMimicPolicy.from_onnx(actor_path)
        self.layout = layout
        self.xml, xml, self.ref = assemble(layout, actor, robot, s.physics_dt, assets)
        self.model = m = mujoco.MjModel.from_xml_string(xml)
        self.data = d = mujoco.MjData(m)
        self.fk = mujoco.MjData(m)
        self.ids = np.array([m.body(n).id for n in actor.keypoint_names])
        self.mount = m.body("r_h1_mount").id
        self.wrist = m.body("right_wrist_pitch_link").id
        self.mount_local_p = m.body_pos[self.mount].copy()
        self.mount_local_R = Rotation.from_quat(
            m.body_quat[self.mount], scalar_first=True
        ).as_matrix()
        self.object = m.body("object").id
        self.bin = m.body("receptacle").id
        self.body_q = np.array([m.joint(n).qposadr[0] for n in actor.joint_names])
        self.body_v = np.array([m.joint(n).dofadr[0] for n in actor.joint_names])
        self.body_ctrl = np.array([m.actuator(n).id for n in actor.joint_names])
        self.arm_names = [f"right_{n}_joint" for n in ARMS]
        self.arm_slots = np.array([actor.joint_names.index(n) for n in self.arm_names])
        self.arm_act = self.body_ctrl[self.arm_slots]
        self.arm_joints = np.array([m.joint(n).id for n in self.arm_names])
        self.arm_q = m.jnt_qposadr[self.arm_joints]
        self.arm_v = m.jnt_dofadr[self.arm_joints]
        self.native_arm_gain = m.actuator_gainprm[self.arm_act, 0].copy()
        self.native_arm_damping = -m.actuator_biasprm[self.arm_act, 2].copy()
        rail_names = [f"{s}_slide_{b}" for s in ("l", "r") for b in ("plus", "minus")]
        self.jaw_ctrl = np.array([m.actuator(k).id for k in rail_names])
        self.jaw_q = np.array([m.joint(k).qposadr[0] for k in rail_names])
        self.pads = {m.geom("r_pad_plus").id: 0, m.geom("r_pad_minus").id: 1}
        self.tableids = {m.geom(k).id for k in ("coffee", "dining", "floor")}
        self.coffee = m.geom("coffee").id
        self.omega = np.zeros(6)
        self.force_scratch = np.zeros(6)
        self.parts = {b: self.vertices(b) for b in (self.object, self.bin)}
        self.qref = self.initial()
        self.trace = []
        self.phases = []
        self.log = []
        self.arm_goal = self.qref[self.arm_q].copy()
        self.last_pose = None
        self.stats = []
        self.force_avg = np.zeros(2)
        assert m.nu == 32 and m.neq == 0
        self.physics_substeps = round(CONTROL_DT / m.opt.timestep)
        assert abs(self.physics_substeps * m.opt.timestep - CONTROL_DT) < 1.0e-7

    def vertices(self, b):
        m = self.model
        points = []
        for g in np.flatnonzero(m.geom_bodyid == b):
            mesh = m.geom_dataid[g]
            start = m.mesh_vertadr[mesh]
            v = m.mesh_vert[start : start + m.mesh_vertnum[mesh]]
            points.append(
                Rotation.from_quat(m.geom_quat[g], scalar_first=True).apply(v)
                + m.geom_pos[g]
            )
        return np.vstack(points)

    def initial(self):
        m = self.model
        q = m.qpos0.copy()
        s = self.s
        q[:3] = [s.stance_x, s.stance_y, self.ref.poses[0, 0, 2]]
        q[3:7] = Rotation.from_euler("z", s.stance_yaw, degrees=True).as_quat(
            scalar_first=True
        )
        q[self.body_q] = self.ref.initial_joints
        # Keep the spare gripper open beside the chest and away from the pickup.
        q[self.jaw_q] = 0.057
        return q

    def set_carry_solver(self):
        name = self.s.carry_solver
        if name == "h1":
            return
        opt = self.model.opt
        if name == "soft":
            opt.timestep = 0.004
            opt.impratio = 2
            opt.noslip_iterations = 3
        else:
            raise ValueError(f"Unknown transport solver {name}")
        self.physics_substeps = round(CONTROL_DT / opt.timestep)

    def keys(self, q):
        self.fk.qpos[:] = q
        mujoco.mj_kinematics(self.model, self.fk)
        return np.c_[self.fk.xpos[self.ids], self.fk.xquat[self.ids][:, [1, 2, 3, 0]]]

    def ik(self, q, point, rot, budget=15, reg=0.009):
        d = self.fk
        d.qpos[:] = q
        ix = self.arm_q
        seed = q[ix].copy()
        lo, hi = self.model.jnt_range[self.arm_joints].T

        def residual(x):
            d.qpos[ix] = x
            mujoco.mj_kinematics(self.model, d)
            dp = d.xpos[self.mount] - point
            dr = Rotation.from_matrix(
                rot @ d.xmat[self.mount].reshape(3, 3).T
            ).as_rotvec()
            return np.r_[dp, 0.095 * dr, reg * (x - seed)]

        fit = least_squares(
            residual,
            np.clip(seed, lo + 1.0e-8, hi - 1.0e-8),
            bounds=(lo, hi),
            max_nfev=budget,
            ftol=2.0e-6,
        )
        error = residual(fit.x)
        return (
            d.qpos.copy(),
            float(np.linalg.norm(error[:3])),
            float(np.linalg.norm(error[3:6]) / 0.095),
        )

    def actor_state(self):
        m, d = self.model, self.data
        mujoco.mj_objectVelocity(
            m, d, mujoco.mjtObj.mjOBJ_BODY, self.ids[0], self.omega, 0
        )
        return PartyMimicState(
            d.qpos[self.body_q],
            d.qvel[self.body_v],
            d.qpos[[4, 5, 6, 3]],
            self.omega[:3].copy(),
        )

    def contact(self):
        m, d = self.model, self.data
        force = np.zeros(2)
        support = False
        in_bin = False
        bin_support = False
        for i, entry in enumerate(d.contact):
            if (
                entry.efc_address < 0
                or entry.geom1 < 0
                or entry.geom2 < 0
                or entry.dist > 0.004
            ):
                continue
            for a, b in ((entry.geom1, entry.geom2), (entry.geom2, entry.geom1)):
                shape = m.geom_bodyid[a]
                if shape == self.object:
                    if b in self.pads:
                        mujoco.mj_contactForce(m, d, i, self.force_scratch)
                        force[self.pads[b]] += max(0.0, self.force_scratch[0])
                    support |= b in self.tableids
                    in_bin |= m.geom_bodyid[b] == self.bin
                if shape == self.bin and b == self.coffee:
                    bin_support = True
        return force, support, in_bin, bin_support

    def pose_goal(self):
        cfg = self.layout["layout"]["objects"]["target"]["pose"]
        p = np.asarray(cfg["position"])
        R = Rotation.from_quat(cfg["quaternion"], scalar_first=True).as_matrix()
        grasp = self.layout["grasp_reference"]
        rel, rot, frame = (
            np.asarray(grasp["position"]),
            np.asarray(grasp["rotation"]),
            grasp["tick"],
        )
        if self.case == "apple-bowl" and self.s.fruit_top:
            point = p + [0.0, 0.0, 0.114]
            orientation = np.array(
                [[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]]
            )
        elif self.case == "juice-basket" and self.s.vertical_carton:
            point = p + [0.0, 0.0, 0.165]
            orientation = np.array(
                [[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]]
            )
        else:
            point = p + R @ rel
            orientation = R @ rot
        spin = Rotation.from_euler("z", self.s.grip_yaw, degrees=True).as_matrix()
        point = p + spin @ (point - p) + [0.0, 0.0, self.s.grip_height_offset]
        orientation = spin @ orientation
        point += orientation[:, 0] * self.s.palm_depth_offset
        return point, orientation, frame

    def set_arm(self, weight):
        gain = (1.0 - weight) * self.native_arm_gain + weight * self.s.stiffness
        damp = (1.0 - weight) * self.native_arm_damping + weight * self.s.damping
        m = self.model
        m.actuator_gainprm[self.arm_act, 0] = gain
        m.actuator_biasprm[self.arm_act, 1] = -gain
        m.actuator_biasprm[self.arm_act, 2] = -damp

    def reference_wrist(self, seq, point, rot):
        wrist_R = rot @ self.mount_local_R.T
        seq[3, :3] = point - wrist_R @ self.mount_local_p
        seq[3, 3:] = Rotation.from_matrix(wrist_R).as_quat()

    def tick(self, seq, i, desired, R, jaw, phase, *, weight=1.0, seed=None):
        m, d = self.model, self.data
        targets = self.policy.step(self.actor_state(), sparse5_window(seq, i))
        error = 0.0
        if weight > 1.0e-7:
            q = d.qpos.copy()
            q[self.arm_q] = (
                self.arm_goal if seed is None else 0.71 * self.arm_goal + 0.29 * seed
            )
            qdes, error, _ = self.ik(q, desired, R)
            self.arm_goal = qdes[self.arm_q].copy()
            self.set_arm(weight)
            gain = m.actuator_gainprm[self.arm_act, 0]
            cmd = self.arm_goal + np.clip(d.qfrc_bias[self.arm_v] / gain, -0.095, 0.095)
            limits = m.jnt_range[self.arm_joints]
            targets[self.arm_slots] = (1.0 - weight) * targets[
                self.arm_slots
            ] + weight * np.clip(cmd, limits[:, 0], limits[:, 1])
        d.ctrl[self.body_ctrl] = targets
        d.ctrl[self.jaw_ctrl] = np.r_[0.057, 0.057, np.repeat(jaw, 2)]
        if self.s.sync_history:
            self.policy._last_action = (
                (targets - self.policy.default_joint_position)
                / self.policy.action_scale
            ).astype(np.float32)
        mujoco.mj_step(m, d, nstep=self.physics_substeps)
        mujoco.mj_forward(m, d)
        force, support, in_bin, bin_support = self.contact()
        self.force_avg = 0.72 * self.force_avg + 0.28 * force
        self.last_pose = (desired.copy(), R.copy())
        self.trace.append(
            np.r_[
                d.qpos,
                d.qvel,
                d.ctrl,
                force,
                np.linalg.norm(desired - d.xpos[self.mount]),
            ]
        )
        self.stats.append(
            (
                phase,
                d.xpos[self.object].copy(),
                force.copy(),
                support,
                in_bin,
                bin_support,
            )
        )
        return (
            bool(
                d.qpos[2] > 0.44
                and d.xmat[self.ids[0], 8] > 0.53
                and np.isfinite(d.qpos).all()
            ),
            error,
        )

    def pick(self):
        m, d = self.model, self.data
        s = self.s
        point, R, h1_frame = self.pose_goal()
        if s.safe_ready:
            self.qref, _, _ = self.ik(
                self.qref, point - R[:, 0] * 0.155 + [0.0, -0.085, 0.0], R, budget=120
            )
        mujoco.mj_resetData(m, d)
        d.qpos[:] = self.qref
        d.ctrl[self.body_ctrl] = self.qref[self.body_q]
        d.ctrl[self.jaw_ctrl] = 0.057
        mujoco.mj_forward(m, d)
        self.arm_goal = d.qpos[self.arm_q].copy()
        original = d.xpos[self.object].copy()
        pre = point - R[:, 0] * 0.065
        near, e0, a0 = self.ik(self.qref, pre, R, budget=115)
        close, e1, a1 = self.ik(near, point, R, budget=115)
        lift, e2, a2 = self.ik(close, point + [0.0, 0.0, 0.145], R, budget=115)
        phases = (
            ("stand", 31, self.qref),
            ("approach", s.approach_steps, near),
            ("reach", 32, close),
            ("close", s.close_steps, close),
            ("grip", s.grip_settle_steps, close),
            ("lift", s.lift_steps, lift),
            ("hold", s.accept_steps, lift),
        )
        refs = []
        goals = []
        q0 = self.qref
        for label, count, end in phases:
            self.phases.append([len(refs), label])
            for i in range(count):
                t = smooth((i + 1) / count)
                q = (1.0 - t) * q0 + t * end
                refs.append(self.keys(q))
                goals.append(
                    (
                        label,
                        t,
                        self.fk.xpos[self.mount].copy(),
                        self.fk.xmat[self.mount].reshape(3, 3).copy(),
                        q[self.arm_q],
                    )
                )
            q0 = end
        refs = np.asarray(refs, dtype=np.float32)
        self.policy.reset(self.actor_state(), sparse5_window(refs, 0))
        held = None
        stable_counter = 0
        upright = True
        close_press_shift = np.zeros(3)
        for i, (label, factor, goal, rot, seed) in enumerate(goals):
            weight = (
                0.0
                if label == "stand"
                else min(1.0, factor * 3.5) if label == "approach" else 1.0
            )
            jaw = (
                0.0605
                if label in ("stand", "approach", "reach")
                else 0.0605 * (1.0 - factor) if label == "close" else 0.0
            )
            if label in ("close", "grip"):
                delta = d.xpos[self.object] - original
                delta[2] = 0.0
                close_press_shift = 0.92 * close_press_shift + 0.08 * np.clip(
                    delta, -0.027, 0.027
                )
                goal += close_press_shift
            if label in ("lift", "hold"):
                if held is None:
                    # Keep the already actuated contact pose across the phase boundary.
                    engaged = stable_counter >= 5
                    held = tuple(x.copy() for x in self.last_pose)
                goal = held[0] + [
                    0.0,
                    0.0,
                    0.146 * (factor if label == "lift" else 1.0),
                ]
                rot = held[1]
            upright, _ = self.tick(
                refs, i, goal, rot, jaw, label, weight=weight, seed=seed
            )
            stable_counter = stable_counter + 1 if np.min(self.force_avg) > 1.0 else 0
            if not upright:
                break
        samples = [r for r in self.stats if r[0] == "hold"][-25:]
        success = (
            upright
            and len(samples) == 25
            and all(
                r[1][2] - original[2] > 0.101 and min(r[2]) > 0.25 and not r[3]
                for r in samples
            )
        )
        a = dict(
            case=self.case,
            pick_success=bool(success),
            upright=bool(upright),
            rise_m=max(r[1][2] - original[2] for r in self.stats),
            engaged_before_lift=bool(held is not None and engaged),
            terminal_object_xyz=d.xpos[self.object].tolist(),
            end_root=d.qpos[:7].tolist(),
            h1_grasp_reference_tick=h1_frame,
            initial_goal_joint_residual_m=[e0, e1, e2],
            orientation_residual_rad=[a0, a1, a2],
            original_object_xyz=original.tolist(),
            settings=asdict(s),
            hold_contact_n=(
                np.mean([r[2] for r in samples], axis=0).tolist() if samples else None
            ),
        )
        self.log.append(dict(phase="pick", **a))
        return a

    def save(self, out, summary):
        out.mkdir(parents=True, exist_ok=True)
        (out / "scene.xml").write_text(self.xml)
        shape = dict(
            frames=len(self.trace),
            physics_hz=round(1 / self.model.opt.timestep),
            actor_hz=50,
            h1_gripper=True,
            phases=self.phases,
            policy_sha256=POLICY_DIGEST,
            payload_attachments=0,
            rp1_asset_revision=RP1_ASSET_REVISION,
            rp1_torso_sha256=TORSO_SHA256,
            **summary,
        )
        (out / "task.json").write_text(json.dumps(shape, indent=2) + "\n")
        np.savez_compressed(out / "trace.npz", state=np.asarray(self.trace))
        print(json.dumps(shape, indent=2), flush=True)
