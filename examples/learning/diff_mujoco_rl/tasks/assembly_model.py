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

"""Arm, parallel pads and a free workpiece carrier for the CAD insertion study."""

from __future__ import annotations
from functools import lru_cache
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
from scipy.optimize import least_squares
from .lift_models import ASSETS, build

__all__ = ["assembly_scene", "assembly_reference", "TARGET"]
TARGET = (0.47, 0.0, 0.068)
# Reduced parallel-jaw models: stroke, housing-to-patch offset, pad half-width and housing mass.
_HANDS = {
    "ur10e_140": (0.14, 0.205, 0.010, 1.0),
    "ur10e_85": (0.085, 0.158, 0.008, 0.9),
    "rizon4s": (0.10, 0.142, 0.009, 0.8),
}


def _deployment(root: ET.Element, robot: str) -> None:
    is_ur = robot.startswith("ur10e")
    xml = ASSETS / ("ur10e.xml" if is_ur else "flexiv_rizon4s.xml")
    arm = ET.parse(xml).find("worldbody/body")
    for b in arm.iter("body"):
        b.attrib.pop("childclass", None)
        for e in list(b):
            if e.tag not in ("body", "inertial", "joint"):
                b.remove(e)
        for j in b.findall("joint"):
            cls = j.attrib.pop("class", None)
            j.attrib.pop("actuatorfrcrange", None)
            if is_ur:
                j.attrib.setdefault("axis", "0 1 0")
                j.set(
                    "range",
                    "-3.1415 3.1415" if cls == "size3_limited" else "-6.28 6.28",
                )
            j.attrib.update(armature=".1", damping="1")
    # The fixed base would become a mocap body in Newton. Both base
    # origins are zero and both first-link offsets are on the Z axis.
    arm = arm.find("body")
    if is_ur:
        arm.set("quat", "0 0 0 -1")
    wb = root.find("worldbody")
    wb.remove(wb.find("body"))
    wb.insert(1, arm)
    tip = list(arm.iter("body"))[-1]
    span, offset, width, mass = _HANDS[robot]
    hand = ET.SubElement(
        tip,
        "body",
        name="hand",
        pos="0 .1 0" if is_ur else "0 0 0",
        quat="-1 1 0 0" if is_ur else "1 0 0 0",
    )
    ET.SubElement(
        hand,
        "inertial",
        mass=str(mass),
        pos=f"0 0 {offset*.45}",
        diaginertia=".006 .006 .002",
    )
    ET.SubElement(hand, "site", name="tcp", pos=f"0 0 {offset}", size=".001")
    for side, sign in [("left", 1), ("right", -1)]:
        b = ET.SubElement(hand, "body", name=f"{side}_finger", pos=f"0 0 {offset}")
        ET.SubElement(
            b,
            "joint",
            name=side,
            type="slide",
            range=f"0 {span/2}",
            axis=f"0 {sign} 0",
            armature=".03",
            damping=".5",
        )
        ET.SubElement(
            b,
            "geom",
            type="box",
            size=f"{width} .004 .013",
            mass=".046",
            pos=f"0 {sign*.004} 0",
            contype="4",
            conaffinity="3",
            friction="1.5 .005 .0001",
        )
    a = root.find("actuator")
    a.clear()
    joints = list(arm.iter("joint"))
    for i, j in enumerate(joints):
        finger = i >= len(joints) - 2
        kp, kd, effort = (
            (1600, 14, 35) if finger else ((1800, 95, 145) if i < 3 else (520, 24, 36))
        )
        ET.SubElement(
            a,
            "position",
            name=f"act{i}",
            joint=j.get("name"),
            kp=str(kp),
            kv=str(kd),
            ctrlrange=j.get("range"),
            forcerange=f"{-effort} {effort}",
        )


def assembly_scene(robot: str, rotary: bool) -> str:
    """Retain actual arm joint transforms and inertias. The carrier has six free DOFs."""
    root = ET.fromstring(build("panda"))
    wb = root.find("worldbody")
    wb.remove(wb.find("body[@name='cube']"))
    if robot != "panda":
        _deployment(root, robot)
    if rotary:
        # An additional tool spindle allows a full revolution without driving
        # the arm through a wrist limit. It never constrains the free workpiece.
        hand = wb.find(".//body[@name='hand']")
        hand.insert(
            0,
            ET.Element(
                "joint",
                name="spindle",
                axis="0 0 1",
                range="-9 9",
                damping=".015",
                armature=".003",
            ),
        )
        a = root.find("actuator")
        a.insert(
            len(a) - 2,
            ET.Element(
                "position",
                name="drive",
                joint="spindle",
                kp="3",
                kv=".15",
                ctrlrange="-9 9",
                forcerange="-2 2",
            ),
        )
    root.find("option").set("timestep", ".001")
    root.find("default/geom").attrib.update(solref=".003 1", solimp=".995 .999 .001")
    carrier = ET.SubElement(wb, "body", name="carrier", pos=".47 0 .068")
    ET.SubElement(carrier, "freejoint", name="carrier_joint")
    ET.SubElement(
        carrier,
        "inertial",
        pos="0 0 0",
        mass=".06",
        diaginertia=".000038 .000038 .000008",
    )
    ET.SubElement(
        carrier,
        "geom",
        name="handle",
        type="box",
        size=".008 .008 .014",
        friction="1.3 .005 .0001",
        contype="2",
        conaffinity="5",
    )
    return ET.tostring(root, encoding="unicode")


@lru_cache(maxsize=6)
def assembly_reference(
    robot: str, rotary: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gravity-compensated Cartesian controller linearized at 1 mm intervals."""
    m = mujoco.MjModel.from_xml_string(assembly_scene(robot, rotary))
    d = mujoco.MjData(m)
    n = m.nu - 2 - int(rotary)
    q = np.array([0.0, 0.27, 0.0, -2.5, 0.0, 2.8, np.pi / 4])
    if robot.startswith("ur10e"):
        q = np.array([-3.0, -1.6, 2.0, -2.0, -1.57, 0.0])
    elif robot == "rizon4s":
        q = np.array([0.0, -0.7, 0.0, 2.0, 0.0, 0.8, 0.0])
    knots = []
    targets = []
    correction = []
    d.qpos[m.nu - 2 : m.nu] = 0.008
    for z in np.arange(-3, 80) * 0.001:

        def loss(x):
            d.qpos[:n] = x
            mujoco.mj_forward(m, d)
            site = d.site("tcp")
            return np.r_[
                10 * (site.xpos - TARGET - [0, 0, z]),
                (site.xmat.reshape(3, 3) - np.diag([1, -1, -1])).ravel(),
                0.0001 * (x - q),
            ]

        q = least_squares(
            loss,
            q,
            bounds=(m.jnt_range[:n, 0] + 0.01, m.jnt_range[:n, 1] - 0.01),
            max_nfev=300,
            gtol=1e-12,
        ).x
        if np.linalg.norm(loss(q)[:12]) > 1.0e-4:
            raise ValueError((robot, z, q, loss(q)[:3]))
        jac = np.zeros((6, m.nv))
        mujoco.mj_jacSite(m, d, jac[:3], jac[3:], m.site("tcp").id)
        knots.append(q.copy())
        targets.append(
            q + (d.qfrc_bias[:n] + 0.06 * 9.81 * jac[2, :n]) / m.actuator_gainprm[:n, 0]
        )
        correction.append(np.linalg.pinv(jac[:, :n])[:, [0, 1, 5]].T)
    return np.array(knots), np.array(targets), np.array(correction)
