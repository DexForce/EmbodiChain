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

"""Build collision-reduced Panda and OpenArm MJCFs with physical fingers and a free cube."""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ASSETS = Path(
    os.environ.get("LIFT_ASSETS", Path.home() / ".cache" / "embodichain" / "lift")
)
__all__ = ["build", "reference"]


def _fmt(a: Iterable[float]) -> str:
    """Write joint vectors and inertias without low precision rounding."""
    return " ".join(f"{x:.12g}" for x in a)


def _openarm() -> ET.Element:
    """Extract the right arm URDF with the shoulder mounted above the table."""
    root = ET.parse(ASSETS / "v1.urdf")
    top = ET.Element("body", name="base", pos="0 0 .38", quat="1 1 0 0")
    links = {"openarm_right_link0": top}
    for j in root.findall("joint"):
        parent = j.find("parent").get("link")
        if parent not in links or "tcp" in j.get("name"):
            continue
        name = j.find("child").get("link")
        link = root.find(f"link[@name='{name}']")
        inert = link.find("inertial")
        origin = j.find("origin")
        rot = Rotation.from_euler(
            "xyz", np.fromstring(origin.get("rpy"), sep=" ")
        ).as_quat()
        b = ET.SubElement(
            links[parent],
            "body",
            name=name.replace("openarm_right_", ""),
            pos=origin.get("xyz"),
            quat=_fmt(rot[[3, 0, 1, 2]]),
        )
        links[name] = b
        it = inert.find("inertia")
        ET.SubElement(
            b,
            "inertial",
            pos=inert.find("origin").get("xyz"),
            mass=inert.find("mass").get("value"),
            fullinertia=" ".join(
                it.get(v) for v in ["ixx", "iyy", "izz", "ixy", "ixz", "iyz"]
            ),
        )
        if j.get("type") == "fixed":
            continue
        lim = j.find("limit")
        ET.SubElement(
            b,
            "joint",
            name=j.get("name").replace("openarm_right_", ""),
            type="slide" if j.get("type") == "prismatic" else "hinge",
            axis=j.find("axis").get("xyz"),
            range=lim.get("lower") + " " + lim.get("upper"),
        )
    return top


def build(robot: str) -> str:
    """Keep arm kinematics and inertias. Contacts use palm, two pads, cube and table."""
    panda = robot == "panda"
    if robot not in ("panda", "openarm"):
        raise ValueError(f"Unknown lift robot: {robot}")
    asset = ASSETS / ("panda.xml" if panda else "v1.urdf")
    if not asset.is_file():
        raise FileNotFoundError(
            f"Missing {asset}. See the asset setup in the DiffMuJoCo README or set LIFT_ASSETS."
        )
    arm = ET.parse(ASSETS / "panda.xml").find("worldbody/body") if panda else _openarm()
    arm.attrib.pop("childclass", None)
    for b in arm.iter("body"):
        for e in list(b):
            if e.tag not in ("inertial", "body", "joint"):
                b.remove(e)
        for j in b.findall("joint"):
            finger = "finger" in j.get("name")
            j.attrib.pop("class", None)
            j.set("armature", ".03" if finger else ".1")
            j.set("damping", ".5" if finger else "1")
            if panda and finger:
                j.attrib.update(type="slide", range="0 .04", axis="0 1 0")
            elif panda and not j.get("range"):
                j.set("range", "-2.8973 2.8973")
        if "finger" in b.get("name"):
            pos = "0 .004 .0445" if panda else "0 0 .08"
            ET.SubElement(
                b,
                "geom",
                name=b.get("name") + "_pad",
                type="box",
                size=".011 .004 .015" if panda else ".011 .005 .015",
                pos=pos,
                friction="1.5 .005 .0001",
                contype="4",
                conaffinity="3",
            )
        if b.get("name") == "hand":
            ET.SubElement(
                b,
                "geom",
                name="palm",
                type="box",
                size=".024 .048 .016",
                pos="0 0 .023",
                contype="4",
                conaffinity="3",
            )
            ET.SubElement(
                b,
                "site",
                name="tcp",
                pos="0 0 .1029" if panda else "0 0 .095",
                size=".001",
            )
    arm = arm.find("body")
    if not panda:
        arm.attrib.update(pos="0 -.0625 .38", quat="1 1 0 0")
    act = ""
    for i, j in enumerate(arm.iter("joint")):
        kp, kv, force = (
            ([800, 52, 87] if i < 4 else [350, 14, 12])
            if panda
            else ([600, 35, 40] if i < 4 else [300, 12, 7])
        )
        if i >= 7:
            kp, kv, force = 1600, 14, 35
        act += f'<position name="act{i}" joint="{j.get("name")}" kp="{kp}" kv="{kv}" ctrlrange="{j.get("range")}" forcerange="{-force} {force}"/>'
    return f"""<mujoco model="{robot}lift"><compiler angle="radian" autolimits="true"/>
    <option integrator="implicitfast" cone="pyramidal" solver="Newton" iterations="60" timestep="{1/240 if panda else 1/250}"/>
    <default><geom margin="0" gap="0" condim="3" solref=".009 1" solimp=".96 .99 .001" friction="1 .005 .0001"/></default>
    <worldbody><geom name="table" type="plane" size="2 2 .05" contype="1" conaffinity="6"/>
    {ET.tostring(arm,encoding='unicode')}
    <body name="cube" pos=".42 0 .025"><freejoint name="cube_joint"/><geom type="box" name="block" size=".025 .025 .025" mass=".2" contype="2" conaffinity="5"/></body>
    </worldbody><actuator>{act}</actuator></mujoco>"""


@lru_cache(maxsize=4)
def reference(robot: str, bottom: float = 0.026) -> dict:
    """Generate reproducible IK knots for a fixed target and a gravity-balanced PD command."""
    m = mujoco.MjModel.from_xml_string(build(robot))
    d = mujoco.MjData(m)
    panda = robot == "panda"
    start = (
        np.array([0.0, -0.2, 0.0, -2.0, 0.0, 1.8, 0.785])
        if panda
        else np.array([1.2, 1, 0, 1.45, 0, 0, 0])
    )
    xyz = [0.47, 0] if panda else [0.345, -0.22]

    def ik(q, z):
        def residual(x):
            d.qpos[:7] = x
            mujoco.mj_forward(m, d)
            rot = d.site("tcp").xmat.reshape(3, 3)
            return np.r_[
                (d.site("tcp").xpos - [*xyz, z]) * 10,
                (rot - np.diag([1, -1, -1])).flatten(),
                0.001 * (x - q),
            ]

        fit = least_squares(
            residual,
            q,
            bounds=(m.jnt_range[:7, 0] + 0.015, m.jnt_range[:7, 1] - 0.015),
            max_nfev=400,
        )
        err = np.linalg.norm(residual(fit.x)[:12])
        if err > 0.002:
            raise ValueError((z, err, fit.x, d.site("tcp").xpos))
        return fit.x

    q = start
    heights = np.linspace(0.155, bottom, 17)
    knots = []
    for z in heights:
        q = ik(q, z)
        d.qpos[:7] = q
        mujoco.mj_forward(m, d)
        knots.append([*q, *(q + d.qfrc_bias[:7] / m.actuator_gainprm[:7, 0])])
    return dict(xy=xyz, knots=knots, heights=list(heights))
