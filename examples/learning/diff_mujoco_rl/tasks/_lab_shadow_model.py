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
"""Build an offline MJCF from the Gym Robotics geometry in ShadowHandPen."""

from __future__ import annotations

import os
from pathlib import Path
import xml.etree.ElementTree as ET


def _asset() -> Path:
    """Hand model of the ``ShadowHandPen`` asset; LAB_SHADOW_ASSET names a local copy."""
    local = os.environ.get("LAB_SHADOW_ASSET")
    if local:
        return Path(local)
    from embodichain.data import get_data_path

    return Path(get_data_path("ShadowHandPen/shadow_pen.xml"))


DIRECT = (0, 1, 2, 3, 6, 7, 10, 11, 14, 15, 16, 19, 20, 21, 22, 23)
COUPLED = (4, 8, 12, 17)
TIPS = ("index_link_3", "middle_link_3", "ring_link_3", "little_link_3", "thumb_link_3")
GAIN = (
    (10.0, 8.0)
    + (1.0, 1.0, 0.5, 0.5) * 3
    + (1.0, 1.0, 1.0, 0.5, 0.5, 0.4, 1.0, 0.5, 1.5, 1.0)
)
# Rounded calibration from an earlier local model of the same hand.
# Keep the Gym link frames and capsule shapes. Scale inertia with link mass.
MASS = (
    (3.0, 0.1, 0.3)
    + (0.008, 0.03, 0.017, 0.013) * 3
    + (0.03, 0.008, 0.03, 0.017, 0.013, 0.01, 0.04, 0.005, 0.02, 0.017)
)
FINGER_LIMITS = ("-.349066 .349066", "-.261799 1.5708", "0 1.5708", "0 1.5708")
LIMITS = (
    ("-.523599 .174533", "-.698132 .488692")
    + FINGER_LIMITS * 3
    + ("0 .785398",)
    + FINGER_LIMITS
    + (
        "-1.0472 1.0472",
        "0 1.22173",
        "-.20944 .20944",
        "-.698132 .698132",
        "-.261799 1.5708",
    )
)
EFFORT = (
    (10.0, 5.0)
    + (1.0, 1.0, 0.9, 0.7245) * 3
    + (1.0, 1.0, 1.0, 0.9, 0.7245, 3.0, 2.0, 1.0, 1.0, 1.0)
)


__all__: list[str] = ["model_xml", "TIPS", "DIRECT", "COUPLED"]


def _add_hand(world: ET.Element, motors: ET.Element, left: int) -> None:
    src = ET.parse(_asset())
    fore = src.find(".//body[@name='robot0:forearm']")
    # The local Gym hand extends along +Z, flexing toward -Y. Map these to
    # -Y, +Z respectively, then rotate the second copy 180 degrees about Z.
    fore.attrib = dict(
        name="forearm",
        pos="0 -1 .5" if left else "0 0 .5",
        quat="1 -1 0 0" if left else "0 0 -1 1",
    )
    names = dict(
        zip(("ffdistal", "mfdistal", "rfdistal", "lfdistal", "thdistal"), TIPS)
    )
    names["palm"] = "palm_link"
    prefix = "left_" if left else ""
    for body, mass in zip(fore.iter("body"), MASS, strict=True):
        inertia = body.find("inertial")
        factor = mass / float(inertia.get("mass"))
        inertia.set("mass", str(mass))
        inertia.set(
            "diaginertia",
            " ".join(
                str(float(v) * factor) for v in inertia.get("diaginertia").split()
            ),
        )
        name = body.get("name").split(":")[-1]
        body.set("name", prefix + names.get(name, name))
        if name == "thdistal":
            body.set("quat", "1 0 0 -1")
        for item in list(body):
            if item.tag in ("inertial", "body", "joint"):
                continue
            if (
                item.tag == "geom"
                and item.get("class") == "robot0:DC_Hand"
                and item.get("type") in ("box", "capsule")
            ):
                for key in ("class", "rgba", "condim"):
                    item.attrib.pop(key, None)
                item.set("name", prefix + item.get("name").split(":")[-1])
                item.set("rgba", ".29 .53 .68 1" if left else ".76 .78 .83 1")
            else:
                body.remove(item)
    # Remove geometrically overlapping neighbouring links, while keeping
    # inter-finger, inter-hand and all object contacts.
    joints = list(fore.iter("joint"))
    assert len(joints) == 24
    for i, j in enumerate(joints):
        old = j.get("name").split(":")[-1]
        name = prefix + "rh_" + old[:-1] + str(int(old[-1]) + 1)
        j.attrib = dict(
            name=name,
            type="hinge",
            axis={
                2: "0 -1 0",
                6: "0 -1 0",
                14: ".573576 0 .819152",
                22: "0 -1 0",
                23: "1 0 0",
            }.get(i, j.get("axis")),
            range=LIMITS[i],
            armature="0.0002",
            frictionloss="0",
        )
        tendon = i in (4, 5, 8, 9, 12, 13, 17, 18)
        if tendon:
            j.set("damping", ".05")
        ET.SubElement(
            motors,
            "position",
            name="A_" + name,
            joint=name,
            kp=str(GAIN[i]),
            kv=".5" if i < 2 else (".05" if tendon else ".1"),
            forcerange=f"-{EFFORT[i]} {EFFORT[i]}",
        )
    world.append(fore)


def model_xml(two: bool = False) -> str:
    root = ET.Element("mujoco", model="lab_shadow_approx")
    ET.SubElement(
        root, "compiler", angle="radian", autolimits="true", fusestatic="false"
    )
    opt = ET.SubElement(
        root,
        "option",
        timestep=str(1 / (480 if two else 240)),
        solver="Newton",
        jacobian="dense",
        integrator="implicitfast",
        cone="pyramidal",
        impratio="10",
        iterations="100",
        ls_iterations="50",
        ccd_iterations="50" if two else "35",
        tolerance="1e-6",
    )
    ET.SubElement(opt, "flag", multiccd="enable")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(
        world, "geom", name="ground", type="plane", size="2 2 .02", rgba=".2 .24 .27 1"
    )
    motors = ET.SubElement(root, "actuator")
    exclusions = ET.SubElement(root, "contact")
    for left in range(1 + int(two)):
        _add_hand(world, motors, left)
        pre = "left_" if left else ""
        for a, b in (
            ("palm_link", "ffproximal"),
            ("palm_link", "mfproximal"),
            ("palm_link", "rfproximal"),
            ("lfmetacarpal", "lfproximal"),
            ("palm_link", "thproximal"),
            ("thproximal", "thmiddle"),
        ):
            ET.SubElement(exclusions, "exclude", body1=pre + a, body2=pre + b)
    pos = "0 -.39 .54" if two else "0 -.39 .6"
    obj = ET.SubElement(world, "body", name="object", pos=pos)
    ET.SubElement(obj, "freejoint", name="free_object")
    props = (
        dict(
            type="sphere",
            size=".0335",
            density="500",
            friction=".7 .005 .0001",
            priority="1",
        )
        if two
        else dict(type="box", size=".03 .03 .03", mass=".216")
    )
    ET.SubElement(obj, "geom", name="object", rgba=".95 .52 .09 1", **props)
    keys = ET.SubElement(root, "keyframe")
    ET.SubElement(
        keys, "key", name="home", qpos="0 " * (48 if two else 24) + pos + " 1 0 0 0"
    )
    return ET.tostring(root, encoding="unicode")
