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

"""Shared physical mounting and headless preparation for parallel-jaw hands."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from typing import Literal
import xml.etree.ElementTree as ET

import numpy as np

from embodichain.robot_registry import (
    _robot_specs,
    _validate_gripper_command,
    _validate_gripper_description,
    _validate_gripper_drive_value,
    _validate_gripper_transform,
    resolve_gripper_defaults,
    resolve_robot_cfg,
)
from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import (
    DefaultPhysicsCfg,
    JointDrivePropertiesCfg,
    MimicComplianceCfg,
    NewtonPhysicsCfg,
    RenderCfg,
    RigidBodyPhysicsCfg,
    link_attrs_from_dict,
)
from embodichain.lab.sim.cfg.gripper import ParallelJawGripperCfg
from embodichain.lab.sim.cfg.physics import _effective_newton_solver_type
from embodichain.lab.sim.utility.gripper_geometry import _native_joint_limits
from embodichain.lab.sim.utility.gripper_binding import (
    _fixed_transform,
    _native_joint_drives,
)

__all__: list[str] = []

DT = 0.01


def _requires_mujoco(gripper: str | ParallelJawGripperCfg) -> bool:
    """Recognize both catalog hands and exported hand descriptions."""
    if isinstance(gripper, str):
        return gripper in {"AlohaMini", "SO101Follower"}
    return gripper.model_id in {"aloha_mini_right", "so101_follower_jaw"}


def _resolve_hand(settings: dict, urdf: Path):
    options = settings.copy()
    model = options.pop("model", None)
    description = options.pop("description", None)
    unknown = options.keys() - {
        "variant",
        "root_from_tcp",
        "open_qpos",
        "close_qpos",
        "stiffness",
        "max_effort",
    }
    if unknown:
        raise ValueError(f"Unknown gripper settings: {sorted(unknown)}")
    if (model is None) == (description is None):
        raise ValueError("Set exactly one of gripper.model and gripper.description")
    if description is not None:
        opened, closed = options["open_qpos"], options["close_qpos"]
        data = _validate_gripper_description(
            dict(
                **description,
                fpath=str(urdf),
                default_root_from_tcp=options["root_from_tcp"],
                control_parts={"eef": list(opened)},
                joint_commands={"open": opened, "grasp": closed},
                grasp_generators=["antipodal_parallel_jaw"],
            )
        )
        if not data.get("pad_links"):
            raise ValueError("Custom grippers require two pad_links")
        drives = data.pop("joint_drive_props", None)
        data["attrs"] = RigidBodyPhysicsCfg.from_dict(data.get("attrs", {}))
        data["link_attrs"] = link_attrs_from_dict(data.get("link_attrs", {}))
        model = ParallelJawGripperCfg(
            uid=data["model_id"],
            **data,
            solver_cfg={},
        )
        if drives is not None:
            model.joint_drive_props = JointDrivePropertiesCfg.from_dict(drives)
        model.root_props.fixed_base = True
    return model, options


def _gripper_cfg(
    gripper,
    *,
    variant=None,
    gripper_urdf=None,
    root_from_tcp=None,
    stiffness=None,
    damping=None,
    max_effort=None,
):
    """Resolve a private hand configuration without constructing a simulation."""
    overrides = {}
    if gripper_urdf is not None:
        overrides["fpath"] = str(Path(gripper_urdf).resolve(strict=True))
    if root_from_tcp is not None:
        overrides["default_root_from_tcp"] = [
            list(row)
            for row in _validate_gripper_transform(np.asarray(root_from_tcp).tolist())
        ]
    drive_overrides = {
        name: _validate_gripper_drive_value(name, value)
        for name, value in (
            ("stiffness", stiffness),
            ("damping", damping),
            ("max_effort", max_effort),
        )
        if value is not None
    }
    if isinstance(gripper, ParallelJawGripperCfg):
        if variant is not None:
            raise ValueError("Select the variant before passing a gripper config")
        cfg = gripper.copy()
        for name, value in overrides.items():
            setattr(cfg, name, value)
    else:
        # A standalone catalog class can own all its defaults. Only consult
        # description providers when declared, and propagate provider errors.
        description = (
            resolve_gripper_defaults(gripper, variant=variant)
            if "description_path" in _robot_specs().get(gripper, {})
            else {}
        )
        if description.get("extract_subtree"):
            # The catalog class can describe the entire arm, including an IK
            # solver. Only mount the declared hand in the translation stage.
            cfg = ParallelJawGripperCfg(variant=variant)
            cfg._load_hand(description, overrides)
        else:
            cfg = resolve_robot_cfg(gripper, overrides, variant=variant)
    for name, value in drive_overrides.items():
        setattr(cfg.joint_drive_props, name, value)
    return cfg


def _stage(hand, directory, physics, close_qpos=None, *, open_qpos=None):
    """Mount the native hand on three axes and hard-couple its PhysX mimics."""
    source = Path(hand.fpath or hand.urdf_cfg.assemble_urdf()).resolve(strict=True)
    xml = ET.parse(source)
    root = xml.getroot()
    names = hand.control_parts["eef"]
    joints = {joint.attrib["name"]: joint for joint in root.findall("joint")}
    native_joints = {
        name: name for name, joint in joints.items() if joint.get("type") != "fixed"
    }
    # Resolve native travel before the translation stage adds three more DOFs.
    limits = _native_joint_limits(hand.qpos_limits, list(native_joints))
    if hand.qpos_limits is not None:
        hand.qpos_limits = {re.escape(name): bounds for name, bounds in limits.items()}
    for field, action, values in (
        ("open_qpos", "open", open_qpos),
        ("close_qpos", "grasp", close_qpos),
    ):
        if values is None:
            continue
        command = _validate_gripper_command(values, names)
        for name, value in command.items():
            joint = joints.get(name)
            if joint is None or joint.get("type") == "fixed":
                raise ValueError(
                    f"{field} joint {name!r} must be movable in the hand URDF"
                )
            bounds = limits.get(name)
            if bounds is None and joint.get("type") != "continuous":
                limit = joint.find("limit")
                if limit is None:
                    raise ValueError(f"Missing joint limits for {field} joint {name!r}")
                bounds = (float(limit.attrib["lower"]), float(limit.attrib["upper"]))
            if bounds is not None and not bounds[0] <= value <= bounds[1]:
                bound = bounds[0] if value < bounds[0] else bounds[1]
                # Either the command or the installed limit can come from a
                # float32 buffer. Keep the authored endpoint for mimic checks.
                if value == float(np.float32(bound)):
                    command[name] = float(bound)
                elif bound != float(np.float32(value)):
                    raise ValueError(
                        f"{field} for {name!r} exceeds joint limits {bounds}"
                    )
        for name, value in command.items():
            joint = joints[name]
            mimic = joint.find("mimic")
            if mimic is not None:
                master = mimic.attrib["joint"]
                if master not in command or not np.isclose(
                    value,
                    command[master] * float(mimic.get("multiplier", "1"))
                    + float(mimic.get("offset", "0")),
                    rtol=0,
                    atol=1e-8,
                ):
                    raise ValueError(
                        f"{field} for {name!r} contradicts its mimic of {master!r}"
                    )
        hand.joint_commands[action] = command
    if physics == "default":
        masters = {mimic.attrib["joint"] for mimic in root.findall("joint/mimic")}
        hand.mimic_compliance = {
            name: MimicComplianceCfg(natural_frequency=0.0, damping_ratio=0.0)
            for name in sorted(masters)
        }
    children = {joint.find("child").get("link") for joint in root.findall("joint")}
    (mount,) = [
        link.get("name")
        for link in root.findall("link")
        if link.get("name") not in children
    ]
    root_from_mount = _fixed_transform(root, hand.root_link, mount)
    # Importers can normalize '..' before following symlinks. Mount each mesh
    # directory directly, including for extracted hands with external assets.
    asset_dirs = {}
    for mesh in root.iter("mesh"):
        asset = (source.parent / mesh.attrib["filename"]).resolve(strict=True)
        if asset.parent not in asset_dirs:
            link = Path(directory) / f"hand_assets_{len(asset_dirs)}"
            link.symlink_to(asset.parent, target_is_directory=True)
            asset_dirs[asset.parent] = link.name
        mesh.set("filename", str(Path(asset_dirs[asset.parent]) / asset.name))
    parent = "stage_base"
    ET.SubElement(root, "link", name=parent)
    # A massless URDF frame can be fixed to a moving stage but cannot be the
    # moving child of a prismatic joint (e.g. the Pika mounting adapter).
    mount_mass = root.find(f"link[@name='{mount}']/inertial/mass")
    fixed_mount = mount_mass is not None and float(mount_mass.attrib["value"]) == 0
    for i, axis in enumerate(("1 0 0", "0 1 0", "0 0 1")):
        child = mount if i == 2 and not fixed_mount else f"stage_link{i}"
        if child != mount:
            link = ET.SubElement(root, "link", name=child)
        else:
            link = root.find(f"link[@name='{mount}']")
        if link.find("inertial") is None:
            inertia = ET.SubElement(link, "inertial")
            ET.SubElement(inertia, "mass", value="0.1")
            ET.SubElement(
                inertia,
                "inertia",
                ixx=".001",
                iyy=".001",
                izz=".001",
                ixy="0",
                ixz="0",
                iyz="0",
            )
        joint = ET.SubElement(root, "joint", name=f"stage_{i}", type="prismatic")
        for tag, attrs in (
            ("parent", {"link": parent}),
            ("child", {"link": child}),
            ("axis", {"xyz": axis}),
            ("limit", {"lower": "-1", "upper": "1", "velocity": "2", "effort": "2000"}),
        ):
            ET.SubElement(joint, tag, attrs)
        parent = child
    if fixed_mount:
        joint = ET.SubElement(root, "joint", name="stage_mount", type="fixed")
        ET.SubElement(joint, "parent", link=parent)
        ET.SubElement(joint, "child", link=mount)
    path = Path(directory) / "stage.urdf"
    xml.write(path)
    hand.urdf_cfg = None
    hand.fpath = str(path)
    hand.init_qpos = None
    drives = _native_joint_drives(
        hand.joint_drive_props, list(native_joints), hand.control_parts, native_joints
    )
    # Preserve passive fingers without disabling the independently driven stage.
    if drives.get("drive_type") == "none":
        del drives["drive_type"]
        modes = drives.setdefault("target_mode", {})
        for name in native_joints:
            modes.setdefault(re.escape(name), "none")
    for field, value in (
        ("stiffness", 30000.0),
        ("damping", 350.0),
        ("max_effort", 2000.0),
        ("target_mode", "position_velocity"),
    ):
        drives.setdefault(field, {})["stage_.*"] = value
    hand.joint_drive_props = JointDrivePropertiesCfg.from_dict(drives)

    return root_from_mount


def _gripper_scene_cfg(
    num_envs,
    physics,
    headless,
    render_cfg: RenderCfg | None,
    physics_config=None,
    *,
    gripper: str | ParallelJawGripperCfg,
    arena_collision_policy: Literal["isolated", "shared"] = "isolated",
):
    overrides = dict(physics_config or {})
    if set(overrides) - {"num_substeps", "solver_cfg"}:
        raise ValueError("Gripper physics accepts num_substeps and solver_cfg.")
    if physics == "default":
        if "solver_cfg" in overrides:
            raise ValueError("Gripper solver_cfg requires Newton physics.")
        physics_cfg = DefaultPhysicsCfg(
            **(dict(device="cuda:0", physics_dt=DT, num_substeps=4) | overrides)
        )
    elif physics == "newton":
        requires_mujoco = _requires_mujoco(gripper)
        solver = overrides.get("solver_cfg")
        if solver is None:
            # Automatic coupling keeps the free object in the same MuJoCo
            # solve as the pivoting jaw. Preserve other hands' existing defaults.
            solver = {
                "solver_type": "dexuni",
                "coupling": "auto" if requires_mujoco else "two_way",
            }
            if requires_mujoco:
                # Resist sliding and twisting across the pivoting jaw's flat pads.
                solver["mujoco_options"] = {
                    "enable_multiccd": True,
                    "cone": "elliptic",
                    "impratio": 1000.0,
                }
            overrides["solver_cfg"] = solver
        elif requires_mujoco:
            coupling = (
                solver.get("coupling", "auto")
                if isinstance(solver, Mapping)
                else getattr(solver, "coupling", "auto")
            )
            if _effective_newton_solver_type(solver) != "dexuni" or coupling != "auto":
                raise ValueError("This gripper requires DexUni with coupling='auto'.")
        overrides.setdefault("num_substeps", 32 if requires_mujoco else 4)
        physics_cfg = NewtonPhysicsCfg(physics_dt=DT, **overrides)
    else:
        raise ValueError("physics must be default or newton")
    return SimulationManagerCfg(
        num_envs=num_envs,
        arena_collision_policy=arena_collision_policy,
        headless=True,
        width=1280,
        height=720,
        enable_ground_plane=False,
        enable_entity_gizmo=False,
        robot_ik_gizmo=None,
        render_cfg=render_cfg
        or RenderCfg(renderer="no-render" if headless else "fast-rt"),
        physics_cfg=physics_cfg,
    )


def _prepare_gripper_scene(
    sim: SimulationManager, physics: str, cfg: ParallelJawGripperCfg
) -> None:
    """Verify DexUni's actual rigid-body ownership before settling or measuring."""
    sim.prepare()
    if physics != "newton" or not _requires_mujoco(cfg):
        return
    diagnostics = sim.spawn_result.get_solver_diagnostics() or {}
    features = diagnostics.get("features", {})
    if (
        sim.physics.solver_type != "dexuni"
        or features.get("backend") != "pure_mujoco"
        or not features.get("mujoco_solve_enabled")
        or features.get("vbd_solve_enabled") is not False
        or features.get("vbd_body_count") != 0
    ):
        raise ValueError(
            f"{cfg.model_id} requires DexUni pure_mujoco without VBD. "
            f"Got {sim.physics.solver_type}/{features.get('backend')} "
            f"({diagnostics.get('ownership_reason', 'unknown ownership')})."
        )


@contextmanager
def _mounted_gripper(gripper, *, physics, open_qpos=None, close_qpos=None, **options):
    """Match the native import and mimic setup of the physical trial rig."""
    cfg = _gripper_cfg(gripper, **options)
    with TemporaryDirectory() as directory:
        _stage(cfg, directory, physics, close_qpos, open_qpos=open_qpos)
        yield cfg


@contextmanager
def _prepared_gripper(cfg, physics, physics_config=None):
    """Prepare just the hand. No support, target, sensor or physics step is needed."""
    sim = SimulationManager(
        _gripper_scene_cfg(1, physics, True, None, physics_config, gripper=cfg)
    )
    try:
        hand = sim.add_robot(cfg)
        _prepare_gripper_scene(sim, physics, cfg)
        yield hand
    finally:
        sim.close()
