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
"""Compose a dual-manipulator (two-arm) robot from any single-arm robot cfg.

The :func:`build_dual_arm_cfg` engine takes a constructed single-arm
:class:`~embodichain.lab.sim.cfg.RobotCfg` (e.g. a ``URRobotCfg``) that follows
the existing ``"arm"`` convention -- one ``"arm"`` URDF component, one
``control_parts["arm"]`` entry and one ``solver_cfg["arm"]`` entry -- and emits a
fully-populated two-arm cfg whose left/right arms are mounted on a shared
synthetic ``base_link`` via :class:`~embodichain.lab.sim.cfg.URDFCfg`
multi-component assembly.

The :class:`DualArmRobotCfg` wrapper adds dict/YAML construction (``from_dict``)
on top of the engine: a registry resolves ``base_robot`` (e.g. ``"ur5"``) to the
single-arm cfg class, the engine duplicates the parts/solver/drive properties,
and the result plugs straight into ``sim.add_robot(cfg=...)`` and round-trips via
``to_dict()`` / ``from_dict()``.

Additional single-arm robots are selected through the shared robot catalog;
the composition engine has no dependency on concrete robot configurations.

Example:

    cfg = DualArmRobotCfg.from_dict(
        {"base_robot": "ur5", "mount": {"preset": "side_by_side", "separation": 0.6}}
    )
    robot = sim.add_robot(cfg=cfg)
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import field
from typing import TYPE_CHECKING, Dict, List

import numpy as np
import torch

from embodichain.lab.sim.cfg import (
    JointDrivePropertiesCfg,
    RobotCfg,
    URDFCfg,
)
from embodichain.lab.sim.motion.solvers import SolverCfg
from embodichain.lab.sim.utility.cfg_utils import merge_robot_cfg
from embodichain.robot_registry import resolve_robot_cfg
from embodichain.utils import configclass

if TYPE_CHECKING:
    import pytorch_kinematics as pk

__all__ = ["DualArmRobotCfg", "build_dual_arm_cfg", "resolve_mounts"]

# Each side -> (component_type, name prefix) used by ``URDFAssemblyManager``.
_SIDES = (("left", "left_arm", "left_"), ("right", "right_arm", "right_"))

#: Supported mount presets for :func:`resolve_mounts`.
_PRESETS = ("side_by_side", "facing_inward", "mirrored_rz")

#: Default mount used when none is specified.
_DEFAULT_MOUNT: dict = {"preset": "side_by_side", "separation": 0.6}

#: Drive-property fields that may be scalar or a regex->value dict.
_DRIVE_PROPS = (
    "stiffness",
    "damping",
    "max_effort",
    "max_velocity",
    "friction",
    "armature",
)


# --------------------------------------------------------------------------- #
# Naming helper
# --------------------------------------------------------------------------- #


def _prefixed_name(
    name: str | None,
    prefix: str,
    kind: str,
    name_case: dict[str, str] | None = None,
) -> str | None:
    """Apply the same prefix + case convention as ``URDFAssemblyManager``.

    Mirrors ``URDFComponentManager._generate_unique_name`` followed by
    ``NameNormalizer``: prepend ``prefix`` unless the name already starts with
    it, then case-normalize according to ``name_case``. This keeps the names
    predicted by the engine identical to the ones written into the assembled
    URDF; an integration test asserts they match.

    Args:
        name: The original joint/link name from the single-arm URDF.
        prefix: The side prefix (``"left_"`` / ``"right_"``).
        kind: ``"joint"`` or ``"link"`` (selects the case policy).
        name_case: Optional joint/link case policy, matching
            :class:`~embodichain.lab.sim.cfg.URDFCfg`.

    Returns:
        The prefixed, case-normalized name.
    """
    if name is None:
        return None
    base = name
    if prefix and not name.lower().startswith(prefix.lower()):
        base = f"{prefix}{name}"
    mode = (name_case or {}).get(kind, "original")
    if mode == "upper":
        return base.upper()
    if mode == "lower":
        return base.lower()
    return base


# --------------------------------------------------------------------------- #
# Mount resolution
# --------------------------------------------------------------------------- #


def _transform_from_xyz_rpy(xyz, rpy) -> np.ndarray:
    """Build a 4x4 homogeneous transform from xyz translation and xyz euler.

    Args:
        xyz: Translation ``[x, y, z]``.
        rpy: Intrinsic xyz euler angles in radians ``[r, p, y]``.

    Returns:
        The 4x4 transform.
    """
    from scipy.spatial.transform import Rotation as R

    T = np.eye(4, dtype=float)
    T[:3, 3] = np.asarray(xyz, dtype=float)
    T[:3, :3] = R.from_euler("xyz", np.asarray(rpy, dtype=float)).as_matrix()
    return T


def resolve_mounts(mount_cfg: dict | None) -> Dict[str, np.ndarray]:
    """Resolve a mount config into left/right 4x4 transforms.

    Supported presets (the common bimanual layouts):

    * ``side_by_side`` -- left at ``+separation/2`` in Y, right at
      ``-separation/2``, same orientation.
    * ``facing_inward`` -- same ±Y separation, yawed ±90° so the arms face each
      other (mirror-symmetric).
    * ``mirrored_rz`` -- same ±Y separation, with yaw ``+rz`` on the left arm
      and ``-rz`` on the right arm.

    A per-arm ``left`` / ``right`` override (``{"xyz": [...], "rpy": [...]}``)
    may replace either side; both must be given together or neither.

    Args:
        mount_cfg: Mount configuration dict. ``None`` uses the default preset.

    Returns:
        ``{"left": T_left, "right": T_right}`` with 4x4 transforms.

    Raises:
        ValueError: If the preset is unknown, or only one per-arm override is
            given.
    """
    cfg = dict(mount_cfg or _DEFAULT_MOUNT)
    preset = cfg.get("preset", "side_by_side")
    if preset not in _PRESETS:
        raise ValueError(
            f"Unknown mount preset {preset!r}. Expected one of {sorted(_PRESETS)}."
        )
    separation = float(cfg.get("separation", _DEFAULT_MOUNT["separation"]))
    half = separation / 2.0
    rz = float(cfg.get("rz", 0.0))

    left_override = cfg.get("left")
    right_override = cfg.get("right")
    if (left_override is None) != (right_override is None):
        raise ValueError(
            "mount: provide both 'left' and 'right' overrides, or neither."
        )

    if preset == "side_by_side":
        left = {"xyz": [0.0, half, 0.0], "rpy": [0.0, 0.0, 0.0]}
        right = {"xyz": [0.0, -half, 0.0], "rpy": [0.0, 0.0, 0.0]}
    elif preset == "facing_inward":  # mirror yaw (+90 / -90 about Z)
        left = {"xyz": [0.0, half, 0.0], "rpy": [0.0, 0.0, np.pi / 2]}
        right = {"xyz": [0.0, -half, 0.0], "rpy": [0.0, 0.0, -np.pi / 2]}
    else:  # mirrored_rz: mirror the user-specified base yaw (+rz / -rz)
        left = {"xyz": [0.0, half, 0.0], "rpy": [0.0, 0.0, rz]}
        right = {"xyz": [0.0, -half, 0.0], "rpy": [0.0, 0.0, -rz]}

    if left_override:
        left.update(left_override)
    if right_override:
        right.update(right_override)

    return {
        "left": _transform_from_xyz_rpy(left["xyz"], left["rpy"]),
        "right": _transform_from_xyz_rpy(right["xyz"], right["rpy"]),
    }


# --------------------------------------------------------------------------- #
# Base-robot resolution
# --------------------------------------------------------------------------- #


def _resolve_base_cfg(base_robot: str | dict) -> RobotCfg:
    """Resolve a ``base_robot`` spec to a constructed single-arm cfg.

    Args:
        base_robot: Either a registry key (e.g. ``"ur5"``) or an explicit
            ``{"type": "ur5", "init": {...}}`` mapping for passing extra
            base-robot init params.

    Returns:
        A constructed single-arm :class:`RobotCfg`.

    Raises:
        ValueError: If the key is not in the shared robot catalog.
    """
    if isinstance(base_robot, dict):
        key = base_robot.get("type")
        init = base_robot.get("init", {}) or {}
    else:
        key = base_robot
        init = {}
    return resolve_robot_cfg(key, init)


# --------------------------------------------------------------------------- #
# Engine
# --------------------------------------------------------------------------- #


def _mirror_joint_drive_props(
    base_drive: JointDrivePropertiesCfg, name_case: dict[str, str] | None = None
) -> JointDrivePropertiesCfg:
    """Mirror a single-arm drive config across left/right arms.

    Scalar fields apply to all joints uniformly and are copied verbatim. A
    regex->value dict (per-joint-index drive) is mirrored by uppercasing each
    pattern and emitting ``LEFT_`` / ``RIGHT_`` variants, matching the
    assembled (prefixed) joint names.

    .. note::
        Regex-pattern mirroring is best-effort. It prepends the side prefix and
        then applies the configured joint name case, so it stays aligned with
        the assembled URDF naming policy.

    Args:
        base_drive: The single-arm :class:`JointDrivePropertiesCfg`.
        name_case: Optional joint/link case policy, matching
            :class:`~embodichain.lab.sim.cfg.URDFCfg`.

    Returns:
        A fresh :class:`JointDrivePropertiesCfg` for the dual arm.
    """
    new = type(base_drive)(drive_type=base_drive.drive_type)
    properties = [*_DRIVE_PROPS, "target_mode"]
    for prop in properties:
        val = getattr(base_drive, prop, None)
        if val is None:
            continue
        if isinstance(val, dict):
            mirrored: Dict[str, object] = {}
            for pattern, v in val.items():
                mirrored[_prefixed_name(str(pattern), "left_", "joint", name_case)] = v
                mirrored[_prefixed_name(str(pattern), "right_", "joint", name_case)] = v
            setattr(new, prop, mirrored)
        else:
            setattr(new, prop, val)
    return new


def _populate_dual_cfg(
    cfg: RobotCfg,
    base_cfg: RobotCfg,
    mounts: Dict[str, np.ndarray],
    *,
    dual_part: bool,
    arm_part: str,
) -> None:
    """Populate ``cfg`` (in place) with the dual-arm derivation of ``base_cfg``.

    Args:
        cfg: The target :class:`RobotCfg` (typically a ``DualArmRobotCfg``).
        base_cfg: A constructed single-arm robot cfg.
        mounts: ``{"left": T, "right": T}`` 4x4 mount transforms.
        dual_part: Whether to emit a ``"dual_arm"`` composite control part.
        arm_part: The base cfg's manipulator part name (default ``"arm"``).

    Raises:
        ValueError: If ``base_cfg`` lacks the ``arm_part`` control part or URDF
            component.
    """
    base_control = base_cfg.control_parts or {}
    if arm_part not in base_control:
        raise ValueError(
            f"Base robot cfg has no control part {arm_part!r} (available: "
            f"{list(base_control.keys())}). Set `arm_part` to the base robot's "
            f"manipulator part name."
        )

    base_solver_map = base_cfg.solver_cfg
    if isinstance(base_solver_map, dict):
        if arm_part not in base_solver_map:
            raise ValueError(
                f"Base robot solver_cfg has no part {arm_part!r} (available: "
                f"{list(base_solver_map.keys())})."
            )
        base_solver: SolverCfg = base_solver_map[arm_part]
    else:
        base_solver = base_solver_map

    base_components = base_cfg.urdf_cfg.components if base_cfg.urdf_cfg else {}
    if arm_part not in base_components:
        raise ValueError(
            f"Base robot urdf_cfg has no component {arm_part!r} (available: "
            f"{list(base_components.keys())})."
        )
    arm_urdf = base_components[arm_part]["urdf_path"]

    # A solver whose ``urdf_path`` is None adopts the *assembled* dual URDF at
    # ``Robot.init_solver`` time (e.g. OPW/SRS pk-based solvers), so its link
    # names must be prefixed to match the assembled URDF. A solver whose
    # ``urdf_path`` is pinned to the single-arm URDF (e.g. ``URSolverCfg``, set
    # in ``__post_init__``) operates arm-local, so link names stay unprefixed
    # and must match the single-arm URDF. This keeps FK/IK consistent per arm.
    use_assembled = getattr(base_solver, "urdf_path", None) is None

    cfg.uid = f"DualArm_{base_cfg.uid}" if base_cfg.uid else "DualArmRobot"

    cfg.urdf_cfg = URDFCfg(
        components=[
            {
                "component_type": comp_type,
                "urdf_path": arm_urdf,
                "transform": mounts[side],
            }
            for side, comp_type, _ in _SIDES
        ]
    )
    from copy import deepcopy
    from embodichain.toolkits.urdf_assembly.name_normalizer import NameNormalizer

    cfg.urdf_cfg.name_case = deepcopy(base_cfg.urdf_cfg.name_case)
    name_case = cfg.urdf_cfg.name_case
    normalizer = NameNormalizer(name_case)
    hand_joint_maps = {side: {} for side, _, _ in _SIDES}
    hand_link_maps = {side: {} for side, _, _ in _SIDES}
    for side, _, prefix in _SIDES:
        for binding in base_cfg.gripper_bindings.values():
            for native, actual in binding["joint_names"].items():
                hand_joint_maps[side][actual] = normalizer.component_name(
                    "joint", native, prefix
                )
            for native, actual in binding["link_names"].items():
                hand_link_maps[side][actual] = normalizer.component_name(
                    "link", native, prefix
                )
            for field, native_field in (
                ("root_link", "root_link"),
                ("reference_link", "reference_link"),
            ):
                if binding.get(field):
                    hand_link_maps[side][binding[field]] = normalizer.component_name(
                        "link", binding["defaults"][native_field], prefix
                    )

    # control_parts: duplicate every base part into left_/right_ with prefixed
    # joint names (generic over all base parts, e.g. arm *and* eef).
    new_control: Dict[str, List[str]] = {}
    for part_name, joints in base_control.items():
        for side, _comp, prefix in _SIDES:
            new_control[f"{side}_{part_name}"] = [
                hand_joint_maps[side].get(
                    j, _prefixed_name(j, prefix, "joint", name_case)
                )
                for j in joints
            ]
    if dual_part:
        new_control["dual_arm"] = (
            new_control[f"left_{arm_part}"] + new_control[f"right_{arm_part}"]
        )
    cfg.control_parts = new_control

    # solver_cfg: one solver per arm. ``replace`` makes a fresh instance per side
    # (init_solver mutates urdf_path/joint_names in place, so sharing one
    # instance across sides would corrupt them).
    new_solver: Dict[str, SolverCfg] = {}
    for side, _comp, prefix in _SIDES:
        if use_assembled:
            root = _prefixed_name(base_solver.root_link_name, prefix, "link", name_case)
            end = hand_link_maps[side].get(
                base_solver.end_link_name,
                _prefixed_name(base_solver.end_link_name, prefix, "link", name_case),
            )
        else:
            root = base_solver.root_link_name
            end = base_solver.end_link_name
        new_solver[f"{side}_{arm_part}"] = base_solver.replace(
            root_link_name=root, end_link_name=end
        )
    cfg.solver_cfg = new_solver

    cfg.joint_drive_props = _mirror_joint_drive_props(
        base_cfg.joint_drive_props, name_case
    )
    cfg.mimic_compliance = None
    if base_cfg.mimic_compliance is not None:
        cfg.mimic_compliance = {
            hand_joint_maps[side].get(
                name, _prefixed_name(name, prefix, "joint", name_case)
            ): compliance.copy()
            for side, _comp, prefix in _SIDES
            for name, compliance in base_cfg.mimic_compliance.items()
        }
    cfg.attrs = base_cfg.attrs.copy()
    cfg.root_props = base_cfg.root_props.copy()

    # Preserve explicitly bound hands when composing a complete single-arm model.
    cfg.gripper_bindings = {}
    for side, _comp, prefix in _SIDES:
        for instance, original in base_cfg.gripper_bindings.items():
            binding = deepcopy(original)
            declaration = binding["declaration"]
            declaration["motion_part"] = f"{side}_{declaration['motion_part']}"
            declaration["control_part"] = f"{side}_{declaration['control_part']}"
            component = declaration.get("component_type")
            if declaration["mode"] == "mounted":
                source = base_components[component]
                declaration["component_type"] = f"{side}_{component}"
                cfg.urdf_cfg.component_prefix.append(
                    (declaration["component_type"], prefix)
                )
                cfg.urdf_cfg.add_component(
                    declaration["component_type"],
                    source["urdf_path"],
                    source["transform"],
                    **source.get("params", {}),
                )
            else:
                declaration["component_type"] = f"{side}_{arm_part}"
            for field, kind in (("joint_names", "joint"), ("link_names", "link")):
                binding[field] = {
                    native: normalizer.component_name(kind, native, prefix)
                    for native, actual in binding[field].items()
                }
            binding["root_link"] = normalizer.component_name(
                "link", binding["defaults"]["root_link"], prefix
            )
            if binding.get("reference_link"):
                binding["reference_link"] = normalizer.component_name(
                    "link", binding["defaults"]["reference_link"], prefix
                )
            new_instance = f"{side}_{instance}"
            binding["defaults"]["binding"] = {
                "instance": new_instance,
                **deepcopy(declaration),
            }
            cfg.gripper_bindings[new_instance] = binding
    if base_cfg.gripper_bindings:
        import xml.etree.ElementTree as ET
        from embodichain.utils.string import resolve_matching_names_values

        limits = base_cfg.qpos_limits
        source_path = base_cfg.fpath or deepcopy(base_cfg.urdf_cfg).assemble_urdf()
        source_names = [
            joint.get("name")
            for joint in ET.parse(source_path).findall("joint")
            if joint.get("type") != "fixed"
        ]
        if isinstance(limits, dict):
            _, names, values = resolve_matching_names_values(limits, source_names)
            limits = dict(zip(names, values))
        elif limits is not None:
            if hasattr(limits, "detach"):
                limits = limits.detach().cpu().numpy()
            rows = np.asarray(limits)
            if rows.shape != (len(source_names), 2):
                raise ValueError(
                    "Base qpos_limits must match complete source-order joints."
                )
            limits = dict(zip(source_names, rows.tolist()))
        if limits is not None:
            cfg.qpos_limits = {
                hand_joint_maps[side].get(
                    name, _prefixed_name(name, prefix, "joint", name_case)
                ): deepcopy(value)
                for side, _comp, prefix in _SIDES
                for name, value in limits.items()
            }
        # Resolve authored joint/control-part rules before renaming so regexes
        # and custom hand prefixes use the same final names as assembly.
        from embodichain.lab.sim.spawn.descriptors import _joint_property_matches

        for prop in (*_DRIVE_PROPS, "target_mode"):
            configured = getattr(base_cfg.joint_drive_props, prop, None)
            if isinstance(configured, dict):
                resolved = _joint_property_matches(
                    configured,
                    source_names,
                    property_name=prop,
                    numeric_only=prop != "target_mode",
                    control_parts=base_control,
                )
                setattr(
                    cfg.joint_drive_props,
                    prop,
                    {
                        hand_joint_maps[side].get(
                            name, _prefixed_name(name, prefix, "joint", name_case)
                        ): deepcopy(value)
                        for side, _comp, prefix in _SIDES
                        for name, value in resolved
                    },
                )


def build_dual_arm_cfg(
    base_cfg: RobotCfg,
    mounts: Dict[str, np.ndarray],
    *,
    dual_part: bool = True,
    arm_part: str = "arm",
) -> "DualArmRobotCfg":
    """Build a dual-arm cfg from a single-arm robot cfg.

    Args:
        base_cfg: A constructed single-arm :class:`RobotCfg` following the
            ``"arm"`` convention.
        mounts: ``{"left": T, "right": T}`` 4x4 mount transforms from
            :func:`resolve_mounts`.
        dual_part: Whether to include a ``"dual_arm"`` composite control part.
        arm_part: The base cfg's manipulator part name.

    Returns:
        A populated :class:`DualArmRobotCfg`.

    Example:

        base = URRobotCfg.from_dict({"robot_type": "ur5"})
        mounts = resolve_mounts({"preset": "side_by_side", "separation": 0.6})
        cfg = build_dual_arm_cfg(base, mounts)
    """
    cfg = DualArmRobotCfg()
    _populate_dual_cfg(cfg, base_cfg, mounts, dual_part=dual_part, arm_part=arm_part)
    return cfg


# --------------------------------------------------------------------------- #
# Wrapper cfg -- dict/YAML entry point
# --------------------------------------------------------------------------- #


@configclass
class DualArmRobotCfg(RobotCfg):
    """Configuration for a dual-manipulator composed from a single-arm robot.

    Two identical arms (the ``base_robot``) are mounted on a shared synthetic
    ``base_link``. The left/right ``control_parts``, per-arm ``solver_cfg`` and
    mirrored ``joint_drive_props`` are derived automatically by
    :func:`build_dual_arm_cfg`.
    The base robot's ``mimic_compliance`` entries are copied to the
    corresponding master joints on both assembled arms.

    .. code-block:: python

        cfg = DualArmRobotCfg.from_dict(
            {"base_robot": "ur5",
             "mount": {"preset": "side_by_side", "separation": 0.6}}
        )
        robot = sim.add_robot(cfg=cfg)
    """

    base_robot: str | dict = "ur10"
    """Registry key (e.g. ``"ur5"``) or ``{"type": ..., "init": {...}}``."""

    arm_part: str = "arm"
    """Name of the base robot's manipulator control part."""

    dual_part: bool = True
    """Whether to emit a ``"dual_arm"`` composite control part."""

    mount: dict = field(default_factory=lambda: dict(_DEFAULT_MOUNT))
    """Mount configuration consumed by :func:`resolve_mounts`."""

    @classmethod
    def from_dict(cls, init_dict: dict) -> "DualArmRobotCfg":
        """Initialize from a dictionary.

        Args:
            init_dict: Configuration dict. ``base_robot``, ``mount``,
                ``arm_part`` and ``dual_part`` drive the dual-arm derivation;
                all other recognized :class:`RobotCfg` keys are merged on top
                via :func:`merge_robot_cfg`.

        Returns:
            A ``DualArmRobotCfg`` instance.
        """
        cfg = cls()
        cfg._build_defaults(init_dict)
        return merge_robot_cfg(cfg, init_dict)

    def _build_defaults(self, init_dict: dict | None = None) -> None:
        """Populate default urdf/control/solver/physics for the dual arm.

        Args:
            init_dict: The raw override dict passed to ``from_dict``.
        """
        init_dict = init_dict or {}
        base_robot = init_dict.get("base_robot", self.base_robot)
        arm_part = init_dict.get("arm_part", self.arm_part)
        dual_part = init_dict.get("dual_part", self.dual_part)
        mount_cfg = init_dict.get("mount", self.mount)

        base_cfg = _resolve_base_cfg(base_robot)
        mounts = resolve_mounts(mount_cfg)

        _populate_dual_cfg(
            self, base_cfg, mounts, dual_part=dual_part, arm_part=arm_part
        )

        # Store the user-facing inputs so to_dict()/from_dict() round-trips.
        self.base_robot = base_robot
        self.arm_part = arm_part
        self.dual_part = dual_part
        self.mount = mount_cfg

    @property
    def _pk_urdf_path(self) -> str | None:
        """Single-arm URDF used for the per-arm FK/IK serial chain.

        Both arms are kinematically identical, so the left arm's URDF suffices.
        Returns ``None`` before :meth:`_build_defaults` has populated
        ``urdf_cfg`` (the property is queried by ``@configclass`` post-init
        before defaults are applied).
        """
        if self.urdf_cfg is None or "left_arm" not in self.urdf_cfg.components:
            return None
        return self.urdf_cfg.components["left_arm"]["urdf_path"]

    def build_pk_serial_chain(
        self, device: torch.device = torch.device("cpu"), **kwargs
    ) -> Dict[str, "pk.SerialChain"]:
        """Build the per-arm pytorch-kinematics serial chains.

        Each chain uses its own solver root and end frames. Assembled frame
        names are mapped back to the single-arm URDF names using the component
        prefix and link case policy; already arm-local names are preserved.
        Joint names and transforms remain local to the arm URDF.

        Args:
            device: The device to move the chains to. Defaults to CPU.
            **kwargs: Additional arguments for building the serial chains.

        Returns:
            A ``{"left_arm": chain, "right_arm": chain}`` mapping.
        """
        from embodichain.lab.sim.utility.solver_utils import (
            create_pk_serial_chain,
        )

        urdf_path = self._pk_urdf_path
        link_names = [
            link.attrib["name"] for link in ET.parse(urdf_path).findall("link")
        ]
        chains = {}
        for side, _component, prefix in _SIDES:
            part = f"{side}_{self.arm_part}"
            solver = self.solver_cfg[part]
            local_names = {
                _prefixed_name(name, prefix, "link", self.urdf_cfg.name_case): name
                for name in link_names
            }
            # Keep actual local names intact, including any authored side prefix.
            local_names.update({name: name for name in link_names})
            chains[part] = create_pk_serial_chain(
                urdf_path=urdf_path,
                device=device,
                end_link_name=local_names.get(
                    solver.end_link_name, solver.end_link_name
                ),
                root_link_name=local_names.get(
                    solver.root_link_name, solver.root_link_name
                ),
            )
        return chains


if __name__ == "__main__":
    import argparse

    np.set_printoptions(precision=5, suppress=True)

    from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
    from embodichain.lab.sim.cfg import RenderCfg, physics_cfg_for_backend

    parser = argparse.ArgumentParser(description="Launch a dual-arm robot")
    parser.add_argument(
        "--physics",
        choices=("default", "newton"),
        default="default",
        help="Physics backend to launch (default: default).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Runtime device override; otherwise the selected backend default is used.",
    )
    args = parser.parse_args()

    config = SimulationManagerCfg(
        headless=True,
        device=args.device,
        num_envs=1,
        physics_cfg=physics_cfg_for_backend(args.physics),
        render_cfg=RenderCfg(renderer="fast-rt"),
    )
    with SimulationManager(config) as sim:
        cfg = DualArmRobotCfg.from_dict(
            {
                "base_robot": "ur5",
                "mount": {"preset": "side_by_side", "separation": 0.6},
                "init_qpos": [
                    0.0,
                    0.0,
                    -1.57,
                    -1.57,
                    1.57,
                    1.57,
                    -1.57,
                    -1.57,
                    -1.57,
                    -1.57,
                    0.0,
                    0.0,
                ],
            }
        )
        robot = sim.add_robot(cfg=cfg)
        sim.prepare()
        sim.open_viewer()

        # Round-trip check: from_dict(to_dict()) reproduces the cfg.
        cfg2 = DualArmRobotCfg.from_dict(cfg.to_dict())
        assert cfg2.base_robot == cfg.base_robot
        assert cfg2.control_parts == cfg.control_parts
        print(f"DualArm robot added ({cfg.base_robot}); round-trip OK.")

        from IPython import embed

        embed()  # noqa: F401
