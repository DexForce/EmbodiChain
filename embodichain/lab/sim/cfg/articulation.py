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

"""Articulation-root, per-link, joint, and articulation configuration."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import MISSING, field, fields
from enum import Enum
import numbers
from typing import Any, Dict, List, Literal, Sequence

import numpy as np
import torch

from embodichain.utils import configclass, is_configclass, logger

from .visuals import GaussianSplatCfg, VisualElementCfg, _visual_elements
from .asset import AssetPhysicsMode, ObjectBaseCfg, _resolve_asset_physics_mode
from .source import UsdSourceCfg, _raise_removed_source_fields, _usd_source_from_value
from .rigid import (
    RigidBodyPhysicsCfg,
    _rigid_body_physics_from_dict,
)

__all__ = [
    "ArticulationRootPropertiesCfg",
    "LinkPhysicsOverrideCfg",
    "link_attrs_from_dict",
    "JointDrivePropertiesCfg",
    "NewtonJointDrivePropertiesCfg",
    "MimicComplianceCfg",
    "ArticulationCfg",
]


def _normalize_joint_target_mode(value: object) -> int:
    """Normalize a portable joint target mode to its backend integer value."""
    if isinstance(value, str):
        normalized = value.replace("-", "_").lower()
        modes = {
            "none": 0,
            "position": 1,
            "velocity": 2,
            "position_velocity": 3,
            "effort": 4,
        }
        if normalized not in modes:
            raise ValueError(
                f"Unsupported joint target mode {value!r}; expected one of "
                f"{tuple(modes)}."
            )
        return modes[normalized]
    if isinstance(value, numbers.Integral) and not isinstance(value, bool):
        mode = int(value)
        if 0 <= mode <= 4:
            return mode
        raise ValueError("Joint target-mode integers must be in [0, 4].")
    raise TypeError("Joint target mode must be a string or an integer in [0, 4].")


@configclass
class ArticulationRootPropertiesCfg:
    """Articulation-root properties shared by robot definitions.

    ``fixed_base`` and ``self_collision_enabled`` are consumed by both
    backends. ``sleep_threshold`` and the solver-iteration fields are supported
    only by the Default backend and are ignored by Newton. Unset values
    preserve USD intent; URDF and procedural imports resolve to a fixed root
    without self-collision.
    The ``newton_mimic_solref`` and ``newton_mimic_solimp`` fields apply only
    to MuJoCo equality rows.
    """

    fixed_base: bool | None = None
    """Whether the articulation root is rigidly fixed to the world frame.

    Set to ``None`` to preserve the source value or backend/import default.
    """

    self_collision_enabled: bool | None = None
    """Whether non-filtered link pairs in the articulation may self-collide.

    Newton may still apply source-authored or Spawn-owned filtering to adjacent
    parent-child bodies. Set to ``None`` to preserve the source value or
    backend/import default.
    """

    sleep_threshold: float | None = None
    """Default-only articulation sleep threshold; Newton ignores this field."""

    min_position_iters: int | None = None
    """Default-only minimum root position-solver iterations (1 to 255)."""

    min_velocity_iters: int | None = None
    """Default-only minimum root velocity-solver iterations (0 to 255)."""

    newton_mimic_solref: tuple[float, float] | None = None
    """Optional MuJoCo-Warp equality time constant and damping ratio.

    Applies only to this articulation's mimic constraints, independently of
    :attr:`newton_mimic_stabilizer`. ``None`` retains the native reference unless
    the stabilizer is enabled, in which case its compliance approximation applies.
    Explicit values
    use MuJoCo's positive, mass-scaled convention; timestep safety remains
    enforced by the native solver. This does not change URDF mimic ratios.
    """

    newton_mimic_solimp: tuple[float, float, float, float, float] | None = None
    """Optional MuJoCo-Warp impedance curve for this articulation's mimics.

    Uses ``(dmin, dmax, width, midpoint, power)``. ``None`` preserves the
    imported equality impedance. Explicit values do not enable follower drives.
    Contact impedance is configured separately.
    """

    newton_sleep_policy: Literal["auto", "allowed", "never", "init"] | None = field(
        default=None, kw_only=True
    )
    """Newton MuJoCo policy for each movable tree. None preserves source defaults.

    Select eligibility independently of the solver's opt-in sleeping switch.
    Use ``allowed`` for passive trees with actuators, ``never`` to keep them
    awake, or ``init`` to start eligible trees asleep.
    """

    newton_gravity_compensation: float | None = None
    """MuJoCo link-weight compensation fraction in [0, 1], on Newton only.

    ``None`` preserves the source/default policy; zero retains gravity and one
    compensates every link in this articulation. Payload gravity and contact
    reactions remain active. This creation setting applies in both asset
    physics modes, independently of DexUni's coupling policy. The finalized
    Newton solver must support MuJoCo gravity compensation.
    """

    newton_mimic_stabilizer: bool = False
    """Whether URDF mimic joints are tuned toward Default-backend behavior.

    ``False`` (default) keeps the configured follower drives and Newton's
    native mimic constraint, as a plain DexSim scene does; reset starts each
    follower on its mimic relation so the constraint does not kick on the
    first step. On MuJoCo-Warp and
    DexUni, ``True`` opts in to a Default-parity stabilizer: each mimic
    follower's drive becomes one percent of its leader's gains (replacing the
    follower gains in :attr:`ArticulationCfg.joint_drive_props`), follower
    targets follow the mimic relation, and the MuJoCo equality ``solref`` is
    retuned.
    """

    def __post_init__(self) -> None:
        """Require the two values consumed by the atomic Default setter."""
        if self.newton_sleep_policy not in (None, "auto", "allowed", "never", "init"):
            raise ValueError(
                "newton_sleep_policy must be auto, allowed, never or init."
            )
        if (self.min_position_iters is None) != (self.min_velocity_iters is None):
            raise ValueError(
                "Articulation-root min_position_iters and min_velocity_iters "
                "must be configured together."
            )
        if self.newton_mimic_solref is not None:
            values = np.asarray(self.newton_mimic_solref, dtype=float)
            if (
                values.shape != (2,)
                or not np.isfinite(values).all()
                or (values <= 0).any()
            ):
                raise ValueError(
                    "newton_mimic_solref requires two finite positive values."
                )
        if self.newton_mimic_solimp is not None:
            values = np.asarray(self.newton_mimic_solimp, dtype=float)
            if (
                values.shape != (5,)
                or not np.isfinite(values).all()
                or not (0 <= values[0] <= values[1] <= 1)
                or values[2] <= 0
                or not (0 <= values[3] <= 1)
                or values[4] < 1
            ):
                raise ValueError(
                    "newton_mimic_solimp requires a valid five-value impedance curve."
                )

    @classmethod
    def from_dict(
        cls,
        init_dict: Mapping[str, Any],
    ) -> ArticulationRootPropertiesCfg:
        """Parse articulation-root properties without a backend subtype."""
        return cls(**dict(init_dict))


_REMOVED_ARTICULATION_CFG_FIELDS = {
    "fix_base": "root_props.fixed_base",
    "disable_self_collision": (
        "root_props.self_collision_enabled (invert the old boolean)"
    ),
    "sleep_threshold": "root_props.sleep_threshold",
    "min_position_iters": "root_props.min_position_iters",
    "min_velocity_iters": "root_props.min_velocity_iters",
    "articulation_props": "root_props",
    "drive_pros": "joint_drive_props",
    "joint_props": "joint_drive_props",
}


def _raise_removed_articulation_cfg_fields(init_dict: Mapping[str, Any]) -> None:
    """Reject removed flat articulation fields with actionable replacements."""
    _raise_removed_source_fields(init_dict)
    removed = _REMOVED_ARTICULATION_CFG_FIELDS.keys() & init_dict.keys()
    if not removed:
        return
    replacements = ", ".join(
        f"{name} -> {_REMOVED_ARTICULATION_CFG_FIELDS[name]}"
        for name in sorted(removed)
    )
    raise ValueError(f"Removed ArticulationCfg fields: {replacements}.")


@configclass
class LinkPhysicsOverrideCfg:
    """Partial physics overlay for a selected set of articulation links.

    Regex/control-group resolution happens before Spawn updates exact source
    link names.  A link may match only one override group.
    """

    link_names_expr: list[str] = MISSING
    """Regular expressions matched against complete source link names."""

    attrs: RigidBodyPhysicsCfg = RigidBodyPhysicsCfg()
    """Partial grouped overlay for the selected links.

    Configure source-inertia recomputation through
    :attr:`RigidBodyPhysicsCfg.mass_props`.
    """

    @classmethod
    def from_dict(cls, init_dict: Dict[str, Any]) -> LinkPhysicsOverrideCfg:
        """Initialize the configuration from a dictionary."""
        if "replace_inertial" in init_dict:
            raise ValueError(
                "LinkPhysicsOverrideCfg.replace_inertial was removed; use "
                "attrs.mass_props.recompute_inertia instead."
            )
        cfg = cls()
        for key, value in init_dict.items():
            if key == "attrs" and isinstance(value, dict):
                setattr(cfg, key, _rigid_body_physics_from_dict(value))
            elif hasattr(cfg, key):
                setattr(cfg, key, value)
            else:
                logger.log_warning(
                    f"Key '{key}' not found in {cfg.__class__.__name__}."
                )
        return cfg


def link_attrs_from_dict(
    value: dict[str, Any],
) -> dict[str, LinkPhysicsOverrideCfg]:
    """Parse a ``link_attrs`` mapping from YAML/JSON-style dicts."""
    link_attrs: dict[str, LinkPhysicsOverrideCfg] = {}
    for group_name, group_cfg in value.items():
        if isinstance(group_cfg, LinkPhysicsOverrideCfg):
            link_attrs[group_name] = group_cfg
        elif isinstance(group_cfg, dict):
            link_attrs[group_name] = LinkPhysicsOverrideCfg.from_dict(group_cfg)
        else:
            raise TypeError(
                f"link_attrs['{group_name}'] must be a dict or "
                f"LinkPhysicsOverrideCfg, got {type(group_cfg)}."
            )
    return link_attrs


class _RobotDriveDefault(float, Enum):
    """Numeric fallback for robot drives without a configured effort limit."""

    MAX_EFFORT = 1e10


@configclass
class JointDrivePropertiesCfg:
    """Portable joint-drive and joint-dynamics properties.

    A scalar applies to every resolved joint.  A dictionary maps exact joint
    names, full-match regular expressions, or robot control-part names to
    values; exact/regex rules override broader control-part rules.  ``None``
    preserves source/backend ownership of a field.

    ``drive_type`` retains the Default drive response (force, acceleration, or
    disabled), while ``target_mode`` selects the commanded target components.
    Spawn resolves the two concepts before lowering them to the Default drive
    descriptor and Newton ``JointDofConfig``.

    Effort and velocity limits, friction, and armature share the same matching
    rules and descriptor compilation boundary as the actuator target and gains.

    Newton stores all fields in the model, but individual solvers may ignore
    limits, friction, armature, or target modes; consult the `Newton solver
    feature matrix
    <https://newton-physics.github.io/newton/latest/solvers/index.html>`_.
    """

    drive_type: Literal["force", "acceleration", "none"] | None = None
    """Joint drive type to apply.

    On the Default backend, ``"force"`` applies a force/torque drive,
    ``"acceleration"`` applies a mass-independent acceleration drive, and
    ``"none"`` disables the drive. Newton has no acceleration-drive
    equivalent. Unless :attr:`target_mode` is explicit, ``"force"`` and
    ``"acceleration"`` select ``"position_velocity"`` while ``"none"``
    selects ``"none"``.
    """

    target_mode: (
        Literal[
            "none",
            "position",
            "velocity",
            "position_velocity",
            "effort",
        ]
        | Dict[
            str,
            Literal[
                "none",
                "position",
                "velocity",
                "position_velocity",
                "effort",
            ]
            | int,
        ]
        | int
        | None
    ) = None
    """Portable actuator target mode, as a scalar or joint-rule mapping.

    Accepted names and integer values are ``"none"``/``0`` (passive),
    ``"position"``/``1``, ``"velocity"``/``2``,
    ``"position_velocity"``/``3``, and ``"effort"``/``4``. Default emulates
    these modes through its drive mode and effective gains. Newton authors the
    corresponding ``JointTargetMode``; solvers without native target-mode
    support use deterministic gain-based fallbacks where possible.
    """

    stiffness: Dict[str, float] | float | None = None
    """Proportional position gain of the joint drive.

    The unit depends on the joint model:

    * For linear joints, the unit is kg-m/s^2 (N/m).
    * For angular joints, the unit is kg-m^2/s^2/rad (N-m/rad).
    """

    damping: Dict[str, float] | float | None = None
    """Derivative velocity gain of the joint drive.

    The unit depends on the joint model:

    * For linear joints, the unit is kg-m/s (N-s/m).
    * For angular joints, the unit is kg-m^2/s/rad (N-m-s/rad).
    """

    limit_stiffness: Dict[str, float] | float | None = None
    """Newton joint-limit restoring gain, separate from the drive stiffness.

    Scalars and joint-rule mappings follow :attr:`stiffness`. ``None`` keeps
    the source/backend limit gain. With Newton's MuJoCo solver, explicitly
    setting both limit gains to zero selects MuJoCo's default limit response
    (``solref=[0.02, 1.0]``); it does not remove the joint limits. Other Newton
    solvers interpret these gains according to their joint-limit model.
    """

    limit_damping: Dict[str, float] | float | None = None
    """Newton joint-limit damping gain, separate from the drive damping.

    ``None`` keeps the source/backend value. See :attr:`limit_stiffness` for
    the MuJoCo solver's explicit-zero behavior. The Default backend does not
    consume either Newton limit gain.
    """

    max_effort: Dict[str, float] | float | None = None
    """Maximum drive effort [N for prismatic, N*m for revolute joints].

    The value is authored for both backends, but the selected Newton solver may
    not enforce it.
    """

    max_velocity: Dict[str, float] | float | None = None
    """Maximum joint speed [m/s for prismatic, rad/s for revolute joints].

    The value is authored for both backends, but support is solver-dependent in
    Newton.
    """

    friction: Dict[str, float] | float | None = None
    """Passive friction value applied along the joint degree of freedom.

    Interpretation and enforcement are backend/solver-dependent.
    """

    armature: Dict[str, float] | float | None = None
    """Artificial inertia added to the joint-space diagonal.

    Units depend on the joint model:

    * For prismatic (linear) joints, the unit is mass [kg].
    * For revolute (angular) joints, the unit is mass * scene_length^2 [kg-m^2].

    Armature changes the physical model and should normally reflect actuator or
    gearbox inertia.  Newton solver support varies.
    """

    def _resolve_modes(self) -> tuple[object, str | None]:
        """Resolve the target default implied by the original drive type."""
        target_mode = self.target_mode
        drive_type = self.drive_type
        if drive_type not in {None, "force", "acceleration", "none"}:
            raise ValueError(f"Unsupported joint drive type {drive_type!r}.")
        if target_mode is None:
            target_mode = {
                None: None,
                "force": "position_velocity",
                "acceleration": "position_velocity",
                "none": "none",
            }[drive_type]
        return target_mode, drive_type

    @classmethod
    def from_dict(
        cls,
        init_dict: Dict[str, Any],
        *,
        defaults: JointDrivePropertiesCfg | None = None,
    ) -> JointDrivePropertiesCfg:
        """Initialize the configuration from a dictionary.

        Args:
            init_dict: Joint-drive properties to override.
            defaults: Optional base properties whose unspecified values are
                preserved. If omitted, the class defaults are used.

        Returns:
            Parsed joint-drive properties.
        """
        data = dict(init_dict)
        backend = str(data.pop("backend", "common")).replace("-", "_").lower()
        wants_newton = backend == "newton"
        if backend not in {"common", "default", "newton"}:
            raise ValueError(
                "joint_drive_props.backend must be 'common', 'default', or 'newton', "
                f"got {backend!r}."
            )
        if wants_newton and not isinstance(defaults, NewtonJointDrivePropertiesCfg):
            cfg = NewtonJointDrivePropertiesCfg()
            if defaults is not None:
                for item in fields(JointDrivePropertiesCfg):
                    setattr(cfg, item.name, getattr(defaults, item.name))
        else:
            cfg = defaults.copy() if defaults is not None else cls()
        for key, value in data.items():
            if hasattr(cfg, key):
                setattr(cfg, key, value)
            else:
                logger.log_warning(
                    f"Key '{key}' not found in {cfg.__class__.__name__}."
                )
        return cfg

    @property
    def has_explicit_max_effort(self) -> bool:
        """Whether the caller supplied an override for a source-authored limit."""
        return (
            self.max_effort is not None
            and self.max_effort is not _RobotDriveDefault.MAX_EFFORT
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize joint properties with their backend subtype."""
        data = {item.name: getattr(self, item.name) for item in fields(self)}
        if self.max_effort is _RobotDriveDefault.MAX_EFFORT:
            del data["max_effort"]
        if isinstance(self, NewtonJointDrivePropertiesCfg):
            data["backend"] = "newton"
        return data


@configclass
class NewtonJointDrivePropertiesCfg(JointDrivePropertiesCfg):
    """Joint-drive configuration with Newton-specific passive dynamics.

    ``target_mode`` is now portable and lives on
    :class:`JointDrivePropertiesCfg`. The subtype remains so existing
    ``backend="newton"`` dictionaries and round trips retain their type. Use
    the common class when no Newton-specific dynamics are required.
    """

    passive_damping: dict[str, float] | float | None = None
    """Nonnegative passive joint damping, independent of drive damping.

    Uses the same joint-name, regex and robot control-part rules as the drive
    gains. Apply it with ``asset_physics_mode='overlay'``; ``None`` preserves
    source damping. Unlike :attr:`damping`, this
    lowers to Newton's ``JointDofConfig.damping`` and remains active when the
    drive target mode is ``none`` or ``effort``. It requires Newton and is
    consumed by MuJoCo-backed solvers, including dynamic DexUni.
    """

    actuator_effort_limit: bool = False
    """Also clamp each drive actuator of a driven joint to :attr:`max_effort`.

    By default Newton's MuJoCo solvers enforce :attr:`max_effort` on the joint
    (MuJoCo ``actfrcrange``). With this flag the limit is additionally authored
    on the joint's actuator (MuJoCo ``forcerange``), which is how a MuJoCo
    ``position`` actuator with ``forcerange`` is defined. The clamped force is
    the same, but MuJoCo's implicit integrators drop the velocity derivative of
    an actuator only while its own force range saturates it, so the two forms
    integrate differently while the drive is saturated. Requires a MuJoCo-backed
    Newton solver (``dexuni``, ``mujoco_warp``, or ``mjwarp``) and an explicit
    finite nonnegative :attr:`max_effort` (not the implicit :class:`RobotCfg`
    default) on at least one driven joint.
    """


@configclass
class MimicComplianceCfg:
    """DexSim Default compliance for the followers of one mimic master.

    Both parameters must be finite and nonnegative. Use zero for both
    parameters to request hard coupling. The source multiplier and offset
    continue to define each follower's relation to the master.
    """

    natural_frequency: float = field()
    """Native mimic constraint natural frequency."""

    damping_ratio: float = field()
    """Dimensionless native mimic constraint damping ratio."""

    def __post_init__(self) -> None:
        """Validate the parameters before they are converted to native floats."""
        max_float = float(np.finfo(np.float32).max)
        for name in ("natural_frequency", "damping_ratio"):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(
                value, numbers.Real
            ):
                raise TypeError(f"Mimic compliance {name} must be a real number.")
            if not 0 <= value <= max_float:
                raise ValueError(
                    f"Mimic compliance {name} must be finite, nonnegative, "
                    "and representable as a native float."
                )


def _mimic_compliance_from_dict(
    value: Mapping[str, MimicComplianceCfg | Mapping[str, float]] | None,
) -> dict[str, MimicComplianceCfg] | None:
    """Parse exact joint names and validate their compliance pairs."""
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise TypeError("mimic_compliance must be a mapping keyed by joint name.")
    settings = {}
    for name, entry in value.items():
        if not isinstance(name, str) or not name:
            raise ValueError("mimic_compliance keys must be nonempty joint names.")
        if isinstance(entry, MimicComplianceCfg):
            settings[name] = entry.copy()
        elif isinstance(entry, Mapping):
            settings[name] = MimicComplianceCfg(**entry)
        else:
            raise TypeError(f"Invalid mimic compliance configuration for {name!r}.")
    return settings


@configclass
class ArticulationCfg(ObjectBaseCfg):
    """Configuration for an articulation asset in the simulation.

    This class extends the base asset configuration to include specific properties for articulations,
    such as joint drive properties, physical attributes.
    """

    link_visuals: dict[
        str, list[VisualElementCfg | GaussianSplatCfg] | GaussianSplatCfg
    ] = field(default_factory=dict, kw_only=True)
    # configclass copies inherited annotations into extension constructors.
    # Keep this type concrete so subclasses need not import visual configs.
    __annotations__["link_visuals"] = dict[
        str, list[VisualElementCfg | GaussianSplatCfg] | GaussianSplatCfg
    ]
    """Appearance replacements keyed by exact source link name.

    A single Gaussian resource may omit its element wrapper. Multiple elements
    require explicit VisualElementCfg IDs within each link.
    """

    fpath: str = None
    """Path to the articulation asset file."""

    urdf_attachments: list[dict[str, object]] = field(
        default_factory=list, kw_only=True
    )
    """URDF fragments or named source subtrees to attach to a file-backed URDF.

    Each entry provides ``file_path`` and may select ``root_links``. The input
    fragment owns its mount joints and references registered meshes through
    ``asset://<dataset>/<path>`` or files beside that fragment.
    """

    urdf_read_inertia: bool = field(default=True, kw_only=True)
    """Whether to preserve URDF link inertia instead of deriving it from shapes."""

    interpolate_joint_targets: bool = field(default=False, kw_only=True)
    """Interpolate authored joint-position endpoints over each Newton step.

    Requires dynamic MuJoCo joints and a complete named initial pose.
    """

    source: UsdSourceCfg | None = field(default=None, kw_only=True)
    """USD source asset; mutually exclusive with :attr:`fpath`."""

    body_scale: tuple | list | None = None
    """Scale of the articulation in the simulation world frame."""

    def __post_init__(self) -> None:
        path = self.source.file_path if self.source is not None else self.fpath
        if path is None or not str(path).lower().endswith(
            (".usd", ".usda", ".usdc", ".usdz")
        ):
            if self.body_scale is None:
                self.body_scale = (1.0, 1.0, 1.0)

    compute_uv: bool = False
    """Whether to compute the UV mapping for the articulation link.

    Currently, the uv mapping is computed for each link with projection uv mapping method.
    """

    asset_physics_mode: AssetPhysicsMode = "preserve"
    """How source-authored articulation physics is handled.

    ``"preserve"`` keeps link, joint-drive, and joint-limit properties from
    either USD or URDF. ``"overlay"`` applies only explicitly configured
    values after the source has been resolved.

    Import policy such as root fixation and body scale remains controlled by
    :attr:`root_props` and :attr:`body_scale`.
    """

    attrs: RigidBodyPhysicsCfg = RigidBodyPhysicsCfg()
    """Physical attributes for all links. We use default mass from the USD/URDF file if available.
    The mass and density in attrs will only be used if specified.
    """

    link_attrs: dict[str, LinkPhysicsOverrideCfg] | None = None
    """Named per-link physics override groups keyed by regex on link names.

    Each group applies :attr:`LinkPhysicsOverrideCfg.attrs` on top of :attr:`attrs` for
    matched links only. A link must not match more than one group.
    """

    root_props: ArticulationRootPropertiesCfg = ArticulationRootPropertiesCfg()
    """Grouped articulation-root properties.

    Fixed-base and self-collision intent is portable. Root sleep and solver
    iterations are Default-only fields and are ignored by Newton. The portable
    fields default to ``None`` so USD imports retain their authored values.
    URDF imports retain the fixed-base, self-collision-off defaults.
    """

    joint_drive_props: JointDrivePropertiesCfg | None = None
    """Optional joint-drive and joint-dynamics overrides.

    ``None`` preserves source drive properties. Individual ``None`` fields in
    a provided config also preserve the corresponding source values.
    """

    mimic_compliance: dict[str, MimicComplianceCfg] | None = field(
        default=None, kw_only=True
    )
    """DexSim Default compliance settings keyed by exact mimic master names.

    During scene preparation, the settings apply to all replicas and are
    reapplied after topology changes. They apply in both asset physics modes.
    An omitted or empty mapping keeps native behavior. Newton rejects a
    nonempty mapping and has its own optional mimic stabilizer.
    """

    init_qpos: torch.Tensor | np.ndarray | Sequence[float] = None
    """Initial joint positions of the articulation.

    If None, the joint positions will be set to zero.
    If provided, it should be an array of shape ``(num_dofs,)`` in the source
    articulation's joint order. Set :attr:`init_qpos_joint_names` to declare
    the order explicitly.
    """

    init_qpos_joint_names: Sequence[str] | None = field(default=None, kw_only=True)
    """Exact joint names corresponding to the values in :attr:`init_qpos`.

    A named pose covers every movable joint, including mimic followers. The
    simulator maps it to the finalized joint order when binding and resetting.
    """

    qpos_limits: (
        torch.Tensor
        | np.ndarray
        | Sequence[Sequence[float]]
        | Dict[str, List[float]]
        | None
    ) = None
    """Override joint position limits of the articulation.

    If None, the joint position limits from the asset file (URDF/USD) are used.
    If provided as a tensor/array of shape ``(num_dofs, 2)``, it is applied in
    flattened source-resolved DOF order before the backend model is built.
    If provided as a dictionary, keys are joint names or regular expressions and
    values are ``[min, max]`` limits.

    This field replaces the asset limits for the articulation and can be used to
    either tighten or expand the allowed range.
    """

    build_pk_chain: bool = True
    """Build a pytorch-kinematics chain for FK and Jacobian computation.

    USD assets use resolved simulation joint descriptors after preparation;
    URDF assets use their source kinematic tree. USD kinematics supports trees
    of fixed, revolute, and prismatic joints, including child-side joint frames.
    Set False to load other joint topologies for simulation without FK.
    """

    def resolve_asset_physics_mode(self) -> AssetPhysicsMode:
        """Return the effective file-backed physics policy."""
        return _resolve_asset_physics_mode(self.asset_physics_mode)

    @classmethod
    def from_dict(
        cls, init_dict: Dict[str, str | float | tuple | dict]
    ) -> ArticulationCfg:
        """Initialize the configuration from a dictionary."""
        _raise_removed_articulation_cfg_fields(init_dict)
        cfg = cls()
        for key, value in init_dict.items():
            if key == "link_visuals":
                cfg.link_visuals = {
                    name: _visual_elements(elements) for name, elements in value.items()
                }
            elif key == "source":
                cfg.source = _usd_source_from_value(value)
            elif key == "link_attrs" and isinstance(value, dict):
                cfg.link_attrs = link_attrs_from_dict(value)
            elif key == "mimic_compliance":
                cfg.mimic_compliance = _mimic_compliance_from_dict(value)
            elif key == "attrs" and isinstance(value, Mapping):
                cfg.attrs = _rigid_body_physics_from_dict(value)
            elif key == "joint_drive_props" and isinstance(value, Mapping):
                cfg.joint_drive_props = JointDrivePropertiesCfg.from_dict(
                    dict(value),
                    defaults=cfg.joint_drive_props,
                )
            elif hasattr(cfg, key):
                attr = getattr(cfg, key)
                if is_configclass(attr):
                    setattr(cfg, key, attr.from_dict(value))
                else:
                    setattr(cfg, key, value)
            else:
                logger.log_warning(
                    f"Key '{key}' not found in {cfg.__class__.__name__}."
                )

        if cfg.init_local_pose is None:
            # Intrinsic X-Y-Z, the order spawn and reset read init_rot in.
            from scipy.spatial.transform import Rotation as R

            T = np.eye(4)
            T[:3, 3] = np.array(cfg.init_pos)
            T[:3, :3] = R.from_euler("XYZ", np.deg2rad(cfg.init_rot)).as_matrix()
            cfg.init_local_pose = T
        else:
            from scipy.spatial.transform import Rotation as R

            cfg.init_local_pose = np.asarray(cfg.init_local_pose)
            cfg.init_pos = tuple(cfg.init_local_pose[:3, 3])
            cfg.init_rot = tuple(
                R.from_matrix(cfg.init_local_pose[:3, :3]).as_euler("XYZ", degrees=True)
            )

        path = cfg.source.file_path if cfg.source is not None else cfg.fpath
        if path is not None and str(path).lower().endswith(
            (".usd", ".usda", ".usdc", ".usdz")
        ):
            if "body_scale" not in init_dict:
                cfg.body_scale = None
            if (
                "init_local_pose" in init_dict and init_dict["init_local_pose"] is None
            ) or not {"init_pos", "init_rot", "init_local_pose"}.intersection(
                init_dict
            ):
                cfg.init_local_pose = None

        return cfg
