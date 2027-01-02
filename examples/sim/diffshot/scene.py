# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers.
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

"""DexUni basketball court, regulation hoop, basketball, and Unitree G1 builders."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

from embodichain.data.constants import EMBODICHAIN_DEFAULT_DATA_ROOT
from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import (
    ArticulationRootPropertiesCfg,
    JointDrivePropertiesCfg,
    LightCfg,
    LinkPhysicsOverrideCfg,
    MassPropertiesCfg,
    NewtonCollisionPropertiesCfg,
    NewtonPhysicsCfg,
    NewtonRigidBodyMaterialCfg,
    RenderCfg,
    RigidBodyPhysicsCfg,
    RigidObjectCfg,
    RobotCfg,
    VisualObjectCfg,
)
from embodichain.lab.sim.material import VisualMaterialCfg
from embodichain.lab.sim.objects import RigidObject, Robot, VisualObject
from embodichain.lab.sim.sensors import (
    ArticulationContactFilterCfg,
    Camera,
    CameraCfg,
    ContactSensor,
    ContactSensorCfg,
)
from embodichain.lab.sim.shapes import (
    CompoundShapeCfg,
    CubeCfg,
    CylinderCfg,
    PlaneCfg,
    ShapePartCfg,
    SphereCfg,
)
from embodichain.lab.visualization import VisualizationCfg
from embodichain.utils import configclass

from .scoring import HoopGeometryCfg

__all__ = [
    "DiffShotSceneCfg",
    "DiffShotSceneHandles",
    "G1_HAND_LINK_NAMES",
    "G1_FOOT_LINK_NAMES",
    "build_diffshot_scene",
    "build_basketball_cfg",
    "build_backboard_cfg",
    "build_dexuni_physics_cfg",
    "build_hoop_rim_cfg",
    "build_unitree_g1_cfg",
    "make_g1_posture_qpos",
    "resolve_unitree_g1_source",
]

G1_HAND_LINK_NAMES: tuple[str, str] = ("left_wrist_yaw_link", "right_wrist_yaw_link")
G1_FOOT_LINK_NAMES: tuple[str, str] = ("left_ankle_roll_link", "right_ankle_roll_link")

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_G1_PROFILE_PATH = (
    _REPO_ROOT
    / "extensions"
    / "src"
    / "embodichain"
    / "extensions"
    / "robots"
    / "unitree"
    / "g1"
    / "profile.json"
)


@configclass
class DiffShotSceneCfg:
    """Configuration for the Stage-1 DiffShot DexUni basketball simulation scene."""

    num_envs: int = 1
    """Number of parallel arenas."""

    device: str = "cuda:0"
    """Compute device for Newton/DexUni simulation."""

    physics_dt: float = 0.02
    """Outer control/simulation interval [s] (50 Hz, matching Unitree G1 RL)."""

    num_substeps: int = 4
    """MuJoCo-Warp substeps per outer step (4 x 5 ms = 20 ms)."""

    arena_space: float = 12.0
    """Spacing between parallel half-court arenas [m]."""

    headless: bool = True
    """Run without opening a native desktop window."""

    renderer: Literal["no-render", "hybrid", "fast-rt", "rt"] = "fast-rt"
    """Native renderer backend."""

    use_cuda_graph: bool = True
    """Enable CUDA graph capture for DexUni stepping."""

    include_robot: bool = True
    """Whether to spawn the 29-DOF Unitree G1 humanoid in each arena."""

    enable_broadcast_camera: bool = True
    """Add an arena third-person broadcast camera for preview capture."""

    enable_closeup_camera: bool = False
    """Add an arena side/rim close-up camera for trajectory inspection."""

    enable_onboard_camera: bool = True
    """Mount an onboard RGB camera on Unitree G1's upper torso/head."""

    camera_width: int = 1024
    """Width of preview RGB cameras [px] (multiple of 16 for H.264)."""

    camera_height: int = 576
    """Height of preview RGB cameras [px] (multiple of 16 for H.264)."""

    onboard_camera_width: int = 640
    """Width of G1's onboard head RGB camera [px]."""

    onboard_camera_height: int = 480
    """Height of G1's onboard head RGB camera [px]."""

    hoop: HoopGeometryCfg = field(default_factory=HoopGeometryCfg)
    """Regulation hoop, rim, backboard, and basketball dimensions."""

    # Calibrated DexUni MuJoCo-Warp contact parameters (for 4 x 5 ms substeps):
    # - Floor & feet (priority=0): critically damped (dampratio=1.0) for zero foot jitter.
    # - Basketball (priority=1): lively FIBA/NBA bounce (e ~ 0.78 from 1.8 m drop).
    # - G1 rubber hands (priority=2): damped high-grip contact for soft catches.
    floor_solref: tuple[float, float] = (0.015, 1.0)
    ball_solref: tuple[float, float] = (0.015, 0.225)
    backboard_solref: tuple[float, float] = (0.015, 0.24)
    rim_solref: tuple[float, float] = (0.015, 0.28)
    hand_solref: tuple[float, float] = (0.015, 0.85)
    contact_solimp: tuple[float, float, float, float, float] = (
        0.95,
        0.99,
        0.001,
        0.5,
        2.0,
    )
    ball_friction: float = 0.90
    hand_friction: float = 1.15
    floor_friction: float = 0.95

    njmax: int = 512
    """MuJoCo-Warp max constraint rows per arena."""

    nconmax: int = 256
    """MuJoCo-Warp max active contacts per arena."""

    g1_stiffness_scale: float = 2.6
    """Multiplier on Unitree G1 profile PD stiffness (use 1.0 for trained RL policies)."""

    g1_damping_scale: float = 2.4
    """Multiplier on Unitree G1 profile PD damping (use 1.0 for trained RL policies)."""

    g1_roll_boost: float = 1.5
    """Extra hip/ankle roll stiffness multiplier for passive standing (use 1.0 for RL)."""

    g1_asset_path: str | None = None
    """Optional explicit path to UnitreeG1Locomotion/g1.usda."""


@dataclass
class DiffShotSceneHandles:
    """Prepared simulation manager and typed handles for the DiffShot scene."""

    cfg: DiffShotSceneCfg
    sim: SimulationManager
    floor: RigidObject
    basketball: RigidObject
    rim: RigidObject
    backboard: RigidObject
    robot: Robot | None
    joint_names: tuple[str, ...]
    default_qpos: torch.Tensor
    visuals: dict[str, VisualObject]
    cameras: dict[str, Camera]
    contact_sensors: dict[str, ContactSensor]
    solver_diagnostics: dict[str, Any]


def resolve_unitree_g1_source(
    explicit_path: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Resolve ``UnitreeG1Locomotion/g1.usda`` and its locomotion profile dict."""
    profile: dict[str, Any]
    try:
        from embodichain.extensions.robots.locomotion_profiles import (
            load_locomotion_robot_profile,
        )

        profile = load_locomotion_robot_profile("UnitreeG1")
    except Exception:
        if not _DEFAULT_G1_PROFILE_PATH.exists():
            raise FileNotFoundError(
                f"Could not locate Unitree G1 profile at {_DEFAULT_G1_PROFILE_PATH}."
            )
        profile = json.loads(_DEFAULT_G1_PROFILE_PATH.read_text(encoding="utf-8"))

    if explicit_path is not None:
        resolved = Path(explicit_path).expanduser().resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"Explicit G1 asset path not found: {resolved}")
        return str(resolved), profile

    rel_path = profile["asset"]["fpath"]
    candidates = [
        Path(EMBODICHAIN_DEFAULT_DATA_ROOT) / "extract" / rel_path,
        Path(EMBODICHAIN_DEFAULT_DATA_ROOT) / rel_path,
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate), profile

    # Fall back to EmbodiChain's data downloader if extensions asset catalog is active.
    from embodichain.data import get_data_path

    return str(get_data_path(rel_path)), profile


def make_g1_posture_qpos(
    joint_names: tuple[str, ...] | list[str],
    posture: Literal["standing", "ready_shoot", "catch"] = "ready_shoot",
    *,
    profile: dict[str, Any] | None = None,
) -> list[float]:
    """Build named 29-DOF Unitree G1 target joint positions for basketball tasks."""
    if profile is not None:
        base = dict(
            zip(
                profile["robot"]["joint_names"],
                profile["robot"]["default_joint_position"],
            )
        )
    else:
        base = {name: 0.0 for name in joint_names}

    if posture == "standing":
        return [float(base.get(name, 0.0)) for name in joint_names]

    overrides: dict[str, float] = {
        # Balanced upright stance aligned with Unitree G1 profile equilibrium.
        "left_hip_pitch_joint": -0.14,
        "right_hip_pitch_joint": -0.14,
        "left_hip_roll_joint": 0.0,
        "right_hip_roll_joint": 0.0,
        "left_hip_yaw_joint": 0.0,
        "right_hip_yaw_joint": 0.0,
        "left_knee_joint": 0.32,
        "right_knee_joint": 0.32,
        "left_ankle_pitch_joint": -0.18,
        "right_ankle_pitch_joint": -0.18,
        "left_ankle_roll_joint": 0.0,
        "right_ankle_roll_joint": 0.0,
        "waist_pitch_joint": 0.02,
    }
    if posture == "ready_shoot":
        # Two-handed chest/triple-threat shooting pocket facing +X.
        overrides.update(
            {
                "left_shoulder_pitch_joint": -0.55,
                "left_shoulder_roll_joint": 0.16,
                "left_shoulder_yaw_joint": -0.32,
                "left_elbow_joint": 0.72,
                "left_wrist_roll_joint": 0.0,
                "left_wrist_pitch_joint": 0.15,
                "left_wrist_yaw_joint": 0.25,
                "right_shoulder_pitch_joint": -0.55,
                "right_shoulder_roll_joint": -0.16,
                "right_shoulder_yaw_joint": 0.32,
                "right_elbow_joint": 0.72,
                "right_wrist_roll_joint": 0.0,
                "right_wrist_pitch_joint": 0.15,
                "right_wrist_yaw_joint": -0.25,
            }
        )
    elif posture == "catch":
        # Hands cupped forward at chest height to receive an incoming pass.
        overrides.update(
            {
                "left_shoulder_pitch_joint": -0.82,
                "left_shoulder_roll_joint": 0.10,
                "left_shoulder_yaw_joint": -0.22,
                "left_elbow_joint": 0.38,
                "left_wrist_roll_joint": 0.20,
                "left_wrist_pitch_joint": -0.15,
                "left_wrist_yaw_joint": 0.18,
                "right_shoulder_pitch_joint": -0.82,
                "right_shoulder_roll_joint": -0.10,
                "right_shoulder_yaw_joint": 0.22,
                "right_elbow_joint": 0.38,
                "right_wrist_roll_joint": -0.20,
                "right_wrist_pitch_joint": -0.15,
                "right_wrist_yaw_joint": -0.18,
            }
        )
    else:
        raise ValueError(f"Unsupported posture: {posture!r}")

    merged = {**base, **overrides}
    return [float(merged.get(name, 0.0)) for name in joint_names]


def build_dexuni_physics_cfg(cfg: DiffShotSceneCfg) -> NewtonPhysicsCfg:
    """Build the Newton/DexUni MuJoCo-Warp CUDA physics configuration."""
    return NewtonPhysicsCfg(
        device=cfg.device,
        physics_dt=cfg.physics_dt,
        num_substeps=cfg.num_substeps,
        use_cuda_graph=cfg.use_cuda_graph,
        sync_to_renderer=False,
        solver_cfg={
            "solver_type": "dexuni",
            "joint_mode": "dynamic",
            "mujoco_options": {
                "njmax": cfg.njmax,
                "nconmax": cfg.nconmax,
                "integrator": "implicitfast",
                "cone": "pyramidal",
                "separate_worlds": True,
                "use_mujoco_contacts": True,
                "update_data_interval": 1,
            },
        },
    )


def build_unitree_g1_cfg(
    cfg: DiffShotSceneCfg,
    *,
    init_pos: tuple[float, float, float] = (-3.2, 0.0, 0.79),
    posture: Literal["standing", "ready_shoot", "catch"] = "ready_shoot",
) -> tuple[RobotCfg, tuple[str, ...], list[float]]:
    """Build the 29-DOF Unitree G1 RobotCfg tuned for DexUni basketball HOI."""
    g1_fpath, profile = resolve_unitree_g1_source(cfg.g1_asset_path)
    desc = profile["robot"]
    joint_names = tuple(desc["joint_names"])
    init_qpos = make_g1_posture_qpos(joint_names, posture, profile=profile)

    def _drive_map(key: str, scale: float = 1.0) -> dict[str, float]:
        return {name: float(val) * scale for name, val in zip(joint_names, desc[key])}

    stiffness = _drive_map("stiffness", scale=cfg.g1_stiffness_scale)
    damping = _drive_map("damping", scale=cfg.g1_damping_scale)
    if cfg.g1_roll_boost != 1.0:
        for roll_joint in (
            "left_hip_roll_joint",
            "right_hip_roll_joint",
            "left_ankle_roll_joint",
            "right_ankle_roll_joint",
        ):
            if roll_joint in stiffness:
                stiffness[roll_joint] *= cfg.g1_roll_boost
                damping[roll_joint] *= max(1.0, cfg.g1_roll_boost * 0.93)

    robot_cfg = RobotCfg(
        uid="robot",
        fpath=g1_fpath,
        build_pk_chain=False,
        init_pos=init_pos,
        init_qpos=init_qpos,
        init_qpos_joint_names=list(joint_names),
        control_parts={"locomotion": list(joint_names)},
        asset_physics_mode="overlay",
        root_props=ArticulationRootPropertiesCfg(
            fixed_base=False,
            self_collision_enabled=False,
            min_position_iters=8,
            min_velocity_iters=4,
        ),
        joint_drive_props=JointDrivePropertiesCfg(
            drive_type="force",
            target_mode="position",
            stiffness=stiffness,
            damping=damping,
            armature=_drive_map("armature"),
            max_effort=_drive_map("effort_limit"),
            max_velocity=_drive_map("velocity_limit"),
            friction=0.0,
        ),
        attrs=RigidBodyPhysicsCfg(
            material_props=NewtonRigidBodyMaterialCfg(
                dynamic_friction=0.6,
                solref=cfg.floor_solref,
                solimp=cfg.contact_solimp,
            )
        ),
        link_attrs={
            "feet": LinkPhysicsOverrideCfg(
                link_names_expr=list(G1_FOOT_LINK_NAMES),
                attrs=RigidBodyPhysicsCfg(
                    collision_props=NewtonCollisionPropertiesCfg(condim=4, priority=0),
                    material_props=NewtonRigidBodyMaterialCfg(
                        dynamic_friction=cfg.floor_friction,
                        torsional_friction=0.02,
                        solref=cfg.floor_solref,
                        solimp=cfg.contact_solimp,
                        solmix=1.0,
                    ),
                ),
            ),
            "hands": LinkPhysicsOverrideCfg(
                link_names_expr=list(G1_HAND_LINK_NAMES),
                attrs=RigidBodyPhysicsCfg(
                    collision_props=NewtonCollisionPropertiesCfg(condim=4, priority=2),
                    material_props=NewtonRigidBodyMaterialCfg(
                        dynamic_friction=cfg.hand_friction,
                        torsional_friction=0.03,
                        rolling_friction=0.005,
                        solref=cfg.hand_solref,
                        solimp=cfg.contact_solimp,
                        solmix=10.0,
                    ),
                ),
            ),
        },
    )
    return robot_cfg, joint_names, init_qpos


def build_basketball_cfg(
    cfg: DiffShotSceneCfg,
    *,
    init_pos: tuple[float, float, float] = (-2.8, 0.0, 1.35),
) -> RigidObjectCfg:
    """Build a regulation Size 7 basketball rigid body with calibrated bounce."""
    return RigidObjectCfg(
        uid="basketball",
        body_type="dynamic",
        init_pos=init_pos,
        shape=SphereCfg(
            radius=cfg.hoop.ball_radius,
            resolution=32,
            visual_material=VisualMaterialCfg(
                uid="basketball_leather",
                base_color=[0.88, 0.33, 0.06, 1.0],
                metallic=0.0,
                roughness=0.52,
            ),
        ),
        attrs=RigidBodyPhysicsCfg(
            mass_props=MassPropertiesCfg(mass=cfg.hoop.ball_mass),
            collision_props=NewtonCollisionPropertiesCfg(condim=4, priority=1),
            material_props=NewtonRigidBodyMaterialCfg(
                dynamic_friction=cfg.ball_friction,
                torsional_friction=0.012,
                rolling_friction=0.002,
                solref=cfg.ball_solref,
                solimp=cfg.contact_solimp,
                solmix=10.0,
            ),
        ),
    )


def build_hoop_rim_cfg(cfg: DiffShotSceneCfg) -> RigidObjectCfg:
    """Build a static 16-segment hollow collision ring for the regulation rim."""
    hoop = cfg.hoop
    num_seg = hoop.rim_segments
    ring_r = hoop.rim_center_radius
    tube_r = hoop.rim_tube_radius
    seg_half_len = ring_r * math.tan(math.pi / num_seg) + 0.0025

    rim_material = VisualMaterialCfg(
        uid="hoop_rim_steel",
        base_color=[0.95, 0.22, 0.05, 1.0],
        metallic=0.55,
        roughness=0.30,
    )

    parts: list[ShapePartCfg] = []
    inv_sqrt2 = math.sqrt(0.5)
    for idx in range(num_seg):
        theta = (idx + 0.5) * (2.0 * math.pi / num_seg)
        px = ring_r * math.cos(theta)
        py = ring_r * math.sin(theta)
        # Rotate cylinder local +Z to tangent (-sin(theta), cos(theta), 0)
        # via +90 deg rotation around (-cos(theta), -sin(theta), 0).
        quat_xyzw = (
            -math.cos(theta) * inv_sqrt2,
            -math.sin(theta) * inv_sqrt2,
            0.0,
            inv_sqrt2,
        )
        parts.append(
            ShapePartCfg(
                shape=CylinderCfg(
                    radius=tube_r,
                    half_height=seg_half_len,
                    axis="Z",
                    visual_material=rim_material,
                ),
                position=(px, py, 0.0),
                quaternion=quat_xyzw,
            )
        )

    # Rigid steel neck bracket tying the +X side of the rim to the backboard.
    bracket_len = max(0.06, hoop.backboard_offset_x - hoop.rim_inner_radius - tube_r)
    parts.append(
        ShapePartCfg(
            shape=CubeCfg(
                size=[bracket_len, 0.14, 0.04],
                visual_material=rim_material,
            ),
            position=(
                hoop.rim_inner_radius + tube_r + 0.5 * bracket_len,
                0.0,
                -0.015,
            ),
        )
    )

    return RigidObjectCfg(
        uid="hoop_rim",
        body_type="static",
        init_pos=hoop.rim_center,
        shape=CompoundShapeCfg(parts=parts, visual_material=rim_material),
        attrs=RigidBodyPhysicsCfg(
            collision_props=NewtonCollisionPropertiesCfg(condim=4, priority=0),
            material_props=NewtonRigidBodyMaterialCfg(
                dynamic_friction=0.45,
                solref=cfg.rim_solref,
                solimp=cfg.contact_solimp,
                solmix=0.5,
            ),
        ),
    )


def build_backboard_cfg(cfg: DiffShotSceneCfg) -> RigidObjectCfg:
    """Build the static regulation backboard collider."""
    hoop = cfg.hoop
    return RigidObjectCfg(
        uid="backboard",
        body_type="static",
        init_pos=hoop.backboard_center,
        shape=CubeCfg(
            size=[
                hoop.backboard_thickness,
                hoop.backboard_width,
                hoop.backboard_height,
            ],
            visual_material=VisualMaterialCfg(
                uid="backboard_acrylic",
                base_color=[0.92, 0.95, 0.98, 1.0],
                metallic=0.05,
                roughness=0.18,
            ),
        ),
        attrs=RigidBodyPhysicsCfg(
            collision_props=NewtonCollisionPropertiesCfg(condim=4, priority=0),
            material_props=NewtonRigidBodyMaterialCfg(
                dynamic_friction=0.35,
                solref=cfg.backboard_solref,
                solimp=cfg.contact_solimp,
                solmix=0.5,
            ),
        ),
    )


def _add_visual_box(
    sim: SimulationManager,
    visuals: dict[str, VisualObject],
    uid: str,
    size: Sequence[float] | list[float],
    pos: tuple[float, float, float],
    material: VisualMaterialCfg,
    rot_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> None:
    visuals[uid] = sim.add_visual_object(
        VisualObjectCfg(
            uid=uid,
            init_pos=pos,
            init_rot=rot_deg,
            shape=CubeCfg(size=list(size), visual_material=material),
        )
    )


def _add_court_and_hoop_visuals(
    sim: SimulationManager, hoop: HoopGeometryCfg
) -> dict[str, VisualObject]:
    """Add render-only court markings, backboard shooter's square, stanchion, and net."""
    visuals: dict[str, VisualObject] = {}

    mat_wood = VisualMaterialCfg(
        uid="court_hardwood",
        base_color=[0.74, 0.56, 0.35, 1.0],
        metallic=0.0,
        roughness=0.42,
    )
    mat_paint = VisualMaterialCfg(
        uid="court_key_paint",
        base_color=[0.13, 0.27, 0.52, 1.0],
        metallic=0.0,
        roughness=0.46,
    )
    mat_line = VisualMaterialCfg(
        uid="court_line_white",
        base_color=[0.95, 0.96, 0.98, 1.0],
        metallic=0.0,
        roughness=0.50,
    )
    mat_red = VisualMaterialCfg(
        uid="backboard_trim_red",
        base_color=[0.90, 0.16, 0.08, 1.0],
        metallic=0.1,
        roughness=0.30,
    )
    mat_pole = VisualMaterialCfg(
        uid="stanchion_slate",
        base_color=[0.14, 0.16, 0.20, 1.0],
        metallic=0.45,
        roughness=0.38,
    )
    mat_pad = VisualMaterialCfg(
        uid="stanchion_pad_navy",
        base_color=[0.10, 0.20, 0.42, 1.0],
        metallic=0.0,
        roughness=0.65,
    )
    mat_net = VisualMaterialCfg(
        uid="hoop_net_white",
        base_color=[0.96, 0.96, 0.96, 1.0],
        metallic=0.0,
        roughness=0.80,
    )

    # Half-court hardwood deck slab flush at z = 0.
    _add_visual_box(
        sim,
        visuals,
        "court_deck",
        size=[10.0, 9.6, 0.004],
        pos=(-3.2, 0.0, 0.002),
        material=mat_wood,
    )

    # Painted key / lane from baseline (x=+1.20) to free-throw line (x=-4.60).
    key_x_min = hoop.rim_center[0] - hoop.free_throw_distance
    key_x_max = hoop.rim_center[0] + 1.20
    key_len = key_x_max - key_x_min
    key_width = 3.66
    _add_visual_box(
        sim,
        visuals,
        "court_key",
        size=[key_len, key_width, 0.002],
        pos=(0.5 * (key_x_min + key_x_max), hoop.rim_center[1], 0.005),
        material=mat_paint,
    )

    # Crisp white court lines (baseline, key sidelines, free-throw line).
    line_w = 0.06
    line_z = 0.007
    _add_visual_box(
        sim,
        visuals,
        "line_baseline",
        size=[line_w, 9.2, 0.002],
        pos=(key_x_max, 0.0, line_z),
        material=mat_line,
    )
    _add_visual_box(
        sim,
        visuals,
        "line_free_throw",
        size=[line_w, key_width + line_w, 0.002],
        pos=(key_x_min, 0.0, line_z),
        material=mat_line,
    )
    for side, sign in (("left", 1.0), ("right", -1.0)):
        _add_visual_box(
            sim,
            visuals,
            f"line_key_{side}",
            size=[key_len, line_w, 0.002],
            pos=(
                0.5 * (key_x_min + key_x_max),
                sign * 0.5 * key_width,
                line_z,
            ),
            material=mat_line,
        )

    # Multi-spot shooting arc ticks at 3.2 m and a crisp 3-point/long-range arc at 4.6 m.
    mat_spot = VisualMaterialCfg(
        uid="shooting_spot_cyan",
        base_color=[0.12, 0.85, 0.96, 1.0],
        metallic=0.0,
        roughness=0.30,
    )
    for idx, angle_deg in enumerate((-55.0, -28.0, 0.0, 28.0, 55.0)):
        rad = math.radians(angle_deg)
        sx = hoop.rim_center[0] - 3.2 * math.cos(rad)
        sy = hoop.rim_center[1] + 3.2 * math.sin(rad)
        visuals[f"spot_marker_{idx}"] = sim.add_visual_object(
            VisualObjectCfg(
                uid=f"spot_marker_{idx}",
                init_pos=(sx, sy, 0.007),
                shape=CylinderCfg(
                    radius=0.11, half_height=0.002, axis="Z", visual_material=mat_spot
                ),
            )
        )
    arc_r = hoop.free_throw_distance
    arc_segments = 24
    a_start, a_end = math.radians(-68.0), math.radians(68.0)
    d_ang = (a_end - a_start) / arc_segments
    seg_len = arc_r * d_ang + 0.015
    for idx in range(arc_segments):
        ang = a_start + (idx + 0.5) * d_ang
        ax = hoop.rim_center[0] - arc_r * math.cos(ang)
        ay = hoop.rim_center[1] + arc_r * math.sin(ang)
        # Tangent angle in XY plane: box length runs along local Y.
        yaw_deg = math.degrees(-ang)
        _add_visual_box(
            sim,
            visuals,
            f"line_arc_{idx}",
            size=[line_w, seg_len, 0.002],
            pos=(ax, ay, line_z),
            rot_deg=(0.0, 0.0, yaw_deg),
            material=mat_line,
        )

    # Backboard outer border & regulation shooter's square (0.59 m x 0.45 m).
    front_x = hoop.backboard_front_x - 0.003
    bb_y = hoop.rim_center[1]
    bb_cz = hoop.backboard_bottom_z + 0.5 * hoop.backboard_height
    border_t = 0.045
    _add_visual_box(
        sim,
        visuals,
        "bb_border_top",
        size=[0.008, hoop.backboard_width, border_t],
        pos=(
            front_x,
            bb_y,
            hoop.backboard_bottom_z + hoop.backboard_height - 0.5 * border_t,
        ),
        material=mat_red,
    )
    _add_visual_box(
        sim,
        visuals,
        "bb_border_bottom",
        size=[0.008, hoop.backboard_width, border_t],
        pos=(front_x, bb_y, hoop.backboard_bottom_z + 0.5 * border_t),
        material=mat_red,
    )
    for side, sign in (("l", 1.0), ("r", -1.0)):
        _add_visual_box(
            sim,
            visuals,
            f"bb_border_{side}",
            size=[0.008, border_t, hoop.backboard_height],
            pos=(
                front_x,
                bb_y + sign * (0.5 * hoop.backboard_width - 0.5 * border_t),
                bb_cz,
            ),
            material=mat_red,
        )

    sq_w, sq_h, sq_t = 0.59, 0.45, 0.035
    sq_bottom = hoop.rim_center[2]
    _add_visual_box(
        sim,
        visuals,
        "bb_square_bottom",
        size=[0.008, sq_w, sq_t],
        pos=(front_x, bb_y, sq_bottom + 0.5 * sq_t),
        material=mat_red,
    )
    _add_visual_box(
        sim,
        visuals,
        "bb_square_top",
        size=[0.008, sq_w, sq_t],
        pos=(front_x, bb_y, sq_bottom + sq_h - 0.5 * sq_t),
        material=mat_red,
    )
    for side, sign in (("l", 1.0), ("r", -1.0)):
        _add_visual_box(
            sim,
            visuals,
            f"bb_square_{side}",
            size=[0.008, sq_t, sq_h],
            pos=(
                front_x,
                bb_y + sign * (0.5 * sq_w - 0.5 * sq_t),
                sq_bottom + 0.5 * sq_h,
            ),
            material=mat_red,
        )

    # Support stanchion post, padded base, and cantilever arm behind the backboard.
    bb_back_x = hoop.backboard_front_x + hoop.backboard_thickness
    post_x = hoop.stanchion_x
    arm_z = hoop.backboard_bottom_z + 0.52
    _add_visual_box(
        sim,
        visuals,
        "stanchion_base",
        size=[0.85, 0.90, 0.65],
        pos=(post_x + 0.15, bb_y, 0.325),
        material=mat_pad,
    )
    _add_visual_box(
        sim,
        visuals,
        "stanchion_post",
        size=[0.20, 0.20, arm_z + 0.10],
        pos=(post_x, bb_y, 0.5 * (arm_z + 0.10)),
        material=mat_pole,
    )
    arm_len = post_x - bb_back_x
    _add_visual_box(
        sim,
        visuals,
        "stanchion_arm",
        size=[arm_len, 0.16, 0.16],
        pos=(bb_back_x + 0.5 * arm_len, bb_y, arm_z),
        material=mat_pole,
    )

    # Tapered visual net hanging below the rim (12 crisp white cords, zero collision cost).
    net_h = 0.42
    top_r = hoop.rim_inner_radius
    bot_r = hoop.rim_inner_radius * 0.66
    mid_r = 0.5 * (top_r + bot_r)
    tilt_deg = math.degrees(math.atan2(top_r - bot_r, net_h))
    cord_half_len = 0.5 * math.hypot(net_h, top_r - bot_r)
    num_cords = 12
    for idx in range(num_cords):
        theta = idx * (2.0 * math.pi / num_cords)
        cx = hoop.rim_center[0] + mid_r * math.cos(theta)
        cy = hoop.rim_center[1] + mid_r * math.sin(theta)
        cz = hoop.rim_center[2] - 0.5 * net_h
        # Tilt inward along radial direction.
        rx = -tilt_deg * math.sin(theta)
        ry = tilt_deg * math.cos(theta)
        visuals[f"net_cord_{idx}"] = sim.add_visual_object(
            VisualObjectCfg(
                uid=f"net_cord_{idx}",
                init_pos=(cx, cy, cz),
                init_rot=(rx, ry, 0.0),
                shape=CylinderCfg(
                    radius=0.0045,
                    half_height=cord_half_len,
                    axis="Z",
                    visual_material=mat_net,
                ),
            )
        )

    return visuals


def build_diffshot_scene(
    cfg: DiffShotSceneCfg,
    *,
    visualization: VisualizationCfg | None = None,
    posture: Literal["standing", "ready_shoot", "catch"] = "ready_shoot",
    robot_init_pos: tuple[float, float, float] = (-3.2, 0.0, 0.79),
    ball_init_pos: tuple[float, float, float] = (-2.85, 0.0, 1.28),
) -> DiffShotSceneHandles:
    """Construct and prepare the Stage-1 DiffShot DexUni simulation scene."""
    physics_cfg = build_dexuni_physics_cfg(cfg)
    sim_cfg = SimulationManagerCfg(
        width=cfg.camera_width,
        height=cfg.camera_height,
        headless=cfg.headless,
        device=cfg.device,
        num_envs=cfg.num_envs,
        arena_space=cfg.arena_space,
        enable_ground_plane=False,
        physics_cfg=physics_cfg,
        render_cfg=RenderCfg(renderer=cfg.renderer),
        visualization=visualization or VisualizationCfg(),
    )
    sim = SimulationManager(sim_cfg)
    try:
        if sim.has_native_renderer:
            sim.add_light(
                LightCfg(
                    uid="court_key_light",
                    light_type="direction",
                    direction=(-0.35, -0.45, -1.0),
                    color=(1.0, 0.98, 0.94),
                    intensity=3.2,
                    enable_shadow=True,
                )
            )
            sim.add_light(
                LightCfg(
                    uid="court_fill_light",
                    light_type="direction",
                    direction=(0.55, 0.40, -0.65),
                    color=(0.86, 0.92, 1.0),
                    intensity=1.4,
                    enable_shadow=False,
                )
            )

        # Static court collision plane (critically damped for stable humanoid stance).
        floor = sim.add_rigid_object(
            RigidObjectCfg(
                uid="court_floor",
                body_type="static",
                init_pos=(0.0, 0.0, 0.0),
                shape=PlaneCfg(
                    size=[24.0, 24.0],
                    visual_material=VisualMaterialCfg(
                        uid="court_surround",
                        base_color=[0.18, 0.21, 0.26, 1.0],
                        metallic=0.0,
                        roughness=0.80,
                    ),
                ),
                attrs=RigidBodyPhysicsCfg(
                    collision_props=NewtonCollisionPropertiesCfg(condim=4, priority=0),
                    material_props=NewtonRigidBodyMaterialCfg(
                        dynamic_friction=cfg.floor_friction,
                        solref=cfg.floor_solref,
                        solimp=cfg.contact_solimp,
                        solmix=0.0,
                    ),
                ),
            )
        )

        rim = sim.add_rigid_object(build_hoop_rim_cfg(cfg))
        backboard = sim.add_rigid_object(build_backboard_cfg(cfg))
        basketball = sim.add_rigid_object(
            build_basketball_cfg(cfg, init_pos=ball_init_pos)
        )
        visuals = _add_court_and_hoop_visuals(sim, cfg.hoop)

        robot: Robot | None = None
        joint_names: tuple[str, ...] = ()
        default_qpos_list: list[float] = []
        if cfg.include_robot:
            robot_cfg, joint_names, default_qpos_list = build_unitree_g1_cfg(
                cfg, init_pos=robot_init_pos, posture=posture
            )
            robot = sim.add_robot(robot_cfg)

        contact_sensors: dict[str, ContactSensor] = {}
        contact_sensors["ball_rim"] = sim.add_sensor(
            ContactSensorCfg(
                uid="ball_rim_contact",
                rigid_uid_list=["basketball", "hoop_rim"],
                filter_need_both_actor=True,
                max_contacts_per_env=32,
            )
        )
        contact_sensors["ball_backboard"] = sim.add_sensor(
            ContactSensorCfg(
                uid="ball_backboard_contact",
                rigid_uid_list=["basketball", "backboard"],
                filter_need_both_actor=True,
                max_contacts_per_env=32,
            )
        )
        if robot is not None:
            contact_sensors["hand_ball"] = sim.add_sensor(
                ContactSensorCfg(
                    uid="hand_ball_contact",
                    rigid_uid_list=["basketball"],
                    articulation_cfg_list=[
                        ArticulationContactFilterCfg(
                            articulation_uid="robot",
                            link_name_list=list(G1_HAND_LINK_NAMES),
                        )
                    ],
                    filter_need_both_actor=True,
                    max_contacts_per_env=64,
                )
            )
            contact_sensors["foot_ground"] = sim.add_sensor(
                ContactSensorCfg(
                    uid="foot_ground_contact",
                    rigid_uid_list=["court_floor"],
                    articulation_cfg_list=[
                        ArticulationContactFilterCfg(
                            articulation_uid="robot",
                            link_name_list=list(G1_FOOT_LINK_NAMES),
                        )
                    ],
                    filter_need_both_actor=True,
                    max_contacts_per_env=64,
                )
            )

        cameras: dict[str, Camera] = {}
        if sim.has_native_renderer:
            if cfg.enable_broadcast_camera:
                fx = cfg.camera_width * 0.68
                cameras["broadcast"] = sim.add_sensor(
                    CameraCfg(
                        uid="broadcast",
                        width=cfg.camera_width,
                        height=cfg.camera_height,
                        near=0.05,
                        far=40.0,
                        intrinsics=(
                            fx,
                            fx,
                            cfg.camera_width * 0.5,
                            cfg.camera_height * 0.5,
                        ),
                        enable_color=True,
                        enable_depth=False,
                        extrinsics=CameraCfg.ExtrinsicsCfg(
                            eye=(-5.2, -5.6, 3.0),
                            target=(-1.5, 0.0, 1.75),
                            up=(0.0, 0.0, 1.0),
                        ),
                    )
                )
            if cfg.enable_closeup_camera:
                fx = cfg.camera_width * 0.85
                cameras["rim_cam"] = sim.add_sensor(
                    CameraCfg(
                        uid="rim_cam",
                        width=cfg.camera_width,
                        height=cfg.camera_height,
                        near=0.05,
                        far=30.0,
                        intrinsics=(
                            fx,
                            fx,
                            cfg.camera_width * 0.5,
                            cfg.camera_height * 0.5,
                        ),
                        enable_color=True,
                        enable_depth=False,
                        extrinsics=CameraCfg.ExtrinsicsCfg(
                            eye=(-2.2, -2.4, 3.45),
                            target=(0.05, 0.0, 3.05),
                            up=(0.0, 0.0, 1.0),
                        ),
                    )
                )
            if cfg.enable_onboard_camera and robot is not None:
                # Wide-angle (~88 deg HFOV) onboard RGB camera mounted on G1 head height,
                # pitched upward so the full backboard and rim remain in view even at 2.2 m.
                fx = cfg.onboard_camera_width * 0.52
                cameras["onboard_rgb"] = sim.add_sensor(
                    CameraCfg(
                        uid="onboard_rgb",
                        width=cfg.onboard_camera_width,
                        height=cfg.onboard_camera_height,
                        near=0.05,
                        far=30.0,
                        intrinsics=(
                            fx,
                            fx,
                            cfg.onboard_camera_width * 0.5,
                            cfg.onboard_camera_height * 0.5,
                        ),
                        enable_color=True,
                        enable_depth=False,
                        extrinsics=CameraCfg.ExtrinsicsCfg(
                            parent="robot/torso_link",
                            eye=(0.09, 0.0, 0.44),
                            target=(2.2, 0.0, 2.05),
                            up=(0.0, 0.0, 1.0),
                        ),
                    )
                )

        sim.prepare()
        diagnostics = dict(sim.spawn_result.get_solver_diagnostics())
        default_qpos = torch.tensor(
            default_qpos_list, dtype=torch.float32, device=sim.device
        )

        return DiffShotSceneHandles(
            cfg=cfg,
            sim=sim,
            floor=floor,
            basketball=basketball,
            rim=rim,
            backboard=backboard,
            robot=robot,
            joint_names=joint_names,
            default_qpos=default_qpos,
            visuals=visuals,
            cameras=cameras,
            contact_sensors=contact_sensors,
            solver_diagnostics=diagnostics,
        )
    except Exception:
        sim.close()
        raise
