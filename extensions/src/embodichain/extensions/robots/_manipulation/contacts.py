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

"""Physics, grasp sampling and pose helpers for skill scenes."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from embodichain.lab.sim import SimulationManager
from embodichain.lab.sim.atomic_skills import (
    AntipodalAffordance,
    ObjectSemantics,
)
from embodichain.lab.sim.cfg import (
    ArticulationCfg,
    CollisionPropertiesCfg,
    DefaultRigidBodyPropertiesCfg,
    LinkPhysicsOverrideCfg,
    MassPropertiesCfg,
    NewtonCollisionPropertiesCfg,
    NewtonRigidBodyMaterialCfg,
    RigidBodyMaterialCfg,
    RigidBodyPhysicsCfg,
    RobotCfg,
)
from embodichain.lab.sim.objects import Articulation, RigidObject, Robot
from embodichain.lab.sim.shapes import MeshCfg
from embodichain.lab.sim.utility.gripper_geometry import grasp_generator_parameters
from embodichain.toolkits.graspkit.pg_grasp import (
    AntipodalGraspPoseGenerator,
    AntipodalGraspPoseGeneratorCfg,
    FixedGripperCollisionGeometry,
    GraspAnnotationCfg,
    ParallelJawGraspCollisionCfg,
)

from ._defaults import (
    _GRIPPER_CONTACT_LINK_PATTERN,
    NEWTON_GRASP_CONTACT_DAMPING,
    NEWTON_GRASP_CONTACT_STIFFNESS,
    NEWTON_GRASP_ROLLING_FRICTION,
    NEWTON_GRASP_TORSIONAL_FRICTION,
    NEWTON_NATIVE_CONTACT_DIMENSION,
)


def create_tutorial_rigid_body_physics(
    *,
    mass: float | None = None,
    static_friction: float | None = None,
    dynamic_friction: float | None = None,
    restitution: float | None = None,
    linear_damping: float | None = None,
    angular_damping: float | None = None,
    max_depenetration_velocity: float | None = None,
    enable_ccd: bool | None = None,
    min_position_iters: int | None = None,
    min_velocity_iters: int | None = None,
    contact_offset: float | None = None,
    rest_offset: float | None = None,
    newton_contact: bool = False,
) -> RigidBodyPhysicsCfg:
    """Create portable rigid-body physics for an atomic-skill tutorial.

    Material and mass values apply to both physics backends. The remaining
    values are retained in the Default-backend configuration group; Newton
    safely ignores those properties because it has no equivalent controls.
    Set ``newton_contact`` only for a manipulation contact surface in a Newton
    scene to use the task-scoped stiffness, damping, and torsional/rolling
    friction profile used by the drawer tutorial.

    Args:
        newton_contact: Whether to add the Newton-only contact stiffness and
            damping and torsional/rolling friction used on grasped or directly
            manipulated objects.

    Returns:
        Grouped physics configuration accepted by both tutorial backends.
    """
    rigid_values = (
        linear_damping,
        angular_damping,
        max_depenetration_velocity,
        enable_ccd,
        min_position_iters,
        min_velocity_iters,
    )
    collision_values = (contact_offset, rest_offset)
    material_values = (static_friction, dynamic_friction, restitution)
    return RigidBodyPhysicsCfg(
        mass_props=MassPropertiesCfg(mass=mass) if mass is not None else None,
        rigid_props=(
            DefaultRigidBodyPropertiesCfg(
                linear_damping=linear_damping,
                angular_damping=angular_damping,
                max_depenetration_velocity=max_depenetration_velocity,
                enable_ccd=enable_ccd,
                min_position_iters=min_position_iters,
                min_velocity_iters=min_velocity_iters,
            )
            if any(value is not None for value in rigid_values)
            else None
        ),
        collision_props=(
            (
                NewtonCollisionPropertiesCfg(
                    contact_offset=contact_offset,
                    rest_offset=rest_offset,
                    condim=NEWTON_NATIVE_CONTACT_DIMENSION,
                )
                if newton_contact
                else CollisionPropertiesCfg(
                    contact_offset=contact_offset,
                    rest_offset=rest_offset,
                )
            )
            if newton_contact or any(value is not None for value in collision_values)
            else None
        ),
        material_props=(
            (
                NewtonRigidBodyMaterialCfg(
                    static_friction=static_friction,
                    dynamic_friction=dynamic_friction,
                    restitution=restitution,
                    ke=NEWTON_GRASP_CONTACT_STIFFNESS,
                    kd=NEWTON_GRASP_CONTACT_DAMPING,
                    torsional_friction=NEWTON_GRASP_TORSIONAL_FRICTION,
                    rolling_friction=NEWTON_GRASP_ROLLING_FRICTION,
                )
                if newton_contact
                else RigidBodyMaterialCfg(
                    static_friction=static_friction,
                    dynamic_friction=dynamic_friction,
                    restitution=restitution,
                )
            )
            if newton_contact or any(value is not None for value in material_values)
            else None
        ),
    )


def configure_newton_link_contacts(
    sim: SimulationManager,
    articulation_cfg: ArticulationCfg,
    *,
    group_name: str,
    link_names_expr: list[str],
) -> None:
    """Apply the tutorial Newton contact material to selected articulation links."""
    if not sim.is_newton_backend:
        return

    articulation_cfg.link_attrs = {
        **(articulation_cfg.link_attrs or {}),
        group_name: LinkPhysicsOverrideCfg(
            link_names_expr=link_names_expr,
            attrs=RigidBodyPhysicsCfg(
                collision_props=NewtonCollisionPropertiesCfg(
                    condim=NEWTON_NATIVE_CONTACT_DIMENSION,
                ),
                material_props=NewtonRigidBodyMaterialCfg(
                    ke=NEWTON_GRASP_CONTACT_STIFFNESS,
                    kd=NEWTON_GRASP_CONTACT_DAMPING,
                    torsional_friction=NEWTON_GRASP_TORSIONAL_FRICTION,
                    rolling_friction=NEWTON_GRASP_ROLLING_FRICTION,
                ),
            ),
        ),
    }


def configure_newton_gripper_contacts(
    sim: SimulationManager,
    robot_cfg: RobotCfg,
    *,
    friction: float | None = None,
) -> None:
    """Configure Newton gripper contacts and recompute their source inertia.

    Args:
        sim: Simulation manager that owns the robot.
        robot_cfg: Robot configuration to update before spawning.
        friction: Optional static and dynamic sliding-friction coefficient.
    """
    if not sim.is_newton_backend:
        if friction is not None:
            raise ValueError("Newton gripper friction requires the Newton backend.")
        return

    configure_newton_link_contacts(
        sim,
        robot_cfg,
        group_name="newton_gripper_contacts",
        link_names_expr=[_GRIPPER_CONTACT_LINK_PATTERN],
    )
    attrs = robot_cfg.link_attrs["newton_gripper_contacts"].attrs
    attrs.mass_props = MassPropertiesCfg(recompute_inertia=True)
    if friction is not None:
        attrs.material_props.static_friction = friction
        attrs.material_props.dynamic_friction = friction


def handle_validation_attrs(articulation: Articulation, link_name: str) -> dict:
    """Collect physical properties for validating a handle in isolation.

    Args:
        articulation: Spawned drawer or microwave.
        link_name: Link whose mesh is used for grasp sampling.

    Returns:
        Body properties with the link contact overrides and measured mass.
    """
    cfg = articulation.cfg
    attrs = cfg.attrs.to_dict()
    if cfg.link_attrs:
        from embodichain.lab.sim.utility.sim_utils import _resolve_link_physics_groups

        groups = _resolve_link_physics_groups(articulation.link_names, cfg.link_attrs)
        if override := groups.get(link_name):
            for group, fields in override.attrs.to_dict().items():
                if fields is not None:
                    attrs[group] = (attrs.get(group) or {}) | {
                        k: v for k, v in fields.items() if v is not None
                    }
    attrs["mass_props"] = {"mass": articulation.get_mass(link_name, env_ids=[0]).item()}
    return attrs


def create_antipodal_semantics(
    obj: RigidObject,
    *,
    label: str,
) -> ObjectSemantics:
    """Describe a rigid object using target-local antipodal geometry.

    Args:
        obj: Rigid object that will be grasped.
        label: Human-readable object category.
    Returns:
        Object semantics with mesh data stored only on its affordance.
    """
    vertices = obj.get_vertices(env_ids=[0], scale=True)[0]
    triangles = obj.get_triangles(env_ids=[0])[0]
    attrs = obj.cfg.attrs.to_dict()
    shape = obj.cfg.shape
    if isinstance(shape, MeshCfg) and shape.collision is not None:
        attrs["collision"] = shape.collision.to_dict()
    return ObjectSemantics(
        label=label,
        geometry={},
        affordance=AntipodalAffordance(
            mesh_vertices=vertices,
            mesh_triangles=triangles,
            validation_attrs=attrs,
        ),
        entity_id=obj.uid,
    )


def create_parallel_jaw_grasp_pose_generator(
    *,
    n_sample: int,
    force_refresh: bool,
    robot: Robot,
    arm_control_part: str = "arm",
    collision_geometry: FixedGripperCollisionGeometry | None = None,
    gripper_data: dict[str, object] | None = None,
    hand_commands: tuple[Sequence[float], Sequence[float]] | None = None,
    tcp_symmetry: str = "z_roll_180",
    approach_direction_samples: int = 4,
    validation_support_up_axis: tuple[float, float, float] | None = None,
    validation_approach_directions: (
        tuple[tuple[float, float, float], ...] | None
    ) = None,
) -> AntipodalGraspPoseGenerator:
    """Create a standalone generator for the sample's mounted gripper.

    Args:
        n_sample: Number of antipodal contact-pair samples.
        force_refresh: Whether to regenerate cached object annotations.
        robot: Actual mounted robot supplying the runtime TCP calibration.
        arm_control_part: Arm whose mounted tool is sampled.
        collision_geometry: Explicit geometry for custom/native embodiments.
        gripper_data: Explicit contact aperture; omission uses the mounted tool.
        hand_commands: Mounted open and grasp positions in native control-part order.
        tcp_symmetry: Planning policy for independently validated jaw rolls.
        approach_direction_samples: Candidate approach draws; the fixed-scene
            CLI uses one to isolate geometric and trajectory factors.
        validation_support_up_axis: When set, use this target-local axis to sample
            stable placements and validate top-down grasps in the isolated scene.
        validation_approach_directions: Directions to qualify on the settled
            target in the labeling scene when the example uses a fixed approach.

    Returns:
        A generator with an independently owned gripper model.
    """
    if collision_geometry is None:
        from .gripper_geometry import mounted_gripper_geometry

        mounted_model, collision_geometry = mounted_gripper_geometry(
            robot.cfg, arm_control_part=arm_control_part
        )
        if (
            gripper_data is not None
            and gripper_data["model_id"] != mounted_model["model_id"]
        ):
            raise ValueError(
                "The requested gripper model does not match the mounted URDF."
            )
        gripper_data = mounted_model | (gripper_data or {})
    if gripper_data is None:
        raise ValueError("Explicit collision geometry also requires a gripper model.")
    from embodichain.lab.sim.affordance.grasp.cache import ValidatedGraspCache
    from embodichain.lab.sim.utility.gripper_binding import (
        _mounted_hand_physics,
        _validation_backend,
    )

    from .gripper_geometry import _mounted_hand_binding

    binding = _mounted_hand_binding(robot.cfg, arm_control_part, collision_geometry)
    hand = dict(gripper_data) | _mounted_hand_physics(robot, binding)
    native_by_mounted = {
        mounted: native for native, mounted in binding["joint_names"].items()
    }
    endpoint = (
        binding.get("declaration", {}).get("control_part")
        or arm_control_part.removesuffix("arm") + "eef"
    )
    names = [
        native_by_mounted[robot.joint_names[i]]
        for i in robot.get_joint_ids(name=endpoint)
    ]
    hand.setdefault("control_parts", {"eef": names})
    hand["binding"] = {**hand.get("binding", {}), "control_joint_names": names}
    if "joint_commands" not in hand and hand_commands is not None:
        hand["joint_commands"] = {
            command: dict(
                zip(
                    names,
                    torch.as_tensor(values, dtype=torch.float64).tolist(),
                    strict=True,
                )
            )
            for command, values in zip(("open", "grasp"), hand_commands, strict=True)
        }
    if not hand.get("pad_links") or not hand.get("joint_commands"):
        raise ValueError(
            "Antipodal atomic skills require pad_links and open/grasp joint commands for GraspValidator."
        )
    algorithm = dict(
        sample_count=n_sample, approach_direction_samples=approach_direction_samples
    )
    collision = ParallelJawGraspCollisionCfg(filter_ground_collision=False)
    cache = ValidatedGraspCache.from_geometry(
        hand,
        algorithm,
        collision,
        collision_geometry,
        force_refresh=force_refresh,
        physics=_validation_backend(robot),
        tcp_symmetry=tcp_symmetry,
    )
    if cache.physics == "newton" and hand.get("model_id") in {
        "dh_pgi_140_80",
        "robotiq_2f_140",
    }:
        # These independent rigid trials need contact feedback from both pads.
        # Let DexUni solve the fingers and the free object together, and leave
        # room for the constraint rows generated during closure.
        cache.validation_physics_config = {
            "num_substeps": 10,
            "solver_cfg": {
                "solver_type": "dexuni",
                "mujoco_options": {
                    "integrator": "implicitfast",
                    "cone": "elliptic",
                    "impratio": 1000.0,
                    "njmax": 256,
                    "nconmax": 96,
                },
            },
        }
    if validation_support_up_axis is not None:
        cache.validation_support_up_axis = validation_support_up_axis
        cache.validation_approach_directions = ((0.0, 0.0, -1.0),)
    if hand_commands is not None:
        cache = cache.with_commands(
            torch.stack([torch.as_tensor(row) for row in hand_commands]).detach().cpu()
        )
    if validation_approach_directions is not None:
        cache.validation_approach_directions = validation_approach_directions
    return AntipodalGraspPoseGenerator(
        **grasp_generator_parameters(hand),
        collision_geometry=cache.geometry,
        validated_labels=cache,
        algorithm_cfg=AntipodalGraspPoseGeneratorCfg(**algorithm),
        collision_cfg=collision,
        annotation_cfg=GraspAnnotationCfg(
            selection_mode="whole_mesh",
            viser_port=11801,
            force_refresh=force_refresh,
        ),
    )


def broadcast_pose_batch(pose: torch.Tensor, num_envs: int) -> torch.Tensor:
    """Expand a single pose to ``(num_envs, 4, 4)`` when needed."""
    if pose.dim() == 2 and pose.shape == (4, 4):
        return pose.unsqueeze(0).repeat(num_envs, 1, 1)
    if pose.dim() == 3 and pose.shape[1:] == (4, 4):
        if pose.shape[0] == num_envs:
            return pose
        if pose.shape[0] == 1:
            return pose.repeat(num_envs, 1, 1)
    raise ValueError(
        "Expected a pose with shape "
        f"(4, 4), (1, 4, 4), or ({num_envs}, 4, 4) for num_envs={num_envs}, "
        f"got {tuple(pose.shape)}."
    )


def broadcast_waypoint_pose_batch(pose: torch.Tensor, num_envs: int) -> torch.Tensor:
    """Expand waypoint poses to ``(num_envs, n_waypoint, 4, 4)`` when needed."""
    if pose.dim() == 3 and pose.shape[1:] == (4, 4):
        return pose.unsqueeze(0).repeat(num_envs, 1, 1, 1)
    if pose.dim() == 4 and pose.shape[2:] == (4, 4):
        if pose.shape[0] == num_envs:
            return pose
        if pose.shape[0] == 1:
            return pose.repeat(num_envs, 1, 1, 1)
    raise ValueError(
        "Expected waypoint poses with shape "
        f"(n_waypoint, 4, 4), (1, n_waypoint, 4, 4), or ({num_envs}, n_waypoint, 4, 4) "
        f"for num_envs={num_envs}, got {tuple(pose.shape)}."
    )


def clone_local_pose_from_first_env(entity: RigidObject) -> torch.Tensor:
    """Copy the first environment's local pose onto every environment.

    Args:
        entity: Batched rigid object whose local pose should be shared.

    Returns:
        The shared local-pose batch written back to ``entity``.

    Raises:
        ValueError: If the entity does not return a batched matrix pose.
    """
    pose = entity.get_local_pose(to_matrix=True)
    if pose.dim() != 3 or pose.shape[1:] != (4, 4):
        raise ValueError(
            f"Expected entity local pose with shape (num_envs, 4, 4), got {tuple(pose.shape)}."
        )
    shared_pose = pose[:1].clone().repeat(pose.shape[0], 1, 1)
    entity.set_local_pose(shared_pose)
    return shared_pose


__all__: list[str] = []
