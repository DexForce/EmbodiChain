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

from __future__ import annotations

import torch
import os
from functools import lru_cache

from tensordict import TensorDict
from typing import TYPE_CHECKING, Literal, Union, List, Dict, Sequence

from embodichain.lab.sim.objects import RigidObject, Articulation, Robot
from embodichain.lab.sim.sensors import Camera, StereoCamera
from embodichain.lab.sim.types import EnvObs
from embodichain.lab.gym.envs.managers.observation_types import (
    ObservationDescriptor,
    ObservationSample,
)
from ..observation_manager import _current_capture
from embodichain.lab.gym.envs.managers.cfg import SceneEntityCfg
from embodichain.lab.gym.envs.managers.events import resolve_dict
from embodichain.lab.gym.envs.managers import Functor, FunctorCfg
from embodichain.utils import logger
from embodichain.utils.math import quat_from_matrix

__all__ = [
    "get_entity_state",
    "get_object_pose",
    "get_rigid_object_pose",
    "get_object_body_scale",
    "get_object_uid",
    "get_rigid_object_velocity",
    "normalize_robot_joint_data",
    "get_sensor_pose_in_robot_frame",
    "get_sensor_intrinsics",
    "compute_semantic_mask",
    "get_robot_eef_pose",
    "target_position",
    "compute_exteroception",
    "get_rigid_object_physics_attributes",
    "get_articulation_joint_drive",
    "get_fluid_particle_state",
    "get_fluid_summary",
    "get_fluid_volume_in_region",
]

if TYPE_CHECKING:
    from embodichain.lab.gym.envs import EmbodiedEnv


def _entity_state_descriptor(
    uid: str, obj: object, quantity: str, values: torch.Tensor
) -> ObservationDescriptor:
    names = (
        tuple(getattr(obj, "joint_names", ()))
        if quantity in ("qpos", "qvel") and obj is not None
        else ()
    )
    return _state_descriptor(
        uid, quantity, tuple(values.shape[1:]), values.dtype, names
    )


@lru_cache(maxsize=1024)
def _state_descriptor(
    uid: str,
    quantity: str,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    names: tuple[str, ...],
) -> ObservationDescriptor:
    # Only immutable schema values are cached; no environment or asset handle.
    if quantity == "segment_state_w":
        return ObservationDescriptor(
            uid,
            quantity,
            "world",
            "xyz_xyzw_com_lin_vel_ang_vel",
            ("m", "unitless", "m/s", "rad/s"),
            shape,
            dtype,
        )
    joint = quantity in ("qpos", "qvel")
    pose = quantity in ("pose", "segment_start_pose")
    return ObservationDescriptor(
        uid,
        quantity,
        "joint" if joint else "arena",
        "joint_order" if joint else "xyz_xyzw" if pose else "xyz",
        (
            ("joint_units/s" if quantity == "qvel" else "joint_units",)
            if joint
            else (
                ("m", "unitless")
                if pose
                else ("m/s",) if quantity == "lin_vel" else ("rad/s",)
            )
        ),
        shape,
        dtype,
        names,
    )


def _capture_proprioception(env: EmbodiedEnv, proprioception: TensorDict) -> None:
    capture = _current_capture.get()
    if capture is None:
        return
    for quantity in ("qpos", "qvel"):
        if quantity not in proprioception.keys():
            continue
        values = proprioception[quantity]
        descriptor = _entity_state_descriptor(
            env.robot.uid, env.robot, quantity, values
        )
        capture.acquire(
            ("entity_state", env.robot.uid, quantity),
            lambda: ObservationSample(
                descriptor,
                values,
                torch.isfinite(values).all(dim=-1),
                (None,) * env.num_envs,
            ),
        )


def get_entity_state(
    env: EmbodiedEnv,
    obs: EnvObs,
    entity_cfg: SceneEntityCfg,
    quantity: Literal[
        "pose", "qpos", "qvel", "lin_vel", "ang_vel", "segment_state_w"
    ] = "pose",
) -> ObservationSample:
    """Acquire a described original state channel for any observation consumer.

    A capture shares the acquisition across aliases, recording and policy pose
    functors. Missing entities remain invalid, even though policy views retain
    the historical zero-fill behavior. Joint channels contain the complete
    asset-defined order, including mimic joints; selectors are rejected rather
    than silently describing a subset as the complete state. Cable
    ``segment_state_w`` contains each segment's world position, XYZW quaternion,
    COM linear velocity and angular velocity; it does not include solver history.

    Args:
        env: Environment owning the native scene.
        obs: Existing policy observations (unused by this raw producer).
        entity_cfg: Native entity selection without joint/body filtering.
        quantity: State field in original simulator units and coordinates.

    Returns:
        Raw values and explicit row validity, before policy transformations.
    """
    if quantity not in (
        "pose",
        "qpos",
        "qvel",
        "lin_vel",
        "ang_vel",
        "segment_state_w",
    ):
        raise ValueError(f"Unsupported raw state quantity: {quantity!r}.")
    if entity_cfg.joint_names is not None or entity_cfg.joint_ids != slice(None):
        raise ValueError("Raw entity state requires the complete joint order.")
    if entity_cfg.body_names is not None or entity_cfg.body_ids != slice(None):
        raise ValueError(
            "Raw entity state requires the complete entity, not selected bodies."
        )
    return _read_entity_state(env, entity_cfg.uid, quantity)


def _read_entity_state(env: EmbodiedEnv, uid: str, quantity: str) -> ObservationSample:

    def produce() -> ObservationSample:
        obj = env.sim.get_asset(uid) if uid in env.sim.asset_uids else None
        joint = quantity in ("qpos", "qvel")
        if obj is None:
            width = 0 if joint else 7 if quantity == "pose" else 3
            shape = (0, 13) if quantity == "segment_state_w" else (width,)
            values = torch.zeros((env.num_envs, *shape), device=env.device)
            valid = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
            errors = (f"Entity {uid!r} is unavailable.",) * env.num_envs
        else:
            if quantity == "segment_state_w":
                values = obj.data.segment_state_w
            elif quantity == "pose":
                values = obj.get_local_pose(to_matrix=False)
            elif joint:
                values = obj.get_qpos() if quantity == "qpos" else obj.get_qvel()
            elif getattr(obj, "is_static", False):
                # Static velocity is exactly zero. Avoid body_state, which
                # acquires the pose again and concatenates unused state.
                values = torch.zeros((env.num_envs, 3), device=env.device)
            else:
                values = getattr(obj.body_data, quantity)
            valid = torch.isfinite(values).reshape(env.num_envs, -1).all(dim=-1)
            if quantity in ("pose", "segment_state_w"):
                valid &= (
                    (torch.linalg.vector_norm(values[..., 3:7], dim=-1) > 0)
                    .reshape(env.num_envs, -1)
                    .all(dim=-1)
                )
            errors = (None,) * env.num_envs
        descriptor = _entity_state_descriptor(uid, obj, quantity, values)
        return ObservationSample(descriptor, values, valid, errors)

    capture = _current_capture.get()
    if capture is None:
        sample = produce()
        return ObservationSample(
            sample.descriptor,
            sample.values.detach().clone(),
            sample.valid.detach().clone(),
            sample.acquisition_errors,
        )
    return capture.acquire(("entity_state", uid, quantity), produce)


def _get_evaluation_state(
    env: EmbodiedEnv, obs: EnvObs, *, field: str
) -> ObservationSample:
    parts = field.split("/")
    if parts[0] == "material_points":
        from embodichain.lab.gym.envs.task_program._material_points import (
            _evidence,
        )

        return _evidence(env).sample(env, parts[1], parts[2])
    if parts[0] == "fluids":
        _, fluid_uid, receiver_uid, quantity = parts
        candidates = [
            term
            for term in vars(env.cfg.observations).values()
            if getattr(term, "func", None) is get_fluid_volume_in_region
            and [entity.uid for entity in term.params["entity_cfgs"]]
            == [fluid_uid, receiver_uid]
        ]
        if len(candidates) != 1:
            raise ValueError(
                f"Fluid volume rule requires one observation for {fluid_uid!r} "
                f"in receiver {receiver_uid!r}; found {len(candidates)}."
            )
        values = get_fluid_volume_in_region(env, obs, **candidates[0].params)
        descriptor = ObservationDescriptor(
            f"{fluid_uid}/{receiver_uid}",
            quantity,
            "receiver",
            "scalar",
            ("m3",),
            (1,),
            values.dtype,
        )
        valid = torch.isfinite(values[:, 0])
        return ObservationSample(
            descriptor,
            values,
            valid,
            tuple(None if ok else "Invalid volume" for ok in valid.tolist()),
        )
    if parts[0] == "measurements":
        from embodichain.lab.gym.envs.task_program._episode_measurement import (
            _measurement_sample,
        )

        return _measurement_sample(env, parts[1], parts[2])
    if parts[0] == "cables":
        from embodichain.compute.geometry._cable_route import (
            _CABLE_METRICS as _METRICS,
            _CABLE_METRIC_UNITS,
        )

        _, uid, quantity = parts
        if quantity not in _METRICS:
            raise ValueError(f"Unknown cable observation {quantity!r}.")
        bridge = getattr(env, "_active_task_program_bridge", None)
        service = getattr(
            getattr(bridge, "post_policy_port", None), "_cable_runtime", None
        )
        shape = (3,) if quantity == "end_position" else (1,)
        if service is None or service.cfg.simulation_uid != uid:
            values = torch.zeros((env.num_envs, *shape), device=env.device)
            valid = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        else:
            measured = (
                service.metrics()[quantity]
                .float()
                .reshape(len(service.env_ids), *shape)
            )
            values = torch.zeros((env.num_envs, *shape), device=env.device)
            valid = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
            values[service.env_ids] = measured
            state = service.state()
            valid[service.env_ids] = (
                torch.isfinite(measured).all(-1)
                & torch.isfinite(state).all(dim=(1, 2))
                & (state[..., 3:7].norm(dim=-1) > 1e-8).all(-1)
            )
        descriptor = ObservationDescriptor(
            uid,
            quantity,
            "arena",
            "xyz" if shape == (3,) else "scalar",
            (_CABLE_METRIC_UNITS[quantity],),
            shape,
            values.dtype,
        )
        return ObservationSample(
            descriptor,
            values,
            valid,
            tuple(
                None if v else "Cable material session is unavailable."
                for v in valid.tolist()
            ),
        )
    if parts[0] in ("links", "robot_links"):
        owner = parts[0]
        link = parts[-2]
        if owner == "links":
            asset = env.sim.get_articulation(parts[1])
            identity = f"{parts[1]}/{link}"
        else:
            asset = env.robot
            identity = link
        key = (owner, identity)

        def produce() -> ObservationSample:
            values = asset.get_link_pose(link)
            valid = torch.isfinite(values).all(-1) & (values[:, 3:] != 0).any(-1)
            descriptor = _state_descriptor(identity, "pose", (7,), values.dtype, ())
            return ObservationSample(descriptor, values, valid, (None,) * env.num_envs)

    else:
        _, part, quantity = parts
        key = ("evaluation_robot", part, quantity)

        def produce() -> ObservationSample:
            values = env.robot.get_qpos(name=part, target=quantity == "command")
            names = tuple(
                env.robot.joint_names[i] for i in env.robot.get_joint_ids(name=part)
            )
            descriptor = ObservationDescriptor(
                part,
                quantity,
                "joint",
                "joint_order",
                ("joint_units",),
                (len(names),),
                values.dtype,
                names,
            )
            return ObservationSample(
                descriptor,
                values,
                torch.isfinite(values).all(-1),
                (None,) * env.num_envs,
            )

    capture = _current_capture.get()
    return produce() if capture is None else capture.acquire(key, produce)


def _get_deformable_centroid_state(
    env: EmbodiedEnv, obs: EnvObs, *, field: str
) -> ObservationSample:
    """Acquire a mesh-qualified particle centroid through the canonical capture."""
    from embodichain.lab.evaluation._deformable import _centroid_selection

    uid, digest, indices = _centroid_selection(field)
    capture = _current_capture.get()
    replay = getattr(env, "_physical_replay", None)

    def nodes() -> ObservationSample:
        try:
            if replay is None:
                raise ValueError("Missing verified deformable source.")
            surface, value = replay.require_surface(
                env.sim, uid=uid, mesh_sha256=digest
            )
            valid = torch.ones(env.num_envs, dtype=torch.bool, device=value.device)
            reasons = (None,) * env.num_envs
        except (ValueError, AttributeError):
            value = torch.zeros(
                (env.num_envs, 0, 3),
                device=env.device,
                dtype=getattr(replay, "_node_dtype", torch.float32),
            )
            valid = torch.zeros(env.num_envs, dtype=torch.bool, device=value.device)
            reasons = ("foreign_or_missing_mesh",) * env.num_envs
        descriptor = ObservationDescriptor(
            f"{uid}/{digest}",
            "nodes",
            "world",
            "xyz",
            ("m",),
            tuple(value.shape[1:]),
            value.dtype,
        )
        return ObservationSample(descriptor, value, valid, reasons)

    def produce() -> ObservationSample:
        raw = (
            nodes()
            if capture is None
            else capture.acquire(("deformable_nodes", uid, digest), nodes)
        )
        if max(indices) >= raw.values.shape[1]:
            value = raw.values.new_zeros((env.num_envs, 3))
            valid = torch.zeros_like(raw.valid)
            reasons = tuple(
                reason or "particle_index_out_of_range"
                for reason in raw.acquisition_errors
            )
        else:
            selected = raw.values[:, indices, :]
            value = selected.mean(1)
            valid = raw.valid & torch.isfinite(selected).all(dim=(1, 2))
            reasons = raw.acquisition_errors
        descriptor = ObservationDescriptor(
            "/".join(field.split("/")[1:-1]),
            "centroid",
            "world",
            "xyz",
            ("m",),
            (3,),
            value.dtype,
        )
        return ObservationSample(descriptor, value, valid, reasons)

    return (
        produce()
        if capture is None
        else capture.acquire(("deformable_centroid", field), produce)
    )


def _get_segment_start_state(
    env: EmbodiedEnv, obs: EnvObs, *, uid: str, field: str
) -> ObservationSample:
    bridge = getattr(env, "_active_task_program_bridge", None)
    sample = None if bridge is None else bridge._segment_start_observation(field)
    if sample is not None:
        return sample
    source = _read_entity_state(env, uid, "pose")
    return ObservationSample(
        _state_descriptor(uid, "segment_start_pose", (7,), source.values.dtype, ()),
        source.values,
        torch.zeros_like(source.valid),
        ("segment_start_not_captured",) * env.num_envs,
    )


def get_object_pose(
    env: EmbodiedEnv,
    obs: EnvObs,
    entity_cfg: SceneEntityCfg,
    to_matrix: bool = True,
) -> torch.Tensor:
    """Get the arena poses of the objects in the environment.

    If the object with the specified UID does not exist in the environment,
    a zero tensor will be returned.

    Args:
        env: The environment instance.
        obs: The observation dictionary.
        entity_cfg: The configuration of the scene entity.
        to_matrix: Whether to return the pose as a 4x4 transformation matrix. If
            False, returns ``(x, y, z, qx, qy, qz, qw)``.

    Returns:
        A tensor of shape (num_envs, 7) or (num_envs, 4, 4) representing arena poses of the objects.
    """

    if entity_cfg.uid not in env.sim.asset_uids:
        if to_matrix:
            return torch.zeros(
                (env.num_envs, 4, 4), dtype=torch.float32, device=env.device
            )
        else:
            return torch.zeros(
                (env.num_envs, 7), dtype=torch.float32, device=env.device
            )

    # Ordinary policy-only queries preserve the existing native conversion.
    # Explicit boundaries share the canonical pose with recording consumers.
    if _current_capture.get() is not None:
        from embodichain.utils.math import xyz_quat_to_4x4_matrix

        sample = _read_entity_state(env, entity_cfg.uid, "pose")
        return (
            xyz_quat_to_4x4_matrix(sample.values.reshape(-1, 7)).reshape(
                *sample.values.shape[:-1], 4, 4
            )
            if to_matrix
            else sample.values.clone()
        )
    obj = env.sim.get_asset(entity_cfg.uid)
    return obj.get_local_pose(to_matrix=to_matrix)


def get_rigid_object_pose(
    env: EmbodiedEnv,
    obs: EnvObs,
    entity_cfg: SceneEntityCfg,
    to_matrix: bool = True,
) -> torch.Tensor:
    """Get the arena poses of the rigid objects in the environment.

    If the rigid object with the specified UID does not exist in the environment,
    a zero tensor will be returned.

    Note:
        This method will be deprecated in the future and replaced by `get_object_pose` as
        the distinction between rigid objects and general objects is being removed. Please use `get_object_pose` instead when possible.

    Args:
        env: The environment instance.
        obs: The observation dictionary.
        entity_cfg: The configuration of the scene entity.
        to_matrix: Whether to return the pose as a 4x4 transformation matrix. If
            False, returns ``(x, y, z, qx, qy, qz, qw)``.

    Returns:
        A tensor of shape (num_envs, 7) or (num_envs, 4, 4) representing arena poses of the rigid objects.
    """

    if entity_cfg.uid not in env.sim.get_rigid_object_uid_list():
        if to_matrix:
            return torch.zeros(
                (env.num_envs, 4, 4), dtype=torch.float32, device=env.device
            )
        else:
            return torch.zeros(
                (env.num_envs, 7), dtype=torch.float32, device=env.device
            )

    if _current_capture.get() is not None:
        return get_object_pose(env, obs, entity_cfg, to_matrix=to_matrix)
    obj = env.sim.get_rigid_object(entity_cfg.uid)
    return obj.get_local_pose(to_matrix=to_matrix)


def get_object_body_scale(
    env: EmbodiedEnv,
    obs: EnvObs,
    entity_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Get the body scale of the objects in the environment.

    If the object with the specified UID does not exist in the environment,
    a zero tensor will be returned.

    Args:
        env: The environment instance.
        obs: The observation dictionary.
        entity_cfg: The configuration of the scene entity.

    Returns:
        A tensor of shape (num_envs, 3) representing the body scale of the objects.
    """

    if entity_cfg.uid not in env.sim.asset_uids:
        return torch.zeros((env.num_envs, 3), dtype=torch.float32, device=env.device)

    obj = env.sim.get_asset(entity_cfg.uid)
    if isinstance(obj, RigidObject) is False:
        logger.log_error(
            f"Object with UID '{entity_cfg.uid}' is not a RigidObject. Currently only support getting body scale for RigidObject, please check again."
        )

    return obj.get_body_scale()


def get_object_uid(
    env: EmbodiedEnv,
    obs: EnvObs,
    entity_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Get the user IDs of the objects in the environment.

    If the object with the specified UID does not exist in the environment,
    a zero tensor will be returned.

    Note:
        - If asset is RigidObject, the user IDs is shaped as (num_envs,)
        - If asset is Articulation or Robot, the user IDs is shaped as (num_envs, num_links) and ordered by
            link_names in the configuration.

    Args:
        env: The environment instance.
        obs: The observation dictionary.
        entity_cfg: The configuration of the scene entity.

    Returns:
        A tensor of shape (num_envs,) representing the user IDs of the objects.
    """
    if entity_cfg.uid not in env.sim.asset_uids:
        return torch.zeros((env.num_envs,), dtype=torch.int32, device=env.device)

    obj = env.sim.get_asset(entity_cfg.uid)
    if isinstance(obj, (Articulation, Robot, RigidObject)) is False:
        logger.log_error(
            f"Object with UID '{entity_cfg.uid}' is not an Articulation, Robot or RigidObject. Currently only support getting user IDs for Articulation, Robot and RigidObject, please check again."
        )

    return obj.get_user_ids()


def get_rigid_object_velocity(
    env: EmbodiedEnv,
    obs: EnvObs,
    entity_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Get the world velocities of the rigid objects in the environment.

    If the rigid object with the specified UID does not exist in the environment,
    a zero tensor will be returned.

    Args:
        env: The environment instance.
        obs: The observation dictionary.
        entity_cfg: The configuration of the scene entity.

    Returns:
        A tensor of shape (num_envs, 6) representing the linear and angular velocities of the rigid objects.
    """

    if entity_cfg.uid not in env.sim.get_rigid_object_uid_list():
        return torch.zeros((env.num_envs, 6), dtype=torch.float32, device=env.device)

    obj = env.sim.get_rigid_object(entity_cfg.uid)

    return obj.body_data.vel


def normalize_robot_joint_data(
    env: EmbodiedEnv,
    data: torch.Tensor,
    joint_ids: Sequence[int] | None = None,
    limit: Literal["qpos_limits", "qvel_limits"] = "qpos_limits",
    range: Sequence[float] = [0.0, 1.0],
    *,
    control_parts: Sequence[str] | None = None,
) -> torch.Tensor:
    """Normalize selected observation columns using their robot joint limits.

    Args:
        env: The environment instance.
        data: Joint data in the environment's active-joint observation order.
        joint_ids: Observation-column indices to normalize. Mutually exclusive
            with ``control_parts``.
        limit: The type of joint limits to be used for normalization. Options are:
            - `qpos_limits`: Use the joint position limits for normalization.
            - `qvel_limits`: Use the joint velocity limits for normalization.
        range: The range to normalize the joint data to. Defaults to [0.0, 1.0].
        control_parts: Robot control parts whose observed joints are normalized.
            Joint names are resolved against the current robot and mapped into
            ``env.active_joint_ids``, including observed mimic joints.

    Returns:
        The input tensor with the selected columns normalized in place.

    Raises:
        ValueError: If neither or both selectors are given, or the selected
            control parts have no joints in the observation.
    """

    if (joint_ids is None) == (control_parts is None):
        raise ValueError("Specify exactly one of joint_ids or control_parts.")
    robot = env.robot
    if control_parts is not None:
        selected = {
            joint_id
            for part in control_parts
            for joint_id in robot.get_joint_ids(name=part)
        }
        joint_ids = [
            column
            for column, joint_id in enumerate(env.active_joint_ids)
            if joint_id in selected
        ]
        if not joint_ids:
            raise ValueError("Selected control_parts have no observed joints.")

    joint_ids_set = torch.as_tensor(env.active_joint_ids, device=data.device)[joint_ids]
    # shape of target_limits: (num_envs, len(joint_ids), 2)
    target_limits = getattr(robot.body_data, limit)[:, joint_ids_set, :]
    low = target_limits[:, :, 0]
    high = target_limits[:, :, 1]

    # normalize the joint data to the specified range
    data[:, joint_ids] = (data[:, joint_ids] - low) / (high - low) * (
        range[1] - range[0]
    ) + range[0]

    return data


def get_sensor_pose_in_robot_frame(
    env: EmbodiedEnv,
    obs: EnvObs,
    entity_cfg: SceneEntityCfg,
    robot_uid: str | None = None,
    is_right: bool = False,
) -> torch.Tensor:
    """Get the pose of a sensor in the robot's base coordinate frame.

    Args:
        env: The environment instance.
        obs: The observation dictionary.
        entity_cfg: The configuration of the sensor entity.
        robot_uid: The uid of the robot. If None, uses the default robot from env.
        is_right: Whether to return the right camera intrinsics for stereo cameras.
            Defaults to False (left camera). Ignored for monocular cameras.

    Returns:
        A tensor of shape (num_envs, 4, 4) representing the sensor pose in robot coordinates as a transformation matrix.
    """
    # Get robot base pose in world frame
    robot = env.sim.get_robot(robot_uid) if robot_uid else env.robot
    robot_pose = robot.get_local_pose(to_matrix=True)
    robot_pose_inv = torch.linalg.inv(robot_pose)

    # Get sensor pose in world frame
    sensor: Union[Camera, StereoCamera] = env.sim.get_sensor(entity_cfg.uid)
    if sensor is None:
        logger.log_error(
            f"Sensor with UID '{entity_cfg.uid}' not found in the simulation."
        )

    if isinstance(sensor, StereoCamera):
        cam_left_pose, cam_right_pose = sensor.get_left_right_arena_pose()
        if is_right:
            cam_in_robot = torch.matmul(robot_pose_inv, cam_right_pose)
        else:
            cam_in_robot = torch.matmul(robot_pose_inv, cam_left_pose)

    else:
        cam_pose = sensor.get_arena_pose(to_matrix=True)
        # Compute sensor pose in robot coordinate frame: T_robot_cam = inv(T_world_robot) @ T_world_cam
        cam_in_robot = torch.matmul(robot_pose_inv, cam_pose)
    return cam_in_robot


def get_sensor_intrinsics(
    env: EmbodiedEnv,
    obs: EnvObs,
    entity_cfg: SceneEntityCfg,
    is_right: bool = False,
) -> torch.Tensor:
    """Get the intrinsic matrix of a sensor (camera).

    Args:
        env: The environment instance.
        obs: The observation dictionary.
        entity_cfg: The configuration of the sensor entity.
        is_right: Whether to return the right camera intrinsics for stereo cameras.
            Defaults to False (left camera). Ignored for monocular cameras.

    Returns:
        A tensor of shape (num_envs, 3, 3) representing the camera intrinsics.
    """
    sensor = env.sim.get_sensor(entity_cfg.uid)
    if sensor is None:
        logger.log_error(
            f"Sensor with UID '{entity_cfg.uid}' not found in the simulation."
        )
    if isinstance(sensor, StereoCamera):
        left_intrinsics, right_intrinsics = sensor.get_intrinsics()
        return right_intrinsics if is_right else left_intrinsics
    elif isinstance(sensor, Camera):
        return sensor.get_intrinsics()  # (num_envs, 3, 3)
    else:
        logger.log_error(f"Sensor '{entity_cfg.uid}' is not Camera or StereoCamera.")
        return torch.zeros((env.num_envs, 3, 3), dtype=torch.float32)


def compute_semantic_mask(
    env: EmbodiedEnv,
    obs: EnvObs,
    entity_cfg: SceneEntityCfg,
    foreground_uids: Sequence[str],
    is_right: bool = False,
) -> torch.Tensor:
    """Compute the semantic mask for the specified scene entity.

    Note:
        The semantic mask is defined as (B, H, W, len(SemanticMask)) where these channels represents:
        - background channel: the instance id of the background is set to 1 (0 if not background)
        - foreground channel: the instance id of the foreground objects is set to 1 (0 if not foreground)
        - robot left-side channel: the instance id of the robot left-side is set to 1
        - robot right-side channel: the instance id of the robot right-side is set to 1

    Args:
        env: The environment instance.
        obs: The observation dictionary.
        entity_cfg: The configuration of the scene entity.
        foreground_uids: The list of uids for the foreground objects.
        is_right: Whether to use the right camera for stereo cameras. Default is False.
            Only applicable if the sensor is a StereoCamera.

    Returns:
        A tensor of shape (num_envs, height, width) representing the semantic mask.
    """
    from embodichain.data.enum import SemanticMask

    sensor: Union[Camera, StereoCamera] = env.sim.get_sensor(entity_cfg.uid)
    if sensor.cfg.enable_mask is False:
        logger.log_error(
            f"Sensor '{entity_cfg.uid}' does not have mask enabled. Please enable the mask in the sensor configuration."
        )

    if isinstance(sensor, StereoCamera) and is_right:
        mask = obs["sensor"][entity_cfg.uid]["mask_right"]
    else:
        mask = obs["sensor"][entity_cfg.uid]["mask"]

    left_link_indices = [
        i
        for i, link_name in enumerate(env.robot.link_names)
        if link_name.startswith("left_")
    ]
    left_robot_uids = env.robot.user_ids[:, left_link_indices]

    right_link_indices = [
        i
        for i, link_name in enumerate(env.robot.link_names)
        if link_name.startswith("right_")
    ]
    right_robot_uids = env.robot.user_ids[:, right_link_indices]

    mask_exp = mask.unsqueeze(-1)

    left_robot_uids_exp = left_robot_uids.unsqueeze_(1).unsqueeze_(1)
    right_robot_uids_exp = right_robot_uids.unsqueeze_(1).unsqueeze_(1)

    left_robot_mask = (mask_exp == left_robot_uids_exp).any(-1).squeeze_(-1)
    right_robot_mask = (mask_exp == right_robot_uids_exp).any(-1).squeeze_(-1)

    asset_uids = env.sim.asset_uids
    foreground_assets = [
        env.sim.get_asset(uid) for uid in foreground_uids if uid in asset_uids
    ]

    # Appearance companions can have different mask IDs from their physical
    # owner. Assets without a separate render-ID query retain their usual IDs.
    foreground_ids = []
    for asset in foreground_assets:
        get_ids = getattr(asset, "get_render_ids", asset.get_user_ids)
        ids = get_ids()
        foreground_ids.append(ids.unsqueeze(1) if ids.dim() == 1 else ids)
    foreground_uids = torch.cat(foreground_ids, dim=1)

    foreground_uids_exp = foreground_uids.unsqueeze_(1).unsqueeze_(1)

    foreground_mask = (mask_exp == foreground_uids_exp).any(-1).squeeze_(-1)

    background_mask = ~(left_robot_mask | right_robot_mask | foreground_mask).squeeze_(
        -1
    )

    masks = [None, None, None, None]
    masks_ids = [member.value for member in SemanticMask]
    assert len(masks) == len(
        masks_ids
    ), "Different length of mask slots and SemanticMask Enum {}.".format(masks_ids)
    mask_id_to_label = {
        SemanticMask.BACKGROUND.value: background_mask,
        SemanticMask.FOREGROUND.value: foreground_mask,
        SemanticMask.ROBOT_LEFT.value: left_robot_mask,
        SemanticMask.ROBOT_RIGHT.value: right_robot_mask,
    }
    for mask_id in masks_ids:
        masks[mask_id] = mask_id_to_label[mask_id]
    return torch.stack(masks, dim=-1)


def get_robot_eef_pose(
    env: "EmbodiedEnv",
    obs: EnvObs,
    part_name: str | None = None,
    position_only: bool = False,
) -> torch.Tensor:
    """Get robot end-effector pose using forward kinematics.

    Args:
        env: The environment instance.
        obs: The observation dictionary.
        part_name: The name of the control part. If None, uses default part.
        position_only: If True, returns only position (3D). If False, returns full pose (4x4 matrix).

    Returns:
        A tensor of shape (num_envs, 3) if position_only=True, or (num_envs, 4, 4) otherwise.
    """
    robot = env.robot

    if part_name is not None:
        joint_ids = robot.get_joint_ids(part_name)
        qpos = robot.body_data.qpos[:, joint_ids]
        ee_pose = robot.compute_fk(name=part_name, qpos=qpos, to_matrix=True)
    else:
        qpos = robot.get_qpos()
        ee_pose = robot.compute_fk(qpos=qpos, to_matrix=True)

    if position_only:
        return ee_pose[:, :3, 3]
    return ee_pose


def target_position(
    env: "EmbodiedEnv",
    obs: EnvObs,
    target_pose_key: str = "goal_pose",
) -> torch.Tensor:
    """Get virtual target position from env state.

    Reads target pose from env.{target_pose_key} (set by randomize_target_pose event).
    Returns zeros if not yet initialized (e.g., during env initialization before reset).

    Args:
        env: The environment instance
        obs: Observation dict (unused, for API compatibility)
        target_pose_key: Key for target pose in env (default: "goal_pose")

    Returns:
        Target position tensor of shape (num_envs, 3).
        Returns zeros if target_pose_key is not found (e.g., before first reset).
    """
    if not hasattr(env, target_pose_key):
        # Return zeros during initialization (before reset event triggers)
        return torch.zeros(env.num_envs, 3, device=env.device)

    target_poses = getattr(env, target_pose_key)
    if target_poses.dim() == 2:  # (num_envs, 3)
        return target_poses
    else:  # (num_envs, 4, 4)
        return target_poses[:, :3, 3]


class compute_exteroception(Functor):
    """Compute the exteroception for the observation space.

    The exteroception is currently defined as a set of keypoints around a reference pose, which are prjected from 3D
    space to 2D image plane.
    The reference pose can derive from the following sources:
        - Pose from robot control part (e.g., end-effector, usually tcp pose)
        - Object affordance pose (e.g., handle pose of a mug or a pick pose of a cube)

    Therefore, the exteroception are defined in the camera-like sensor, for example.
    descriptor = {
        "cam_high": [
            {
                "type": "affordance",
                "obj_uid": "obj1",
                "key": "grasp_pose",
                "is_arena_coord": True
            },
            {
                "type": "affordance",
                "obj_uid": "obj1",
                "key": "place_pose",
            },
            {
                "type": "robot",
                "control_part": "left_arm",
            },
            {
                "type": "robot",
                "control_part": "right_arm",
            }
        ],
        ...
    }

    Explanation of the parameters:
        - The key of the dictionary is the sensor uid.
        - The value is another dictionary, where the key is the source type, and the value is a dictionary of parameters.
        - For `affordance` source type, the parameters are:
            - `obj_uid`: The uid of the object to get the affordance pose from.
            - `key`: The key of the affordance pose in the affordance data.
            - `is_arena_coord`: Whether the affordance pose is in the arena coordinate system. Default is False.
        - For `robot` source type, the parameters are:
            - `control_part`: The control part of the robot to get the pose from.
    """

    def __init__(
        self,
        cfg: FunctorCfg,
        env: EmbodiedEnv,
    ):
        super().__init__(cfg, env)

        if self._env.num_envs != 1:
            logger.log_error(
                f"Exteroception functor only supported env with 'num_envs=1' but got 'num_envs={self._env.num_envs}'. Please check again."
            )

        self._valid_source = ["robot", "affordance"]

    @staticmethod
    def shift_pose(pose: torch.Tensor, axis: int, shift: float) -> torch.Tensor:
        """Shift the pose along the specified axis by the given amount.

        Args:
            pose: The original pose tensor of shape (B, 4, 4).
            axis: The axis along which to shift (0 for x, 1 for y, 2 for z).
            shift: The amount to shift along the specified axis.
        """
        shift_pose = torch.linalg.inv(pose)
        shift_pose[:, axis, -1] += shift
        shift_pose = torch.linalg.inv(shift_pose)
        return shift_pose

    @staticmethod
    def expand_pose(
        pose: torch.Tensor,
        x_interval: float,
        y_interval: float,
        kpnts_number: int,
        ref_pose: torch.Tensor = None,
    ) -> torch.Tensor:
        """Expand pose with keypoints along x and y axes.

        Args:
            pose: The original pose tensor of shape (B, 4, 4).
            x_interval: The interval for expanding along x-axis.
            y_interval: The interval for expanding along y-axis.
            kpnts_number: Number of keypoints to generate for each axis.
            ref_pose: Reference pose tensor of shape (B, 4, 4). If None, uses identity matrix.

        Returns:
            Expanded poses tensor of shape (B, 1 + 2*kpnts_number, 4, 4).
        """
        batch_size = pose.shape[0]
        device = pose.device

        # Create default reference pose if not provided
        if ref_pose is None:
            ref_pose = (
                torch.eye(4, device=device).unsqueeze_(0).repeat(batch_size, 1, 1)
            )

        # Start with the original pose transformed by ref_pose
        ret = [ref_pose @ pose]

        # Generate x-axis offsets and expand poses
        # TODO: only support 1 env
        xoffset = torch.linspace(-x_interval, x_interval, kpnts_number, device=device)
        for x_shift in xoffset:
            shifted_pose = compute_exteroception.shift_pose(pose, 0, x_shift.item())
            x_expanded = ref_pose @ shifted_pose
            ret.append(x_expanded)

        # Generate y-axis offsets and expand poses
        # TODO: only support 1 env
        yoffset = torch.linspace(-y_interval, y_interval, kpnts_number, device=device)
        for y_shift in yoffset:
            shifted_pose = compute_exteroception.shift_pose(pose, 1, y_shift.item())
            y_expanded = ref_pose @ shifted_pose
            ret.append(y_expanded)

        # Stack all poses along a new dimension
        return torch.stack(ret, dim=1)

    @staticmethod
    def _project_3d_to_2d(
        cam_pose: torch.Tensor,
        intrinsics: torch.Tensor,
        height: int,
        width: int,
        target_poses: torch.Tensor,
        normalize: bool = True,
    ) -> torch.Tensor:
        """Project 3D poses to 2D image plane.

        Args:
            cam_pose: Camera pose of in arena frame of shape (B, 4, 4).
            intrinsics: Camera intrinsic matrix of shape (B, 3, 3).
            height: Image height.
            width: Image width.
            target_poses: 3D poses of shape (B, N, 4, 4).
            normalize: Whether to normalize the projected points to [0, 1] range.

        Returns:
            Projected 2D points of shape (B, N, 2).
        """
        batch_size, num_poses = target_poses.shape[:2]

        # Convert to opencv coordinate system
        cam_pose[:, :3, 1] = -cam_pose[:, :3, 1]
        cam_pose[:, :3, 2] = -cam_pose[:, :3, 2]

        # Expand cam_pose_inv and intrinsics to match target_poses batch dimension
        cam_pose_inv = torch.linalg.inv(cam_pose)  # (B, 4, 4)
        cam_pose_inv_expanded = cam_pose_inv.unsqueeze(1).expand(
            -1, num_poses, -1, -1
        )  # (B, N, 4, 4)
        cam_pose_inv_reshaped = cam_pose_inv_expanded.reshape(-1, 4, 4)  # (B*N, 4, 4)

        intrinsics_expanded = intrinsics.unsqueeze(1).expand(
            -1, num_poses, -1, -1
        )  # (B, N, 3, 3)
        intrinsics_reshaped = intrinsics_expanded.reshape(-1, 3, 3)  # (B*N, 3, 3)

        # Reshape target_poses to (B*N, 4, 4)
        target_poses_reshaped = target_poses.reshape(-1, 4, 4)  # (B*N, 4, 4)

        # Transform 3D points to camera coordinates in parallel
        # Extract translation part (position) from target poses: (B*N, 4, 1)
        target_positions = target_poses_reshaped[:, :, 3:4]  # (B*N, 4, 1)

        # Transform to camera coordinates: (B*N, 4, 1)
        cam_positions = cam_pose_inv_reshaped.bmm(target_positions)  # (B*N, 4, 1)
        cam_positions_3d = cam_positions[:, :3, 0]  # (B*N, 3)

        # Project to 2D using intrinsics in parallel
        # Add small epsilon to avoid division by zero
        eps = 1e-8
        z_safe = torch.clamp(cam_positions_3d[:, 2], min=eps)  # (B*N,)

        # Normalize by depth
        normalized_points = cam_positions_3d[:, :2] / z_safe.unsqueeze(-1)  # (B*N, 2)

        # Convert to homogeneous coordinates and apply intrinsics
        normalized_homogeneous = torch.cat(
            [normalized_points, torch.ones_like(normalized_points[:, :1])], dim=-1
        )  # (B*N, 3)
        pixel_coords = intrinsics_reshaped.bmm(
            normalized_homogeneous.unsqueeze(-1)
        ).squeeze(
            -1
        )  # (B*N, 3)

        # Extract 2D coordinates
        points_2d_flat = pixel_coords[:, :2]  # (B*N, 2)

        # Reshape back to (B, N, 2)
        points_2d = points_2d_flat.reshape(batch_size, num_poses, 2)

        # clip to range [0, width] and [0, height]
        points_2d[..., 0] = torch.clamp(points_2d[..., 0], 0, width - 1)
        points_2d[..., 1] = torch.clamp(points_2d[..., 1], 0, height - 1)

        if normalize:
            # Normalize to [0, 1] range
            points_2d[..., 0] /= width
            points_2d[..., 1] /= height

        return points_2d

    def _get_gripper_ratio(
        self, control_part: str, gripper_qpos: torch.Tensor | None = None
    ):
        robot: Robot = self._env.robot
        gripper_max_limit = robot.body_data.qpos_limits[
            :, robot.get_joint_ids(control_part)
        ][:, 0, 1]

        if gripper_qpos is None:
            gripper_qpos = robot.get_qpos()[:, robot.get_joint_ids(control_part)][:, 0]

        return gripper_qpos / gripper_max_limit

    def _get_robot_exteroception(
        self,
        control_part: str | None = None,
        x_interval: float = 0.02,
        y_interval: float = 0.02,
        kpnts_number: int = 12,
        offset: list | torch.Tensor | None = None,
        follow_eef: bool = False,
    ) -> torch.Tensor:
        """Get the robot exteroception poses.

        Args:
            control_part: The part of the robot to use as reference. If None, uses the base.
            x_interval: The interval for expanding along x-axis.
            y_interval: The interval for expanding along y-axis.
            kpnts_number: Number of keypoints to generate for each axis.
            offset: Intrinsic offset that need to be substracted.
            follow_eef: Whether to follow the gripper or not.

        Returns:
            A tensor of shape (num_envs, 1 + 2*kpnts_number, 4, 4) representing the exteroception poses.
        """
        robot: Robot = self._env.robot
        if control_part is not None:
            current_qpos = robot.get_qpos()[:, robot.get_joint_ids(control_part)]
            robot_pose = robot.compute_fk(
                current_qpos, name=control_part, to_matrix=True
            )
            if follow_eef:
                gripper_ratio = self._get_gripper_ratio(
                    control_part.replace("_arm", "_eef")
                )  # TODO: "_eef" hardcode
                # TODO: only support 1 env
                y_interval = (y_interval * gripper_ratio)[0].item()
        else:
            logger.log_error("Not supported Robot without control part yet.")

        if offset is not None:
            offset = torch.as_tensor(
                offset, dtype=torch.float32, device=self._env.device
            )

            if (offset.ndim > 2) or (offset.shape[-1] != 3):
                logger.log_error(
                    f"Only (N, 3) shaped xyz-intrinsic offset supported, got shape {offset.shape}"
                )
            elif offset.ndim == 1:
                offset = offset[None]
            # TODO: This operation may be slow when large scale Parallelization, but when small (num_envs=1) this operation is faster
            robot_pose[:, :3, 3] = robot_pose[:, :3, 3] - torch.einsum(
                "bij,bj->bi", robot_pose[:, :3, :3], offset
            )

        return compute_exteroception.expand_pose(
            robot_pose,
            x_interval,
            y_interval,
            kpnts_number,
        )

    def _get_object_exteroception(
        self,
        uid: str,
        affordance_key: str,
        x_interval: float = 0.02,
        y_interval: float = 0.02,
        kpnts_number: int = 12,
        is_arena_coord: bool = False,
        follow_eef: str | None = None,
    ) -> torch.Tensor:
        """Get the rigid object exteroception poses.

        Args:
            uid: The UID of the object.
            affordance_key: The key of the affordance to use for the object pose.
            x_interval: The interval for expanding along x-axis.
            y_interval: The interval for expanding along y-axis.
            kpnts_number: Number of keypoints to generate for each axis.
            is_arena_coord: Whether to use the arena coordinate system. Default is False.

        Returns:
            A tensor of shape (num_envs, 1 + 2*kpnts_number, 4, 4) representing the exteroception poses.
        """

        obj: RigidObject = self._env.sim.get_rigid_object(uid)
        if obj is None:
            logger.log_error(
                f"Rigid object with UID '{uid}' not found in the simulation."
            )

        if hasattr(self._env, "affordance_datas") is False:
            logger.log_error(
                "Affordance data is not available in the environment. We cannot compute object exteroception."
            )

        if affordance_key not in self._env.affordance_datas:
            # TODO: should this default behavior be warned?
            # logger.log_warning(
            #     f"Affordance key '{affordance_key}' not found in the affordance data, using identity pose.."
            # )
            pass

        affordance_pose = torch.as_tensor(
            self._env.affordance_datas.get(
                affordance_key, torch.eye(4).repeat(self._env.num_envs, 1, 1)
            ),
            dtype=torch.float32,
        )
        if affordance_pose.ndim < 3:
            affordance_pose = affordance_pose.repeat(self._env.num_envs, 1, 1)

        ref_pose = None if is_arena_coord else obj.get_local_pose(to_matrix=True)

        if follow_eef is not None:
            gripper_ratio = self._get_gripper_ratio(control_part=follow_eef)
            # TODO: only support 1 env
            y_interval = (y_interval * gripper_ratio)[0].item()

        return compute_exteroception.expand_pose(
            affordance_pose,
            x_interval,
            y_interval,
            kpnts_number,
            ref_pose=ref_pose,
        )

    def _check_source_valid(self, source: str) -> bool:
        if source not in self._valid_source:
            logger.log_error(
                f"Invalid exteroception source '{source}'. Supported sources are {self._valid_source}."
            )
        return True

    def __call__(
        self,
        env: EmbodiedEnv,
        obs: EnvObs,
        descriptor: Dict[str, Dict[str, str]],
        x_interval: float = 0.02,
        y_interval: float = 0.02,
        kpnts_number: int = 12,
        groups: int = 6,
    ) -> Dict[str, Dict[str, torch.Tensor]]:
        """Compute the exteroception poses based on the asset type.

        Args:
            descriptor: The observation dictionary.

        Returns:
            A dictionary containing the exteroception poses with key 'exteroception'.
        """

        exteroception = {}
        descriptor = resolve_dict(self._env, descriptor)
        for sensor_uid, sources in descriptor.items():
            sensor: Union[Camera, StereoCamera] = self._env.sim.get_sensor(sensor_uid)
            if sensor is None:
                logger.log_error(
                    f"Sensor with UID '{sensor_uid}' not found in the simulation."
                )

            if not isinstance(sensor, (Camera, StereoCamera)):
                logger.log_error(
                    f"Sensor with UID '{sensor_uid}' is not a Camera or StereoCamera."
                )

            height, width = sensor.cfg.height, sensor.cfg.width

            exteroception[sensor_uid] = {}
            taget_pose_list = []
            for source in sources:
                source_type = source["type"]
                self._check_source_valid(source_type)

                if source_type == "robot":
                    target_pose = self._get_robot_exteroception(
                        control_part=source["control_part"],
                        x_interval=x_interval,
                        y_interval=y_interval,
                        kpnts_number=kpnts_number,
                        offset=source.get("offset", None),
                        follow_eef=source.get("follow_eef", False),
                    )
                elif source_type == "affordance":
                    target_pose = self._get_object_exteroception(
                        uid=source["obj_uid"],
                        affordance_key=source["key"],
                        x_interval=x_interval,
                        y_interval=y_interval,
                        kpnts_number=kpnts_number,
                        is_arena_coord=source["is_arena_coord"],
                        follow_eef=source.get("follow_eef", None),
                    )
                else:
                    logger.log_error(
                        f"Unsupported exteroception source '{source_type}'. Supported sources are 'robot' and 'affordance."
                    )
                taget_pose_list.append(target_pose)

            target_poses = torch.cat(taget_pose_list, dim=1)
            if target_poses.shape[1] / (2 * kpnts_number + 1) != groups:
                logger.log_error(
                    f"Exteroception groups number mismatch. Expected {groups}, but got {int(target_poses.shape[1] / (2 * kpnts_number + 1))}."
                )

            if isinstance(sensor, StereoCamera):
                intrinsics, right_intrinsics = sensor.get_intrinsics()
                left_arena_pose, right_arena_pose = sensor.get_left_right_arena_pose()
                projected_kpnts = compute_exteroception._project_3d_to_2d(
                    left_arena_pose,
                    intrinsics,
                    height,
                    width,
                    target_poses,
                )
                exteroception[sensor_uid]["l"] = projected_kpnts

                projected_kpnts = compute_exteroception._project_3d_to_2d(
                    right_arena_pose,
                    right_intrinsics,
                    height,
                    width,
                    target_poses,
                )
                exteroception[sensor_uid]["r"] = projected_kpnts
            else:
                intrinsics = sensor.get_intrinsics()
                projected_kpnts = compute_exteroception._project_3d_to_2d(
                    sensor.get_arena_pose(to_matrix=True),
                    intrinsics,
                    height,
                    width,
                    target_poses,
                )
                exteroception[sensor_uid] = projected_kpnts

        return exteroception


class get_rigid_object_physics_attributes(Functor):
    """Get the physics attributes of the rigid object in the environment with caching.

    This functor retrieves and caches physics attributes (mass, friction, damping, inertia)
    for rigid objects. The cache is cleared when the environment resets,
    ensuring fresh values are fetched at the start of each episode.

    If the rigid object with the specified UID does not exist in the environment,
    a zero tensor will be returned for each attribute.

    The cached data is stored per entity UID. When called, if data is cached,
    it returns a clone of the cached tensor to prevent accidental modifications.

    .. note::
        Physics attributes are typically constant during an episode, so caching improves
        performance by avoiding repeated queries to the physics engine.

    Args:
        cfg: The configuration object.
        env: The environment instance.
    """

    def __init__(self, cfg: FunctorCfg, env: EmbodiedEnv):
        """Initialize the physics attributes functor.

        Args:
            cfg: The configuration object.
            env: The environment instance.
        """
        super().__init__(cfg, env)
        self._cache: Dict[str, TensorDict] = {}

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        """Clear the cached physics attributes.

        Args:
            env_ids: The environment ids. Defaults to None, which clears all cache.
        """
        self._cache.clear()

    def __call__(
        self,
        env: EmbodiedEnv,
        obs: EnvObs,
        entity_cfg: SceneEntityCfg,
    ) -> TensorDict:
        """Get the physics attributes of the rigid object.

        Args:
            env: The environment instance.
            obs: The observation dictionary.
            entity_cfg: The configuration of the scene entity.

        Returns:
            A TensorDict containing the physics attributes of the rigid object.
            If the object does not exist, zero tensors are returned for each attribute.
        """
        uid = entity_cfg.uid

        # Return cached data if available
        if uid in self._cache:
            cached_dict = self._cache[uid]
            # Return clones to prevent accidental modifications
            return cached_dict.clone()

        # Fetch physics attributes from the rigid object
        if entity_cfg.uid not in env.sim.get_rigid_object_uid_list():
            result = TensorDict(
                {
                    "mass": torch.zeros(
                        (env.num_envs, 1), dtype=torch.float32, device=env.device
                    ),
                    "friction": torch.zeros(
                        (env.num_envs, 1), dtype=torch.float32, device=env.device
                    ),
                    "damping": torch.zeros(
                        (env.num_envs, 1), dtype=torch.float32, device=env.device
                    ),
                    "inertia": torch.zeros(
                        (env.num_envs, 3), dtype=torch.float32, device=env.device
                    ),
                },
                batch_size=[env.num_envs],
                device=env.device,
            )
        else:
            obj = env.sim.get_rigid_object(entity_cfg.uid)

            result = TensorDict(
                {
                    "mass": obj.get_mass(),
                    "friction": obj.get_friction(),
                    "damping": obj.get_damping(),
                    "inertia": obj.get_inertia(),
                },
                batch_size=[env.num_envs],
                device=env.device,
            )

        # Cache the result (store clones to avoid modifying cached data)
        self._cache[uid] = result.clone()

        return result


class get_articulation_joint_drive(Functor):
    """Get the joint drive properties of the articulation in the environment with caching.

    This functor retrieves and caches joint drive properties (stiffness, damping, max_effort, max_velocity, friction)
    for articulations (including robots). The cache is cleared when the environment resets,
    ensuring fresh values are fetched at the start of each episode.

    If the articulation with the specified UID does not exist in the environment,
    a zero tensor will be returned for each attribute.

    The cached data is stored per entity UID. When called, if data is cached,
    it returns a clone of the cached tensor to prevent accidental modifications.

    .. note::
        Joint drive properties are typically constant during an episode, so caching improves
        performance by avoiding repeated queries.

    Args:
        cfg: The configuration object.
        env: The environment instance.
    """

    def __init__(self, cfg: FunctorCfg, env: EmbodiedEnv):
        """Initialize the joint drive functor.

        Args:
            cfg: The configuration object.
            env: The environment instance.
        """
        super().__init__(cfg, env)
        self._cache: Dict[str, TensorDict] = {}

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        """Clear the cached joint drive properties.

        Args:
            env_ids: The environment ids. Defaults to None, which clears all cache.
        """
        self._cache.clear()

    def __call__(
        self,
        env: EmbodiedEnv,
        obs: EnvObs,
        entity_cfg: SceneEntityCfg,
    ) -> TensorDict:
        """Get the joint drive properties of the articulation.

        Args:
            env: The environment instance.
            obs: The observation dictionary.
            entity_cfg: The configuration of the scene entity.

        Returns:
            A TensorDict containing the joint drive properties of the articulation.
            If the object does not exist, zero tensors are returned for each attribute.
        """
        uid = entity_cfg.uid

        # Return cached data if available
        if uid in self._cache:
            cached_dict = self._cache[uid]
            # Return clones to prevent accidental modifications
            return cached_dict.clone()

        # Fetch joint drive properties from the articulation or robot
        if uid in env.sim.get_articulation_uid_list():
            art = env.sim.get_articulation(uid)
        elif uid in env.sim.get_robot_uid_list():
            art = env.sim.get_robot(uid)
        else:
            art = None

        if art is None:
            # We don't know the exact DOF of a non-existent articulation,
            # but usually it's 0 if we don't have it. We will just use 1 as fallback or return empty
            # Wait, Articulation's DOF might not be 1. But to support tensor shape consistency,
            # perhaps 1 is better than failing. We can use a 0-size dimension or 1.
            # get_rigid_object_physics_attributes uses shape (num_envs, 1) for mass, etc.
            # Here we default to 1 joint if not found.
            result = TensorDict(
                {
                    "stiffness": torch.zeros(
                        (env.num_envs, 1), dtype=torch.float32, device=env.device
                    ),
                    "damping": torch.zeros(
                        (env.num_envs, 1), dtype=torch.float32, device=env.device
                    ),
                    "max_effort": torch.zeros(
                        (env.num_envs, 1), dtype=torch.float32, device=env.device
                    ),
                    "max_velocity": torch.zeros(
                        (env.num_envs, 1), dtype=torch.float32, device=env.device
                    ),
                    "friction": torch.zeros(
                        (env.num_envs, 1), dtype=torch.float32, device=env.device
                    ),
                    "armature": torch.zeros(
                        (env.num_envs, 1), dtype=torch.float32, device=env.device
                    ),
                },
                batch_size=[env.num_envs],
                device=env.device,
            )
        else:
            stiffness, damping, max_effort, max_velocity, friction, armature = (
                art.get_joint_drive()
            )
            result = TensorDict(
                {
                    "stiffness": stiffness,
                    "damping": damping,
                    "max_effort": max_effort,
                    "max_velocity": max_velocity,
                    "friction": friction,
                    "armature": armature,
                },
                batch_size=[env.num_envs],
                device=env.device,
            )

        # Cache the result (store clones to avoid modifying cached data)
        self._cache[uid] = result.clone()

        return result


def get_fluid_particle_state(
    env: EmbodiedEnv, obs: EnvObs, entity_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Return opt-in world-frame particle state ``(E, N, 6)``.

    Args:
        env: Owning environment.
        obs: Current observations, unused.
        entity_cfg: Fluid selection.

    Returns:
        Independent positions/velocities; no full-particle recording is enabled implicitly.
    """
    del obs
    fluid = env.sim.get_fluid_object(entity_cfg.uid)
    if fluid is None:
        raise ValueError(f"Unknown fluid {entity_cfg.uid!r}.")
    return fluid.data.particle_state_w


def get_fluid_summary(
    env: EmbodiedEnv, obs: EnvObs, entity_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Return mass, nominal volume, mean speed, RMS speed and finite fraction.

    Args:
        env: Owning environment.
        obs: Current observations, unused.
        entity_cfg: Fluid selection.

    Returns:
        ``(E, 5)`` GPU tensor in kg, cubic metres and metres/second.
    """
    state = get_fluid_particle_state(env, obs, entity_cfg)
    fluid = env.sim.get_fluid_object(entity_cfg.uid)
    speeds = state[..., 3:].norm(dim=-1)
    return torch.stack(
        (
            speeds.new_full((env.num_envs,), fluid.particle_mass * fluid.num_particles),
            speeds.new_full((env.num_envs,), fluid.nominal_volume),
            speeds.mean(-1),
            speeds.square().mean(-1).sqrt(),
            torch.isfinite(state).all(-1).float().mean(-1),
        ),
        dim=-1,
    )


def get_fluid_volume_in_region(
    env: EmbodiedEnv,
    obs: EnvObs,
    entity_cfgs: list[SceneEntityCfg],
    lower: list[float],
    upper: list[float],
    sphere_center: list[float] | None = None,
    sphere_radius: float | None = None,
    radial_profile: list[list[float]] | None = None,
    radial_center_xy: list[float] | None = None,
) -> torch.Tensor:
    """Measure nominal fluid volume inside a rigid-local region.

    Args:
        env: Owning environment.
        obs: Current observations, unused.
        entity_cfgs: Fluid followed by the rigid reference object.
        lower: Inclusive local AABB lower corner, metres.
        upper: Inclusive local AABB upper corner, metres.
        sphere_center: Optional local sphere centre intersected with the AABB.
        sphere_radius: Positive sphere radius, metres, paired with sphere_center.
        radial_profile: Optional receiver-local (height, inner radius) pairs in metres.
        radial_center_xy: Local x and y of the profile axis in metres. Defaults
            to the receiver origin. Bounds and heights stay in receiver coordinates.

    Returns:
        ``(E, 1)`` contained rest volume in cubic metres.
    """
    from embodichain.utils.math import matrix_from_quat
    import math

    if len(entity_cfgs) != 2:
        raise ValueError(
            "Region measurement requires fluid and rigid-reference selections."
        )
    fluid = env.sim.get_fluid_object(entity_cfgs[0].uid)
    rigid = env.sim.get_rigid_object(entity_cfgs[1].uid)
    if fluid is None or rigid is None:
        raise ValueError("Unknown fluid or region reference.")
    bounds = torch.as_tensor([lower, upper], dtype=torch.float32, device=env.device)
    if (
        bounds.shape != (2, 3)
        or not torch.isfinite(bounds).all()
        or not (bounds[1] > bounds[0]).all()
    ):
        raise ValueError("Region bounds must be finite increasing 3D corners.")
    pose = rigid.get_local_pose()
    origin_w = pose[:, :3] + env.sim.arena_offsets
    local = torch.bmm(
        fluid.data.particle_pos_w - origin_w[:, None], matrix_from_quat(pose[:, 3:])
    )
    inside = ((local >= bounds[0]) & (local <= bounds[1])).all(-1)
    if (sphere_center is None) != (sphere_radius is None):
        raise ValueError("sphere_center and sphere_radius must be supplied together.")
    if sphere_center is not None:
        center = torch.as_tensor(sphere_center, dtype=torch.float32, device=env.device)
        if (
            center.shape != (3,)
            or not torch.isfinite(center).all()
            or not math.isfinite(sphere_radius)
            or sphere_radius <= 0
        ):
            raise ValueError("Sphere needs a finite centre and positive radius.")
        inside &= (local - center).square().sum(-1) <= sphere_radius**2
    if radial_center_xy is not None and radial_profile is None:
        raise ValueError("radial_center_xy requires a radial_profile.")
    if radial_profile is not None:
        xy = local[..., :2]
        if radial_center_xy is not None:
            axis = bounds.new_tensor(radial_center_xy)
            if axis.shape != (2,) or not torch.isfinite(axis).all():
                raise ValueError("radial_center_xy requires two finite coordinates.")
            xy = xy - axis
        profile = bounds.new_tensor(radial_profile)
        if (
            profile.ndim != 2
            or profile.shape[0] < 2
            or profile.shape[1] != 2
            or not torch.isfinite(profile).all()
            or not (profile[:, 1] > 0).all()
            or not (profile[1:, 0] > profile[:-1, 0]).all()
        ):
            raise ValueError(
                "Receiver profile requires increasing heights and positive radii."
            )
        heights, radii = profile.T
        z = local[..., 2]
        ix = torch.searchsorted(heights.contiguous(), z.contiguous()).clamp(
            1, len(profile) - 1
        )
        alpha = (z - heights[ix - 1]) / (heights[ix] - heights[ix - 1])
        radius = torch.lerp(radii[ix - 1], radii[ix], alpha)
        inside &= (
            (z >= heights[0])
            & (z <= heights[-1])
            & (xy.square().sum(-1) <= radius.square())
        )
    return inside.sum(-1, keepdim=True).float() * fluid.cfg.particle_spacing**3
