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
import random
import weakref
import copy
import numpy as np
from pathlib import Path

from typing import TYPE_CHECKING, Dict, Literal, Sequence, Union

from embodichain.lab.sim.objects import (
    Light,
    RigidObject,
    Articulation,
    RigidObjectGroup,
)
from embodichain.lab.sim.sensors import Camera, StereoCamera
from embodichain.lab.gym.envs.managers.cfg import SceneEntityCfg
from embodichain.lab.gym.envs.managers import Functor, FunctorCfg
from embodichain.lab.sim import (
    VisualMaterial,
    VisualMaterialInst,
    VisualMaterialCfg,
)
from embodichain.utils.string import resolve_matching_names
from embodichain.utils.math import (
    matrix_from_quat,
    sample_uniform,
    quat_from_euler_xyz,
    euler_xyz_from_quat,
)
from embodichain.utils import logger
from embodichain.data import get_data_path

if TYPE_CHECKING:
    from embodichain.lab.gym.envs import EmbodiedEnv


__all__ = [
    "randomize_camera_extrinsics",
    "randomize_light",
    "randomize_emission_light",
    "randomize_camera_intrinsics",
    "set_rigid_object_visual_material",
    "set_rigid_object_group_visual_material",
    "randomize_visual_material",
    "randomize_indirect_lighting",
]


def set_rigid_object_visual_material(
    env: EmbodiedEnv,
    env_ids: Union[torch.Tensor, None],
    entity_cfg: SceneEntityCfg,
    mat_cfg: Union[VisualMaterialCfg, Dict],
) -> None:
    """Set a rigid object's visual material (deterministic, non-random).

    This helper exists to support configs that want fixed colors/materials during reset.

    Args:
        env: Environment instance.
        env_ids: Target env ids. If None, applies to all envs.
        entity_cfg: Scene entity config (must point to a rigid object).
        mat_cfg: Visual material configuration. Can be a VisualMaterialCfg object or a dict.
            If a dict is provided, it will be converted to VisualMaterialCfg using from_dict().
            If uid is not specified in mat_cfg, it will default to "{entity_uid}_mat".
    """
    if entity_cfg.uid not in env.sim.get_rigid_object_uid_list():
        return

    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device="cpu")
    else:
        env_ids = env_ids.cpu()

    if isinstance(mat_cfg, dict):
        mat_cfg = VisualMaterialCfg.from_dict(mat_cfg)

    mat_cfg = copy.deepcopy(mat_cfg)

    if not mat_cfg.uid or mat_cfg.uid == "default_mat":
        mat_cfg.uid = f"{entity_cfg.uid}_mat"

    mat = env.sim.create_visual_material(mat_cfg)
    obj: RigidObject = env.sim.get_rigid_object(entity_cfg.uid)
    obj.set_visual_material(mat, env_ids=env_ids, update_default=True)
    for instance in obj.get_visual_material_inst(env_ids=env_ids):
        mat.set_default_properties(instance, mat_cfg)


def set_rigid_object_group_visual_material(
    env: EmbodiedEnv,
    env_ids: torch.Tensor | None,
    entity_cfg: SceneEntityCfg,
    mat_cfg: VisualMaterialCfg | Dict,
) -> None:
    """Set a rigid object group's visual material (deterministic, non-random).

    This helper exists to support configs that want fixed colors/materials during reset.

    Args:
        env: Environment instance.
        env_ids: Target env ids. If None, applies to all envs.
        entity_cfg: Scene entity config (must point to a rigid object).
        mat_cfg: Visual material configuration. Can be a VisualMaterialCfg object or a dict.
            If a dict is provided, it will be converted to VisualMaterialCfg using from_dict().
            If uid is not specified in mat_cfg, it will default to "{entity_uid}_mat".
    """
    if entity_cfg.uid not in env.sim.get_rigid_object_group_uid_list():
        return

    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device="cpu")
    else:
        env_ids = env_ids.cpu()

    if isinstance(mat_cfg, dict):
        mat_cfg = VisualMaterialCfg.from_dict(mat_cfg)

    mat_cfg = copy.deepcopy(mat_cfg)

    if not mat_cfg.uid or mat_cfg.uid == "default_mat":
        mat_cfg.uid = f"{entity_cfg.uid}_mat"

    mat = env.sim.create_visual_material(mat_cfg)
    obj: RigidObjectGroup = env.sim.get_rigid_object_group(entity_cfg.uid)
    obj.set_visual_material(mat, env_ids=env_ids, reset_properties=True)


# Keyed by the camera object, so envs that reuse a camera uid each warn once.
_WARNED_IGNORED_CAMERA_RANGES: weakref.WeakKeyDictionary[
    object, set[tuple[str, ...]]
] = weakref.WeakKeyDictionary()


def _warn_ignored_camera_ranges(
    camera: object, uid: str, mode: str, ranges: Dict[str, object], expected: str
) -> None:
    """Warn once per camera when ranges that its extrinsics mode never reads are set."""
    ignored = tuple(name for name, value in ranges.items() if value is not None)
    if not ignored:
        return
    warned = _WARNED_IGNORED_CAMERA_RANGES.setdefault(camera, set())
    if ignored in warned:
        return
    warned.add(ignored)
    logger.log_warning(
        f"randomize_camera_extrinsics: camera '{uid}' uses {mode} extrinsics, "
        f"so {', '.join(ignored)} {'is' if len(ignored) == 1 else 'are'} ignored. "
        f"Use {expected} for this camera instead."
    )


def _normalize_camera_env_ids(
    env: EmbodiedEnv, env_ids: Sequence[int] | torch.Tensor | None
) -> Sequence[int] | torch.Tensor:
    """Normalize camera event indices so global and reset events share one path."""
    if env_ids is None or isinstance(env_ids, slice):
        return torch.arange(env.num_envs, device=env.device)
    if isinstance(env_ids, torch.Tensor):
        return env_ids
    return torch.as_tensor(env_ids, device=env.device)


def _sample_camera_range(
    value_range: tuple[list[float], list[float]],
    size: tuple[int, ...],
    device: torch.device | str,
) -> torch.Tensor:
    """Sample one camera randomization range on the environment device."""
    return sample_uniform(
        lower=torch.tensor(value_range[0], dtype=torch.float32, device=device),
        upper=torch.tensor(value_range[1], dtype=torch.float32, device=device),
        size=size,
        device=device,
    )


def _sample_camera_pose(
    extrinsics: object,
    num_instances: int,
    device: torch.device | str,
    pos_range: tuple[list[float], list[float]] | None,
    euler_range: tuple[list[float], list[float]] | None,
    *,
    parented: bool,
) -> torch.Tensor:
    """Sample a pose-mode camera transform in the camera configuration frame."""
    init_pos = torch.tensor(
        getattr(extrinsics, "pos", [0.0, 0.0, 0.0]),
        dtype=torch.float32,
        device=device,
    )
    init_quat = torch.tensor(
        getattr(extrinsics, "quat", [0.0, 0.0, 0.0, 1.0]),
        dtype=torch.float32,
        device=device,
    )
    new_pose = torch.cat((init_pos, init_quat)).repeat(num_instances, 1)

    if pos_range is not None:
        new_pose[:, :3] += _sample_camera_range(pos_range, (num_instances, 3), device)

    if euler_range is not None:
        init_euler = torch.stack(
            euler_xyz_from_quat(init_quat.repeat(num_instances, 1)), dim=1
        )
        random_value = _sample_camera_range(euler_range, (num_instances, 3), device)
        roll, pitch, yaw = (init_euler + random_value).unbind(dim=1)
        new_pose[:, 3:7] = quat_from_euler_xyz(roll, pitch, yaw)

    if parented:
        return new_pose

    # Camera.reset() converts arena-frame poses to the renderer's OpenGL frame
    # by flipping the camera's up and forward axes. Keep randomization aligned
    # with reset for non-mounted pose cameras.
    pose = torch.eye(4, dtype=torch.float32, device=device).repeat(num_instances, 1, 1)
    pose[:, :3, :3] = matrix_from_quat(new_pose[:, 3:7])
    pose[:, :3, 3] = new_pose[:, :3]
    pose[:, :3, 1] *= -1
    pose[:, :3, 2] *= -1
    return pose


def randomize_camera_extrinsics(
    env: EmbodiedEnv,
    env_ids: Sequence[int] | torch.Tensor | None,
    entity_cfg: SceneEntityCfg,
    pos_range: tuple[list[float], list[float]] | None = None,
    euler_range: tuple[list[float], list[float]] | None = None,
    eye_range: tuple[list[float], list[float]] | None = None,
    target_range: tuple[list[float], list[float]] | None = None,
    up_range: tuple[list[float], list[float]] | None = None,
) -> None:
    """
    Randomize camera extrinsic properties (position and orientation).

    The perturbation depends on how the camera pose is defined.

    - Pose extrinsics use ``pos_range``/``euler_range`` whether the camera is
      mounted to a parent or placed directly in the arena.
    - Look-at extrinsics use ``eye_range``/``target_range``/``up_range`` and
      recompute the camera pose with ``look_at``.

    Args:
        env: The environment instance.
        env_ids: The environment IDs to apply the randomization.
        entity_cfg (SceneEntityCfg): The configuration of the scene entity to randomize.
        pos_range: Position perturbation range (pose mode).
        euler_range: Euler angle perturbation range (pose mode).
        eye_range: Eye position perturbation range (look_at mode).
        target_range: Target position perturbation range (look_at mode).
        up_range: Up vector perturbation range (look_at mode).

    Ranges that do not apply to the camera's extrinsics mode are ignored; a
    warning is logged once per camera so that such config mistakes are visible.
    """
    camera: Union[Camera, StereoCamera] = env.sim.get_sensor(entity_cfg.uid)
    env_ids = _normalize_camera_env_ids(env, env_ids)
    num_instance = len(env_ids)

    extrinsics = camera.cfg.extrinsics

    if extrinsics.parent is not None and extrinsics.eye is not None:
        raise ValueError(
            f"Camera '{entity_cfg.uid}' cannot combine parent-attached and "
            "look-at extrinsics. Configure either parent/pos/quat or "
            "eye/target/up."
        )

    if extrinsics.eye is not None:
        # Look-at mode is arena-frame; parent-attached look-at configurations
        # are rejected above because their frame semantics are ambiguous.
        if extrinsics.target is None:
            raise ValueError(
                f"Camera '{entity_cfg.uid}' look-at extrinsics require target."
            )
        _warn_ignored_camera_ranges(
            camera,
            entity_cfg.uid,
            "look_at (eye / target / up)",
            {"pos_range": pos_range, "euler_range": euler_range},
            "eye_range / target_range / up_range",
        )
        init_eye = (
            torch.tensor(extrinsics.eye, dtype=torch.float32, device=env.device)
            .unsqueeze(0)
            .repeat(num_instance, 1)
        )
        init_target = (
            torch.tensor(extrinsics.target, dtype=torch.float32, device=env.device)
            .unsqueeze(0)
            .repeat(num_instance, 1)
        )
        init_up = (
            torch.tensor(
                extrinsics.up if extrinsics.up is not None else [0.0, 0.0, 1.0],
                dtype=torch.float32,
                device=env.device,
            )
            .unsqueeze(0)
            .repeat(num_instance, 1)
        )

        if eye_range is not None:
            new_eye = init_eye + _sample_camera_range(
                eye_range, (num_instance, 3), env.device
            )
        else:
            new_eye = init_eye

        if target_range is not None:
            new_target = init_target + _sample_camera_range(
                target_range, (num_instance, 3), env.device
            )
        else:
            new_target = init_target

        if up_range is not None:
            new_up = init_up + _sample_camera_range(
                up_range, (num_instance, 3), env.device
            )
        else:
            new_up = init_up

        camera.look_at(new_eye, new_target, new_up, env_ids=env_ids)

    else:
        # Pose mode works for both parent-mounted and arena-frame cameras.
        _warn_ignored_camera_ranges(
            camera,
            entity_cfg.uid,
            "pose (parent)" if extrinsics.parent is not None else "pose (arena)",
            {
                "eye_range": eye_range,
                "target_range": target_range,
                "up_range": up_range,
            },
            "pos_range / euler_range",
        )
        pose = _sample_camera_pose(
            extrinsics,
            num_instance,
            env.device,
            pos_range,
            euler_range,
            parented=extrinsics.parent is not None,
        )
        camera.set_local_pose(pose, env_ids=env_ids)


def randomize_light(
    env: EmbodiedEnv,
    env_ids: Union[torch.Tensor, None],
    entity_cfg: SceneEntityCfg,
    position_range: tuple[list[float], list[float]] | None = None,
    color_range: tuple[list[float], list[float]] | None = None,
    intensity_range: tuple[float, float] | None = None,
    direction_range: tuple[list[float], list[float]] | None = None,
) -> None:
    """Randomize light properties by adding, scaling, or setting random values.

    This function allows randomizing light properties in the scene. The function samples random values from the
    given distribution parameters and adds, scales, or sets the values into the physics simulation based on the
    operation.

    The distribution parameters are lists of two elements each, representing the lower and upper bounds of the
    distribution for the x, y, and z components of the light properties. The function samples random values for each
    component independently.

    .. attention::
        This function applied the same light properties for all the environments.

        position_range is the x, y, z value added into light's cfg.init_pos.
        color_range is the absolute r, g, b value set to the light object.
        intensity_range is the value added into light's cfg.intensity.
        direction_range is the x, y, z value added into light's cfg.direction.
        (Only applicable for ``"sun"``, ``"direction"``, ``"spot"``, ``"rect"``, and ``"mesh"`` light types.)

    .. tip::
        This function uses CPU tensors to assign light properties.

    .. warning::
        ``position_range`` is ignored for global scene lights (``"sun"``, ``"direction"``)
        because they are infinite-distance lights with no meaningful position.
        Use ``direction_range`` instead for these light types.

    Args:
        env (EmbodiedEnv): The environment instance.
        env_ids (Union[torch.Tensor, None]): The environment IDs to apply the randomization.
        entity_cfg (SceneEntityCfg): The configuration of the scene entity to randomize.
        position_range (tuple[list[float], list[float]] | None): The range for the position randomization.
        color_range (tuple[list[float], list[float]] | None): The range for the color randomization.
        intensity_range (tuple[float, float] | None): The range for the intensity randomization.
        direction_range (tuple[list[float], list[float]] | None): The range for the direction randomization.
            Only applicable for directional light types (``"sun"``, ``"direction"``, ``"spot"``,
            ``"rect"``, ``"mesh"``).
    """

    light: Light = env.sim.get_light(entity_cfg.uid)
    if light is None:
        return

    is_global = light.is_global if hasattr(light, "is_global") else False

    # For global lights, normalize env_ids to avoid index-out-of-range
    if is_global or light.num_instances == 1:
        num_instance = 1
        effective_env_ids = None
    else:
        num_instance = light.num_instances if env_ids is None else len(env_ids)
        effective_env_ids = env_ids

    fields: dict[str, torch.Tensor] = {}

    if position_range:
        if is_global:
            logger.log_warning(
                f"position_range ignored for global light '{entity_cfg.uid}' "
                f"(type='{light.cfg.light_type}'). Use direction_range instead."
            )
        else:
            init_pos = light.cfg.init_pos
            new_pos = (
                torch.tensor(init_pos, dtype=torch.float32)
                .unsqueeze_(0)
                .repeat(num_instance, 1)
            )
            random_value = sample_uniform(
                lower=torch.tensor(position_range[0]),
                upper=torch.tensor(position_range[1]),
                size=new_pos.shape,
            )
            new_pos += random_value
            fields["position"] = new_pos

    if color_range:
        color = torch.zeros((num_instance, 3), dtype=torch.float32)
        random_value = sample_uniform(
            lower=torch.tensor(color_range[0]),
            upper=torch.tensor(color_range[1]),
            size=color.shape,
        )
        color += random_value
        fields["color"] = color

    if intensity_range:
        init_intensity = light.cfg.intensity
        new_intensity = (
            torch.tensor(init_intensity, dtype=torch.float32)
            .unsqueeze_(0)
            .repeat(num_instance, 1)
        )
        random_value = sample_uniform(
            lower=torch.tensor(intensity_range[0]),
            upper=torch.tensor(intensity_range[1]),
            size=new_intensity.shape,
        )
        new_intensity += random_value
        new_intensity.squeeze_(1)
        fields["intensity"] = new_intensity

    if direction_range:
        light_type = light.cfg.light_type
        if light_type not in ("sun", "direction", "spot", "rect", "mesh"):
            logger.log_warning(
                f"direction_range ignored for light '{entity_cfg.uid}' "
                f"(type='{light_type}'). Direction only applicable to "
                f"'sun', 'direction', 'spot', 'rect', and 'mesh' types."
            )
            if fields:
                light.apply_state(**fields, env_ids=effective_env_ids)
            return

        init_dir = light.cfg.direction
        new_dir = (
            torch.tensor(init_dir, dtype=torch.float32)
            .unsqueeze_(0)
            .repeat(num_instance, 1)
        )
        random_value = sample_uniform(
            lower=torch.tensor(direction_range[0]),
            upper=torch.tensor(direction_range[1]),
            size=new_dir.shape,
        )
        new_dir += random_value
        fields["direction"] = new_dir

    if fields:
        light.apply_state(**fields, env_ids=effective_env_ids)


def randomize_emission_light(
    env: EmbodiedEnv,
    env_ids: Union[torch.Tensor, None],
    color_range: tuple[list[float], list[float]] | None = None,
    intensity_range: tuple[float, float] | None = None,
) -> None:
    """Randomize emission light properties by adding, scaling, or setting random values.

    This function allows randomizing emission light properties in the scene. The function samples random values from the
    given distribution parameters and adds, scales, or sets the values into the physics simulation based on the
    operation.

    The distribution parameters are lists of two elements each, representing the lower and upper bounds of the
    distribution for the r, g, b components of the light color and intensity. The function samples random values for each
    component independently.

    .. attention::
        This function applied the same emission light properties for all the environments.

        color_range is the absolute r, g, b value set on the emission light.
        intensity_range is the absolute intensity value set on the emission light.
    """

    color = None
    if color_range:
        color = torch.zeros((1, 3), dtype=torch.float32)
        random_value = sample_uniform(
            lower=torch.tensor(color_range[0]),
            upper=torch.tensor(color_range[1]),
            size=color.shape,
        )
        color += random_value

    intensity = None
    if intensity_range:
        intensity = np.random.uniform(intensity_range[0], intensity_range[1])

    if isinstance(color, torch.Tensor):
        color_arg = color.squeeze(0).tolist()
    else:
        color_arg = None
    env.sim.set_emission_light(color=color_arg, intensity=intensity)


def randomize_camera_intrinsics(
    env: EmbodiedEnv,
    env_ids: Union[torch.Tensor, None],
    entity_cfg: SceneEntityCfg,
    focal_x_range: tuple[float, float] | None = None,
    focal_y_range: tuple[float, float] | None = None,
    cx_range: tuple[float, float] | None = None,
    cy_range: tuple[float, float] | None = None,
) -> None:
    """Randomize camera intrinsic properties by adding, scaling, or setting random values.

    This function allows randomizing camera intrinsic parameters in the scene. The function samples random values
    from the given distribution parameters and adds, scales, or sets the values into the physics simulation based
    on the operation.

    The distribution parameters are tuples of two elements each, representing the lower and upper bounds of the
    distribution for the focal length (fx, fy) and principal point (cx, cy) components of the camera intrinsics.
    The function samples random values for each component independently.

    .. attention::
        This function applies the same intrinsic properties for all the environments.

        focal_x_range and focal_y_range are values added to the camera's current fx and fy values.
        focal_xy_range is a combined range for both fx and fy, where the range is specified as
        [[fx_min, fy_min], [fx_max, fy_max]].
        cx_range and cy_range are values added to the camera's current cx and cy values.

    .. tip::
        This function uses CPU tensors to assign camera intrinsic properties.

    Args:
        env (EmbodiedEnv): The environment instance.
        env_ids (Union[torch.Tensor, None]): The environment IDs to apply the randomization.
        entity_cfg (SceneEntityCfg): The configuration of the scene entity to randomize.
        focal_x_range (tuple[float, float] | None): The range for the focal length x randomization.
        focal_y_range (tuple[float, float] | None): The range for the focal length y randomization.
        cx_range (tuple[float, float] | None): The range for the principal point x randomization.
        cy_range (tuple[float, float] | None): The range for the principal point y randomization.
    """

    camera: Union[Camera, StereoCamera] = env.sim.get_sensor(entity_cfg.uid)
    num_instance = len(env_ids)

    # Get current intrinsics as baseline
    current_intrinsics = camera.cfg.intrinsics  # (fx, fy, cx, cy)

    # Create new intrinsics tensor for all instances
    new_intrinsics = (
        torch.tensor(current_intrinsics, dtype=torch.float32)
        .unsqueeze(0)
        .repeat(num_instance, 1)
    )

    # Randomize focal length x (fx)
    if focal_x_range:
        random_value = sample_uniform(
            lower=torch.tensor(focal_x_range[0]),
            upper=torch.tensor(focal_x_range[1]),
            size=(num_instance,),
        )
        new_intrinsics[:, 0] += random_value

    # Randomize focal length y (fy)
    if focal_y_range:
        random_value = sample_uniform(
            lower=torch.tensor(focal_y_range[0]),
            upper=torch.tensor(focal_y_range[1]),
            size=(num_instance,),
        )
        new_intrinsics[:, 1] += random_value

    # Randomize principal point x (cx)
    if cx_range:
        random_value = sample_uniform(
            lower=torch.tensor(cx_range[0]),
            upper=torch.tensor(cx_range[1]),
            size=(num_instance,),
        )
        new_intrinsics[:, 2] += random_value

    # Randomize principal point y (cy)
    if cy_range:
        random_value = sample_uniform(
            lower=torch.tensor(cy_range[0]),
            upper=torch.tensor(cy_range[1]),
            size=(num_instance,),
        )
        new_intrinsics[:, 3] += random_value

    camera.set_intrinsics(new_intrinsics, env_ids=env_ids)


class randomize_visual_material(Functor):
    """Randomize the visual material properties of a RigidObject or Articulation.

    Supported properties are base color, base-color texture, metallic factor,
    roughness, and index of refraction. Textures from ``texture_path`` are
    preloaded during initialization. The default ground plane can be selected
    with ``entity_cfg.uid="default_plane"``.

    By default, the functor retains the asset's original material instances and
    creates working instances from their existing templates. Set
    ``fallback_to_new=True`` to force the legacy new-material path.
    """

    def __init__(self, cfg: FunctorCfg, env: EmbodiedEnv):
        """Initialize the term.

        Args:
            cfg: The configuration of the functor.
            env: The environment instance.

        Raises:
            ValueError: If the asset is not a RigidObject or an Articulation.
        """
        super().__init__(cfg, env)

        self.entity_cfg: SceneEntityCfg = cfg.params["entity_cfg"]

        # special case: default ground plane.
        if self.entity_cfg.uid == "default_plane":
            pass
        else:
            if self.entity_cfg.uid not in env.sim.asset_uids:
                self.entity = None
            else:
                self.entity: Union[RigidObject, Articulation] = env.sim.get_asset(
                    self.entity_cfg.uid
                )

                if not isinstance(self.entity, (RigidObject, Articulation)):
                    raise ValueError(
                        f"Randomization functor 'randomize_visual_material' not supported for asset: '{self.entity_cfg.uid}'"
                        f" with type: '{type(self.entity)}'."
                    )

        # TODO: Maybe need to consider two cases:
        # 1. the texture folder is very large, and we don't want to load all the textures into memory.
        # 2. the texture is generated on the fly.

        # Preload textures (currently only base color textures are supported)
        self.textures = []
        _raw_texture_path = cfg.params.get("texture_path", None)
        texture_path = (
            get_data_path(_raw_texture_path) if _raw_texture_path is not None else None
        )
        if texture_path is not None:
            from embodichain.utils.utility import read_all_folder_images

            texture_key = str(Path(texture_path).expanduser().resolve())
            # check if the texture group is already loaded in the global texture cache
            if texture_key in env.sim.get_texture_cache():
                logger.log_info(
                    f"Texture group '{texture_key}' is already loaded in the global texture cache."
                )
                self.textures = env.sim.get_texture_cache(texture_key)
            else:
                self.textures = read_all_folder_images(texture_path)

                # padding the texture with alpha channel if not exist
                for i in range(len(self.textures)):
                    if self.textures[i].shape[2] == 3:
                        data = torch.as_tensor(self.textures[i])
                        alpha_channel = (
                            torch.ones(
                                (data.shape[0], data.shape[1], 1), dtype=data.dtype
                            )
                            * 255
                        )
                        data = torch.cat((data, alpha_channel), dim=2)
                        self.textures[i] = data

                env.sim.set_texture_cache(texture_key, self.textures)

        self._fallback_to_new = bool(cfg.params.get("fallback_to_new", False))
        self._shared = bool(cfg.params.get("shared", False))
        self._new_mode = False
        self._reuse_state = None
        self._legacy_mat = None
        self._library_textures: list = []
        self._solid_textures: list = []
        self._texture_key = (
            str(Path(texture_path).expanduser().resolve())
            if texture_path is not None
            else ""
        )

        can_reuse = (
            not self._fallback_to_new
            and self.entity_cfg.uid != "default_plane"
            and isinstance(self.entity, (RigidObject, Articulation))
        )
        if can_reuse:
            try:
                self._init_reuse(env)
                self._new_mode = True
            except Exception as e:  # noqa: BLE001 - degrade gracefully
                logger.log_warning(
                    f"randomize_visual_material: reuse-existing-material unavailable for "
                    f"'{self.entity_cfg.uid}' ({e}); falling back to new-material path."
                )
                self._new_mode = False
        if not self._new_mode:
            self._init_legacy(env)
            # The legacy path used to upload a new Texture on every invocation.
            # This is especially easy to hit for the default plane and for an
            # automatic reuse-to-legacy fallback, where clean_materials() is not
            # safe to call because live Python Material objects are retained.
            # Reuse the same bounded texture pools as the existing-material path
            # instead, so repeated randomization does not consume texture IDs.
            self._build_library_textures(env)
            self._build_solid_textures(env)

    def _init_reuse(self, env: EmbodiedEnv) -> None:
        """Init the reuse path: capture existing materials, pre-create textures, resolve tiers."""
        if isinstance(self.entity, RigidObject):
            self._reuse_state = self.entity.get_existing_visual_material(
                shared=self._shared
            )
        elif isinstance(self.entity, Articulation):
            _, link_names = resolve_matching_names(
                self.entity_cfg.link_names, self.entity.link_names
            )
            self.entity_cfg.link_names = link_names
            self._reuse_state = self.entity.get_existing_visual_material(
                link_names=link_names, shared=self._shared
            )
        self._build_library_textures(env)
        self._build_solid_textures(env)
        self._resolve_tier_probs()

    def _build_library_textures(self, env: EmbodiedEnv) -> None:
        """Pre-create dexsim Texture objects once, cached at sim level across functors."""
        self._library_textures = []
        if not self.textures:
            return
        sim = env.sim
        cache = sim.get_texture_cache()  # whole dict when key is None
        tex_key = f"{self._texture_key}__tex_objs"
        if tex_key in cache:
            self._library_textures = cache[tex_key]
            return
        dexsim_env = sim.get_env()
        self._library_textures = [
            dexsim_env.create_color_texture(t.cpu().numpy(), has_alpha=True)
            for t in self.textures
        ]
        sim.set_texture_cache(tex_key, self._library_textures)

    def _build_solid_textures(self, env: EmbodiedEnv) -> None:
        """Create a bounded, shared palette for solid-color randomization.

        DexSim's hybrid renderer uses a base-color texture in place of the material
        base-color factor, so a white texture cannot be tinted through
        :meth:`VisualMaterialInst.set_base_color`. A small palette keeps the colors
        in the textures themselves without allocating on every interval.
        """
        base_color_range = self.cfg.params.get(
            "base_color_range", ([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
        )
        palette_size = max(1, int(self.cfg.params.get("solid_texture_count", 32)))
        lower = tuple(float(value) for value in base_color_range[0])
        upper = tuple(float(value) for value in base_color_range[1])
        tex_key = f"__randomize_visual_material_solid_{lower}_{upper}_{palette_size}"
        cache = env.sim.get_texture_cache()
        if tex_key in cache:
            self._solid_textures = cache[tex_key]
            return

        colors = sample_uniform(
            lower=torch.tensor(lower, dtype=torch.float32),
            upper=torch.tensor(upper, dtype=torch.float32),
            size=(palette_size, 3),
        )
        alpha = torch.ones((palette_size, 1), dtype=torch.float32)
        colors = (torch.cat((colors, alpha), dim=1) * 255).to(torch.uint8)
        dexsim_env = env.sim.get_env()
        self._solid_textures = [
            dexsim_env.create_color_texture(
                color.view(1, 1, 4).repeat(2, 2, 1).numpy(), has_alpha=True
            )
            for color in colors
        ]
        env.sim.set_texture_cache(tex_key, self._solid_textures)

    def _resolve_tier_probs(self) -> None:
        """Resolve p_original/p_library/p_solid with backward-compat derivation."""
        cfg = self.cfg
        p_original = cfg.params.get("p_original", None)
        p_library = cfg.params.get("p_library", None)
        p_solid = cfg.params.get("p_solid", None)
        random_texture_prob = float(cfg.params.get("random_texture_prob", 0.5))

        if p_original is None and p_library is None and p_solid is None:
            p_original, p_library, p_solid = (
                0.0,
                random_texture_prob,
                1.0 - random_texture_prob,
            )
        else:
            p_original = 0.0 if p_original is None else float(p_original)
            p_library = 0.0 if p_library is None else float(p_library)
            p_solid = 0.0 if p_solid is None else float(p_solid)

        if not self._library_textures:
            p_solid += p_library
            p_library = 0.0

        total = p_original + p_library + p_solid
        if total <= 0:
            p_solid = 1.0
            total = 1.0
        if abs(total - 1.0) > 1e-6:
            logger.log_warning(
                f"randomize_visual_material: tier probabilities sum to {total}; normalizing."
            )
        self._p_original = p_original / total
        self._p_library = p_library / total
        self._p_solid = p_solid / total

    def _init_legacy(self, env: EmbodiedEnv) -> None:
        """Legacy init: create a new material and replace the object's material."""
        if self.entity_cfg.uid == "default_plane":
            pass
        else:
            mat: VisualMaterial = env.sim.create_visual_material(
                cfg=VisualMaterialCfg(
                    base_color=[1.0, 1.0, 1.0, 1.0],
                    uid=f"{self.entity_cfg.uid}_random_mat",
                )
            )
            self._legacy_mat = mat
            if isinstance(self.entity, RigidObject):
                self.entity.set_visual_material(mat, shared=self._shared)
            elif isinstance(self.entity, Articulation):
                _, link_names = resolve_matching_names(
                    self.entity_cfg.link_names, self.entity.link_names
                )
                self.entity_cfg.link_names = link_names
                self.entity.set_visual_material(
                    mat, link_names=link_names, shared=self._shared
                )

        self._mat_insts = None
        if self.entity_cfg.uid == "default_plane":
            self._mat_insts = env.sim.get_visual_material(
                "plane_mat"
            ).get_default_instance()
            return
        elif isinstance(self.entity, RigidObject):
            self._mat_insts = self.entity.get_visual_material_inst()
            if self.entity.is_shared_visual_material:
                self._mat_insts = self._mat_insts[:1]
        elif isinstance(self.entity, Articulation):
            self._mat_insts = self.entity.get_visual_material_inst(
                link_names=self.entity_cfg.link_names,
            )
            if self.entity.is_shared_visual_material:
                self._mat_insts = self._mat_insts[:1]

    @staticmethod
    def gen_random_base_color_texture(width: int, height: int) -> torch.Tensor:
        """Generate a random base color texture.

        Args:
            width: The width of the texture.
            height: The height of the texture.

        Returns:
            A torch tensor representing the random base color texture with shape (height, width, 4).
        """
        # Generate random RGB values
        rgb = torch.ones((height, width, 3), dtype=torch.float32)
        rgb *= torch.rand((1, 1, 3), dtype=torch.float32)
        rgba = torch.cat((rgb, torch.ones((height, width, 1))), dim=2)
        rgba = (rgba * 255).to(torch.uint8)
        return rgba

    def _randomize_texture(self, mat_inst: VisualMaterialInst) -> None:
        if self._library_textures:
            # Bind a pre-created Texture instead of uploading the same image on
            # every randomization interval.
            texture_idx = torch.randint(0, len(self._library_textures), (1,)).item()
            mat_inst.set_base_color_texture(
                texture_obj=self._library_textures[texture_idx]
            )

    def _randomize_mat_inst(
        self,
        mat_inst: VisualMaterialInst,
        plan: Dict[str, torch.Tensor],
        random_texture_prob: float,
        idx: int = 0,
    ) -> None:
        # randomize texture or base color based on the probability.
        if random.random() < random_texture_prob and self._library_textures:
            for key, value in plan.items():
                if key == "base_color":
                    mat_inst.set_base_color(value[idx].tolist())
                else:
                    getattr(mat_inst, f"set_{key}")(value[idx].item())

            self._randomize_texture(mat_inst)
        else:
            self._apply_solid_props(mat_inst, plan, idx)

    def _selected_env_ids(
        self, env: EmbodiedEnv, env_ids: torch.Tensor | None
    ) -> list[int]:
        if env_ids is None:
            ids = list(range(env.num_envs))
        else:
            if env_ids.ndim != 1 or env_ids.dtype not in (torch.int32, torch.int64):
                raise ValueError(
                    "Material environment indices must be a 1D integer tensor."
                )
            ids = env_ids.detach().cpu().tolist()
        if len(set(ids)) != len(ids) or any(i < 0 or i >= env.num_envs for i in ids):
            raise ValueError(
                "Material environment indices must be unique and in range."
            )
        if ids and self._shared and len(ids) != env.num_envs:
            raise ValueError("Shared material randomization requires all environments.")
        return ids

    def __call__(
        self,
        env: EmbodiedEnv,
        env_ids: Union[torch.Tensor, None],
        entity_cfg: SceneEntityCfg,
        random_texture_prob: float = 0.5,
        texture_path: str | None = None,
        base_color_range: tuple[list[float], list[float]] | None = None,
        metallic_range: tuple[float, float] | None = None,
        roughness_range: tuple[float, float] | None = None,
        ior_range: tuple[float, float] | None = None,
        fallback_to_new: bool = False,
        p_original: float | None = None,
        p_library: float | None = None,
        p_solid: float | None = None,
        solid_texture_count: int = 32,
        shared: bool | None = None,
    ):
        if self._new_mode:
            return self._call_reuse(
                env,
                env_ids,
                base_color_range,
                metallic_range,
                roughness_range,
                ior_range,
            )
        clean = bool(self._fallback_to_new)
        return self._call_legacy(
            env,
            env_ids,
            random_texture_prob,
            base_color_range,
            metallic_range,
            roughness_range,
            ior_range,
            clean=clean,
        )

    def _call_reuse(
        self, env, env_ids, base_color_range, metallic_range, roughness_range, ior_range
    ) -> None:
        if self.entity is None:
            return
        selected_env_ids = self._selected_env_ids(env, env_ids)
        num_reuse = len(self._reuse_state)  # 1 if shared, else num_envs
        if num_reuse == 0 or not selected_env_ids:
            return
        num_plan = 1 if self._shared else len(selected_env_ids)
        plan = self._sample_plan(
            num_plan, base_color_range, metallic_range, roughness_range, ior_range
        )
        is_articulation = isinstance(self.entity, Articulation)
        tiers = None if is_articulation else self._sample_tiers(num_plan)
        articulation_tiers = (
            self._sample_articulation_tiers([0] if self._shared else selected_env_ids)
            if is_articulation
            else None
        )

        def _apply(
            reuse_i: int, env_idx: int, plan_i: int, update_properties: bool = True
        ) -> None:
            if is_articulation:
                self._apply_tier_articulation(
                    reuse_i,
                    env_idx,
                    articulation_tiers[reuse_i],
                    plan,
                    plan_i,
                    update_properties=update_properties,
                )
            else:
                tier = int(tiers[plan_i].item())
                self._apply_tier_rigid(
                    self._reuse_state[reuse_i],
                    env_idx,
                    tier,
                    plan,
                    plan_i,
                    update_properties=update_properties,
                )

        if self._shared:
            # Sample and mutate the shared instance once; only attachment repeats.
            for i, env_idx in enumerate(selected_env_ids):
                _apply(0, env_idx, 0, update_properties=i == 0)
        else:
            for plan_i, env_idx in enumerate(selected_env_ids):
                _apply(env_idx, env_idx, plan_i)

    def _sample_plan(
        self, num, base_color_range, metallic_range, roughness_range, ior_range
    ):
        plan = {}
        if base_color_range:
            base_color = sample_uniform(
                lower=torch.tensor(base_color_range[0], dtype=torch.float32),
                upper=torch.tensor(base_color_range[1], dtype=torch.float32),
                size=(num, 3),
            )
            alpha = torch.ones((num, 1), dtype=torch.float32)
            plan["base_color"] = torch.cat((base_color, alpha), dim=1)
        if metallic_range:
            plan["metallic"] = sample_uniform(
                lower=torch.tensor(metallic_range[0], dtype=torch.float32),
                upper=torch.tensor(metallic_range[1], dtype=torch.float32),
                size=(num, 1),
            )
        if roughness_range:
            plan["roughness"] = sample_uniform(
                lower=torch.tensor(roughness_range[0], dtype=torch.float32),
                upper=torch.tensor(roughness_range[1], dtype=torch.float32),
                size=(num, 1),
            )
        if ior_range:
            plan["ior"] = sample_uniform(
                lower=torch.tensor(ior_range[0], dtype=torch.float32),
                upper=torch.tensor(ior_range[1], dtype=torch.float32),
                size=(num, 1),
            )
        return plan

    def _sample_tiers(self, num_reuse: int) -> torch.Tensor:
        probs = torch.tensor(
            [self._p_original, self._p_library, self._p_solid], dtype=torch.float32
        )
        return torch.multinomial(probs, num_samples=num_reuse, replacement=True)

    def _sample_articulation_tiers(
        self, env_ids: list[int]
    ) -> dict[int, dict[str, int]]:
        """Sample only selected environments and their articulation links."""
        tier_plans = {}
        for env_idx in env_ids:
            link_map = self._reuse_state[env_idx]
            link_names = list(link_map)
            sampled = self._sample_tiers(len(link_names)).tolist()
            tier_plans[env_idx] = dict(zip(link_names, sampled))
        return tier_plans

    def _apply_inst(self, env_idx, mat_inst, mesh_id, link_name=None) -> None:
        """Swap a MaterialInst onto the render body (link-aware for Articulation)."""
        if link_name is None:
            self.entity.apply_render_material_inst(env_idx, mat_inst, mesh_id)
        else:
            self.entity.apply_render_material_inst(
                env_idx, mat_inst, link_name, mesh_id
            )

    def _apply_tier_rigid(
        self, segments, env_idx, tier, plan, idx, *, update_properties: bool = True
    ) -> None:
        if not segments:
            return
        if tier == 0:  # original
            self._restore_original(segments, env_idx)
            return
        if update_properties:
            if tier == 1 and self._library_textures:  # library
                self._apply_library_props(segments[0].working_inst, plan, idx)
            else:  # solid (or library with empty library)
                self._apply_solid_props(segments[0].working_inst, plan, idx)
        self._attach_working(segments, env_idx)

    def _apply_library_props(self, working_inst, plan, idx) -> None:
        tex_idx = torch.randint(0, len(self._library_textures), (1,)).item()
        working_inst.set_base_color_texture(texture_obj=self._library_textures[tex_idx])
        self._apply_plan_props(working_inst, plan, idx)

    def _apply_solid_props(self, working_inst, plan, idx) -> None:
        texture_idx = torch.randint(0, len(self._solid_textures), (1,)).item()
        working_inst.set_base_color([1.0, 1.0, 1.0, 1.0])
        working_inst.set_metallic(
            plan["metallic"][idx].item() if "metallic" in plan else 0.0
        )
        working_inst.set_roughness(
            plan["roughness"][idx].item() if "roughness" in plan else 0.7
        )
        if "ior" in plan:
            working_inst.set_ior(plan["ior"][idx].item())
        working_inst.set_base_color_texture(
            texture_obj=self._solid_textures[texture_idx]
        )

    def _attach_working(self, segments, env_idx, link_name=None) -> None:
        working_mat = segments[0].working_inst.mat
        for seg in segments:
            self._apply_inst(env_idx, working_mat, seg.mesh_id, link_name)

    def _restore_original(self, segments, env_idx, link_name=None) -> None:
        for seg in segments:
            self._apply_inst(env_idx, seg.original_inst, seg.mesh_id, link_name)

    def _apply_plan_props(self, working_inst, plan, idx) -> None:
        if "base_color" in plan:
            working_inst.set_base_color(plan["base_color"][idx].tolist())
        if "metallic" in plan:
            working_inst.set_metallic(plan["metallic"][idx].item())
        if "roughness" in plan:
            working_inst.set_roughness(plan["roughness"][idx].item())
        if "ior" in plan:
            working_inst.set_ior(plan["ior"][idx].item())

    def _apply_tier_articulation(
        self, reuse_i, env_idx, tiers, plan, plan_i, *, update_properties: bool = True
    ) -> None:
        link_map = self._reuse_state[reuse_i]  # Dict[str, List[ReuseSegmentState]]
        for link_name, segments in link_map.items():
            if not segments:
                continue
            tier = tiers[link_name]
            if tier == 0:  # original
                self._restore_original(segments, env_idx, link_name)
                continue
            if update_properties:
                if tier == 1 and self._library_textures:  # library
                    self._apply_library_props(segments[0].working_inst, plan, plan_i)
                else:  # solid
                    self._apply_solid_props(segments[0].working_inst, plan, plan_i)
            self._attach_working(segments, env_idx, link_name)

    def _call_legacy(
        self,
        env: EmbodiedEnv,
        env_ids: Union[torch.Tensor, None],
        random_texture_prob: float,
        base_color_range,
        metallic_range,
        roughness_range,
        ior_range,
        clean: bool,
    ) -> None:
        if self.entity_cfg.uid != "default_plane" and self.entity is None:
            return

        env_ids = self._selected_env_ids(env, env_ids)
        if not env_ids:
            return
        if self.entity_cfg.uid == "default_plane":
            env_ids = [0]

        randomize_plan = {}
        if base_color_range:
            base_color = sample_uniform(
                lower=torch.tensor(base_color_range[0], dtype=torch.float32),
                upper=torch.tensor(base_color_range[1], dtype=torch.float32),
                size=(1 if self._shared else len(env_ids), 3),
            )
            alpha_channel = torch.ones((base_color.shape[0], 1), dtype=torch.float32)
            base_color = torch.cat((base_color, alpha_channel), dim=1)
            randomize_plan["base_color"] = base_color
        if metallic_range:
            metallic = sample_uniform(
                lower=torch.tensor(metallic_range[0], dtype=torch.float32),
                upper=torch.tensor(metallic_range[1], dtype=torch.float32),
                size=(1 if self._shared else len(env_ids), 1),
            )
            randomize_plan["metallic"] = metallic
        if roughness_range:
            roughness = sample_uniform(
                lower=torch.tensor(roughness_range[0], dtype=torch.float32),
                upper=torch.tensor(roughness_range[1], dtype=torch.float32),
                size=(1 if self._shared else len(env_ids), 1),
            )
            randomize_plan["roughness"] = roughness
        if ior_range:
            ior = sample_uniform(
                lower=torch.tensor(ior_range[0], dtype=torch.float32),
                upper=torch.tensor(ior_range[1], dtype=torch.float32),
                size=(1 if self._shared else len(env_ids), 1),
            )
            randomize_plan["ior"] = ior

        if self.entity_cfg.uid == "default_plane":
            mat_inst = env.sim.get_visual_material("plane_mat").get_default_instance()
            self._randomize_mat_inst(
                mat_inst=mat_inst,
                plan=randomize_plan,
                random_texture_prob=random_texture_prob,
                idx=0,
            )
            if clean:
                env.sim.get_env().clean_materials()
            return

        selected_env_ids = [int(env_idx) for env_idx in env_ids]
        if isinstance(self.entity, RigidObject):
            self.entity.set_visual_material(
                self._legacy_mat, env_ids=selected_env_ids, shared=self._shared
            )
            self._mat_insts = self.entity.get_visual_material_inst(
                env_ids=selected_env_ids
            )
        elif isinstance(self.entity, Articulation):
            self.entity.set_visual_material(
                self._legacy_mat,
                env_ids=selected_env_ids,
                link_names=self.entity_cfg.link_names,
                shared=self._shared,
            )
            self._mat_insts = self.entity.get_visual_material_inst(
                env_ids=selected_env_ids,
                link_names=self.entity_cfg.link_names,
            )

        for i, data in enumerate(
            self._mat_insts[:1] if self._shared else self._mat_insts
        ):
            if isinstance(self.entity, RigidObject):
                mat: VisualMaterialInst = data
            elif isinstance(self.entity, Articulation):
                mat: Dict[str, VisualMaterialInst] = data

            if isinstance(self.entity, RigidObject):
                self._randomize_mat_inst(
                    mat_inst=mat,
                    plan=randomize_plan,
                    random_texture_prob=random_texture_prob,
                    idx=i,
                )
            else:
                for name, mat_inst in mat.items():
                    self._randomize_mat_inst(
                        mat_inst=mat_inst,
                        plan=randomize_plan,
                        random_texture_prob=random_texture_prob,
                        idx=i,
                    )

        if clean:
            env.sim.get_env().clean_materials()


class randomize_indirect_lighting(Functor):
    """Randomize the environment's indirect (IBL) lighting or emissive light.

    This functor operates in one of two mutually exclusive modes:

    * **HDR mode** — ``path`` is provided. A random ``.hdr`` file is chosen from
      the folder on every call and applied via :meth:`set_indirect_lighting`.
    * **Emissive mode** — ``emissive_color_range`` and/or
      ``emissive_intensity_range`` are provided. The emissive light color and
      intensity are sampled uniformly on every call and applied via
      :meth:`set_emission_light`.

    Providing both ``path`` and emissive parameters simultaneously is an error.

    .. attention::
        This functor applies the same lighting to all environments.

    .. tip::
        The ``path`` parameter is resolved via :func:`get_data_path`, so it
        supports absolute paths, data-root-relative paths, and dataset-class
        paths (e.g. ``"EnvMapHDR"``).

        ``emissive_color_range`` is a pair of ``[r, g, b]`` lists representing
        the lower and upper bounds for sampling the emissive color, e.g.
        ``[[0.8, 0.8, 0.8], [1.0, 1.0, 1.0]]``.

        ``emissive_intensity_range`` is a ``[min, max]`` pair for the emissive
        intensity scalar, e.g. ``[80.0, 150.0]``.
    """

    def __init__(self, cfg: FunctorCfg, env: EmbodiedEnv):
        """Initialize the functor.

        Args:
            cfg: The configuration of the functor.

                * **HDR mode**: set ``params["path"]`` to a folder of ``.hdr`` files.
                * **Emissive mode**: set ``params["emissive_color_range"]``
                  (pair of RGB lists) and/or ``params["emissive_intensity_range"]``
                  (pair of floats).

            env: The environment instance.

        Raises:
            ValueError: If both HDR and emissive params are provided, or if
                neither is provided.
        """
        super().__init__(cfg, env)

        has_hdr = cfg.params.get("path", None) is not None
        has_emissive = (
            cfg.params.get("emissive_color_range", None) is not None
            or cfg.params.get("emissive_intensity_range", None) is not None
        )

        if has_hdr and has_emissive:
            raise ValueError(
                "randomize_indirect_lighting: 'path' (HDR mode) and emissive "
                "parameters ('emissive_color_range', 'emissive_intensity_range') "
                "are mutually exclusive. Configure only one mode."
            )
        if not has_hdr and not has_emissive:
            raise ValueError(
                "randomize_indirect_lighting: provide either 'path' for HDR "
                "mode, or 'emissive_color_range'/'emissive_intensity_range' for "
                "emissive mode."
            )

        # HDR mode state
        self._hdr_files: list[Path] = []
        if has_hdr:
            path = get_data_path(cfg.params["path"])
            self._hdr_files = sorted(Path(path).glob("*.hdr"))
            if not self._hdr_files:
                logger.log_warning(
                    f"No .hdr files found in '{path}'. "
                    f"Indirect lighting randomization will be a no-op."
                )

        # Emissive mode state
        self._emissive_color_range: tuple[list[float], list[float]] | None = (
            cfg.params.get("emissive_color_range", None)
        )
        self._emissive_intensity_range: tuple[float, float] | None = cfg.params.get(
            "emissive_intensity_range", None
        )

    def __call__(
        self,
        env: EmbodiedEnv,
        env_ids: Union[torch.Tensor, None],
        path: str | None = None,
    ) -> None:
        """Randomize lighting according to the configured mode.

        In HDR mode a random ``.hdr`` file is selected and applied. In emissive
        mode the emissive color and/or intensity are sampled and applied.

        Args:
            env: The environment instance.
            env_ids: Target environment IDs (unused — lighting is global).
            path: Ignored. Kept for interface compatibility with the event system.
        """
        if self._hdr_files:
            # HDR mode
            selected = random.choice(self._hdr_files)
            env.sim.set_indirect_lighting(str(selected))
            return

        # Emissive mode
        emissive_color: list[float] | None = None
        if self._emissive_color_range is not None:
            color_tensor = sample_uniform(
                lower=torch.tensor(self._emissive_color_range[0]),
                upper=torch.tensor(self._emissive_color_range[1]),
                size=(1, 3),
            )
            emissive_color = color_tensor.squeeze(0).tolist()

        emissive_intensity: float | None = None
        if self._emissive_intensity_range is not None:
            emissive_intensity = float(
                np.random.uniform(
                    self._emissive_intensity_range[0],
                    self._emissive_intensity_range[1],
                )
            )

        env.sim.set_emission_light(color=emissive_color, intensity=emissive_intensity)
