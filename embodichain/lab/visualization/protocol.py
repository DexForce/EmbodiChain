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

from dataclasses import InitVar, dataclass, field
from datetime import datetime, timezone
from typing import Literal, Protocol
import json

import numpy as np

from ._utils import to_numpy_array as _array

__all__ = [
    "SCHEMA_VERSION",
    "CameraImage",
    "CameraImageFrame",
    "CameraSpec",
    "DynamicMeshUpdate",
    "FrameOverlay",
    "GizmoCommand",
    "GizmoSpec",
    "GizmoState",
    "JointControlCommand",
    "JointControlProvider",
    "JointControlSpec",
    "JointControlState",
    "MeshGeometry",
    "MeshMarkerOverlay",
    "PickCommand",
    "PointCloudOverlay",
    "SceneFrame",
    "SceneManifest",
    "SceneNode",
    "SceneOverlays",
    "TargetOverlay",
    "TrajectoryOverlay",
    "estimate_camera_image_frame_bytes",
    "estimate_frame_bytes",
    "estimate_manifest_bytes",
    "pose_to_position_wxyz",
]

SCHEMA_VERSION = 7
Color = tuple[int, int, int]


def _validate_color(color: Color) -> None:
    if len(color) != 3 or any(component < 0 or component > 255 for component in color):
        raise ValueError(
            f"Expected an RGB color with values in [0, 255], received {color}."
        )


def _rotation_matrix_to_wxyz(rotation: np.ndarray) -> np.ndarray:
    """Convert one 3x3 rotation matrix to a normalized wxyz quaternion."""
    trace = float(np.trace(rotation))
    if trace > 0.0:
        scale = np.sqrt(trace + 1.0) * 2.0
        quat = np.array(
            [
                0.25 * scale,
                (rotation[2, 1] - rotation[1, 2]) / scale,
                (rotation[0, 2] - rotation[2, 0]) / scale,
                (rotation[1, 0] - rotation[0, 1]) / scale,
            ],
            dtype=np.float32,
        )
    else:
        diagonal = np.diag(rotation)
        index = int(np.argmax(diagonal))
        if index == 0:
            scale = (
                np.sqrt(1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2]) * 2.0
            )
            quat = np.array(
                [
                    (rotation[2, 1] - rotation[1, 2]) / scale,
                    0.25 * scale,
                    (rotation[0, 1] + rotation[1, 0]) / scale,
                    (rotation[0, 2] + rotation[2, 0]) / scale,
                ],
                dtype=np.float32,
            )
        elif index == 1:
            scale = (
                np.sqrt(1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2]) * 2.0
            )
            quat = np.array(
                [
                    (rotation[0, 2] - rotation[2, 0]) / scale,
                    (rotation[0, 1] + rotation[1, 0]) / scale,
                    0.25 * scale,
                    (rotation[1, 2] + rotation[2, 1]) / scale,
                ],
                dtype=np.float32,
            )
        else:
            scale = (
                np.sqrt(1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1]) * 2.0
            )
            quat = np.array(
                [
                    (rotation[1, 0] - rotation[0, 1]) / scale,
                    (rotation[0, 2] + rotation[2, 0]) / scale,
                    (rotation[1, 2] + rotation[2, 1]) / scale,
                    0.25 * scale,
                ],
                dtype=np.float32,
            )
    norm = np.linalg.norm(quat)
    if norm <= np.finfo(np.float32).eps:
        raise ValueError("Pose contains a degenerate rotation.")
    return quat / norm


def pose_to_position_wxyz(pose: object) -> tuple[np.ndarray, np.ndarray]:
    """Split pose arrays into positions and normalized wxyz quaternions.

    The accepted layouts are ``(..., 7)`` in EmbodiChain's
    ``(x, y, z, qx, qy, qz, qw)`` convention or homogeneous ``(..., 4, 4)``
    matrices. Viser uses ``wxyz``, so this is the single conversion boundary
    used by scene exporters.

    Args:
        pose: Pose or batch of poses.

    Returns:
        A pair of float32 arrays containing positions and wxyz quaternions.

    Raises:
        ValueError: If the shape is unsupported or a quaternion is degenerate.
    """
    array = _array(pose, np.float32)
    if array.ndim >= 1 and array.shape[-1] == 7:
        position = array[..., :3].copy()
        xyzw = array[..., 3:7].copy()
        norms = np.linalg.norm(xyzw, axis=-1, keepdims=True)
        if np.any(norms <= np.finfo(np.float32).eps):
            raise ValueError("Pose contains a degenerate quaternion.")
        xyzw = xyzw / norms
        return position, np.roll(xyzw, 1, axis=-1)

    if array.ndim >= 2 and array.shape[-2:] == (4, 4):
        position = array[..., :3, 3].copy()
        flat_rotations = array[..., :3, :3].reshape((-1, 3, 3))
        wxyz = np.stack(
            [_rotation_matrix_to_wxyz(rotation) for rotation in flat_rotations], axis=0
        ).reshape(array.shape[:-2] + (4,))
        return position, wxyz

    raise ValueError(
        f"Expected pose shape (..., 7) or (..., 4, 4), received {array.shape}."
    )


def _normalize_position_wxyz(
    position: object, quaternion: object
) -> tuple[np.ndarray, np.ndarray]:
    """Validate one protocol-native position and Viser ``wxyz`` quaternion."""
    position_array = _array(position, np.float32).copy()
    quaternion_array = _array(quaternion, np.float32).copy()
    if position_array.shape != (3,):
        raise ValueError(f"position must have shape (3,), got {position_array.shape}.")
    if quaternion_array.shape != (4,):
        raise ValueError(f"wxyz must have shape (4,), got {quaternion_array.shape}.")
    norm = np.linalg.norm(quaternion_array)
    if norm <= np.finfo(np.float32).eps:
        raise ValueError("Pose contains a degenerate quaternion.")
    return position_array, quaternion_array / norm


@dataclass(frozen=True)
class MeshGeometry:
    """Backend-neutral triangle mesh stored in local coordinates."""

    geometry_id: str
    vertices: np.ndarray
    faces: np.ndarray
    color: Color = (90, 200, 255)

    def __post_init__(self) -> None:
        vertices = _array(self.vertices, np.float32)
        faces = _array(self.faces, np.uint32)
        if vertices.ndim != 2 or vertices.shape[1] != 3:
            raise ValueError(
                f"vertices must have shape (N, 3), received {vertices.shape}."
            )
        if faces.ndim != 2 or faces.shape[1] != 3:
            raise ValueError(f"faces must have shape (N, 3), received {faces.shape}.")
        _validate_color(self.color)
        object.__setattr__(self, "vertices", vertices)
        object.__setattr__(self, "faces", faces)


@dataclass(frozen=True)
class CameraSpec:
    """Static pinhole-camera parameters for one environment instance."""

    camera_id: str
    sensor_uid: str
    env_id: int
    path: str
    fov_y: float
    aspect: float
    near: float
    far: float
    role: Literal["sensor", "record"] = "sensor"

    def __post_init__(self) -> None:
        if self.env_id < 0:
            raise ValueError("Camera env_id must be non-negative.")
        if not 0.0 < self.fov_y < np.pi:
            raise ValueError("Camera vertical field of view must be in (0, pi).")
        if self.aspect <= 0.0:
            raise ValueError("Camera aspect ratio must be greater than zero.")
        if self.near <= 0.0 or self.far <= self.near:
            raise ValueError("Camera clipping planes must satisfy 0 < near < far.")
        if self.role not in {"sensor", "record"}:
            raise ValueError("Camera role must be either 'sensor' or 'record'.")


@dataclass(frozen=True)
class CameraImage:
    """One detached RGB image associated with a manifest camera."""

    camera_id: str
    image: np.ndarray

    def __post_init__(self) -> None:
        image = _array(self.image, np.uint8)
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(
                f"Camera RGB image must have shape (H, W, 3), received {image.shape}."
            )
        object.__setattr__(self, "image", image)


@dataclass(frozen=True)
class CameraImageFrame:
    """Low-frequency RGB images captured at one simulation timestamp."""

    run_id: str
    scene_revision: int
    sequence: int
    sim_step: int
    sim_time: float
    images: tuple[CameraImage, ...]
    wall_time: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        camera_ids = [image.camera_id for image in self.images]
        if len(camera_ids) != len(set(camera_ids)):
            raise ValueError("CameraImageFrame contains duplicate camera IDs.")


@dataclass(frozen=True)
class DynamicMeshUpdate:
    """Detached vertex positions for one deformable scene node."""

    node_id: str
    vertices: np.ndarray

    def __post_init__(self) -> None:
        vertices = _array(self.vertices, np.float32)
        if vertices.ndim != 2 or vertices.shape[1] != 3:
            raise ValueError(
                "Dynamic mesh vertices must have shape (N, 3), "
                f"received {vertices.shape}."
            )
        object.__setattr__(self, "vertices", vertices)


@dataclass(frozen=True)
class GizmoSpec:
    """Static description of one simulation Gizmo exposed by a backend."""

    gizmo_id: str
    target_uid: str
    target_type: str
    control_part: str | None
    env_id: int
    path: str
    scale: float = 0.2
    line_width: float = 2.5
    visible: bool = True

    def __post_init__(self) -> None:
        if not self.gizmo_id:
            raise ValueError("Gizmo ID must not be empty.")
        if not self.target_uid:
            raise ValueError("Gizmo target UID must not be empty.")
        if self.target_type not in {"rigid_object", "robot", "camera"}:
            raise ValueError(
                "Gizmo target_type must be 'rigid_object', 'robot', or 'camera'."
            )
        if self.env_id < 0:
            raise ValueError("Gizmo env_id must be non-negative.")
        if not self.path.startswith("/"):
            raise ValueError("Gizmo path must be an absolute scene path.")
        if self.scale <= 0.0:
            raise ValueError("Gizmo scale must be greater than zero.")
        if self.line_width <= 0.0:
            raise ValueError("Gizmo line_width must be greater than zero.")


@dataclass(frozen=True)
class GizmoState:
    """Authoritative world pose and visibility of one simulation Gizmo."""

    gizmo_id: str
    position: np.ndarray
    wxyz: np.ndarray
    visible: bool = True

    def __post_init__(self) -> None:
        position, wxyz = _normalize_position_wxyz(self.position, self.wxyz)
        object.__setattr__(self, "position", position)
        object.__setattr__(self, "wxyz", wxyz)


@dataclass(frozen=True)
class GizmoCommand:
    """Immutable browser drag command consumed on the simulation thread."""

    run_id: str
    scene_revision: int
    sequence: int
    gizmo_id: str
    phase: Literal["start", "update", "end"]
    client_id: str
    position: np.ndarray
    wxyz: np.ndarray
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not self.run_id:
            raise ValueError("Gizmo command run_id must not be empty.")
        if self.scene_revision < 0:
            raise ValueError("Gizmo command scene_revision must be non-negative.")
        if self.sequence < 0:
            raise ValueError("Gizmo command sequence must be non-negative.")
        if not self.gizmo_id:
            raise ValueError("Gizmo command gizmo_id must not be empty.")
        if self.phase not in {"start", "update", "end"}:
            raise ValueError("Gizmo command phase must be 'start', 'update', or 'end'.")
        if not self.client_id:
            raise ValueError("Gizmo command client_id must not be empty.")
        position, wxyz = _normalize_position_wxyz(self.position, self.wxyz)
        object.__setattr__(self, "position", position)
        object.__setattr__(self, "wxyz", wxyz)


@dataclass(frozen=True)
class PickCommand:
    """Immutable browser click-pick command consumed on the simulation thread.

    A non-empty ``node_id`` requests a Gizmo on the clicked scene node; a
    ``None`` ``node_id`` (clicking empty space) clears the picker-owned Gizmo.
    """

    run_id: str
    scene_revision: int
    client_id: str
    node_id: str | None
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not self.run_id:
            raise ValueError("Pick command run_id must not be empty.")
        if self.scene_revision < 0:
            raise ValueError("Pick command scene_revision must be non-negative.")
        if not self.client_id:
            raise ValueError("Pick command client_id must not be empty.")
        if self.node_id is not None and not self.node_id:
            raise ValueError("Pick command node_id must be None or non-empty.")


@dataclass(frozen=True)
class JointControlSpec:
    """Static description of one scalar articulation joint control.

    Values use simulation units: radians for rotational joints and meters for
    prismatic joints. Controls with two finite limits can be rendered as a
    slider; controls with one or both limits missing use a numeric input.
    """

    control_id: str
    articulation_uid: str
    env_id: int
    joint_id: int
    joint_name: str
    joint_type: Literal["revolute", "continuous", "prismatic"]
    lower: float | None
    upper: float | None
    step: float
    initial_value: float

    def __post_init__(self) -> None:
        if not self.control_id:
            raise ValueError("Joint control ID must not be empty.")
        if not self.articulation_uid:
            raise ValueError("Joint control articulation_uid must not be empty.")
        if self.env_id < 0:
            raise ValueError("Joint control env_id must be non-negative.")
        if self.joint_id < 0:
            raise ValueError("Joint control joint_id must be non-negative.")
        if not self.joint_name:
            raise ValueError("Joint control joint_name must not be empty.")
        if self.joint_type not in {"revolute", "continuous", "prismatic"}:
            raise ValueError(
                "Joint control joint_type must be 'revolute', 'continuous', "
                "or 'prismatic'."
            )
        if self.lower is not None and not np.isfinite(self.lower):
            raise ValueError("Joint control lower limit must be finite when set.")
        if self.upper is not None and not np.isfinite(self.upper):
            raise ValueError("Joint control upper limit must be finite when set.")
        if self.lower is not None and self.initial_value < self.lower:
            raise ValueError("Joint control initial value is below its lower limit.")
        if self.upper is not None and self.initial_value > self.upper:
            raise ValueError("Joint control initial value is above its upper limit.")
        if self.lower is not None and self.upper is not None:
            if self.lower >= self.upper:
                raise ValueError("Joint control lower limit must be less than upper.")
        if not np.isfinite(self.step) or self.step <= 0.0:
            raise ValueError("Joint control step must be finite and greater than zero.")
        if not np.isfinite(self.initial_value):
            raise ValueError("Joint control initial value must be finite.")


@dataclass(frozen=True)
class JointControlState:
    """Authoritative value and command acknowledgement for one joint control."""

    control_id: str
    value: float
    applied_sequence: int = 0

    def __post_init__(self) -> None:
        if not self.control_id:
            raise ValueError("Joint control state ID must not be empty.")
        if not np.isfinite(self.value):
            raise ValueError("Joint control state value must be finite.")
        if self.applied_sequence < 0:
            raise ValueError(
                "Joint control state applied_sequence must be non-negative."
            )


@dataclass(frozen=True)
class JointControlCommand:
    """Immutable browser joint command consumed on the simulation thread."""

    run_id: str
    scene_revision: int
    sequence: int
    client_id: str
    control_id: str
    value: float
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not self.run_id:
            raise ValueError("Joint control command run_id must not be empty.")
        if self.scene_revision < 0:
            raise ValueError(
                "Joint control command scene_revision must be non-negative."
            )
        if self.sequence < 0:
            raise ValueError("Joint control command sequence must be non-negative.")
        if not self.client_id:
            raise ValueError("Joint control command client_id must not be empty.")
        if not self.control_id:
            raise ValueError("Joint control command control_id must not be empty.")
        if not np.isfinite(self.value):
            raise ValueError("Joint control command value must be finite.")


class JointControlProvider(Protocol):
    """Simulation-thread source of optional articulation joint controls."""

    def joint_control_specs(self) -> tuple[JointControlSpec, ...]:
        """Return the static controls to include in the next manifest."""
        ...

    def joint_control_states(self) -> tuple[JointControlState, ...]:
        """Return current values ordered independently of backend state."""
        ...


@dataclass(frozen=True)
class SceneNode:
    """One mesh-bearing logical node in a scene manifest."""

    node_id: str
    path: str
    parent_id: str | None
    env_id: int
    kind: str
    geometry_id: str
    dynamic_geometry: bool = False
    visible: bool = True


@dataclass(frozen=True)
class SceneManifest:
    """Static scene topology and geometry for one scene revision."""

    run_id: str
    scene_revision: int
    nodes: tuple[SceneNode, ...]
    geometries: tuple[MeshGeometry, ...]
    cameras: tuple[CameraSpec, ...] = field(default_factory=tuple)
    gizmos: tuple[GizmoSpec, ...] = field(default_factory=tuple)
    joint_controls: tuple[JointControlSpec, ...] = field(default_factory=tuple)
    schema_version: int = SCHEMA_VERSION
    up_direction: str = "+z"
    length_unit: str = "meter"

    def __post_init__(self) -> None:
        if self.scene_revision < 0:
            raise ValueError("scene_revision must be non-negative.")
        geometry_ids = {geometry.geometry_id for geometry in self.geometries}
        if len(geometry_ids) != len(self.geometries):
            raise ValueError("SceneManifest contains duplicate geometry IDs.")
        node_ids = {node.node_id for node in self.nodes}
        if len(node_ids) != len(self.nodes):
            raise ValueError("SceneManifest contains duplicate node IDs.")
        camera_ids = {camera.camera_id for camera in self.cameras}
        if len(camera_ids) != len(self.cameras):
            raise ValueError("SceneManifest contains duplicate camera IDs.")
        gizmo_ids = {gizmo.gizmo_id for gizmo in self.gizmos}
        if len(gizmo_ids) != len(self.gizmos):
            raise ValueError("SceneManifest contains duplicate Gizmo IDs.")
        joint_control_ids = {control.control_id for control in self.joint_controls}
        if len(joint_control_ids) != len(self.joint_controls):
            raise ValueError("SceneManifest contains duplicate joint control IDs.")
        missing = {node.geometry_id for node in self.nodes} - geometry_ids
        if missing:
            raise ValueError(
                f"Scene nodes reference missing geometry IDs: {sorted(missing)}."
            )


@dataclass(frozen=True)
class FrameOverlay:
    """Coordinate frame overlay."""

    overlay_id: str
    position: np.ndarray
    wxyz: np.ndarray
    axes_length: float = 0.15
    axes_radius: float = 0.006
    visible: bool = True

    def __post_init__(self) -> None:
        position, wxyz = _normalize_position_wxyz(self.position, self.wxyz)
        object.__setattr__(self, "position", position)
        object.__setattr__(self, "wxyz", wxyz)


@dataclass(frozen=True)
class TargetOverlay:
    """Target pose overlay rendered as a coordinate frame."""

    overlay_id: str
    position: np.ndarray
    wxyz: np.ndarray
    axes_length: float = 0.2
    visible: bool = True

    def __post_init__(self) -> None:
        position, wxyz = _normalize_position_wxyz(self.position, self.wxyz)
        object.__setattr__(self, "position", position)
        object.__setattr__(self, "wxyz", wxyz)


@dataclass(frozen=True)
class TrajectoryOverlay:
    """Polyline trajectory overlay."""

    overlay_id: str
    points: np.ndarray
    color: Color = (255, 170, 30)
    line_width: float = 3.0
    visible: bool = True

    def __post_init__(self) -> None:
        points = _array(self.points, np.float32)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(
                f"Trajectory points must have shape (N, 3), received {points.shape}."
            )
        _validate_color(self.color)
        object.__setattr__(self, "points", points)


@dataclass(frozen=True)
class PointCloudOverlay:
    """Point cloud with RGB colors and optional environment visibility scope."""

    overlay_id: str
    points: np.ndarray
    colors: np.ndarray | Color = (90, 200, 255)
    point_size: float = 0.01
    visible: bool = True
    env_id: int | None = None

    def __post_init__(self) -> None:
        points = _array(self.points, np.float32)
        colors = _array(self.colors, np.uint8)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(
                f"Point cloud points must have shape (N, 3), received {points.shape}."
            )
        if colors.shape not in {(3,), points.shape}:
            raise ValueError(
                "Point cloud colors must have shape (3,) or match the points shape; "
                f"received {colors.shape}."
            )
        if self.env_id is not None and (
            isinstance(self.env_id, (bool, np.bool_))
            or not isinstance(self.env_id, (int, np.integer))
            or self.env_id < 0
        ):
            raise ValueError(
                "Point cloud env_id must be a non-negative integer or None."
            )
        object.__setattr__(self, "points", points)
        object.__setattr__(self, "colors", colors)


@dataclass(frozen=True)
class _MeshMarkerGeometry:
    """Validated, detached, immutable geometry shared by marker instances."""

    vertices: np.ndarray
    faces: np.ndarray
    uv_coords: np.ndarray | None
    texture: np.ndarray | None
    texture_wrap: tuple[str, str] = ("repeat", "repeat")
    normals: np.ndarray | None = None
    material: object | None = None
    material_uv_coords: np.ndarray | None = None

    def __post_init__(self) -> None:
        vertices = _array(self.vertices, np.float32)
        if self.normals is not None:
            normals = _array(self.normals, np.float32)
            if normals.shape != vertices.shape or not np.isfinite(normals).all():
                raise ValueError("Mesh normals must be finite and match vertices.")
            normals.setflags(write=False)
            object.__setattr__(self, "normals", normals)
        if self.material_uv_coords is not None:
            material_uv = _array(self.material_uv_coords, np.float32)
            if (
                material_uv.shape != (len(vertices), 2)
                or not np.isfinite(material_uv).all()
            ):
                raise ValueError("Material UV coordinates must be finite Vx2.")
            material_uv.setflags(write=False)
            object.__setattr__(self, "material_uv_coords", material_uv)
        if self.material is not None:
            material = (
                json.loads(self.material)
                if isinstance(self.material, str)
                else self.material
            )
            if not isinstance(material, dict):
                raise ValueError("Mesh material must contain descriptor parameters.")
            object.__setattr__(
                self, "material", json.dumps(material, sort_keys=True, allow_nan=False)
            )
        face_values = _array(self.faces, np.float64)
        if vertices.ndim != 2 or vertices.shape[1] != 3:
            raise ValueError(
                f"vertices must have shape (V, 3), received {vertices.shape}."
            )
        if face_values.size == 0:
            raise ValueError("Mesh marker geometry must contain at least one triangle.")
        if face_values.ndim != 2 or face_values.shape[1] != 3:
            raise ValueError(
                f"faces must have shape (F, 3), received {face_values.shape}."
            )
        if not np.all(np.isfinite(vertices)):
            raise ValueError("Mesh marker vertices must be finite.")
        if (
            not np.all(np.isfinite(face_values))
            or np.any(face_values < 0.0)
            or np.any(face_values > np.iinfo(np.uint32).max)
            or np.any(face_values != np.floor(face_values))
        ):
            raise ValueError(
                "Mesh marker faces must contain finite non-negative integers "
                "representable as uint32."
            )
        faces = np.ascontiguousarray(face_values, dtype=np.uint32)
        if faces.size and (vertices.shape[0] == 0 or np.max(faces) >= len(vertices)):
            raise ValueError("Mesh marker faces contain out-of-bounds vertex indices.")
        uv = None if self.uv_coords is None else _array(self.uv_coords, np.float32)
        texture = None if self.texture is None else _array(self.texture, None)
        if len(self.texture_wrap) != 2 or any(
            value not in {"repeat", "clamp", "mirror"} for value in self.texture_wrap
        ):
            raise ValueError(
                "texture_wrap must contain two repeat, clamp, or mirror modes."
            )
        object.__setattr__(self, "texture_wrap", tuple(self.texture_wrap))
        if uv is not None and (
            uv.shape != (len(vertices), 2) or not np.isfinite(uv).all()
        ):
            raise ValueError("uv_coords must be finite with shape (V, 2).")
        if texture is not None:
            if (
                uv is None
                or texture.dtype != np.uint8
                or texture.ndim != 3
                or texture.shape[2] not in (3, 4)
                or min(texture.shape[:2]) == 0
            ):
                raise ValueError(
                    "texture requires UVs and a nonempty uint8 RGB/RGBA image."
                )
        for name, value in (
            ("vertices", vertices),
            ("faces", faces),
            ("uv_coords", uv),
            ("texture", texture),
        ):
            if value is not None:
                value.setflags(write=False)
            object.__setattr__(self, name, value)


@dataclass(frozen=True)
class MeshMarkerOverlay:
    """Triangle mesh marker with detached poses and shared immutable geometry.

    Color RGB and texture RGB use sRGB; alpha is linear coverage.
    """

    overlay_id: str
    vertices: np.ndarray
    faces: np.ndarray
    position: np.ndarray
    wxyz: np.ndarray
    scale: np.ndarray = field(default_factory=lambda: np.ones((3,), dtype=np.float32))
    color: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 1.0)
    visible: bool = True
    env_id: int | None = None
    uv_coords: np.ndarray | None = None
    texture: np.ndarray | None = None
    texture_wrap: tuple[str, str] = ("repeat", "repeat")
    unlit: bool = True
    scene_lighting: bool = False
    normals: np.ndarray | None = None
    material: object | None = None
    material_uv_coords: np.ndarray | None = None

    _shared_geometry: InitVar[_MeshMarkerGeometry | None] = field(
        default=None, kw_only=True
    )

    def __post_init__(self, _shared_geometry: _MeshMarkerGeometry | None) -> None:
        if not isinstance(self.overlay_id, str) or not self.overlay_id:
            raise ValueError("Mesh marker overlay_id must be a non-empty string.")
        if not isinstance(self.unlit, bool):
            raise ValueError("Mesh marker unlit must be a boolean.")
        if not isinstance(self.scene_lighting, bool):
            raise ValueError("Mesh marker scene_lighting must be a boolean.")
        geometry = _shared_geometry or _MeshMarkerGeometry(
            self.vertices,
            self.faces,
            self.uv_coords,
            self.texture,
            self.texture_wrap,
            self.normals,
            self.material,
            self.material_uv_coords,
        )
        position, wxyz = _normalize_position_wxyz(self.position, self.wxyz)
        scale = _array(self.scale, np.float32)
        color = tuple(float(component) for component in self.color)
        if not np.all(np.isfinite(position)) or not np.all(np.isfinite(wxyz)):
            raise ValueError("Mesh marker pose arrays must be finite.")
        if scale.shape != (3,):
            raise ValueError(f"scale must have shape (3,), got {scale.shape}.")
        if not np.all(np.isfinite(scale)) or np.any(scale <= 0.0):
            raise ValueError("Mesh marker scale values must be finite and positive.")
        if len(color) != 4 or not all(
            np.isfinite(component) and 0.0 <= component <= 1.0 for component in color
        ):
            raise ValueError(
                "Mesh marker color must be an RGBA tuple with values in [0, 1]."
            )
        if self.env_id is not None and (
            isinstance(self.env_id, (bool, np.bool_))
            or not isinstance(self.env_id, (int, np.integer))
            or self.env_id < 0
        ):
            raise ValueError(
                "Mesh marker env_id must be a non-negative integer or None."
            )
        object.__setattr__(self, "_geometry", geometry)
        for name in (
            "vertices",
            "faces",
            "uv_coords",
            "texture",
            "texture_wrap",
            "normals",
            "material",
            "material_uv_coords",
        ):
            object.__setattr__(self, name, getattr(geometry, name))
        object.__setattr__(self, "position", position)
        object.__setattr__(self, "wxyz", wxyz)
        object.__setattr__(self, "scale", scale)
        object.__setattr__(self, "color", color)


@dataclass(frozen=True)
class SceneOverlays:
    """All optional overlays attached to a dynamic frame."""

    frames: tuple[FrameOverlay, ...] = field(default_factory=tuple)
    trajectories: tuple[TrajectoryOverlay, ...] = field(default_factory=tuple)
    targets: tuple[TargetOverlay, ...] = field(default_factory=tuple)
    point_clouds: tuple[PointCloudOverlay, ...] = field(default_factory=tuple)
    meshes: tuple[MeshMarkerOverlay, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        mesh_ids = [mesh.overlay_id for mesh in self.meshes]
        if len(mesh_ids) != len(set(mesh_ids)):
            raise ValueError("SceneOverlays contains duplicate mesh overlay IDs.")


@dataclass(frozen=True)
class SceneFrame:
    """Dynamic poses and overlays for one simulation sample."""

    run_id: str
    scene_revision: int
    sequence: int
    sim_step: int
    sim_time: float
    node_ids: tuple[str, ...]
    positions: np.ndarray
    wxyz: np.ndarray
    visible: np.ndarray
    camera_ids: tuple[str, ...] = field(default_factory=tuple)
    camera_positions: np.ndarray = field(
        default_factory=lambda: np.empty((0, 3), dtype=np.float32)
    )
    camera_wxyz: np.ndarray = field(
        default_factory=lambda: np.empty((0, 4), dtype=np.float32)
    )
    dynamic_meshes: tuple[DynamicMeshUpdate, ...] = field(default_factory=tuple)
    gizmos: tuple[GizmoState, ...] = field(default_factory=tuple)
    joint_controls: tuple[JointControlState, ...] = field(default_factory=tuple)
    overlays: SceneOverlays = field(default_factory=SceneOverlays)
    wall_time: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        positions = _array(self.positions, np.float32)
        wxyz = _array(self.wxyz, np.float32)
        visible = _array(self.visible, np.bool_)
        camera_positions = _array(self.camera_positions, np.float32)
        camera_wxyz = _array(self.camera_wxyz, np.float32)
        dynamic_node_ids = [mesh.node_id for mesh in self.dynamic_meshes]
        if len(dynamic_node_ids) != len(set(dynamic_node_ids)):
            raise ValueError("SceneFrame contains duplicate dynamic mesh node IDs.")
        gizmo_ids = [gizmo.gizmo_id for gizmo in self.gizmos]
        if len(gizmo_ids) != len(set(gizmo_ids)):
            raise ValueError("SceneFrame contains duplicate Gizmo IDs.")
        joint_control_ids = [control.control_id for control in self.joint_controls]
        if len(joint_control_ids) != len(set(joint_control_ids)):
            raise ValueError("SceneFrame contains duplicate joint control IDs.")
        node_count = len(self.node_ids)
        if positions.shape != (node_count, 3):
            raise ValueError(
                f"positions must have shape ({node_count}, 3), received {positions.shape}."
            )
        if wxyz.shape != (node_count, 4):
            raise ValueError(
                f"wxyz must have shape ({node_count}, 4), received {wxyz.shape}."
            )
        if visible.shape != (node_count,):
            raise ValueError(
                f"visible must have shape ({node_count},), received {visible.shape}."
            )
        norms = np.linalg.norm(wxyz, axis=1, keepdims=True)
        if np.any(norms <= np.finfo(np.float32).eps):
            raise ValueError("Frame contains a degenerate quaternion.")
        camera_count = len(self.camera_ids)
        if camera_positions.shape != (camera_count, 3):
            raise ValueError(
                "camera_positions must have shape "
                f"({camera_count}, 3), received {camera_positions.shape}."
            )
        if camera_wxyz.shape != (camera_count, 4):
            raise ValueError(
                "camera_wxyz must have shape "
                f"({camera_count}, 4), received {camera_wxyz.shape}."
            )
        camera_norms = np.linalg.norm(camera_wxyz, axis=1, keepdims=True)
        if np.any(camera_norms <= np.finfo(np.float32).eps):
            raise ValueError("Frame contains a degenerate camera quaternion.")
        object.__setattr__(self, "positions", positions)
        object.__setattr__(self, "wxyz", wxyz / norms)
        object.__setattr__(self, "visible", visible)
        object.__setattr__(self, "camera_positions", camera_positions)
        object.__setattr__(self, "camera_wxyz", camera_wxyz / camera_norms)


def estimate_manifest_bytes(manifest: SceneManifest) -> int:
    """Estimate binary geometry bytes retained by a manifest."""
    return sum(
        geometry.vertices.nbytes + geometry.faces.nbytes
        for geometry in manifest.geometries
    )


def estimate_camera_image_frame_bytes(frame: CameraImageFrame) -> int:
    """Estimate NumPy image bytes retained by a camera image frame."""
    return sum(image.image.nbytes for image in frame.images)


def estimate_frame_bytes(frame: SceneFrame) -> int:
    """Estimate NumPy payload bytes, counting shared marker geometry once."""
    total = (
        frame.positions.nbytes
        + frame.wxyz.nbytes
        + frame.visible.nbytes
        + frame.camera_positions.nbytes
        + frame.camera_wxyz.nbytes
    )
    total += sum(mesh.vertices.nbytes for mesh in frame.dynamic_meshes)
    for overlay in frame.overlays.trajectories:
        total += overlay.points.nbytes
    for overlay in frame.overlays.point_clouds:
        total += overlay.points.nbytes + overlay.colors.nbytes
    geometry_arrays = set()
    for overlay in frame.overlays.meshes:
        total += overlay.position.nbytes + overlay.wxyz.nbytes + overlay.scale.nbytes
        for array in (
            overlay.vertices,
            overlay.faces,
            overlay.uv_coords,
            overlay.texture,
            overlay.normals,
            overlay.material_uv_coords,
        ):
            if array is not None and id(array) not in geometry_arrays:
                total += array.nbytes
                geometry_arrays.add(id(array))
    for overlay in (*frame.overlays.frames, *frame.overlays.targets):
        total += overlay.position.nbytes + overlay.wxyz.nbytes
    for gizmo in frame.gizmos:
        total += gizmo.position.nbytes + gizmo.wxyz.nbytes
    return total
