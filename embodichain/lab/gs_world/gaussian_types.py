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

"""Values exchanged by Gaussian renderers and their callers."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, ClassVar

from .protocols import PinholeViews, StateFrame

if TYPE_CHECKING:
    import torch

__all__ = [
    "GaussianTarget",
    "GaussianVisual",
    "GaussianRenderLayout",
    "GaussianPointValues",
    "GaussianInstanceValues",
    "GaussianRenderCapabilities",
    "GaussianRenderState",
    "GaussianRigidBinding",
    "GaussianViews",
    "GaussianImages",
    "GaussianChannelInfo",
]


@dataclass(frozen=True, slots=True)
class GaussianTarget:
    """One logical root in a SimulationManager environment."""

    object_uid: str
    env_id: int = 0

    def __post_init__(self) -> None:
        if (
            not isinstance(self.object_uid, str)
            or not self.object_uid
            or type(self.env_id) is not int
            or self.env_id < 0
        ):
            raise ValueError(
                "Expected a nonempty UID and nonnegative environment index"
            )


@dataclass(frozen=True, slots=True, eq=False)
class GaussianVisual:
    """Renderer-local key for a configured element or USD prim in source row order."""

    target: GaussianTarget
    element_id: str
    point_count: int
    sh_degree: int


@dataclass(frozen=True, slots=True)
class GaussianRenderLayout:
    """Root row order, visual keys and the fields supported by this binding."""

    roots: tuple[GaussianTarget, ...]
    visuals: tuple[GaussianVisual, ...]
    differentiable_fields: tuple[str, ...]
    channels: tuple[str, ...]

    def visual(self, target: GaussianTarget, element_id: str) -> GaussianVisual:
        """Find one visual by logical target and configured ID or USD prim path."""
        matches = [
            v for v in self.visuals if v.target == target and v.element_id == element_id
        ]
        if len(matches) != 1:
            raise KeyError((target, element_id))
        return matches[0]


@dataclass(frozen=True, slots=True, eq=False)
class GaussianPointValues:
    """Per-visual SH [N,B,3] and activated opacity [N]. None retains the published value."""

    sh: torch.Tensor | None = None
    opacities: torch.Tensor | None = None


@dataclass(frozen=True, slots=True, eq=False)
class GaussianInstanceValues:
    """Per-visual rigid offset and gain multipliers for this evaluation.

    Supply a rigid [4,4] visual_to_object with explicit root poses. Gains
    multiply the base appearance after SH evaluation and before alpha tests.
    color_gain has shape [3], opacity_gain is a scalar tensor.
    """

    visual_to_object: torch.Tensor | None = None
    color_gain: torch.Tensor | None = None
    opacity_gain: torch.Tensor | None = None


@dataclass(frozen=True, slots=True)
class GaussianRenderCapabilities:
    """Backend support for this binding, expressed in GS-World field names."""

    differentiable_fields: tuple[str, ...]
    outputs: tuple[str, ...]
    state_mode: str
    gradient_order: int
    device_type: str
    supported_dtypes: tuple[str, ...]
    supports_mesh_occlusion: bool
    supports_geometry_gradients: bool


@dataclass(frozen=True, slots=True, eq=False)
class GaussianRenderState:
    """Per-call rigid root matrices [M,4,4] and optional point attributes.

    Keep the supplied tensors unchanged while retained for backward. Shared
    tensors accumulate gradients from all participating rows and visuals.
    object_scale [M] is a positive uniform multiplier about each explicit
    root origin. The scale affects the distances of all visual offsets.
    """

    object_to_world: torch.Tensor | None = None
    visuals: Mapping[GaussianVisual, GaussianPointValues] = field(default_factory=dict)

    object_scale: torch.Tensor | None = None
    instances: Mapping[GaussianVisual, GaussianInstanceValues] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "instances", MappingProxyType(dict(self.instances)))
        object.__setattr__(self, "visuals", MappingProxyType(dict(self.visuals)))


class GaussianRigidBinding:
    """Drive Gaussian renderer roots from named rigid bodies.

    Bind the renderer's pose override targets to bodies in their respective
    environments. Visible Gaussian assets outside this layout can participate
    in the same capture through the backend's scene state.

    Args:
        layout: The renderer layout that controls the output row order.
        body_uids: One body UID for each logical Gaussian root.
        root_to_body: Optional fixed [4, 4] mounts mapping root coordinates
            into body coordinates. Omitted mounts are identities.
    """

    def __init__(
        self,
        layout: GaussianRenderLayout,
        body_uids: Mapping[GaussianTarget, str],
        *,
        root_to_body: Mapping[GaussianTarget, torch.Tensor] | None = None,
    ) -> None:
        import torch

        roots = set(layout.roots)
        if not roots or set(body_uids) != roots:
            raise ValueError("Bind one rigid body UID per Gaussian renderer root")
        mounts = {} if root_to_body is None else root_to_body
        if set(mounts) - roots:
            raise ValueError("Gaussian mounts must reference roots in the layout")
        if any(not isinstance(uid, str) or not uid for uid in body_uids.values()):
            raise ValueError("Expected nonempty rigid body UIDs")
        if any(
            not isinstance(mount, torch.Tensor)
            or mount.shape != (4, 4)
            or not mount.is_floating_point()
            for mount in mounts.values()
        ):
            raise ValueError("Gaussian mounts must be floating-point [4, 4] tensors")
        self._bindings = tuple(
            (
                (body_uids[root], root.env_id),
                mounts[root].detach().clone() if root in mounts else None,
            )
            for root in layout.roots
        )

    def render_state(
        self, frame: StateFrame[Mapping[tuple[str, int], torch.Tensor]]
    ) -> StateFrame[GaussianRenderState]:
        """Compose root-to-world transforms while retaining body pose gradients.

        Args:
            frame: Body-to-world [4, 4] tensors keyed by (body UID, environment
                index). Matrices for the selected roots share device and dtype.

        Returns:
            Gaussian root poses in renderer layout order at the same source step.
        """
        import torch

        poses = []
        for key, mount in self._bindings:
            pose = frame.value[key]
            if (
                not isinstance(pose, torch.Tensor)
                or pose.shape != (4, 4)
                or not pose.is_floating_point()
            ):
                raise ValueError(
                    f"Expected a floating-point [4, 4] body pose for {key}"
                )
            poses.append(pose if mount is None else pose @ mount.to(pose))
        return frame.with_value(GaussianRenderState(object_to_world=torch.stack(poses)))


@dataclass(frozen=True, slots=True, eq=False)
class GaussianViews:
    """One environment per ordered camera row, including repeated observations."""

    cameras: PinholeViews
    env_ids: tuple[int, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "env_ids", tuple(self.env_ids))
        n = len(self.env_ids)
        c = self.cameras
        if not n or any(type(i) is not int or i < 0 for i in self.env_ids):
            raise ValueError("Expected nonnegative environment indices")
        for clip in (c.near, c.far):
            if isinstance(clip, tuple) and len(clip) != n:
                raise ValueError("Per-view clipping distances must match camera rows")
        if (
            c.intrinsics.shape != (n, 3, 3)
            or c.world_to_optical.shape != (n, 4, 4)
            or (c.view_ids is not None and len(c.view_ids) != n)
        ):
            raise ValueError(
                "Camera matrices, view IDs and environments must have matching rows"
            )

    def select(self, indices: Sequence[int]) -> GaussianViews:
        """Gather calibration, view IDs and environment rows together, preserving gradients."""
        rows = list(indices)
        if any(type(i) is not int or not 0 <= i < len(self.env_ids) for i in rows):
            raise IndexError("Invalid camera row")
        c = self.cameras
        ids = c.view_ids if c.view_ids is not None else tuple(range(len(self.env_ids)))
        return GaussianViews(
            replace(
                c,
                intrinsics=c.intrinsics[rows],
                world_to_optical=c.world_to_optical[rows],
                view_ids=tuple(ids[i] for i in rows),
                near=(
                    tuple(c.near[i] for i in rows)
                    if isinstance(c.near, tuple)
                    else c.near
                ),
                far=(
                    tuple(c.far[i] for i in rows) if isinstance(c.far, tuple) else c.far
                ),
            ),
            tuple(self.env_ids[i] for i in rows),
        )


@dataclass(frozen=True, slots=True)
class GaussianChannelInfo:
    """Meaning, units, coordinate frame and validity of one image channel."""

    definition: str
    units: str
    coordinate_frame: str
    validity: str
    first_order_gradients: bool


_CHANNEL_INFO = {
    "rgb": GaussianChannelInfo(
        "premultiplied RGB in authored SH numeric domain",
        "asset_sh",
        "image",
        "all pixels",
        True,
    ),
    "alpha": GaussianChannelInfo(
        "accumulated compositing weight", "unitless", "image", "all pixels", True
    ),
    "weighted_depth": GaussianChannelInfo(
        "sum of optical Z times compositing weight",
        "metres",
        "camera_optical",
        "alpha > 0",
        True,
    ),
    "expected_depth": GaussianChannelInfo(
        "weighted_depth divided by accumulated weight",
        "metres",
        "camera_optical",
        "alpha > 1e-6",
        True,
    ),
}


@dataclass(frozen=True, slots=True, eq=False)
class GaussianImages(Mapping[str, "torch.Tensor"]):
    """Requested FP32 images, preserving view and environment order.

    RGB is premultiplied in the numeric domain of the authored SH values.
    """

    premultiplied: ClassVar[bool] = True
    color_domain: ClassVar[str] = "asset_sh"
    channels: Mapping[str, torch.Tensor]
    view_ids: tuple[str | int, ...]
    env_ids: tuple[int, ...]
    binding_identity: object | None = field(default=None, repr=False)
    validity: Mapping[str, torch.Tensor] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "channels", MappingProxyType(dict(self.channels)))
        object.__setattr__(self, "validity", MappingProxyType(dict(self.validity)))

    @property
    def channel_info(self) -> Mapping[str, GaussianChannelInfo]:
        """Describe requested outputs; backend capabilities specify supported inputs."""
        return MappingProxyType({name: _CHANNEL_INFO[name] for name in self.channels})

    def __getitem__(self, key: str) -> torch.Tensor:
        return self.channels[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self.channels)

    def __len__(self) -> int:
        return len(self.channels)
