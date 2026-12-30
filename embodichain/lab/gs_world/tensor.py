# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0
"""Environment-routed Gaussian Tensor rendering with explicit Session ownership."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from .protocols import StateFrame
from .gaussian_types import GaussianImages, GaussianRenderCapabilities, GaussianViews

if TYPE_CHECKING:
    import torch

__all__ = [
    "GaussianPointTable",
    "GaussianPointSource",
    "GaussianPointState",
    "TensorGaussianRenderer",
]


@dataclass(frozen=True, slots=True)
class GaussianPointSource:
    """Source identity and half-open point-row range within one environment."""

    env_id: int
    object_uid: str
    element_id: str
    asset_sha256: str
    start: int
    stop: int


@dataclass(frozen=True, slots=True, eq=False)
class GaussianPointTable:
    """World-space points: positive scales, wxyz quaternions, activated opacity.

    Positions/scales are [P,3], quaternions [P,4], opacities [P]. Supply
    SH [P,B,3] or direct RGB [P,3]. Inputs remain caller-owned through backward.
    """

    positions: torch.Tensor
    scales: torch.Tensor
    quaternions: torch.Tensor
    opacities: torch.Tensor
    sh: torch.Tensor | None = None
    rgb: torch.Tensor | None = None


@dataclass(frozen=True, slots=True, eq=False)
class GaussianPointState:
    """An explicit point table for each environment; no implicit scene membership."""

    tables: Mapping[int, GaussianPointTable]
    sources: tuple[GaussianPointSource, ...] = ()
    binding_identity: object | None = None

    def __post_init__(self) -> None:
        if any(type(key) is not int or key < 0 for key in self.tables):
            raise ValueError("Point table environment IDs must be nonnegative integers")
        object.__setattr__(self, "tables", MappingProxyType(dict(self.tables)))
        object.__setattr__(self, "sources", tuple(self.sources))


class TensorGaussianRenderer:
    """Borrow a World and own one standard Gaussian Session.

    Close the renderer explicitly or use a context manager. Keep the borrowed
    World and input tensors alive through the last backward call, including
    after close. This adapter never closes or advances the caller's World.
    """

    def __init__(
        self, world: Any, *, profile: str = "standard", budget_bytes: int | None = None
    ) -> None:
        if profile != "standard":
            raise ValueError(
                "This adapter currently supports only the standard profile"
            )
        from dexsim.render.gaussian import Session

        self._session = Session(world, budget_bytes=budget_bytes)
        self._closed = False

    @property
    def capabilities(self) -> GaussianRenderCapabilities:
        """Return standard profile outputs and first-order differentiable inputs."""
        return GaussianRenderCapabilities(
            (
                "positions",
                "scales",
                "quaternions",
                "opacities",
                "sh",
                "rgb",
                "intrinsics",
                "world_to_optical",
            ),
            ("rgb", "alpha", "weighted_depth", "expected_depth"),
            "explicit",
            1,
            "cuda",
            ("float32",),
            False,
            True,
        )

    def require(
        self, *, outputs: Sequence[str] = (), gradients: Sequence[str] = ()
    ) -> None:
        """Reject unsupported channels or derivatives before native dispatch."""
        missing = set(outputs) - set(self.capabilities.outputs)
        gradients_missing = set(gradients) - set(
            self.capabilities.differentiable_fields
        )
        if missing or gradients_missing:
            raise ValueError(
                f"Unsupported outputs {sorted(missing)} or gradients {sorted(gradients_missing)}"
            )
        if (
            outputs
            and "rgb" not in outputs
            and set(gradients).intersection(("sh", "rgb"))
        ):
            raise ValueError("Appearance derivatives require an RGB output")

    def render(
        self,
        view: StateFrame[GaussianPointState],
        cameras: GaussianViews,
        channels: Sequence[str],
    ) -> StateFrame[GaussianImages]:
        """Render grouped environments and restore all original camera rows."""
        if self._closed:
            raise RuntimeError("Tensor renderer is closed")
        if not channels or len(set(channels)) != len(channels):
            raise ValueError("Select nonempty, unique output channels")
        self.require(outputs=channels)
        missing = set(cameras.env_ids) - set(view.value.tables)
        if missing:
            raise ValueError(f"Missing point tables for environments {sorted(missing)}")
        import torch
        from dexsim.render.gaussian import Cameras, PointTable

        native_channels = tuple(
            "depth" if name == "weighted_depth" else name for name in channels
        )
        depth_channels = set(channels).intersection(
            ("weighted_depth", "expected_depth")
        )
        dispatch_channels = tuple(
            dict.fromkeys((*native_channels, *(("alpha",) if depth_channels else ())))
        )
        rows_by_env: dict[int, list[int]] = {}
        for row, env in enumerate(cameras.env_ids):
            rows_by_env.setdefault(env, []).append(row)
        rows: dict[int, dict[str, torch.Tensor]] = {}
        validity_rows: dict[int, dict[str, torch.Tensor]] = {}
        # One native submission per environment, rather than one per camera.
        for env, indices in rows_by_env.items():
            selected = cameras.select(indices).cameras
            table = view.value.tables[env]
            points = PointTable(
                table.positions,
                table.scales,
                table.quaternions,
                table.opacities,
                sh=table.sh,
                rgb=table.rgb,
            )
            native_cameras = Cameras(
                selected.intrinsics,
                selected.world_to_optical,
                selected.width,
                selected.height,
                near=selected.near,
                far=selected.far,
            )
            degree = (
                None
                if "rgb" not in channels or table.sh is None
                else int(table.sh.shape[1] ** 0.5) - 1
            )
            images = self._session.render(
                points, native_cameras, outputs=dispatch_channels, sh_degree=degree
            )
            for local, original in enumerate(indices):
                rows[original] = {
                    name: getattr(images, native)[local]
                    for name, native in zip(channels, native_channels, strict=True)
                }
                validity_rows[original] = {
                    name: images.alpha[local]
                    > (1e-6 if name == "expected_depth" else 0)
                    for name in depth_channels
                }
        outputs = {
            name: torch.stack([rows[row][name] for row in range(len(cameras.env_ids))])
            for name in channels
        }
        ids = cameras.cameras.view_ids or tuple(range(len(cameras.env_ids)))
        return view.with_value(
            GaussianImages(
                outputs,
                ids,
                cameras.env_ids,
                binding_identity=view.value.binding_identity,
                validity={
                    name: torch.stack(
                        [
                            validity_rows[row][name]
                            for row in range(len(cameras.env_ids))
                        ]
                    )
                    for name in depth_channels
                },
            )
        )

    def close(self) -> Mapping[str, Any]:
        """Close only the owned Session; its saved graphs retain SDK lifetimes."""
        receipt = self._session.close()
        self._closed = True
        return receipt

    def memory(self) -> Mapping[str, int | None]:
        """Read native Session storage counters; Torch allocation is separate."""
        return self._session.memory()

    def __enter__(self) -> TensorGaussianRenderer:
        if self._closed:
            raise RuntimeError("Tensor renderer is closed")
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
