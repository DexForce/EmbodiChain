# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0
"""Differentiable placement of qualified DexSim flat-PLY Gaussian assets."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from gs_world.rendering.ply_io import GaussianPlyData, read_gaussian_ply
from gs_world.rendering.point_builder import PointTableBuilder, VisualSpec

from .gaussian import GaussianRenderer
from .gaussian_types import (
    BatchedGaussianPointState,
    GaussianPointState,
    GaussianPointTable,
    GaussianRenderState,
    GaussianTarget,
    GaussianVisual,
)
from .protocols import StateFrame

if TYPE_CHECKING:
    import torch

__all__ = ["SceneToPointConverter"]


class SceneToPointConverter:
    """Qualify managed DexSim flat-PLY visuals and delegate point building to gs-world-core.

    Snapshots the managed instance baseline, verifies flat-PLY leaf geometry
    against DexSim native leaf buffers (no LOD parents, SH0 only, positive
    uniform fixed scale), and delegates caching, parameter sharing, and single
    or batched world-space placement to :class:`gs_world.rendering.point_builder.PointTableBuilder`.
    """

    def __init__(
        self,
        renderer: GaussianRenderer,
        *,
        assets: Mapping[GaussianVisual, str | Path] | None = None,
        device: str = "cuda:0",
        sharing: Mapping[str, Sequence[Sequence[GaussianVisual]]] | None = None,
    ) -> None:
        import torch

        if not hasattr(renderer, "_managed_records"):
            raise ValueError("Conversion requires managed source bindings")
        self.renderer = renderer = renderer.snapshot()
        supplied = dict(assets or {})
        if set(supplied) - set(renderer.layout.visuals):
            raise ValueError("Assets reference another renderer's visual identity")

        ply_cache: dict[Path, GaussianPlyData] = {}
        tensor_cache: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        checked_resources: set[tuple[Any, str]] = set()
        specs: list[VisualSpec] = []

        for visual, info in zip(
            renderer.layout.visuals, renderer._binding.layout.visuals, strict=True
        ):
            if visual.sh_degree != 0:
                raise NotImplementedError(
                    "Scene-to-point conversion currently requires SH0; directional SH rotation is not qualified"
                )
            record = renderer._managed_records[info.root_index]
            descriptor = getattr(record.handle, "gaussian_desc", None)
            if descriptor is None:
                raise ValueError(
                    "Native USD conversion requires qualified asset transforms; use configured flat-PLY elements"
                )
            source = supplied.get(visual, getattr(descriptor, "source_path", None))
            if source is None:
                raise ValueError(
                    f"Missing original flat PLY geometry for {visual}; supply assets explicitly"
                )
            path = Path(source).resolve(strict=True)
            if path.suffix.lower() != ".ply":
                raise ValueError("Conversion requires an original flat Gaussian PLY")
            if path not in ply_cache:
                ply_cache[path] = read_gaussian_ply(path)
            ply_data = ply_cache[path]
            digest = ply_data.sha256

            if digest not in tensor_cache:
                tensor_cache[digest] = (
                    torch.tensor(
                        ply_data.positions, dtype=torch.float32, device=device
                    ),
                    torch.tensor(ply_data.scales, dtype=torch.float32, device=device),
                    torch.tensor(
                        ply_data.quaternions, dtype=torch.float32, device=device
                    ),
                )
            positions, scales, quaternions = tensor_cache[digest]
            if len(positions) != visual.point_count:
                raise ValueError("PLY source rows differ from the bound leaf geometry")

            resource = (record.handle.get_resource_id(), digest)
            if resource not in checked_resources:
                metadata = record.handle.get_data_metadata()
                if (
                    not metadata["host_data_available"]
                    or metadata["parent_node_count"]
                    or metadata["leaf_node_count"] != visual.point_count
                ):
                    raise ValueError(
                        "Conversion requires available original leaf geometry without LOD parents"
                    )
                native = record.handle.get_data(
                    fields=["positions", "scales", "quats"], nodes="leaves"
                )
                if not torch.allclose(
                    positions.cpu(),
                    torch.as_tensor(native["positions"]),
                    atol=1e-6,
                    rtol=1e-5,
                ) or not torch.allclose(
                    scales.cpu(),
                    torch.as_tensor(native["scales"]),
                    atol=1e-6,
                    rtol=1e-5,
                ):
                    raise ValueError(
                        "PLY geometry rows differ from the bound native asset"
                    )
                q = quaternions.cpu()
                native_q = torch.as_tensor(native["quats"])
                alignment = (
                    (
                        q
                        / q.norm(dim=1, keepdim=True)
                        * (native_q / native_q.norm(dim=1, keepdim=True))
                    )
                    .sum(-1)
                    .abs()
                )
                if not torch.allclose(
                    alignment, torch.ones_like(alignment), atol=1e-5, rtol=1e-5
                ):
                    raise ValueError(
                        "PLY quaternion rows differ from the bound geometry"
                    )
                checked_resources.add(resource)

            attrs = renderer.initial_attributes(visual, device=device)
            world = torch.as_tensor(
                record.handle.get_world_pose(), dtype=torch.float32, device=device
            )
            fixed = torch.linalg.vector_norm(world[:3, :3], dim=0)
            if (
                not torch.allclose(fixed, fixed[:1].expand(3), atol=1e-5, rtol=1e-5)
                or not (fixed > 0).all()
            ):
                raise ValueError(
                    "Asset placement must have positive uniform fixed scale"
                )

            if record.element_index is not None:
                published = renderer._baseline_instances[visual]
                color_gain = torch.as_tensor(
                    published["color_gain"], dtype=torch.float32, device=device
                ).clone()
                opacity_gain = torch.as_tensor(
                    published["opacity_gain"], dtype=torch.float32, device=device
                ).clone()
                visible = bool(published["visible"])
            else:
                color_gain = torch.as_tensor(
                    descriptor.color_gain, dtype=torch.float32, device=device
                ).clone()
                opacity_gain = torch.as_tensor(
                    descriptor.opacity_gain, dtype=torch.float32, device=device
                ).clone()
                visible = bool(descriptor.visible)

            specs.append(
                VisualSpec(
                    visual=visual,
                    ply_path=None,
                    visual_to_object=renderer.initial_visual_to_object(
                        visual, device=device
                    ),
                    fixed_scale=fixed[0].clone(),
                    color_gain=color_gain,
                    opacity_gain=opacity_gain,
                    visible=visible,
                    sh=attrs.sh,
                    opacities=attrs.opacities,
                    raw_positions=positions,
                    raw_scales=scales,
                    raw_quaternions=quaternions,
                    asset_sha256=digest,
                )
            )

        self._builder = PointTableBuilder(
            renderer.layout.roots,
            specs,
            device=device,
            sharing=sharing,
            binding_identity=renderer._identity,
        )
        self.tables: dict[GaussianVisual, GaussianPointTable] = self._builder.tables
        self.asset_digests: dict[GaussianVisual, str] = self._builder.asset_digests
        self._fixed_scales = self._builder._fixed_scales
        self._gains = self._builder._gains
        self._visibility = self._builder._visibility
        self._assets = tensor_cache

    def to_points(
        self,
        frame: StateFrame[GaussianRenderState],
        *,
        targets: Sequence[GaussianTarget] | None = None,
    ) -> StateFrame[GaussianPointState]:
        """Place the selected source rows, preserving supplied tensor gradients."""
        self.renderer.validate()
        return self._builder.to_points(frame, targets=targets)

    def to_batched_points(
        self,
        frame: StateFrame[GaussianRenderState],
        *,
        targets: Sequence[GaussianTarget] | None = None,
    ) -> StateFrame[BatchedGaussianPointState]:
        """Place selected homogeneous environments into a dense ``[B, N, ...]`` state."""
        self.renderer.validate()
        return self._builder.to_batched_points(frame, targets=targets)
