# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0
"""Differentiable placement of explicit flat-PLY Gaussian assets."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
import hashlib
from pathlib import Path
from typing import TYPE_CHECKING

from .gaussian import GaussianRenderer
from .gaussian_types import (
    GaussianInstanceValues,
    GaussianPointValues,
    GaussianRenderState,
    GaussianTarget,
    GaussianVisual,
)
from .protocols import StateFrame
from .tensor import GaussianPointSource, GaussianPointState, GaussianPointTable

if TYPE_CHECKING:
    import torch

__all__ = ["SceneToPointConverter"]


class SceneToPointConverter:
    """Read immutable source geometry once and place independent per-instance tables.

    Configured flat-PLY visual elements provide their source paths and transforms.
    Optional source aliases are checked against the bound leaf geometry.
    Native USD asset-transform reconstruction is not qualified here.
    This initial conversion supports
    SH0 and positive uniform instance scale; higher-order directional SH is
    rejected until its rotation convention is qualified. Only selected visuals
    contribute to the point tables: include background/occluder roots explicitly.
    """

    def __init__(
        self,
        renderer: GaussianRenderer,
        *,
        assets: Mapping[GaussianVisual, str | Path] | None = None,
        device: str = "cuda:0",
        sharing: Mapping[str, Sequence[Sequence[GaussianVisual]]] | None = None,
    ) -> None:
        import numpy as np
        import torch
        from dexsim.kit.gaussian.ply_io import read_vertex_ply

        if not hasattr(renderer, "_managed_records"):
            raise ValueError("Conversion requires managed source bindings")
        self.renderer = renderer = renderer.snapshot()
        self.tables: dict[GaussianVisual, GaussianPointTable] = {}
        self.asset_digests: dict[GaussianVisual, str] = {}
        self._fixed_scales: dict[GaussianVisual, torch.Tensor] = {}
        self._gains: dict[GaussianVisual, tuple[torch.Tensor, torch.Tensor]] = {}
        self._visibility: dict[GaussianVisual, bool] = {}
        supplied = dict(assets or {})
        if set(supplied) - set(renderer.layout.visuals):
            raise ValueError("Assets reference another renderer's visual identity")
        cache: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        path_digests: dict[Path, str] = {}
        checked_resources = set()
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
            if path not in path_digests:
                with path.open("rb") as stream:
                    path_digests[path] = hashlib.file_digest(
                        stream, "sha256"
                    ).hexdigest()
            digest = path_digests[path]
            self.asset_digests[visual] = digest
            if digest not in cache:
                data = read_vertex_ply(path, memory_map=True)
                fields = (
                    "x",
                    "y",
                    "z",
                    "scale_0",
                    "scale_1",
                    "scale_2",
                    "rot_0",
                    "rot_1",
                    "rot_2",
                    "rot_3",
                )
                if set(fields) - set(data.property_names):
                    raise ValueError(f"Missing Gaussian geometry fields in {path}")

                def plane(names):
                    return torch.tensor(
                        np.stack([data.values[name] for name in names], axis=-1),
                        dtype=torch.float32,
                        device=device,
                    )

                positions = plane(fields[:3])
                scales = plane(fields[3:6]).exp()
                quaternions = plane(fields[6:])
                if (
                    not all(
                        torch.isfinite(value).all()
                        for value in (positions, scales, quaternions)
                    )
                    or not (scales > 0).all()
                    or not (quaternions.square().sum(-1) > 1e-20).all()
                ):
                    raise ValueError(f"Invalid Gaussian geometry in {path}")
                cache[digest] = positions, scales, quaternions
            positions, scales, quaternions = cache[digest]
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
            self.tables[visual] = GaussianPointTable(
                positions.clone(),
                scales.clone(),
                quaternions.clone(),
                attrs.opacities.clone(),
                sh=attrs.sh.clone(),
            )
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
            self._fixed_scales[visual] = fixed[0].clone()
            self._gains[visual] = (
                torch.as_tensor(
                    descriptor.color_gain, dtype=torch.float32, device=device
                ).clone(),
                torch.as_tensor(
                    descriptor.opacity_gain, dtype=torch.float32, device=device
                ).clone(),
            )
            self._visibility[visual] = bool(descriptor.visible)
            if record.element_index is not None:
                published = renderer._baseline_instances[visual]
                color = torch.as_tensor(
                    published["color_gain"], dtype=torch.float32, device=device
                ).clone()
                opacity = torch.as_tensor(
                    published["opacity_gain"], dtype=torch.float32, device=device
                ).clone()
                self._visibility[visual] = bool(published["visible"])
                self._gains[visual] = color, opacity
        self._assets = cache
        for attribute, groups in (sharing or {}).items():
            if attribute not in (
                "positions",
                "scales",
                "quaternions",
                "sh",
                "opacities",
            ):
                raise ValueError(f"Unsupported shared attribute {attribute}")
            used = set()
            for group in groups:
                group = tuple(group)
                if (
                    len(group) < 2
                    or len(set(group)) != len(group)
                    or used.intersection(group)
                ):
                    raise ValueError(
                        "Sharing groups must be disjoint and contain distinct visual identities"
                    )
                if (
                    any(key not in self.tables for key in group)
                    or len({self.asset_digests[key] for key in group}) != 1
                ):
                    raise ValueError(
                        "Shared attributes require matching source assets and point order"
                    )
                shared = getattr(self.tables[group[0]], attribute)
                for key in group:
                    if getattr(self.tables[key], attribute).shape != shared.shape:
                        raise ValueError("Shared attribute shapes differ")
                    self.tables[key] = replace(self.tables[key], **{attribute: shared})
                used.update(group)

    def to_points(
        self,
        frame: StateFrame[GaussianRenderState],
        *,
        targets: Sequence[GaussianTarget] | None = None,
    ) -> StateFrame[GaussianPointState]:
        """Place the selected source rows, preserving supplied tensor gradients."""
        import torch
        from embodichain.compute.geometry.gaussian import transform_gaussian_geometry

        state = frame.value
        poses = state.object_to_world
        if poses is None or poses.shape != (len(self.renderer.layout.roots), 4, 4):
            raise ValueError(
                "Conversion requires explicit world poses for all logical roots"
            )
        # Validate native lifetime/topology before consuming the cached geometry.
        self.renderer.validate()
        chosen = set(self.renderer.layout.roots if targets is None else targets)
        if not chosen or chosen - set(self.renderer.layout.roots):
            raise ValueError("Select targets from this renderer's layout")
        unknown = (set(state.visuals) | set(state.instances)) - set(self.tables)
        if unknown:
            raise ValueError("State references another renderer's visual identity")
        groups: dict[int, list[GaussianPointTable]] = {}
        sources = []
        counts: dict[int, int] = {}
        for visual, table in self.tables.items():
            if visual.target not in chosen:
                continue
            row = self.renderer.layout.roots.index(visual.target)
            instance = state.instances.get(visual, GaussianInstanceValues())
            attrs = state.visuals.get(visual, GaussianPointValues())
            local = instance.visual_to_object
            if local is None:
                local = self.renderer.initial_visual_to_object(
                    visual, device=str(poses.device)
                )
            multiplier = (
                poses.new_tensor(1.0)
                if state.object_scale is None
                else state.object_scale[row]
            )
            # Scaling about the logical root also scales element translations.
            offset = torch.cat(
                (
                    torch.cat((local[:3, :3], local[:3, 3:4] * multiplier), dim=1),
                    local[3:4],
                ),
                dim=0,
            )
            placement = poses[row] @ offset
            position, scale, quaternion = transform_gaussian_geometry(
                table.positions,
                table.scales,
                table.quaternions,
                placement,
                multiplier * self._fixed_scales[visual],
            )
            sh = table.sh if attrs.sh is None else attrs.sh
            opacity = table.opacities if attrs.opacities is None else attrs.opacities
            color_gain, opacity_gain = self._gains[visual]
            if instance.color_gain is not None:
                color_gain = color_gain * instance.color_gain
            if instance.opacity_gain is not None:
                opacity_gain = opacity_gain * instance.opacity_gain
            opacity = opacity * opacity_gain
            if (
                not torch.isfinite(opacity).all()
                or not ((opacity >= 0) & (opacity <= 1)).all()
            ):
                raise ValueError(
                    "Tensor conversion requires activated opacity including gain in [0,1]"
                )
            if not self._visibility[visual]:
                opacity = opacity * 0
            rgb = (sh[:, 0] * 0.28209479177387814 + 0.5).clamp_min(0) * color_gain
            env = visual.target.env_id
            first = counts.get(env, 0)
            counts[env] = first + len(position)
            sources.append(
                GaussianPointSource(
                    env,
                    visual.target.object_uid,
                    visual.element_id,
                    self.asset_digests[visual],
                    first,
                    counts[env],
                )
            )
            groups.setdefault(env, []).append(
                GaussianPointTable(position, scale, quaternion, opacity, rgb=rgb)
            )
        tables = {
            env: GaussianPointTable(
                **{
                    name: torch.cat([getattr(table, name) for table in group])
                    for name in (
                        "positions",
                        "scales",
                        "quaternions",
                        "opacities",
                        "rgb",
                    )
                }
            )
            for env, group in groups.items()
        }
        return frame.with_value(
            GaussianPointState(tables, tuple(sources), self.renderer._identity)
        )
