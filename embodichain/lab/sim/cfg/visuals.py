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

"""Typed visual resources independent of physical geometry."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import field
from numbers import Real
from pathlib import Path
from typing import Literal
import math
import numpy as np

from embodichain.utils import configclass
from ..shapes import ShapeCfg

__all__ = ["GaussianSplatCfg", "VisualElementCfg", "GaussianRenderCfg"]


@configclass
class GaussianSplatCfg:
    """Reference captured-radiance Gaussian data; no physical geometry is inferred.

    File decoding and immutable resource residency belong to DexSim. Use
    ``UsdSourceCfg`` or ``SimulationManager.add_usd`` for a USD stage whose
    visual Xform references an external Gaussian PLY. A single resource can
    be supplied directly as ``visuals`` or a ``link_visuals`` value; it becomes
    one identity-pose element named ``appearance``.
    """

    file_path: str = ""
    lod_path: str | None = None
    lod_enabled: bool = False
    lod_detail_scale: float = 1.0
    color_gain: tuple[float, float, float] = (1.0, 1.0, 1.0)
    """Independent captured-radiance RGB gains before native tone mapping."""
    opacity_gain: float = 1.0
    """Independent opacity gain before native alpha culling and compositing."""

    point_opacities: np.ndarray | None = None
    """Optional activated per-point opacity (N,) for an immutable flat-PLY variant."""
    sh_coefficients: np.ndarray | None = None
    """Optional basis-major SH (N,K,3) for an immutable flat-PLY variant."""

    type: Literal["gaussian_splat"] = "gaussian_splat"
    """Serialized representation tag retained by nested configuration writers."""

    def __post_init__(self) -> None:
        if self.type != "gaussian_splat":
            raise ValueError("Gaussian representation type must be 'gaussian_splat'.")
        for name in ("point_opacities", "sh_coefficients"):
            value = getattr(self, name)
            if value is None:
                continue
            if self.lod_path or Path(self.file_path).suffix.lower() != ".ply":
                raise ValueError(
                    "Point attribute overrides require flat PLY; rebuild LoD offline for a changed asset."
                )
            array = np.asarray(value, dtype=np.float32)
            if array.size == 0 or not np.isfinite(array).all():
                raise ValueError(f"{name} requires nonempty finite float32 values.")
            if name == "point_opacities":
                if array.ndim != 1 or np.any(array < 0) or np.any(array > 1):
                    raise ValueError(
                        "point_opacities requires (N,) activated values in [0,1]."
                    )
            elif (
                array.ndim != 3
                or array.shape[1] not in (1, 4, 9, 16)
                or array.shape[2] != 3
            ):
                raise ValueError("sh_coefficients requires (N,K,3), K in {1,4,9,16}.")
        gain = np.asarray(self.color_gain, dtype=np.float64)
        if (
            gain.shape != (3,)
            or not np.isfinite(gain).all()
            or np.any(gain < 0)
            or np.any(gain > np.finfo(np.float32).max)
            or not math.isfinite(self.opacity_gain)
            or self.opacity_gain < 0
            or self.opacity_gain > np.finfo(np.float32).max
        ):
            raise ValueError(
                "Gaussian appearance gains must be finite nonnegative float32 values."
            )
        self.color_gain = tuple(float(v) for v in gain)
        if not self.file_path or Path(self.file_path).suffix.lower() not in {
            ".ply",
            ".gsq",
        }:
            raise ValueError(
                "GaussianSplatCfg.file_path requires .ply or .gsq; use UsdSourceCfg or add_usd for USD visual references."
            )
        if self.lod_path and Path(self.lod_path).suffix.lower() != ".dgslod":
            raise ValueError("Gaussian LoD requires a .dgslod sidecar.")
        if Path(self.file_path).suffix.lower() == ".gsq" and self.lod_path:
            raise ValueError("Compressed .gsq resources cannot use a LoD sidecar.")
        if not math.isfinite(self.lod_detail_scale) or self.lod_detail_scale <= 0:
            raise ValueError("lod_detail_scale must be finite and positive.")
        if not self.lod_path and (self.lod_enabled or self.lod_detail_scale != 1.0):
            raise ValueError("Gaussian instance LoD settings require a sidecar.")


@configclass
class VisualElementCfg:
    """One owner-local visual, with a stable ID and no collision semantics.

    ``representation`` accepts an existing ShapeCfg or GaussianSplatCfg.
    ``local_pose`` is an SE(3) matrix in metres; ``scale`` is a positive
    uniform geometry multiplier, independent of LoD detail. Configuration
    ownership selects the root, body or named link driving this element.
    """

    id: str = "appearance"
    representation: ShapeCfg | GaussianSplatCfg | None = None
    local_pose: np.ndarray = field(default_factory=lambda: np.eye(4, dtype=np.float32))
    scale: float = 1.0
    visible: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id or "/" in self.id:
            raise ValueError("Visual element ID must be nonempty and contain no '/'.")
        if not isinstance(self.representation, (ShapeCfg, GaussianSplatCfg)):
            raise TypeError(
                "Visual representation requires ShapeCfg or GaussianSplatCfg."
            )
        if isinstance(self.representation, GaussianSplatCfg):
            self.representation.__post_init__()
        pose = np.asarray(self.local_pose, dtype=np.float32)
        if (
            pose.shape != (4, 4)
            or not np.isfinite(pose).all()
            or not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-6)
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(pose[:3, :3]), 1, atol=1e-5)
        ):
            raise ValueError("Visual local_pose must be a finite rigid 4x4 matrix.")
        if not math.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("Visual scale must be finite, positive and uniform.")
        if not isinstance(self.visible, bool):
            raise TypeError("Visual visible must be a bool.")
        self.local_pose = pose.copy()

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> VisualElementCfg:
        """Decode a tagged Gaussian or existing shape representation.

        Args:
            data: Element fields with a tagged representation mapping or config.

        Returns:
            Validated visual element configuration.
        """
        values = dict(data)
        rep = values.get("representation")
        if isinstance(rep, Mapping):
            rep = dict(rep)
            if rep.pop("type", None) == "gaussian_splat":
                rep = GaussianSplatCfg(**rep)
            else:
                rep = ShapeCfg.from_dict(rep)
        values["representation"] = rep
        return cls(**values)


def _visual_elements(value: object) -> list[VisualElementCfg] | None:
    if value is None:
        return None
    if isinstance(value, (GaussianSplatCfg, Mapping)):
        value = [value]
    if not isinstance(value, (list, tuple)):
        raise TypeError("visuals requires a list, a single Gaussian resource, or None.")
    elements = []
    for element in value:
        if isinstance(element, Mapping) and element.get("type") == "gaussian_splat":
            element = GaussianSplatCfg(**dict(element))
        if isinstance(element, GaussianSplatCfg):
            if len(value) != 1:
                raise ValueError(
                    "Gaussian shorthand requires one element; use explicit VisualElementCfg IDs for multiple elements."
                )
            element = VisualElementCfg(representation=element)
        elif isinstance(element, Mapping):
            element = VisualElementCfg.from_dict(element)
        if not isinstance(element, VisualElementCfg):
            raise TypeError("visuals requires VisualElementCfg entries.")
        element.__post_init__()
        elements.append(element)
    if len({e.id for e in elements}) != len(elements):
        raise ValueError("Visual element IDs must be unique within their owner.")
    return elements


def _file_visual_binding_elements(cfg: object) -> list[VisualElementCfg] | None:
    """Split file-containing render batches into supported singleton imports."""
    from .rigid_object import RigidObjectCfg
    from ..shapes import CompoundShapeCfg, MeshCfg

    if (
        not isinstance(cfg, RigidObjectCfg)
        or cfg.source is not None
        or not cfg.render_enabled
        or str(getattr(cfg.shape, "fpath", ""))
        .lower()
        .endswith((".usd", ".usda", ".usdc", ".usdz"))
    ):
        return None
    elements = cfg.visuals
    if elements is None:
        if cfg.shape is None:
            return None
        elements = [VisualElementCfg(representation=cfg.shape)]
    if not all(isinstance(e.representation, ShapeCfg) and e.visible for e in elements):
        return None
    leaves = [
        part.shape
        for element in elements
        for part in (
            element.representation.parts
            if isinstance(element.representation, CompoundShapeCfg)
            else ()
        )
    ]
    leaves += [
        e.representation
        for e in elements
        if not isinstance(e.representation, CompoundShapeCfg)
    ]
    if len(leaves) < 2 or not any(
        isinstance(shape, MeshCfg)
        and isinstance(shape.fpath, (str, Path))
        and shape.fpath
        for shape in leaves
    ):
        return None
    from scipy.spatial.transform import Rotation

    result = []
    used = {element.id for element in elements}
    for element in elements:
        if not isinstance(element.representation, CompoundShapeCfg):
            result.append(element)
            continue
        for index, part in enumerate(element.representation.parts):
            name = f"{element.id}_part_{index}"
            while name in used:
                name += "_"
            used.add(name)
            part.__post_init__()
            transform = np.eye(4, dtype=np.float32)
            transform[:3, :3] = Rotation.from_quat(part.quaternion).as_matrix()
            transform[:3, 3] = np.asarray(part.position) * element.scale
            representation = part.shape.copy()
            if representation.visual_material is None:
                representation.visual_material = element.representation.visual_material
            result.append(
                VisualElementCfg(
                    id=name,
                    representation=representation,
                    local_pose=element.local_pose @ transform,
                    scale=element.scale,
                )
            )
    return result


def _resolve_visual_path(path: str | Path) -> str:
    """Resolve known resources while preserving deferred local file references."""
    from embodichain.data import get_data_path

    local = Path(path)
    if local.is_file():
        return str(local.resolve())
    try:
        return get_data_path(str(path))
    except AttributeError:
        from embodichain.data._asset_registry import _asset_specs

        # Keep failures from registered assets visible. An unknown file-like
        # reference may legitimately be generated before materialization.
        namespace = str(path).split("/", 1)[0]
        if namespace in _asset_specs() or (not local.suffix and len(local.parts) == 1):
            raise
        return str(path)


def _uses_descriptor_visuals(cfg: object) -> bool:
    """Whether procedural rigid mesh appearance can lower on the owning body."""
    from .rigid_object import RigidObjectCfg

    return (
        isinstance(cfg, RigidObjectCfg)
        and cfg.source is None
        and not str(getattr(cfg.shape, "fpath", ""))
        .lower()
        .endswith((".usd", ".usda", ".usdc", ".usdz"))
        and cfg.visuals is not None
        and all(
            isinstance(element.representation, ShapeCfg) and element.visible
            for element in cfg.visuals
        )
        and _file_visual_binding_elements(cfg) is None
    )


def _descriptor_visual_env_ids(cfg: object, env_ids: list[int]) -> list[int]:
    """Select rows whose effective rigid config owns descriptor mesh visuals."""
    variants = getattr(cfg, "env_variants", None) or {}
    return [
        index for index in env_ids if _uses_descriptor_visuals(variants.get(index, cfg))
    ]


_GAUSSIAN_APPROACHES = {
    "splatting": ("SPLATTING", "RASTER_CUDA"),
    "hybrid_ray_tracing": ("HYBRID_RAY_TRACING",),
    "ray_tracing": ("RAY_TRACING",),
}

_GAUSSIAN_SHADING_MODES = {
    "captured_sh": "CAPTURED_SH",
    "approximate_lambert": "APPROXIMATE_LAMBERT",
}

_GAUSSIAN_DEPTH_OPACITY_MAX = 1.0 - 1e-4


def _is_finite_real(value: object) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, Real)
        and math.isfinite(float(value))
    )


@configclass
class GaussianRenderCfg:
    """Native Gaussian rendering configuration; disabled for existing scenes.

    Supports CUDA Gaussian splatting (``approach="splatting"``) as well as
    DexSim 0.7.0+ ray-traced approaches (``"hybrid_ray_tracing"`` and
    ``"ray_tracing"``), optional RTX Lambert relighting and indirect lighting,
    cumulative-opacity depth thresholding, and differentiable capture budgets.

    Budgets retain DexSim semantics: ``resource_attribute_budget_mb`` is per new
    resource and ``workspace_memory_budget_mb`` excludes resource residency.
    A smaller LoD frontier does not imply reduced resident memory.
    """

    enabled: bool = False
    approach: Literal["splatting", "hybrid_ray_tracing", "ray_tracing"] = "splatting"
    """Gaussian rendering algorithm: ``splatting``, ``hybrid_ray_tracing`` or ``ray_tracing``."""
    shading_mode: Literal["captured_sh", "approximate_lambert"] = "captured_sh"
    """Gaussian shading mode. ``approximate_lambert`` requires an RTX approach."""
    indirect_lighting_enabled: bool = False
    """Sample indirect diffuse radiance at Gaussian receivers (RTX approaches only)."""
    depth_opacity_threshold: float = 0.5
    """Cumulative Gaussian opacity threshold in ``(0, 1 - 1e-4]`` for depth selection."""
    min_projected_radius_px: float = 0.01
    """Minimum projected maximum-axis radius in pixels for splat culling."""
    enable_render_profiler: bool = False
    """Enable native render counters for residency and workspace measurements."""
    lod_mode: Literal["disabled", "dynamic_hierarchy"] = "disabled"
    """Runtime hierarchy selection; ``dynamic_hierarchy`` requires ``splatting``."""
    max_resident_nodes: int = 0
    resource_attribute_budget_mb: int = 0
    workspace_memory_budget_mb: int = 0
    workspace_slot_count: int = 0
    capture_memory_limit_bytes: int = 0
    """Per-device native differentiable capture budget in bytes (0 = on-demand)."""
    lod_target_pixel_size: float = 2.0
    lod_max_nodes_per_camera: int = 0
    apply_display_srgb: bool = True
    """Apply the sRGB display transfer to the rendered frame.

    Set False for display-referred captures such as SuperSplat/Inria PLYs to
    avoid encoding their colors twice. When Gaussian rendering is enabled, this
    sets the World-construction default for the entire ray-traced frame, including
    meshes, backgrounds and overlays. Tone mapping remains a separate setting.
    """
    relighting_intensity: float = 1.0
    """RTX Lambert direct-light multiplier; finite and nonnegative."""
    relighting_ambient: float = 0.0
    """RTX Lambert ambient radiance; finite and nonnegative."""
    relighting_blend: float = 1.0
    """RTX Lambert blend factor in ``[0, 1]``."""
    use_normal_confidence: bool = True
    """Weight RTX Lambert relighting by authored normal confidence."""
    relighting_min_confidence: float = 0.25
    """Minimum authored-normal confidence in ``[0, 1]`` when confidence weighting is enabled."""
    proxy_sigma_scale: float = 1.0
    """Proxy ellipsoid radius in Gaussian sigmas for RTX secondary/GI proxies."""
    raster_proxy_fraction: float = 0.0
    """Inclusion probability in ``[0, 1]`` for ``hybrid_ray_tracing`` secondary proxies."""
    proxy_min_opacity: float = 0.05
    """Minimum effective opacity in ``[0, 1]`` for RTX secondary/GI proxies."""
    split_glass_paths: bool = True
    """Trace separate reflection and refraction glass branches in ``ray_tracing`` DLSS RR."""
    use_shadow_threshold: bool = False
    """Enable Gaussian shadow hit-count cutoff when ``num_shadow_bounce > 0``."""
    num_shadow_bounce: int = 0
    """Maximum contributing splats a shadow ray may traverse (0 disables cutoff)."""
    use_trace_threshold: bool = True
    """Enable ``ray_tracing`` splat traversal limits on primary/secondary segments."""
    num_primary_bounce: int = 0
    """Maximum contributing splats per primary ray segment (0 disables limit)."""
    num_secondary_bounce: int = 1
    """Maximum contributing splats per secondary ray segment (0 disables limit)."""
    use_first_splat_ray_origin: bool = False
    """Launch shadow and diffuse indirect rays from the nearest primary splat in ``ray_tracing``."""

    @property
    def uses_ray_tracing(self) -> bool:
        """Whether the configured approach uses DexSim's RTX Gaussian pipeline."""
        return self.approach in {"hybrid_ray_tracing", "ray_tracing"}

    def __post_init__(self) -> None:
        bool_fields = (
            "enabled",
            "apply_display_srgb",
            "enable_render_profiler",
            "indirect_lighting_enabled",
            "use_normal_confidence",
            "split_glass_paths",
            "use_shadow_threshold",
            "use_trace_threshold",
            "use_first_splat_ray_origin",
        )
        for name in bool_fields:
            if type(getattr(self, name)) is not bool:
                raise TypeError(
                    f"Gaussian boolean flags must be booleans; got invalid {name}."
                )
        if type(self.approach) is not str or self.approach not in _GAUSSIAN_APPROACHES:
            choices = ", ".join(repr(item) for item in _GAUSSIAN_APPROACHES)
            raise ValueError(
                f"Unsupported Gaussian approach {self.approach!r}; expected one of {choices}."
            )
        if (
            type(self.shading_mode) is not str
            or self.shading_mode not in _GAUSSIAN_SHADING_MODES
        ):
            choices = ", ".join(repr(item) for item in _GAUSSIAN_SHADING_MODES)
            raise ValueError(
                f"Unsupported Gaussian shading_mode {self.shading_mode!r}; expected one of {choices}."
            )
        if self.lod_mode not in {"disabled", "dynamic_hierarchy"}:
            raise ValueError("Unsupported Gaussian lod_mode.")
        for name in (
            "max_resident_nodes",
            "resource_attribute_budget_mb",
            "workspace_memory_budget_mb",
            "workspace_slot_count",
            "capture_memory_limit_bytes",
            "lod_max_nodes_per_camera",
            "num_shadow_bounce",
            "num_primary_bounce",
            "num_secondary_bounce",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"Gaussian {name} must be a nonnegative integer.")
        for name in ("lod_target_pixel_size", "proxy_sigma_scale"):
            value = getattr(self, name)
            if not _is_finite_real(value) or float(value) <= 0.0:
                raise ValueError(f"{name} must be finite and positive.")
        for name in (
            "min_projected_radius_px",
            "relighting_intensity",
            "relighting_ambient",
        ):
            value = getattr(self, name)
            if not _is_finite_real(value) or float(value) < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative.")
        for name in (
            "relighting_blend",
            "relighting_min_confidence",
            "raster_proxy_fraction",
            "proxy_min_opacity",
        ):
            value = getattr(self, name)
            if not _is_finite_real(value) or not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"{name} must be finite and in [0, 1].")
        if (
            not _is_finite_real(self.depth_opacity_threshold)
            or not 0.0
            < float(self.depth_opacity_threshold)
            <= _GAUSSIAN_DEPTH_OPACITY_MAX
        ):
            raise ValueError(
                "depth_opacity_threshold must be finite and in (0, 1 - 1e-4]."
            )
        if self.shading_mode == "approximate_lambert" and not self.uses_ray_tracing:
            raise ValueError(
                "shading_mode='approximate_lambert' requires approach='hybrid_ray_tracing' or 'ray_tracing'."
            )
        if self.indirect_lighting_enabled and not self.uses_ray_tracing:
            raise ValueError(
                "indirect_lighting_enabled requires approach='hybrid_ray_tracing' or 'ray_tracing'."
            )
        if self.lod_mode == "dynamic_hierarchy" and self.uses_ray_tracing:
            raise ValueError(
                "Gaussian RTX approaches require lod_mode='disabled' (flat PLY assets only)."
            )
        if self.raster_proxy_fraction > 0.0 and self.approach != "hybrid_ray_tracing":
            raise ValueError(
                "Nonzero raster_proxy_fraction requires approach='hybrid_ray_tracing'."
            )
        if self.use_first_splat_ray_origin and self.approach != "ray_tracing":
            raise ValueError(
                "use_first_splat_ray_origin requires approach='ray_tracing'."
            )

    def apply(self, world_config: object) -> None:
        """Configure the native World before startup; require APIs only when enabled.

        Args:
            world_config: Native DexSim WorldConfig to configure before creation.

        Raises:
            RuntimeError: If the installed DexSim build lacks Gaussian rendering support.
            NotImplementedError: If requested DexSim 0.7.0+ options are unavailable in the SDK.
        """
        self.__post_init__()
        if not self.enabled:
            return
        import dexsim

        if not hasattr(dexsim, "GaussianSplatConfig"):
            raise RuntimeError(
                "Gaussian rendering requires a DexSim build with GaussianSplatConfig."
            )
        native = dexsim.GaussianSplatConfig()
        world_config.enable_render_profiler = self.enable_render_profiler
        native.enabled = True
        world_config.raytrace_config.output_srgb = self.apply_display_srgb

        approach_enum = dexsim.GaussianRenderApproach
        native_approach = None
        for attr in _GAUSSIAN_APPROACHES[self.approach]:
            native_approach = getattr(approach_enum, attr, None)
            if native_approach is not None:
                break
        if native_approach is None:
            raise NotImplementedError(
                f"Gaussian approach {self.approach!r} requires DexSim 0.7.0+."
            )
        native.approach = native_approach

        shading_enum = getattr(dexsim, "GaussianShadingMode", None)
        shading_attr = _GAUSSIAN_SHADING_MODES[self.shading_mode]
        native_shading = (
            getattr(shading_enum, shading_attr, None)
            if shading_enum is not None
            else None
        )
        if native_shading is None:
            if self.shading_mode != "captured_sh":
                raise NotImplementedError(
                    f"Gaussian shading_mode {self.shading_mode!r} requires DexSim 0.7.0+."
                )
        elif hasattr(native, "shading_mode"):
            native.shading_mode = native_shading

        native.lod_mode = (
            dexsim.GaussianLodMode.DISABLED
            if self.lod_mode == "disabled"
            else dexsim.GaussianLodMode.DYNAMIC_HIERARCHY
        )
        for name in (
            "max_resident_nodes",
            "resource_attribute_budget_mb",
            "workspace_memory_budget_mb",
            "workspace_slot_count",
            "lod_max_nodes_per_camera",
        ):
            setattr(native, name, getattr(self, name))
        native.lod_target_pixel_size = float(self.lod_target_pixel_size)
        if hasattr(native, "min_projected_radius_px"):
            native.min_projected_radius_px = float(self.min_projected_radius_px)

        optional_v07_fields: dict[str, object] = {
            "depth_opacity_threshold": (float(self.depth_opacity_threshold), 0.5),
            "capture_memory_limit_bytes": (self.capture_memory_limit_bytes, 0),
            "indirect_lighting_enabled": (self.indirect_lighting_enabled, False),
            "relighting_intensity": (float(self.relighting_intensity), 1.0),
            "relighting_ambient": (float(self.relighting_ambient), 0.0),
            "relighting_blend": (float(self.relighting_blend), 1.0),
            "use_normal_confidence": (self.use_normal_confidence, True),
            "relighting_min_confidence": (float(self.relighting_min_confidence), 0.25),
            "proxy_sigma_scale": (float(self.proxy_sigma_scale), 1.0),
            "raster_proxy_fraction": (float(self.raster_proxy_fraction), 0.0),
            "proxy_min_opacity": (float(self.proxy_min_opacity), 0.05),
            "split_glass_paths": (self.split_glass_paths, True),
            "use_shadow_threshold": (self.use_shadow_threshold, False),
            "num_shadow_bounce": (self.num_shadow_bounce, 0),
            "use_trace_threshold": (self.use_trace_threshold, True),
            "num_primary_bounce": (self.num_primary_bounce, 0),
            "num_secondary_bounce": (self.num_secondary_bounce, 1),
            "use_first_splat_ray_origin": (self.use_first_splat_ray_origin, False),
        }
        for name, (value, default) in optional_v07_fields.items():
            if hasattr(native, name):
                setattr(native, name, value)
            elif value != default:
                raise NotImplementedError(
                    f"GaussianRenderCfg.{name} requires DexSim 0.7.0+."
                )
        world_config.gaussian_config = native
