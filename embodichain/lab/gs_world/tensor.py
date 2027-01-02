# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0
"""Environment-routed Gaussian Tensor rendering with explicit Session ownership."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from gs_world.rendering.gaussian_types import (
    BatchedGaussianPointState,
    GaussianImages,
    GaussianPointSource,
    GaussianPointState,
    GaussianPointTable,
    GaussianViews,
    RenderCapabilities,
)
from gs_world.protocols import CameraViews, RenderOptions, StateFrame

if TYPE_CHECKING:
    import torch

__all__ = [
    "GaussianPointTable",
    "GaussianPointSource",
    "GaussianPointState",
    "BatchedGaussianPointState",
    "TensorGaussianRenderer",
    "create_dexsim_renderer",
]


def _resolve_sh_degree(sh: torch.Tensor) -> int:
    if sh.ndim != 3 or sh.shape[2] != 3:
        raise ValueError(
            f"Expected SH tensor with shape [P, (d+1)^2, 3], got {tuple(sh.shape)}"
        )
    k = sh.shape[1]
    degree = int(round(k**0.5)) - 1
    if (degree + 1) ** 2 != k or not (0 <= degree <= 3):
        raise ValueError(
            f"Unsupported SH band count {k}; expected (d+1)^2 for degree d in 0..3"
        )
    return degree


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
    def capabilities(self) -> RenderCapabilities:
        """Return standard profile outputs and first-order differentiable inputs."""
        return RenderCapabilities(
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
            input_representation="gaussian_points",
            supported_camera_models=("pinhole",),
            supports_rolling_shutter=False,
            supports_deformable_refit=True,
            supports_dynamic_shadows_gi=False,
            supports_dual_seed_adjoint=False,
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
        view: StateFrame[GaussianPointState | BatchedGaussianPointState],
        cameras: GaussianViews,
        channels: Sequence[str],
        *,
        options: RenderOptions | None = None,
    ) -> StateFrame[GaussianImages]:
        """Render grouped environments and restore all original camera rows."""
        if self._closed:
            raise RuntimeError("Tensor renderer is closed")
        if options is not None:
            if not isinstance(options, RenderOptions):
                raise TypeError("options must be a RenderOptions instance or None")
            if options.spp != 1:
                raise ValueError(
                    "TensorGaussianRenderer only supports deterministic spp=1, "
                    f"got spp={options.spp}"
                )
            if options.enable_restir or options.enable_param_space_restir:
                raise ValueError(
                    "TensorGaussianRenderer does not support enable_restir or "
                    "enable_param_space_restir"
                )
            if options.adjoint_seed is not None:
                raise ValueError(
                    "TensorGaussianRenderer does not support dual-seed adjoint_seed"
                )
        if not isinstance(view, StateFrame) or not isinstance(
            view.value, (GaussianPointState, BatchedGaussianPointState)
        ):
            raise TypeError(
                "Use a StateFrame containing GaussianPointState or BatchedGaussianPointState"
            )
        if not isinstance(cameras, GaussianViews):
            raise TypeError("Expected explicit GaussianViews")
        if isinstance(cameras.cameras, CameraViews):
            if cameras.cameras.camera_model != "pinhole":
                raise ValueError(
                    "TensorGaussianRenderer only supports camera_model='pinhole', "
                    f"got {cameras.cameras.camera_model!r}"
                )
            if cameras.cameras.shutter_end_world_to_optical is not None:
                raise ValueError(
                    "TensorGaussianRenderer does not support rolling-shutter cameras"
                )
        if not channels or len(set(channels)) != len(channels):
            raise ValueError("Select nonempty, unique output channels")
        self.require(outputs=channels)
        point_state = (
            view.value.to_point_state()
            if isinstance(view.value, BatchedGaussianPointState)
            else view.value
        )
        missing = set(cameras.env_ids) - set(point_state.tables)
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
            table = point_state.tables[env]
            degree = (
                None
                if "rgb" not in channels or table.sh is None
                else _resolve_sh_degree(table.sh)
            )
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
        ids = (
            cameras.cameras.view_ids
            if cameras.cameras.view_ids is not None
            else tuple(range(len(cameras.env_ids)))
        )
        return view.with_value(
            GaussianImages(
                outputs,
                ids,
                cameras.env_ids,
                binding_identity=point_state.binding_identity,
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
        try:
            return self._session.close()
        finally:
            self._closed = True

    def memory(self) -> Mapping[str, int | None]:
        """Read native Session storage counters; Torch allocation is separate."""
        return self._session.memory()

    def __enter__(self) -> TensorGaussianRenderer:
        if self._closed:
            raise RuntimeError("Tensor renderer is closed")
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: Any,
    ) -> None:
        try:
            self.close()
        except Exception as close_error:
            if exc is not None:
                exc.add_note(
                    f"Additional error while closing TensorGaussianRenderer: {close_error!r}"
                )
                return
            raise


def create_dexsim_renderer(
    world: Any, *, profile: str = "standard", budget_bytes: int | None = None
) -> TensorGaussianRenderer:
    """Factory entry point for the ``gs_world.renderers`` ``'dexsim'`` plugin."""
    return TensorGaussianRenderer(world, profile=profile, budget_bytes=budget_bytes)
