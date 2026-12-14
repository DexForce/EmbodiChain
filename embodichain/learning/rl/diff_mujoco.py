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

"""User-facing differentiable MuJoCo configuration and parameter bindings.

Bridges EmbodiChain RL environments and trainers with DexSim's native C++/CUDA
``pure_mujoco`` analytic adjoint (``MuJoCoAdjointCfg`` and
``PureMuJoCoFunctionalDynamics``) so callers can declaratively enable:

1. The differentiable MuJoCo simulation path (without Warp tape VRAM overhead).
2. Backward gradient precision (``fp64``, ``fp32_refined``, ``fp32``, ``mixed``).
3. Named, bounded, gradient-bearing physics parameters ready for Online System
   Identification or :class:`GradAdvDRController`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import torch

from embodichain.lab._mujoco_parameters import (
    DIFF_MUJOCO_PARAM_KEYS,
    DiffMuJoCoParamBinding,
    DiffPhysicsParamSpec,
    adjoint_contacts_valid,
)
from embodichain.utils import configclass

__all__ = [
    "DIFF_MUJOCO_PARAM_KEYS",
    "DIFF_MUJOCO_PRECISIONS",
    "DiffMuJoCoCfg",
    "DiffMuJoCoEnvMixin",
    "DiffMuJoCoParamBinding",
    "DiffPhysicsParamSpec",
    "adjoint_contacts_valid",
]

DIFF_MUJOCO_PRECISIONS: tuple[str, ...] = ("fp64", "fp32_refined", "fp32", "mixed")


@configclass
class DiffMuJoCoCfg:
    """High-level configuration for differentiable MuJoCo RL environments.

    Enable the analytic CUDA adjoint with ``enabled``. Use
    ``backward_precision``, ``refinement_steps`` and ``check_residual``
    to control the backward solve. Select whole trainable groups with
    ``trainable_param_groups`` and bounded named overrides with ``params``.

    Convex Mesh Contact Differentiation (``mesh_contact_mode``):
        - ``"manifold"`` (default): Enables DexSim's single-pass closed-form
          analytic convex hull contact VJP (covering ``plane/sphere/capsule/
          cylinder/box/mesh`` vs ``mesh``, including vertex-on-face, clipped
          edge-edge, skew edge-edge, and parallel-face torque) with zero
          overhead on primitive-only scenes. MuJoCo collides all ``mjGEOM_MESH``
          geoms via their convex hulls; for non-plane mesh pairs (e.g.,
          ``box-mesh``, ``mesh-mesh``), pass
          ``dexuni_kwargs={"mujoco_options": {"enable_multiccd": True}}`` to
          ``to_dexsim_solver_cfg`` / ``to_dexsim_newton_cfg`` so MuJoCo Warp
          generates full multi-point contact manifolds.
        - ``"face_following"``: Lightweight supporting-face normal rotation VJP
          (omits clipped/skew edge-edge manifold classification).
        - ``"invalid"``: Reverts to the legacy 11-primitive-pair behavior where
          any mesh contact marks that world ``adjoint_valid=False`` (zero-seed
          safe; unaffected worlds keep finite exact gradients).

    Build-Time Static Pair Checks (``unsupported_pair_policy``):
        Controls how DexSim handles potentially colliding geom pairs outside
        the adjoint's coverage—or non-plane mesh pairs missing
        ``enable_multiccd=True``—at ``finalize()`` time: ``"warn"`` (default),
        ``"raise"``, or ``"ignore"``.
    """

    enabled: bool = True
    backward_precision: Literal["fp64", "fp32_refined", "fp32", "mixed"] = (
        "fp32_refined"
    )
    refinement_steps: int = 1
    check_residual: bool = False
    max_contacts: int | None = None
    use_forward_cuda_graph: bool = True
    # Static build-time check policy for unsupported collider pairs or mesh
    # pairs missing enable_multiccd=True ("warn" | "raise" | "ignore").
    unsupported_pair_policy: Literal["warn", "raise", "ignore"] = "warn"
    # Convex hull mesh contact VJP mode ("manifold" default enables full
    # analytic convex mesh gradients out of the box; use "face_following" for
    # lightweight face-only VJP or "invalid" for legacy 11-primitive fallback).
    mesh_contact_mode: Literal["invalid", "face_following", "manifold"] = "manifold"
    params: tuple[DiffPhysicsParamSpec, ...] = ()
    trainable_param_groups: tuple[str, ...] = ()
    params_batched: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise TypeError("DiffMuJoCoCfg.enabled must be bool.")
        if self.backward_precision not in DIFF_MUJOCO_PRECISIONS:
            raise ValueError(
                f"DiffMuJoCoCfg.backward_precision must be one of "
                f"{DIFF_MUJOCO_PRECISIONS}, got {self.backward_precision!r}."
            )
        if (
            isinstance(self.refinement_steps, bool)
            or not isinstance(self.refinement_steps, int)
            or self.refinement_steps < 0
        ):
            raise ValueError("DiffMuJoCoCfg.refinement_steps must be >= 0.")
        if not isinstance(self.check_residual, bool):
            raise TypeError("DiffMuJoCoCfg.check_residual must be bool.")
        if self.max_contacts is not None and (
            isinstance(self.max_contacts, bool)
            or not isinstance(self.max_contacts, int)
            or self.max_contacts < 1
        ):
            raise ValueError("DiffMuJoCoCfg.max_contacts must be None or >= 1.")
        if not isinstance(self.use_forward_cuda_graph, bool):
            raise TypeError("DiffMuJoCoCfg.use_forward_cuda_graph must be bool.")
        if self.unsupported_pair_policy not in ("warn", "raise", "ignore"):
            raise ValueError(
                "DiffMuJoCoCfg.unsupported_pair_policy must be one of "
                f"('warn', 'raise', 'ignore'), got {self.unsupported_pair_policy!r}."
            )
        if self.mesh_contact_mode not in ("invalid", "face_following", "manifold"):
            raise ValueError(
                "DiffMuJoCoCfg.mesh_contact_mode must be one of "
                f"('invalid', 'face_following', 'manifold'), got {self.mesh_contact_mode!r}."
            )
        if not isinstance(self.params_batched, bool):
            raise TypeError("DiffMuJoCoCfg.params_batched must be bool.")

        if isinstance(self.params, list):
            self.params = tuple(self.params)
        if not isinstance(self.params, tuple):
            raise TypeError(
                "DiffMuJoCoCfg.params must be a sequence of DiffPhysicsParamSpec."
            )
        seen_names: set[str] = set()
        for spec in self.params:
            if not isinstance(spec, DiffPhysicsParamSpec):
                raise TypeError(
                    "Every entry in DiffMuJoCoCfg.params must be a DiffPhysicsParamSpec."
                )
            if spec.resolved_name in seen_names:
                raise ValueError(
                    f"Duplicate DiffPhysicsParamSpec name {spec.resolved_name!r}."
                )
            seen_names.add(spec.resolved_name)

        if isinstance(self.trainable_param_groups, str):
            raise TypeError(
                "DiffMuJoCoCfg.trainable_param_groups must be a sequence of names, not str."
            )
        if isinstance(self.trainable_param_groups, list):
            self.trainable_param_groups = tuple(self.trainable_param_groups)
        for key in self.trainable_param_groups:
            if key not in DIFF_MUJOCO_PARAM_KEYS:
                raise ValueError(
                    f"Unknown trainable_param_groups key {key!r}; "
                    f"expected one of {DIFF_MUJOCO_PARAM_KEYS}."
                )

    @classmethod
    def for_rl(
        cls,
        *,
        params: Sequence[DiffPhysicsParamSpec] = (),
        backward_precision: Literal["fp64", "fp32_refined", "fp32", "mixed"] = (
            "fp32_refined"
        ),
        **overrides: Any,
    ) -> DiffMuJoCoCfg:
        """Recommended preset for differentiable RL (BPTT / SHAC / Grad-AdvDR)."""
        kwargs: dict[str, Any] = {
            "enabled": True,
            "backward_precision": backward_precision,
            "refinement_steps": 1 if backward_precision == "fp32_refined" else 0,
            "check_residual": False,
            "use_forward_cuda_graph": True,
            "params": tuple(params),
        }
        kwargs.update(overrides)
        return cls(**kwargs)

    @classmethod
    def for_fast_rl(
        cls,
        *,
        params: Sequence[DiffPhysicsParamSpec] = (),
        **overrides: Any,
    ) -> DiffMuJoCoCfg:
        """Peak-throughput FP32 preset for large-batch differentiable RL."""
        kwargs: dict[str, Any] = {
            "enabled": True,
            "backward_precision": "fp32",
            "refinement_steps": 0,
            "check_residual": False,
            "use_forward_cuda_graph": True,
            "params": tuple(params),
        }
        kwargs.update(overrides)
        return cls(**kwargs)

    @classmethod
    def for_verification(
        cls,
        *,
        params: Sequence[DiffPhysicsParamSpec] = (),
        **overrides: Any,
    ) -> DiffMuJoCoCfg:
        """FP64 reference preset with strict residual checks for gradient testing."""
        kwargs: dict[str, Any] = {
            "enabled": True,
            "backward_precision": "fp64",
            "refinement_steps": 0,
            "check_residual": True,
            "use_forward_cuda_graph": False,
            "params": tuple(params),
        }
        kwargs.update(overrides)
        return cls(**kwargs)

    def to_dexsim_adjoint_cfg(self) -> Any:
        """Convert to DexSim's :class:`dexsim.engine.newton_physics.MuJoCoAdjointCfg`."""
        from dexsim.engine.newton_physics import MuJoCoAdjointCfg

        kwargs: dict[str, Any] = {
            "enabled": self.enabled,
            "precision": self.backward_precision,
            "refinement_steps": self.refinement_steps,
            "check_residual": self.check_residual,
            "max_contacts": self.max_contacts,
            "trainable_params": self.trainable_param_groups,
            "params_batched": self.params_batched,
            "use_forward_cuda_graph": self.use_forward_cuda_graph,
        }
        # Forward newer DexSim adjoint options only when supported by the
        # installed DexSim wheel so older wheels degrade cleanly to masking.
        if hasattr(MuJoCoAdjointCfg, "unsupported_pair_policy"):
            kwargs["unsupported_pair_policy"] = self.unsupported_pair_policy
        if hasattr(MuJoCoAdjointCfg, "mesh_contact_mode"):
            kwargs["mesh_contact_mode"] = self.mesh_contact_mode
        return MuJoCoAdjointCfg(**kwargs)

    def to_dexsim_solver_cfg(self, **dexuni_kwargs: Any) -> Any:
        """Build a DexUni solver with aligned per-world constraint storage.

        Args:
            **dexuni_kwargs: Native solver options. For large scenes set
                ``mujoco_options["njmax"]`` to the required constraint capacity.
                Enabled adjoints round this up to a multiple of 16.

        Returns:
            A :class:`dexsim.engine.newton_physics.DexUniSolverCfg`.
        """
        from dexsim.engine.newton_physics import DexUniSolverCfg

        from embodichain.lab.sim.cfg.physics import _align_mujoco_adjoint_capacity

        solver = DexUniSolverCfg(
            adjoint=self.to_dexsim_adjoint_cfg(),
            **dexuni_kwargs,
        )
        return _align_mujoco_adjoint_capacity(solver) if self.enabled else solver

    def to_dexsim_newton_cfg(
        self,
        *,
        dt: float,
        num_substeps: int = 1,
        device: str = "cuda:0",
        dexuni_kwargs: Mapping[str, Any] | None = None,
        **newton_kwargs: Any,
    ) -> Any:
        """Build a complete :class:`dexsim.engine.newton_physics.NewtonCfg` ready to finalize."""
        from dexsim.engine.newton_physics import NewtonCfg

        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be positive and finite.")
        return NewtonCfg(
            device=device,
            dt=float(dt),
            num_substeps=int(num_substeps),
            requires_grad=bool(self.enabled),
            solver_cfg=self.to_dexsim_solver_cfg(**dict(dexuni_kwargs or {})),
            **newton_kwargs,
        )


class DiffMuJoCoEnvMixin:
    """Reusable mixin wiring :class:`DiffMuJoCoParamBinding` into an RL env.

    Subclasses attach ``self._mujoco_dynamics`` (a
    :class:`PureMuJoCoFunctionalDynamics`) and ``self._diff_mujoco_binding``
    (a :class:`DiffMuJoCoParamBinding`) during ``__init__`` via
    :meth:`_init_diff_mujoco`, automatically satisfying
    :class:`DifferentiablePhysicsParamsProtocol`.
    """

    _mujoco_dynamics: Any
    _diff_mujoco_binding: DiffMuJoCoParamBinding

    def _init_diff_mujoco(
        self,
        dynamics: Any,
        cfg: DiffMuJoCoCfg,
    ) -> None:
        self._mujoco_dynamics = dynamics
        self._diff_mujoco_binding = DiffMuJoCoParamBinding(dynamics, cfg)

    @property
    def mujoco_dynamics(self) -> Any:
        """Underlying DexSim :class:`PureMuJoCoFunctionalDynamics` service."""
        return self._mujoco_dynamics

    def physics_param_bounds(
        self,
    ) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        """Return physical bounds for bounded differentiable parameters."""
        return self._diff_mujoco_binding.physics_param_bounds()

    def default_physics_params(
        self,
        *,
        batched: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Return detached nominal tensors for all declared physics parameters."""
        return self._diff_mujoco_binding.default_physics_params(batched=batched)

    def set_physics_params(
        self,
        params: Mapping[str, torch.Tensor] | None,
    ) -> None:
        """Bind active differentiable physics parameters for subsequent steps."""
        self._diff_mujoco_binding.set_physics_params(params)

    def step_differentiable_mujoco(
        self,
        mj_state: torch.Tensor,
        target: torch.Tensor | None = None,
        *,
        wrench: torch.Tensor | None = None,
        params: Mapping[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, Any]:
        """Advance one MuJoCo substep with active bound physics parameters."""
        step_params = self._diff_mujoco_binding.build_step_params(params)
        return self._mujoco_dynamics.step_mujoco(
            mj_state,
            target=target,
            wrench=wrench,
            params=step_params,
        )
