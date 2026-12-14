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
from dataclasses import dataclass
from typing import Any, Literal

import torch

from embodichain.utils import configclass

__all__ = [
    "DIFF_MUJOCO_PARAM_KEYS",
    "DIFF_MUJOCO_PRECISIONS",
    "DiffMuJoCoCfg",
    "DiffMuJoCoEnvMixin",
    "DiffMuJoCoParamBinding",
    "DiffPhysicsParamSpec",
]

DIFF_MUJOCO_PRECISIONS: tuple[str, ...] = ("fp64", "fp32_refined", "fp32", "mixed")
DIFF_MUJOCO_PARAM_KEYS: tuple[str, ...] = (
    "body_mass",
    "dof_damping",
    "actuator_kp",
    "actuator_kv",
    "pair_friction",
    "geom_friction",
    "pair_solref",
    "geom_solref",
)
_PAIR_WIDTH_KEYS = frozenset({"pair_friction", "pair_solref", "geom_solref"})


@dataclass(frozen=True)
class DiffPhysicsParamSpec:
    """Declarative specification for one differentiable physics parameter entity.

    Args:
        group: Physics parameter group (one of :data:`DIFF_MUJOCO_PARAM_KEYS`).
        entity: Entity name (e.g. ``"pole"``, ``"box_geom"``, ``"hinge"``) or
            zero-based integer row index inside ``group``.
        bounds: Optional ``(lower, upper)`` bounds for Grad-AdvDR or constrained
            System ID. For 2-element groups (``pair_friction``, ``pair_solref``,
            ``geom_solref``), bounds may be scalar ``(lo, hi)`` or 2-tuples
            ``((lo0, lo1), (hi0, hi1))``.
        name: Optional flat key exposed via
            :class:`DifferentiablePhysicsParamsProtocol`. Defaults to
            ``f"{group}:{entity}"``.
        batched: When ``True``, expose a per-environment ``(num_envs, ...)``
            tensor; when ``False``, share one parameter value across all envs.
    """

    group: Literal[
        "body_mass",
        "dof_damping",
        "actuator_kp",
        "actuator_kv",
        "pair_friction",
        "geom_friction",
        "pair_solref",
        "geom_solref",
    ]
    entity: str | int
    bounds: tuple[Any, Any] | None = None
    name: str | None = None
    batched: bool = True

    def __post_init__(self) -> None:
        if self.group not in DIFF_MUJOCO_PARAM_KEYS:
            raise ValueError(
                f"Unknown physics parameter group {self.group!r}; "
                f"expected one of {DIFF_MUJOCO_PARAM_KEYS}."
            )
        if isinstance(self.entity, bool) or not isinstance(self.entity, (str, int)):
            raise TypeError(
                "DiffPhysicsParamSpec.entity must be a non-empty str or int."
            )
        if isinstance(self.entity, str) and not self.entity:
            raise ValueError("DiffPhysicsParamSpec.entity cannot be empty.")
        if not isinstance(self.batched, bool):
            raise TypeError("DiffPhysicsParamSpec.batched must be bool.")
        if self.name is not None and (not isinstance(self.name, str) or not self.name):
            raise ValueError("DiffPhysicsParamSpec.name must be None or non-empty str.")
        if self.bounds is not None:
            if not isinstance(self.bounds, tuple) or len(self.bounds) != 2:
                raise ValueError(
                    "DiffPhysicsParamSpec.bounds must be a (lower, upper) 2-tuple."
                )
            lo_t = torch.as_tensor(self.bounds[0], dtype=torch.float32)
            hi_t = torch.as_tensor(self.bounds[1], dtype=torch.float32)
            if not torch.isfinite(lo_t).all() or not torch.isfinite(hi_t).all():
                raise ValueError("DiffPhysicsParamSpec.bounds must be finite.")
            if bool((lo_t > hi_t).any()):
                raise ValueError(
                    f"Lower bound exceeds upper bound for {self.resolved_name!r}."
                )

    @property
    def resolved_name(self) -> str:
        """Canonical flat parameter name used in protocol dicts."""
        return self.name if self.name is not None else f"{self.group}:{self.entity}"


@configclass
class DiffMuJoCoCfg:
    """High-level configuration for differentiable MuJoCo RL environments.

    Configures all three user-facing knobs in one place:
    - Enabling the analytic C++/CUDA MuJoCo adjoint chain (``enabled``).
    - Selecting backward gradient precision (``backward_precision``,
      ``refinement_steps``, ``check_residual``).
    - Declaring which named physics parameters receive gradients and their
      optional physical bounds (``params``, ``trainable_param_groups``).
    """

    enabled: bool = True
    backward_precision: Literal["fp64", "fp32_refined", "fp32", "mixed"] = (
        "fp32_refined"
    )
    refinement_steps: int = 1
    check_residual: bool = False
    max_contacts: int | None = None
    use_forward_cuda_graph: bool = True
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

        return MuJoCoAdjointCfg(
            enabled=self.enabled,
            precision=self.backward_precision,
            refinement_steps=self.refinement_steps,
            check_residual=self.check_residual,
            max_contacts=self.max_contacts,
            trainable_params=self.trainable_param_groups,
            params_batched=self.params_batched,
            use_forward_cuda_graph=self.use_forward_cuda_graph,
        )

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


class DiffMuJoCoParamBinding:
    """Resolve and patch named physics parameters on a DexSim functional dynamics service.

    Translates flat parameter dicts (as used by
    :class:`DifferentiablePhysicsParamsProtocol` and :class:`GradAdvDRController`)
    into non-mutating, autograd- and CUDA-Graph-safe ``param_spec.patch(...)``
    dictionaries for :class:`PureMuJoCoFunctionalDynamics`.
    """

    def __init__(
        self,
        dynamics: Any,
        cfg: DiffMuJoCoCfg,
    ) -> None:
        self._dynamics = dynamics
        self._cfg = cfg
        self._param_spec = dynamics.param_spec
        self._device = torch.device(dynamics.device)
        self._worlds = int(dynamics.worlds)

        self._specs: dict[str, DiffPhysicsParamSpec] = {}
        self._resolved_indices: dict[str, int] = {}
        for spec in cfg.params:
            row = self._param_spec.index(spec.group, spec.entity)
            name = spec.resolved_name
            self._specs[name] = spec
            self._resolved_indices[name] = row

        self._active_params: dict[str, torch.Tensor] | None = None

    @property
    def param_names(self) -> tuple[str, ...]:
        """Ordered flat names of declared differentiable physics parameters."""
        return tuple(self._specs.keys())

    def physics_param_bounds(
        self,
    ) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        """Return ``{name: (lo, hi)}`` device tensors for all bounded parameters."""
        result: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for name, spec in self._specs.items():
            if spec.bounds is None:
                continue
            lo = torch.as_tensor(
                spec.bounds[0], dtype=torch.float32, device=self._device
            )
            hi = torch.as_tensor(
                spec.bounds[1], dtype=torch.float32, device=self._device
            )
            if spec.group in _PAIR_WIDTH_KEYS:
                if lo.ndim == 0:
                    lo = lo.expand(2).clone()
                if hi.ndim == 0:
                    hi = hi.expand(2).clone()
            result[name] = (lo, hi)
        return result

    def default_physics_params(
        self,
        *,
        batched: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Return detached nominal values for every declared parameter."""
        groups_needed = tuple(dict.fromkeys(s.group for s in self._specs.values()))
        if not groups_needed:
            return {}
        defaults_by_group = self._param_spec.defaults(groups_needed, batched=False)
        out: dict[str, torch.Tensor] = {}
        for name, spec in self._specs.items():
            row = self._resolved_indices[name]
            val = defaults_by_group[spec.group][row].detach().clone()
            if batched and spec.batched:
                val = val.unsqueeze(0).expand(self._worlds, *val.shape).clone()
            out[name] = val
        return out

    def set_physics_params(
        self,
        params: Mapping[str, torch.Tensor] | None,
    ) -> None:
        """Bind active parameter tensors for subsequent simulation steps."""
        if params is None:
            self._active_params = None
            return
        validated: dict[str, torch.Tensor] = {}
        for name, tensor in params.items():
            if name not in self._specs:
                raise KeyError(
                    f"Unknown physics parameter {name!r}; declared: {self.param_names}."
                )
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(
                    f"Physics parameter {name!r} must be a torch.Tensor, "
                    f"got {type(tensor).__name__}."
                )
            if tensor.device != self._device or tensor.dtype != torch.float32:
                tensor = tensor.to(device=self._device, dtype=torch.float32)
            validated[name] = tensor
        self._active_params = validated

    def build_step_params(
        self,
        overrides: Mapping[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor] | None:
        """Assemble the DexSim ``params`` dict via out-of-place ``param_spec.patch``."""
        active = overrides if overrides is not None else self._active_params
        if not active:
            return None
        grouped: dict[str, dict[int, torch.Tensor]] = {}
        for name, tensor in active.items():
            if name not in self._specs:
                raise KeyError(
                    f"Unknown physics parameter {name!r}; declared: {self.param_names}."
                )
            spec = self._specs[name]
            row = self._resolved_indices[name]
            grouped.setdefault(spec.group, {})[row] = tensor
        # Explicit step parameters replace the entire native mapping. Patch
        # its live tensors so untouched groups and rows keep their gradients.
        return self._param_spec.patch(base=self._dynamics.parameters(), **grouped)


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
