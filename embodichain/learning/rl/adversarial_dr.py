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

"""Gradient-based Adversarial Domain Randomization (Grad-AdvDR).

Implements first-order minimax domain randomization over bounded differentiable
physics parameters by reusing the analytic parameter gradients ``d(loss)/d(phi)``
computed alongside the policy backward pass.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Literal

import torch

from embodichain.learning.rl.env import DifferentiablePhysicsParamsProtocol
from embodichain.utils import configclass

__all__ = ["AdversarialDRCfg", "GradAdvDRController"]


@configclass
class AdversarialDRCfg:
    """Configuration for gradient-based adversarial domain randomization.

    Partition the ``num_envs`` parallel environments into an adversarial cohort
    (first ``adv_frac`` fraction) that performs projected gradient ascent on the
    policy loss ``L(theta, phi)`` within physical bounds ``[phi_min, phi_max]``,
    and a uniform anchor cohort (remaining environments) refreshed uniformly on
    every update to prevent catastrophic forgetting.
    """

    enabled: bool = True
    adv_frac: float = 0.5
    adv_alpha: float = 0.10
    adv_warmup_updates: int = 40
    adv_interval: int = 2
    adv_reseed_every_adv: int = 4
    adv_reseed_frac: float = 0.25
    update_mode: Literal["sign", "normalized"] = "sign"
    grad_eps: float = 1.0e-8
    seed: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise TypeError("AdversarialDRCfg.enabled must be bool.")
        if (
            isinstance(self.adv_frac, bool)
            or not isinstance(self.adv_frac, (int, float))
            or not math.isfinite(self.adv_frac)
            or not 0.0 < float(self.adv_frac) <= 1.0
        ):
            raise ValueError("AdversarialDRCfg.adv_frac must be in (0, 1].")
        if (
            isinstance(self.adv_alpha, bool)
            or not isinstance(self.adv_alpha, (int, float))
            or not math.isfinite(self.adv_alpha)
            or float(self.adv_alpha) <= 0.0
        ):
            raise ValueError("AdversarialDRCfg.adv_alpha must be positive and finite.")
        if (
            isinstance(self.adv_warmup_updates, bool)
            or not isinstance(self.adv_warmup_updates, int)
            or self.adv_warmup_updates < 0
        ):
            raise ValueError("AdversarialDRCfg.adv_warmup_updates must be >= 0.")
        if (
            isinstance(self.adv_interval, bool)
            or not isinstance(self.adv_interval, int)
            or self.adv_interval < 1
        ):
            raise ValueError("AdversarialDRCfg.adv_interval must be >= 1.")
        if (
            isinstance(self.adv_reseed_every_adv, bool)
            or not isinstance(self.adv_reseed_every_adv, int)
            or self.adv_reseed_every_adv < 0
        ):
            raise ValueError("AdversarialDRCfg.adv_reseed_every_adv must be >= 0.")
        if (
            isinstance(self.adv_reseed_frac, bool)
            or not isinstance(self.adv_reseed_frac, (int, float))
            or not math.isfinite(self.adv_reseed_frac)
            or not 0.0 < float(self.adv_reseed_frac) <= 1.0
        ):
            raise ValueError("AdversarialDRCfg.adv_reseed_frac must be in (0, 1].")
        if self.update_mode not in ("sign", "normalized"):
            raise ValueError(
                "AdversarialDRCfg.update_mode must be 'sign' or 'normalized'."
            )
        if (
            isinstance(self.grad_eps, bool)
            or not isinstance(self.grad_eps, (int, float))
            or not math.isfinite(self.grad_eps)
            or float(self.grad_eps) < 0.0
        ):
            raise ValueError(
                "AdversarialDRCfg.grad_eps must be finite and non-negative."
            )
        if self.seed is not None and (
            isinstance(self.seed, bool) or not isinstance(self.seed, int)
        ):
            raise TypeError("AdversarialDRCfg.seed must be an int or None.")


class GradAdvDRController:
    """Orthogonal minimax controller for bounded differentiable physics params.

    Designed to wrap any :class:`DifferentiableTrainer` update (regardless of
    the active :class:`BPTTStrategy`) via :meth:`before_update` and
    :meth:`after_update`.
    """

    def __init__(
        self,
        cfg: AdversarialDRCfg,
        env: DifferentiablePhysicsParamsProtocol,
    ) -> None:
        if not isinstance(cfg, AdversarialDRCfg):
            raise TypeError("cfg must be an AdversarialDRCfg instance.")
        if not isinstance(env, DifferentiablePhysicsParamsProtocol):
            raise TypeError(
                "GradAdvDRController requires an environment implementing "
                "DifferentiablePhysicsParamsProtocol."
            )

        self.cfg = cfg
        self.env = env
        self.num_envs = int(env.num_envs)
        self.device = torch.device(env.device)
        self.n_adv = max(1, min(self.num_envs, round(self.num_envs * cfg.adv_frac)))

        bounds = env.physics_param_bounds()
        defaults = env.default_physics_params(batched=True)
        if not bounds:
            raise ValueError(
                "Environment returned empty physics_param_bounds(); "
                "GradAdvDRController requires at least one bounded parameter."
            )

        self._keys: tuple[str, ...] = tuple(bounds.keys())
        self._lo: dict[str, torch.Tensor] = {}
        self._hi: dict[str, torch.Tensor] = {}
        self._span: dict[str, torch.Tensor] = {}
        self._shapes: dict[str, tuple[int, ...]] = {}

        for key in self._keys:
            if key not in defaults:
                raise KeyError(
                    f"Bounded parameter {key!r} is missing from "
                    "env.default_physics_params(batched=True)."
                )
            ref = defaults[key]
            if (
                not isinstance(ref, torch.Tensor)
                or ref.ndim < 1
                or ref.shape[0] != self.num_envs
            ):
                raise ValueError(
                    f"default_physics_params()[{key!r}] must be a tensor with "
                    f"leading dimension num_envs={self.num_envs}, got "
                    f"{tuple(ref.shape) if isinstance(ref, torch.Tensor) else type(ref).__name__}."
                )
            trailing_shape = tuple(ref.shape[1:])
            self._shapes[key] = trailing_shape

            raw_lo, raw_hi = bounds[key]
            lo = torch.as_tensor(raw_lo, dtype=torch.float32, device=self.device)
            hi = torch.as_tensor(raw_hi, dtype=torch.float32, device=self.device)
            if lo.ndim == 0:
                lo = lo.expand(trailing_shape) if trailing_shape else lo
            if hi.ndim == 0:
                hi = hi.expand(trailing_shape) if trailing_shape else hi
            if tuple(lo.shape) != trailing_shape or tuple(hi.shape) != trailing_shape:
                raise ValueError(
                    f"Bounds for {key!r} must broadcast to trailing shape "
                    f"{trailing_shape}, got lo={tuple(lo.shape)}, hi={tuple(hi.shape)}."
                )
            if not torch.isfinite(lo).all() or not torch.isfinite(hi).all():
                raise ValueError(f"Bounds for {key!r} must be finite.")
            if bool((lo > hi).any()):
                raise ValueError(f"Lower bound exceeds upper bound for {key!r}.")

            self._lo[key] = lo.unsqueeze(0).contiguous()
            self._hi[key] = hi.unsqueeze(0).contiguous()
            self._span[key] = (self._hi[key] - self._lo[key]).contiguous()

        self._generator: torch.Generator | None = None
        if cfg.seed is not None:
            self._generator = torch.Generator(device=self.device)
            self._generator.manual_seed(int(cfg.seed))

        self._phi: dict[str, torch.Tensor] = {
            key: self._sample_uniform(key, self.num_envs) for key in self._keys
        }
        self._active_leaves: dict[str, torch.Tensor] | None = None
        self.adv_steps_taken: int = 0

    @property
    def param_names(self) -> tuple[str, ...]:
        """Ordered names of the bounded parameters controlled by Grad-AdvDR."""
        return self._keys

    def current_params(self) -> dict[str, torch.Tensor]:
        """Return detached clones of the current per-environment parameter batch."""
        return {key: val.detach().clone() for key, val in self._phi.items()}

    def _sample_uniform(self, key: str, count: int) -> torch.Tensor:
        shape = (count, *self._shapes[key])
        u = torch.rand(
            shape,
            dtype=torch.float32,
            device=self.device,
            generator=self._generator,
        )
        return self._lo[key] + u * self._span[key]

    def before_update(self, update_index: int) -> None:
        """Sample anchor worlds and bind leaf tensors before a policy update."""
        if not self.cfg.enabled:
            self._active_leaves = None
            self.env.set_physics_params(None)
            return

        if update_index < self.cfg.adv_warmup_updates:
            for key in self._keys:
                self._phi[key] = self._sample_uniform(key, self.num_envs)
            self._active_leaves = None
            self.env.set_physics_params(
                {key: val.detach() for key, val in self._phi.items()}
            )
            return

        if self.n_adv < self.num_envs:
            anchor_count = self.num_envs - self.n_adv
            for key in self._keys:
                self._phi[key][self.n_adv :] = self._sample_uniform(key, anchor_count)

        if (update_index - self.cfg.adv_warmup_updates) % self.cfg.adv_interval == 0:
            leaves = {
                key: val.detach().clone().requires_grad_(True)
                for key, val in self._phi.items()
            }
            self._active_leaves = leaves
            self.env.set_physics_params(leaves)
        else:
            self._active_leaves = None
            self.env.set_physics_params(
                {key: val.detach() for key, val in self._phi.items()}
            )

    def active_grad_tensors(self) -> tuple[torch.Tensor, ...]:
        """Return active gradient-bearing physics leaves bound for this update."""
        if not self._active_leaves:
            return ()
        return tuple(
            leaf for leaf in self._active_leaves.values() if leaf.requires_grad
        )

    def cancel_update(self) -> None:
        """Release unfinished gradient bindings without applying an ascent step."""
        self._active_leaves = None
        self.env.set_physics_params(None)

    def after_update(
        self,
        update_index: int,
        metrics: Mapping[str, float],
    ) -> dict[str, float]:
        """Apply projected adversarial ascent using accumulated ``phi.grad``."""
        del update_index
        if not self.cfg.enabled:
            return {}

        skipped = float(metrics.get("skipped_update", 0.0)) > 0.0
        leaves = self._active_leaves
        self._active_leaves = None

        stepped = False
        if leaves is not None and not skipped:
            with torch.no_grad():
                for key in self._keys:
                    grad_phi = leaves[key].grad
                    if grad_phi is None:
                        continue
                    g_adv = grad_phi[: self.n_adv]
                    valid = torch.isfinite(g_adv) & (g_adv.abs() > self.cfg.grad_eps)
                    if not bool(valid.any()):
                        continue
                    if self.cfg.update_mode == "sign":
                        step_dir = torch.where(
                            valid, torch.sign(g_adv), torch.zeros_like(g_adv)
                        )
                    else:
                        rms = torch.sqrt(g_adv[valid].square().mean()).clamp_min(
                            max(self.cfg.grad_eps, 1.0e-12)
                        )
                        step_dir = torch.where(
                            valid,
                            (g_adv / rms).clamp(-1.0, 1.0),
                            torch.zeros_like(g_adv),
                        )
                    updated = (
                        self._phi[key][: self.n_adv]
                        + float(self.cfg.adv_alpha) * self._span[key] * step_dir
                    ).clamp(self._lo[key], self._hi[key])
                    self._phi[key][: self.n_adv] = updated
                    stepped = True

                if stepped:
                    self.adv_steps_taken += 1
                    if (
                        self.cfg.adv_reseed_every_adv > 0
                        and self.adv_steps_taken % self.cfg.adv_reseed_every_adv == 0
                    ):
                        n_reseed = max(
                            1,
                            min(
                                self.n_adv,
                                round(self.n_adv * self.cfg.adv_reseed_frac),
                            ),
                        )
                        perm = torch.randperm(
                            self.n_adv,
                            device=self.device,
                            generator=self._generator,
                        )
                        reseed_idx = perm[:n_reseed]
                        for key in self._keys:
                            self._phi[key][reseed_idx] = self._sample_uniform(
                                key, n_reseed
                            )

        # Always release leaf autograd graphs immediately after the update.
        self.env.set_physics_params(
            {key: val.detach() for key, val in self._phi.items()}
        )

        telemetry: dict[str, float] = {
            "adv_dr/steps_taken": float(self.adv_steps_taken),
            "adv_dr/stepped": 1.0 if stepped else 0.0,
        }
        with torch.no_grad():
            for key in self._keys:
                adv_flat = self._phi[key][: self.n_adv].reshape(-1).to(torch.float32)
                telemetry[f"adv_dr/{key}/mean"] = float(adv_flat.mean().item())
                telemetry[f"adv_dr/{key}/q25"] = float(
                    torch.quantile(adv_flat, 0.25).item()
                )
                telemetry[f"adv_dr/{key}/q75"] = float(
                    torch.quantile(adv_flat, 0.75).item()
                )
        return telemetry

    def state_dict(self) -> dict[str, Any]:
        """Serialize controller state for checkpointing."""
        state: dict[str, Any] = {
            "adv_steps_taken": int(self.adv_steps_taken),
            "phi": {key: val.detach().cpu().clone() for key, val in self._phi.items()},
        }
        if self._generator is not None:
            state["rng_state"] = self._generator.get_state().cpu().clone()
        return state

    def _decode_state(
        self, state: Mapping[str, Any]
    ) -> tuple[int, dict[str, torch.Tensor], torch.Generator | None]:
        """Build a candidate controller state without mutating any live object."""
        required = {"adv_steps_taken", "phi"}
        if self._generator is not None:
            required.add("rng_state")
        if not isinstance(state, Mapping) or set(state) != required:
            raise ValueError(
                f"Invalid adversarial_dr fields, expected {sorted(required)}."
            )
        steps = state["adv_steps_taken"]
        if type(steps) is not int or steps < 0:
            raise ValueError("Invalid adversarial_dr adv_steps_taken.")
        saved = state["phi"]
        if not isinstance(saved, Mapping) or set(saved) != set(self._keys):
            raise ValueError("Incompatible adversarial_dr parameter names.")
        phi = {}
        for key in self._keys:
            value = saved[key]
            expected = (self.num_envs, *self._shapes[key])
            if (
                not isinstance(value, torch.Tensor)
                or value.dtype != torch.float32
                or value.shape != expected
            ):
                raise ValueError(
                    f"Checkpoint shape or dtype mismatch for adversarial param {key!r}, "
                    f"expected float32 {expected}."
                )
            tensor = value.detach().to(self.device, copy=True)
            if not bool(
                (
                    torch.isfinite(tensor)
                    & (tensor >= self._lo[key])
                    & (tensor <= self._hi[key])
                ).all()
            ):
                raise ValueError(f"Invalid adversarial_dr value for {key!r}.")
            phi[key] = tensor
        generator = None
        if self._generator is not None:
            rng = state["rng_state"]
            if (
                not isinstance(rng, torch.Tensor)
                or rng.dtype != torch.uint8
                or rng.ndim != 1
            ):
                raise ValueError("Invalid adversarial_dr rng_state.")
            generator = torch.Generator(device=self.device)
            try:
                # CUDA generators also expect serialized states on CPU.
                generator.set_state(rng.cpu())
            except RuntimeError as exc:
                raise ValueError("Invalid adversarial_dr rng_state.") from exc
        return steps, phi, generator

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Validate and restore the complete controller state."""
        self.adv_steps_taken, self._phi, self._generator = self._decode_state(state)
        self._active_leaves = None
        if self.cfg.enabled:
            self.env.set_physics_params(
                {key: val.detach() for key, val in self._phi.items()}
            )
