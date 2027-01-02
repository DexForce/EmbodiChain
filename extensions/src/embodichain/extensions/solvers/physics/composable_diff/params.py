# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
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

"""Differentiable contact and physics parameter binder for ComposableDiff."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch

__all__ = [
    "COMPOSABLE_PARAM_KEYS",
    "ComposableParamBinder",
    "ComposableParamSpec",
]

COMPOSABLE_PARAM_KEYS: tuple[str, ...] = (
    "contact_ke",
    "contact_kd",
    "contact_kf",
    "contact_mu",
    "contact_beta",
    "gravity",
)

_AXIS_NAMES = {"x": 0, "y": 1, "z": 2}


class ComposableParamSpec:
    """Implements :class:`DifferentiableParamSpecProtocol` for composable physics."""

    def __init__(
        self,
        defaults: Mapping[str, torch.Tensor],
        *,
        worlds: int,
        device: torch.device,
        actuator_names: Sequence[str] = (),
    ) -> None:
        self._defaults = {
            k: v.detach().to(device=device, dtype=torch.float32).clone()
            for k, v in defaults.items()
        }
        self._worlds = int(worlds)
        self._device = torch.device(device)
        self._actuator_names = tuple(actuator_names)

    @property
    def actuator_names(self) -> tuple[str, ...]:
        return self._actuator_names

    def index(self, group: str, entity: str | int) -> int:
        if group not in self._defaults:
            raise KeyError(
                f"Unknown composable parameter group {group!r}; "
                f"available: {tuple(self._defaults)}."
            )
        if group == "gravity" and isinstance(entity, str):
            key = entity.lower()
            if key not in _AXIS_NAMES:
                raise KeyError(f"Unknown gravity axis {entity!r}; expected x/y/z.")
            return _AXIS_NAMES[key]
        if isinstance(entity, str):
            if entity in ("default", "global", "all", "0"):
                return 0
            raise KeyError(f"Unknown entity {entity!r} for parameter group {group!r}.")
        idx = int(entity)
        size = int(self._defaults[group].shape[0])
        if idx < 0 or idx >= size:
            raise IndexError(
                f"Index {idx} out of range for parameter group {group!r} (size {size})."
            )
        return idx

    def defaults(
        self, groups: Sequence[str], *, batched: bool = False
    ) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for g in groups:
            if g not in self._defaults:
                raise KeyError(f"Unknown composable parameter group {g!r}.")
            val = self._defaults[g].detach().clone()
            if batched:
                val = val.unsqueeze(0).expand(self._worlds, *val.shape).clone()
            out[g] = val
        return out

    def patch(
        self,
        base: Mapping[str, torch.Tensor],
        **grouped: Mapping[int, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        result: dict[str, torch.Tensor] = {k: v for k, v in base.items()}
        for group, overrides in grouped.items():
            if group not in self._defaults:
                raise KeyError(f"Unknown composable parameter group {group!r}.")
            cur = result.get(group, self._defaults[group])
            # Promote to batched (worlds, n_entries) if any override is batched.
            any_batched = any(
                t.ndim >= 1 and t.shape[0] == self._worlds and self._worlds > 1
                for t in overrides.values()
            )
            if any_batched and cur.ndim == 1:
                cur = cur.unsqueeze(0).expand(self._worlds, -1)
            cols = [cur[..., i] for i in range(cur.shape[-1])]
            for row, val in overrides.items():
                if cur.ndim == 2:
                    if val.ndim == 0:
                        cols[row] = val.expand(self._worlds)
                    elif val.ndim == 1 and val.shape[0] == 1:
                        cols[row] = val.expand(self._worlds)
                    else:
                        cols[row] = val.reshape(self._worlds)
                else:
                    cols[row] = val.reshape(())
            result[group] = torch.stack(cols, dim=-1)
        return result


class ComposableParamBinder:
    """Holds nominal differentiable contact & physics parameters."""

    def __init__(
        self,
        *,
        worlds: int,
        device: torch.device,
        contact_ke: float = 1.0e4,
        contact_kd: float = 1.0e2,
        contact_kf: float = 1.0e3,
        contact_mu: float = 0.5,
        contact_beta: float = 200.0,
        gravity: tuple[float, float, float] = (0.0, 0.0, -9.81),
        actuator_names: Sequence[str] = (),
    ) -> None:
        self._device = torch.device(device)
        self._worlds = int(worlds)
        defaults = {
            "contact_ke": torch.tensor(
                [float(contact_ke)], dtype=torch.float32, device=self._device
            ),
            "contact_kd": torch.tensor(
                [float(contact_kd)], dtype=torch.float32, device=self._device
            ),
            "contact_kf": torch.tensor(
                [float(contact_kf)], dtype=torch.float32, device=self._device
            ),
            "contact_mu": torch.tensor(
                [float(contact_mu)], dtype=torch.float32, device=self._device
            ),
            "contact_beta": torch.tensor(
                [float(contact_beta)], dtype=torch.float32, device=self._device
            ),
            "gravity": torch.tensor(
                list(gravity), dtype=torch.float32, device=self._device
            ),
        }
        self._params = {k: v.clone() for k, v in defaults.items()}
        self._spec = ComposableParamSpec(
            defaults,
            worlds=self._worlds,
            device=self._device,
            actuator_names=actuator_names,
        )

    @property
    def param_spec(self) -> ComposableParamSpec:
        return self._spec

    def parameters(self) -> dict[str, torch.Tensor]:
        return dict(self._params)

    def resolve_scalar(
        self,
        params: Mapping[str, torch.Tensor] | None,
        key: str,
    ) -> torch.Tensor:
        """Return a ``(worlds,)`` float32 differentiable tensor for ``key``."""
        if params is not None and key in params:
            val = params[key]
        else:
            val = self._params[key]
        if val.device != self._device or val.dtype != torch.float32:
            val = val.to(device=self._device, dtype=torch.float32)
        if val.ndim == 0:
            return val.unsqueeze(0).expand(self._worlds).contiguous()
        if val.ndim == 1:
            if val.shape[0] == 1:
                return val.expand(self._worlds).contiguous()
            if val.shape[0] == self._worlds:
                return val.contiguous()
            return val[:1].expand(self._worlds).contiguous()
        if val.ndim == 2 and val.shape[0] == self._worlds:
            return val[:, 0].contiguous()
        raise ValueError(
            f"Unsupported shape {tuple(val.shape)} for composable parameter {key!r}."
        )
