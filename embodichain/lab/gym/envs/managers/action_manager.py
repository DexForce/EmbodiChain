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

"""Ordered flat policy-action processing and application."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable
from dataclasses import replace
from functools import cached_property
import inspect
from typing import TYPE_CHECKING, ClassVar, Sequence

import gymnasium as gym
import numpy as np
from prettytable import PrettyTable
import torch

from embodichain.utils import logger
from embodichain.utils.string import string_to_callable

from .action_types import ActionDescriptor, ActionTermDescriptor, ActionTrace
from .cfg import ActionTermCfg
from .manager_base import Functor, ManagerBase

if TYPE_CHECKING:
    from embodichain.lab.gym.envs import EmbodiedEnv

__all__ = ["ActionManager", "ActionTerm"]


class ActionTerm(Functor):
    """Base class for one independently processed and applied action slice.

    ``contract_id`` identifies the stable action semantics; subclasses may
    change implementation without changing that public contract.
    """

    contract_id: ClassVar[str | None] = None
    requires_substep_update: ClassVar[bool] = False

    def __init__(self, cfg: ActionTermCfg, env: EmbodiedEnv):
        """Initialize an action term.

        Args:
            cfg: Term configuration.
            env: Owning embodied environment.
        """
        super().__init__(cfg, env)

    def resolved_contract_id(self) -> str | None:
        """Return the configured contract or the implementation's stable ID.

        Raises:
            ValueError: If a configured contract differs from the implementation
                contract declared by the action class.
        """
        implementation_contract = type(self).contract_id
        if (
            self.cfg.contract is not None
            and self.cfg.contract != implementation_contract
        ):
            raise ValueError(
                f"Configured contract {self.cfg.contract!r} does not match "
                f"{type(self).__name__} contract {implementation_contract!r}."
            )
        return self.cfg.contract or self.contract_id

    def update_substep(self) -> None:
        """Refresh a processed command from current physical state."""

    def process_joint_targets(self, qpos: torch.Tensor) -> None:
        """Process full-joint expert targets through this term's controller.

        Args:
            qpos: Full robot joint targets, shaped ``(num_envs, dof)``.

        Raises:
            NotImplementedError: If the term has no expert-target conversion.
        """
        raise NotImplementedError(
            f"{type(self).__name__} cannot process joint targets."
        )

    @property
    @abstractmethod
    def action_dim(self) -> int:
        """Number of raw policy-action dimensions owned by the term."""
        ...

    @property
    @abstractmethod
    def action_space(self) -> gym.spaces.Box:
        """Raw policy-action bounds for this term."""
        ...

    @property
    @abstractmethod
    def raw_actions(self) -> torch.Tensor:
        """Current raw policy-action rows."""
        ...

    @property
    @abstractmethod
    def processed_actions(self) -> torch.Tensor:
        """Current term-owned processed command rows."""
        ...

    @property
    @abstractmethod
    def command_type(self) -> str:
        """Controller command or resource type written by the term."""
        ...

    @property
    @abstractmethod
    def controlled_joint_ids(self) -> tuple[int, ...]:
        """Ordered robot joint IDs owned by the term."""
        ...

    @property
    @abstractmethod
    def descriptor(self) -> ActionTermDescriptor:
        """Describe the raw policy-action representation."""
        ...

    @abstractmethod
    def process_actions(self, actions: torch.Tensor) -> None:
        """Process one manager-owned raw action slice."""
        ...

    @abstractmethod
    def apply_actions(self) -> None:
        """Apply the latest processed command to the owned resource."""
        ...


class ActionManager(ManagerBase):
    """Split one flat policy action across independently applied terms."""

    def __init__(self, cfg: object, env: EmbodiedEnv):
        """Initialize action terms, their slices, and manager-owned history.

        Args:
            cfg: Mapping or component object containing `ActionTermCfg` values.
            env: Owning embodied environment.
        """
        self._term_names: list[str] = []
        self._terms: dict[str, ActionTerm] = {}
        self._slices: dict[str, slice] = {}
        self._descriptors: tuple[ActionDescriptor, ...] = ()
        super().__init__(cfg, env)
        self._action = torch.zeros(
            (env.num_envs, self.total_action_dim),
            dtype=torch.float32,
            device=env.device,
        )
        self._previous_action = torch.zeros_like(self._action)
        self._substep_terms = tuple(
            term for term in self._terms.values() if term.requires_substep_update
        )
        self._substep_active_mask: torch.Tensor | None = None
        self._snapshot_joint_indices: dict[
            tuple[str, str], tuple[tuple[int, ...], torch.Tensor]
        ] = {}

    def __str__(self) -> str:
        """Return a table describing the ordered flat action layout."""
        table = PrettyTable()
        table.title = f"Active Action Terms (shape: {self.total_action_dim})"
        table.field_names = ["Index", "Name", "Slice", "Dimension", "Command"]
        table.align["Name"] = "l"
        table.align["Dimension"] = "r"
        for index, name in enumerate(self._term_names):
            term = self._terms[name]
            term_slice = self._slices[name]
            table.add_row(
                [
                    index,
                    name,
                    f"[{term_slice.start}:{term_slice.stop}]",
                    term.action_dim,
                    term.command_type,
                ]
            )
        return f"<ActionManager> contains {len(self._term_names)} active term(s).\n{table}\n"

    @property
    def active_functors(self) -> list[str]:
        """Return active term names in flat policy order."""
        return list(self._term_names)

    @property
    def total_action_dim(self) -> int:
        """Return the width of the complete flat policy action."""
        return sum(term.action_dim for term in self._terms.values())

    @property
    def action(self) -> torch.Tensor:
        """Return current complete raw policy actions."""
        return self._action

    @property
    def previous_action(self) -> torch.Tensor:
        """Return previous complete raw policy actions."""
        return self._previous_action

    def get_substep_callback(self, num_substeps: int) -> Callable[[float], None] | None:
        """Create action refresh scheduling for one control interval.

        Args:
            num_substeps: Positive number of physics steps in the interval.

        Returns:
            An after-substep callback, or None when no refresh is needed.
            The initial command must already be applied; the callback refreshes
            only when another physics step remains.

        Raises:
            ValueError: If num_substeps is less than one.
        """
        if num_substeps < 1:
            raise ValueError(f"Expected positive num_substeps, found {num_substeps}.")
        if not self._substep_terms or num_substeps == 1:
            return None
        remaining = num_substeps

        def refresh_actions(dt: float) -> None:
            nonlocal remaining
            del dt
            remaining -= 1
            if remaining <= 0:
                return
            for term in self._substep_terms:
                term.update_substep()
            if self._substep_active_mask is not None:
                self.mask_inactive(self._substep_active_mask)
            for term in self._substep_terms:
                term.apply_actions()

        return refresh_actions

    def process_joint_targets(self, qpos: torch.Tensor) -> None:
        """Process expert targets while preserving exact FK target poses.

        Args:
            qpos: Finite full-joint position targets on the environment device.
        """
        expected = self._env.robot.get_qpos().shape
        if (
            not isinstance(qpos, torch.Tensor)
            or not qpos.is_floating_point()
            or qpos.shape != expected
            or qpos.device != torch.device(self._env.device)
            or not bool(torch.isfinite(qpos).all())
        ):
            raise ValueError(
                f"Expected finite joint targets with shape {expected} on {self._env.device}."
            )

        self._previous_action.copy_(self._action)
        self._substep_active_mask = None
        for term in self._terms.values():
            term.process_joint_targets(qpos)
        self._action.copy_(
            torch.cat([term.raw_actions for term in self._terms.values()], dim=-1)
        )

    @property
    def descriptors(self) -> tuple[ActionDescriptor, ...]:
        """Return ordered action-term descriptors bound to flat slices."""
        return self._descriptors

    def action_trace(
        self, executed: dict[str, torch.Tensor] | None = None
    ) -> ActionTrace:
        """Return a snapshot of requested, processed, and executed commands.

        Args:
            executed: Optional term-keyed command snapshot captured at the
                controller boundary. When omitted, the processed term values
                are used as the best available command representation.

        Returns:
            An independently owned :class:`ActionTrace`.
        """
        processed = {name: term.processed_actions for name, term in self._terms.items()}
        command_types = tuple(term.command_type for term in self._terms.values())
        controlled_joint_ids = tuple(
            tuple(int(index) for index in term.controlled_joint_ids)
            for term in self._terms.values()
        )
        return ActionTrace(
            requested=self._action,
            processed=processed,
            executed=processed if executed is None else executed,
            command_types=command_types,
            controlled_joint_ids=controlled_joint_ids,
        )

    @cached_property
    def single_action_space(self) -> gym.spaces.Box:
        """Return concatenated raw action bounds in term order."""
        if not self._terms:
            return gym.spaces.Box(
                low=np.empty((0,), dtype=np.float32),
                high=np.empty((0,), dtype=np.float32),
                dtype=np.float32,
            )
        lows = [
            np.asarray(term.action_space.low, dtype=np.float32)
            for term in self._terms.values()
        ]
        highs = [
            np.asarray(term.action_space.high, dtype=np.float32)
            for term in self._terms.values()
        ]
        return gym.spaces.Box(
            low=np.concatenate(lows),
            high=np.concatenate(highs),
            dtype=np.float32,
        )

    @cached_property
    def _calibrated_request_layout(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Map flat absolute requests to encoder columns without caching row limits."""
        columns = [
            i for term in self._terms.values() for i in term.controlled_joint_ids
        ]

        def parameter(name: str, default: float) -> torch.Tensor:
            return torch.cat(
                [
                    torch.as_tensor(
                        desc.term.metadata.get(name, default), dtype=self._action.dtype
                    ).expand(desc.term.action_dim)
                    for desc in self._descriptors
                ]
            ).to(self._action.device)

        return (
            torch.tensor(columns, device=self._action.device, dtype=torch.long),
            parameter("scale", 1.0),
            parameter("offset", 0.0),
        )

    def _validate_calibrated_request(self, action: torch.Tensor) -> None:
        """Check raw requests in encoder space before recording or processing them."""
        columns, scale, offset = self._calibrated_request_layout
        limits = self._env.calibration.encoder_limits.index_select(1, columns)
        encoder = action.to(self._action) * scale + offset
        low, high = limits.unbind(-1)
        if not (torch.isfinite(encoder) & (encoder >= low) & (encoder <= high)).all():
            raise ValueError(
                "Policy rollout actions must remain within live encoder bounds."
            )

    def process_action(self, action: torch.Tensor) -> None:
        """Validate, store, and distribute one complete flat policy action.

        Args:
            action: Floating tensor with shape `(num_envs, total_action_dim)`.

        Raises:
            TypeError: If the action is not a floating tensor.
            ValueError: If shape or device does not match the environment.
        """
        if not isinstance(action, torch.Tensor):
            raise TypeError(
                "ActionManager expects one flat torch.Tensor policy action."
            )
        expected = (self._env.num_envs, self.total_action_dim)
        if tuple(action.shape) != expected:
            raise ValueError(
                f"Expected action shape {expected}, got {tuple(action.shape)}."
            )
        if not action.is_floating_point():
            raise TypeError("Policy action must use a floating dtype.")
        expected_device = torch.device(self._env.device)
        if action.device != expected_device:
            raise ValueError(
                f"Policy action must be on {expected_device}, got {action.device}."
            )

        self._previous_action.copy_(self._action)
        self._substep_active_mask = None
        self._action.copy_(action)
        for name, term in self._terms.items():
            term.process_actions(self._action[:, self._slices[name]])

    def apply_action(self) -> None:
        """Apply every processed term command in configuration order."""
        if getattr(self._env, "calibration", None) is not None:
            self._env.calibration.command(self._processed_qpos())
            return
        for term in self._terms.values():
            term.apply_actions()

    def _processed_qpos(self) -> torch.Tensor:
        """Return the controller qpos layout represented by processed terms.

        This private snapshot is used by the legacy joint-position dataset
        recorder when a flat policy action (for example EEF plus gripper) is
        applied through the manager.  It keeps the recorder's default schema
        in active-joint order without exposing the removed pre/post protocol.
        """
        qpos = self._env.robot.get_qpos().clone()
        for name, term in self._terms.items():
            if term.command_type != "qpos":
                raise ValueError(
                    "Default joint-position dataset recording requires every "
                    "action term to produce qpos commands; declare a policy "
                    "action_contract for non-qpos actions."
                )
            columns = self._snapshot_columns(("term", name), term.controlled_joint_ids)
            qpos[:, columns] = term.processed_actions
        columns = self._snapshot_columns(("active", ""), self._env.active_joint_ids)
        return qpos[:, columns]

    def _snapshot_columns(
        self, key: tuple[str, str], values: Sequence[int] | torch.Tensor
    ) -> torch.Tensor:
        """Reuse device selectors while retaining live host selection changes."""
        if isinstance(values, torch.Tensor):
            return values.to(device=self._action.device, dtype=torch.long)
        indices = tuple(int(index) for index in values)
        cached = self._snapshot_joint_indices.get(key)
        if cached is None or cached[0] != indices:
            cached = (
                indices,
                torch.tensor(indices, device=self._action.device, dtype=torch.long),
            )
            self._snapshot_joint_indices[key] = cached
        return cached[1]

    def mask_inactive(self, active_mask: torch.Tensor) -> None:
        """Replace inactive vector rows with resource-safe commands.

        Position terms hold measured selected-joint positions. Velocity and
        effort terms use zero commands. This is used by sticky vectorized demo
        execution after term processing and before application.

        Args:
            active_mask: Boolean tensor of shape ``(num_envs,)`` on the
                environment device. ``True`` rows retain processed commands.

        Raises:
            TypeError: If the mask is not boolean.
            ValueError: If mask or processed-command layout is invalid.
            RuntimeError: If a resource type has no defined safe inactive value.
        """
        if not isinstance(active_mask, torch.Tensor) or active_mask.dtype != torch.bool:
            raise TypeError("active_mask must be a boolean torch.Tensor.")
        expected = (self._env.num_envs,)
        if tuple(active_mask.shape) != expected:
            raise ValueError(
                f"Expected active_mask shape {expected}, got {tuple(active_mask.shape)}."
            )
        expected_device = torch.device(self._env.device)
        if active_mask.device != expected_device:
            raise ValueError(
                f"active_mask must be on {expected_device}, got {active_mask.device}."
            )
        self._substep_active_mask = active_mask.clone()

        measured_qpos: torch.Tensor | None = None
        for name, term in self._terms.items():
            joint_ids = list(term.controlled_joint_ids)
            processed = term.processed_actions
            expected_processed = (self._env.num_envs, len(joint_ids))
            if tuple(processed.shape) != expected_processed:
                raise ValueError(
                    f"Action term {name!r} processed command must have shape "
                    f"{expected_processed}, got {tuple(processed.shape)}."
                )
            if term.command_type == "qpos":
                if measured_qpos is None:
                    measured_qpos = self._env.robot.get_qpos()
                replacement = measured_qpos[:, joint_ids]
            elif term.command_type in {"qvel", "qf"}:
                replacement = torch.zeros_like(processed)
            else:
                raise RuntimeError(
                    f"Action term {name!r} command type {term.command_type!r} "
                    "does not define an inactive-row safety command."
                )
            processed.copy_(torch.where(active_mask[:, None], processed, replacement))

    def reset(
        self, env_ids: list[int] | torch.Tensor | None = None
    ) -> dict[str, float]:
        """Reset manager and term state for selected environments.

        Args:
            env_ids: Selected rows. `None` resets every row.

        Returns:
            Empty diagnostic mapping.
        """
        ids = slice(None) if env_ids is None else env_ids
        self._action[ids] = 0
        self._previous_action[ids] = 0
        if self._substep_active_mask is not None:
            self._substep_active_mask[ids] = True
        for term in self._terms.values():
            term.reset(env_ids=env_ids)
        return {}

    def get_term(self, name: str) -> ActionTerm:
        """Return one configured term by name."""
        return self._terms[name]

    def get_term_by_contract(self, contract_id: str) -> ActionTerm:
        """Return the unique action term implementing a semantic contract.

        Args:
            contract_id: Versioned implementation-independent contract ID.

        Raises:
            KeyError: If no term implements ``contract_id``.
            ValueError: If multiple terms implement the same contract.
        """
        matches = [
            descriptor.name
            for descriptor in self._descriptors
            if descriptor.term.contract == contract_id
        ]
        if not matches:
            raise KeyError(f"No action term implements contract {contract_id!r}.")
        if len(matches) != 1:
            raise ValueError(
                f"Action contract {contract_id!r} is implemented by multiple "
                f"terms: {matches}."
            )
        return self._terms[matches[0]]

    def _prepare_functors(self) -> None:
        """Resolve action term classes and bind ordered slices/descriptors."""
        cfg_items = (
            self.cfg.items()
            if isinstance(self.cfg, dict)
            else self.cfg.__dict__.items()
        )
        descriptors: list[ActionDescriptor] = []
        owners: dict[tuple[str, int], tuple[str, str]] = {}
        offset = 0

        for term_name, term_cfg in cfg_items:
            if term_cfg is None:
                continue
            if not isinstance(term_cfg, ActionTermCfg):
                raise TypeError(
                    f"Configuration for action term {term_name!r} must be ActionTermCfg, "
                    f"got {type(term_cfg).__name__}."
                )
            if isinstance(term_cfg.func, str):
                term_cfg.func = string_to_callable(term_cfg.func)
            if not inspect.isclass(term_cfg.func) or not issubclass(
                term_cfg.func, ActionTerm
            ):
                raise TypeError(
                    f"Action term {term_name!r} must resolve to an ActionTerm class."
                )

            implementation_contract = term_cfg.func.contract_id
            if (
                getattr(self._env, "calibration", None) is not None
                and implementation_contract != "joint_position.absolute@1"
            ):
                raise ValueError(
                    "Calibrated control requires absolute joint position terms"
                )
            if (
                term_cfg.contract is not None
                and term_cfg.contract != implementation_contract
            ):
                raise ValueError(
                    f"Action term {term_name!r} configured contract "
                    f"{term_cfg.contract!r} does not match implementation "
                    f"{term_cfg.func.__name__} contract "
                    f"{implementation_contract!r}."
                )

            self._process_functor_cfg_at_play(term_name, term_cfg)
            term = term_cfg.func
            if not isinstance(term, ActionTerm):
                raise TypeError(
                    f"Action term {term_name!r} did not initialize correctly."
                )
            if term.action_dim <= 0:
                raise ValueError(
                    f"Action term {term_name!r} must own at least one dimension."
                )
            if not isinstance(
                term.action_space, gym.spaces.Box
            ) or term.action_space.shape != (term.action_dim,):
                raise ValueError(
                    f"Action term {term_name!r} must expose a Box with shape "
                    f"({term.action_dim},)."
                )

            start = offset
            stop = start + term.action_dim
            self._term_names.append(term_name)
            self._terms[term_name] = term
            self._slices[term_name] = slice(start, stop)
            descriptor = term.descriptor
            contract_id = term.resolved_contract_id()
            if contract_id is not None:
                if descriptor.contract not in {None, contract_id}:
                    raise ValueError(
                        f"Action term {term_name!r} descriptor contract "
                        f"{descriptor.contract!r} does not match "
                        f"{contract_id!r}."
                    )
                if descriptor.contract is None:
                    descriptor = replace(descriptor, contract=contract_id)
            descriptors.append(ActionDescriptor(term_name, start, stop, descriptor))
            offset = stop

            controlled_joint_ids = tuple(term.controlled_joint_ids)
            descriptor_joint_names = tuple(term.descriptor.joint_names)
            if term.command_type in {"qpos", "qvel", "qf"}:
                expected_joint_names = tuple(
                    self._env.robot.joint_names[int(joint_id)]
                    for joint_id in controlled_joint_ids
                )
                if descriptor_joint_names != expected_joint_names:
                    raise ValueError(
                        f"Action term {term_name!r} controlled joint IDs must "
                        "correspond exactly to descriptor joint_names."
                    )

                for joint_id, joint_name in zip(
                    controlled_joint_ids,
                    descriptor_joint_names,
                    strict=True,
                ):
                    key = (term.command_type, int(joint_id))
                    if key in owners:
                        previous_name, previous_joint = owners[key]
                        raise ValueError(
                            f"Action terms {previous_name!r} and {term_name!r} "
                            f"both own {term.command_type} command for joint "
                            f"{joint_name or previous_joint!r}."
                        )
                    owners[key] = (term_name, joint_name)

        if getattr(self._env, "calibration", None) is not None and any(
            ("qpos", int(index)) not in owners for index in self._env.active_joint_ids
        ):
            raise ValueError("Calibrated action terms must cover every packed joint")
        self._descriptors = tuple(descriptors)
