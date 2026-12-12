# ----------------------------------------------------------------------------
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.

# All rights reserved.
#
# This file incorporates code from the Isaac Lab Project
# Copyright (c) 2022-2025, The Isaac Lab Project Developers
# (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
# ----------------------------------------------------------------------------

"""Event manager for orchestrating operations based on different simulation events."""

from __future__ import annotations

import hashlib
import inspect
import random
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from copy import deepcopy
from numbers import Integral
from typing import TYPE_CHECKING, Union

import numpy as np
import torch
from prettytable import PrettyTable

from embodichain.utils import logger
from .manager_base import Functor, ManagerBase
from .cfg import EventCfg

if TYPE_CHECKING:
    from embodichain.lab.gym.envs import EmbodiedEnv


__all__ = ["EventManager"]


_MAX_TORCH_SEED = 2**63 - 1


def _derive_functor_seed(
    seed: int,
    phase: str,
    mode: str,
    functor_name: str,
    invocation: int,
) -> int:
    """Derive a stable seed for one event-functor invocation."""
    digest = hashlib.blake2b(digest_size=8, person=b"EmbodiEventRNG")
    for value in (seed, phase, mode, functor_name, invocation):
        encoded = str(value).encode("utf-8")
        digest.update(len(encoded).to_bytes(4, byteorder="little"))
        digest.update(encoded)
    return int.from_bytes(digest.digest(), byteorder="little") % _MAX_TORCH_SEED


@contextmanager
def _scoped_random_seed(seed: int, device: torch.device | str) -> Iterator[None]:
    """Temporarily seed the global RNG APIs used by event functors."""
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_cpu_state = torch.get_rng_state()

    torch_device = torch.device(device)
    cuda_device: torch.device | None = None
    cuda_state: torch.Tensor | None = None
    if torch_device.type == "cuda":
        cuda_index = torch_device.index
        if cuda_index is None:
            cuda_index = torch.cuda.current_device()
        cuda_device = torch.device("cuda", cuda_index)
        cuda_state = torch.cuda.get_rng_state(cuda_device)

    try:
        random.seed(seed)
        np.random.seed(seed % 2**32)

        cpu_generator = torch.Generator(device="cpu")
        cpu_generator.manual_seed(seed)
        torch.set_rng_state(cpu_generator.get_state())
        if cuda_device is not None:
            cuda_generator = torch.Generator(device=cuda_device)
            cuda_generator.manual_seed(seed)
            torch.cuda.set_rng_state(cuda_generator.get_state(), cuda_device)
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(torch_cpu_state)
        if cuda_device is not None and cuda_state is not None:
            torch.cuda.set_rng_state(cuda_state, cuda_device)


class EventManager(ManagerBase):
    """Manager for orchestrating operations based on different simulation events.

    The event manager applies operations to the environment based on different simulation events. For example,
    changing the masses of objects or their friction coefficients during initialization/ reset, or applying random
    pushes to the robot at a fixed interval of steps. The user can specify several modes of events to fine-tune the
    behavior based on when to apply the event.

    The event functors are parsed from a config class containing the manager's settings and each functor's
    parameters. Each event functor should instantiate the :class:`EventCfg` class.

    Event functors can be grouped by their mode. The mode is a user-defined string that specifies when
    the event functor should be applied. This provides the user complete control over when event
    functors should be applied.

    For a typical training process, you may want to apply events in the following modes:

    - "prestartup": Event is applied once at the beginning of the training before the simulation starts.
      This is used to randomize USD-level properties of the simulation stage.
    - "startup": Event is applied once at the beginning of the training once simulation is started.
    - "reset": Event is applied at every reset.
    - "interval": Event is applied at pre-specified intervals of time.

    However, you can also define your own modes and use them in the training process as you see fit.
    For this you will need to add the triggering of that mode in the environment implementation as well.

    .. note::

        The triggering of operations corresponding to the mode ``"interval"`` are the only mode that are
        directly handled by the manager itself. The other modes are handled by the environment implementation.

    """

    _env: EmbodiedEnv
    """The environment instance."""

    def __init__(self, cfg: object, env: EmbodiedEnv):
        """Initialize the event manager.

        Args:
            cfg: A configuration object or dictionary (``dict[str, EventCfg]``).
            env: An environment object.
        """
        # create buffers to parse and store functors
        self._mode_functor_names: dict[str, list[str]] = dict()
        self._mode_functor_cfgs: dict[str, list[EventCfg]] = dict()
        self._mode_class_functor_cfgs: dict[str, list[EventCfg]] = dict()
        self._functor_invocation_counts: dict[tuple[str, str, str], int] = {}
        self._seed_revision = 0
        self._interval_functor_step_count: list[torch.Tensor] = []
        self._reset_dispatch_count: int | None = None

        cfg_seed = getattr(getattr(env, "cfg", None), "seed", None)
        self._seed = (
            int(cfg_seed)
            if isinstance(cfg_seed, Integral) and not isinstance(cfg_seed, bool)
            else None
        )

        # call the base class (this will parse the functors config)
        super().__init__(cfg, env)
        self._all_env_ids = torch.arange(env.num_envs, device=env.device)

    def __str__(self) -> str:
        """Returns: A string representation for event manager."""
        functor_num = sum(len(v) for v in self._mode_functor_names.values())
        msg = f"<EventManager> contains {functor_num} active functors.\n"

        # add info on each mode
        for mode in self._mode_functor_names:
            # create table for functor information
            table = PrettyTable()
            table.title = f"Active Event Functors in Mode: '{mode}'"
            # add table headers based on mode
            if mode == "interval":
                table.field_names = ["Index", "Name", "Interval step"]
                table.align["Name"] = "l"
                for index, (name, cfg) in enumerate(
                    zip(self._mode_functor_names[mode], self._mode_functor_cfgs[mode])
                ):
                    table.add_row([index, name, cfg.interval_step])
            else:
                table.field_names = ["Index", "Name"]
                table.align["Name"] = "l"
                for index, name in enumerate(self._mode_functor_names[mode]):
                    table.add_row([index, name])
            # convert table to string
            msg += table.get_string()
            msg += "\n"

        return msg

    """
    Properties.
    """

    @property
    def active_functors(self) -> dict[str, list[str]]:
        """Name of active event functors.

        The keys are the modes of event and the values are the names of the event functors.
        """
        return self._mode_functor_names

    @property
    def seed_revision(self) -> int:
        """Return the explicit reseed revision, including repeated seed values."""
        return self._seed_revision

    @property
    def available_modes(self) -> list[str]:
        """Modes of events."""
        return list(self._mode_functor_names.keys())

    @property
    def seed(self) -> int | None:
        """Return the base seed used for event-functor randomization."""
        return self._seed

    """
    Operations.
    """

    def reset(self, env_ids: Union[Sequence[int], None] = None) -> dict[str, float]:
        # Callbacks may attach events. Freeze every mode before invoking any
        # callback so new declarations join the next dispatch.
        functor_counts = [
            (mode, len(cfgs)) for mode, cfgs in self._mode_functor_cfgs.items()
        ]
        # EmbodiedEnv follows manager reset hooks with apply("reset"). Keep
        # both phases on the same membership so a newly attached term cannot
        # run before receiving its first reset hook.
        initial_reset_count = len(self._mode_functor_cfgs.get("reset", ()))
        self._reset_dispatch_count = initial_reset_count
        interval_count = len(self._mode_functor_cfgs.get("interval", ()))
        try:
            for mode, count in functor_counts:
                for index in range(count):
                    functor_name = self._mode_functor_names[mode][index]
                    functor_cfg = self._mode_functor_cfgs[mode][index]
                    if isinstance(functor_cfg.func, Functor):
                        with self._functor_seed_scope(
                            phase="reset",
                            mode=mode,
                            functor_name=functor_name,
                        ):
                            functor_cfg.func.reset(env_ids=env_ids)

            for index in range(interval_count):
                cfg = self._mode_functor_cfgs["interval"][index]
                if not cfg.is_global:
                    ids = slice(None) if env_ids is None else env_ids
                    self._interval_functor_step_count[index][ids] = 0
        except BaseException:
            self._reset_dispatch_count = None
            raise

        if len(self._mode_functor_cfgs.get("reset", ())) <= initial_reset_count:
            self._reset_dispatch_count = None

        # nothing to log here
        return {}

    def set_seed(self, seed: int | None) -> None:
        """Set the event seed and rewind all deterministic event streams.

        Args:
            seed: Base task-environment seed. ``None`` disables scoped event
                randomization and preserves the process-global RNG behavior.

        Raises:
            TypeError: If ``seed`` is not an integer or ``None``.
        """
        if seed is not None and (
            not isinstance(seed, Integral) or isinstance(seed, bool)
        ):
            raise TypeError(f"Event seed must be an integer or None, got {type(seed)}.")
        self._seed = None if seed is None else int(seed)
        self._seed_revision += 1
        self._functor_invocation_counts.clear()
        for count in getattr(self, "_interval_functor_step_count", []):
            count.zero_()

    def apply(
        self,
        mode: str,
        env_ids: Union[Sequence[int], None] = None,
    ):
        """Calls each event functor in the specified mode.

        This function iterates over all the event functors in the specified mode and calls the function
        corresponding to the functor. The function is called with the environment instance and the environment
        indices to apply the event to.

        For the "interval" mode, the function is called when the time interval has passed. This requires
        specifying the time step of the environment.

        For the "reset" mode, the function is called when the mode is "reset" and the total number of environment
        steps that have happened since the last trigger of the function is equal to its configured parameter for
        the number of environment steps between resets.

        Args:
            mode: The mode of event.
            env_ids: The indices of the environments to apply the event to.
                Defaults to None, in which case the event is applied to all environments when applicable.

        Raises:
            ValueError: If the mode is ``"interval"`` and the environment indices are provided. This is an undefined
                behavior as the environment indices are computed based on the time left for each environment.
            ValueError: If the mode is ``"reset"`` and the total number of environment steps that have happened
                is not provided.
        """
        # check if mode is valid
        if mode not in self._mode_functor_names:
            logger.log_warning(f"Event mode '{mode}' is not defined. Skipping event.")
            return

        if mode == "interval" and env_ids is not None:
            logger.log_error(
                f"Event mode '{mode}' does not require environment indices. This is an undefined behavior"
                " as the environment indices are computed based on the time left for each environment."
            )

        # An event attached by a callback starts with the next dispatch.
        count = len(self._mode_functor_names[mode])
        if mode == "reset" and self._reset_dispatch_count is not None:
            count = self._reset_dispatch_count
            self._reset_dispatch_count = None
        for index in range(count):
            functor_name = self._mode_functor_names[mode][index]
            functor_cfg = self._mode_functor_cfgs[mode][index]
            if mode == "interval":
                self._interval_functor_step_count[index] += 1

                # check if the interval has passed and sample a new interval
                # note: we compare with a small value to handle floating point errors
                if (
                    functor_cfg.is_global
                    and self._interval_functor_step_count[index]
                    % functor_cfg.interval_step
                    == 0
                ):

                    # call the event functor (with None for env_ids)
                    self._call_event_functor(
                        mode, functor_name, functor_cfg, self._env, None
                    )
                elif not functor_cfg.is_global and functor_cfg.interval_step == 1:
                    # Every row is due, including rows reset on the last step.
                    # Reuse the known selection instead of synchronizing a
                    # CUDA nonzero merely to recover all environment indices.
                    self._call_event_functor(
                        mode,
                        functor_name,
                        functor_cfg,
                        self._env,
                        self._all_env_ids,
                    )
                else:
                    valid_env_ids = (
                        (
                            self._interval_functor_step_count[index]
                            % functor_cfg.interval_step
                            == 0
                        )
                        .nonzero()
                        .flatten()
                    )
                    if len(valid_env_ids) > 0:
                        # call the event functor
                        self._call_event_functor(
                            mode,
                            functor_name,
                            functor_cfg,
                            self._env,
                            valid_env_ids,
                        )
            elif mode == "reset":
                # resolve the environment indices
                if env_ids is None:
                    env_ids = slice(None)

                self._call_event_functor(
                    mode, functor_name, functor_cfg, self._env, env_ids
                )
            else:
                # call the event functor
                self._call_event_functor(
                    mode, functor_name, functor_cfg, self._env, env_ids
                )

    """
    Operations - Functor settings.
    """

    def add_events(self, named_cfg: object) -> None:
        """Append named events without rebuilding existing functors or streams.

        Args:
            named_cfg: Mapping or configuration object containing named
                :class:`EventCfg` declarations. ``None`` and empty inputs do
                nothing; ``None`` entries reserve disabled names.

        Raises:
            ValueError: If a name is already declared, including disabled names.
            TypeError: If an entry is neither an EventCfg nor None.

        Names and entry types are checked before constructing any functor.
        Declarations are copied. If a later constructor fails, earlier appended
        events remain owned by this manager for environment cleanup.
        Events added by a callback do not join the reset or apply dispatch
        already in progress. Reset hooks and their following reset-mode apply
        share the same event membership.
        """
        if named_cfg is None:
            return
        additions = dict(
            named_cfg if isinstance(named_cfg, Mapping) else vars(named_cfg)
        )
        existing = (
            self.cfg
            if isinstance(self.cfg, Mapping)
            else vars(self.cfg) if self.cfg is not None else {}
        )
        overlap = existing.keys() & additions.keys()
        if overlap:
            raise ValueError(f"Event names are already declared: {sorted(overlap)}")
        for name, cfg in additions.items():
            if cfg is not None and not isinstance(cfg, EventCfg):
                raise TypeError(f"Event '{name}' must be an EventCfg or None.")
        additions = deepcopy(additions)
        if self.cfg is None:
            self.cfg = {}
        for name, cfg in additions.items():
            self._prepare_event(name, cfg)
            if isinstance(self.cfg, dict):
                self.cfg[name] = cfg
            else:
                setattr(self.cfg, name, cfg)

    def set_functor_cfg(self, functor_name: str, cfg: EventCfg):
        """Sets the configuration of the specified functor into the manager.

        The method finds the functor by name by searching through all the modes.
        It then updates the configuration of the functor with the first matching name.

        Args:
            functor_name: The name of the event functor.
            cfg: The configuration for the event functor.

        Raises:
            ValueError: If the functor name is not found.
        """
        functor_found = False
        for mode, functors in self._mode_functor_names.items():
            if functor_name in functors:
                self._mode_functor_cfgs[mode][functors.index(functor_name)] = cfg
                functor_found = True
                break
        if not functor_found:
            logger.log_error(f"Event functor '{functor_name}' not found.")

    def get_functor_cfg(self, functor_name: str) -> EventCfg:
        """Gets the configuration for the specified functor.

        The method finds the functor by name by searching through all the modes.
        It then returns the configuration of the functor with the first matching name.

        Args:
            functor_name: The name of the event functor.

        Returns:
            The configuration of the event functor.

        Raises:
            ValueError: If the functor name is not found.
        """
        for mode, functors in self._mode_functor_names.items():
            if functor_name in functors:
                return self._mode_functor_cfgs[mode][functors.index(functor_name)]
        logger.log_error(f"Event functor '{functor_name}' not found.")

    """
    Operations - Visit functor.
    """

    def get_functor(self, functor_name: str):
        """
        Retrieve a functor from the configuration by its name.

        Args:
            functor_name (str): The name of the functor to retrieve.

        Returns:
            The functor if it exists in the configuration, otherwise None.
        """
        if hasattr(self.cfg, functor_name):
            functor = getattr(self.cfg, functor_name).func
            return functor
        else:
            logger.log_warning(
                f"Got no functor {functor_name} in event_manager, please check again."
            )
            return None

    """
    Helper functions.
    """

    def _prepare_functors(self):
        # check if config is dict already
        if isinstance(self.cfg, dict):
            cfg_items = self.cfg.items()
        else:
            cfg_items = self.cfg.__dict__.items()
        # iterate over all the functors
        for functor_name, functor_cfg in cfg_items:
            self._prepare_event(functor_name, functor_cfg)

    def _prepare_event(self, functor_name: str, functor_cfg: EventCfg | None) -> None:
        """Prepare one new declaration while retaining every existing term."""
        if functor_cfg is None:
            return
        if not isinstance(functor_cfg, EventCfg):
            raise TypeError(
                f"Configuration for the functor '{functor_name}' is not of type EventCfg."
                f" Received: '{type(functor_cfg)}'."
            )
        count = (
            torch.zeros(
                1 if functor_cfg.is_global else self.num_envs,
                dtype=torch.int32,
                device=self.device,
            )
            if functor_cfg.mode == "interval"
            else None
        )
        # Constructors have an independent named stream, including late additions.
        with self._functor_seed_scope(
            phase="initialize",
            mode=functor_cfg.mode,
            functor_name=functor_name,
        ):
            self._resolve_common_functor_cfg(functor_name, functor_cfg, min_argc=2)

        if functor_cfg.mode not in self._mode_functor_names:
            self._mode_functor_names[functor_cfg.mode] = []
            self._mode_functor_cfgs[functor_cfg.mode] = []
            self._mode_class_functor_cfgs[functor_cfg.mode] = []
        self._mode_functor_names[functor_cfg.mode].append(functor_name)
        self._mode_functor_cfgs[functor_cfg.mode].append(functor_cfg)

        if isinstance(functor_cfg.func, Functor):
            self._mode_class_functor_cfgs[functor_cfg.mode].append(functor_cfg)
        if count is not None:
            self._interval_functor_step_count.append(count)

    def _call_event_functor(
        self,
        mode: str,
        functor_name: str,
        functor_cfg: EventCfg,
        *args,
    ):
        """Call one event functor inside its deterministic random stream."""
        with self._functor_seed_scope(
            phase="call", mode=mode, functor_name=functor_name
        ):
            return super()._call_functor(functor_name, functor_cfg, *args)

    @contextmanager
    def _functor_seed_scope(
        self,
        *,
        phase: str,
        mode: str,
        functor_name: str,
    ) -> Iterator[None]:
        """Enter the next deterministic stream for a named event functor."""
        if self._seed is None:
            yield
            return

        key = (phase, mode, functor_name)
        invocation = self._functor_invocation_counts.get(key, 0)
        self._functor_invocation_counts[key] = invocation + 1
        functor_seed = _derive_functor_seed(
            self._seed,
            phase,
            mode,
            functor_name,
            invocation,
        )
        with _scoped_random_seed(functor_seed, self.device):
            yield
