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

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

import gymnasium as gym
import torch
from tensordict import TensorDict, TensorDictBase

from ..base_env import BaseEnv, _StepObservationRequest, _step_observation_request
from embodichain.lab.gym.utils.registration import TimeLimitWrapper
from embodichain.lab.sim.types import EnvAction, EnvObs

__all__ = ["StepObservationWrapper"]


class StepObservationWrapper(gym.Wrapper):
    """Request observations at policy query boundaries on a batched EmbodiChain env.

    Install this wrapper outermost. A proprio step returns the robot subtree
    with its original batch and device. Reset and ordinary steps return full observations.
    """

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        if not isinstance(env.unwrapped, BaseEnv):
            raise TypeError("StepObservationWrapper requires an EmbodiChain BaseEnv")
        self._next_observation: Literal["full", "proprio"] = "full"

    def request_step_observation(self, mode: Literal["full", "proprio"]) -> None:
        """Select the observation returned after the next action across all rows."""
        if mode not in ("full", "proprio"):
            raise ValueError("Observation mode must be 'full' or 'proprio'")
        self._next_observation = mode

    def reset(self, **kwargs: Any) -> tuple[EnvObs, dict]:
        """Clear a pending request and return the full initial observation."""
        self._next_observation = "full"
        return self.env.reset(**kwargs)

    def _allows_partial_frame(self) -> bool:
        inner = self.env
        while isinstance(inner, gym.Wrapper):
            if type(inner) is gym.wrappers.TimeLimit:
                # Gym applies this deadline after BaseEnv has returned.
                if (
                    inner._elapsed_steps is None
                    or inner._elapsed_steps + 1 >= inner._max_episode_steps
                ):
                    return False
            elif type(inner) is TimeLimitWrapper:
                if inner._max_episode_steps != self.env.unwrapped.max_episode_steps:
                    return False
            elif type(inner) is not gym.wrappers.OrderEnforcing:
                return False
            inner = inner.env
        return True

    def step(self, action: EnvAction) -> tuple[EnvObs, Any, Any, Any, dict]:
        """Advance through the complete wrapper chain and return the requested view."""
        mode, self._next_observation = self._next_observation, "full"
        if mode == "full":
            return self.env.step(action)

        raw = self.env.unwrapped
        allow_partial = self._allows_partial_frame()
        request = _StepObservationRequest(raw, allow_partial)
        token = _step_observation_request.set(request)
        try:
            obs, reward, terminated, truncated, info = self.env.step(action)
        finally:
            _step_observation_request.reset(token)

        native = request.live
        robot_source = obs
        if not isinstance(obs, (Mapping, TensorDictBase)) or "robot" not in obs.keys():
            # Observation wrappers can flatten or filter their output.
            robot_source = native
        if not isinstance(robot_source, TensorDictBase):
            robot_source = TensorDict(
                robot_source, batch_size=[raw.num_envs], device=raw.device
            )
        if native is None:
            native = robot_source

        # A wrapper-only timeout has no BaseEnv pre-reset snapshot.
        if not allow_partial or "sensor" in native.keys():
            boundary = request.before_reset
            if boundary is None:
                final = info.get("final_observation")
                boundary = (
                    final
                    if isinstance(final, (Mapping, TensorDictBase))
                    and "robot" in final.keys()
                    else native
                )
            if not isinstance(boundary, TensorDictBase):
                boundary = TensorDict(
                    boundary, batch_size=[raw.num_envs], device=raw.device
                )
            info = _with_timeout_observation(boundary, info, terminated, truncated)
        return robot_source.select("robot"), reward, terminated, truncated, info


def _with_timeout_observation(
    obs: TensorDictBase,
    info: dict,
    terminated: Any,
    truncated: Any,
) -> dict:
    timeout = (
        torch.as_tensor(truncated, device=obs.device).bool()
        & ~torch.as_tensor(terminated, device=obs.device).bool()
    )
    timeout = timeout.expand(obs.batch_size)
    missing = timeout.clone()
    final_info = info.get("final_info")
    if not isinstance(final_info, (Mapping, TensorDictBase)):
        final_info = info
    previous_ids = final_info.get("terminal_env_ids")
    if previous_ids is not None:
        missing[previous_ids] = False
    extra_ids = missing.nonzero(as_tuple=True)[0]
    if not extra_ids.numel():
        return info

    info = info.to_dict() if isinstance(info, TensorDictBase) else dict(info)
    frames = obs[extra_ids]
    ids = extra_ids
    if previous_ids is not None:
        previous = final_info["terminal_observation"]
        if not isinstance(previous, TensorDictBase):
            previous = TensorDict(
                previous, batch_size=[len(previous_ids)], device=obs.device
            )
        frames = torch.cat((previous, frames))
        ids = torch.cat((previous_ids, ids))
    info.update(
        terminal_env_ids=ids,
        terminal_observation=frames,
        terminal_observation_mask=timeout,
    )
    return info
