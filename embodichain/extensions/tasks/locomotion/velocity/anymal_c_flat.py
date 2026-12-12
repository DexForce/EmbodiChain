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

"""ANYbotics ANYmal-C flat-ground velocity task."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any

import torch

from embodichain.lab.gym.utils.registration import register_env
from embodichain.learning.rl.policy_evaluation.camera import PolicyViewerCameraCfg

from ._embodichain import EmbodiChainVelocityEnv
from .contracts.anymal_c.config import load_config
from .contracts.anymal_c.mdp import (
    ANYmalCState,
    build_observations,
    compute_rewards,
    compute_termination,
)

__all__ = ["ANYmalCFlatEnv"]

_CONFIG = load_config()


@register_env(
    "ANYmalCFlatRL-v1",
    max_episode_steps=_CONFIG.max_episode_steps,
    override=True,
    supports_rl=True,
)
class ANYmalCFlatEnv(EmbodiChainVelocityEnv):
    """Track planar velocity commands with the 12-DOF ANYmal-C model."""

    policy_viewer_camera_cfg = PolicyViewerCameraCfg(
        eye_offset=(-1.65, -1.3, 0.9), target_height=0.43
    )
    velocity_task_config = _CONFIG
    state_type = ANYmalCState
    build_observations_fn = staticmethod(build_observations)
    compute_rewards_fn = staticmethod(compute_rewards)
    compute_termination_fn = staticmethod(compute_termination)
    foot_link_names = tuple(_CONFIG.data["robot"]["frames"]["foot_link_names"])
    foot_offsets = tuple(
        tuple(offset) for offset in _CONFIG.data["robot"]["frames"]["foot_offsets"]
    )
    illegal_contact_link_names = (
        "base",
        "LF_THIGH",
        "LH_THIGH",
        "RF_THIGH",
        "RH_THIGH",
    )
    orientation_link_name = _CONFIG.data["robot"]["frames"]["orientation_link_name"]


@register_env(
    "ANYmalCFlatNeuralBench-v1",
    max_episode_steps=_CONFIG.max_episode_steps,
    supports_rl=True,
)
class _ANYmalCFlatNeuralBenchEnv(ANYmalCFlatEnv):
    """Use the same control-frame geometry rewards for both Newton solvers."""

    velocity_task_config = replace(_CONFIG, physics_dt=_CONFIG.control_dt)
    _record_dynamics_frame: Callable[[], None] | None = None

    def _initialize_contact_histories(self) -> None:
        from ._anymal_geometry import _GroundContactHistory

        self._ground_contacts = _GroundContactHistory(
            self.sim, self.foot_link_names, self.illegal_contact_link_names
        )

    def _initialize_episode(
        self, env_ids: Sequence[int] | None = None, **kwargs: Any
    ) -> None:
        super()._initialize_episode(env_ids=env_ids, **kwargs)
        self._ground_contacts.reset(env_ids)

    def _advance_physics(self) -> None:
        if self._record_dynamics_frame is not None:
            self._record_dynamics_frame()
        super()._advance_physics()

    def _update_sim_state(self, **kwargs: Any) -> dict[str, torch.Tensor] | None:
        with self._profiler.section("ground_contact_query"):
            self._ground_contacts.sample(self.step_dt)
        return super()._update_sim_state(**kwargs)

    def _contact_and_effort_state(self) -> dict[str, torch.Tensor | None]:
        contact = self._ground_contacts
        return {
            "foot_air_time": contact.air_time,
            "last_foot_air_time": contact.last_air_time,
            "first_foot_contact": contact.first_contact,
            "illegal_contact_by_body": contact.illegal,
            "illegal_contact_force_by_body": None,
            "joint_torque": None,
        }

    def close(self, *, exit_process: bool | None = None) -> None:
        """Release the benchmark query before destroying its Newton World."""
        self._record_dynamics_frame = None
        if hasattr(self, "_ground_contacts"):
            del self._ground_contacts
        super().close(exit_process=exit_process)
