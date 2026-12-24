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

"""Packed physical rows, replay-backed imagination and exact cursor recovery."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from typing import Any
from pathlib import Path

import torch

from embodichain.extensions.models.dynamics.rwm import (
    KinematicWorldModel,
    TransitionReplay,
)
from embodichain.lab.gym.utils.gym_utils import config_to_cfg
from embodichain.lab.gym.utils.registration import build_env
from ..._packed import _state
from ...motion_tracking import MotionTrackingEnv
from . import control_identity
from .packed_imagination import _Imagined

__all__: list[str] = []

_CURSORS = ("x", "frame", "prev", "history", "bias", "first", "gain", "_elapsed_steps")


def make_env(gym: dict, seed: int, *, evaluation: bool = False) -> MotionTrackingEnv:
    """Build training and independent evaluation from the same resolved deployment."""
    if gym["num_envs"] < 1:
        raise ValueError("Expected a positive environment count")
    if evaluation:
        gym["env"]["extensions"]["motion_tracking"].update(
            reset_noise=False, observation_noise=False, adaptive_sampling=False
        )
    cfg = config_to_cfg(gym)
    cfg.seed = seed
    return build_env(gym["id"], base_env_cfg=cfg)


def identity(e: MotionTrackingEnv) -> dict:
    """Bind artifacts to motion content, ordered joints, actuator and geometry arrays."""
    digest = hashlib.sha256()
    for field in (
        "geom_type",
        "geom_size",
        "geom_pos",
        "geom_quat",
        "geom_bodyid",
        "geom_contype",
        "geom_conaffinity",
        "geom_condim",
        "geom_friction",
        "geom_solref",
        "geom_solimp",
        "geom_margin",
        "geom_gap",
        "exclude_signature",
        "body_mass",
        "body_inertia",
        "body_ipos",
        "body_iquat",
        "body_pos",
        "body_quat",
        "jnt_range",
        "jnt_axis",
        "dof_armature",
        "dof_damping",
        "actuator_gainprm",
        "actuator_biasprm",
        "actuator_trnid",
        "jnt_actfrcrange",
    ):
        digest.update(getattr(e.packed.model, field).tobytes())
    return dict(
        physics=digest.hexdigest(),
        motion=e.motion.content_digest,
        **control_identity(e),
    )


class PackedBackend:
    """Use the packed simulator for both learning and in-process rollouts."""

    def __init__(self, gym: dict, flow: dict) -> None:
        self.env = make_env(gym, flow["seed"])
        self.sampler = self.env.start_sampler
        self.motion_path = self.env.path
        self.batch = flow["learning_batch"]
        self.horizon = flow["horizon"]
        self.graph_enabled = bool(
            flow.get("mimic_cuda_graph", False) and self.env.device.type == "cuda"
        )

    consecutive_frames = True

    def evaluate(
        self,
        *,
        actor: torch.nn.Module,
        export: Callable[[], Path],
        output: Path,
        cap: int | None,
    ) -> dict:
        """Evaluate the current actor with this backend's simulator lifecycle."""
        from ..evaluation.packed import evaluate

        return evaluate(self.env, actor, cap=cap)

    @staticmethod
    def evaluate_checkpoint(
        checkpoint: Path, output: Path, *, num_envs: int | None, **kwargs: Any
    ) -> dict:
        from ..evaluation.packed import evaluate_checkpoint

        return evaluate_checkpoint(num_envs=num_envs, **kwargs)

    def replay_fields(self) -> dict:
        return dict(bias=(self.env.task.dof, torch.float32))

    def imagination(
        self, model: KinematicWorldModel, replay: TransitionReplay
    ) -> _Imagined:
        """Keep fixed-size rollout buffers local to the packed environment."""
        imagined = _Imagined(self.env, model, replay, self.horizon)
        imagined.num_envs = self.batch
        imagined.graph_enabled = self.graph_enabled
        return imagined

    def identity(self) -> dict:
        return identity(self.env)

    def capture(self, replay: TransitionReplay) -> dict:
        e = self.env.packed
        return dict(
            replay=replay.state_dict(),
            env_rng=e.rng.get_state(),
            rows={name: getattr(e, name).detach() for name in _CURSORS},
        )

    def restore(self, replay: TransitionReplay, state: dict) -> None:
        e = self.env.packed
        replay.load_state_dict(state["replay"])
        for name in _CURSORS:
            getattr(e, name).copy_(state["rows"][name])
        e.rng.set_state(state["env_rng"])
        e.obs = e.observe(_state(e.x), e.frame, e.history)

    def close(self) -> None:
        self.env.close()
