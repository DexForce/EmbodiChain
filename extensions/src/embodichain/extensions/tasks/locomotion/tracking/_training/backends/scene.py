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

"""Manager-driven physical collection and tensor learning environment."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from typing import Any
from pathlib import Path

import torch

from embodichain.data import get_data_path
from embodichain.extensions.models.dynamics.rwm import (
    KinematicWorldModel,
    TransitionReplay,
)
from embodichain.lab.gym.utils.gym_utils import config_to_cfg
from embodichain.lab.gym.utils.registration import build_env
from embodichain.learning.rl.env import build_learning_env
from . import control_identity
from ..._scene import SceneTrackingEnv
from ...motion_model import MotionModelEnv, replay_motion_starts

__all__: list[str] = []


def identity(env: SceneTrackingEnv) -> dict:
    """Include the physical robot definition and resolved actuator conventions."""
    return dict(
        **control_identity(env),
        physics=hashlib.sha256(env.urdf.encode()).hexdigest(),
        motion=env.motion.content_digest,
    )


class SceneBackend:
    """Keep managed world state in Gym and refill replay on restart."""

    def __init__(self, gym: dict, flow: dict) -> None:
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = flow.get("tf32", False)
        torch.backends.cudnn.allow_tf32 = flow.get("tf32", False)
        options = gym["env"]["extensions"]["motion_tracking"]
        self.batch = flow["learning_batch"]
        self.horizon = flow["horizon"]
        self.compile_mode = flow.get("compile_mode")
        options.setdefault("compile_mode", self.compile_mode)
        cfg = config_to_cfg(gym)
        cfg.episode_context_in_info = flow.get("episode_context_in_info", False)
        cfg.init_rollout_buffer = False
        self.imagined: MotionModelEnv | None = None
        self.env = build_env(gym["id"], base_env_cfg=cfg)
        try:
            self.env.reset(seed=flow["seed"])
        except BaseException:
            self.env.close()
            raise
        self.sampler = self.env.start_sampler
        self.motion_path = Path(get_data_path(self.env.motion_cfg.motion_path))

    consecutive_frames = False

    def evaluate(
        self,
        *,
        actor: torch.nn.Module,
        export: Callable[[], Path],
        output: Path,
        cap: int | None,
    ) -> dict:
        """Evaluate the current actor with this backend's simulator lifecycle."""
        from ..evaluation.scene import evaluate_isolated

        return evaluate_isolated(export(), output, cap)

    @staticmethod
    def evaluate_checkpoint(
        checkpoint: Path, output: Path, *, num_envs: int | None, **kwargs: Any
    ) -> dict:
        from ..evaluation.scene import evaluate

        if num_envs is not None:
            raise ValueError(
                "Scene evaluation allocates one environment per reference clip"
            )
        return evaluate(checkpoint, output, **kwargs)

    def replay_fields(self) -> dict:
        return dict(usable=(None, torch.bool))

    def imagination(
        self, model: KinematicWorldModel, replay: TransitionReplay
    ) -> MotionModelEnv:
        """Inject model and measured starts into the registered tensor environment."""
        e, batch = self.env, self.batch
        self.imagined = build_learning_env(
            "MotionTrackingModelRL",
            num_envs=batch,
            device=e.device,
            horizon=self.horizon,
            compile_mode=self.compile_mode,
            model=model,
            motion=e.motion,
            task=e.task,
            start_provider=lambda: replay_motion_starts(
                replay, batch, e.task, e.motion
            ),
        )
        return self.imagined

    def identity(self) -> dict:
        task = self.env.motion_cfg.to_dict()
        task.pop("compile_mode", None)
        return dict(
            **identity(self.env), position_target_limits="unclamped_pd", task=task
        )

    def capture(self, replay: TransitionReplay) -> dict:
        return dict(
            replay_rng=replay.generator.get_state(),
            imagination_rng=self.imagined._generator.get_state(),
            environment_rng={
                name: gen.get_state()
                for name, gen in self.env._component_generators.items()
            },
        )

    def restore(self, replay: TransitionReplay, state: dict) -> None:
        replay.generator.set_state(state["replay_rng"].cpu())
        self.imagined._generator.set_state(state["imagination_rng"].cpu())
        for name, rng in state["environment_rng"].items():
            self.env.get_generator(name).set_state(rng.cpu())
        self.env.reset()

    def close(self) -> None:
        if self.imagined is not None:
            self.imagined.close()
        self.env.close()
