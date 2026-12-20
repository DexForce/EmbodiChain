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
"""Shadow Hand visual policy: no cube state is passed to the actor."""

from __future__ import annotations

import torch
from ._lab_dex import choose, xyzw
from .lab_shadow_approx import Hand, TASK_SPEC
from ._lab_hand_camera import Vision

__all__ = ["Camera", "TASK_SPEC", "make_env"]


class Camera(Vision, Hand):
    obs_dim = 191
    wm_state_dim = 94
    wm_delta_dim = 90

    def policy_obs(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
        goal: torch.Tensor,
        progress: torch.Tensor,
        embedding: torch.Tensor,
    ) -> torch.Tensor:
        full = Hand.features(self, x, a, goal, progress)
        # 48 hand + 7 goal + 65 fingertips + 20 action + 27 vision + 24 goal corners.
        return torch.cat(
            (
                full[:, :48],
                full[:, 61:68],
                full[:, 72:],
                embedding,
                self.keypoints(goal).flatten(1),
            ),
            1,
        )

    def features(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
        goal: torch.Tensor,
        progress: torch.Tensor,
    ) -> torch.Tensor:
        if self.embedding is None:
            self.embedding = self.encode(x)
        return self.policy_obs(x, a, goal, progress, self.embedding)

    def reset(
        self, *, seed: int | None = None, options: dict[str, object] | None = None
    ) -> tuple[torch.Tensor, dict[str, object]]:
        self.embedding = None
        return Hand.reset(self, seed=seed, options=options)

    def transition_features(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
        goal: torch.Tensor,
        progress: torch.Tensor,
    ) -> torch.Tensor:
        self.embedding = self.encode(
            x, self.vision_training and not getattr(self, "evaluating", False)
        )
        return self.policy_obs(x, a, goal, progress, self.embedding)

    def reset_features(
        self, fresh: torch.Tensor, done: torch.Tensor, terminal: torch.Tensor
    ) -> torch.Tensor:
        if self.graph_capture_mode:
            self.embedding = choose(done, self.encode(fresh), self.embedding)
        else:
            ids = done.nonzero().flatten()
            if ids.numel():
                self.embedding = self.embedding.index_copy(
                    0, ids, self.encode(fresh.index_select(0, ids))
                )
        return self.policy_obs(
            fresh,
            torch.zeros_like(self._prev_action),
            self.goal,
            self.progress,
            self.embedding,
        )

    def pack(
        self,
        x: torch.Tensor,
        goal: torch.Tensor,
        progress: torch.Tensor,
        count: torch.Tensor,
    ) -> torch.Tensor:
        # The real step caches the detached image embedding (before the CNN
        # optimizer step). The world model predicts this latent as part of s1.
        return torch.cat((Hand.pack(self, x, goal, progress, count), self.embedding), 1)

    def wm_targets(self, s: torch.Tensor, s1: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            (Hand.wm_targets(self, s[:, :67], s1[:, :67]), s1[:, 67:] - s[:, 67:]), 1
        )

    def wm_integrate(self, s: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            (
                Hand.wm_integrate(self, s[:, :67], delta[:, :63]),
                s[:, 67:] + delta[:, 63:],
            ),
            1,
        )

    def wm_obs_and_reward(
        self, s: torch.Tensor, a: torch.Tensor, prev_a: torch.Tensor, s1: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        x = s1[:, :61]
        o = self.policy_obs(x, a, s1[:, 61:65], s1[:, 65:66], s1[:, 67:])
        reward, term, *_ = self.transition_outcome(
            s[:, :61], x, a, s[:, 61:65], s[:, 65:66]
        )
        return o, reward, term | (s1[:, 66] >= self.max_episode_steps - 1)


def make_env(num_envs: int, precision_mode: str = "fp32", seed: int = 0) -> Camera:
    return Camera(num_envs, precision_mode, seed)
