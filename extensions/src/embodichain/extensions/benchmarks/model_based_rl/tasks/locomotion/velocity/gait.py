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
"""Foot contact history sampled at control steps."""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor

__all__ = ["FootHistory", "Gait"]


class Gait(NamedTuple):
    """Foot contacts and their durations before and after a transition."""

    contact: Tensor
    first_contact: Tensor
    last_air: Tensor
    last_contact: Tensor
    stance_time: Tensor
    air_time: Tensor
    updated: bool


class FootHistory(NamedTuple):
    """Per-foot timers in seconds, in the order used by rollout checkpoints."""

    air: Tensor
    stance: Tensor
    last_air: Tensor
    last_stance: Tensor
    contact: Tensor

    @classmethod
    def zeros(cls, scenes: int, feet: int, device: torch.device) -> FootHistory:
        """Allocate foot timers.

        Args:
            scenes: Parallel environments.
            feet: Tracked feet per environment.
            device: Device holding the rollout.

        Returns:
            Independently writable, zero-initialized histories.
        """
        return cls(
            *(
                torch.zeros(scenes, feet, dtype=torch.float32, device=device)
                for _ in cls._fields
            )
        )

    def detach(self) -> FootHistory:
        """Cut the graph at a rollout boundary.

        Returns:
            History sharing the original storage without autograd links.
        """
        return FootHistory(*(x.detach() for x in self))

    def reset_rows(self, rows: Tensor | slice) -> None:
        """Clear selected rows in place during eager resets.

        Args:
            rows: Scene indices or a slice covering the reset batch.
        """
        for x in self:
            x[rows] = 0.0

    def reset_masked(self, done: Tensor) -> FootHistory:
        """Reset finished scenes during graph capture.

        Args:
            done: Boolean mask broadcastable to the scene and foot dimensions.

        Returns:
            Detached history with the masked rows cleared.
        """
        return FootHistory(
            *(torch.where(done, torch.zeros_like(x), x).detach() for x in self)
        )

    def transition(
        self, contact: Tensor, dt: float, *, update: bool
    ) -> tuple[FootHistory, Gait]:
        """Return the history for the next step and the events used in this reward.

        Args:
            contact: Contact flags per scene and foot at the current control step.
            dt: Time in seconds between control steps.
            update: Advance timers only for a physical transition.

        Returns:
            The next checkpoint state and the reward inputs for this transition.
        """
        if not update:
            return self, Gait(
                contact,
                torch.zeros_like(contact),
                self.last_air,
                self.last_stance,
                self.stance,
                self.air,
                False,
            )
        previous = self.contact > 0.5
        touchdown = ~previous & contact
        liftoff = previous & ~contact
        # The boundary step belongs to the new phase. Save the previous
        # duration before advancing the new timer.
        last_air = torch.where(touchdown, self.air, self.last_air)
        last_stance = torch.where(liftoff, self.stance, self.last_stance)
        stance = torch.where(contact, self.stance + dt, torch.zeros_like(self.stance))
        air = torch.where(contact, torch.zeros_like(self.air), self.air + dt)
        history = FootHistory(
            air, stance, last_air, last_stance, contact.float()
        ).detach()
        return history, Gait(
            contact, touchdown, last_air, last_stance, stance, air, True
        )
