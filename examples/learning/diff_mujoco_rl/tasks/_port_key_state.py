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
"""Fourth keyboard reward. Both potentials are functions of a single complete state."""

from __future__ import annotations

import torch
from ._lab_reward import ORIGINAL
from ._port_key_events import events, other_terms
from ._port_key_phi import potential
from .lab_keyboard_approx import Keyboard


def state_potential(e: Keyboard, s: torch.Tensor) -> torch.Tensor:
    target, buf = s[:, 229:234], s[:, 234:239]
    n = (target >= 0).sum(1)
    have = (buf >= 0).sum(1)
    prefix = e.prefix(target, buf).squeeze(1).long()
    remaining = n + have - 2 * prefix
    letter = target.gather(1, prefix.clamp(0, 4)[:, None]).squeeze(1).long()
    key = torch.where(have > prefix, e.backspace, letter).clamp_min(0)
    key_spec = e.boards[s[:, 241].long(), key]
    low, high = key_spec[:, 11], key_spec[:, 12]
    q = s[:, 12:120].gather(1, key[:, None]).squeeze(1)
    weight = 2.0 + 50.0 * (remaining == 1)
    # No next key exists when the entire buffer already matches.
    return torch.where(
        remaining == 0, 0.0, weight * potential(q, (low + high) * 0.5, low)
    )


def components(e: Keyboard, s: torch.Tensor, nxt: torch.Tensor):
    progress, complete = events(e, s, nxt)
    delta = state_potential(e, nxt) - state_potential(e, s)
    return delta, progress, complete


def outcome(self: Keyboard, s: torch.Tensor, a: torch.Tensor, nxt: torch.Tensor):
    delta, progress, complete = components(self, s, nxt)
    other, abnormal = other_terms(self, s, a, nxt, False)
    r = 0.04 * (delta + 2 * progress + 50 * complete + other)
    return r, complete | abnormal, complete


def install() -> None:
    assert not ORIGINAL
    Keyboard.outcome = outcome
