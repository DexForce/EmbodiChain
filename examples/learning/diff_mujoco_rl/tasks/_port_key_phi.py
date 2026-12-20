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
"""Signed key potential for the SO-101 keyboard, including simultaneous key edits."""

from __future__ import annotations

import torch

from ._lab_reward import gate
from ._port_key_events import events, other_terms
from .lab_keyboard_approx import Keyboard


def potential(q: torch.Tensor, level: torch.Tensor, low: torch.Tensor) -> torch.Tensor:
    g = gate(q, level, low)
    return torch.minimum(g, 1.0 - g)


def components(e: Keyboard, s: torch.Tensor, nxt: torch.Tensor):
    """Progress and completion, in units of the original unweighted events."""
    target, typed = s[:, 229:234], nxt[:, 234:239]
    start_count = (s[:, 234:239] >= 0).sum(1)
    n = (target >= 0).sum(1)
    have = (typed >= 0).sum(1)
    prefix = e.prefix(target, typed).squeeze(1).long()
    progress, hit = events(e, s, nxt)
    board = e.boards.index_select(0, s[:, 241].long())
    low = board[:, :, 11]
    level = (low + board[:, :, 12]) * 0.5
    before, after = s[:, 12:120], nxt[:, 12:120]
    down = (before >= level) & (after < level) & (s[:, 245:246] > 0)
    backspace = torch.full_like(n, e.backspace)

    def char_at(index):
        return (
            target.gather(1, index.clamp(0, 4).unsqueeze(1))
            .squeeze(1)
            .long()
            .clamp_min(0)
        )

    def at(field, key):
        return field.gather(1, key.unsqueeze(1)).squeeze(1)

    def phi(q, key):
        return potential(at(q, key), at(level, key), at(low, key))

    # Count the post-edit record once even when several keys actuate.
    # The character crossing the previous high mark earns the progress event.
    high_key = char_at(s[:, 239].long())
    # Backspace is applied first. If more input is required the last
    # appended character (not the erased one) completes the string.
    after_erase = (start_count - down[:, e.backspace].long()).clamp_min(0)
    finish_key = torch.where(after_erase < n, char_at(n - 1), backspace)
    # On a non-event, the next edit is determined by the updated buffer.
    required = torch.where(have > prefix, backspace, char_at(prefix))
    delta = phi(after, required) - phi(before, required)
    one_edit = (n + have - 2 * prefix) == 1
    quiet = (progress == 0) & ~hit
    progress_out = torch.where(
        progress > 0, 1.0 - phi(before, high_key), torch.where(quiet, delta, progress)
    )
    # A simultaneous edit with a wrong final buffer never earns completion.
    bonus_out = torch.where(
        hit,
        1.0 - phi(before, finish_key),
        delta * (quiet & one_edit & (down.sum(1) < 2)),
    )
    return progress_out, bonus_out, hit


def outcome(self: Keyboard, s: torch.Tensor, a: torch.Tensor, nxt: torch.Tensor):
    progress, bonus, hit = components(self, s, nxt)
    other, abnormal = other_terms(self, s, a, nxt, False)
    return 0.04 * (2 * progress + 50 * bonus + other), hit | abnormal, hit
