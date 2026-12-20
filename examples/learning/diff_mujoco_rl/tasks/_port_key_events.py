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
"""Keyboard hard event accounting. The original-reward switch is per process."""

from __future__ import annotations

import torch
from ._lab_reward import ORIGINAL, gate
from .lab_keyboard_approx import Keyboard


def events(e: Keyboard, s: torch.Tensor, nxt: torch.Tensor):
    target = s[:, 229:234]
    typed = nxt[:, 234:239]
    post = e.prefix(target, typed).squeeze(1)
    progress = (post > s[:, 239]).float() - (post < s[:, 240]).float()
    return progress, (typed == target).all(1)


def other_terms(e: Keyboard, s, a, nxt, hard: bool):
    v = nxt[:, 6:12]
    tau = (e.kp * (s[:, :6] + 0.02 * a - nxt[:, :6]) - e.kd * v).clamp(
        -e.force_limit, e.force_limit
    )
    speed = v.abs().amax(1)
    if hard:
        power = (tau * v).abs().sum(1)
        power = torch.where(power.isfinite(), power, torch.zeros_like(power))
        violation = (speed > 30.0).float()
    else:
        power = ((tau * v).square() + 1e-12).sqrt().sum(1)
        violation = gate(speed / 30.0, 1.0, 1.1)
    return -0.0005 * power - 10 * violation, (speed > 30) | (nxt[:, 228] > 20)


def original_outcome(self: Keyboard, s, a, nxt):
    progress, hit = events(self, s, nxt)
    other, abnormal = other_terms(self, s, a, nxt, True)
    return 0.04 * (2 * progress + 50 * hit.float() + other), hit | abnormal, hit


def install():
    if ORIGINAL:
        Keyboard.outcome = original_outcome
    else:
        from ._port_key_phi import outcome

        Keyboard.outcome = outcome
