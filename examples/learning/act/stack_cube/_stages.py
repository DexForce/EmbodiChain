# Copyright 2026 The RLinf Authors.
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

"""Count ordered geometric milestones in an optional StackCubeEnv evaluation trace."""

from __future__ import annotations

import torch

from ._policy import EPISODE_STEPS

__all__ = ["summarize"]


def summarize(trace: torch.Tensor) -> dict:
    if trace.ndim != 3 or trace.shape[0] != EPISODE_STEPS or trace.shape[2] != 19:
        raise ValueError(f"Expected {EPISODE_STEPS} controls and 19 trace fields.")
    if not torch.isfinite(trace).all():
        raise ValueError("Nonfinite physical trace.")
    frames, scenes = trace.shape[:2]
    positions = trace[..., :6].reshape(frames, scenes, 2, 3)
    tcp = trace[..., 6:9]
    red = positions[:, :, 1]
    aligned = (trace[..., 14] < 0.04) & (trace[..., 15] < 0.005)
    released = trace[..., 16].bool()
    predicates = {
        "approach_red": (tcp - red).norm(dim=-1) < 0.04,
        "lift_red": red[..., 2] - red[0, :, 2] > 0.035,
        "place_red": aligned,
        "release_red": aligned & released,
    }
    start = torch.zeros(scenes, dtype=torch.long, device=trace.device)
    counts = {}
    first_controls = {}
    for label, satisfies in predicates.items():
        hits = satisfies.unfold(0, 3, 1).all(-1)
        controls = torch.arange(len(hits), device=trace.device)[:, None]
        start = torch.where(hits & (controls >= start), controls, frames).amin(0)
        first_controls[label] = [int(t) + 1 if t < frames else None for t in start]
        counts[label] = int((start < frames).sum())
    native = trace[-1, :, 18].bool()
    if not torch.equal(native, trace[-20:, :, 17].bool().all(0)):
        raise ValueError("Final stable flags disagree with the last twenty frames.")
    return {
        "scenes": scenes,
        "counts": counts,
        "first_control_of_three": first_controls,
        "final_stable": native.tolist(),
        "stable_success_rate": float(native.sum()) / scenes,
    }
