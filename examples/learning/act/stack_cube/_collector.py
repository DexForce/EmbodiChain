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
"""Collect causal expert targets on states visited by a frozen student."""

from __future__ import annotations
from collections.abc import Callable
from typing import Any
import torch
from embodichain.learning.il import dagger_actions
from embodichain.lab.gym.envs.demo import execute_demo_episode
from ._nominal import INSTRUCTION
from ._placement import Placement, Policy, reset_trace, rgb_array
from ._policy import CAMS
from ._stages import summarize


@torch.no_grad()
def collect(
    env: Any,
    rows: list[dict],
    spec: dict,
    student: Policy,
    kind: str,
    should_stop: Callable[[], bool],
) -> tuple[list[bool], list[list]]:
    """Collect one contiguous expert segment per recoverable lane."""
    trace = reset_trace(env, rows, spec)
    teacher = Placement(trace, spec)
    ready = torch.zeros_like(teacher.stage, dtype=torch.bool)
    hover = torch.zeros_like(teacher.stage)
    previous = -1

    def prefix_boundary() -> bool:
        nonlocal ready, previous
        tick = len(trace.rows)
        if tick != previous:
            ready, _ = teacher.grasp(trace.obs)
            previous = tick
        return (
            should_stop() or ready.sum().item() >= (len(rows) + 1) // 2 or tick >= 190
        )

    if kind == "prefix":
        execute_demo_episode(
            trace, episode_index=0, instruction=INSTRUCTION, should_stop=prefix_boundary
        )
        prefix_boundary()
    origin = len(trace.rows)
    initial = ready.clone()
    clips = [[] for _ in rows]
    for tick in range(origin, spec["controls"]):
        if should_stop():
            return [False] * len(rows), [[] for _ in rows]
        obs = trace.obs
        proposed = student.action(obs, tick, origin=origin)
        if kind == "prefix" and tick == origin:
            poses = teacher.poses()
        else:
            ready, poses = teacher.grasp(obs)
        if kind == "prefix":
            trigger = initial & ready & (tick == origin + 5)
        elif kind == "grasp":
            trigger = ready
        elif kind == "hover":
            blue, red, _ = poses
            near = (blue[:, :2, 3] - red[:, :2, 3]).norm(dim=-1) < 0.04
            high = red[:, 2, 3] - blue[:, 2, 3] > 0.0468 + 0.04
            hover = torch.where(ready & near & high, hover + 1, 0)
            trigger = hover >= 12
        else:
            raise ValueError(f"Unknown intervention {kind}")
        teacher.start(trigger & (teacher.stage == 0) & (tick <= 220), tick, poses)
        expert = teacher.action(proposed, tick, poses)
        active = (teacher.stage > 0) & (teacher.stage < 5)
        decision = dagger_actions(
            torch.where((teacher.stage == 5)[:, None], expert, proposed),
            expert,
            takeover=active,
            expert_available=active,
        )
        keep = decision.label_valid & (
            (teacher.stage != 4) | (tick < teacher.released_at + 30)
        )
        lanes = keep.nonzero().flatten()
        if len(lanes):
            images = [rgb_array(obs, k)[lanes].cpu() for k in CAMS]
            states = obs["robot"]["eef_state"][lanes].cpu()
            targets = decision.target[lanes].cpu()
            for j, lane in enumerate(lanes.tolist()):
                clips[lane].append(
                    (
                        tick,
                        images[0][j].clone(),
                        images[1][j].clone(),
                        states[j].clone(),
                        targets[j].clone(),
                    )
                )
        trace.step(decision.executed)
    return summarize(torch.stack(trace.rows).cpu())["final_stable"], clips


@torch.no_grad()
def qualify(
    env: Any,
    requests: list[dict],
    spec: dict,
    student: Policy,
    should_stop: Callable[[], bool],
) -> int:
    """Count autonomous sustained grasps on training-only calibration requests."""
    width = env.unwrapped.num_envs
    total = 0
    for start in range(0, len(requests), width):
        if should_stop():
            break
        trace = reset_trace(env, requests[start : start + width], spec)
        teacher = Placement(trace, spec)
        held = torch.zeros_like(teacher.stage, dtype=torch.bool)
        for tick in range(221):
            ready, _ = teacher.grasp(trace.obs)
            held |= ready
            if tick < 220:
                trace.step(student.action(trace.obs, tick))
        total += int(held.sum())
    return total
