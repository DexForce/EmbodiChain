# Copyright (c) 2026 The EmbodiChain Project Developers
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Frozen, open-loop world dynamics with closed-loop policy feedback on training clips."""

from __future__ import annotations

from typing import Any, NamedTuple

import torch

from embodichain.extensions.models.dynamics.rwm.robot_state import (
    pack_robot_state,
    unpack_robot_state,
)
from embodichain.utils.cuda_graph import CUDAGraphCallable
from ._components import ScreenCfg
from ._start_state import LegSeparator, start_positions

__all__: list[str] = []


class ScreenResult(NamedTuple):
    risk: torch.Tensor
    peak_frame: torch.Tensor
    practice_frame: torch.Tensor
    body_error: torch.Tensor | None


def _jobs(lengths: list[int], cfg: ScreenCfg) -> list[tuple[int, int, int, int]]:
    """Each successor belongs to one scored interval, with optional unscored run-up."""
    jobs = []
    for clip, frames in enumerate(lengths):
        steps = frames - 1
        if cfg.prefix_steps:
            steps = min(steps, cfg.prefix_steps)
        width = cfg.segment or steps
        for begin in range(0, steps, width):
            jobs.append(
                (clip, max(0, begin - cfg.pre_roll), begin, min(steps, begin + width))
            )
    return sorted(jobs, key=lambda job: job[1] - job[3])


class NominalStep:
    """Advance the shared, noise-free model and observation history for one step."""

    def __init__(
        self,
        env: Any,
        model: torch.nn.Module,
        actor: torch.nn.Module,
        *,
        measure_body: bool,
    ) -> None:
        self.motion, self.task = env.motion, env.task
        self.actor, self.model = actor, model
        self.measure_body = measure_body

    def __call__(
        self,
        packed: torch.Tensor,
        history: torch.Tensor,
        context: torch.Tensor,
        frame: torch.Tensor,
        end: torch.Tensor,
        clip_last: torch.Tensor,
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None
    ]:
        m, task = self.motion, self.task
        state = unpack_robot_state(packed)
        # Query one contiguous block. A window ends before the clip in general:
        # hold the command at the window boundary but preview through the clip.
        offsets = torch.minimum(
            frame[:, None] + task.future_offsets, clip_last[:, None]
        )
        frames = m.frame(
            torch.cat(
                (frame[:, None], torch.minimum(frame + 1, end)[:, None], offsets), 1
            )
        )
        reference = {k: v[:, 0] for k, v in frames.items()}
        successor = {k: v[:, 1] for k, v in frames.items()}
        future = {k: v[:, 2:] for k, v in frames.items()}
        goal = task.goal(
            state,
            future,
            position_frame=reference if task.reference_displacement else None,
        )
        action = self.actor(task.actor_input(history, goal))
        bias = context[:, 1 : 1 + task.dof]
        control, _ = task.control(action, successor["q"], bias, successor["qd"])
        predicted = self.model(packed, control, context)
        nxt = unpack_robot_state(predicted)
        remembered = control if task.cfg.setpoint_history else action
        obs = task.observation(nxt, remembered, bias, successor)
        history = torch.cat((history[:, 1:], obs[:, None]), 1)
        risk = task.failure_margin(nxt, successor)
        finite = (
            torch.isfinite(history).all((1, 2))
            & torch.isfinite(action).all(1)
            & torch.isfinite(control).all(1)
            # Reject nonfinite states and values that overflow squared distances
            # even when the training caller does not request body diagnostics.
            & torch.isfinite(predicted.square().sum(1))
            & torch.isfinite(risk)
        )
        # Practice consumes only the root margin and crossing frames. Full
        # diagnostics also need two FK passes for every scored transition.
        body = None
        if self.measure_body:
            body = task.tracking_errors(nxt, successor)["body_pos"].sqrt()
            finite = finite & torch.isfinite(body)
            body = torch.where(finite, body, 0.0)
        return (
            predicted,
            history,
            remembered,
            torch.where(finite, risk, 2.0),
            body,
        )


class MotionScreen:
    """Cache a fixed-width step graph and a length-bucketed plan for one training bank."""

    def __init__(
        self,
        env: Any,
        model: torch.nn.Module,
        actor: torch.nn.Module,
        cfg: ScreenCfg,
        *,
        measure_body: bool = True,
    ) -> None:
        self.motion, self.task = env.motion, env.task
        self.measure_body = measure_body
        self.prefix = bool(cfg.prefix_steps)
        m = self.motion
        self.context_dim = env.context_dim
        self.friction = getattr(env, "nominal_friction", 1.0)
        self.separator = (
            LegSeparator(self.task.kinematics, env.profile, env.motion_cfg.start_gap)
            if env.motion_cfg.start_gap and not self.prefix
            else None
        )
        jobs = _jobs(m.lengths.tolist(), cfg)
        self.batch = min(len(jobs), cfg.batch)
        self.jobs = torch.tensor(jobs, device=m.device)
        self.horizons = [end - origin for _, origin, _, end in jobs[:: self.batch]]
        step = NominalStep(env, model, actor, measure_body=measure_body)
        self.step = (
            CUDAGraphCallable(step, device=m.device, isolated_workspace=True)
            if cfg.graph and m.device.type == "cuda"
            else step
        )

    @torch.no_grad()
    def run(self, selected: torch.Tensor | None = None) -> ScreenResult:
        """Score the chosen clips in library order, preserving full preview at a prefix end."""
        m, task = self.motion, self.task
        jobs, horizons = self.jobs, self.horizons
        if selected is not None:
            jobs = jobs[selected[jobs[:, 0]]]
            heads = jobs[:: self.batch]
            horizons = (heads[:, 3] - heads[:, 1]).tolist()
        risk = torch.full_like(m.starts, -1, dtype=torch.float32)
        peak = m.ends.clone()
        first = m.ends.clone()
        body = torch.zeros_like(risk) if self.measure_body else None
        for block, horizon in enumerate(horizons):
            window = jobs[block * self.batch : (block + 1) * self.batch]
            n = len(window)
            if n != self.batch:
                window = torch.cat((window, window[:1].expand(self.batch - n, -1)))
            clip, origin, begin, end = window.unbind(1)
            frame, begin, end = (m.starts[clip] + x for x in (origin, begin, end))
            initial = m.frame(frame)
            # Pre-exams and the deployment stream both start from the raw
            # reference. Segmented diagnostics also support physical resets.
            state = initial
            if not self.prefix:
                state = initial.copy()
                state["q"] = start_positions(
                    initial["q"],
                    task.kinematics.position_limits,
                    self.separator,
                    origin == 0,
                )
            clip_last = m.ends[clip] - 1
            packed = pack_robot_state(state)
            zero = torch.zeros_like(state["q"])
            context = packed.new_zeros(self.batch, self.context_dim)
            context[:, 0] = self.friction
            history = (
                task.observation(state, zero, zero, initial)[:, None]
                .expand(-1, task.cfg.history_steps, -1)
                .contiguous()
            )
            active = torch.arange(self.batch, device=m.device) < n
            worst = risk.new_full((self.batch,), -1.0)
            where, error = end, torch.zeros_like(worst)
            for i in range(horizon):
                if i % 32 == 31 and not bool(active.any()):
                    break
                packed, history, _, margin, dist = self.step(
                    packed, history, context, frame, end, clip_last
                )
                frame = torch.minimum(frame + 1, end)
                # A failure during run-up is itself evidence on this same clip.
                failed = margin >= 1 if self.prefix else margin > 1
                score = active & ((frame > begin) | failed)
                better = score & (margin > worst)
                worst = torch.where(better, margin, worst)
                where = torch.where(better, frame, where)
                if dist is not None:
                    error = torch.where(score, torch.maximum(error, dist), error)
                active = active & ~failed & (frame < end)
            clip = clip[:n]
            previous = risk[clip]
            risk.scatter_reduce_(0, clip, worst[:n], "amax")
            if body is not None:
                body.scatter_reduce_(0, clip, error[:n], "amax")
            # Each window stops at its first crossing. Later windows may
            # score higher even though a physical attempt would already be over.
            crossing = torch.where(worst[:n] > 1, where[:n], m.ends[clip])
            first.scatter_reduce_(0, clip, crossing, "amin")
            best = torch.where(worst[:n] == risk[clip], where[:n], m.ends[clip])
            best = torch.where(
                previous == risk[clip], torch.minimum(peak[clip], best), best
            )
            peak.scatter_reduce_(0, clip, best, "amin", include_self=False)
        practice = torch.where(risk > 1, first, peak)
        if selected is not None:
            risk, peak, practice = risk[selected], peak[selected], practice[selected]
            if body is not None:
                body = body[selected]
        return ScreenResult(risk, peak, practice, body)
