# Copyright (c) 2026 The EmbodiChain Project Developers
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Frozen, open-loop world dynamics with closed-loop policy feedback on training clips."""

from __future__ import annotations

from typing import Any, Callable, NamedTuple

import torch

from embodichain.extensions.models.dynamics.rwm.robot_state import (
    pack_robot_state,
    unpack_robot_state,
)
from embodichain.utils.cuda_graph import CUDAGraphCallable
from ._components import ScreenCfg
from ._start_state import LegSeparator
from .motion_model import MotionModelStart

__all__: list[str] = []


class ScreenResult(NamedTuple):
    risk: torch.Tensor
    peak_frame: torch.Tensor
    practice_frame: torch.Tensor
    body_error: torch.Tensor


def _jobs(lengths: list[int], cfg: ScreenCfg) -> list[tuple[int, int, int, int]]:
    """Each successor belongs to one scored interval, with optional unscored run-up."""
    jobs = []
    for clip, frames in enumerate(lengths):
        steps = frames - 1
        width = cfg.segment or steps
        for begin in range(0, steps, width):
            jobs.append(
                (clip, max(0, begin - cfg.pre_roll), begin, min(steps, begin + width))
            )
    return sorted(jobs, key=lambda job: job[1] - job[3])


class MotionScreen:
    """Cache a fixed-width step graph and a length-bucketed plan for one training bank."""

    def __init__(
        self, env: Any, model: torch.nn.Module, actor: torch.nn.Module, cfg: ScreenCfg
    ) -> None:
        self.motion, self.task = env.motion, env.task
        m = self.motion
        self.actor, self.model = actor, model
        self.context_dim = env.context_dim
        self.friction = getattr(env, "nominal_friction", 1.0)
        self.separator = (
            LegSeparator(env.kin, env.profile, env.motion_cfg.start_gap)
            if env.motion_cfg.start_gap
            else None
        )
        jobs = _jobs(m.lengths.tolist(), cfg)
        self.batch = min(len(jobs), cfg.batch)
        self.jobs = torch.tensor(jobs, device=m.device)
        self.horizons = [end - origin for _, origin, _, end in jobs[:: self.batch]]
        self.step = (
            CUDAGraphCallable(self._step, device=m.device)
            if cfg.graph and m.device.type == "cuda"
            else self._step
        )

    def _step(
        self,
        packed: torch.Tensor,
        history: torch.Tensor,
        context: torch.Tensor,
        frame: torch.Tensor,
        end: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        m, task = self.motion, self.task
        state = unpack_robot_state(packed)
        reference = m.frame(frame)
        future = m.future(frame, task.future_offsets)
        goal = task.goal(
            state,
            future,
            position_frame=reference if task.reference_displacement else None,
        )
        action = self.actor(torch.cat((history.flatten(1), goal), -1))
        successor = m.frame(torch.minimum(frame + 1, end))
        bias = context[:, 1 : 1 + task.dof]
        control, _ = task.control(action, successor["q"], bias)
        predicted = self.model(packed, control, context)
        nxt = unpack_robot_state(predicted)
        obs = task.observation(nxt, action, bias, successor)
        history = torch.cat((history[:, 1:], obs[:, None]), 1)
        height = (
            nxt["pos"][:, 2] - successor["pos"][:, 2]
        ).abs() / task.cfg.height_threshold
        tilt = (
            nxt["rot"][:, 2, 2] - successor["rot"][:, 2, 2]
        ).abs() / task.cfg.tilt_threshold
        body = task.tracking_errors(nxt, successor)["body_pos"].sqrt()
        risk = torch.maximum(height, tilt)
        finite = (
            torch.isfinite(history).all((1, 2))
            & torch.isfinite(action).all(1)
            & torch.isfinite(predicted).all(1)
            & torch.isfinite(body)
            & torch.isfinite(risk)
        )
        return (
            predicted,
            history,
            action,
            torch.where(finite, risk, 2.0),
            torch.where(finite, body, 0.0),
        )

    @torch.no_grad()
    def run(
        self, store: Callable[[MotionModelStart], None] | None = None
    ) -> ScreenResult:
        m, task = self.motion, self.task
        risk = torch.full_like(m.starts, -1, dtype=torch.float32)
        peak = m.ends.clone()
        first = m.ends.clone()
        body = torch.zeros_like(risk)
        for jobs, horizon in zip(
            self.jobs.split(self.batch), self.horizons, strict=True
        ):
            n = len(jobs)
            if n != self.batch:
                jobs = torch.cat((jobs, jobs[:1].expand(self.batch - n, -1)))
            clip, origin, begin, end = jobs.unbind(1)
            frame, begin, end = (m.starts[clip] + x for x in (origin, begin, end))
            initial = m.frame(frame)
            state = initial.copy()
            if self.separator is not None:
                rows = origin == 0
                state["q"] = state["q"].clone()
                state["q"][rows] = self.separator.project(state["q"][rows])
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
                packed, history, action, margin, dist = self.step(
                    packed, history, context, frame, end
                )
                frame = torch.minimum(frame + 1, end)
                # A failure during run-up is itself evidence on this same clip.
                score = active & ((frame > begin) | (margin > 1))
                better = score & (margin > worst)
                worst = torch.where(better, margin, worst)
                where = torch.where(better, frame, where)
                error = torch.where(score, torch.maximum(error, dist), error)
                active = active & (frame < end) & (margin <= 1)
                if store is not None and i % 16 == 0:
                    store(
                        MotionModelStart(
                            packed,
                            context,
                            frame,
                            history,
                            action,
                            active & (frame >= begin),
                        )
                    )
            clip = clip[:n]
            previous = risk[clip]
            risk.scatter_reduce_(0, clip, worst[:n], "amax")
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
        return ScreenResult(risk, peak, practice, body)
