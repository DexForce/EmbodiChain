# Copyright (c) 2026 The EmbodiChain Project Developers
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Persistent nominal rollouts for policy starts only."""

from __future__ import annotations

from typing import Any

import torch

from embodichain.extensions.models.dynamics.rwm.robot_state import pack_robot_state
from embodichain.utils.cuda_graph import CUDAGraphCallable
from ..._screen import NominalStep
from ...motion_model import MotionModelStart

__all__: list[str] = []


class DeploymentStream:
    """Run clean EMA episodes independently of physical replay and pre-exams."""

    def __init__(self, env: Any, cfg: dict, seed: int) -> None:
        self.env = env
        self.worlds = cfg["deployment_worlds"]
        self.steps = cfg["deployment_steps"]
        self.burn = cfg["deployment_burn"]
        self.rng = torch.Generator(device=env.device).manual_seed(seed + 44)
        # Inverse duration gives equal expected occupancy before early terminations.
        self.cdf = env.motion.lengths.double().reciprocal().cumsum(0)
        self.current: MotionModelStart | None = None
        self._advance = None

    def bind(self, model: torch.nn.Module, actor: torch.nn.Module) -> None:
        """Use the live model and EMA parameters without copying either network."""
        self.step = NominalStep(self.env, model, actor, measure_body=False)
        device = torch.device(self.env.device)
        self._advance = (
            CUDAGraphCallable(self._next, device=device, isolated_workspace=True)
            if device.type == "cuda"
            else self._next
        )

    def _draw(self) -> torch.Tensor:
        u = torch.rand(
            self.worlds, dtype=torch.float64, device=self.cdf.device, generator=self.rng
        )
        ids = torch.searchsorted(self.cdf, u * self.cdf[-1], right=True).clamp_max(
            len(self.cdf) - 1
        )
        return self.env.motion.starts[ids]

    def _initial(
        self, frame: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ref = self.env.motion.frame(frame)
        zero = torch.zeros_like(ref["q"])
        obs = self.env.task.observation(ref, zero, zero, ref)
        return (
            pack_robot_state(ref),
            obs[:, None].expand(-1, self.env.task.cfg.history_steps, -1),
            zero,
        )

    def _next(
        self,
        state: torch.Tensor,
        history: torch.Tensor,
        context: torch.Tensor,
        frame: torch.Tensor,
        fresh: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        m = self.env.motion
        end = m.ends[m.clip_ids(frame)] - 1
        nxt, obs, action, risk, _ = self.step(state, history, context, frame, end, end)
        done = (risk >= 1) | (frame + 1 >= end)
        initial, first, zero = self._initial(fresh)
        return (
            torch.where(done[:, None], initial, nxt),
            torch.where(done[:, None, None], first, obs),
            torch.where(done[:, None], zero, action),
            torch.where(done, fresh, frame + 1),
        )

    @torch.no_grad()
    def advance(self) -> MotionModelStart:
        """Burn in once, then use the latest model and EMA for every update."""
        if self._advance is None:
            raise RuntimeError("Bind the deployment actor and model before sampling")
        batches = 1
        if self.current is None:
            frame = self._draw()
            state, history, zero = self._initial(frame)
            context = state.new_zeros(self.worlds, self.env.context_dim)
            context[:, 0] = getattr(self.env, "nominal_friction", 1.0)
            self.current = MotionModelStart(
                state,
                context,
                frame,
                history.contiguous(),
                zero,
                torch.ones_like(frame, dtype=torch.bool),
            )
            batches += self.burn
        row = self.current
        for _ in range(batches * self.steps):
            state, history, action, frame = self._advance(
                row.state, row.history, row.context, row.frame, self._draw()
            )
            row = MotionModelStart(
                state, row.context, frame, history, action, row.valid
            )
        self.current = row
        return row

    def replace(self, dest: MotionModelStart, offset: int, horizon: int) -> None:
        """Keep the original measured start when too little of the clip remains."""
        row = self.advance()
        count = len(dest.frame) - offset
        if not count:
            return
        ids = torch.randint(
            self.worlds, (count,), generator=self.rng, device=row.frame.device
        )
        ok = self.env.motion.remaining(row.frame[ids]) >= horizon
        for key in vars(dest):
            source = getattr(row, key)[ids]
            target = getattr(dest, key)[offset:]
            mask = ok.view(count, *([1] * (source.ndim - 1)))
            target.copy_(torch.where(mask, source, target))

    def state_dict(self) -> dict:
        """Save independent copies even when graph outputs are borrowed."""
        rows = (
            None
            if self.current is None
            else {k: v.clone() for k, v in vars(self.current).items()}
        )
        return dict(rng=self.rng.get_state(), rows=rows)

    def validate_state_dict(self, saved: dict) -> None:
        torch.Generator(device=self.rng.device).set_state(saved["rng"].cpu())
        rows = saved["rows"]
        if rows is None:
            return
        e = self.env
        shape = (self.worlds,)
        layouts = dict(
            state=(18 + 2 * e.task.dof,),
            context=(e.context_dim,),
            frame=(),
            history=(e.task.cfg.history_steps, e.task.observation_dim),
            previous_action=(e.task.dof,),
            valid=(),
        )
        if rows.keys() != layouts.keys() or any(
            rows[k].shape != shape + tail
            or rows[k].dtype
            != {"frame": torch.long, "valid": torch.bool}.get(k, torch.float32)
            or not torch.isfinite(rows[k]).all()
            for k, tail in layouts.items()
        ):
            raise ValueError("Invalid deployment stream layout or nonfinite value")
        frames = rows["frame"].to(e.device)
        if (
            (frames < 0).any()
            or (frames >= e.motion.num_frames).any()
            or (e.motion.remaining(frames) < 1).any()
            or not rows["valid"].all()
        ):
            raise ValueError("Invalid deployment stream frames")

    def load_state_dict(self, saved: dict) -> None:
        self.validate_state_dict(saved)
        self.rng.set_state(saved["rng"].cpu())
        rows = saved["rows"]
        self.current = (
            None
            if rows is None
            else MotionModelStart(
                **{k: v.to(self.env.device, copy=True) for k, v in rows.items()}
            )
        )
