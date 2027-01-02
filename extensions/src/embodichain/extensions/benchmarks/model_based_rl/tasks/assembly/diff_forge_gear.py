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

"""Load-limited Panda gear assembly, hold and free release."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import gymnasium as gym
import numpy as np
import torch
from torch import Tensor

from embodichain.lab.gym.utils.registration import register_env
from embodichain.utils.math import matrix_from_quat

from ._cad_assembly import (
    CADAssemblyEnv,
    _CONFIG,
    _grip_force,
    _interpolate,
    _wrap,
    _yaw,
)
from ._cad_contact import carrier_rotation
from ._forge_gear_score import (
    _feedback_load,
    _insertion_reward,
    _transfer_impact,
    _travel_increment,
)

if TYPE_CHECKING:
    from dexsim.engine.newton_physics import FunctionalSolverState
    from embodichain.lab.sim.objects import Robot

__all__ = ["DiffForgeGearEnv"]

_Memory = dict[str, Tensor]
_WEIGHT = 0.060 * 9.81


def _release_target(target: Tensor, step: Tensor, weights: Tensor) -> Tensor:
    """Freeze the arm and open from the last commanded finger positions."""
    weight = weights[(step - 250).clamp(0, 10).long(), None]
    pads = target[:, 7:]
    opened = torch.lerp(pads, torch.full_like(pads, 0.016), weight)
    return torch.cat((target[:, :7], opened), 1)


def _separation(
    pose: Tensor,
    hand: Tensor,
    contacts: Tensor,
    centers: Tensor,
    sizes: Tensor,
    table_z: Tensor,
) -> tuple[Tensor, Tensor]:
    """Measure projected hand/table gaps and non-CAD support at the handle.

    The public contact view reports positions and normal forces. Select the
    handle manifold in its oriented box with 1 mm of contact tolerance. The
    separate geometric gap test covers the palm, both pads and the table.
    """
    rot = carrier_rotation(pose)
    axes = matrix_from_quat(hand[..., 3:])
    world = hand[..., :3] + (axes @ centers[..., None]).squeeze(-1)
    basis = axes.transpose(-1, -2)
    diff = (basis @ (pose[:, None, :3] - world).unsqueeze(-1)).squeeze(-1).abs()
    radii = (basis @ rot[:, None]).abs() @ sizes[3]
    hand_gap = (diff - sizes[:3] - radii).amax(-1).amin(1)
    table_gap = pose[:, 2] - (rot[:, 2].abs() * sizes[3]).sum(-1) - table_z
    local = (contacts[..., :3] - pose[:, None, :3]) @ rot
    on_handle = (local.abs() <= sizes[3] + 0.001).all(-1)
    other = torch.where(on_handle, contacts[..., 3].abs(), 0.0).sum(1)
    return torch.minimum(hand_gap, table_gap), other


@register_env("DiffForgeGear-v1", supports_rl=True, supports_handwritten_demo=False)
class DiffForgeGearEnv(CADAssemblyEnv):
    """Feed and support a 60 g gear, then release it under its own weight.

    Steps 1–250 use the five policy actions. Training runs ten autonomous
    opening steps and charges the 100 ms transfer objective at step 260.
    In :meth:`evaluation_mode`, the same world continues through step 350.
    The final 320 ms must demonstrate separation, alignment, weight-bearing
    support and rest. Only a complete evaluation can report success.
    """

    _task = "forge_gear"

    @property
    def _model_dir(self) -> Path:
        # The arm, pads, CAD field and servo knots are identical to DiffGear.
        return _CONFIG / "diff_gear"

    def _setup_robot(self, **kwargs: Any) -> Robot:
        robot = super()._setup_robot(**kwargs)
        self.single_observation_space = gym.spaces.Box(
            -np.inf, np.inf, (55,), dtype=np.float32
        )
        return robot

    def _setup_differentiation(self) -> None:
        super()._setup_differentiation()
        self._hand_ids = self.dynamics_view.body_local_indices(
            ("hand", "left_finger", "right_finger")
        )
        # The original scalar smoothstep is computed in double precision
        # before interpolation between the single-precision actuator targets.
        self._opening_weights = self._goal.new_tensor(
            [t * t * (3 - 2 * t) for t in (i / 10 for i in range(11))]
        )
        self._centers = self._goal.new_tensor(
            [[0, 0, 0.023], [0, 0.004, 0.0445], [0, 0.004, 0.0445]]
        )
        self._half_sizes = self._goal.new_tensor(
            [
                [0.024, 0.048, 0.016],
                [0.011, 0.004, 0.015],
                [0.011, 0.004, 0.015],
                [0.008, 0.008, 0.014],
            ]
        )

    def _initial_physical_state(
        self,
        ids: Tensor,
        rng: torch.Generator | None,
        base: FunctionalSolverState,
    ) -> FunctionalSolverState:
        # The fourth column of the original paired draw sets the load budget.
        x = self.dynamics_view.empty_mujoco_state()
        r = torch.rand(self.num_envs, 4, device=self.device, generator=rng)
        z = self._parts.travel + 0.001 + 0.0002 * r[:, 0]
        xy = (r[:, 1:3] - 0.5) * 0.00055
        adjust = _interpolate(self._correction, z)[:, :2]
        q = _interpolate(self._knots, z) + (xy[:, :, None] * adjust).sum(1)
        x[:, self._arm_q] = torch.cat((q, q.new_full((self.num_envs, 2), 0.008)), 1)
        x[:, self._q : self._q + 3] = self._goal + torch.cat((xy, z[:, None]), 1)
        x[:, self._q + 3] = 1.0
        origin = x[:, self._q : self._q + 2] - self._goal[:, :2]
        self._fresh = (z[ids], origin[ids], 5 + 5 * r[ids, 3])
        return self._functional_state_from_mujoco(x)

    def _initial_task_state(self, ids: Tensor, rng: torch.Generator | None) -> _Memory:
        z, origin, limit = self._fresh
        draws = torch.rand(self.num_envs, 3, device=self.device, generator=rng)[ids]
        scales = (
            torch.ones_like(draws) if self._evaluation else 1 + (draws * 2 - 1) * 0.2
        )
        zero = torch.zeros_like(z)
        clock = torch.zeros_like(ids, dtype=torch.int32)
        ok = torch.ones_like(ids, dtype=torch.bool)
        n = len(ids)
        return {
            "clock": clock,
            "origin": origin,
            "limit": limit,
            "scales": scales,
            "command": torch.stack((z, zero), 1),
            "target": z.new_zeros((n, 9)),
            "turn": zero,
            "peak": zero,
            "held": clock,
            "load": zero,
            "previous": z.new_zeros((n, 5)),
            "max_load": zero,
            "safe150": ~ok,
            "safe250": ~ok,
            "safe": ok,
            "clear": ok,
            "aligned": ok,
            "sums": z.new_zeros((n, 3)),
            "start": z.new_zeros((n, 3)),
            "transfer": z.new_zeros((n, 100, 4)),
        }

    def _observe(self, state: FunctionalSolverState, task: _Memory) -> Tensor:
        view = self.dynamics_view
        pose, velocity = self._carrier(state)
        z, angle = task["command"].unbind(1)
        delta = pose[:, :3] - self._goal
        height = delta[:, 2]
        turn, clock = task["turn"], task["clock"]
        extra = torch.stack(
            (
                torch.tanh(height / 0.00030),
                10 * _wrap(turn) / 0.5,
                velocity[:, 2] * 500,
                velocity[:, 5] / 4,
                (z - height) * 1000,
                (task["held"] / 8).clamp_max(1),
                0.1 * _feedback_load(task["load"], clock),
                0.1 * task["limit"],
            ),
            1,
        )
        return torch.cat(
            (
                view.qpos(state)[:, self._arm_q],
                pose[:, :3] - self._origins,
                pose[:, 3:],
                view.qvel(state)[:, self._arm_v],
                velocity,
                delta * 100,
                torch.stack((z * 20, angle / 6, turn / 6), 1),
                task["previous"],
                clock[:, None] / 150,
                self._features,
                extra,
            ),
            1,
        )

    def _servo(self, action: Tensor, task: _Memory) -> tuple[Tensor, Tensor]:
        step = task["clock"] + 1
        z, angle = task["command"].unbind(1)
        z = _travel_increment(z, -0.00020 * action[:, 2], -0.001, 0.077, 0.002)
        angle = _travel_increment(angle, 0.002 * action[:, 3], -0.14, 0.14, 0.02)
        xyz = torch.cat((0.0006 * action[:, :2] + task["origin"], -angle[:, None]), 1)
        q = _interpolate(self._targets, z) + (
            xyz[:, :, None] * _interpolate(self._correction, z)
        ).sum(1)
        finger = 0.005 + 0.0015 * action[:, 4:5]
        finger = torch.lerp(
            torch.full_like(finger, 0.0067),
            finger,
            (task["clock"] / 8).clamp(0, 1)[:, None],
        )
        target = torch.cat((q, finger, finger), 1).clamp(self._lo, self._hi)
        policy = step[:, None] <= 250
        return (
            torch.where(policy, target, task["target"]),
            torch.where(policy, torch.stack((z, angle), 1), task["command"]),
        )

    def _map_interval_action(
        self,
        state: FunctionalSolverState,
        action: Tensor,
        task: _Memory,
        interval: int,
    ) -> tuple[_Memory, _Memory]:
        if interval == 0:
            target, command = self._servo(action.clamp(-1, 1), task)
            opening = _release_target(target, task["clock"] + 1, self._opening_weights)
            task = dict(task, target=target, command=command, applied=opening)
        pose, velocity = self._carrier(state)
        wrench, loads, depth = self._parts.response(
            pose, velocity, self._goal, task["scales"]
        )
        task[f"sample{interval}"] = torch.stack(
            (
                loads.sum(1),
                wrench[:, 2],
                pose[:, 2] - self._goal[:, 2],
                velocity[:, 2],
                depth,
            ),
            1,
        )
        if self._evaluation:
            # Pair pre-step geometry with the manifold returned by that step.
            with torch.no_grad():
                pos, quat = self.dynamics_view.body_poses(state, self._hand_ids)
                task[f"hand{interval}"] = torch.cat((pos, quat), -1)
                task[f"body{interval}"] = torch.cat((pose, velocity), -1)
                if interval:
                    last = self.dynamics_view.contacts(state)
                    task[f"contacts{interval-1}"] = torch.cat(
                        (last.pos, last.normal_force[..., None]), -1
                    )
        return {
            "target": task["applied"],
            "wrench": self.dynamics_view.body_wrench_tensor(self._slot, wrench),
        }, task

    @torch.no_grad()
    def _release_checks(
        self,
        task: _Memory,
        state: FunctionalSolverState,
        fz: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Reduce ten physics samples per control interval in the final 320 ms."""
        final = self.dynamics_view.contacts(state)
        task["contacts9"] = torch.cat((final.pos, final.normal_force[..., None]), -1)

        def series(key: str) -> Tensor:
            return torch.cat([task[f"{key}{i}"] for i in range(10)], 0)

        body = series("body")
        pose, velocity = body.split((7, 6), 1)
        gap, other = _separation(
            pose,
            series("hand"),
            series("contacts"),
            self._centers,
            self._half_sizes,
            self._origins[:, 2].repeat(10),
        )
        final_window = task["clock"] >= 319
        clear = (gap > 0.001) & (other < 0.01)
        task["clear"] = task["clear"] & (~final_window | clear.view(10, -1).all(0))
        offset = pose[:, :3].view(10, -1, 3) - self._goal
        aligned = (
            (offset[..., :2].norm(dim=-1) < 0.00065)
            & (offset[..., 2].abs() < 0.0008)
            & ((2 * pose[:, 4:6].norm(dim=1)).view(10, -1) < 0.045)
            & (_yaw(pose).abs().view(10, -1) < 0.05)
        )
        task["aligned"] = task["aligned"] & (~final_window | aligned.all(0))
        task["start"] = torch.where(
            (task["clock"] == 319)[:, None], offset[0], task["start"]
        )
        speed2 = velocity.square().view(10, -1, 2, 3).sum(-1)
        sums = torch.cat((fz[..., None], speed2), -1).sum(0)
        task["sums"] = task["sums"] + torch.where(final_window[:, None], sums, 0.0)
        support, linear, angular = (task["sums"] / 320).unbind(1)
        supported = (support - _WEIGHT).abs() <= _WEIGHT * 0.10
        stable = (
            (linear <= 0.002**2)
            & (angular <= 0.2**2)
            & ((offset[-1] - task["start"]).norm(dim=1) <= 0.0001)
        )
        return supported, stable

    def _evaluate_transition(
        self,
        previous: FunctionalSolverState,
        action: Tensor,
        successor: FunctionalSolverState,
        task: _Memory,
    ) -> tuple[Tensor, Tensor, Tensor, _Memory, dict[str, Any]]:
        a = action.clamp(-1, 1)
        old, _ = self._carrier(previous)
        pose, _ = self._carrier(successor)
        offset = pose[:, :3] - self._goal
        z = offset[:, 2]
        lateral = offset[:, :2].norm(dim=1)
        tilt = 2 * pose[:, 4:6].norm(dim=1)
        turn = -_wrap(_yaw(pose) - _yaw(old))
        rotation = task["turn"] + turn
        angle = _wrap(rotation).abs()
        contacts = self.dynamics_view.contacts(successor)
        force = _grip_force(pose, contacts.pos, contacts.normal_force)
        samples = torch.stack([task[f"sample{i}"] for i in range(10)])
        load, fz, _, _, depth = samples.unbind(-1)
        peak_load = load.amax(0)
        max_load = torch.maximum(task["max_load"], peak_load.detach())
        peak = torch.maximum(task["peak"], depth.detach().amax(0))
        grip = (force > 0.05).all(1)
        aligned = (lateral < 0.00065) & (tilt < 0.045)
        seated = aligned & (z.abs() < 0.0008) & (angle < 0.05)
        valid = seated & grip & (peak < 0.0008)
        held = torch.where(valid, task["held"] + 1, 0)
        clock = task["clock"] + 1
        task["clock"] = clock
        policy = clock <= 250
        held_safe = max_load <= task["limit"]
        safe150 = torch.where(clock == 150, held_safe & (held >= 8), task["safe150"])
        safe250 = torch.where(clock == 250, held_safe & (held >= 108), task["safe250"])
        safe = task["safe"] & (
            policy | ((peak_load <= task["limit"]) & (depth.amax(0) < 0.0008))
        )
        if self._evaluation:
            supported, stable = self._release_checks(task, successor, fz)
        else:
            supported = stable = torch.zeros_like(policy)
        success = (
            (clock == 350)
            & safe250
            & safe
            & task["clear"]
            & task["aligned"]
            & supported
            & stable
        )
        reward = _insertion_reward(
            offset,
            pose[:, :3] - old[:, :3],
            self._parts.travel,
            turn,
            angle,
            tilt,
            force,
            a,
            task["previous"],
            task["command"][:, 0],
            held,
            clock,
            load,
            task["limit"],
            depth,
            peak,
        )
        # The transfer objective uses the same 100 solver samples as the
        # physical transition. No shadow dynamics or reconstructed release.
        transfer = torch.cat(
            (task["transfer"][:, 10:], samples[..., :4].transpose(0, 1)), 1
        )
        impact = _transfer_impact(*transfer.transpose(0, 1).unbind(-1))
        reward = torch.where(policy, reward, torch.where(clock == 260, -impact, 0.0))
        done = clock >= (350 if self._evaluation else 260)
        memory = {
            "clock": clock,
            "origin": task["origin"],
            "limit": task["limit"],
            "scales": task["scales"],
            "command": task["command"],
            "target": task["target"],
            "turn": rotation,
            "peak": peak,
            "held": held,
            "load": peak_load,
            "previous": torch.where(policy[:, None], a, task["previous"]),
            "max_load": max_load,
            "safe150": safe150,
            "safe250": safe250,
            "safe": safe,
            "clear": task["clear"],
            "aligned": task["aligned"],
            "sums": task["sums"],
            "start": task["start"],
            "transfer": transfer,
        }
        info = {
            "success": success,
            "terminal_task_success": success,
            "safe150": safe150,
            "safe250": safe250,
            "safe350": success,
            "valid": valid,
            "safe": safe,
            "clear": task["clear"],
            "aligned": task["aligned"],
            "supported": supported,
            "stable": stable,
            "load_n": peak_load.detach(),
            "limit_n": task["limit"],
            "max_load_n": max_load,
            "peak_um": peak * 1e6,
            "near": grip,
            "lifted": aligned,
            "reached": seated,
            "height": (self._parts.travel - z).detach(),
            "error_mm": lateral.detach() * 1000,
            "turn_rad": rotation.detach(),
            "axial_mm": z.abs().detach() * 1000,
            "finite": torch.isfinite(self.dynamics_view.mujoco_state(successor)).all(1),
        }
        return reward, torch.zeros_like(done), done, memory, info
