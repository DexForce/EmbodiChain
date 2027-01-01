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

"""Panda spindle assembly through public dynamics states and interval wrenches."""

from __future__ import annotations

from math import exp, log1p, pi
from pathlib import Path
from typing import TYPE_CHECKING, Any

import gymnasium as gym
import numpy as np
import torch

from embodichain.lab.sim.objects import Robot
from embodichain.utils.math import matrix_from_quat

from ._cad_assembly import (
    _CONFIG,
    CADAssemblyEnv,
    _grip_force,
    _interpolate,
    _Memory,
    _wrap,
    _yaw,
)
from ._cad_contact import carrier_rotation
from ._thread_contact import InsertionContact
from ._thread_control import pulse, schedule, spindle_command
from ._thread_objective import (
    deadline_score,
    factory_terms,
    insertion_score,
    seat_test,
    seating_bonus,
)

if TYPE_CHECKING:
    from dexsim.engine.newton_physics import FunctionalSolverState

__all__ = ["ThreadedAssemblyEnv"]


class ThreadedAssemblyEnv(CADAssemblyEnv):
    """Free carrier with a rotary wrist. Only contact advances the part.

    Nut uses the 100 Hz refined objective. FORGE uses independent C0 axial
    and spindle rates at 15 Hz. NIST assigns its twelve part types cyclically.
    """

    @property
    def _model_dir(self) -> Path:
        return _CONFIG / "diff_nut"

    def _setup_robot(self, **kwargs: Any) -> Robot:
        robot = super()._setup_robot(**kwargs)
        self._nist = self._task == "nist"
        self._forge = self._task == "forge_nut"
        size = 66 if self._forge else 55
        self.single_observation_space = gym.spaces.Box(
            -np.inf, np.inf, (size,), dtype=np.float32
        )
        return robot

    def _setup_differentiation(self) -> None:
        from ._contact_assets import contact_root

        self._intervals = 67 if self._forge else 10
        dt = 1 / 1005 if self._forge else 0.001
        horizon = 350 if self._nist else (600 if self._forge else 450)
        if (
            self.cfg.sim_steps_per_control != self._intervals
            or self.sim_cfg.physics_dt != dt
            or self.sim_cfg.physics_cfg.num_substeps != 1
            or self.max_episode_steps != horizon
        ):
            raise ValueError(
                f"{self._task} requires {horizon} controls of {self._intervals} intervals at dt={dt}."
            )
        self._setup_arm()
        if not self._nist:
            self._hand = self.dynamics_view.body_local_indices(("hand",))
            self._condition = self.cfg.extensions["cad"].get(
                "evaluation_condition", "plain"
            )
            if self._condition not in ("plain", "entry", "axial", "twist"):
                raise ValueError("Expected plain, entry, axial or twist evaluation.")
            self._schedule_seed = None
            self._eval_seed = None
        root = contact_root("nist" if self._nist else "nut")
        parts = self._parts = InsertionContact(
            root, self._nist, self.num_envs, self.device
        )
        self._features = torch.stack(
            (
                parts.travel * 20,
                parts.pitch * 1000,
                parts.points[..., 0].abs().amax(1) * 40,
                parts.points[..., 1].abs().amax(1) * 40,
            ),
            1,
        )

    def _plan(self, episode: torch.Tensor) -> torch.Tensor:
        # Preserve the benchmark's independent per-episode seeds. Build once
        # on explicit seed changes. Captured resets only index device memory.
        seed = self.cfg.seed or 0
        n = self.num_envs
        if self._evaluation:
            if self._eval_seed != seed:
                self._eval_plan = schedule(n, seed, 0, self.device, self._condition)
                self._eval_seed = seed
            return self._eval_plan
        if self._schedule_seed != seed:
            # 128 episodes cover more than twice the 4,718,592-step budget
            # at the benchmark batch sizes. Short probes reuse the same bank.
            self._schedule = torch.stack(
                [schedule(n, seed, i, self.device, "mixed") for i in range(128)]
            )
            self._schedule_seed = seed
        return self._schedule[episode % len(self._schedule), self._all_env_ids]

    def _hand_pose(
        self, state: FunctionalSolverState
    ) -> tuple[torch.Tensor, torch.Tensor]:
        positions, quats = self.dynamics_view.body_poses(state, self._hand)
        rotation = matrix_from_quat(quats[:, 0])
        return positions[:, 0] + 0.1029 * rotation[:, :, 2], rotation

    def _initial_physical_state(
        self,
        ids: torch.Tensor,
        rng: torch.Generator | None,
        base: FunctionalSolverState,
    ) -> FunctionalSolverState:
        n = self.num_envs
        x = self.dynamics_view.empty_mujoco_state()
        r = torch.rand(n, 4, device=self.device, generator=rng)
        ticks = self._training_ticks()
        z = self._parts.travel + 0.001 + 0.0002 * r[:, 0]
        xy = (r[:, 1:3] - 0.5) * 0.00055
        self._spawn_memory = {}
        if self._nist:
            if self._budget and not self._evaluation:
                scale = (0.25 + 1.5 * ticks * n / self._budget).clamp_max(1.0)
                z = torch.where(
                    self._parts.thread,
                    z,
                    (self._parts.travel + 0.001) * scale + 0.0002 * r[:, 0],
                )
                xy = (r[:, 1:3] - 0.5) * (0.00055 * scale[:, None])
        else:
            plan = self._plan(ticks // self.max_episode_steps)
            entry = plan[:, 0] == 1
            shifted = (self._goal[:, :2] + xy) - self._goal[:, :2]
            xy = torch.where(entry[:, None], shifted * (0.45 / 0.275), xy)
            z = torch.where(entry, z + torch.where(plan[:, 4] < 0.5, 0.0002, 0.0005), z)
            self._spawn_memory["plan"] = plan[ids]
        adjust = _interpolate(self._correction, z)[:, :2]
        q = _interpolate(self._knots, z) + (xy[:, :, None] * adjust).sum(1)
        x[:, self._arm_q] = torch.cat(
            (q, q.new_zeros((n, 1)), q.new_full((n, 2), 0.008)), 1
        )
        xyz = self._goal + torch.cat((xy, z[:, None]), 1)
        x[:, self._q : self._q + 3] = xyz
        x[:, self._q + 3] = 1.0
        initial = self._functional_state_from_mujoco(x)
        self._spawn_memory["training_ticks"] = ticks[ids]
        self._spawn_memory["command"] = torch.stack(
            (z[ids], torch.zeros_like(z[ids])), 1
        )
        if self._forge:
            tcp, hand = self._hand_pose(initial)
            relative = xyz - tcp
            zero = torch.zeros_like(z[:, None])
            self._spawn_memory.update(
                motion=torch.cat((relative, zero, hand[:, 0, 1:2], zero, zero), 1)[ids],
                origin=(xyz[:, :2] - self._goal[:, :2])[ids],
                limit=5 + 5 * r[ids, 3],
            )
        return initial

    def _initial_task_state(
        self, ids: torch.Tensor, rng: torch.Generator | None
    ) -> _Memory:
        reset = self._spawn_memory
        zeros = torch.zeros_like(reset["command"][:, 0])
        clock = torch.zeros_like(ids, dtype=torch.int32)
        flag = torch.zeros_like(ids, dtype=torch.bool)
        memory = dict(
            reset,
            turn=zeros,
            peak=zeros,
            held=clock,
            clock=clock,
            previous=zeros.new_zeros((len(ids), 5)),
        )
        if not self._nist:
            memory["ever"] = flag
        if self._forge:
            memory.update(
                load=zeros,
                deadline=torch.zeros_like(reset["command"]),
                timeout=flag,
                nominal=flag,
                overloaded=flag,
            )
        return memory

    def _command(
        self, state: FunctionalSolverState, action: torch.Tensor, task: _Memory
    ) -> _Memory:
        pose, _ = self._carrier(state)
        spindle = self.dynamics_view.qpos(state)[:, self._arm_q][:, 7]
        command, drive = spindle_command(
            action,
            task["command"],
            pose[:, 2] - self._goal[:, 2],
            spindle,
            task["turn"],
            self._parts.travel,
            self._parts.pitch,
            nist=self._nist,
            timed=self._forge,
        )
        z, angle = command.unbind(1)
        lateral = (0.0006 if self._nist else 0.0012) * action[:, :2]
        if self._forge:
            lateral = lateral + task["origin"]
        xyz = torch.cat((lateral, torch.zeros_like(z[:, None])), 1)
        q = _interpolate(self._targets, z) + (
            xyz[:, :, None] * _interpolate(self._correction, z)
        ).sum(1)
        finger = 0.005 + 0.0015 * action[:, 4:5]
        ramp = (task["clock"] / 8.0).clamp(0, 1)[:, None]
        finger = torch.lerp(torch.full_like(finger, 0.0067), finger, ramp)
        target = torch.cat((q, angle[:, None], finger, finger), 1).clamp(
            self._lo, self._hi
        )
        memory = dict(task, target=target, command=command, drive=drive)
        if not self._nist:
            memory["pulse"], memory["remaining"] = pulse(
                task["plan"], task["clock"], self._forge
            )
        if self._forge:
            memory["request"] = task["command"][:, 1] + drive[:, 1]
        return memory

    def _map_interval_action(
        self,
        state: FunctionalSolverState,
        action: torch.Tensor,
        task: _Memory,
        interval: int,
    ) -> tuple[_Memory, _Memory]:
        if interval == 0:
            task = self._command(state, action.clamp(-1, 1), task)
        pose, velocity = self._carrier(state)
        wrench, load, depth = self._parts.contact(pose, velocity, self._goal)
        # Retain the complete control period. Both amax's tie gradient and
        # the penetration mean depend on the original interval reduction.
        task[f"depth{interval}"] = depth
        if self._forge:
            task[f"load{interval}"] = load
            wrench = (
                wrench
                + task["pulse"] * (task["remaining"] - interval).clamp(0, 1)[:, None]
            )
        elif not self._nist:
            wrench = wrench + task["pulse"]
        return {
            "target": task["target"],
            "wrench": self.dynamics_view.body_wrench_tensor(self._slot, wrench),
        }, task

    def _observe(self, state: FunctionalSolverState, task: _Memory) -> torch.Tensor:
        pose, velocity = self._carrier(state)
        base = super()._observe(state, task)
        z = pose[:, 2] - self._goal[:, 2]
        error = task["turn"] - 2 * pi
        held = (task["held"] / 8).clamp_max(1)
        if self._nist:
            error = torch.where(self._parts.thread, error, 10 * _wrap(task["turn"]))
        if self._forge:
            phase = task["clock"].clamp_max(450) / 450
            base = torch.cat((base[:, :-5], phase[:, None], self._features), 1)
            held = (
                1 + (z / 0.00035).square() + (error / (0.2 * pi)).square()
            ).reciprocal()
        extra = torch.stack(
            (
                z * 1000,
                error / 0.5,
                velocity[:, 2] * 500,
                velocity[:, -1] / 4,
                (task["command"][:, 0] - z) * 1000,
                held,
            ),
            1,
        )
        if not self._forge:
            return torch.cat((base, extra), 1)
        rel, slip, yaw, dz, turn = task["motion"].split((3, 1, 1, 1, 1), 1)
        spindle = task["command"][:, 1:2] - base[:, 7:8]
        return torch.cat(
            (
                base,
                extra,
                torch.stack((task["load"], task["limit"]), 1) * 0.1,
                ((task["clock"][:, None] - 450) / 150).clamp(0, 1),
                rel * 1000,
                slip * 1e5,
                yaw,
                spindle,
                dz * 1e5,
                turn * 100,
            ),
            1,
        )

    def _evaluate_transition(
        self,
        previous: FunctionalSolverState,
        action: torch.Tensor,
        successor: FunctionalSolverState,
        task: _Memory,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, _Memory, dict[str, Any]]:
        a = action.clamp(-1, 1)
        old, _ = self._carrier(previous)
        pose, _ = self._carrier(successor)
        parts = self._parts
        offset = pose[:, :3] - self._goal
        z = offset[:, 2]
        lateral = offset[:, :2].norm(dim=1)
        tilt = 2 * pose[:, 4:6].norm(dim=1)
        turn = -_wrap(_yaw(pose) - _yaw(old))
        in_thread = (z <= parts.travel + 0.0001) & (z >= -0.0004) & (lateral < 0.001)
        rotation = task["turn"] + torch.where(parts.thread & ~in_thread, 0.0, turn)
        depths = torch.stack([task[f"depth{i}"] for i in range(self._intervals)])
        depth = depths.amax(0)
        peak = torch.maximum(task["peak"], depth.detach())
        contacts = self.dynamics_view.contacts(successor)
        force = _grip_force(pose, contacts.pos, contacts.normal_force)
        grip, aligned, seated, valid = seat_test(
            z, lateral, tilt, rotation, parts.thread, force, peak
        )
        held = torch.where(valid, task["held"] + 1, 0)
        clock = task["clock"] + 1
        done = clock >= self.max_episode_steps
        strict = done & (held >= 8)
        memory = {
            "command": task["command"],
            "turn": rotation,
            "peak": peak,
            "held": held,
            "clock": clock,
            "previous": a,
            "training_ticks": task["training_ticks"] + 1,
        }
        info = {
            "success": strict,
            "terminal_task_success": strict,
            "seat_valid": valid,
            "near": grip,
            "lifted": aligned,
            "reached": seated,
            "height": (parts.travel - z).detach(),
            "finite": torch.isfinite(self.dynamics_view.mujoco_state(successor)).all(1),
            "peak_um": peak * 1e6,
            "error_mm": lateral.detach() * 1000,
            "turn_rad": rotation.detach(),
            "axial_mm": z.detach().abs() * 1000,
            "raw_turn_delta": turn.detach(),
            "part_index": parts.index,
        }
        if not self._forge:
            reward = insertion_score(
                move=pose[:, :3] - old[:, :3],
                z=z,
                old_z=old[:, 2] - self._goal[:, 2],
                turn=turn,
                rotation=rotation,
                travel=parts.travel,
                pitch=parts.pitch,
                lateral=lateral,
                tilt=tilt,
                force=force,
                held=held,
                depths=depths,
                peak=peak,
                command=task["command"],
                drive=task["drive"],
                phase=clock / self.max_episode_steps,
                nist=self._nist,
            )
            reward = (
                reward
                - 0.035 * (a - task["previous"]).square().sum(1)
                - 0.003 * a.square().sum(1)
            )
            if self._nist:
                return reward, torch.zeros_like(done), done, memory, info

        # The Factory test uses the geometric base and physical hand yaw.
        # It is independent of the accumulated in-thread angle and grip test.
        rot = carrier_rotation(pose)
        axis = rot[:, :, 2]
        axis_error = torch.cat((axis[:, :2], axis[:, 2:] - 1), 1)
        root = offset - parts.offset[2] * axis_error
        target = parts.travel - 1.5 * parts.pitch
        base = torch.cat((root[:, :2], root[:, 2:] - target[:, None]), 1)
        tcp, hand = self._hand_pose(successor)
        yaw = torch.atan2(hand[:, 1, 0], hand[:, 0, 0])
        reference, score, xy = factory_terms(base, axis_error, yaw, parts.pitch)
        memory.update(plan=task["plan"], ever=task["ever"] | reference)
        info.update(
            isaac_valid=reference,
            reference_ever=done & memory["ever"],
            reference_final=done & reference,
            isaac_z_m=base[:, 2].detach(),
            isaac_xy_m=xy.detach(),
            isaac_yaw_rad=yaw.detach(),
        )
        if not self._forge:
            bonus, _ = seating_bonus(
                offset,
                old[:, :3] - self._goal,
                base,
                parts.pitch,
                rotation,
                yaw,
                task["drive"][:, 0],
            )
            return (
                score + 0.03 * reward + bonus,
                torch.zeros_like(done),
                done,
                memory,
                info,
            )

        relative = pose[:, :3] - tcp
        tool_yaw = (hand[:, :, 1] * rot[:, :, 0]).sum(1)
        increment = torch.stack(
            (relative[:, 2] - task["motion"][:, 2], pose[:, 2] - old[:, 2], turn), 1
        )
        rates = torch.lerp(
            torch.cat((task["motion"][:, 3:4], task["motion"][:, 5:]), 1),
            increment,
            1 - exp(log1p(-1 / 16) * 100 / 15),
        )
        motion = torch.cat((relative, rates[:, :1], tool_yaw[:, None], rates[:, 1:]), 1)
        load = torch.stack([task[f"load{i}"] for i in range(self._intervals)]).amax(0)
        spindle = self.dynamics_view.qpos(successor)[:, self._arm_q][:, 7]
        lateral_target = 0.0012 * a[:, :2] + task["origin"]
        pos_error = (
            torch.cat((lateral_target, task["command"][:, :1]), 1) + self._goal - tcp
        )
        tracking = (
            pos_error.norm(dim=1) / 0.02
            + (task["command"][:, 1] - spindle).abs() / 0.097
        )
        reward, deadline = deadline_score(
            step=clock,
            state=task["deadline"],
            valid=reference,
            base=base,
            yaw=yaw,
            pitch=parts.pitch,
            height=z,
            turn=rotation,
            drift=rates[:, 1],
            lateral=(lateral * 1000 / 0.65).square(),
            spindle=spindle,
            travel=parts.travel,
            feed=a[:, 2],
            request=task["request"],
            tracking=tracking,
            load=load,
            limit=task["limit"],
            depth=depth,
            peak=peak,
        )
        # Archive the upstream timeout, extra nominal sample and all-time load
        # veto separately. The 600th sample never replaces the 449th verdict.
        timeout = task["timeout"] | ((clock == 449) & reference)
        nominal = task["nominal"] | ((clock == 450) & reference)
        overloaded = task["overloaded"] | ~(load <= task["limit"])
        memory.update(
            origin=task["origin"],
            motion=motion,
            load=load,
            deadline=deadline,
            limit=task["limit"],
            timeout=timeout,
            nominal=nominal,
            overloaded=overloaded,
        )
        info.update(
            success=done & timeout,
            reference_nominal=done & nominal,
            both_endpoints_safe=done & timeout & nominal & (held >= 158) & ~overloaded,
            load_n=load.detach(),
            limit_n=task["limit"],
            overloaded=overloaded,
        )
        return reward, torch.zeros_like(done), done, memory, info
