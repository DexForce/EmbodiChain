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

"""Couple a free, finger-held carrier to sampled CAD contact through the solver wrench VJP."""

from __future__ import annotations
from math import pi
import torch

from ..core.base_env import DiffMuJoCoBaseEnv
from ..core.fk import quat_wxyz_to_mat
from .assembly_contact import PartBatch
from .assembly_model import assembly_reference, assembly_scene, TARGET
from .lift_models import ASSETS

__all__ = ["ASSEMBLY_TASKS", "CADAssembly"]

ASSEMBLY_TASKS = {
    "gear": 150,
    "nut": 450,
    "forge_gear": 150,
    "forge_nut": 450,
    "automate": 150,
    "disassemble": 150,
    "nist": 350,
    "ur10e_140": 200,
    "ur10e_85": 200,
    "rizon4s": 200,
}


def _yaw(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(1)
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _wrap(yaw: torch.Tensor) -> torch.Tensor:
    return torch.atan2(yaw.sin(), yaw.cos())


class CADAssembly(DiffMuJoCoBaseEnv):
    """Train on assembly or removal from a pregrasp, with no imposed workpiece motion."""

    action_dim = 5
    obs_dim = 1
    robot = "cad"
    use_end_contacts = True

    def __init__(
        self,
        task: str,
        num_envs: int,
        *,
        seed: int = 0,
        curriculum_steps: int = 0,
        device: str = "cuda:0",
    ) -> None:
        self.task = task
        self.sensed = task.startswith("forge_")
        self.rotary = task.endswith("nut") or task == "nist"
        self.removal = task == "disassemble"
        arm = task if task.startswith(("ur10e", "rizon")) else "panda"
        self.arm_dof = 6 if arm.startswith("ur10e") else 7
        self.j = self.arm_dof + int(self.rotary) + 2
        self.obs_dim = 2 * self.j + 13 + 3 + 3 + 5 + 1 + 4 + int(self.sensed) * 2
        super().__init__(
            xml=assembly_scene(arm, self.rotary),
            num_envs=num_envs,
            dt=0.001,
            control_substeps=10,
            max_episode_steps=ASSEMBLY_TASKS[task],
            nconmax=32,
            njmax=160,
            seed=seed,
            device=device,
            enable_multiccd=False,
        )
        if (self.nq, self.nv, self.nu) != (
            self.j + 7,
            self.j + 6,
            self.j,
        ) or "carrier" not in self.mj_model.joint(self.j).name:
            raise RuntimeError("Unexpected workpiece joint order")
        self.parts = PartBatch(ASSETS / "contact", task, num_envs, self.device)
        self.knots, self.refs, self.correction = [
            self._phys_state.new_tensor(a) for a in assembly_reference(arm, self.rotary)
        ]
        self.goal = self._phys_state.new_tensor(TARGET)
        self.ctrl_range = self._phys_state.new_tensor(self.mj_model.actuator_ctrlrange)
        self.rng = torch.Generator(device=self.device).manual_seed(seed + 100000)
        self.blank = self._phys_state.new_zeros((num_envs, self.nb_mov - 1, 6))
        self.interactions = 0
        self.curriculum = curriculum_steps
        self.command = self.blank.new_zeros((num_envs, 2))
        self.limit = self.command[:, 0]
        self.held = torch.zeros_like(self._step_count)
        self.turn = self.peak = self.load = self.limit
        self.features = torch.stack(
            (
                self.parts.travel * 20,
                self.parts.pitch * 1000,
                self.parts.points[..., 0].abs().amax(1) * 40,
                self.parts.points[..., 1].abs().amax(1) * 40,
            ),
            1,
        )

    def _interpolate(self, x, z):
        t = (z * 1000 + 3).clamp(0, 82)
        k = t.long().clamp(max=81)
        return torch.lerp(x[k], x[k + 1], (t - k).view(len(t), *([1] * (x.ndim - 1))))

    def _sample_initial_state(self, count, generator=None):
        p = self.parts
        r = torch.rand(count, 4, device=self.device, generator=generator or self.rng)
        x = self._phys_state.new_zeros((count, self.nq + self.nv))
        scale = 1.0
        if self.curriculum and self.task in ("automate", "nist"):
            scale = min(1.0, 0.25 + 1.5 * self.interactions / self.curriculum)
        z = (p.travel + 0.001) * scale + 0.0002 * r[:, 0]
        z = torch.where(p.thread, p.travel + 0.001 + 0.0002 * r[:, 0], z)
        if self.removal:
            z = 0.0001 * r[:, 0]
        # Start thread entry just clear of the tip. Randomize the initial
        # lateral pose of both tool and free workpiece, never the target policy.
        xy = (r[:, 1:3] - 0.5) * (0.00008 if self.removal else 0.00055 * scale)
        adjust = self._interpolate(self.correction, z)[:, :2]
        x[:, : self.arm_dof] = self._interpolate(self.knots, z) + (
            xy[:, :, None] * adjust
        ).sum(1)
        x[:, self.j - 2 : self.j] = 0.008
        x[:, self.j : self.j + 3] = self.goal + torch.cat((xy, z[:, None]), 1)
        x[:, self.j + 3] = 1.0
        self.fresh = torch.stack((z, torch.zeros_like(z)), 1)
        self.fresh_limit = 5 + 5 * r[:, 3]
        return x

    def _reset_task_buffers(self, reset_mask):
        m = (
            torch.ones_like(self.held, dtype=torch.bool)
            if reset_mask is None
            else reset_mask
        )
        self.command = torch.where(m[:, None], self.fresh, self.command)
        self.limit = torch.where(m, self.fresh_limit, self.limit)
        self.held = torch.where(m, 0, self.held)
        self.turn, self.peak, self.load = [
            torch.where(m, 0.0, v) for v in (self.turn, self.peak, self.load)
        ]

    def reset(self, **kwargs: object) -> tuple[torch.Tensor, dict]:
        """Reset control clocks and start the paired training curriculum."""
        self.interactions = 0
        if kwargs.get("seed") is None:
            kwargs["seed"] = self._seed
        return super().reset(**kwargs)

    def _extra_checkpoint_tensors(self):
        return (
            self.command,
            self.limit,
            self.held,
            self.turn,
            self.peak,
            self.load,
            self.rng.get_state(),
            torch.tensor(self.interactions),
        )

    def _restore_extra_checkpoint_tensors(self, extra):
        self.command, self.limit, self.held, self.turn, self.peak, self.load = extra[:6]
        self.rng.set_state(extra[6].cpu())
        self.interactions = int(extra[7])

    def detach_state(self) -> torch.Tensor:
        """Break recurrent controller and unwrapped angle paths at the BPTT boundary."""
        self.command = self.command.detach()
        self.turn = self.turn.detach()
        return super().detach_state()

    def _action_to_ctrl(self, action):
        p = self.parts
        limit = torch.where(p.thread, 0.00012, 0.001)
        z = (self.command[:, 0] - limit * action[:, 2]).clamp(-0.001, 0.077)
        angle = self.command[:, 1] + action[:, 3] * torch.where(p.thread, 0.045, 0.009)
        angle = torch.where(p.thread, angle.clamp(-0.25, 7.8), angle.clamp(-0.14, 0.14))
        lateral = 0.0012 * action[:, :2]
        yaw = torch.zeros_like(angle) if self.rotary else -angle
        xyz = torch.cat((lateral, yaw[:, None]), 1)
        q = self._interpolate(self.refs, z) + (
            xyz[:, :, None] * self._interpolate(self.correction, z)
        ).sum(1)
        if self.rotary:
            q = torch.cat((q, angle[:, None]), 1)
        finger = 0.005 + 0.0015 * action[:, 4:5]
        self.command = torch.stack((z, angle), 1)
        return torch.cat((q, finger, finger), 1).clamp(
            self.ctrl_range[:, 0], self.ctrl_range[:, 1]
        )

    def _step_wrench(self, phys_state):
        force, load, depth, d = self.parts.contact(
            phys_state[:, self.j : self.nq], phys_state[:, -6:], self.goal
        )
        self.loads.append(load.detach())
        self.pen.append(depth.detach())
        self.last_load = load
        self.last_distance = d
        return torch.cat((self.blank, force[:, None, :]), 1)

    def _compute_obs(self, phys_state, xpos, xmat, con_out):
        return self._features(phys_state, self._prev_action, self._step_count)

    def _features(self, phys_state, previous, clock):
        delta = phys_state[:, self.j : self.j + 3] - self.goal
        command = torch.stack(
            (self.command[:, 0] * 20, self.command[:, 1] / 6, self.turn / 6), 1
        )
        cols = [
            phys_state,
            delta * 100,
            command,
            previous,
            clock[:, None] / self.max_episode_steps,
            self.features,
        ]
        if self.sensed:
            cols.append(torch.stack((self.load, self.limit), 1) * 0.1)
        return torch.cat(cols, 1)

    def _compute_reward_and_done(
        self,
        prev_state,
        next_state,
        xpos,
        xmat,
        action,
        prev_action,
        con_out,
        step_count,
    ):
        p = self.parts
        x = next_state
        pose = x[:, self.j : self.nq]
        offset = pose[:, :3] - self.goal
        lateral = offset[:, :2].norm(dim=1)
        z = offset[:, 2]
        tilt = 2 * pose[:, 4:6].norm(dim=1)
        old = prev_state[:, self.j : self.nq]
        turn = -_wrap(_yaw(pose[:, 3:]) - _yaw(old[:, 3:]))
        # Do not count a free spin entirely above the threaded tip.
        in_thread = (z <= p.travel + 0.0001) & (z >= -0.0004) & (lateral < 0.001)
        self.turn = self.turn + torch.where(p.thread & ~in_thread, 0.0, turn)
        self.load = torch.stack(self.loads).amax(0)
        self.peak = torch.maximum(self.peak, torch.stack(self.pen).amax(0))
        with torch.no_grad():
            rot = quat_wxyz_to_mat(pose[:, 3:])
            local = (con_out[..., 1:4] - pose[:, None, :3]) @ rot
            side = local[..., 1]
            mask = (local.abs().amax(-1) < 0.017) & (local[..., 0].abs() < 0.009)
            masks = torch.stack((mask & (side > 0.006), mask & (side < -0.006)), 2)
        f = torch.where(masks, con_out[..., 16:17], 0.0).sort(1).values.sum(1)
        grip = (f > 0.05).all(1)
        support = (f / (f + 1)).prod(1)
        angle = torch.where(
            p.thread, ((self.turn - 2 * pi) / (2 * pi)).abs(), _wrap(self.turn).abs()
        )
        axial = (z - p.travel - 0.002).abs() if self.removal else z.abs()
        aligned = (lateral < 0.00065) & (tilt < 0.045)
        engaged = (
            (z >= p.travel)
            if self.removal
            else (axial < torch.where(p.thread, 0.00035, 0.0008))
        )
        turned = torch.where(
            p.thread, (self.turn > 1.8 * pi) & (self.turn < 2.2 * pi), angle < 0.05
        )
        seated = aligned & engaged & turned
        valid = seated & grip & (self.peak < 0.0008)
        self.held = torch.where(valid, self.held + 1, 0)
        done = step_count >= self.max_episode_steps
        progress = (old[:, 2] - pose[:, 2]) * 1000
        if self.removal:
            progress = -progress
        # Three resolution levels measured on physical pose, never commanded targets.
        err = (
            axial + lateral + 0.012 * tilt + torch.where(p.thread, 0.004, 0.01) * angle
        )
        objective = (
            2 * torch.exp(-60 * err)
            + 3 * torch.exp(-350 * err)
            + 5 * torch.exp(-1500 * err)
        )
        reward = 1.5 * torch.exp(-1150 * lateral - 24 * tilt) + support * (
            1.0 + objective + progress.clamp(-1, 1) + 2 * seated.float()
        )
        if self.task in ("automate", "disassemble"):
            path_distance = (p.path - offset[:, None, :]).norm(dim=-1).amin(1)
            proximity = self.last_distance.abs().amin(1)
            distance_bonus = (
                torch.tanh(proximity * 500)
                if self.removal
                else torch.exp(-proximity * 800)
            )
            reward = reward + support * (
                torch.exp(-200 * path_distance) + 0.4 * distance_bonus
            )
        if self.sensed:
            reward = reward - 0.1 * (
                (self.last_load - self.limit).relu() + (self.load - self.limit).relu()
            )
        reward = (
            reward
            - 0.035 * (action - prev_action).square().sum(1)
            - 0.003 * action.square().sum(1)
        )
        info = dict(
            terminal_observation=self._features(next_state, action, step_count),
            success=done & (self.held >= 8),
            near=grip,
            lifted=aligned,
            reached=seated,
            height=z if self.removal else p.travel - z,
            finite=torch.isfinite(x).all(1),
            peak_um=self.peak * 1e6,
            error_mm=lateral * 1000,
            turn_rad=self.turn.detach(),
            axial_mm=axial * 1000,
        )
        if self.sensed:
            info.update(load_n=self.load, limit_n=self.limit)
        return reward, torch.zeros_like(done), done, info

    def step(self, action: torch.Tensor) -> tuple:
        """Recompute observations after the substep force and angle reductions."""
        self.interactions += self.num_envs
        self.loads = []
        self.pen = []
        obs, r, t, tr, info = super().step(action.clamp(-1, 1))
        # Do not leak a previous episode's force, angle or action after autoreset.
        obs = self._compute_obs(self._phys_state, None, None, None)
        return obs, r, t, tr, info
