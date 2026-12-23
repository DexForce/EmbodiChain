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


def _bounded_command(command, action, travel, rotary, removal):
    """Rate-limit motion near the ends of the working stroke, allowing reversal."""
    z, yaw = command.unbind(1)
    if rotary:
        # One pitch per revolution is a reward criterion, not a gear constraint.
        rate = 0.000016 + 0.000044 * torch.sigmoid((z - travel - 0.00018) / 0.00007)
        z = (z - action[:, 2] * rate).clamp(-0.001, 0.077)
        return z, (yaw + 0.045 * action[:, 3]).clamp(-0.25, 7.8)
    end = travel + 0.002 if removal else torch.zeros_like(z)
    # Integrate the clipped value, never an unobservable excess. No attraction
    # to the end point: zero axial input leaves the command unchanged.
    rate = 0.00006 + 0.00040 * torch.tanh((z - end).abs() * 650)
    z = torch.minimum((z - rate * action[:, 2]).clamp_min(-0.00012), travel + 0.0023)
    return z, torch.lerp(yaw, 0.095 * action[:, 3], 0.1)


def _insertion_rates(
    z: torch.Tensor,
    measured_z: torch.Tensor,
    rotation: torch.Tensor,
    travel: torch.Tensor,
    pitch: torch.Tensor,
    gear: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Limit incremental travel at the mouth and seat without steering the part."""
    # The servo lags its command. Brake before the commanded bottom and avoid
    # building up a large following error on first entry into a tight bore.
    entry = torch.sigmoid((travel - z - 0.0022) / 0.0004)
    stroke = torch.sigmoid((z - 0.0026) / 0.0005)
    approach, feed = (0.00018, 0.00044) if gear else (0.00008, 0.00024)
    creep = 0.000008 if gear else 0.000003
    dz = creep + stroke * (approach - creep + (feed - approach) * entry)
    da = torch.full_like(z, 0.002)
    if gear:
        return dz, da

    # NIST mixes straight pegs and four thread pitches in every rollout.
    # Scale the R12 feed per revolution, keeping both actuators independent.
    thread = pitch > 0
    scale = torch.where(thread, pitch / 0.002, 1.0)
    feed_in = 0.0000015 + 0.0000145 * torch.tanh(z / (0.00045 * scale)).square()
    free = torch.sigmoid((z - travel - 0.00018) / 0.00007)
    feed_z, spin = _seating_rates(
        measured_z, rotation, scale * feed_in + 0.000044 * free
    )
    return torch.where(thread, feed_z, dz), torch.where(thread, spin, da)


def _load_cost(peak: torch.Tensor, limit: torch.Tensor) -> torch.Tensor:
    """Charge a transient impact even if the final substep is unloaded."""
    # Reserve headroom below the per-episode limit. Log growth bounds the
    # derivative of the penalty on exceptionally large contact impulses.
    excess = torch.nn.functional.softplus(8 * (peak / limit - 0.75)) / 8
    return 12 * torch.log1p((2 * excess).square())


def _thread_score(z, turn, travel, pitch):
    """Measure the free body's rotation inside the thread and pitch lag."""
    turns = turn / (2 * pi)
    depth = (travel - z) / pitch
    mismatch = depth - turns

    def smooth_abs(x):
        return (x.square() + 0.0025).sqrt()

    return (
        6 * (1 - smooth_abs(1 - turns))
        - 3 * smooth_abs(mismatch)
        - 4 * torch.relu(depth - 1).square()
        + 2 * torch.exp(-30 * (turns - 1).square() - 24 * mismatch.square())
    )


def _settling_score(
    z: torch.Tensor,
    angle: torch.Tensor,
    dz: torch.Tensor,
    turn: torch.Tensor,
    axial_gap: torch.Tensor,
    centered: torch.Tensor,
) -> torch.Tensor:
    """Credit stable seating and penalize stored axial strain near one turn.

    Predict drift over 32 control steps. An accumulating servo/workpiece
    separation can pull a seated part out before its measured velocity rises.
    Both signs of tracking error are costly. No controller action is imposed.
    """
    height = z / 0.00035
    rotation = angle / (0.2 * pi)
    seat = centered * torch.exp(-0.5 * (height.square() + rotation.square()))
    future_height = height + 32 * dz / 0.00035
    future_rotation = rotation + 32 * turn / (0.2 * pi)
    future = torch.exp(-0.5 * (future_height.square() + future_rotation.square()))
    strain = torch.log1p((axial_gap / 0.00085).square())
    return seat * (4.0 + 4.0 * future - 3.0 * strain)


def _seating_rates(
    z: torch.Tensor,
    rotation: torch.Tensor,
    axial_rate: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Slow the incremental drive as the workpiece approaches its seat.

    The servo can lead the engaged angle by tens of degrees. Use measured
    motion for braking. Both gains remain positive even after overtravel,
    so either direction is still available and zero input holds the target.
    """
    axial = torch.sigmoid((z - 0.00010) / 0.000045)
    angular = torch.sigmoid((2 * pi - rotation - 0.68) / 0.115)
    dz = 0.00000024 + (axial_rate - 0.00000024) * axial
    da = 0.00030 + 0.04470 * angular
    return dz, da


def _retention_score(
    z: torch.Tensor,
    angle: torch.Tensor,
    dz: torch.Tensor,
    turn: torch.Tensor,
    axial_gap: torch.Tensor,
    drive_z: torch.Tensor,
    drive_angle: torch.Tensor,
    centered: torch.Tensor,
    phase: torch.Tensor,
) -> torch.Tensor:
    """Score the current seat and short-term drift in units of test tolerances.

    The late weight makes losing a good seat expensive even after early
    progress. Charge continued servo travel in both directions, including
    when compliance initially hides the motion from the workpiece.
    """

    def margin(h: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(5 * (1 - (h / 0.00035).square())) * torch.sigmoid(
            5 * (1 - (a / (0.2 * pi)).square())
        )

    seated = centered * margin(z, angle)
    forecast = margin(z + 32 * dz, angle + 32 * turn)
    # A tiny persistent drive can still cross the boundary over the hold.
    # Only charge travel away from the center, leaving corrections available.
    axial = (z / 0.00035 * (150 * drive_z / 0.00035)).relu()
    rotary = (angle / (0.2 * pi) * (150 * drive_angle / (0.2 * pi))).relu()
    strain = torch.log1p((axial_gap / 0.00085).square())
    late = phase.pow(6)
    risk = torch.log1p(axial + rotary)
    return (
        (6 + 36 * late) * seated * (0.6 + 0.4 * forecast)
        - (2 + 6 * late) * centered * margin(z / 2, angle / 2) * risk
        - 1.5 * strain
    )


class CADAssembly(DiffMuJoCoBaseEnv):
    """Train on assembly or removal from a pregrasp, with no imposed workpiece motion."""

    action_dim = 5
    obs_dim = 1
    robot = "cad"
    _ticks_per_ms = 1
    use_end_contacts = True
    wrench_grad = True
    force_grad = True
    load_feedback = False

    def _control_timing(self) -> tuple[float, int]:
        return 0.001 / self._ticks_per_ms, 10 * self._ticks_per_ms

    def _retention_rates(
        self, height: torch.Tensor, axial_rate: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _seating_rates(height, self.turn, axial_rate)

    def __init__(
        self,
        task: str,
        num_envs: int,
        *,
        seed: int = 0,
        curriculum_steps: int = 0,
        device: str = "cuda:0",
        variant: str = "original",
    ) -> None:
        self.profiled = variant == "r13"
        if self.profiled and task not in ("forge_gear", "nist"):
            raise ValueError("R13 assembly requires forge_gear or nist")
        self.retention = variant == "r12"
        self.settling = variant in ("r11", "r12")
        if self.settling and task not in ("nut", "forge_nut"):
            raise ValueError("R11/R12 require a threaded assembly task")
        self.r9 = variant in ("r9", "r10", "r11", "r12")
        self.revised_ctrl = variant in (
            "control",
            "revised",
            "r9",
            "r10",
            "r11",
            "r12",
            "r13",
        )
        self.revised_reward = variant in (
            "reward",
            "revised",
            "r9",
            "r10",
            "r11",
            "r12",
            "r13",
        )
        self.task = task
        self.sensed = task.startswith("forge_")
        self.rotary = task.endswith("nut") or task == "nist"
        self.removal = task == "disassemble"
        arm = task if task.startswith(("ur10e", "rizon")) else "panda"
        self.arm_dof = 6 if arm.startswith("ur10e") else 7
        self.j = self.arm_dof + int(self.rotary) + 2
        self.obs_dim = 2 * self.j + 13 + 3 + 3 + 5 + 1 + 4 + int(self.sensed) * 2
        if self.r9 or self.profiled:
            self.obs_dim += 6
        dt, substeps = self._control_timing()
        super().__init__(
            xml=assembly_scene(arm, self.rotary),
            num_envs=num_envs,
            dt=dt,
            control_substeps=substeps,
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
        if variant in ("r10", "r11", "r12", "r13"):
            self._use_box_manifold()
        self.parts = PartBatch(
            ASSETS / "contact",
            task,
            num_envs,
            self.device,
            smooth=self.settling or (self.profiled and self.rotary),
        )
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

    def _use_box_manifold(self) -> None:
        """Select primitive SAT only for the plane and boxed gripper/handle model."""
        import mujoco

        m = self.mj_model
        expected = ("palm", "left_finger_pad", "right_finger_pad", "handle")
        if (
            (not self.profiled and self.task not in ("nut", "forge_nut"))
            or m.ngeom != 5
            or m.npair
            or m.geom_type[0] != mujoco.mjtGeom.mjGEOM_PLANE
            or any(
                m.geom_type[i] != mujoco.mjtGeom.mjGEOM_BOX
                or name not in m.geom(i).name
                for i, name in enumerate(expected, 1)
            )
        ):
            raise ValueError(
                "SAT requires the validated Panda gripper and carrier scene"
            )
        if not getattr(self.adjoint, "box_features", False):
            raise RuntimeError(
                "Install the paired SAT overlay and DexSim box-feature VJP"
            )
        self.adjoint._mw.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)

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
        self.load = self.load.detach()
        return super().detach_state()

    def _action_to_ctrl(self, action):
        p = self.parts
        if self.profiled:
            z0, angle0 = self.command.unbind(1)
            measured_z = self._phys_state[:, self.j + 2] - self.goal[2]
            dz, da = _insertion_rates(
                z0, measured_z, self.turn, p.travel, p.pitch, self.task == "forge_gear"
            )
            self._drive_z = -dz * action[:, 2]
            self._drive_angle = da * action[:, 3]
            z = (z0 + self._drive_z).clamp(-0.001, 0.077)
            yaw = angle0 + self._drive_angle
            angle = torch.where(p.thread, yaw.clamp(-0.25, 7.8), yaw.clamp(-0.14, 0.14))
        elif self.r9:
            # Scale incremental control close to the target. Both signs remain
            # available, with no automatic alignment or target command.
            z0, angle0 = self.command.unbind(1)
            slow_z = torch.tanh(z0 / 0.00045).square()
            slow_yaw = torch.tanh((angle0 - 2 * pi) / 0.60).square()
            entry = torch.sigmoid((z0 - p.travel - 0.00018) / 0.00007)
            dz = 0.0000015 + 0.0000145 * slow_z + 0.000044 * entry
            da = 0.003 + 0.042 * slow_yaw
            if self.retention:
                measured_z = self._phys_state[:, self.j + 2] - self.goal[2]
                dz, da = self._retention_rates(measured_z, dz)
            drive_z = dz * action[:, 2]
            drive_angle = da * action[:, 3]
            if self.retention:
                # Preserve requests even at actuator saturation. These are
                # recomputed on each step, including checkpoint replays.
                self._drive_z = -drive_z
                self._drive_angle = drive_angle
            z = (z0 - drive_z).clamp(-0.0006, 0.077)
            angle = (angle0 + drive_angle).clamp(-0.25, 7.8)
        elif self.revised_ctrl:
            z, angle = _bounded_command(
                self.command, action, p.travel, self.rotary, self.removal
            )
        else:
            limit = torch.where(p.thread, 0.00012, 0.001)
            z = (self.command[:, 0] - limit * action[:, 2]).clamp(-0.001, 0.077)
            angle = self.command[:, 1] + action[:, 3] * torch.where(
                p.thread, 0.045, 0.009
            )
            angle = torch.where(
                p.thread, angle.clamp(-0.25, 7.8), angle.clamp(-0.14, 0.14)
            )
        return self._joint_targets(action, z, angle)

    def _grip_ramp(self):
        return (self._step_count / 8.0).clamp(0, 1)[:, None]

    def _retention_motion(self, dz, turn):
        return self._drive_z, self._drive_angle

    def _joint_targets(self, action, z, angle, origin=None):
        lateral = (0.0006 if self.profiled else 0.0012) * action[:, :2]
        if origin is not None:
            lateral = lateral + origin
        yaw = torch.zeros_like(angle) if self.rotary else -angle
        xyz = torch.cat((lateral, yaw[:, None]), 1)
        q = self._interpolate(self.refs, z) + (
            xyz[:, :, None] * self._interpolate(self.correction, z)
        ).sum(1)
        if self.rotary:
            q = torch.cat((q, angle[:, None]), 1)
        finger = 0.005 + 0.0015 * action[:, 4:5]
        if self.r9 or self.profiled:
            # Ease into the normal grip force without opening the initial grasp.
            ramp = self._grip_ramp()
            finger = torch.lerp(torch.full_like(finger, 0.0067), finger, ramp)
        self.command = torch.stack((z, angle), 1)
        return torch.cat((q, finger, finger), 1).clamp(
            self.ctrl_range[:, 0], self.ctrl_range[:, 1]
        )

    def _step_wrench(self, phys_state):
        force, load, depth, d = self.parts.contact(
            phys_state[:, self.j : self.nq], phys_state[:, -6:], self.goal
        )
        self.loads.append(
            load
            if self.revised_reward and self.sensed and self.force_grad
            else load.detach()
        )
        self.pen.append(depth if self.revised_reward else depth.detach())
        self.last_load = load
        self.last_distance = d
        if not self.wrench_grad:
            force = force.detach()
        return torch.cat((self.blank, force[:, None, :]), 1)

    def _compute_obs(self, phys_state, xpos, xmat, con_out):
        return self._features(phys_state, self._prev_action, self._step_count)

    def _observation_phase(self, clock: torch.Tensor) -> torch.Tensor:
        return clock / self.max_episode_steps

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
            self._observation_phase(clock[:, None]),
            self.features,
        ]
        if self.r9 or self.profiled:
            yaw_error = self.turn - 2 * pi
            if self.profiled:
                yaw_error = torch.where(
                    self.parts.thread, yaw_error, 10 * _wrap(self.turn)
                )
            cols.append(
                torch.stack(
                    (
                        delta[:, 2] * 1000,
                        yaw_error / 0.5,
                        phys_state[:, -4] * 500,
                        phys_state[:, -1] / 4,
                        (self.command[:, 0] - delta[:, 2]) * 1000,
                        (self.held / 8).clamp_max(1),
                    ),
                    1,
                )
            )
        if self.sensed:
            cols.append(torch.stack((self.load, self.limit), 1) * 0.1)
        return torch.cat(cols, 1)

    def _grip_score(self, force: torch.Tensor) -> torch.Tensor:
        return (force / (force + 1)).prod(1)

    def _contact_cost(self, peak_load: torch.Tensor) -> torch.Tensor:
        if self.profiled:
            return _load_cost(peak_load, self.limit)
        return 0.25 * (peak_load - self.limit).relu()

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
        peak_load = torch.stack(self.loads).amax(0)
        # The sensed load is an input to the next action. In feedback studies
        # only cut this recurrent edge on reset or at the BPTT boundary.
        self.load = peak_load if self.load_feedback else peak_load.detach()
        depths = torch.stack(self.pen)
        self.peak = torch.maximum(self.peak, depths.detach().amax(0))
        with torch.no_grad():
            rot = quat_wxyz_to_mat(pose[:, 3:])
            local = (con_out[..., 1:4] - pose[:, None, :3]) @ rot
            side = local[..., 1]
            mask = (local.abs().amax(-1) < 0.017) & (local[..., 0].abs() < 0.009)
            masks = torch.stack((mask & (side > 0.006), mask & (side < -0.006)), 2)
        f = torch.where(masks, con_out[..., 16:17], 0.0).sort(1).values.sum(1)
        grip = (f > 0.05).all(1)
        if not self.force_grad:
            f = f.detach()
        support = self._grip_score(f)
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
        if self.revised_reward:
            # Smooth margins on *measured* motion. Retain the original hard
            # terminal test, including the all-time peak penetration veto.
            if self.profiled:
                distance = axial / torch.where(p.thread, 0.00035, 0.0008)
                orientation = angle / torch.where(p.thread, 0.10, 0.05)
            else:
                distance = axial / (0.00035 if self.rotary else 0.0008)
                orientation = angle / (0.10 if self.rotary else 0.05)
            centered = torch.exp(
                -0.5 * ((lateral / 0.00065).square() + (tilt / 0.045).square())
            )
            at_goal = centered * torch.exp(
                -0.5 * (distance.square() + orientation.square())
            )
            speed = (pose[:, :3] - old[:, :3]).norm(dim=1) / 0.00016
            still = torch.exp(-speed.square() - (turn / 0.009).square())
            advance = (
                old[:, 2] - self.goal[2] - (p.travel + 0.002 if self.removal else 0.0)
            ).abs() - axial
            # Penalize near-limit contact over all physics substeps, even if
            # the final configuration has already separated.
            margin = torch.nn.functional.softplus((depths - 0.00054) / 0.00009)
            violation = 6 * torch.tanh(margin / 3).square().mean(0)
            if self.profiled:
                # Progress is measured on the workpiece, including straight
                # pegs sharing a spindle with nuts. Penalize even brief impacts.
                progress_score = (
                    6 * (1 - axial / p.travel) - 1.5 * torch.tanh(orientation).square()
                )
                violation = violation + 6 * torch.nn.functional.softplus(
                    (depths.amax(0) - 0.00060) / 0.00008
                )
            elif self.rotary:
                progress_score = _thread_score(z, self.turn, p.travel, p.pitch)
            else:
                progress_score = (
                    4 * torch.exp(-75 * axial)
                    + 2 * torch.exp(-700 * axial)
                    - 1.5 * torch.tanh(orientation).square()
                )
            reward = (
                1.5 * centered
                + support
                * (
                    1
                    + progress_score
                    + 2 * torch.tanh(advance * 2000)
                    + at_goal * (4 + 3 * still)
                    + 0.25 * self.held.clamp(max=8)
                )
                - violation
                - 2 * (self.peak >= 0.0008).float()
            )
            if self.r9 or (self.profiled and self.rotary):
                straight_reward = reward
                # Inactive torch.where branches still participate in backward.
                # A straight peg has zero pitch, so use a finite denominator.
                if self.profiled:
                    pitch = torch.where(p.thread, p.pitch, p.travel)
                    progress_score = _thread_score(z, self.turn, p.travel, pitch)
                # Reward motion of the part, including signed velocity at the
                # working surface. The strict terminal guard stays independent.
                dz = z - (old[:, 2] - self.goal[2])
                rot_err = self.turn - 2 * pi
                forecast_z = z + 8 * dz
                forecast_turn = rot_err + 8 * turn

                def margin(zerr, angle_err):
                    return centered * torch.exp(
                        -0.5 * ((zerr / 0.00032).square() + (angle_err / 0.49).square())
                    )

                steady = torch.exp(
                    -0.5 * ((dz / 0.000009).square() + (turn / 0.016).square())
                )
                synchronization = (dz + turn * p.pitch / (2 * pi)) / 0.000020
                lag_cost = torch.tanh(synchronization).square() * torch.sigmoid(
                    (p.travel - z) / 0.00015
                )
                overshoot = (-z / 0.00035).relu().square() + (
                    rot_err / 0.56
                ).relu().square()
                close = margin(z, rot_err)
                reward = (
                    1.5 * centered
                    + 0.65 * support
                    + progress_score
                    + 1.8 * torch.tanh(advance * 2000)
                    + close * (4 + 6 * steady)
                    + 3 * margin(forecast_z, forecast_turn)
                    - 0.8 * lag_cost
                    - 3 * torch.log1p(overshoot)
                    - violation
                    - 2 * (self.peak >= 0.0008).float()
                )
                if self.retention or self.profiled:
                    reward = reward + _retention_score(
                        z,
                        rot_err,
                        dz,
                        turn,
                        self.command[:, 0] - z,
                        *self._retention_motion(dz, turn),
                        centered,
                        step_count / self.max_episode_steps,
                    )
                elif self.settling:
                    reward = reward + _settling_score(
                        z, rot_err, dz, turn, self.command[:, 0] - z, centered
                    )
                if self.profiled:
                    reward = torch.where(p.thread, reward, straight_reward)
            if self.sensed:
                reward = reward - self._contact_cost(peak_load)
        else:
            progress = (old[:, 2] - pose[:, 2]) * 1000
            if self.removal:
                progress = -progress
            # Three resolution levels measured on physical pose, never commanded targets.
            err = (
                axial
                + lateral
                + 0.012 * tilt
                + torch.where(p.thread, 0.004, 0.01) * angle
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
                    (self.last_load - self.limit).relu()
                    + (self.load - self.limit).relu()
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
        if self.r9 or self.profiled:
            info["raw_turn_delta"] = turn.detach()
        if self.sensed:
            info.update(load_n=self.load.detach(), limit_n=self.limit)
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
