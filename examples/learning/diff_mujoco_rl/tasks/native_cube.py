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

"""Isaac Lab v3.0.0 IsaacContrib-Lift-Cube-Franka on the rigid adjoint.

The joint-position task is defined by contrib/lift/{lift_env_cfg.py,
config/franka/joint_pos_env_cfg.py,mdp/rewards.py}. The input MJCF is the
converted robot, table and DexCube asset. The contact backend is MJWarp.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, NamedTuple

import mujoco
import numpy as np
import torch
from gymnasium.spaces import Box

from embodichain.learning.rl.env import DifferentiationSpec
from ..core.fk import BatchedMuJoCoFK
from .cube_drive import CubeDrive, DriveProfile, prepare_drive

__all__ = ["CubeStep", "NativeCubeTask", "NativeCubeEnv"]


class CubeStep(NamedTuple):
    """One pre-reset transition. Raw columns follow the upstream reward order."""

    reward: torch.Tensor
    raw: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
    hit: torch.Tensor
    nearest: torch.Tensor
    distance: torch.Tensor
    mean_z: torch.Tensor


class NativeCubeTask:
    """Panda joint control, state observations and original cube lift terms."""

    obs_dim = 36
    action_dim = 8
    step_dt = 0.02
    max_episode_steps = 250

    def __init__(
        self, device: str | torch.device = "cpu", dtype: torch.dtype = torch.float32
    ) -> None:
        self.q0 = torch.tensor(
            (0.0, -0.569, 0.0, -2.810, 0.0, 3.037, 0.741, 0.04, 0.04),
            device=device,
            dtype=dtype,
        )
        self._goal_rotation = self.q0.new_tensor((0.0, 0.0, 0.0, 1.0))

    def sample(
        self, home: torch.Tensor, n: int, generator: torch.Generator
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample a free cube and a fixed 5 s goal with a base-frame xyzw pose."""
        u = torch.rand(
            (n, 5), generator=generator, device=home.device, dtype=home.dtype
        )
        state = home.expand(n, -1).clone()
        state[:, 9] += 0.2 * u[:, 0] - 0.1
        state[:, 10] += 0.5 * u[:, 1] - 0.25
        xyz = torch.stack(
            (0.4 + 0.2 * u[:, 2], 0.5 * u[:, 3] - 0.25, 0.25 + 0.25 * u[:, 4]), dim=1
        )
        return state, torch.cat((xyz, self._goal_rotation.expand(n, -1)), dim=1)

    def targets(self, action: torch.Tensor) -> torch.Tensor:
        """Compute nine absolute targets. A zero finger action opens the hand.

        The discrete comparison has no surrogate derivative. The passive
        finger target is recorded even though the drive owns only finger one.
        """
        fingers = torch.where(action[:, 7:8] < 0.0, 0.0, self.q0[7:])
        return torch.cat((self.q0[:7] + 0.5 * action[:, :7], fingers), dim=1)

    def observe(
        self,
        q: torch.Tensor,
        qd: torch.Tensor,
        cube: torch.Tensor,
        goal: torch.Tensor,
        action: torch.Tensor,
    ) -> torch.Tensor:
        """Return relative joint states, cube xyz, goal pose and last raw action."""
        return torch.cat((q - self.q0, qd, cube, goal, action), dim=1)

    @staticmethod
    def evaluate(
        qd: torch.Tensor,
        cube: torch.Tensor,
        ee: torch.Tensor,
        goal: torch.Tensor,
        action: torch.Tensor,
        prev_action: torch.Tensor,
        step_count: torch.Tensor,
        penalty_weight: float | torch.Tensor = -1.0e-4,
    ) -> CubeStep:
        """Evaluate the measured state before resets using the old penalty weight.

        The reach, lift, coarse and fine tracking, action-rate and joint-speed
        columns have no time scaling. Only the weighted sum is integrated.
        """
        z = cube[:, 2]
        nearest = (cube - ee).norm(dim=1)
        distance = (cube - goal[:, :3]).norm(dim=1)
        lifted = z > 0.04
        reach = 1.0 - torch.tanh(nearest / 0.1)
        track = lifted * (1.0 - torch.tanh(distance / 0.3))
        fine = lifted * (1.0 - torch.tanh(distance / 0.05))
        rate = (action - prev_action).square().sum(dim=1)
        speed = qd.square().sum(dim=1)
        raw = torch.stack(
            (reach, lifted.to(reach.dtype), track, fine, rate, speed), dim=1
        )
        weighted = torch.stack(
            (
                reach,
                lifted.to(reach.dtype) * 15.0,
                track * 16.0,
                fine * 5.0,
                rate * penalty_weight,
                speed * penalty_weight,
            ),
            dim=1,
        )
        reward = weighted.sum(dim=1) * NativeCubeTask.step_dt
        return CubeStep(
            reward,
            raw,
            z < -0.05,
            step_count >= NativeCubeTask.max_episode_steps,
            lifted & (distance < 0.05),
            nearest,
            distance,
            z,
        )


class _CubeDynamics:
    """Check the MJCF-to-Newton mapping before constructing the adjoint."""

    def __init__(
        self,
        path: Path,
        num_envs: int,
        device: torch.device,
        drive_profile: DriveProfile = "authored",
    ) -> None:
        from dexsim.engine.newton_physics._pure_mujoco_forest_gpu import (
            PureMuJoCoForestGPUAdjoint,
        )
        from ..core.base_env import build_pure_mujoco_solver, make_adjoint_config

        xml, ratio, force_range = prepare_drive(path.read_text(), drive_profile)
        nu = 9 if drive_profile in ("legacy_split", "legacy_resolve") else 8
        authored = mujoco.MjModel.from_xml_string(xml)
        if authored.nkey != 1 or (authored.nq, authored.nv, authored.nu) != (
            16,
            15,
            nu,
        ):
            raise ValueError(
                "Expected an Isaac Lab Panda/DexCube scene with a home keyframe"
            )
        home = np.concatenate((authored.key_qpos[0], authored.key_qvel[0]))
        self.home = torch.as_tensor(home, dtype=torch.float32, device=device)
        self.solver = build_pure_mujoco_solver(
            xml,
            worlds=num_envs,
            dt=NativeCubeEnv.dt,
            device=str(device),
            nconmax=64,
            njmax=256,
            solver_iterations=int(authored.opt.iterations),
            jacobian="dense",
            cone="elliptic",
            deterministic=True,
            enable_multiccd=True,
            extra_mujoco_options={
                "ls_iterations": int(authored.opt.ls_iterations),
                "tolerance": float(authored.opt.tolerance),
            },
        )
        inner = self.solver.mujoco_solver
        self.model = m = inner.mj_model
        if (
            (m.nq, m.nv, m.nu, m.neq, m.nbody, m.ngeom) != (16, 15, nu, 9 - nu, 13, 16)
            or not m.body(9).name.endswith("panda_hand")
            or not m.body(12).name.endswith("DexCube")
            or not np.array_equal(m.jnt_qposadr, np.arange(10))
            or not np.array_equal(m.actuator_trnid[:, 0], np.arange(nu))
            or not np.allclose(m.body_mass, authored.body_mass, atol=1e-7)
            or not np.allclose(m.dof_armature, authored.dof_armature, atol=1e-7)
            or not np.allclose(m.actuator_gainprm, authored.actuator_gainprm, atol=1e-7)
            or not np.allclose(m.actuator_biasprm, authored.actuator_biasprm, atol=1e-7)
            or not np.allclose(
                m.actuator_forcerange, authored.actuator_forcerange, atol=1e-7
            )
            or m.npair != authored.npair
            or not np.allclose(m.pair_friction, authored.pair_friction, atol=1e-7)
            or not np.array_equal(m.geom_condim, authored.geom_condim)
        ):
            raise RuntimeError(
                "Newton import changed Panda/DexCube topology, drives or contacts"
            )
        # The builder's generic broad-phase gap can introduce large numbers
        # of inactive contacts in MJWarp. Preserve the authored zero gap.
        if not authored.geom_gap.any():
            m.geom_gap.fill(0.0)
            inner.mjw_model.geom_gap.fill_(0.0)
        self.adjoint = PureMuJoCoForestGPUAdjoint(
            self.solver,
            NativeCubeEnv.dt,
            config=make_adjoint_config(
                deterministic=True, unsupported_pair_policy="raise"
            ),
        )
        # A flat box must keep its contact manifold on the tabletop. The
        # matching overlay also records the SAT feature used by the VJP.
        if not getattr(self.adjoint, "box_features", False):
            raise RuntimeError(
                "Install the paired MJWarp SAT overlay and DexSim box-feature adjoint"
            )
        inner.mjw_model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
        self.fk = BatchedMuJoCoFK(m, device)
        self.drive = (
            CubeDrive(m, self.fk, ratio, force_range) if ratio is not None else None
        )

    def ee(self, state: torch.Tensor) -> torch.Tensor:
        xyz, rot = self.fk.forward(state[:, :16])
        return xyz[:, 9] + 0.1034 * rot[:, 9, :, 2]


class NativeCubeEnv:
    """Same-step vectorized environment with the Isaac Lab v3 rigid lift MDP.

    Args:
        num_envs: Number of parallel scenes.
        model_path: MJCF converted from the Panda, Seattle table and DexCube USDs.
        seed: Reset stream seed.
        training: Apply the common-step penalty curriculum on resets.
        ablation: In no_transfer mode, remove only the object-output to
            robot-input block of each physical substep's reverse derivative.
        drive_profile: Explicit diagnostic. Legacy uses historical drives on 6.2 geometry.
        device: Torch and MJWarp execution device.
    """

    robot = "native_cube"
    obs_dim = NativeCubeTask.obs_dim
    action_dim = NativeCubeTask.action_dim
    max_episode_steps = NativeCubeTask.max_episode_steps
    hz = 50
    dt = 0.01
    control_substeps = 2
    nq, nv, nu = 16, 15, 8
    differentiation_spec = DifferentiationSpec(
        mode="dynamics",
        lifecycle="same_step",
        step_dt=NativeCubeTask.step_dt,
        recurrent_grad=True,
        terminal_batch=True,
        checkpoint_replay=True,
    )

    def __init__(
        self,
        num_envs: int,
        *,
        model_path: str | Path,
        seed: int = 11,
        training: bool = True,
        ablation: Literal["full", "no_transfer"] = "full",
        drive_profile: DriveProfile = "authored",
        device: str | torch.device = "cuda:0",
    ) -> None:
        if ablation not in ("full", "no_transfer"):
            raise ValueError(f"Unknown cube ablation {ablation!r}")
        self.num_envs = num_envs
        self.training = training
        self.ablation = ablation
        self.device = torch.device(device)
        self.task = NativeCubeTask(self.device)
        self.drive_profile = drive_profile
        if drive_profile == "authored":
            self._dynamics = _CubeDynamics(Path(model_path), num_envs, self.device)
            self.drive = None
        else:
            self._dynamics = _CubeDynamics(
                Path(model_path), num_envs, self.device, drive_profile
            )
            self.nu = self._dynamics.model.nu
            self.drive = self._dynamics.drive
        self.adjoint = self._dynamics.adjoint
        self.mj_model = self._dynamics.model
        self.solver = self._dynamics.solver
        if not torch.equal(self._dynamics.home[:9], self.task.q0):
            raise ValueError("Expected the original Panda home pose")
        if ablation == "no_transfer":
            if not hasattr(self.adjoint, "robot_state_mask"):
                raise RuntimeError(
                    "The installed adjoint does not support a selective state VJP"
                )
            # Include both fingers in the robot, even though one is passive.
            self.adjoint.robot_state_mask = torch.cat(
                (
                    torch.arange(self.nq, device=self.device) < 9,
                    torch.arange(self.nv, device=self.device) < 9,
                )
            )
        self.single_observation_space = Box(
            -np.inf, np.inf, shape=(self.obs_dim,), dtype=np.float32
        )
        self.single_action_space = Box(
            -np.inf, np.inf, shape=(self.action_dim,), dtype=np.float32
        )
        self._reset_rng = torch.Generator(device=self.device)
        self.reset(seed=seed)
        # PPO issues an unseeded startup reset. Replay the APG reset stream.
        self._reset_rng.manual_seed(seed)

    @property
    def interactions(self) -> int:
        """Number of transitions since the last full reset."""
        return self.common_step * self.num_envs

    @property
    def _phys_state(self) -> torch.Tensor:
        return self.state

    def _observe(self) -> torch.Tensor:
        return self.task.observe(
            self.state[:, :9],
            self.state[:, 16:25],
            self.state[:, 9:12],
            self.goal,
            self._prev_action,
        )

    def _sample(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.task.sample(self._dynamics.home, self.num_envs, self._reset_rng)

    def reset(
        self, *, seed: int | None = None, options: Mapping[str, Any] | None = None
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Reset all scenes and the common curriculum clock."""
        del options
        if seed is not None:
            self._reset_rng.manual_seed(seed)
        self.common_step = 0
        self.state, self.goal = self._sample()
        self._prev_action = self.state.new_zeros((self.num_envs, self.action_dim))
        self._step_count = torch.zeros(
            self.num_envs, dtype=torch.int64, device=self.device
        )
        self._succeeded = torch.zeros_like(self._step_count, dtype=torch.bool)
        self.penalty_weight = self.state.new_tensor(-1e-4)
        return self._observe(), {}

    def _reset_rows(self, done: torch.Tensor) -> None:
        fresh, goal = self._sample()
        rows = done[:, None]
        self.state = torch.where(rows, fresh, self.state)
        self.goal = torch.where(rows, goal, self.goal)
        self._prev_action = torch.where(rows, 0.0, self._prev_action)
        self._step_count = torch.where(done, 0, self._step_count)
        self._succeeded = self._succeeded & ~done
        # CurriculumManager updates both global weights when any scene resets.
        # The transition that caused that reset used the previous weights.
        if self.training and self.common_step > 10_000:
            self.penalty_weight = torch.where(done.any(), -0.1, self.penalty_weight)

    def step(
        self, action: torch.Tensor
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]
    ]:
        """Advance two 10 ms ticks and expose pre-reset measurements.

        State packs qpos (9 robot joints, cube xyz and wxyz) then qvel
        (9 robot joints, 6 cube velocities). Hit is instantaneous. Success
        accumulates hits in one episode and a hit does not stop the episode.
        """
        action = action.to(device=self.device, dtype=torch.float32)
        targets = self.task.targets(action)
        ctrl = targets[:, : self.nu].contiguous()
        for _ in range(self.control_substeps):
            drive = self.drive
            if drive is None:
                self.state, _ = self.adjoint.step(self.state, ctrl)
            else:
                command = drive.command(self.state, ctrl)
                trial, _ = self.adjoint.step(self.state, command)
                metric = change = None
                if drive.effort is not None:
                    corrected, metric, change = drive.correct(
                        self.state, trial, command
                    )
                    trial, _ = self.adjoint.step(self.state, corrected)
                self.state = drive.integrate(self.state, trial, metric, change)
        self.common_step += 1
        self._step_count = self._step_count + 1
        ee = self._dynamics.ee(self.state)
        result = self.task.evaluate(
            self.state[:, 16:25],
            self.state[:, 9:12],
            ee,
            self.goal,
            action,
            self._prev_action,
            self._step_count,
            self.penalty_weight,
        )
        self._prev_action = action
        self._succeeded = self._succeeded | result.hit
        info = {
            "terminal_observation": self._observe(),
            "state": self.state,
            "goal": self.goal,
            "ee": ee,
            "control": targets,
            "raw": result.raw,
            "success": self._succeeded,
            "hit": result.hit.float(),
            "nearest": result.nearest,
            "distance": result.distance,
            "mean_z": result.mean_z,
            "finite": (
                torch.isfinite(self.state.detach()).all(dim=1)
                & torch.isfinite(result.reward)
            ).float(),
        }
        self._reset_rows(result.terminated | result.truncated)
        return self._observe(), result.reward, result.terminated, result.truncated, info

    def detach_state(self) -> torch.Tensor:
        """Cut the graph across rollout windows while preserving clock and history."""
        self.state = self.state.detach()
        self._prev_action = self._prev_action.detach()
        return self._observe()

    def capture_checkpoint_state(
        self,
    ) -> tuple[tuple[torch.Tensor, ...], dict[str, Any]]:
        """Capture the differentiable state, RNG and current manager counters."""
        return (self.state, self._prev_action, self.goal), {
            "step_count": self._step_count.clone(),
            "succeeded": self._succeeded.clone(),
            "common_step": self.common_step,
            "penalty_weight": self.penalty_weight.clone(),
            "rng": self._reset_rng.get_state(),
        }

    def restore_checkpoint_state(
        self, state_tensors: tuple[torch.Tensor, ...], metadata: Mapping[str, Any]
    ) -> torch.Tensor:
        """Restore an exact replay point without detaching the input tensors."""
        self.state, self._prev_action, self.goal = state_tensors
        self._step_count = metadata["step_count"].clone()
        self._succeeded = metadata["succeeded"].clone()
        self.common_step = metadata["common_step"]
        self.penalty_weight = metadata["penalty_weight"].clone()
        self._reset_rng.set_state(metadata["rng"])
        return self._observe()

    def close(self) -> None:
        """The environment owns the solver. Its Python references manage lifetime."""
