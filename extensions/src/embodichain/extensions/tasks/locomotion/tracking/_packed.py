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

"""Packed motion tracking with forward-only physical collection and clip-local resets."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, TYPE_CHECKING
import xml.etree.ElementTree as ET

import numpy as np
import torch
from tensordict import TensorDict
from torch import Tensor

from embodichain.extensions.robots._motion import TrackingProfile
from embodichain.lab.gym.envs import EmbodiedEnvCfg
from embodichain.utils.math import matrix_from_quat, quat_from_euler_xyz, quat_mul

if TYPE_CHECKING:
    from .motion_tracking import MotionTrackingEnv

__all__: list[str] = []


@contextmanager
def prepare_packed(cfg: EmbodiedEnvCfg, profile: TrackingProfile) -> Iterator[str]:
    """Validate before allocating a world and compile a mesh-free training asset."""
    missing = {"stiffness", "damping", "armature"} - profile.drives.keys()
    if missing:
        raise ValueError(f"Missing packed drive tables: {sorted(missing)}")
    if (
        not cfg.sim_cfg.headless
        or cfg.sim_cfg.render_cfg.renderer not in ("auto", "no-render")
        or cfg.sim_cfg.arena_space != 0
    ):
        raise ValueError(
            "Packed tracking requires headless, colocated, isolated arenas."
        )
    if (
        not cfg.sim_cfg.enable_ground_plane
        or cfg.sim_cfg.arena_collision_policy != "isolated"
    ):
        raise ValueError("Packed tracking needs an isolated ground plane.")
    robot = profile.prepare_robot(cfg.robot)
    robot.uid = cfg.robot.uid
    cfg.robot = robot
    urdf = Path(robot.fpath).read_text()
    with TemporaryDirectory() as scratch:
        xml = ET.fromstring(urdf)
        for link in xml.iterfind("link"):
            for visual in link.findall("visual"):
                link.remove(visual)
        path = Path(scratch) / "physical.urdf"
        ET.ElementTree(xml).write(path, encoding="utf-8")
        robot.fpath = str(path)
        yield urdf


def _state(x: Tensor) -> dict[str, Tensor]:
    """Map a MuJoCo free joint (WXYZ, local gyro) to world-frame tracking state."""
    nq = (x.shape[-1] + 1) // 2
    rot = matrix_from_quat(x[..., 3:7].roll(-1, dims=-1))
    return dict(
        pos=x[..., :3],
        rot=rot,
        q=x[..., 7:nq],
        v=x[..., nq : nq + 3],
        w=(rot @ x[..., nq + 3 : nq + 6, None]).squeeze(-1),
        qd=x[..., nq + 6 :],
    )


def _pack(s: dict[str, Tensor]) -> Tensor:
    local = (s["rot"].transpose(-1, -2) @ s["w"][..., None]).squeeze(-1)
    return torch.cat(
        (s["pos"], s["quat"].roll(1, dims=-1), s["q"], s["v"], local, s["qd"]), -1
    )


class PackedState:
    """Forward dynamics and contiguous rollout buffers owned by MotionTrackingEnv."""

    def __init__(self, env: MotionTrackingEnv) -> None:
        self.task, self.motion, self.options = env.task, env.motion, env.motion_cfg
        self.rest, self.scale, self.profile = env.rest, env.scale, env.profile
        self.device, self.num_envs = env.device, env.num_envs
        self.sampler = env.start_sampler
        self._elapsed_steps = env._elapsed_steps
        self.nq = 7 + self.task.dof
        from dexsim.engine.newton_physics.backend_registry import get_newton_backend

        from ._forward import ForwardDynamics

        solver = get_newton_backend(env.sim.get_world()).mujoco_solver
        self.model = solver.mj_model
        m = self.model
        self.profile.validate_model(m)
        if (
            m.nu != self.task.dof
            or m.nmesh
            or not np.array_equal(
                m.actuator_trnid[:, 0], np.arange(1, self.task.dof + 1)
            )
        ):
            raise ValueError("Unexpected packed tracking mesh or actuator mapping.")
        calibrated = self.profile.drives
        for key, actual in (
            ("stiffness", m.actuator_gainprm[:, 0]),
            ("damping", -m.actuator_biasprm[:, 2]),
            ("armature", m.dof_armature[6:]),
        ):
            if not np.allclose(
                actual, [calibrated[key][name] for name in env.names], rtol=1e-5
            ):
                raise ValueError(
                    f"packed tracking {key} calibration did not reach the solver"
                )
        self._physics = ForwardDynamics(
            solver,
            self.device,
            dt=env.step_dt / env.solver_steps,
            substeps=env.solver_steps,
        )
        self.ids = torch.arange(self.num_envs, device=self.device)
        frames = torch.arange(self.motion.num_frames, device=self.device)
        self.clip_ids = self.motion.clip_ids(frames)
        self.lo = self.motion.starts[self.clip_ids]
        self.hi = self.motion.ends[self.clip_ids] - 1
        self.reference = _pack(self.motion.frame(frames))
        self._control_q = self._control_references()
        self.reset_scale = self.rest.new_tensor(
            [0.05, 0.05, 0.01, 0.1, 0.1, 0.2, 0.5, 0.5, 0.2, 0.52, 0.52, 0.78]
        )
        self.discount = self.options.gamma

    def _control_references(self) -> Tensor:
        """Keep raw motion intact for goals, resets and rewards. Mask controls once."""
        q = self.reference[:, 7 : self.nq]
        if self.options.full_reference_residual or not self.profile.absolute_joints:
            return q
        return torch.where(self.task.reference_weight.bool(), q, self.rest)

    def targets(self, f: Tensor) -> Tensor:
        """Return next-frame reference angles without crossing clip boundaries."""
        return self._control_q[torch.minimum(f + 1, self.hi[f])]

    def model_control(self, frame: Tensor, action: Tensor) -> Tensor:
        """Normalize the next reference exactly as in measured replay."""
        return (self.targets(frame) - self.rest) / self.scale + action.clamp(-16, 16)

    def _observation_tensors(
        self,
        state: dict[str, Tensor],
        reference: dict[str, Tensor],
        f: Tensor,
        history: Tensor,
        features: Tensor,
    ) -> tuple[Tensor, Tensor]:
        future = self.motion.future(f, self.task.future_offsets)
        goal, critic_goal = self.task.goals(state, reference, future)
        return torch.cat((history.flatten(1), goal), -1), torch.cat(
            (features, critic_goal), -1
        )

    def observe(
        self,
        state: dict[str, Tensor],
        f: Tensor,
        history: Tensor,
        *,
        actor_only: bool = False,
        links: Any = None,
        features: Tensor | None = None,
        reference: dict[str, Tensor] | None = None,
    ) -> TensorDict | Tensor:
        """Build the same actor and privileged critic inputs in both rollout paths."""
        if reference is None:
            reference = self.motion.frame(f)
        if actor_only:
            future = self.motion.future(f, self.task.future_offsets)
            goal = self.task.goal(
                state,
                future,
                position_frame=reference if self.task.reference_displacement else None,
            )
            return torch.cat((history.flatten(1), goal), -1)
        if features is None:
            features = self.task.features(state, links)
        actor, critic = self._observation_tensors(
            state, reference, f, history, features
        )
        return TensorDict(
            dict(policy=actor, critic=critic), batch_size=[len(f)], device=self.device
        )

    def capture_transition_start(self) -> dict[str, Any]:
        """The step replaces these buffers, so no clones are needed."""
        return dict(
            state=_state(self.x),
            frame=self.frame,
            previous_action=self.prev,
            bias=self.bias,
        )

    def _noise(self, value: Tensor) -> Tensor:
        return 2 * torch.rand(value.shape, generator=self.rng, device=self.device) - 1

    def _sample(self, n: int) -> Tensor:
        if self.options.adaptive_sampling:
            return self.sampler.sample(n, self.rng)
        clip = torch.randint(
            self.motion.num_clips, (n,), device=self.device, generator=self.rng
        )
        return self.motion.starts[clip]

    @torch.no_grad()
    def _fresh(self, f: Tensor) -> tuple[Tensor, ...]:
        x = self.reference[f]
        a = torch.zeros_like(x[:, 7 : self.nq])
        bias = torch.zeros_like(a)
        if self.options.reset_noise:
            noise = self._noise(x[:, :12]) * self.reset_scale
            x[:, :3] += noise[:, :3]
            q = quat_from_euler_xyz(*noise[:, 3:6].unbind(1))
            x[:, 3:7] = quat_mul(q, x[:, 3:7].roll(-1, 1)).roll(1, 1)
            x[:, 7 : self.nq] = (x[:, 7 : self.nq] + 0.1 * self._noise(a)).clamp(
                *self.task.soft_limits.T
            )
            x[:, self.nq : self.nq + 3] += noise[:, 6:9]
            w = _state(self.reference[f])["w"] + noise[:, 9:12]
            x[:, self.nq + 3 : self.nq + 6] = (
                _state(x)["rot"].transpose(1, 2) @ w[:, :, None]
            ).squeeze(-1)
            bias = 0.01 * self._noise(a)
        proprio = self.task.observation(_state(x), a, bias)
        if self.options.observation_noise:
            proprio += self._noise(proprio) * self.task.noise_scale
        return x, a, bias, proprio[:, None].repeat(1, self.task.cfg.history_steps, 1)

    def _replace(self, ids: Tensor, frames: Tensor) -> None:
        fresh = self._fresh(frames)
        full = len(ids) == self.num_envs
        for key, value in zip(("x", "prev", "bias", "history"), fresh, strict=True):
            setattr(
                self,
                key,
                value if full else getattr(self, key).index_copy(0, ids, value),
            )
        if full:
            self.frame = frames.clone()
            self.first = frames.clone()
            self.gain = self.rest.new_zeros(self.num_envs)
        else:
            self.frame = self.frame.index_copy(0, ids, frames)
            self.first[ids] = frames
            self.gain[ids] = 0
        self._elapsed_steps[ids] = 0
        self.obs = self.observe(_state(self.x), self.frame, self.history)

    def set_rows(self, ids: Tensor, x: Tensor) -> None:
        """Inject a physical state without advancing time or replacing other rows."""
        self.x = self.x.index_copy(0, ids, x)
        self.history[ids, -1] = self.task.observation(
            _state(x), self.prev[ids], self.bias[ids]
        )
        self.obs = self.observe(_state(self.x), self.frame, self.history)

    def reset_rows(
        self, ids: Tensor, generator: torch.Generator, frames: Tensor | None
    ) -> None:
        """Initialize packed rows from the environment RNG or explicit clip frames."""
        self.rng = generator
        if frames is None:
            frames = self._sample(len(ids))
        else:
            frames = torch.as_tensor(frames, device=self.device, dtype=torch.long)
            if (
                frames.shape != ids.shape
                or bool(((frames < 0) | (frames >= self.motion.num_frames)).any())
                or bool((frames >= self.hi[frames]).any())
            ):
                raise ValueError("Every reset frame needs a successor within the clip.")
        if len(ids) == self.num_envs:
            # Keep the supplied frame-to-row mapping for permuted full batches.
            frames = frames[ids.argsort()]
            ids = self.ids
        self._replace(ids, frames)

    def advance(self, x: Tensor, f: Tensor, action: Tensor) -> tuple[Tensor, Tensor]:
        """Apply the policy residual to next-frame joint targets for one control interval."""
        control = self.targets(f) + self.scale * action.clamp(-16, 16)
        return self._physics(x, control)

    @torch.no_grad()
    def transition(
        self, action: Tensor, max_episode_steps: int
    ) -> tuple[TensorDict, Tensor, Tensor, Tensor, dict]:
        """Retain pre-reset terminal states for replay and timeout bootstrap."""
        if action.shape != (self.num_envs, self.task.dof):
            raise ValueError("Expected one residual per joint and environment.")
        x, ok = self.advance(self.x, self.frame, action)
        f = self.frame + 1
        s = _state(x)
        target = self.motion.frame(f)
        links = self.task.links(s)
        reward, _ = self.task.reward(s, target, action, self.prev, links)
        failed, continuation = self.task.termination(s, target)
        valid = ok & x.isfinite().all(1) & action.isfinite().all(1) & reward.isfinite()
        if not bool(valid.all()):
            raise FloatingPointError(
                "Non-finite packed tracking state, action, contact or reward"
            )
        term = failed | (f >= self.hi[self.frame])
        self._elapsed_steps.add_(1)
        timeout = (self._elapsed_steps >= max_episode_steps) & ~term
        obs = self.task.observation(s, action, self.bias)
        if self.options.observation_noise:
            obs = obs + self._noise(obs) * self.task.noise_scale
        h = torch.cat((self.history[:, 1:], obs[:, None]), 1)
        before = self.observe(s, f, h, links=links, reference=target)
        self.x, self.prev, self.frame, self.history = x, action, f, h
        info = dict(
            terminal_observation=before,
            terminal_observation_mask=timeout,
            continuation=continuation * (~term).float(),
            successor=x,
        )
        self.gain += reward.detach() * self.discount ** (self._elapsed_steps - 1)
        ids = torch.where(term | timeout)[0]
        if len(ids) and self.options.adaptive_sampling:
            start = self.first[ids]
            n = (self.hi[start] - start).clamp(1, max_episode_steps)
            self.sampler.update(
                start,
                self.gain[ids]
                / (
                    self.task.max_step_reward
                    * (1 - self.discount**n)
                    / (1 - self.discount)
                ),
            )
        if len(ids):
            self._replace(ids, self._sample(len(ids)))
        else:
            self.obs = before
        return self.obs, reward, term, timeout, info
