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

from collections.abc import Callable, Iterator

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
import xml.etree.ElementTree as ET

import gymnasium as gym
import numpy as np
import torch
from tensordict import TensorDict
from torch import Tensor

from embodichain.data.constants import EMBODICHAIN_DEFAULT_DATA_ROOT
from embodichain.data_pipeline.datasets.motion_sampling import MotionStartSampler
from embodichain.extensions.models.dynamics.rwm.robot_state import pack_robot_state
from .motion_tracking import MotionTrackingEnv, _MeasuredStep
from embodichain.lab.gym.envs import EmbodiedEnvCfg
from embodichain.utils import configclass
from embodichain.utils.math import matrix_from_quat, quat_from_euler_xyz, quat_mul
from ._task import MotionTrackingCfg

__all__: list[str] = []


@configclass
class _Options:
    motion_path: str = ""
    clips: list[str] | None = None
    adaptive_sampling: bool = True
    observation_noise: bool = True
    reset_noise: bool = True
    reference_displacement: bool = True
    full_reference_residual: bool = False
    gamma: float = 0.99
    future_offsets: tuple[int, ...] = MotionTrackingCfg().future_offsets
    align_body_velocity_heading: bool = False

    def tracking_cfg(self) -> MotionTrackingCfg:
        """Validate the packed actor against the selected preview."""
        if not 0 < self.gamma < 1:
            raise ValueError("Tracking discount must lie in (0, 1).")
        return MotionTrackingCfg(
            future_offsets=self.future_offsets,
            align_body_velocity_heading=self.align_body_velocity_heading,
        )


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


class PackedTrackingEnv(MotionTrackingEnv):
    """Own contiguous free-joint tensors and expose the pre-reset successor."""

    def __init__(self, cfg: EmbodiedEnvCfg, **kwargs: Any) -> None:
        cfg = deepcopy(cfg)
        self.options = _Options(**self._options(cfg))
        self.nq = 7 + len(self.names)
        self.options.validate()
        self._tracking_cfg = self.options.tracking_cfg()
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
        robot = self.profile.prepare_robot(cfg.robot)
        robot.uid = cfg.robot.uid
        self.urdf = Path(robot.fpath).read_text()
        cfg.robot = robot
        # The training scene never renders. Avoid allocating visual mesh caches
        # for every world. The original asset remains available for replay.
        with TemporaryDirectory() as scratch:
            xml = ET.fromstring(self.urdf)
            for link in xml.iterfind("link"):
                for visual in link.findall("visual"):
                    link.remove(visual)
            self._physics_file = Path(scratch) / "physical.urdf"
            ET.ElementTree(xml).write(self._physics_file, encoding="utf-8")
            super().__init__(cfg, **kwargs)

    def _declare_robot(self, **kwargs: Any) -> Any:
        robot = deepcopy(self.cfg.robot)
        robot.fpath = str(self._physics_file)
        robot.link_attrs = {}
        return self.sim.add_robot(cfg=robot)

    def _setup_robot(self, **kwargs: Any) -> Any:
        self.single_action_space = gym.spaces.Box(
            -np.inf, np.inf, (len(self.names),), dtype=np.float32
        )
        return self.robot

    def _init_sim_state(self, **kwargs: Any) -> None:
        from dexsim.engine.newton_physics.backend_registry import get_newton_backend

        from ._forward import ForwardDynamics

        solver = get_newton_backend(self.sim.get_world()).mujoco_solver
        self.model = solver.mj_model
        m = self.model
        self.profile.validate_model(m)
        if (
            m.nu != len(self.names)
            or m.nmesh
            or not np.array_equal(
                m.actuator_trnid[:, 0], np.arange(1, len(self.names) + 1)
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
                actual, [calibrated[key][name] for name in self.names], rtol=1e-5
            ):
                raise ValueError(
                    f"packed tracking {key} calibration did not reach the solver"
                )
        if not np.isclose(self.step_dt, self._tracking_cfg.control_dt):
            raise ValueError("Control frequency and motion configuration disagree")
        self._physics = ForwardDynamics(
            solver,
            self.device,
            dt=self.step_dt / self.solver_steps,
            substeps=self.solver_steps,
        )
        self.path = Path(EMBODICHAIN_DEFAULT_DATA_ROOT) / self.options.motion_path
        if not self.path.is_file():
            raise FileNotFoundError(
                f"Missing {self.path}. Supply a retargeted motion archive."
            )
        self._init_tracking(
            self.path,
            self.urdf,
            self.options,
            self._tracking_cfg,
        )
        self.sampler = MotionStartSampler(self.motion)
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
        self.reset(seed=self.cfg.seed)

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

    def _measured_step(
        self, start: dict[str, Any], action: torch.Tensor
    ) -> _MeasuredStep:
        control = self.model_control(start["frame"], action)
        _, reward, terminated, truncated, info = self.step(action)
        return _MeasuredStep(
            pack_robot_state(start["state"]),
            control,
            pack_robot_state(_state(info["successor"])),
            reward,
            terminated,
            truncated,
            dict(
                frame=start["frame"],
                previous_action=start["previous_action"],
                bias=start["bias"],
            ),
            action,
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

    def reset(
        self, seed: int | None = None, options: dict | None = None
    ) -> tuple[TensorDict, dict]:
        """Reset all or selected rows, optionally at global motion frames."""
        options = options or {}
        if options.keys() - {"reset_ids", "motion_frames"}:
            raise ValueError("Only reset_ids and motion_frames are supported")
        ids = torch.as_tensor(
            options.get("reset_ids", self.ids), device=self.device, dtype=torch.long
        )
        if (
            ids.ndim != 1
            or ids.numel() == 0
            or ids.unique().numel() != ids.numel()
            or ((ids < 0) | (ids >= self.num_envs)).any()
        ):
            raise ValueError("reset_ids must be nonempty, unique valid rows")
        if seed is not None:
            if len(ids) != self.num_envs:
                raise ValueError("Seeded resets must cover all rows")
            self._set_seed(seed)
        self.rng = self.get_generator("motion")
        frames = options.get("motion_frames")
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
        self.obs = self.observe(_state(self.x), self.frame, self.history)
        return self.obs, {}

    def get_obs(self, **kwargs: Any) -> TensorDict:
        """Return the observations associated with the functional state."""
        return self.obs

    def advance(self, x: Tensor, f: Tensor, action: Tensor) -> tuple[Tensor, Tensor]:
        """Apply the policy residual to next-frame joint targets for four substeps."""
        control = self.targets(f) + self.scale * action.clamp(-16, 16)
        return self._physics(x, control)

    @torch.no_grad()
    def step(self, action: Tensor) -> tuple[TensorDict, Tensor, Tensor, Tensor, dict]:
        """Retain pre-reset terminal states for replay and timeout bootstrap."""
        if self._closed:
            raise RuntimeError("packed tracking scene is closed")
        if action.shape != (self.num_envs, len(self.names)):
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
        self._elapsed_steps += 1
        timeout = (self._elapsed_steps >= self.max_episode_steps) & ~term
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
        with torch.no_grad():
            self.gain += reward.detach() * self.discount ** (self._elapsed_steps - 1)
            ids = torch.where(term | timeout)[0]
            if len(ids) and self.options.adaptive_sampling:
                start = self.first[ids]
                n = (self.hi[start] - start).clamp(1, self.max_episode_steps)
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
            frames = self._sample(len(ids))
            self._replace(ids, frames)
            self.obs = self.observe(_state(self.x), self.frame, self.history)
        else:
            self.obs = before
        return self.obs, reward, term, timeout, info

    def _shutdown_steps(self, *, initializing: bool) -> Iterator[Callable[[], None]]:
        """Drop the borrowed forward dynamics view before closing the World."""
        self._physics = None
        yield from super()._shutdown_steps(initializing=initializing)
