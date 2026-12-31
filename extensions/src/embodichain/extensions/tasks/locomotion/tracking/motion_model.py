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

"""Differentiable reference-motion rollouts from measured replay starts."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import torch
from tensordict import TensorDict

from embodichain.compute.kinematics import LinkKinematics
from embodichain.data_pipeline.datasets.motion import MotionLibrary
from embodichain.learning.rl.env import (
    DifferentiableRolloutSpec,
    DifferentiationSpec,
    register_learning_env,
)
from embodichain.utils import configclass
from embodichain.extensions.models.dynamics.rwm import (
    KinematicWorldModel,
    TransitionReplay,
)
from embodichain.extensions.models.dynamics.rwm.robot_state import unpack_robot_state
from embodichain.extensions.robots.motion import TrackingProfile
from ._clearance import ActorCostCfg, SelfClearance
from ._components import validate_adjoint_clipping
from ._contact import ImaginedContact
from ._task import BodyTarget, LocalLinks, MotionTrackingTask

__all__ = [
    "MotionModelCfg",
    "MotionModelStart",
    "MotionModelEnv",
    "replay_motion_starts",
    "model_error_weights",
]


def model_error_weights(
    joint_weights: tuple[float, ...], device: torch.device
) -> tuple[float, ...] | None:
    """Normalize joint penalties for position and velocity after the root channels."""
    if not joint_weights:
        return None
    w = torch.tensor(joint_weights, device=device).clamp(0.25, 4)
    w = w / w.mean()
    return tuple(torch.cat((w.new_ones(12), w, w)).cpu().tolist())


@dataclass(frozen=True)
class MotionModelStart:
    """Owned, detached rollout state and clean oldest-first observation history."""

    state: torch.Tensor
    context: torch.Tensor
    frame: torch.Tensor
    history: torch.Tensor
    previous_action: torch.Tensor
    valid: torch.Tensor


@torch.no_grad()
def replay_motion_starts(
    replay: TransitionReplay,
    batch_size: int,
    task: MotionTrackingTask,
    motion: MotionLibrary | None = None,
    *,
    generator: torch.Generator | None = None,
    environment_weights: torch.Tensor | None = None,
) -> MotionModelStart:
    """Sample usable starts with episode-padded history and preserved encoder bias.

    Pass a dedicated generator to keep the sampled starts independent of the
    world-model window sampler. Otherwise the replay instance owns the draws.
    Optional environment weights bias the measured start distribution only.
    """
    for _ in range(4):
        data = replay.sample_starts(
            batch_size * 4,
            task.cfg.history_steps,
            fields=("state", "context", "frame", "previous_action", "usable"),
            generator=generator,
            environment_weights=environment_weights,
        )
        mask = (
            data["history_complete"]
            & data["start"]["usable"]
            & data["history"]["usable"].all(-1)
        )
        indices = mask.nonzero(as_tuple=False).squeeze(-1)
        if indices.numel() >= batch_size:
            indices = indices[:batch_size]
            start = {
                name: data["start"][name][indices]
                for name in ("state", "context", "frame", "previous_action", "usable")
            }
            history = {
                name: data["history"][name][indices]
                for name in ("state", "previous_action", "context")
            }
            reference = None
            if task.reference_orientation_history or task.xy_feedback:
                if motion is None:
                    raise ValueError(
                        "Replay history requires the original motion library"
                    )
                reference = motion.frame(data["history"]["frame"][indices])
            observations = task.observation(
                unpack_robot_state(history["state"]),
                history["previous_action"],
                history["context"][..., 1 : 1 + task.dof],
                reference,
            )
            return MotionModelStart(
                start["state"],
                start["context"],
                start["frame"],
                observations,
                start["previous_action"],
                start["usable"],
            )
    raise RuntimeError("Replay has too few usable starts with complete history.")


@configclass
class MotionModelCfg:
    """Short-horizon prediction and training-time perturbations.

    ``adjoint_clip`` caps each recurrent row's gradient norm relative to the
    batch median or RMS selected by ``adjoint_clip_mode``. Independently,
    ``action_adjoint_rms_clip`` caps the total per-action gradient relative
    to its batch RMS. A factor of zero disables the corresponding clip.
    """

    horizon: int = 32
    horizon_switch: int = 0
    late_horizon: int = 0
    late_batch: int = 0
    observation_noise: bool = True
    goal_position_noise: float = 0.0
    action_noise: float = 0.0
    clean_previous_action: bool = False
    compile_mode: str | None = None
    actor_geometry: str = "step"
    adjoint_clip: float = 0.0
    adjoint_clip_mode: str = "median"
    action_adjoint_rms_clip: float = 0.0


class _ClipAdjoint(torch.autograd.Function):
    """Bound a joint carry or a single action cotangent, leaving values intact."""

    @staticmethod
    def forward(
        ctx: Any, factor: float, mode: str, *values: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        ctx.factor = factor
        ctx.mode = mode
        # AOTAutograd reconstructs aliased outputs as views of a common base.
        # Keep recurrent and current-reward VJPs distinct at the graph boundary.
        if torch.compiler.is_compiling():
            return tuple(value.clone() for value in values)
        return tuple(value.view_as(value) for value in values)

    @staticmethod
    def backward(ctx: Any, *gradients: torch.Tensor) -> tuple:
        # State, observation history and previous action form one adjoint.
        # A single scale per row preserves their relative contributions.
        if ctx.mode == "rms":
            squared = sum(g.float().flatten(1).square().sum(1) for g in gradients)
            norm = squared.sqrt()
            limit = ctx.factor * (squared.mean() + 1e-30).sqrt()
            scale = (limit / (norm + 1e-30)).clamp_max(1.0)
            if len(gradients) == 1:
                # Do not spread a nonfinite action row into unrelated rows.
                scale = torch.where(torch.isfinite(norm).all(), scale, 1.0)
        else:
            squared = sum(g.flatten(1).square().sum(1) for g in gradients)
            norm = squared.sqrt()
            limit = ctx.factor * norm.median()
            scale = torch.where(norm > limit, limit / norm.clamp_min(1e-30), 1.0)
        return (
            None,
            None,
            *(
                g * scale.to(g.dtype).reshape(-1, *([1] * (g.ndim - 1)))
                for g in gradients
            ),
        )


class MotionModelEnv:
    """Run a fixed-horizon model trajectory using the physical task's tensor rules.

    A workflow injects measured starts or a provider that samples replay at reset.
    Motion-clip suffixes are marked invalid; soft continuation remains differentiable.
    Finite-horizon bootstrap is handled by APG. Each complete rollout is reset by
    the trainer. WM parameters/statistics are frozen by the surrounding workflow
    until all dependent backward work finishes.
    """

    def __init__(
        self,
        num_envs: int,
        device: torch.device | str,
        *,
        model: KinematicWorldModel,
        motion: MotionLibrary,
        task: MotionTrackingTask,
        cfg: MotionModelCfg | None = None,
        actor_cost: Mapping[str, float] | None = None,
        profile: TrackingProfile | None = None,
        start_provider: Callable[[], MotionModelStart] | None = None,
    ) -> None:
        self.num_envs = num_envs
        self.device = torch.empty(0, device=device).device
        self.model, self.motion, self.task = model, motion, task
        self.actor_cost = ActorCostCfg(**(actor_cost or {}))
        self.clearance = None
        if self.actor_cost.leg_weight or self.actor_cost.body_weight:
            if profile is None or not torch.equal(
                task.tracked, task.kinematics.link_indices(profile.tracked_links)
            ):
                raise ValueError("Clearance costs require the task's tracking profile")
            self.clearance = SelfClearance(profile, self.device)
            if (
                self.actor_cost.body_weight
                and self.clearance.leg_count == self.clearance.radii.numel()
            ):
                raise ValueError("Body cost requires upper-body capsules")
        self.differentiation_spec = DifferentiationSpec(
            mode="ndm",
            lifecycle="fixed_horizon",
            step_dt=model.cfg.step_dt,
            checkpoint_replay=True,
            signals=frozenset({"continuation", "valid", "next_valid", "hard_failure"}),
        )
        self._rollout_generation = 0
        self.cfg = cfg or MotionModelCfg()
        if (
            self.actor_cost.progress_weight
            and self.actor_cost.progress_steps > self.cfg.horizon
        ):
            raise ValueError("progress_steps exceeds the imagination horizon")
        if (
            num_envs < 1
            or self.cfg.horizon < 1
            or min(self.cfg.action_noise, self.cfg.goal_position_noise) < 0
        ):
            raise ValueError("Invalid motion-model batch, horizon or noise.")
        if tuple(task.kinematics.joint_names) != tuple(model.cfg.joint_names) or tuple(
            motion.joint_names
        ) != tuple(model.cfg.joint_names):
            raise ValueError("Model, motion and task joint order must match.")
        if (
            motion.device != self.device
            or task.kinematics.device != self.device
            or not abs(motion.dt - model.cfg.step_dt) < 1e-8
        ):
            raise ValueError(
                "Model environment device/control period differs from motion data."
            )
        if (
            not torch.equal(task.resting_position, model.resting_position)
            or task.kinematics.urdf != model.urdf
        ):
            raise ValueError(
                "Task FK features must use the model geometry and resting pose."
            )
        validate_adjoint_clipping(
            self.cfg.adjoint_clip,
            self.cfg.adjoint_clip_mode,
            self.cfg.action_adjoint_rms_clip,
        )
        self._contact = (
            ImaginedContact(motion, task, profile)
            if task.cfg.imagined_contact_weight
            else None
        )
        self._pair_body_fk = (
            self.cfg.actor_geometry == "batched"
            and task.cfg.actor_body_errors
            and task.cfg.reference_heading_preview
            and model.body_frame
            and bool(model.cfg.drive_features)
        )
        self.actor_step_status = "not_run"
        self._compiled_step = None
        if self.cfg.actor_geometry not in ("step", "batched", "compiled", "fused"):
            raise ValueError("actor_geometry must be step, batched, compiled or fused.")
        if self.cfg.actor_geometry != "step":
            if self.cfg.compile_mode is not None:
                raise ValueError("Batched actor geometry requires compile_mode=None.")
            self.actor_steps = self._batched_steps
            self._batch_score = self._score
            if self.cfg.actor_geometry in ("compiled", "fused"):
                # The full BPTT graph owns capture, static inputs and RNG.
                self._batch_score = torch.compile(
                    self._score,
                    fullgraph=True,
                    dynamic=False,
                    options={"triton.cudagraphs": False},
                )
            if self.cfg.actor_geometry == "fused":
                self._compiled_step = torch.compile(
                    self._actor_step,
                    fullgraph=True,
                    dynamic=False,
                    options={"triton.cudagraphs": False},
                )
        self._transition_fn = (
            self._transition
            if self.cfg.compile_mode is None
            else torch.compile(
                self._transition, mode=self.cfg.compile_mode, fullgraph=True
            )
        )
        self._reference_links_fn = (
            self.task.links
            if self.cfg.compile_mode is None
            else torch.compile(
                self.task.links, mode=self.cfg.compile_mode, fullgraph=True
            )
        )
        self.start_provider = start_provider
        self._start: MotionModelStart | None = None
        # Continuous previews can use views instead of six indexed copies per step.
        offsets = self.task.cfg.future_offsets
        self._preview_length = (
            len(offsets) if tuple(offsets) == tuple(range(1, len(offsets) + 1)) else 0
        )
        self._initial_batch = num_envs
        self._horizon = self.cfg.horizon
        self._reference_length = max(offsets) + self._horizon + 1
        self._steps = 0
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(torch.initial_seed())
        policy_dim = (
            task.observation_dim * task.cfg.history_steps
            + task.goal_dim
            + task.body_dim
        )
        critic_dim = (
            task.critic_feature_dim + task.critic_goal_dim + model.cfg.context_dim + 1
        )
        self.single_observation_space = gym.spaces.Dict(
            {
                "policy": gym.spaces.Box(-float("inf"), float("inf"), (policy_dim,)),
                "critic": gym.spaces.Box(-float("inf"), float("inf"), (critic_dim,)),
            }
        )
        self.single_action_space = gym.spaces.Box(
            -float("inf"), float("inf"), (task.dof,)
        )

    def set_starts(self, starts: MotionModelStart) -> None:
        """Copy a batch so replay replacement cannot change an outstanding rollout."""
        expected = {
            "state": (self.num_envs, self.model.state_dim),
            "context": (self.num_envs, self.model.cfg.context_dim),
            "frame": (self.num_envs,),
            "history": (
                self.num_envs,
                self.task.cfg.history_steps,
                self.task.observation_dim,
            ),
            "previous_action": (self.num_envs, self.task.dof),
            "valid": (self.num_envs,),
        }
        values = {}
        for name, shape in expected.items():
            value = getattr(starts, name)
            if value.shape != shape or value.device != self.device:
                raise ValueError(
                    f"Invalid imagination start field {name}; expected {shape} on {self.device}."
                )
            values[name] = value.detach().clone()
        self._start = MotionModelStart(**values)

    def prepare_differentiable_rollout(
        self, rollout_index: int
    ) -> DifferentiableRolloutSpec:
        """Request one independent, complete imagination horizon."""
        # Complete rollouts never carry episode state across updates. The
        # trainer restores rollout_index, so a resumed run switches identically.
        late = self.cfg.horizon_switch and rollout_index >= self.cfg.horizon_switch
        self._horizon = self.cfg.late_horizon if late else self.cfg.horizon
        batch = self.cfg.late_batch if late else self._initial_batch
        if batch != self.num_envs:
            self.num_envs = batch
            self._start = None
        self._reference_length = max(self.task.cfg.future_offsets) + self._horizon + 1
        return DifferentiableRolloutSpec(self._horizon)

    def reset(
        self, *, seed: int | None = None, options: Mapping[str, Any] | None = None
    ) -> tuple[TensorDict, dict[str, Any]]:
        """Start from a replay sample, adding fresh noise to its clean history."""
        return self._reset_from_start(self._sample_start(seed, options)), {}

    def _sample_start(
        self, seed: int | None, options: Mapping[str, Any] | None = None
    ) -> MotionModelStart:
        if seed is not None:
            self.generator.manual_seed(seed)
        if options and "starts" in options:
            self.set_starts(options["starts"])
        elif self.start_provider is not None:
            self.set_starts(self.start_provider())
        if self._start is None:
            raise RuntimeError(
                "Inject measured starts before resetting the model environment."
            )
        self._rollout_generation += 1
        return self._start

    def prepare_graph_rollout(
        self, seed: int | None
    ) -> tuple[dict[str, torch.Tensor], torch.Generator, tuple[Any, ...]]:
        """Sample inputs and return the generator and capture-sensitive settings."""
        # Sampling and the curriculum clock are host-side work. The failure
        # cost switches on at a scheduled update and changes the captured loss.
        if self.cfg.compile_mode is not None:
            raise ValueError("Complete CUDA Graph rollouts require compile_mode=None.")
        start = self._sample_start(seed)
        return vars(start), self.generator, (self.actor_cost.failure_weight,)

    def reset_graph_rollout(self, inputs: dict[str, torch.Tensor]) -> TensorDict:
        """Initialize the graph from sampled tensors without advancing the sampler."""
        return self._reset_from_start(MotionModelStart(**inputs))

    def _reset_from_start(self, s: MotionModelStart) -> TensorDict:
        self.state = s.state.clone()
        self.context, self.frame = s.context.clone(), s.frame.clone()
        self.previous_action = s.previous_action.clone()
        self.history = s.history.clone() + self._observation_noise(s.history.shape)
        self._steps = 0
        with torch.no_grad():
            offsets = torch.arange(
                self._reference_length,
                device=self.device,
            )
            self._reference = self.motion.future(self.frame, offsets)
            raw = self.frame[:, None] + offsets[None]
            ends = self.motion.ends[self.motion.clip_ids(self.frame), None]
            self._valid = (raw < ends) & s.valid[:, None]
            self._remaining = (ends - raw - 1).clamp(0, 100).float() / 100
            ref = {k: v[:, : self._horizon + 1] for k, v in self._reference.items()}
            if self.actor_cost.progress_weight:
                # Score only complete windows within the current reference clip.
                # Leave motionless references neutral instead of inventing a heading.
                k = self.actor_cost.progress_steps
                xy = ref["pos"][:, :, :2]
                shift = xy[:, k:] - xy[:, :-k]
                duration = k * self.task.cfg.control_dt
                direction = torch.nn.functional.normalize(
                    shift, dim=-1, eps=duration * self.actor_cost.progress_speed_scale
                )
                axis = direction * self._valid[:, k : self._horizon + 1, None]
                self._progress_axis = torch.nn.functional.pad(
                    axis.transpose(0, 1), (0, 0, 0, 0, k - 1, 0)
                )
                self._progress_history = (self.state[:, :2] - xy[:, 0]).expand(
                    k, -1, -1
                )
            links = self._reference_links_fn(ref)
            if self._contact is not None:
                # The scorer only needs predictions, never the policy preview.
                indices = torch.minimum(raw[:, 1 : self._horizon + 1], ends - 1)
                self._reference_contact = self._contact.labels[indices.T].float()
            # Own the compiled FK outputs across graph steps. Time-major storage
            # keeps each captured frame dense, so CUDA Graph input buffers don't
            # span the entire horizon for each of the backward pass's live steps.
            self._reference_links = {
                name: value.transpose(0, 1).clone(memory_format=torch.contiguous_format)
                for name, value in vars(links).items()
            }
        return self._refresh()

    def _observation_noise(self, shape: torch.Size | tuple[int, ...]) -> torch.Tensor:
        if not self.cfg.observation_noise:
            return torch.zeros(shape, device=self.device)
        return (
            torch.rand(shape, device=self.device, generator=self.generator) * 2 - 1
        ) * self.task.noise_scale

    def _refresh(self, *, noise_goal: bool = True) -> TensorDict:
        state = unpack_robot_state(self.state)
        links = self.task.links(state)
        future = {
            k: v[:, self._steps + self.task.future_offsets]
            for k, v in self._reference.items()
        }
        reference = {k: v[:, self._steps] for k, v in self._reference.items()}
        features = self.task.critic_features(state, reference, links)
        self._features = features[..., : self.task.feature_dim]
        goal, critic_goal = self.task.goals(state, reference, future)
        if noise_goal and self.cfg.goal_position_noise:
            offsets = len(self.task.cfg.future_offsets)
            split = goal.reshape(*goal.shape[:-1], offsets, goal.shape[-1] // offsets)
            noise = (
                torch.rand(
                    split[..., :3].shape, device=self.device, generator=self.generator
                )
                * 2
                - 1
            ) * self.cfg.goal_position_noise
            goal = torch.cat((split[..., :3] + noise, split[..., 3:]), -1).flatten(-2)
        self._observation = TensorDict(
            {
                "policy": self.task.actor_input(self.history, goal),
                "critic": torch.cat(
                    (
                        features,
                        critic_goal,
                        self.context,
                        self._remaining[:, self._steps, None],
                    ),
                    -1,
                ),
            },
            batch_size=[self.num_envs],
            device=self.device,
        )
        return self._observation

    def _inputs(self, index: int) -> tuple:
        # Keep the replay generator and time-dependent indexing outside compile.
        action_noise = None
        if self.cfg.action_noise:
            action_noise = (
                torch.randn(
                    (self.num_envs, self.task.dof),
                    device=self.device,
                    generator=self.generator,
                )
                * self.cfg.action_noise
            )
        reference = {k: v[:, index + 1] for k, v in self._reference.items()}
        preview = (
            slice(index + 2, index + 2 + self._preview_length)
            if self._preview_length
            else index + 1 + self.task.future_offsets
        )
        future = {k: v[:, preview] for k, v in self._reference.items()}
        noise = self._observation_noise((self.num_envs, self.task.observation_dim))
        goal_noise = None
        if self.cfg.goal_position_noise:
            goal_noise = (
                torch.rand(
                    (self.num_envs, len(self.task.cfg.future_offsets), 3),
                    device=self.device,
                    generator=self.generator,
                )
                * 2
                - 1
            ) * self.cfg.goal_position_noise
        return reference, future, action_noise, noise, goal_noise

    def _controls(
        self,
        action: torch.Tensor,
        reference: Mapping[str, torch.Tensor],
        action_noise: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.cfg.action_adjoint_rms_clip:
            # One boundary before the fork sums the model, history and cost VJPs.
            (action,) = _ClipAdjoint.apply(
                self.cfg.action_adjoint_rms_clip, "rms", action
            )
        executed = action if action_noise is None else action + action_noise
        previous_action = self.task.history_action(
            action if self.cfg.clean_previous_action else executed, reference
        )
        return executed, previous_action

    def step(
        self, action: torch.Tensor
    ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Advance state/history and expose graph-connected reward and continuation."""
        if self._steps >= self._horizon:
            raise RuntimeError(
                "Reset before collecting another complete imagination rollout."
            )
        index = self._steps
        reference, future, action_noise, noise, goal_noise = self._inputs(index)
        if self._contact is not None:
            reference["contact"] = self._reference_contact[index]
        executed, action = self._controls(action, reference, action_noise)
        ref_links = LinkKinematics(
            **{name: value[index + 1] for name, value in self._reference_links.items()}
        )
        (
            self.state,
            self.history,
            self.previous_action,
            policy,
            critic,
            scored,
            predicted,
        ) = self._transition_fn(
            self.state,
            self.history,
            self._features,
            self.context,
            executed,
            action,
            self.previous_action,
            reference,
            future,
            ref_links,
            self._remaining[:, index + 1, None],
            noise,
            goal_noise,
            self.cfg.adjoint_clip if index + 1 < self._horizon else 0.0,
        )
        if self.actor_cost.progress_weight:
            cost = self._progress_cost(predicted, reference["pos"], scored[-1])
            scored = (*scored[:-1], cost)
        return self._result(policy, critic, *scored)

    def _progress_cost(
        self,
        predicted: torch.Tensor,
        reference: torch.Tensor,
        cost: torch.Tensor | None,
    ) -> torch.Tensor:
        """Score displacement differences in one time-major pass, keeping block boundaries."""
        cfg = self.actor_cost
        k = cfg.progress_steps
        errors = (predicted[:, :2] - reference[:, :2]).view(-1, self.num_envs, 2)
        history = torch.cat((self._progress_history, errors))
        self._progress_history = history[-k:]
        axis = self._progress_axis[self._steps : self._steps + len(errors)]
        distance = ((errors - history[:-k]) * axis).sum(-1)
        normalized = distance / (
            k * self.task.cfg.control_dt * cfg.progress_speed_scale
        )
        penalty = (
            self.task.max_step_reward
            * cfg.progress_weight
            * (-torch.expm1(-normalized.square())).flatten()
        )
        return penalty if cost is None else cost + penalty

    def _result(
        self,
        policy_observation: torch.Tensor,
        critic_observation: torch.Tensor,
        features: torch.Tensor,
        reward: torch.Tensor,
        terms: dict[str, torch.Tensor],
        hard: torch.Tensor,
        continuation: torch.Tensor,
        actor_cost: torch.Tensor | None,
    ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        index = self._steps
        self._steps += 1
        self._features = features[..., : self.task.feature_dim]
        self._observation = output = TensorDict(
            {"policy": policy_observation, "critic": critic_observation},
            batch_size=[self.num_envs],
            device=self.device,
        )
        done = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        return (
            output,
            reward,
            done,
            done.clone(),
            {
                "continuation": continuation,
                **({"actor_cost": actor_cost} if actor_cost is not None else {}),
                "valid": self._valid[:, index],
                "next_valid": self._valid[:, index + 1],
                "hard_failure": hard.detach(),
                "reward_terms": terms,
            },
        )

    def _transition(
        self,
        state: torch.Tensor,
        history: torch.Tensor,
        features: torch.Tensor,
        context: torch.Tensor,
        executed: torch.Tensor,
        action: torch.Tensor,
        previous: torch.Tensor,
        reference: Mapping[str, torch.Tensor],
        future: Mapping[str, torch.Tensor],
        ref_links: LinkKinematics,
        remaining: torch.Tensor,
        noise: torch.Tensor,
        goal_noise: torch.Tensor | None,
        clip: float,
    ) -> tuple:
        """Evaluate one tensor transition; RNG and episode bookkeeping stay outside."""
        predicted, state, history, carry, policy, goal, _ = self._predict(
            state,
            history,
            features,
            context,
            executed,
            action,
            reference,
            future,
            noise,
            goal_noise,
            clip,
        )
        scored = self._score(
            predicted, reference, action, previous, ref_links, remaining
        )
        critic = torch.cat((scored[0], goal, context, remaining), -1)
        return state, history, carry, policy, critic, scored, predicted

    def _predict(
        self,
        state: torch.Tensor,
        history: torch.Tensor,
        features: torch.Tensor | LocalLinks | None,
        context: torch.Tensor,
        executed: torch.Tensor,
        action: torch.Tensor,
        reference: Mapping[str, torch.Tensor],
        future: Mapping[str, torch.Tensor],
        noise: torch.Tensor,
        goal_noise: torch.Tensor | None,
        clip: float,
        target: BodyTarget | None = None,
        reference_goal: torch.Tensor | None = None,
    ) -> tuple:
        """Keep every actor input and its path through the dynamics recurrent."""
        bias = context[:, 1 : 1 + self.task.dof]
        # Keep the dynamics and history on separate autograd edges even
        # when their values agree. Sharing a setpoint changes the FP32 order
        # of the history, policy cost and dynamics contributions to action.
        setpoint = self.task.setpoint(executed, reference["q"], reference["qd"])
        # Reward features bypass the clipped adjoint. Paired local origins
        # were computed from the clipped carry and retain its gradient.
        if self.cfg.adjoint_clip and not isinstance(features, tuple):
            features = None
        predicted = self.model(state, setpoint, context, features=features)
        state_dict = unpack_robot_state(predicted)
        observation = self.task.observation(state_dict, action, bias, reference) + noise
        history = torch.cat((history[:, 1:], observation[:, None]), 1)
        # The current reward sees the unmodified VJP. Only future decisions,
        # including state-relative goal orientation, use the clipped carry.
        state = predicted
        if clip:
            state, history, action = _ClipAdjoint.apply(
                clip, self.cfg.adjoint_clip_mode, predicted, history, action
            )
            state_dict = unpack_robot_state(state)
        goal, critic_goal = self.task.goals(
            state_dict, reference, future, reference_goal=reference_goal
        )
        policy_goal = goal
        if goal_noise is not None:
            offsets = len(self.task.cfg.future_offsets)
            split = goal.reshape(*goal.shape[:-1], offsets, goal.shape[-1] // offsets)
            policy_goal = torch.cat(
                (split[..., :3] + goal_noise, split[..., 3:]), -1
            ).flatten(-2)
        policy_observation, origins = self.task.actor_features(
            history, policy_goal, (state_dict, target) if target is not None else None
        )
        return (
            predicted,
            state,
            history,
            action,
            policy_observation,
            critic_goal,
            origins,
        )

    def _score(
        self,
        predicted: torch.Tensor,
        reference: Mapping[str, torch.Tensor],
        action: torch.Tensor,
        previous: torch.Tensor,
        ref_links: LinkKinematics,
        remaining: torch.Tensor,
    ) -> tuple:
        """Score either one frame or a flat time-major prediction batch."""
        state_dict = unpack_robot_state(predicted)
        links = self.task.links(state_dict)
        features = self.task.critic_features(state_dict, reference, links, ref_links)
        reward, terms = self.task.reward(
            state_dict, reference, action, previous, links, ref_links
        )
        if self._contact is not None:
            terms["contact"] = self._contact(links, reference["contact"])
            reward = reward + terms["contact"] * self.task.cfg.control_dt
        hard, continuation = self.task.termination(state_dict, reference)
        # Failure must be measured before masking a natural clip ending.
        # This signal is differentiated inside the horizon, never bootstrapped.
        cost = None
        if self.clearance is not None:
            cost = self.task.max_step_reward * self.clearance.cost(
                links.position.index_select(-2, self.task.tracked),
                ref_links.position.index_select(-2, self.task.tracked),
                self.actor_cost,
            )
        if self.actor_cost.failure_weight:
            failure = self.actor_cost.failure_weight * (1.0 - continuation)
            cost = failure if cost is None else cost + failure
        # The last frame earns its reward but has no successor value.
        continuation = continuation * (remaining.squeeze(-1) > 0)
        return (
            features,
            reward,
            {k: v.detach() for k, v in terms.items()},
            hard,
            continuation,
            cost,
        )

    def _actor_step(
        self,
        act: Callable[[torch.Tensor], TensorDict],
        policy: torch.Tensor,
        state: torch.Tensor,
        history: torch.Tensor,
        features: torch.Tensor | LocalLinks | None,
        context: torch.Tensor,
        inputs: tuple,
        clip: float,
        target: BodyTarget | None = None,
        reference_goal: torch.Tensor | None = None,
    ) -> tuple:
        """Run one differentiable decision, dynamics update and observation."""
        output = act(policy)
        reference, future, action_noise, noise, goal_noise = inputs
        executed, action = self._controls(output["action"], reference, action_noise)
        return (
            output,
            action,
            self._predict(
                state,
                history,
                features,
                context,
                executed,
                action,
                reference,
                future,
                noise,
                goal_noise,
                clip,
                target,
                reference_goal,
            ),
        )

    def _batched_steps(
        self,
        num_steps: int,
        act: Callable[[torch.Tensor], TensorDict],
        *,
        allow_fusion: bool = True,
    ) -> Iterator[tuple[TensorDict, tuple]]:
        """Run only causal work per step, then score all predictions together."""
        start = self._steps
        stop = start + num_steps
        if stop > self._horizon:
            raise RuntimeError(
                "Reset before collecting another complete imagination rollout."
            )
        # Decode intermediate heading-relative previews before recurrent work.
        # Leave the terminal bootstrap at its usual batch size. Batched small
        # matrix products can round the tail of a long horizon differently.
        # Only the critic's root error depends on the predicted transform.
        # Keep exploration draws and parameter gradients in their original order.
        previews = None
        if (
            self._preview_length
            and self.task.cfg.reference_heading_preview
            and self.task.cfg.critic_root_error
            and num_steps > 1
        ):
            current = {k: v[:, start + 1 : stop] for k, v in self._reference.items()}
            future = {
                k: v[:, start + 2 : stop + self._preview_length]
                .unfold(1, self._preview_length, 1)
                .movedim(-1, 2)
                for k, v in self._reference.items()
            }
            previews = self.task.goal(current, future, position_frame=current)
        targets = None
        if self._pair_body_fk and num_steps > 1:
            # Only intermediate steps need a clean FK for the next model call.
            # Preview noise affects displacement only, never q, qd or gyro.
            first = start + 1 + self.task.cfg.future_offsets[0]
            preview = slice(first, first + num_steps - 1)
            targets = self.task.preview_links(
                {k: v[:, preview] for k, v in self._reference.items()}, previews
            )
        policy = self._observation["policy"]
        features = self._features
        rows = []
        self.actor_step_status = "eager"
        for index in range(start, stop):
            # Compile one steady-state shape. The initial state has no gradient
            # and the terminal carry is unclipped, so keep both boundaries eager.
            step = self._actor_step
            if (
                allow_fusion
                and self._compiled_step is not None
                and 0 < index < self._horizon - 1
            ):
                step = self._compiled_step
                self.actor_step_status = "torch.compile requested"
            output, action, result = step(
                act,
                policy,
                self.state,
                self.history,
                features,
                self.context,
                self._inputs(index),
                self.cfg.adjoint_clip if index + 1 < self._horizon else 0.0,
                (
                    tuple(None if x is None else x[:, index - start] for x in targets)
                    if targets is not None and index + 1 < stop
                    else None
                ),
                (
                    previews[:, index - start]
                    if previews is not None and index + 1 < stop
                    else None
                ),
            )
            predicted, self.state, self.history, carry, policy, goal, features = result
            rows.append((output, policy, goal, predicted, action, self.previous_action))
            self.previous_action = carry

        def flat(xs: tuple[torch.Tensor, ...]) -> torch.Tensor:
            return torch.stack(xs).flatten(0, 1)

        outputs, policies, goals, predicted, actions, previous = zip(*rows, strict=True)
        window = slice(start + 1, stop + 1)
        refs = {
            k: v[:, window].transpose(0, 1).flatten(0, 1)
            for k, v in self._reference.items()
        }
        if self._contact is not None:
            refs["contact"] = self._reference_contact[start:stop].flatten(0, 1)
        links = LinkKinematics(
            **{k: v[window].flatten(0, 1) for k, v in self._reference_links.items()}
        )
        remaining = self._remaining[:, window].T.reshape(-1, 1)
        predictions = flat(predicted)
        features, reward, terms, hard, cont, cost = self._batch_score(
            predictions, refs, flat(actions), flat(previous), links, remaining
        )
        if self.actor_cost.progress_weight:
            cost = self._progress_cost(predictions, refs["pos"], cost)
        context = self.context.unsqueeze(0).expand(num_steps, -1, -1).flatten(0, 1)
        critic = torch.cat((features, flat(goals), context, remaining), -1)
        # Split once so backward joins disjoint slices in one pass.
        rewards = reward.split(self.num_envs)
        continuations = cont.split(self.num_envs)
        costs = cost.split(self.num_envs) if cost is not None else None
        for i, (output, policy) in enumerate(zip(outputs, policies, strict=True)):
            section = slice(i * self.num_envs, (i + 1) * self.num_envs)
            yield output, self._result(
                policy,
                critic[section],
                features[section],
                rewards[i],
                {k: v[section] for k, v in terms.items()},
                hard[section],
                continuations[i],
                None if costs is None else costs[i],
            )

    def capture_checkpoint_state(
        self,
    ) -> tuple[tuple[torch.Tensor, ...], dict[str, Any]]:
        """Capture differentiable block inputs and the private sampling cursor.

        Returns:
            Current tensor leaves and metadata scoped to this reference window.
        """
        tensors = (
            self.state,
            self.history,
            self.previous_action,
            self._features,
            self._observation["policy"],
            self._observation["critic"],
        )
        if self.actor_cost.progress_weight:
            tensors += (self._progress_history,)
        return tensors, {
            "window": (id(self), self._rollout_generation),
            "steps": self._steps,
            "rng": self.generator.get_state(),
        }

    def restore_checkpoint_state(
        self, state_tensors: tuple[torch.Tensor, ...], metadata: dict[str, Any]
    ) -> TensorDict:
        """Resume inside the same rollout without sampling Replay or new noise.

        Args:
            state_tensors: Graph-connected inputs for this block.
            metadata: Frame offset, reference window identity and generator state.

        Returns:
            The original noisy observation connected to the block inputs.
        """
        if metadata["window"] != (id(self), self._rollout_generation):
            raise ValueError("Cannot restore across motion reference windows.")
        if self.actor_cost.progress_weight:
            self._progress_history = state_tensors[-1]
            state_tensors = state_tensors[:-1]
        (
            self.state,
            self.history,
            self.previous_action,
            self._features,
            policy,
            critic,
        ) = state_tensors
        self._steps = metadata["steps"]
        self.generator.set_state(metadata["rng"].cpu())
        self._observation = TensorDict(
            {"policy": policy, "critic": critic},
            batch_size=[self.num_envs],
            device=self.device,
        )
        return self._observation

    def detach_state(self) -> TensorDict:
        """Cut recurrent gradients while preserving state, reference progress and noise."""
        self.state, self.history, self.previous_action = (
            self.state.detach(),
            self.history.detach(),
            self.previous_action.detach(),
        )
        self._features = self._features.detach()
        if self.actor_cost.progress_weight:
            self._progress_history = self._progress_history.detach()
        self._observation = self._observation.detach()
        return self._observation

    def close(self) -> None:
        """Release no external resources; this environment owns tensor state only."""


@register_learning_env("MotionTrackingModelRL")
def _build_motion_model_environment(
    num_envs: int,
    device: torch.device,
    *,
    model: KinematicWorldModel,
    motion: MotionLibrary,
    task: MotionTrackingTask,
    start_provider: Callable[[], MotionModelStart],
    actor_cost: Mapping[str, float] | None = None,
    profile: TrackingProfile | None = None,
    **cfg: Any,
) -> MotionModelEnv:
    """Combine scalar configuration with workflow-owned model and replay resources."""
    return MotionModelEnv(
        num_envs,
        device,
        model=model,
        motion=motion,
        task=task,
        cfg=MotionModelCfg(**cfg),
        actor_cost=actor_cost,
        profile=profile,
        start_provider=start_provider,
    )
