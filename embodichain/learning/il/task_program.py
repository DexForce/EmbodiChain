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
"""Optional Task Program expert with explicit controller-consumption receipts."""

from __future__ import annotations

from contextlib import nullcontext
from copy import deepcopy
import hashlib
import json
from typing import Any, Literal
import torch

from embodichain.utils import configclass
from .types import CollectionRequest, ExpertLabels

__all__ = ["TaskProgramExpertCfg", "TaskProgramExpert", "TaskProgramExpertUnavailable"]


class TaskProgramExpertUnavailable(RuntimeError):
    """The configured program cannot provide a qualified label at this boundary."""


@configclass
class TaskProgramExpertCfg:
    """Select the explicit expert qualification and bounded cursor behavior.

    Args:
        mode: Feedback mode requires verified effects and in-flight tracking.
            Nominal mode permits only expert execution and is not mixed DAgger.
        max_internal_transitions: Maximum zero-control segment transitions per query.
        truncate_on_unavailable: In feedback mode, cleanly truncate an episode
            when a post-step state leaves the expert's recovery domain instead
            of raising out of ``step()``. Preserves the already-qualified
            pre-action label and never synthesizes labels for invalid states.

    The first native adapter owns one environment per process. It uses the
    declared full joint-position or position-velocity controller contract,
    never a guessed projection into an unrelated policy action space.
    """

    mode: Literal["feedback", "nominal"] = "feedback"
    max_internal_transitions: int = 128
    truncate_on_unavailable: bool = False


class _TaskProgramControlEnv:
    """Keep actual controller submission, measurement and manual reset together."""

    def __init__(self, expert: TaskProgramExpert) -> None:
        self.expert = expert
        self.target = expert.env

    def __getattr__(self, name: str) -> Any:
        return getattr(self.target, name)

    @property
    def unwrapped(self) -> Any:
        return self.target.unwrapped

    def reset(self, seed: int | None = None, options: dict | None = None) -> Any:
        self.expert.discard("host_reset")
        options = {"save_data": False, **(options or {})}
        return self.target.reset(seed=seed, options=options)

    def step(self, action: torch.Tensor) -> Any:
        command = self.expert._decode(action)
        if self.expert._pending is None:
            raise RuntimeError(
                "Query the expert before advancing its control environment"
            )
        if self.expert._closed or self.expert.failure:
            raise TaskProgramExpertUnavailable(
                "Expert is closed or failed; reset before control"
            )
        if self.expert._boundary() != self.expert._token:
            raise TaskProgramExpertUnavailable(
                "State changed without an actual-action receipt"
            )
        if (
            action.dtype != self.expert._pending_values.dtype
            or action.device != self.expert._pending_values.device
        ):
            raise ValueError(
                "Controller dtype/device must match the expert action contract"
            )
        if self.expert.cfg.mode == "nominal" and not torch.equal(
            action, self.expert._pending_values
        ):
            raise ValueError("Nominal Task Programs require the exact expert action")
        bridge = self.expert._bridge
        scope = (
            self.target.task_program_bridge_scope(bridge)
            if bridge is not None
            else nullcontext()
        )
        with scope:
            obs, reward, terminated, truncated, info = self.target.step(command)
            unavailable_truncation = False
            try:
                self.expert._after_control(
                    action,
                    terminal=bool(
                        torch.as_tensor(terminated).any()
                        or torch.as_tensor(truncated).any()
                    ),
                )
            except TaskProgramExpertUnavailable:
                if not self.expert.cfg.truncate_on_unavailable:
                    raise
                self.expert._ended = True
                unavailable_truncation = True
            result = dict(info)
            status = self.expert.status()
            if unavailable_truncation:
                status["truncated_on_unavailable"] = True
                result["task_program_expert"] = status
                term_t = torch.as_tensor(terminated, dtype=torch.bool)
                trunc_t = torch.as_tensor(
                    truncated, device=term_t.device, dtype=torch.bool
                )
                truncated = torch.ones_like(trunc_t)
                return obs, reward, terminated, truncated, result
            result["task_program_expert"] = status
            if self.expert.completed:
                success = self.target.is_task_success().clone()
                result["success"] = success
                terminated = (
                    torch.as_tensor(terminated, device=success.device, dtype=torch.bool)
                    | self.expert.completed
                )
            return obs, reward, terminated, truncated, result

    def close(self, **kwargs: Any) -> Any:
        try:
            self.expert.close()
        except BaseException as failure:
            try:
                self.target.close(**kwargs)
            except BaseException as cleanup_error:
                failure.add_note(f"Environment cleanup also failed: {cleanup_error!r}")
            raise
        return self.target.close(**kwargs)


class TaskProgramExpert:
    """Query an existing configured Task Program without stepping during labelling.

    Args:
        environment: Initialized EmbodiedEnv with a Task Program and public bridge API.
        cfg: Explicit nominal-only or verified-feedback qualification.
        program: Optional program override compiled against the same environment.

    Use environment returned by this object with DaggerCollector(auto_reset=False).
    The wrapper submits ControllerAction only for an actual host step. Querying
    labels never calls env.step or mutates the policy ActionManager.

    Feedback mode reuses the program's authored tracking and recovery policies.
    It does not synthesize held-object evidence, repair arbitrary initial symbolic
    state, or grant a recovery capability to a fixed replay. Physical qualification
    remains deployment-specific.
    """

    def __init__(
        self,
        environment: Any,
        cfg: TaskProgramExpertCfg | None = None,
        *,
        program: Any = None,
    ) -> None:
        from embodichain.lab.task_program import CompiledTaskProgram
        from embodichain.lab.task_program.integrations.invocation_policy import (
            task_program_fingerprint,
        )

        self.env = environment.unwrapped
        self.cfg = deepcopy(cfg) if cfg is not None else TaskProgramExpertCfg()
        self.cfg.validate()
        if (
            self.cfg.mode not in ("feedback", "nominal")
            or type(self.cfg.max_internal_transitions) is not int
            or self.cfg.max_internal_transitions < 1
            or type(self.cfg.truncate_on_unavailable) is not bool
        ):
            raise ValueError("Invalid Task Program expert configuration")
        if self.cfg.mode == "nominal" and self.cfg.truncate_on_unavailable:
            raise ValueError(
                "Nominal Task Programs cannot truncate on expert unavailability"
            )
        if self.env.num_envs != 1:
            raise ValueError(
                "Native Task Program experts currently require one environment per process"
            )
        if getattr(self.env.cfg, "task_program_execution", "expert") == "policy":
            raise ValueError("Policy-owned Task Programs cannot be used as an expert")
        selected = (
            program
            if program is not None
            else getattr(self.env.cfg, "task_program", None)
        )
        if selected is None:
            raise ValueError("The environment has no configured Task Program")
        self.program = (
            selected
            if isinstance(selected, CompiledTaskProgram)
            else self.env.compile_task_program(selected)
        )
        self.joint_command_mode = self.env.task_program_adapter.joint_command_mode
        if self.joint_command_mode not in ("position", "position_velocity"):
            raise ValueError("Unsupported Task Program controller action contract")
        self.dof = self.env.robot.get_qpos().shape[-1]
        self.action_width = self.dof * (
            2 if self.joint_command_mode == "position_velocity" else 1
        )
        adapter = self.env.task_program_adapter
        registration = adapter.registration_fingerprint
        if registration is None:
            raise ValueError(
                "Task Program experts require a registered integration identity"
            )
        identity = dict(
            program=task_program_fingerprint(self.program),
            registration=registration,
            joint_names=list(self.env.robot.joint_names),
            action_width=self.action_width,
            joint_command_mode=self.joint_command_mode,
            step_dt=adapter.step_dt,
            configuration=self.cfg.to_dict(),
        )
        self.expert_id = (
            "task-program:"
            + hashlib.sha256(
                json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
        )
        self._previous_no_reset = getattr(self.env, "_demo_no_auto_reset", False)
        self.env._demo_no_auto_reset = True
        self.environment = _TaskProgramControlEnv(self)
        self._bridge: Any = None
        self._segments: Any = None
        self._actions: Any = None
        self._segment: Any = None
        self._pending: Any = None
        self._pending_values: torch.Tensor | None = None
        self._token: Any = None
        self._closed = False
        self._ended = False
        self.completed = False
        self.failure: str | None = None
        self.segment_results: list[dict[str, Any]] = []
        self.feedback_rejections: tuple[str, ...] = ()

    def validate_collection(self, environment: Any, *, auto_reset: bool) -> None:
        """Require the explicit action codec and pre-reset measurement lifecycle.

        Args:
            environment: Environment selected by DaggerCollector.
            auto_reset: Collector reset declaration.
        """
        if environment is not self.environment or auto_reset:
            raise ValueError("Use expert.environment with auto_reset=False")

    def begin_collection(self, request: CollectionRequest) -> None:
        """Validate the mixing request and discard only prior episode resources.

        Args:
            request: Immutable collection request and seed.
        """
        request.validate()
        if self._closed:
            raise RuntimeError("The expert is closed")
        if self.cfg.mode == "nominal" and request.beta != 1:
            raise ValueError(
                "Nominal Task Programs require beta=1; feedback qualification is separate"
            )
        self.discard("new_collection")

    def reset(self, env_ids: torch.Tensor) -> None:
        """Invalidate the expert cursor after the host has reset selected rows.

        Args:
            env_ids: Selected physical rows; only row zero is supported.
        """
        if env_ids.numel():
            if env_ids.tolist() != [0]:
                raise ValueError("Expected the single bound environment")
            self.discard("episode_reset")

    def _boundary(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        return self.env.episode_context.episode_ids, tuple(
            self.env.elapsed_steps.tolist()
        )

    def _initialize(self) -> None:
        if bool(self.env.elapsed_steps.any()):
            raise TaskProgramExpertUnavailable(
                "A new program cursor requires a freshly reset episode"
            )
        self._bridge = self.env.create_task_program_bridge(self.program)
        self._bridge.enable_control_feedback()
        self.feedback_rejections = self._bridge.policy_feedback_rejections()
        self._bridge.enable_control_feedback(allow_student=self.cfg.mode == "feedback")
        self._segments = iter(self._bridge.iter_segments())

    def _encode(self, command: Any) -> torch.Tensor:
        from tensordict import TensorDictBase

        value = command.value
        if self.joint_command_mode == "position":
            if not isinstance(value, torch.Tensor):
                raise TaskProgramExpertUnavailable(
                    "Expected full joint-position commands"
                )
            encoded = value
        else:
            if not isinstance(value, TensorDictBase) or set(value.keys()) != {
                "qpos",
                "qvel",
            }:
                raise TaskProgramExpertUnavailable(
                    "Expected explicit qpos/qvel controller commands"
                )
            encoded = torch.cat((value["qpos"], value["qvel"]), -1)
        if (
            encoded.shape != (1, self.action_width)
            or not encoded.is_floating_point()
            or not torch.isfinite(encoded).all()
        ):
            raise TaskProgramExpertUnavailable(
                "Controller command violates the expert action contract"
            )
        return encoded.detach().clone()

    def _decode(self, action: torch.Tensor) -> Any:
        from embodichain.lab.gym.envs.types import ControllerAction
        from tensordict import TensorDict

        if (
            not isinstance(action, torch.Tensor)
            or action.shape != (1, self.action_width)
            or not action.is_floating_point()
            or not torch.isfinite(action).all()
        ):
            raise ValueError("Expected finite full-joint controller targets")
        owned = action.detach().clone()
        value = (
            owned
            if self.joint_command_mode == "position"
            else TensorDict(
                {"qpos": owned[:, : self.dof], "qvel": owned[:, self.dof :]},
                batch_size=[1],
            )
        )
        return ControllerAction(value)

    def _advance(self) -> None:
        if self.failure:
            raise TaskProgramExpertUnavailable(self.failure)
        if self._bridge is None:
            self._initialize()
        for _ in range(self.cfg.max_internal_transitions):
            if self._segment is None:
                try:
                    self._segment = next(self._segments)
                except StopIteration:
                    self.completed = bool(
                        self._bridge.program_completed
                        and self._bridge.completion_mask.all()
                    )
                    if not self.completed:
                        raise TaskProgramExpertUnavailable(
                            "Task Program ended without successful validation"
                        )
                    return
                self._actions = iter(self._segment.actions)
            try:
                action = next(self._actions)
            except StopIteration:
                accepted = self._segment.validator()
                passed = bool(torch.as_tensor(accepted).all())
                self.segment_results.append(
                    {"name": self._segment.name, "accepted": passed}
                )
                if not passed:
                    raise TaskProgramExpertUnavailable(
                        f"Segment validation failed: {self._segment.name}"
                    )
                self._segment, self._actions = None, None
                continue
            if action.metadata.get("runtime_status") in ("failed", "cancelled"):
                raise TaskProgramExpertUnavailable(
                    "Semantic runtime failed before producing a qualified label"
                )
            self._pending = action.snapshot()
            self._pending_values = self._encode(action)
            self._token = self._boundary()
            return
        raise TaskProgramExpertUnavailable(
            "Task Program exceeded its zero-control transition bound"
        )

    @torch.no_grad()
    def label(self, observation: Any, env_ids: torch.Tensor) -> ExpertLabels:
        """Return a stable current-step proposal without a physical transition.

        Args:
            observation: Caller observation; planning reads the bound live providers.
            env_ids: Single bound row.

        Returns:
            Owned expert actions and an explicit current-label validity mask.
        """
        if self._closed or self._ended or self.completed or env_ids.tolist() != [0]:
            raise ValueError("Expert query does not match the active environment")
        try:
            if self._pending is None:
                self._advance()
            if self.completed:
                raise TaskProgramExpertUnavailable(
                    "Program completed without another control; reset the episode"
                )
            if self._boundary() != self._token:
                raise TaskProgramExpertUnavailable(
                    "State changed without an actual-action receipt"
                )
        except Exception as error:
            self.failure = f"{type(error).__name__}: {error}"
            raise TaskProgramExpertUnavailable(self.failure) from error
        return ExpertLabels(
            self._pending_values.clone(),
            torch.ones(1, dtype=torch.bool, device=self._pending_values.device),
        )

    def _after_control(self, actual: torch.Tensor, *, terminal: bool = False) -> None:
        previous_episodes, previous_steps = self._token
        episodes, steps = self._boundary()
        if episodes != previous_episodes or steps != tuple(
            t + 1 for t in previous_steps
        ):
            raise RuntimeError(
                "Physical transition must occur exactly once before reset"
            )
        if not self.completed:
            same = actual.dtype == self._pending_values.dtype and torch.equal(
                actual, self._pending_values
            )
            self._bridge.confirm_control_step(
                self._decode(actual),
                expected_step=self._bridge.clock.step_index,
                proposal_executed=same,
            )
        self._pending = self._pending_values = None
        self._token = None
        if terminal:
            self._ended = True
            try:
                self._settle_terminal_segment()
            except Exception as error:
                self.failure = f"{type(error).__name__}: {error}"
            return
        try:
            self._advance()
        except Exception as error:
            self.failure = f"{type(error).__name__}: {error}"
            raise TaskProgramExpertUnavailable(self.failure) from error

    def _settle_terminal_segment(self) -> None:
        """Observe the consumed command and validate without starting a new segment."""
        try:
            next(self._actions)
        except StopIteration:
            accepted = bool(torch.as_tensor(self._segment.validator()).all())
            self.segment_results.append(
                {"name": self._segment.name, "accepted": accepted}
            )
            if not accepted:
                self.failure = f"Segment validation failed: {self._segment.name}"
                return
            self._segment, self._actions = None, None
            try:
                # Segment construction is lazy; never start its action iterator.
                self._segment = next(self._segments)
            except StopIteration:
                self.completed = bool(
                    self._bridge.program_completed
                    and self._bridge.completion_mask.all()
                )
        # A further command means the current segment still needs physical time.
        # It remains unconsumed and is discarded at the imminent host reset.

    def status(self) -> dict[str, Any]:
        """Return program completion separately from deployment physical acceptance.

        Returns:
            Owned cursor diagnostics, qualifications and segment results.
        """
        return dict(
            expert_id=self.expert_id,
            mode=self.cfg.mode,
            completed=self.completed,
            failure=self.failure,
            feedback_rejections=list(self.feedback_rejections),
            segments=[dict(row) for row in self.segment_results],
        )

    def discard(self, reason: str) -> None:
        """Abandon unexecuted proposals only before host reset or destruction.

        Args:
            reason: Explicit lifecycle boundary.
        """
        if self._bridge is not None:
            self._bridge.abandon_before_reset(reason)
        if self._actions is not None:
            self._actions.close()
        if self._segments is not None:
            self._segments.close()
        self._bridge = self._segments = self._actions = self._segment = None
        self._pending = self._pending_values = self._token = None
        self.completed, self.failure, self._ended = False, None, False
        self.segment_results = []

    def close(self) -> None:
        """Release cursor resources and restore the caller's auto-reset setting."""
        if not self._closed:
            try:
                self.discard("host_close")
            finally:
                self.env._demo_no_auto_reset = self._previous_no_reset
                self._closed = True
