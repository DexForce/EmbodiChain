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

"""Bundle-backed NMG benchmark adapter; the registered method key stays stable."""

from __future__ import annotations

from collections.abc import Mapping

from copy import deepcopy
from functools import cached_property

from embodichain.learning.inference.neural_planning import NeuralModelSpec
from embodichain.planner_registry import create_neural_provider
from embodichain.lab.sim.motion.motion_generator import (
    MotionGenCfg,
    MotionGenOptions,
    MotionGenerator,
)
from embodichain.lab.sim.motion.planners import (
    MoveType,
    NeuralPlanOptions,
    NeuralPlannerCfg,
    PlanResult,
    PlanState,
)

from ..config import PlannerSpecCfg
from ..models import BenchmarkCase
from ..registry import register_planner_adapter
from .base import PlannerAdapter, PlannerContext

__all__ = ["NmgOnnxAdapter"]


class NmgOnnxAdapter(PlannerAdapter):
    """Run an explicitly configured NMG provider through NeuralPlanner.

    The historical ``nmg_onnx`` adapter key preserves benchmark method identity;
    ``provider_config.format`` explicitly selects weights, PT2 or ONNX.
    """

    configuration_features = frozenset(
        {"provider_config", "named_scene_bindings", "multi_part", "arrival_retiming"}
    )

    capabilities = frozenset(
        {
            "eef_waypoint",
            "masked_constraints",
            "joint_waypoint",
            "batched",
            "empty_world",
            "atomic_skill",
        }
    )

    def __init__(self, spec: PlannerSpecCfg, context: PlannerContext) -> None:
        super().__init__(spec, context)
        self.motion_generator: MotionGenerator | None = None

    @property
    def retime(self) -> bool:
        """Whether this row re-parameterizes the rollout under dynamic limits."""
        return bool(self.spec.config.get("retime", False))

    @property
    def timing_is_solved(self) -> bool:
        """Whether reported timing is solved rather than nominal.

        Without retiming the policy integrates a joint delta per step and never
        solves a duration, so its ``dt`` carries no executable timing and the
        row must be reported as N/A. Retiming replaces that constant with a
        solved parameterization, which makes the duration comparable.
        """
        return self.retime

    def _retiming_constraints(self) -> dict[str, object]:
        """Use the shared suite budgets and strictest effective Robot caps."""
        limits = self.resolve_motion_limits(require_timing=True)
        return {"velocity": limits["velocity"], "acceleration": limits["acceleration"]}

    def _provider_values(self) -> dict[str, object]:
        """Copy explicit provider configuration; benchmark timing owns its limits."""
        allowed = {"provider", "provider_config", "retime", "model_revision"}
        unknown = set(self.spec.config) - allowed
        if unknown:
            raise ValueError(
                f"Unsupported NMG benchmark configuration: {sorted(unknown)}"
            )
        values = self.spec.config.get("provider_config")
        if not isinstance(values, dict) or not (
            values.get("bundle_path") or values.get("pretrained")
        ):
            raise ValueError(
                "NMG requires provider_config.bundle_path, provider_config.pretrained, or --nmg-bundle-path."
            )
        values = deepcopy(values)
        trajectory = values.setdefault("trajectory", {})
        if not isinstance(trajectory, dict):
            raise TypeError("provider_config.trajectory must be a mapping")
        if trajectory.get("constraints") is not None:
            raise ValueError(
                "Configure benchmark motion limits in protocol and select retime=true."
            )
        return values

    @cached_property
    def _provider_preflight(self) -> tuple[NeuralModelSpec | None, str | None]:
        """Validate the bundle/backend and read public capabilities before timing."""
        provider = None
        try:
            provider = create_neural_provider(
                str(self.spec.config.get("provider", "nmg")),
                self._provider_values(),
                device=self.context.device,
            )
            if not isinstance(provider.model_spec, NeuralModelSpec):
                raise TypeError("Neural provider must publish NeuralModelSpec")
            return provider.model_spec, None
        except Exception as exc:
            return None, f"NMG provider unavailable: {exc}"
        finally:
            if provider is not None:
                provider.close()

    def _resolved_model_revision(self) -> str:
        """Record the verified manifest identity unless the caller supplies a label."""
        configured = self.spec.config.get("model_revision")
        if configured:
            return str(configured)
        model, _ = self._provider_preflight
        return (
            model.identity if model is not None else super()._resolved_model_revision()
        )

    def availability(self) -> tuple[bool, str | None]:
        """Require a valid bundle and installed provider; never fall back to v1."""
        model, reason = self._provider_preflight
        return model is not None, reason

    def supports_case(self, case: BenchmarkCase) -> tuple[bool, str | None]:
        """Check complete task capacity and declared physical target modalities."""
        supported, reason = super().supports_case(case)
        if not supported:
            return supported, reason
        model, _ = self._provider_preflight
        if model is None:
            provider_cfg = self.spec.config.get("provider_config")
            task_cfg = (
                provider_cfg.get("task_config")
                if isinstance(provider_cfg, Mapping)
                else None
            ) or self.spec.config.get("task")
            goal_cap = (
                task_cfg.get("goal_capacity") if isinstance(task_cfg, Mapping) else None
            )
            if isinstance(goal_cap, int) and case.num_waypoints > goal_cap:
                return False, (
                    f"NMG task config supports at most {goal_cap} waypoints; "
                    f"case has {case.num_waypoints} and was not truncated or split."
                )
            return True, None
        if case.num_waypoints > model.goal_capacity:
            return False, (
                f"NMG provider supports at most {model.goal_capacity} waypoints; "
                f"case has {case.num_waypoints} and was not truncated or split."
            )
        modalities = case.case_parameters.get("constraint_modalities")
        if modalities is None:
            mode = case.case_parameters.get(
                "motion_validity", "ordered_cartesian_waypoints"
            )
            modalities = ("joint",) if mode == "ordered_joint_waypoints" else ("pose",)
        unsupported = set(modalities) - set(model.modalities)
        if unsupported:
            return (
                False,
                f"NMG provider does not support modalities {sorted(unsupported)}.",
            )
        # Position-only TCP conversion depends on the live Robot's named frames;
        # NeuralPlanner validates it during scene routing, without guessed poses.
        return True, None

    @property
    def motion_policy_planner(self) -> str:
        """Select EmbodiChain's neural MotionGenerator backend."""
        return "neural"

    def build(self) -> None:
        """Construct the registered provider facade with suite-owned timing limits."""
        available, reason = self.availability()
        if not available:
            raise RuntimeError(reason)
        self.resolve_motion_limits(require_timing=self.retime)
        values = self._provider_values()
        # Explicit None preserves the nominal row even when NMG retimes by default.
        values["trajectory"]["constraints"] = (
            self._retiming_constraints() if self.retime else None
        )
        self.motion_generator = MotionGenerator(
            MotionGenCfg(
                planner_cfg=NeuralPlannerCfg(
                    planner_type=self.motion_policy_planner,
                    robot_uid=self.context.robot.uid,
                    provider=str(self.spec.config.get("provider", "nmg")),
                    provider_config=values,
                )
            )
        )
        model = self.motion_generator.planner.model_spec
        self.fixed_batch_size = model.fixed_batch_size

    def atomic_plan_options(
        self, *, control_dt: float | None = None
    ) -> NeuralPlanOptions | None:
        """Provide the suite's timing limits for retimed Atomic Skill trials.

        Args:
            control_dt: Host control period, if known. NMG uses its configured
                maximum output sample interval.

        Returns:
            Native options with the resolved suite budgets, or ``None`` for a
            nominal NMG rollout.
        """
        if self.retime:
            return NeuralPlanOptions(constraints=self._retiming_constraints())
        return None

    def plan(self, case: BenchmarkCase) -> PlanResult:
        """Plan all ordered constraints in one closed-loop rollout."""
        if self.motion_generator is None:
            raise RuntimeError("NMG adapter must be built before plan().")
        motion_validity = case.case_parameters.get(
            "motion_validity", "ordered_cartesian_waypoints"
        )
        modalities = None
        if "constraint_modalities" in case.case_parameters:
            modalities = list(case.case_parameters["constraint_modalities"])
            targets = [
                (
                    PlanState.from_qpos(
                        case.reference_qpos[:, index], move_type=MoveType.JOINT_MOVE
                    )
                    if modality == "joint"
                    else PlanState.from_xpos(
                        case.target_waypoints[:, index], move_type=MoveType.EEF_MOVE
                    )
                )
                for index, modality in enumerate(modalities)
            ]
        elif motion_validity == "ordered_joint_waypoints":
            targets = [
                PlanState.from_qpos(
                    case.reference_qpos[:, index], move_type=MoveType.JOINT_MOVE
                )
                for index in range(case.num_waypoints)
            ]
        elif motion_validity == "ordered_cartesian_waypoints":
            targets = [
                PlanState.from_xpos(
                    case.target_waypoints[:, index], move_type=MoveType.EEF_MOVE
                )
                for index in range(case.num_waypoints)
            ]
        else:
            raise ValueError(f"Unsupported motion_validity mode {motion_validity!r}.")
        return self.motion_generator.generate(
            targets,
            MotionGenOptions(
                start_qpos=case.start_qpos,
                control_part=self.context.control_part,
                plan_opts=NeuralPlanOptions(waypoint_modalities=modalities),
            ),
        )

    def close(self) -> None:
        """Release the adapter-owned MotionGenerator."""
        self._close_motion_generator()


register_planner_adapter("nmg_onnx", NmgOnnxAdapter)
