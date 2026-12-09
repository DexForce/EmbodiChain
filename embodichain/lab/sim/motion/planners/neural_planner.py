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

"""Thin scene-routing facade for explicitly registered neural providers."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import MISSING, dataclass

import torch

from embodichain.compute.trajectory import (
    differentiate_positions,
    retime_joint_paths_at_arrivals,
    retime_synchronized_joint_paths,
)
from embodichain.neural_planning import (
    NeuralModelSpec,
    NeuralPlanRequest,
    NeuralSceneBinding,
)
from embodichain.planner_registry import create_neural_provider
from embodichain.utils import configclass
from embodichain.utils.math import matrix_from_quat, quat_from_matrix

from ._joint_limits import _resolve_joint_constraints
from ._neural_frames import fixed_link_transform
from .base_planner import BasePlanner, BasePlannerCfg, PlanOptions
from .utils import MoveType, PlanResult, PlanState

__all__ = ["NeuralPlanner", "NeuralPlannerCfg", "NeuralPlanOptions"]


@configclass
class NeuralPlannerCfg(BasePlannerCfg):
    """Select an external provider and pass its explicit configuration unchanged.

    Model loading, features, action semantics, and goal advancement belong to
    the provider. Legacy flat ONNX paths and policy feature switches are not
    supported. Provider packages register a public factory or an entry point.
    """

    planner_type: str = "neural"
    provider: str = MISSING
    provider_config: dict = MISSING


@configclass
class NeuralPlanOptions(PlanOptions):
    """Scene request metadata; complete goal sequences are never truncated."""

    control_part: str | None = None
    start_qpos: torch.Tensor | None = None
    waypoint_modalities: list[str] | None = None
    constraints: dict | None = None


def _rigid(value: object, *, device: torch.device, name: str) -> torch.Tensor:
    matrix = torch.as_tensor(value, dtype=torch.float32, device=device)
    if matrix.shape[-2:] != (4, 4) or not torch.isfinite(matrix).all():
        raise ValueError(f"{name} must contain finite 4x4 rigid transforms")
    rotation = matrix[..., :3, :3]
    eye = torch.eye(3, device=device)
    if (
        not torch.allclose(
            rotation.transpose(-1, -2) @ rotation,
            eye.expand_as(rotation),
            atol=2e-5,
            rtol=0,
        )
        or not torch.allclose(
            torch.linalg.det(rotation),
            torch.ones_like(rotation[..., 0, 0]),
            atol=2e-5,
            rtol=0,
        )
        or not torch.allclose(
            matrix[..., 3, :],
            matrix.new_tensor([0, 0, 0, 1]).expand_as(matrix[..., 3, :]),
            atol=2e-5,
            rtol=0,
        )
    ):
        raise ValueError(f"{name} must contain proper rigid transforms")
    return matrix


def _pose_matrix(pose: tuple[float, ...], device: torch.device) -> torch.Tensor:
    value = torch.as_tensor(pose, dtype=torch.float32, device=device)
    result = torch.eye(4, dtype=torch.float32, device=device)
    result[:3, :3] = matrix_from_quat(value[3:])
    result[:3, 3] = value[:3]
    return result


@dataclass(frozen=True)
class _Route:
    part: str
    rows: tuple[int, ...]
    policy_columns: tuple[int, ...]
    scene_columns: tuple[int, ...]
    reference_from_world: torch.Tensor
    runtime_from_policy_tcp: torch.Tensor

    def policy_q(self, q: torch.Tensor) -> torch.Tensor:
        return q[..., list(self.policy_columns)]

    def scene_q(self, q: torch.Tensor) -> torch.Tensor:
        return q[..., list(self.scene_columns)]

    def policy_pose(self, world_pose: torch.Tensor) -> torch.Tensor:
        return self.reference_from_world @ world_pose @ self.runtime_from_policy_tcp


class NeuralPlanner(BasePlanner):
    """Route world/scene tensors to one provider without owning policy state.

    Packed rows are part-major and explicitly retain physical scene row IDs.
    Every multi-part request synchronizes corresponding scene rows through the
    provider's groups. Joint order and fixed frame/TCP transforms are checked
    at the request boundary; the FK loop has no host scalar reads.
    """

    supported_move_types = frozenset({MoveType.EEF_MOVE, MoveType.JOINT_MOVE})
    supports_heterogeneous_waypoints = True
    supports_multi_part = True
    supports_selected_rows = True
    preserve_plan_samples = True
    preserve_failed_plan_positions = True

    def __init__(self, cfg: NeuralPlannerCfg):
        super().__init__(cfg)
        self.device = torch.device(self.device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.provider = create_neural_provider(
            cfg.provider, cfg.provider_config, device=self.device
        )
        if not isinstance(self.provider.model_spec, NeuralModelSpec):
            self.provider.close()
            raise TypeError("Neural providers must publish NeuralModelSpec")

    @property
    def model_spec(self) -> NeuralModelSpec:
        """Public provider capabilities, derived from the provider's verified model."""
        return self.provider.model_spec

    @property
    def trajectory_constraints(self) -> Mapping[str, object] | None:
        return self.provider.trajectory_options.constraints

    def default_plan_options(self) -> NeuralPlanOptions:
        return NeuralPlanOptions()

    def with_motion_context(
        self,
        options: PlanOptions,
        *,
        control_part: str | None = None,
        start_qpos: torch.Tensor | None = None,
    ) -> NeuralPlanOptions:
        if not isinstance(options, NeuralPlanOptions):
            raise TypeError("NeuralPlanner requires NeuralPlanOptions")
        result = deepcopy(options)
        if (
            result.control_part is not None
            and control_part is not None
            and result.control_part != control_part
        ):
            raise ValueError("Conflicting neural control_part values")
        result.control_part = control_part or result.control_part
        if start_qpos is not None:
            result.start_qpos = start_qpos.clone()
        return result

    def _route(self, part: str, rows: tuple[int, ...]) -> _Route:
        spec = self.model_spec
        binding = self.provider.scene_bindings.get(part, NeuralSceneBinding())
        joint_ids = self.robot.get_joint_ids(part)
        scene_names = tuple(self.robot.joint_names[index] for index in joint_ids)
        model_names = binding.joint_names or spec.joint_names
        if len(scene_names) != len(spec.joint_names) or set(model_names) != set(
            scene_names
        ):
            raise ValueError(
                f"Part {part!r} joint names do not match the model; provide an explicit scene binding in model order"
            )
        columns = tuple(scene_names.index(name) for name in model_names)
        reverse = tuple(columns.index(index) for index in range(len(columns)))
        limits = self.robot.get_qpos_limits(name=part, env_ids=rows).to(
            self.device, torch.float32
        )[:, list(columns)]
        expected = limits.new_tensor(list(zip(spec.lower, spec.upper)))
        if limits.shape != (len(rows), len(columns), 2) or not torch.allclose(
            limits, expected.expand_as(limits), atol=1e-5, rtol=0
        ):
            raise ValueError(
                f"Part {part!r} physical joint limits do not match the model"
            )
        solver = self.robot.get_solver(part)
        if solver is None:
            raise ValueError(
                f"Part {part!r} requires an FK solver for its mapped model TCP link"
            )
        reference = self.robot.get_link_pose(
            binding.reference_link or spec.reference_link, env_ids=rows, to_matrix=True
        )
        world_from_reference = _rigid(
            reference, device=self.device, name="reference frame"
        ) @ _pose_matrix(spec.reference_offset, self.device)
        runtime_tcp = _rigid(solver.get_tcp(), device=self.device, name="solver TCP")
        runtime_from_policy = (
            torch.linalg.inv(runtime_tcp)
            @ fixed_link_transform(
                self.robot,
                solver.end_link_name,
                binding.tcp_link or spec.tcp_link,
                self.device,
            )
            @ _pose_matrix(spec.tcp_offset, self.device)
        )
        return _Route(
            part,
            rows,
            columns,
            reverse,
            torch.linalg.inv(world_from_reference),
            runtime_from_policy,
        )

    def scene_transforms(self, control_part: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Return owned policy_T_world and runtime_TCP_T_policy_TCP transforms.

        This read-only scene binding inspection uses the same checks and named
        physical rows as planning. The first result is [B,4,4], the second
        [4,4]. A differing solver/model TCP link must have a proven fixed-joint
        path in the assembled robot; a moving relative link is rejected.

        Args:
            control_part: Named scene control part to inspect.

        Returns:
            Policy-from-world transforms with shape ``[B, 4, 4]`` and the
            runtime-TCP-from-policy-TCP transform with shape ``[4, 4]``.

        Raises:
            ValueError: Joint limits, names or fixed frame mappings disagree
                with the provider's model specification.
        """
        rows = getattr(self, "_planning_env_ids", None)
        rows = tuple(range(self.robot.num_instances)) if rows is None else tuple(rows)
        route = self._route(control_part, rows)
        return route.reference_from_world.clone(), route.runtime_from_policy_tcp.clone()

    def plan(
        self, target_states: list[PlanState], options: NeuralPlanOptions | None = None
    ) -> PlanResult:
        options = self.default_plan_options() if options is None else options
        if not isinstance(options, NeuralPlanOptions):
            raise TypeError("NeuralPlanner requires NeuralPlanOptions")
        part = options.control_part
        if part is None:
            candidates = tuple(self.provider.scene_bindings) or tuple(
                self.robot.control_parts or {}
            )
            if len(candidates) != 1:
                raise ValueError(
                    "Set control_part for an unambiguous neural scene binding"
                )
            part = candidates[0]
        return self.plan_multi_part({part: target_states}, {part: options})[part]

    def plan_multi_part(
        self,
        target_states: Mapping[str, list[PlanState]],
        options: Mapping[str, NeuralPlanOptions] | None = None,
        *,
        synchronize_waypoints: bool = True,
    ) -> dict[str, PlanResult]:
        """Plan compatible parts in one model call per step, with shared goal boundaries."""
        if not synchronize_waypoints:
            raise ValueError(
                "Neural multi-part requests always synchronize goal boundaries"
            )
        if not target_states or any(not states for states in target_states.values()):
            raise ValueError("Neural requests require at least one goal per part")
        parts = tuple(target_states)
        if options is None:
            options = {part: NeuralPlanOptions(control_part=part) for part in parts}
        if set(options) != set(parts) or any(
            not isinstance(value, NeuralPlanOptions) for value in options.values()
        ):
            raise ValueError("Neural multi-part options must match the requested parts")
        counts = {len(states) for states in target_states.values()}
        if len(counts) != 1:
            raise ValueError("Synchronized parts must have equal goal counts")
        goal_count = counts.pop()
        if goal_count > self.model_spec.goal_capacity:
            raise ValueError(
                "Complete goal sequence exceeds the configured task goal_capacity"
            )
        rows = getattr(self, "_planning_env_ids", None)
        rows = tuple(range(self.robot.num_instances)) if rows is None else tuple(rows)
        batch, joints = len(rows), len(self.model_spec.joint_names)
        actor_batch = batch * len(parts)
        bounds = self.model_spec.batch_size_range
        if bounds is not None and not bounds[0] <= actor_batch <= bounds[1]:
            raise ValueError(
                f"Packed actor batch {actor_batch} is outside model bounds {bounds}"
            )
        joint_sets = [set(self.robot.get_joint_ids(part)) for part in parts]
        if sum(map(len, joint_sets)) != len(set().union(*joint_sets)):
            raise ValueError("Multi-part neural control joints must be disjoint")
        routes = {part: self._route(part, rows) for part in parts}
        starts, goal_q, goal_p, goal_r, masks = [], [], [], [], []
        for part in parts:
            route, opts = routes[part], options[part]
            if opts.constraints is not None and (
                not isinstance(opts.constraints, Mapping)
                or set(opts.constraints) - {"velocity", "acceleration"}
            ):
                raise ValueError(
                    "Neural timing constraints support velocity and acceleration"
                )
            if opts.control_part is not None and opts.control_part != part:
                raise ValueError(
                    "Neural options control_part disagrees with request key"
                )
            start = (
                self.robot.get_qpos(name=part)[list(rows)]
                if opts.start_qpos is None
                else opts.start_qpos
            )
            if start.shape != (batch, joints) or start.device != torch.device(
                self.device
            ):
                raise ValueError(
                    "start_qpos must match selected scene rows, joints and device"
                )
            starts.append(route.policy_q(start).to(torch.float32))
            modalities = opts.waypoint_modalities
            if modalities is not None and len(modalities) != goal_count:
                raise ValueError("waypoint_modalities must match complete goal count")
            q = torch.zeros(batch, goal_count, joints, device=self.device)
            p = torch.zeros(batch, goal_count, 3, device=self.device)
            r = torch.zeros(batch, goal_count, 4, device=self.device)
            r[..., 3] = 1
            mask = torch.zeros(
                batch, goal_count, 3, dtype=torch.bool, device=self.device
            )
            for index, state in enumerate(target_states[part]):
                modality = (
                    modalities[index]
                    if modalities is not None
                    else ("joint" if state.move_type == MoveType.JOINT_MOVE else "pose")
                )
                if modality not in self.model_spec.modalities:
                    raise ValueError(
                        f"Model does not support waypoint modality {modality!r}"
                    )
                if modality == "joint":
                    if (
                        state.move_type != MoveType.JOINT_MOVE
                        or state.qpos is None
                        or state.qpos.shape != (batch, joints)
                    ):
                        raise ValueError(
                            "Joint goals require JOINT_MOVE and [B,J] qpos"
                        )
                    q[:, index] = route.policy_q(
                        state.qpos.to(self.device, torch.float32)
                    )
                    mask[:, index, 2] = True
                else:
                    if not state.is_world_coordinate:
                        raise ValueError(
                            "Neural Cartesian goals must use world coordinates"
                        )
                    if (
                        state.move_type != MoveType.EEF_MOVE
                        or state.xpos is None
                        or state.xpos.shape != (batch, 4, 4)
                    ):
                        raise ValueError(
                            "Cartesian goals require EEF_MOVE and [B,4,4] xpos"
                        )
                    if modality == "position" and torch.any(
                        route.runtime_from_policy_tcp[:3, 3].abs() > 1e-7
                    ):
                        raise ValueError(
                            "Position-only goals cannot translate a nonzero TCP offset without a requested orientation"
                        )
                    pose = route.policy_pose(
                        _rigid(state.xpos, device=self.device, name="goal pose")
                    )
                    p[:, index] = pose[:, :3, 3]
                    r[:, index] = quat_from_matrix(pose[:, :3, :3])
                    mask[:, index, 0] = modality in ("position", "pose")
                    mask[:, index, 1] = modality in ("orientation", "pose")
            goal_q.append(q)
            goal_p.append(p)
            goal_r.append(r)
            masks.append(mask)

        def forward_kinematics(packed_q: torch.Tensor) -> torch.Tensor:
            poses = []
            for index, part in enumerate(parts):
                route = routes[part]
                local_q = route.scene_q(packed_q[index * batch : (index + 1) * batch])
                world = self.robot.compute_fk(
                    qpos=local_q, name=part, env_ids=rows, to_matrix=True
                )
                poses.append(route.policy_pose(world))
            return torch.cat(poses)

        request = NeuralPlanRequest(
            torch.cat(starts),
            torch.cat(goal_q),
            torch.cat(goal_p),
            torch.cat(goal_r),
            torch.cat(masks),
            torch.full(
                (actor_batch,), goal_count, dtype=torch.int64, device=self.device
            ),
            tuple((part, row) for part in parts for row in rows),
            tuple(
                tuple(index * batch + row for index in range(len(parts)))
                for row in range(batch)
            ),
            forward_kinematics,
        )
        output = self.provider.plan(request)
        positions = {
            part: routes[part]
            .scene_q(output.positions[index * batch : (index + 1) * batch])
            .clone()
            for index, part in enumerate(parts)
        }
        lengths = {
            part: output.lengths[index * batch : (index + 1) * batch].clone()
            for index, part in enumerate(parts)
        }
        completions = {
            part: output.completion_indices[index * batch : (index + 1) * batch].clone()
            for index, part in enumerate(parts)
        }
        arrivals = {
            part: output.arrival_indices[index * batch : (index + 1) * batch].clone()
            for index, part in enumerate(parts)
        }
        settings = self.provider.trajectory_options
        limits = {}
        for part in parts:
            if (
                settings.constraints is not None
                or options[part].constraints is not None
            ):
                limits[part] = _resolve_joint_constraints(
                    self.robot,
                    settings.constraints or {},
                    dof=joints,
                    control_part=part,
                    batch_size=batch,
                    env_ids=rows,
                    request_constraints=options[part].constraints,
                )
        if limits and len(limits) != len(parts):
            raise ValueError(
                "All synchronized parts must select the same retiming mode"
            )
        timed = None
        if limits:
            if len(parts) > 1:
                timed = retime_synchronized_joint_paths(
                    positions,
                    {part: limits[part]["velocity"] for part in parts},
                    {part: limits[part]["acceleration"] for part in parts},
                    completions[parts[0]],
                    sample_dt=settings.dt,
                    path_lengths=lengths[parts[0]],
                )
            else:
                part = parts[0]
                timed = {
                    part: retime_joint_paths_at_arrivals(
                        positions[part],
                        limits[part]["velocity"],
                        limits[part]["acceleration"],
                        completions[part],
                        sample_dt=settings.dt,
                        path_lengths=lengths[part],
                    )
                }
        results = {}
        for index, part in enumerate(parts):
            raw, valid = positions[part], lengths[part]
            success = output.success[index * batch : (index + 1) * batch].clone()
            if timed is not None:
                path, velocity, acceleration, dt, retimed, _, indices = timed[part]
                success &= retimed
            else:
                path = raw.clone()
                dt = path.new_full(path.shape[:2], settings.dt)
                dt[:, 0] = 0
                dt.masked_fill_(
                    torch.arange(path.shape[1], device=self.device)[None]
                    >= valid[:, None],
                    0,
                )
                velocity = differentiate_positions(
                    path, dt, path_lengths=valid, order=1
                )
                acceleration = differentiate_positions(
                    path, dt, path_lengths=valid, order=2
                )
                indices = arrivals[part].clone()
            results[part] = PlanResult(
                success=success,
                positions=path,
                velocities=velocity,
                accelerations=acceleration,
                dt=dt,
                policy_rollout_positions=raw,
                policy_rollout_lengths=valid,
                waypoint_indices=indices,
                policy_waypoint_indices=arrivals[part],
                policy_completion_indices=completions[part],
                policy_batching={
                    "scene_batch_size": batch,
                    "control_part_count": len(parts),
                    "actor_batch_size": actor_batch,
                    "policy_forward_calls": output.forward_calls,
                },
            )
        return results

    def close(self) -> None:
        self.provider.close()
