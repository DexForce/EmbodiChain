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
from embodichain.learning.inference.neural_planning import (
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
    """Select a registered or installed provider and pass its configuration unchanged.

    Model loading, features, action semantics, and goal advancement belong to
    the provider. Legacy flat ONNX paths and policy feature switches are not
    supported. Provider packages register a public factory or an entry point.
    """

    planner_type: str = "neural"
    provider: str = MISSING
    provider_config: dict = MISSING


def _detach_joint_limits(limits: dict | None) -> dict | None:
    """Detach computed tensors before configclass copies numeric inputs."""
    if not isinstance(limits, Mapping):
        return limits
    return {
        name: limit.detach() if isinstance(limit, torch.Tensor) else limit
        for name, limit in limits.items()
    }


@configclass
class NeuralPlanOptions(PlanOptions):
    """Scene request metadata; complete goal sequences are never truncated."""

    control_part: str | None = None
    start_qpos: torch.Tensor | None = None
    waypoint_modalities: list[str] | None = None
    constraints: dict | None = None
    apply_limits_to_policy: bool = False
    """Also use resolved timing limits during rollout on supporting providers."""

    def __post_init__(self) -> None:
        """Take a numeric snapshot of tensor-valued request inputs."""
        if isinstance(self.start_qpos, torch.Tensor):
            self.start_qpos = self.start_qpos.detach()
        self.constraints = _detach_joint_limits(self.constraints)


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


def _batch_in_bounds(size: int, bounds: tuple[int, int | None] | None) -> bool:
    if bounds is None:
        return True
    low, high = bounds
    return low <= size and (high is None or size <= high)


def _pad_holds_for_retiming(
    positions: torch.Tensor, lengths: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expand 1-sample step-0 holds to a 2-sample stationary prefix for TOPPRA."""
    padded = (
        torch.cat((positions, positions), dim=1)
        if positions.shape[1] == 1
        else positions.clone()
    )
    single = lengths == 1
    if bool(single.any()):
        padded[single, 1] = padded[single, 0]
    return padded, lengths.clamp(min=2)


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
    Independent multi-part requests pack into singleton groups by default and
    fall back to sequential per-part calls when ``batch_size_range`` cannot fit
    the packed actor batch; ``synchronize_waypoints=True`` opts into shared goal
    barriers and synchronized retiming. Joint order and fixed frame/TCP
    transforms are checked at the request boundary; the FK loop has no host
    scalar reads.
    """

    supported_move_types = frozenset({MoveType.EEF_MOVE, MoveType.JOINT_MOVE})
    supports_heterogeneous_waypoints = True
    supports_multi_part = True
    supports_selected_rows = True
    preserve_plan_samples = True
    preserve_failed_plan_positions = True

    def __init__(self, cfg: NeuralPlannerCfg) -> None:
        if (
            cfg.provider is MISSING
            or not isinstance(cfg.provider, str)
            or not cfg.provider
        ):
            raise ValueError(
                "NeuralPlannerCfg.provider must be a nonempty provider name"
            )
        if cfg.provider_config is MISSING or not isinstance(
            cfg.provider_config, Mapping
        ):
            raise ValueError("NeuralPlannerCfg.provider_config must be a mapping")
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
        world_from_link = _rigid(reference, device=self.device, name="reference frame")
        link_from_reference = _pose_matrix(spec.reference_offset, self.device)
        if binding.reference_offset is not None:
            link_from_reference = (
                _pose_matrix(binding.reference_offset, self.device)
                @ link_from_reference
            )
        world_from_reference = world_from_link @ link_from_reference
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

    def _compute_xpos_list(
        self, path: torch.Tensor, part: str, rows: tuple[int, ...]
    ) -> torch.Tensor | None:
        batch_fk = getattr(self.robot, "compute_batch_fk", None)
        if callable(batch_fk):
            return batch_fk(
                qpos=path.to(dtype=torch.float32),
                name=part,
                env_ids=rows,
                to_matrix=True,
            )
        return None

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

    def _resolve_limits(
        self,
        routes: Mapping[str, _Route],
        options: Mapping[str, NeuralPlanOptions],
        rows: tuple[int, ...],
    ) -> tuple[dict[str, dict[str, object]], torch.Tensor | None, torch.Tensor | None]:
        """Resolve scene-order timing bounds once and pack optional policy inputs."""
        configured = self.trajectory_constraints
        defaults = {
            "velocity": self.model_spec.velocity_limit_rad_s,
            "acceleration": self.model_spec.acceleration_limit_rad_s2,
        }
        limits = {}
        for part, route in routes.items():
            opts = options[part]
            if opts.constraints is not None and (
                not isinstance(opts.constraints, Mapping)
                or set(opts.constraints) - {"velocity", "acceleration"}
            ):
                raise ValueError(
                    "Neural timing constraints support velocity and acceleration"
                )
            if type(opts.apply_limits_to_policy) is not bool:
                raise TypeError("apply_limits_to_policy must be a bool")
            if (
                opts.apply_limits_to_policy
                and not self.model_spec.supports_policy_limits
            ):
                raise ValueError("This provider does not support policy limits")
            if configured is None and opts.constraints is None:
                if opts.apply_limits_to_policy:
                    raise ValueError("Policy limits require retiming constraints")
                continue

            # Only bundle defaults need to be reordered into scene order.
            bounds = dict(configured or {})
            for key, values in defaults.items():
                if (
                    values is not None
                    and bounds.get(key) is None
                    and (opts.constraints or {}).get(key) is None
                ):
                    bounds[key] = [values[i] for i in route.scene_columns]
            limits[part] = _resolve_joint_constraints(
                self.robot,
                bounds,
                dof=len(route.policy_columns),
                control_part=part,
                batch_size=len(rows),
                env_ids=rows,
                request_constraints=opts.constraints,
                allow_zero_acceleration=True,
            )

        if not any(opt.apply_limits_to_policy for opt in options.values()):
            return limits, None, None

        def pack(key: str) -> torch.Tensor:
            # Match the part-major layout of initial_q. Unconditioned arms
            # in the same batch retain the model's ordinary policy inputs.
            values = []
            for part, route in routes.items():
                if not options[part].apply_limits_to_policy:
                    if defaults[key] is None:
                        raise ValueError(
                            f"Mixed policy limits require model {key} defaults"
                        )
                    values.append(torch.tensor(defaults[key], dtype=torch.float64))
                    continue
                limit = torch.as_tensor(limits[part][key])
                if limit.ndim == 2:
                    if not torch.equal(-limit[:, 0], limit[:, 1]):
                        raise ValueError(f"Policy {key} limits must be symmetric")
                    limit = limit[:, 1]
                values.append(route.policy_q(limit))
            packed = torch.stack(values).float()
            if not bool((torch.isfinite(packed) & (packed > 0)).all()):
                raise ValueError(f"Policy {key} limits must be finite and positive")
            return packed.to(self.device).repeat_interleave(len(rows), dim=0)

        return limits, pack("velocity"), pack("acceleration")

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
        return self.plan_multi_part(
            {part: target_states}, {part: options}, synchronize_waypoints=False
        )[part]

    def plan_multi_part(
        self,
        target_states: Mapping[str, list[PlanState]],
        options: Mapping[str, NeuralPlanOptions] | None = None,
        *,
        synchronize_waypoints: bool = False,
    ) -> dict[str, PlanResult]:
        """Plan compatible parts in one packed model batch.

        By default (``synchronize_waypoints=False``), each part owns an
        independent goal sequence, singleton group, and per-part retiming, and
        falls back to sequential per-part planning when ``batch_size_range``
        cannot accommodate the combined batch. Setting
        ``synchronize_waypoints=True`` requires equal goal counts and pairs
        corresponding scene rows across parts with shared arrival barriers and
        synchronized retiming.
        """
        if not target_states or any(not states for states in target_states.values()):
            raise ValueError("Neural requests require at least one goal per part")
        parts = tuple(target_states)
        if options is None:
            options = {part: NeuralPlanOptions(control_part=part) for part in parts}
        if set(options) != set(parts) or any(
            not isinstance(value, NeuralPlanOptions) for value in options.values()
        ):
            raise ValueError("Neural multi-part options must match the requested parts")
        for part in parts:
            if options[part].control_part not in (None, part):
                raise ValueError(
                    "Neural options control_part disagrees with request key"
                )
        part_counts = {part: len(target_states[part]) for part in parts}
        if synchronize_waypoints and len(set(part_counts.values())) != 1:
            raise ValueError("Synchronized parts must have equal goal counts")
        max_goals = max(part_counts.values())
        if max_goals > self.model_spec.goal_capacity:
            raise ValueError(
                "Complete goal sequence exceeds the configured task goal_capacity"
            )
        rows = getattr(self, "_planning_env_ids", None)
        rows = tuple(range(self.robot.num_instances)) if rows is None else tuple(rows)
        batch, joints = len(rows), len(self.model_spec.joint_names)
        actor_batch = batch * len(parts)
        bounds = self.model_spec.batch_size_range
        if not _batch_in_bounds(actor_batch, bounds):
            if (
                not synchronize_waypoints
                and len(parts) > 1
                and _batch_in_bounds(batch, bounds)
            ):
                return {
                    part: self.plan(
                        target_states[part],
                        self.with_motion_context(options[part], control_part=part),
                    )
                    for part in parts
                }
            raise ValueError(
                f"Packed actor batch {actor_batch} is outside model bounds {bounds}"
            )
        joint_sets = [set(self.robot.get_joint_ids(part)) for part in parts]
        if sum(map(len, joint_sets)) != len(set().union(*joint_sets)):
            raise ValueError("Multi-part neural control joints must be disjoint")
        routes = {part: self._route(part, rows) for part in parts}
        starts, goal_q, goal_p, goal_r, masks, goal_counts = [], [], [], [], [], []
        for part in parts:
            route, opts = routes[part], options[part]
            part_goal_count = part_counts[part]
            if opts.start_qpos is None:
                start = self.robot.get_qpos(name=part)[list(rows)].to(
                    device=self.device, dtype=torch.float32
                )
            else:
                start = torch.as_tensor(
                    opts.start_qpos, dtype=torch.float32, device=self.device
                )
                if start.ndim == 1 and batch == 1:
                    start = start.unsqueeze(0)
            if start.shape != (batch, joints) or not torch.isfinite(start).all():
                raise ValueError(
                    "start_qpos must be finite and match selected scene rows and joints"
                )
            starts.append(route.policy_q(start))
            modalities = opts.waypoint_modalities
            if modalities is not None and len(modalities) != part_goal_count:
                raise ValueError("waypoint_modalities must match complete goal count")
            q = torch.zeros(batch, max_goals, joints, device=self.device)
            p = torch.zeros(batch, max_goals, 3, device=self.device)
            r = torch.zeros(batch, max_goals, 4, device=self.device)
            r[..., 3] = 1
            mask = torch.zeros(
                batch, max_goals, 3, dtype=torch.bool, device=self.device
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
            goal_counts.append(
                torch.full(
                    (batch,), part_goal_count, dtype=torch.int64, device=self.device
                )
            )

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

        groups = (
            tuple(
                tuple(index * batch + row for index in range(len(parts)))
                for row in range(batch)
            )
            if synchronize_waypoints and len(parts) > 1
            else tuple((row_index,) for row_index in range(actor_batch))
        )
        settings = self.provider.trajectory_options
        limits, speed, accel = self._resolve_limits(routes, options, rows)
        if synchronize_waypoints and limits and len(limits) != len(parts):
            raise ValueError(
                "All synchronized parts must select the same retiming mode"
            )
        request = NeuralPlanRequest(
            torch.cat(starts),
            torch.cat(goal_q),
            torch.cat(goal_p),
            torch.cat(goal_r),
            torch.cat(masks),
            torch.cat(goal_counts),
            tuple((part, row) for part in parts for row in rows),
            groups,
            forward_kinematics,
            velocity_limit=speed,
            acceleration_limit=accel,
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
            part: output.completion_indices[
                index * batch : (index + 1) * batch, : part_counts[part]
            ].clone()
            for index, part in enumerate(parts)
        }
        arrivals = {
            part: output.arrival_indices[
                index * batch : (index + 1) * batch, : part_counts[part]
            ].clone()
            for index, part in enumerate(parts)
        }
        timed: dict[str, tuple[torch.Tensor, ...]] = {}
        if limits:
            if synchronize_waypoints and len(parts) > 1:
                ref_len = lengths[parts[0]]
                ref_comp = completions[parts[0]]
                for other in parts[1:]:
                    if not torch.equal(lengths[other], ref_len) or not torch.equal(
                        completions[other], ref_comp
                    ):
                        raise ValueError(
                            "Synchronized parts returned inconsistent path lengths or completion indices"
                        )
                padded_pos = {}
                padded_len = ref_len
                for part in parts:
                    padded_pos[part], padded_len = _pad_holds_for_retiming(
                        positions[part], ref_len
                    )
                timed = retime_synchronized_joint_paths(
                    padded_pos,
                    {part: limits[part]["velocity"] for part in parts},
                    {part: limits[part]["acceleration"] for part in parts},
                    ref_comp,
                    sample_dt=settings.dt,
                    path_lengths=padded_len,
                    output_dtype=torch.float64,
                )
            else:
                for part in parts:
                    if part not in limits:
                        continue
                    part_events = (
                        completions[part] if synchronize_waypoints else arrivals[part]
                    )
                    padded_p, padded_l = _pad_holds_for_retiming(
                        positions[part], lengths[part]
                    )
                    timed[part] = retime_joint_paths_at_arrivals(
                        padded_p,
                        limits[part]["velocity"],
                        limits[part]["acceleration"],
                        part_events,
                        sample_dt=settings.dt,
                        path_lengths=padded_l,
                        output_dtype=torch.float64,
                    )
        results = {}
        for index, part in enumerate(parts):
            raw, valid = positions[part], lengths[part]
            success = output.success[index * batch : (index + 1) * batch].clone()
            if part in timed:
                path, velocity, acceleration, dt, retimed, _, indices = timed[part]
                path = path.clone()
                velocity = velocity.clone()
                acceleration = acceleration.clone()
                dt = dt.clone()
                indices = indices.clone()
                failed = ~retimed
                if bool(failed.any()):
                    path[failed] = (
                        raw[failed, :1]
                        .to(dtype=path.dtype)
                        .expand(-1, path.shape[1], -1)
                    )
                    velocity[failed] = 0
                    acceleration[failed] = 0
                    dt[failed] = 0
                    indices[failed] = -1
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
                indices = (
                    completions[part].clone()
                    if synchronize_waypoints and len(parts) > 1
                    else arrivals[part].clone()
                )
            xpos_list = self._compute_xpos_list(path, part, rows)
            results[part] = PlanResult(
                success=success,
                positions=path,
                velocities=velocity,
                accelerations=acceleration,
                dt=dt,
                xpos_list=xpos_list,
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
