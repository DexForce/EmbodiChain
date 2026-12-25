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

"""Opt-in free-space planning and joint command validation for Task Program."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from functools import partial
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import torch

from embodichain.compute.trajectory.interpolation import interpolate_minimum_jerk
from embodichain.lab.sim.atomic_skills import (
    JointPositionPayload,
    PlaceGoal,
    JointPositionTarget,
    RuntimeCommandFrame,
)
from embodichain.lab.sim.atomic_skills.runtime import _CooperativePlanner
from embodichain.lab.sim.motion._rrt_connect import _connect, _edge_clear
from embodichain.lab.sim.motion.motion_generator import (
    MotionGenerator,
    MotionGenCfg,
    MotionGenOptions,
)
from embodichain.lab.sim.motion.planners.utils import PlanResult, PlanState
from embodichain.lab.task_program.runtime.parallel_executor import ParallelSafetyError

from ._avoidance_world import _Payload, _World, _numpy
from ._shared_path import _SharedPath
from ._grip_control import _GripControl

if TYPE_CHECKING:
    from embodichain.lab.sim.atomic_skills.primitives._team_transport import (
        _LoadSharing,
    )
    from embodichain.lab.sim.atomic_skills import (
        AtomicSkillEngine,
        PlanningContext,
        ResolvedSkillRequest,
        SkillPlan,
    )
    from embodichain.lab.sim.objects import Robot
    from embodichain.lab.sim.sim_manager import SimulationManager
    from embodichain.lab.task_program.semantics import SceneRegistry

__all__: list[str] = []


@dataclass(frozen=True, slots=True)
class _AvoidanceFactory:
    """One immutable registration for both search and the merged-frame gate."""

    validator_id: ClassVar[str] = "builtin.simulation.rrt_connect"
    revision: ClassVar[str] = "3"
    supported_transport_ids: ClassVar[frozenset[str]] = frozenset(
        {JointPositionTarget.TRANSPORT_ID}
    )

    seed: int
    max_extensions: int
    step: float
    resolution: float
    clearance_m: float
    prediction_horizon_s: float = 1.0
    lookahead_steps: int = 12
    payloads: tuple[_Payload, ...] = ()

    def create(
        self,
        *,
        simulation: SimulationManager,
        robot: object,
        scene_registry: SceneRegistry,
        engine: AtomicSkillEngine,
    ) -> _CommandGate:
        generator = engine.motion_generator
        if (
            not isinstance(generator, _AvoidanceGenerator)
            or generator.world.sim is not simulation
            or generator.robot is not robot
            or generator.settings is not self
        ):
            raise ValueError(
                "Avoidance requires the registration-owned motion generator"
            )
        return _CommandGate(generator, self.resolution)


class _CommandGate:
    """Check the live scene again when independent plans share a control tick."""

    def __init__(self, generator: _AvoidanceGenerator, resolution: float) -> None:
        self.generator = generator
        self.world = generator.world
        self.resolution = resolution

    @contextmanager
    def planning_group(self) -> Iterator[None]:
        """Reserve earlier lanes only until this synchronous planning pass ends."""
        if self.generator.reservations is not None:
            raise RuntimeError("Nested parallel planning is unsupported")
        self.generator.reservations = {}
        self.world.grouped = True
        self.world.phases.clear()
        try:
            yield
        finally:
            self.generator.reservations = None
            self.world.grouped = False

    def check_hold(self, rows: torch.Tensor, positions: torch.Tensor) -> None:
        """Decode buffered controller targets before checking a physical edge."""
        session = getattr(self.world.robot, "session", None)
        if session is not None:
            positions = session._physical_target(positions, rows)
        self.check(rows, positions)

    def check(self, rows: torch.Tensor, positions: torch.Tensor) -> None:
        """Check actual positions through the complete physical command."""
        self._checked_positions(rows, positions, parked=False)

    def parked_hold(self, rows: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Stop only a retired row whose previous target has become unsafe."""
        session = getattr(self.world.robot, "session", None)
        physical = (
            session._physical_target(positions, rows)
            if session is not None
            else positions
        )
        safe = self._checked_positions(rows, physical, parked=True)
        if safe is physical:
            return positions
        return session.to_encoder(safe, env_ids=rows) if session is not None else safe

    def _checked_positions(
        self, rows: torch.Tensor, positions: torch.Tensor, *, parked: bool
    ) -> torch.Tensor:
        poses, actual = self.world.snapshot(rows)
        target = actual.copy()
        target[:, self.world.columns] = _numpy(positions)
        safe = positions
        for i, row in enumerate(rows.tolist()):
            self.world.select(row, poses[i])
            self.world.expand(target[i])
            if not np.isfinite(target[i]).all() or not self.world.edge(
                actual[i], target[i], self.resolution, 0.0, self.generator.control_dt
            ):
                if not parked:
                    raise ParallelSafetyError(
                        f"Unsafe joint transition in environment {row}"
                    )
                # A rejected world cannot replan. Brake at measured positions
                # instead of driving it along the newly blocked edge.
                if safe is positions:
                    safe = positions.clone()
                safe[i] = positions.new_tensor(actual[i, self.world.columns])
        return safe

    def validate(
        self,
        *,
        branch_frames: Mapping[str, RuntimeCommandFrame],
        merged_frame: RuntimeCommandFrame,
    ) -> None:
        """Validate the combined physical targets, including idle drive targets."""
        rows = merged_frame.env_ids
        if not branch_frames or any(
            not torch.equal(branch.env_ids, rows) for branch in branch_frames.values()
        ):
            raise ParallelSafetyError(
                "Parallel arms must use the same environment rows"
            )
        active = merged_frame.active_mask.nonzero(as_tuple=True)[0]
        if active.numel() == 0:
            return
        rows = rows.index_select(0, active)
        positions = self.world.robot.get_qpos(target=True).index_select(0, rows)
        written = set()
        for cmd in merged_frame.commands:
            if (
                type(cmd.target) is not JointPositionTarget
                or type(cmd.payload) is not JointPositionPayload
            ):
                raise ParallelSafetyError("Avoidance requires joint positions")
            ids = cmd.target.joint_ids
            if (
                written.intersection(ids)
                or min(ids) < 0
                or max(ids) >= positions.shape[1]
            ):
                raise ParallelSafetyError(
                    "Overlapping or unknown joints in parallel command"
                )
            positions[:, ids] = cmd.payload.positions.index_select(0, active).to(
                positions
            )
            written.update(ids)
        self.check(rows, positions)


def _place_masks(
    context: PlanningContext, request: ResolvedSkillRequest, resource: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return movable rows and the subset allowed to change a payload contact."""
    task = context.task
    exclusive = task.exclusive_held_object_mask(resource)
    free = ~task.held_object_mask(resource)
    for pair, state in task.coordinated_held_objects.items():
        if resource in pair:
            exclusive &= ~state.env_mask
            free &= ~state.env_mask
    # An explicit TCP goal also permits an empty hand. It has no object
    # to detach and must not gain any pad contact exemptions.
    eligible = exclusive | free if isinstance(request.goal, PlaceGoal) else exclusive
    return eligible, exclusive


class _AvoidanceGenerator(MotionGenerator, _CooperativePlanner):
    """Plan free-space and shared-load transitions in the same physical scene."""

    _place_rows: frozenset[int] | None = None

    def __init__(
        self,
        cfg: MotionGenCfg,
        *,
        simulation: SimulationManager,
        settings: _AvoidanceFactory,
        control_dt: float,
        env_ids: tuple[int, ...] | None = None,
        robot: Robot | None = None,
    ) -> None:
        super().__init__(cfg, robot=robot, env_ids=env_ids)
        self.settings = settings
        self.control_dt = control_dt
        self.world = _World(
            simulation,
            self.robot,
            settings.clearance_m,
            settings.prediction_horizon_s,
            settings.payloads,
        )
        self.reservations: dict[int, np.ndarray] | None = None
        self._cartesian_contact = False
        self._grips: dict[str | None, _GripControl] = {}

    def _prepare_planning_context(
        self, context: PlanningContext, request: ResolvedSkillRequest
    ) -> None:
        self.world.observe_holds(context.task, context.env_ids)
        self._place_rows = None
        self._cartesian_contact = request.skill_id in {"pick_up", "place"}
        if self._cartesian_contact:
            motion = request.binding.endpoint("primary", "motion")
            resource = motion.task_state_key
            joint_ids = motion.require_target(JointPositionTarget).joint_ids
            rows = context.env_ids
            if request.skill_id == "pick_up":
                if context.planning_mask is not None:
                    rows = rows[context.planning_mask]
                semantics = getattr(request.goal, "semantics", None)
                if semantics is None:
                    raise ParallelSafetyError(
                        "Pickup avoidance requires a named payload"
                    )
                self.world.grasp_phase(
                    resource, semantics.entity_id, "approach", rows, joint_ids
                )
            else:
                eligible, exclusive = _place_masks(context, request, resource)
                if context.planning_mask is not None:
                    eligible = eligible & context.planning_mask
                # Cartesian retreat may use a shallow generator copy scoped to
                # just the successful approaches. Share physical IDs, not a
                # positional mask belonging to the original request batch.
                self._place_rows = frozenset(rows[eligible].tolist())
                self.world.grasp_phase(
                    resource, None, "place", rows[eligible & exclusive], joint_ids
                )

    def _bind_load(
        self, request: ResolvedSkillRequest, phase: str, rows: torch.Tensor
    ) -> tuple[str, list[JointPositionTarget]]:
        entity = request.goal.semantics.entity_id
        arms = []
        bodies = set()
        frames = set()
        for endpoint in request.binding.endpoints:
            if endpoint.endpoint_id != "motion":
                continue
            resource = endpoint.task_state_key
            target = endpoint.require_target(JointPositionTarget)
            arms.append(target)
            self.world.grasp_phase(
                resource, entity, phase, rows, target.joint_ids, shared=True
            )
            spec = self.world.payloads.get((resource, entity))
            if spec is None or self.world._bindings[spec] in frames:
                raise ParallelSafetyError(
                    "Cooperative grasp requires distinct bound frames"
                )
            frames.add(self.world._bindings[spec])
            bodies.add(spec.body)
        if len(bodies) != 1 or len(frames) < 2:
            raise ParallelSafetyError(
                "Cooperative grasp requires carriers of one physical body"
            )
        return bodies.pop(), arms

    def _plan_grip(
        self,
        context: PlanningContext,
        request: ResolvedSkillRequest,
        load: _LoadSharing,
        active: torch.Tensor,
        stroke: torch.Tensor,
    ) -> tuple[torch.Tensor, dict]:
        key = request.invocation_id
        if self._resume_qpos is None:
            self._grips[key] = _GripControl(self.world, context, request, load, stroke)
        return self._grips[key].commands(active)

    def _grip_frame(
        self, plan: SkillPlan, index: int, frame: RuntimeCommandFrame
    ) -> RuntimeCommandFrame:
        grip = self._grips.get(plan.invocation_id)
        if grip is not None and plan.segment_at(index).name in {"lift", "move", "hold"}:
            return grip.adjust(frame)
        return frame

    def _plan_carry(
        self,
        context: PlanningContext,
        request: ResolvedSkillRequest,
        start_q: torch.Tensor,
        initial: torch.Tensor,
        goal: torch.Tensor,
        active: torch.Tensor,
        segments: dict[str, int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Plan the whole load on one clock and keep failed rows stationary."""
        if (
            request.motion_policy.strategy != "ik_interp"
            or request.motion_policy.interpolation_mode != "adaptive"
        ):
            raise ValueError("Cooperative avoidance requires adaptive ik_interp")
        world = self.world
        body, arms = self._bind_load(request, "move", context.env_ids[active])
        ids = [j for target in arms for j in target.joint_ids]
        cols = world.columns[ids]
        if len(set(ids)) != len(ids) or np.intersect1d(cols, world.followers).size:
            raise ValueError("Cooperative motion requires disjoint independent joints")
        caps = torch.cat(
            [
                self._resolve_velocity_limits(
                    control_part=t.control_part,
                    batch_size=len(active),
                    dof=len(t.joint_ids),
                    requested=request.motion_policy.velocity_limit,
                    reference=start_q,
                )
                for t in arms
            ]
        )
        limits = _numpy(caps) * self.control_dt
        poses, current = world.snapshot(context.env_ids)
        starts, goals = _numpy(initial), _numpy(goal)
        commands = _numpy(start_q)
        grip = self._grips.get(request.invocation_id)
        length = segments["lift"] + segments["move"]
        output = np.repeat(commands[:, None, :], length, axis=1)
        success = active.detach().cpu().numpy().copy()
        for i, row in enumerate(context.env_ids.tolist()):
            if not success[i]:
                continue
            q = current[i].copy()
            q[world.columns] = commands[i]
            world.expand(q)
            # Keep the original pickup region on a mid-carry replan. The
            # interruption point is not a permitted new contact location.
            pickup = (
                starts[i, :3, 3]
                if self._resume_qpos is None
                else world.support_endpoints[row, body][0]
            )
            world.support_endpoints[row, body] = np.stack((pickup, goals[i, :3, 3]))
            world.select(row, poses[i], grasp_q=q)
            if self._resume_qpos is not None and not world.grasp_intact(row, body):
                success[i] = False
                continue
            search = _SharedPath(
                world,
                body,
                cols,
                limits,
                self.control_dt,
                self.settings.resolution,
                self.settings.max_extensions,
                request.motion_policy.acceleration_limit,
            )
            path = search.route(
                q,
                starts[i],
                goals[i],
                lift=segments["lift"],
                move=segments["move"],
                height=request.skill_options.lift_height,
                offset=segments["approach"] + segments["close"],
                force_check=(
                    None
                    if grip is None
                    else partial(
                        grip.supports_path,
                        i,
                        start=segments["approach"] + segments["close"],
                    )
                ),
            )
            if path is None:
                success[i] = False
            else:
                output[i] = path[:, world.columns]
        return torch.as_tensor(success, device=active.device), start_q.new_tensor(
            output
        )

    def _trajectory_conflicts(
        self,
        context: PlanningContext,
        plan: SkillPlan,
        index: int,
        active: torch.Tensor,
        request: ResolvedSkillRequest,
    ) -> tuple[torch.Tensor, bool]:
        """Check upcoming commands from the latest measured start."""
        world = self.world
        world.observe_holds(context.task, context.env_ids)
        carrying = None
        monitored = active
        restartable = True
        stop = index + self.settings.lookahead_steps
        if plan.skill_id == "coordinated_pickment":
            phase = next(s for s in plan.segments if s.start <= index < s.stop)
            stop = min(stop, phase.stop)
            restartable = phase.name in {"approach", "lift", "move", "hold"}
            body, _ = self._bind_load(request, phase.name, context.env_ids[active])
            if phase.name in {"lift", "move", "hold"}:
                carrying = body
        elif plan.skill_id in {"pick_up", "place"}:
            phase = next((s for s in plan.segments if s.start <= index < s.stop), None)
            if phase is None:
                raise ParallelSafetyError("Missing grasp phase for payload avoidance")
            # Replaying a close, lift or release would repeat a physical effect.
            restartable = phase.name == "approach"
            stop = min(stop, phase.stop)
            for resource, update in plan.expected_effects.held_object_updates.items():
                name = (
                    "place"
                    if plan.skill_id == "place" and phase.name == "approach"
                    else phase.name
                )
                entity = None if update is None else update.semantics.entity_id
                contact = active
                if plan.skill_id == "place" and update is None:
                    eligible, exclusive = _place_masks(context, request, resource)
                    monitored = monitored & eligible
                    contact = monitored & exclusive
                world.grasp_phase(resource, entity, name, context.env_ids[contact])
        frames = plan.commands.frames[index:stop]
        # A lane owns only its endpoints. Other columns in a full-robot
        # trajectory are snapshots, not commands for independently moving peers.
        routes = tuple(cmd.target.joint_ids for cmd in frames[0].commands)
        if not routes or any(
            tuple(c.target.joint_ids for c in f.commands) != routes for f in frames
        ):
            raise ParallelSafetyError("Avoidance needs stable joint endpoints")
        cols = world.columns[[j for group in routes for j in group]]
        poses, actual = world.snapshot(context.env_ids)
        grip = self._grips.get(plan.invocation_id) if carrying is not None else None
        if grip is not None:
            grip.observe(
                active,
                poses,
                actual,
                index=index,
                at_lift=phase.name == "lift" and index == phase.start,
            )
            frames = (grip.adjust(frames[0]), *frames[1:])
        positions = _numpy(
            torch.stack(
                [
                    torch.cat([c.payload.positions for c in f.commands], dim=-1)
                    for f in frames
                ],
                dim=1,
            )
        )
        conflicts = np.zeros(len(poses), dtype=bool)
        rows = context.env_ids.tolist()
        for i in monitored.nonzero(as_tuple=True)[0].tolist():
            row = rows[i]
            world.select(row, poses[i])
            shared = carrying or world.shared_body(cols)
            if shared is not None and not world.grasp_intact(row, shared):
                conflicts[i] = True
                continue
            full = self._merge(row, actual[i], cols, positions[i], 0)
            if not self._clear(actual[i], full[: len(frames)]):
                conflicts[i] = True
            elif self.reservations is not None:
                self.reservations[row] = full
        threatened = torch.as_tensor(conflicts, device=active.device)
        if monitored is not active:
            # An exclusive grasp may have become shared since planning.
            threatened |= active & ~monitored
        if grip is not None:
            threatened |= grip.lost
        elif (
            plan.skill_id == "coordinated_pickment"
            and phase.name == "retreat"
            and index == phase.stop - 1
        ):
            released = self._grips.get(plan.invocation_id)
            if released is not None:
                threatened |= released.still_touching()
        return threatened, restartable

    def generate(
        self,
        target_states: list[PlanState],
        options: MotionGenOptions | None = None,
        *,
        defer_recovery: bool = False,
    ) -> PlanResult:
        """Reject strategies that could bypass or violate the free-space contract."""
        if (
            options is None
            or options.strategy != "ik_interp"
            or options.interpolation_mode != "adaptive"
            or (
                (options.is_linear or options.preserve_cartesian_samples)
                and not (self._cartesian_contact and options.preserve_cartesian_samples)
            )
            or options.waypoint_modes
        ):
            raise ValueError("rrt_connect requires adaptive ik_interp free-space moves")
        return super().generate(target_states, options, defer_recovery=defer_recovery)

    def _plan_joint_keyframes(
        self, keyframes: torch.Tensor, success: torch.Tensor, options: MotionGenOptions
    ) -> tuple[torch.Tensor, torch.Tensor]:
        world = self.world
        batch, _, width = keyframes.shape
        ids = self.robot.get_joint_ids(options.control_part)
        cols = world.columns[ids]
        if (
            len(ids) != width
            or len(set(ids)) != width
            or np.intersect1d(cols, world.followers).size
        ):
            raise ValueError(
                "Avoidance requires independently driven joints in the selected part"
            )
        rows = (
            self._env_ids
            if self._env_ids is not None
            else tuple(range(world.sim.num_envs))
        )
        if batch != len(rows):
            raise ValueError("Avoidance batch must match the selected arenas")
        poses, current = world.snapshot(torch.tensor(rows, device=keyframes.device))
        # Frozen axes must also be fixed in the search space. Sampling them
        # and discovering a zero cap only during retiming would fail other rows.
        speeds = self._resolve_velocity_limits(
            control_part=options.control_part,
            batch_size=batch,
            dof=width,
            requested=options.velocity_limit,
            reference=keyframes,
        )
        frozen = _numpy(speeds) == 0
        starts = _numpy(keyframes)
        # Place also checks ownership after IK. Exclude ineligible rows before
        # searching so a shared grasp cannot enter a single-carrier route.
        valid = success.detach().cpu().numpy().copy()
        if self._place_rows is not None:
            valid &= np.fromiter(
                (row in self._place_rows for row in rows), dtype=bool, count=batch
            )
        paths = []
        shared = {}
        changed = False
        for i, row in enumerate(rows):
            world.select(row, poses[i])
            path = [starts[i, 0]]
            body = world.shared_body(cols) if valid[i] else None
            if body is not None:
                if len(starts[i]) != 2:
                    raise ParallelSafetyError(
                        "Shared transport requires a single combined joint target"
                    )
                valid[i] = world.grasp_intact(row, body)
                if valid[i]:
                    shared[i] = body
                    path = list(starts[i])
            elif valid[i]:
                path = self._route(row, current[i], cols, starts[i], frozen)
                if path is None:
                    valid[i] = False
                    path = [starts[i, 0]]
                changed |= len(path) > starts.shape[1]
            paths.append(path)
        if changed or starts.shape[1] > 2:
            # A shared arrival grid retains each required keyframe exactly.
            # Only short rows receive a stationary suffix.
            length = max(2, max(map(len, paths)))
            padded = np.stack(
                [np.asarray(path + [path[-1]] * (length - len(path))) for path in paths]
            )
            keyframes = keyframes.new_tensor(padded)
            positions = interpolate_minimum_jerk(
                keyframes,
                minimum_sample_count=max(options.sample_count, length),
                step_dt=options.interpolation_dt,
                velocity_limit=speeds,
                acceleration_limit=(
                    options.acceleration_limit
                    if options.acceleration_limit is not None
                    else 0.5
                ),
            )
        else:
            mask = torch.as_tensor(valid, device=keyframes.device)
            safe = torch.where(mask[:, None, None], keyframes, keyframes[:, :1])
            positions = self._interpolate_ik_keyframes(safe, options)
        # Verify the actual output after timing, casting and any resampling.
        if shared:
            positions = positions.clone()
            limits = _numpy(speeds) * self.control_dt
            for i, body in shared.items():
                world.select(rows[i], poses[i])
                search = _SharedPath(
                    world,
                    body,
                    cols,
                    limits,
                    self.control_dt,
                    self.settings.resolution,
                    self.settings.max_extensions,
                    options.acceleration_limit,
                )
                projected = search.joint_route(
                    current[i], starts[i], positions.shape[1]
                )
                if projected is None:
                    valid[i] = False
                    positions[i] = keyframes[i, 0]
                else:
                    positions[i] = positions.new_tensor(projected)
        samples = _numpy(positions)
        delays = []
        schedules = {}
        for i, row in enumerate(rows):
            wait = 0
            if valid[i]:
                world.select(row, poses[i])
                schedule = self._schedule(row, current[i], cols, samples[i])
                if schedule is None:
                    valid[i] = False
                else:
                    wait, full = schedule
                    schedules[row] = full
            delays.append(wait)
        extra = max(delays, default=0)
        for i, row in enumerate(rows):
            if row not in schedules:
                continue
            full = schedules[row]
            # Another row's wait extends this row's terminal hold. A moving
            # obstacle can reach the held endpoint during the extra ticks.
            stop = len(samples[i]) + extra
            if len(full) < stop:
                world.select(row, poses[i])
                if world.moving and not world.edge(
                    full[-1],
                    full[-1],
                    self.settings.resolution,
                    len(full) * self.control_dt,
                    (stop - len(full)) * self.control_dt,
                ):
                    valid[i] = False
                    continue
            if self.reservations is not None:
                self.reservations[row] = full
        if extra:
            ticks = torch.arange(positions.shape[1] + extra, device=positions.device)
            ticks = (ticks[None, :] - ticks.new_tensor(delays)[:, None]).clamp(
                0, positions.shape[1] - 1
            )
            positions = positions.gather(1, ticks[..., None].expand(-1, -1, width))
        return torch.as_tensor(valid, device=success.device), positions

    def _schedule(
        self, row: int, start: np.ndarray, cols: np.ndarray, samples: np.ndarray
    ) -> tuple[int, np.ndarray] | None:
        """Try synchronous execution first, then up to eight bounded start delays.

        All preceding lanes keep their control grid and hold their final
        posture after completion. Never change a waypoint to solve a timing
        conflict. Actual combined commands are checked again at dispatch.
        """
        peers = None if self.reservations is None else self.reservations.get(row)
        horizon = 0 if peers is None else len(peers) - 1
        if self.world.moving:
            horizon = max(
                horizon, min(512, int(np.ceil(self.world.horizon / self.control_dt)))
            )
        for delay in np.unique(np.ceil(np.linspace(0, horizon, 9)).astype(int)):
            merged = self._merge(row, start, cols, samples, int(delay))
            if self._clear(start, merged):
                return int(delay), merged
        return None

    def _merge(
        self,
        row: int,
        start: np.ndarray,
        cols: np.ndarray,
        samples: np.ndarray,
        delay: int,
    ) -> np.ndarray:
        peers = None if self.reservations is None else self.reservations.get(row)
        if peers is None:
            peers = start[None, :]
        ticks = np.arange(max(len(peers), delay + len(samples)))
        merged = peers[ticks.clip(max=len(peers) - 1)]
        merged[:, cols] = samples[(ticks - delay).clip(0, len(samples) - 1)]
        return merged

    def _clear(self, start: np.ndarray, merged: np.ndarray) -> bool:
        last = start
        for tick, target in enumerate(merged):
            self.world.expand(target)
            if not self.world.edge(
                last,
                target,
                self.settings.resolution,
                tick * self.control_dt,
                self.control_dt,
            ):
                return False
            last = target
        return True

    def _route(
        self,
        row: int,
        current: np.ndarray,
        cols: np.ndarray,
        targets: np.ndarray,
        frozen: np.ndarray,
    ) -> list[np.ndarray] | None:
        """Search in controlled coordinates and check every full-body sample."""
        world = self.world
        if (
            not np.isfinite(targets).all()
            or (targets[:, frozen] != targets[:1, frozen]).any()
        ):
            return None
        bounds = world.bounds[cols]
        bounds[frozen] = targets[0, frozen, None]

        def expand(q: np.ndarray) -> np.ndarray:
            full = current.copy()
            full[cols] = q
            world.expand(full)
            return full

        # A moving body may still cover a required goal at observation
        # time. Search against the forecast endpoint in that case. The
        # entire time-parametrized result must still pass _schedule.
        if not world.valid(current):
            return None
        query = world.valid
        if not all(query(expand(q)) for q in targets):
            if not world.moving:
                return None

            def future(q: np.ndarray) -> bool:
                return world.valid(q, world.horizon)

            query = future
            if not all(query(expand(q)) for q in targets):
                return None

        def clear(a: np.ndarray, b: np.ndarray) -> bool:
            return _edge_clear(expand(a), expand(b), query, self.settings.resolution)

        path = [targets[0]]
        for leg, goal in enumerate(targets[1:]):
            segment = _connect(
                path[-1],
                goal,
                bounds,
                clear,
                rng=np.random.default_rng([self.settings.seed, row, leg]),
                max_extensions=self.settings.max_extensions,
                step=self.settings.step,
            )
            if segment is None:
                return None
            path.extend(segment[1:])
        return path
