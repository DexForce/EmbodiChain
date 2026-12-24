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
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import torch

from embodichain.compute.trajectory.interpolation import interpolate_minimum_jerk
from embodichain.lab.sim.atomic_skills import (
    JointPositionPayload,
    JointPositionTarget,
    RuntimeCommandFrame,
)
from embodichain.lab.sim.motion._rrt_connect import _connect, _edge_clear
from embodichain.lab.sim.motion.motion_generator import (
    MotionGenerator,
    MotionGenCfg,
    MotionGenOptions,
)
from embodichain.lab.sim.motion.planners.utils import PlanResult, PlanState
from embodichain.lab.task_program.runtime.parallel_executor import ParallelSafetyError

from ._avoidance_world import _World, _numpy

if TYPE_CHECKING:
    from embodichain.lab.sim.atomic_skills import AtomicSkillEngine
    from embodichain.lab.sim.objects import Robot
    from embodichain.lab.sim.sim_manager import SimulationManager
    from embodichain.lab.task_program.semantics import SceneRegistry

__all__: list[str] = []


@dataclass(frozen=True, slots=True)
class _AvoidanceFactory:
    """One immutable registration for both search and the merged-frame gate."""

    validator_id: ClassVar[str] = "builtin.simulation.rrt_connect"
    revision: ClassVar[str] = "1"
    supported_transport_ids: ClassVar[frozenset[str]] = frozenset(
        {JointPositionTarget.TRANSPORT_ID}
    )

    seed: int
    max_extensions: int
    step: float
    resolution: float
    clearance_m: float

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
        try:
            yield
        finally:
            self.generator.reservations = None

    def check(self, rows: torch.Tensor, positions: torch.Tensor) -> None:
        """Check actual positions through the complete physical command."""
        poses, actual = self.world.snapshot(rows)
        target = actual.copy()
        target[:, self.world.columns] = _numpy(positions)
        for i, row in enumerate(rows.tolist()):
            self.world.select(row, poses[i])
            self.world.expand(target[i])
            if not np.isfinite(target[i]).all() or not _edge_clear(
                actual[i], target[i], self.world.valid, self.resolution
            ):
                raise ParallelSafetyError(
                    f"Unsafe joint transition in environment {row}"
                )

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


class _AvoidanceGenerator(MotionGenerator):
    """Route only free joint transitions. Keep IK and normalization in the facade."""

    def __init__(
        self,
        cfg: MotionGenCfg,
        *,
        simulation: SimulationManager,
        settings: _AvoidanceFactory,
        env_ids: tuple[int, ...] | None = None,
        robot: Robot | None = None,
    ) -> None:
        super().__init__(cfg, robot=robot, env_ids=env_ids)
        self.settings = settings
        self.world = _World(simulation, self.robot, settings.clearance_m)
        self.reservations: dict[int, np.ndarray] | None = None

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
            or options.is_linear
            or options.preserve_cartesian_samples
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
        valid = success.detach().cpu().numpy().copy()
        paths = []
        changed = False
        for i, row in enumerate(rows):
            world.select(row, poses[i])
            path = [starts[i, 0]]
            if valid[i]:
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
        samples = _numpy(positions)
        delays = []
        for i, row in enumerate(rows):
            wait = 0
            if valid[i]:
                world.select(row, poses[i])
                schedule = self._schedule(row, current[i], cols, samples[i])
                if schedule is None:
                    valid[i] = False
                else:
                    wait, full = schedule
                    if self.reservations is not None:
                        self.reservations[row] = full
            delays.append(wait)
        extra = max(delays, default=0)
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
        if peers is None:
            peers = start[None, :]
        horizon = len(peers) - 1
        for delay in np.unique(np.ceil(np.linspace(0, horizon, 9)).astype(int)):
            ticks = np.arange(max(len(peers), delay + len(samples)))
            merged = peers[ticks.clip(max=horizon)]
            merged[:, cols] = samples[(ticks - delay).clip(0, len(samples) - 1)]
            last = start
            for target in merged:
                self.world.expand(target)
                if not _edge_clear(
                    last, target, self.world.valid, self.settings.resolution
                ):
                    break
                last = target
            else:
                return int(delay), merged
        return None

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

        def clear(a: np.ndarray, b: np.ndarray) -> bool:
            return _edge_clear(
                expand(a), expand(b), world.valid, self.settings.resolution
            )

        if not world.valid(current) or not all(world.valid(expand(q)) for q in targets):
            return None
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
