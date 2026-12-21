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

"""Small scene, planner and playback helpers for the three skill lessons."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from collections.abc import Callable, Iterator, Sequence

import torch

from embodichain.cli.sim import add_sim_args_to_parser, _demo_device_kwargs
from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.atomic_skills import (
    AtomicSkillEngine,
    CompiledTrajectory,
    PlanningContext,
    SkillInvocation,
    TimedTrajectory,
    prepare_grasp_request,
)
from embodichain.lab.sim.cfg import (
    LightCfg,
    NewtonPhysicsCfg,
    RenderCfg,
    physics_cfg_for_backend,
)
from embodichain.lab.sim.motion.execution import (
    JointTrajectoryPlaybackCfg,
    play_joint_trajectory,
)
from embodichain.lab.sim.motion.motion_generator import MotionGenCfg, MotionGenerator
from embodichain.lab.sim.motion.planners import (
    TrapezoidalPlannerCfg,
    ToppraPlannerCfg,
    CuroboPlannerCfg,
)
from embodichain.lab.sim.objects import Robot
from embodichain.lab.visualization import visualization_cfg_from_args

_PLANNERS = {
    "trapezoidal": TrapezoidalPlannerCfg,
    "toppra": ToppraPlannerCfg,
    "curobo": CuroboPlannerCfg,
}


def lesson_parser(
    description: str, *, robots: tuple[str, ...] = ("ur5", "franka", "ur10")
) -> argparse.ArgumentParser:
    """Select a robot and the physics, grasp and playback settings."""
    parser = argparse.ArgumentParser(description=description)
    add_sim_args_to_parser(parser)
    parser.set_defaults(device="cpu", physics="newton", renderer="hybrid")
    parser.add_argument("--robot", choices=robots, default=robots[0])
    parser.add_argument("--planner", choices=tuple(_PLANNERS), default="trapezoidal")
    parser.add_argument("--n_sample", type=int, default=160)
    parser.add_argument("--force_reannotate", action="store_true")
    parser.add_argument("--auto_play", action="store_true")
    parser.add_argument("--auto_play_video_path")
    parser.add_argument("--real_time", action="store_true")
    return parser


@contextmanager
def skill_scene(args: argparse.Namespace) -> Iterator[SimulationManager]:
    """Build a manipulation scene with small solver steps for stiff contact."""
    physics = physics_cfg_for_backend(args.physics)
    if isinstance(physics, NewtonPhysicsCfg):
        physics.num_substeps = 20
        physics.collision_cfg = None
        physics.solver_cfg = {
            "solver_type": "dexuni",
            "mujoco_options": {
                "solver": "newton",
                "integrator": "implicitfast",
                "iterations": 20,
                "ls_iterations": 100,
                "cone": "elliptic",
                "impratio": 1000.0,
                "enable_multiccd": True,
            },
        }
    sim = SimulationManager(
        SimulationManagerCfg(
            headless=True,
            num_envs=args.num_envs,
            arena_space=3.0,
            **_demo_device_kwargs(args),
            physics_dt=0.01,
            physics_cfg=physics,
            render_cfg=RenderCfg(renderer=args.renderer),
            visualization=visualization_cfg_from_args(args),
        )
    )
    try:
        if sim.has_native_renderer:
            sim.add_light(
                LightCfg(
                    uid="key",
                    light_type="sun",
                    intensity=5.0,
                    direction=(0.0, 0.0, -1.0),
                )
            )
        yield sim
    finally:
        sim.destroy(exit_process=False)
        SimulationManager.flush_cleanup_queue()


def make_motion(robot: Robot, planner: str) -> MotionGenerator:
    """Bind a motion planner to this scene's robot."""
    return MotionGenerator(
        cfg=MotionGenCfg(planner_cfg=_PLANNERS[planner](robot_uid=robot.uid))
    )


def prepare_viewer(sim: SimulationManager, args: argparse.Namespace) -> bool:
    """Show the complete scene before planning."""
    if args.viser or args.web:
        sim.capture_visualization_safely(force=True)
    if args.web or not args.headless:
        sim.open_viewer()
    wait = not (args.headless or args.viser or args.web or args.auto_play)
    if wait:
        sim.wait_for_input("Inspect the scene, then press Enter...")
    return wait


def compile_skills(
    engine: AtomicSkillEngine,
    invocations: tuple[SkillInvocation, ...],
    context: PlanningContext,
) -> CompiledTrajectory:
    """Prepare grasp labels before each skill uses its projected scene state."""

    def requests():
        for invocation in invocations:
            request = engine.resolve(invocation)
            prepare_grasp_request(request, engine.grasp_pose_generators, context)
            yield request

    return engine.compile(requests(), context)


def replay(
    sim: SimulationManager,
    robot: Robot,
    trajectory: TimedTrajectory,
    args: argparse.Namespace,
    *,
    video_prefix: str,
    hold_steps: int,
    look_at: tuple[Sequence[float], Sequence[float], Sequence[float]] | None = None,
    observe: Callable[[int, int], None] | None = None,
) -> None:
    """Play timed commands on the physics clock, pausing after each jaw motion."""
    dt = sim.sim_config.physics_dt
    q = trajectory.positions
    ratios = trajectory.dt / dt
    grid = (
        torch.where(
            torch.isclose(ratios, ratios.round(), rtol=1e-6, atol=1e-8),
            ratios.round(),
            ratios.ceil(),
        )
        * dt
    )
    holds = {}
    if sim.is_newton_backend:
        jaw_ids = [
            j
            for name in robot.control_parts
            if name in ("eef", "left_eef", "right_eef")
            for j in robot.get_joint_ids(name)
        ]
        if jaw_ids:
            moving = q[:, :, jaw_ids].diff(dim=1).abs().amax(dim=(0, 2)) > 1e-6
            ends = moving & ~torch.cat((moving[1:], moving.new_zeros(1)))
            holds = {i + 1: 0.24 for i in ends.nonzero().flatten().tolist()}
    last = q.shape[1] - 1
    holds[last] = holds.get(last, 0.0) + hold_steps * 2 * dt
    if args.auto_play:
        sim.start_window_record(
            save_path=args.auto_play_video_path,
            video_prefix=video_prefix,
            fps=20,
            look_at=look_at or ((-1.25, -1.15, 0.95), (-0.25, -0.02, 0.25), (0, 0, 1)),
        )

    def pace(i: int, count: int) -> None:
        if observe is not None:
            observe(i, count)
        if args.real_time:
            sim.sleep(
                (float(grid[:, i + 1].max()) if i + 1 < count else 0.0)
                + holds.get(i, 0.0)
            )

    try:
        play_joint_trajectory(
            sim,
            robot,
            positions=q,
            dt=grid,
            joint_ids=list(range(q.shape[-1])),
            cfg=JointTrajectoryPlaybackCfg(control_dt=dt, preserve_source_grid=True),
            hold_durations=holds,
            on_step=pace,
        )
    finally:
        if args.auto_play:
            sim.stop_window_record()
            sim.wait_window_record_saves()
