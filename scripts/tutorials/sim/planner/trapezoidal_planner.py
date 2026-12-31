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

"""Compare velocity- and acceleration-trapezoidal joint trajectories."""

from __future__ import annotations

import argparse
import math
import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/embodichain-matplotlib")

import matplotlib.pyplot as plt
import torch

from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.objects import Robot
from embodichain.lab.sim.motion.motion_generator import (
    MotionGenCfg,
    MotionGenerator,
    MotionGenOptions,
)
from embodichain.lab.sim.motion.planners import (
    PlanResult,
    PlanState,
    TrapezoidalPlannerCfg,
    TrapezoidalPlanOptions,
)
from embodichain.lab.sim.motion.planners._cartesian_profiles import (
    compute_eef_trajectory,
)
from embodichain.extensions.robots import CobotMagicCfg
from embodichain.lab.sim.cfg import RenderCfg, physics_cfg_for_backend
from embodichain.lab.visualization import visualization_cfg_from_args
from embodichain.lab.scripts._trajectory_diagnostics import (
    build_cartesian_line_poses as build_cartesian_line_poses,
    configure_plot_fonts as configure_plot_fonts,
    positive_float as positive_float,
    sample_count as sample_count,
    set_equal_3d_limits as set_equal_3d_limits,
    PROFILE_SPECS,
    build_demo_waypoints,
    diagnostic_output_path,
    maximum_line_deviation,
    parse_args,
    plan_cartesian_bezier,
    plan_cartesian_line,
    plot_trajectory_diagnostics,
    replay_plan,
)


def joint_path(
    robot: Robot,
    arm: str,
    points: list[torch.Tensor],
    profile: str,
    args: argparse.Namespace,
) -> PlanResult:
    """Time the same joint waypoints with either acceleration or jerk limits."""
    generator = MotionGenerator(
        MotionGenCfg(planner_cfg=TrapezoidalPlannerCfg(robot_uid=robot.uid))
    )
    limits = {"velocity": 0.5, "acceleration": 1.0, "jerk": 3.0}
    options = TrapezoidalPlanOptions(
        profile=profile,
        constraints=limits,
        sample_interval=args.samples,
        stop_at_waypoints=False,
        blend_tolerance=args.blend_tolerance,
        minimum_duration=args.minimum_duration,
        backend=args.backend,
    )
    return generator.generate(
        [PlanState.from_qpos(q) for q in points],
        MotionGenOptions(control_part=arm, start_qpos=points[0], plan_opts=options),
    )


def main() -> None:
    """Compare elapsed time and flange deviation for an identical starting pose."""
    args = parse_args()
    with SimulationManager(
        SimulationManagerCfg(
            headless=args.headless,
            sim_device=args.device,
            num_envs=args.num_envs,
            physics_cfg=physics_cfg_for_backend(args.physics),
            visualization=visualization_cfg_from_args(args),
            render_cfg=RenderCfg(renderer=args.renderer),
        )
    ) as sim:
        _simulate(sim, args)


def _simulate(sim: SimulationManager, args: argparse.Namespace) -> None:
    arm = "left_arm"
    paths = ("joint", "cartesian") if args.path == "both" else (args.path,)
    profiles = tuple(PROFILE_SPECS) if args.profile == "both" else (args.profile,)
    figures = []
    try:
        robot = sim.add_robot(CobotMagicCfg.from_dict({"uid": "CobotMagic"}))
        sim.prepare()
        if not args.headless or args.web:
            sim.open_viewer()
        points = build_demo_waypoints(robot, arm)
        for path in paths:
            for name in profiles:
                profile, label = PROFILE_SPECS[name]
                desired = None
                if path == "joint":
                    plan = joint_path(robot, arm, points, profile, args)
                else:
                    curve = (
                        plan_cartesian_bezier
                        if args.cartesian_path == "bezier"
                        else plan_cartesian_line
                    )
                    plan, desired, _ = curve(
                        robot,
                        arm,
                        points[0],
                        profile=profile,
                        distance=args.cartesian_distance,
                        sample_count=max(
                            args.samples,
                            math.ceil(args.cartesian_distance / args.cartesian_step)
                            + 1,
                        ),
                        velocity_limit=args.cartesian_velocity,
                        acceleration_limit=args.cartesian_acceleration,
                        jerk_limit=args.cartesian_jerk,
                        backend=args.backend,
                        minimum_duration=args.minimum_duration,
                    )
                if not plan.is_all_success():
                    raise RuntimeError(f"Could not plan {path} with {profile}")
                poses = compute_eef_trajectory(
                    robot, arm, plan.positions, args.plot_env
                )
                deviation = maximum_line_deviation(poses[:, :3])
                print(
                    f"{path} / {name}: {plan.duration.tolist()} s, {1000 * deviation.item():.3f} mm from the straight line"
                )
                key = f"{path}_{label}"
                figures.append(
                    plot_trajectory_diagnostics(
                        dt=plan.dt,
                        eef_poses=poses,
                        joint_positions=plan.positions,
                        joint_velocities=plan.velocities,
                        joint_accelerations=plan.accelerations,
                        desired_eef_poses=(
                            None if desired is None else desired[args.plot_env]
                        ),
                        env_index=args.plot_env,
                        profile_label=key,
                        output_path=diagnostic_output_path(
                            args.plot_output, key, len(paths) * len(profiles) > 1
                        ),
                    )
                )
                robot.set_qpos(points[0], name=arm, target=False)
                robot.set_qpos(points[0], name=arm)
                sim.update(step=5)
                replay_plan(
                    sim,
                    robot,
                    arm,
                    plan.positions,
                    plan.dt,
                    replay_speed=args.replay_speed,
                    realtime=not args.headless,
                )
        if args.show_plot:
            plt.show()
    finally:
        for figure in figures:
            plt.close(figure)


if __name__ == "__main__":
    main()
