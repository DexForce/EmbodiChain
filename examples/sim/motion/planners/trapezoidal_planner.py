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
from matplotlib.figure import Figure

from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.motion.motion_generator import (
    MotionGenCfg,
    MotionGenerator,
    MotionGenOptions,
)
from embodichain.lab.sim.motion.planners import (
    PlanState,
    TrapezoidalPlannerCfg,
    TrapezoidalPlanOptions,
)
from embodichain.lab.sim.motion.planners._cartesian_profiles import (
    compute_eef_trajectory,
)
from embodichain.extensions.robots import CobotMagicCfg
from embodichain.lab.sim.cfg import MarkerCfg, physics_cfg_for_backend
from embodichain.lab.visualization import visualization_cfg_from_args
from embodichain.lab.scripts._trajectory_diagnostics import (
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


def main() -> None:
    """Create a robot, plan a trajectory, and replay it."""
    args = parse_args()
    with SimulationManager(
        SimulationManagerCfg(
            headless=args.headless,
            sim_device=args.device,
            num_envs=args.num_envs,
            physics_cfg=physics_cfg_for_backend(args.physics),
            visualization=visualization_cfg_from_args(args),
        )
    ) as sim:
        _simulate(sim, args)


def _simulate(sim: SimulationManager, args: argparse.Namespace) -> None:
    figures: list[Figure] = []
    try:
        robot = sim.add_robot(CobotMagicCfg.from_dict({"uid": "CobotMagic"}))
        if sim.is_use_gpu_physics:
            sim.init_gpu_physics()
        if not args.headless or getattr(args, "web", False):
            sim.open_viewer()

        control_part = "left_arm"
        joint_waypoints = build_demo_waypoints(robot, control_part)
        start_qpos = joint_waypoints[0]
        generator = MotionGenerator(
            MotionGenCfg(
                planner_cfg=TrapezoidalPlannerCfg(robot_uid=robot.uid),
            )
        )
        requested_profiles = (
            tuple(PROFILE_SPECS.items())
            if args.profile == "both"
            else ((args.profile, PROFILE_SPECS[args.profile]),)
        )
        requested_paths = (
            ("joint", "cartesian") if args.path == "both" else (args.path,)
        )
        diagnostic_count = len(requested_profiles) * len(requested_paths)
        for path_name in requested_paths:
            if path_name == "joint":
                target_states = [PlanState.from_qpos(qpos) for qpos in joint_waypoints]
            for profile_name, (
                planner_profile,
                profile_label,
            ) in requested_profiles:
                scalar_plan = None
                if path_name == "cartesian":
                    planner_kwargs = dict(
                        distance=args.cartesian_distance,
                        profile=planner_profile,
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
                    cartesian_planner = (
                        plan_cartesian_bezier
                        if args.cartesian_path == "bezier"
                        else plan_cartesian_line
                    )
                    result, desired_poses, scalar_plan = cartesian_planner(
                        robot, control_part, start_qpos, **planner_kwargs
                    )
                else:
                    desired_poses = None
                    result = generator.generate(
                        target_states,
                        MotionGenOptions(
                            control_part=control_part,
                            start_qpos=start_qpos,
                            plan_opts=TrapezoidalPlanOptions(
                                profile=planner_profile,
                                constraints={
                                    "velocity": 0.5,
                                    "acceleration": 1.0,
                                    "jerk": 3.0,
                                },
                                sample_interval=args.samples,
                                stop_at_waypoints=False,
                                blend_tolerance=args.blend_tolerance,
                                minimum_duration=args.minimum_duration,
                                backend=args.backend,
                            ),
                        ),
                    )
                if (
                    not result.is_all_success()
                    or result.positions is None
                    or result.velocities is None
                    or result.accelerations is None
                    or result.dt is None
                ):
                    raise RuntimeError(
                        f"{path_name}/{profile_name} trajectory planning failed."
                    )
                print(
                    f"[INFO] path={path_name}, profile={profile_name}, "
                    f"shape={tuple(result.positions.shape)}, "
                    f"duration={result.duration.tolist()}"
                )
                eef_poses = compute_eef_trajectory(
                    robot, control_part, result.positions, args.plot_env
                )
                marker_poses = robot.compute_fk(
                    qpos=result.positions[args.plot_env],
                    name=control_part,
                    env_ids=[args.plot_env] * result.positions.shape[1],
                    to_matrix=True,
                )
                if marker_poses is not None:
                    marker_step = max(1, marker_poses.shape[0] // 20)
                    for marker_index in range(0, marker_poses.shape[0], marker_step):
                        sim.draw_marker(
                            cfg=MarkerCfg(
                                name=f"{path_name}_{profile_name}_eef_{marker_index}",
                                marker_type="axis",
                                axis_xpos=marker_poses[marker_index : marker_index + 1],
                                axis_len=0.025,
                                axis_size=0.002,
                                arena_index=args.plot_env,
                            )
                        )
                if path_name == "cartesian":
                    line_error = maximum_line_deviation(eef_poses[:, :3])
                    assert scalar_plan is not None
                    print(
                        "[INFO] cartesian max line deviation="
                        f"{line_error.item() * 1000.0:.3f} mm"
                    )
                    print(
                        "[INFO] cartesian peaks: "
                        f"speed={scalar_plan.velocities.abs().max().item():.3f} m/s, "
                        "acceleration="
                        f"{scalar_plan.accelerations.abs().max().item():.3f} m/s²"
                    )
                diagnostic_label = f"{path_name}_{profile_label}"
                figures.append(
                    plot_trajectory_diagnostics(
                        dt=result.dt,
                        eef_poses=eef_poses,
                        joint_positions=result.positions,
                        joint_velocities=result.velocities,
                        joint_accelerations=result.accelerations,
                        desired_eef_poses=(
                            desired_poses[args.plot_env]
                            if desired_poses is not None
                            else None
                        ),
                        env_index=args.plot_env,
                        output_path=diagnostic_output_path(
                            args.plot_output,
                            diagnostic_label,
                            diagnostic_count > 1,
                        ),
                        profile_label=diagnostic_label,
                    )
                )
                robot.set_qpos(start_qpos, name=control_part, target=False)
                robot.set_qpos(start_qpos, name=control_part)
                sim.update(step=5)
                replay_plan(
                    sim,
                    robot,
                    control_part,
                    result.positions,
                    result.dt,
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
