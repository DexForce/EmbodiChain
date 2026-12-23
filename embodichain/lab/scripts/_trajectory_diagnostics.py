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

"""Plan, sample, replay and plot motion profiles for joint and Cartesian paths."""

from __future__ import annotations

import argparse
from bisect import bisect_right
import math
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from matplotlib.figure import Figure
    from mpl_toolkits.mplot3d.axes3d import Axes3D


def _pyplot() -> Any:
    """Import matplotlib lazily so importing diagnostics has no env/GUI side effects."""
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/embodichain-matplotlib")
    import matplotlib.pyplot as plt

    return plt


from embodichain.cli.sim import add_sim_args_to_parser
from embodichain.lab.sim import SimulationManager
from embodichain.lab.sim.objects import Robot
from embodichain.lab.sim.motion.planners import (
    PlanResult,
    TrapezoidalPlanOptions,
    BezierPath,
)
from embodichain.lab.sim.motion.planners._cartesian_profiles import (
    plan_cartesian_path,
)
from embodichain.utils.math import euler_xyz_from_quat

DEFAULT_SAMPLES = 200
DEFAULT_CARTESIAN_DISTANCE = 0.10
DEFAULT_CARTESIAN_STEP = 0.01
DEFAULT_REPLAY_SPEED = 1.0
DEFAULT_CARTESIAN_VELOCITY = 0.15
DEFAULT_CARTESIAN_ACCELERATION = 0.30
DEFAULT_CARTESIAN_JERK = 1.0
PROFILE_SPECS = {
    "velocity_trapezoidal": ("trapezoidal", "velocity_trapezoidal"),
    "acceleration_trapezoidal": ("double_s", "acceleration_trapezoidal"),
}


def configure_plot_fonts() -> None:
    """Apply lightweight readable font defaults for this tutorial."""
    _pyplot().rcParams.update(
        {
            "font.sans-serif": ["Noto Sans CJK SC", "DejaVu Sans", "sans-serif"],
            "font.size": 11.0,
            "axes.titlesize": 13.0,
            "legend.fontsize": 9.0,
            "axes.unicode_minus": False,
        }
    )


def positive_float(value: str) -> float:
    """Parse a finite positive command-line float."""
    parsed = float(value)
    if not torch.isfinite(torch.tensor(parsed)) or parsed <= 0.0:
        raise argparse.ArgumentTypeError("value must be finite and greater than zero")
    return parsed


def nonnegative_float(value: str) -> float:
    """Parse a finite non-negative command-line float."""
    parsed = float(value)
    if not torch.isfinite(torch.tensor(parsed)) or parsed < 0.0:
        raise argparse.ArgumentTypeError("value must be finite and non-negative")
    return parsed


def sample_count(value: str) -> int:
    """Parse a trajectory sample count accepted by the planner."""
    parsed = int(value)
    if parsed < 2:
        raise argparse.ArgumentTypeError("sample count must be at least 2")
    return parsed


def parse_args() -> argparse.Namespace:
    """Parse motion diagnostic options."""
    parser = argparse.ArgumentParser(description=__doc__, conflict_handler="resolve")
    add_sim_args_to_parser(parser)
    parser.set_defaults(physics="newton")
    parser.add_argument(
        "--profile",
        choices=(*PROFILE_SPECS, "both"),
        default="acceleration_trapezoidal",
        help=(
            "Diagnostic to run: trapezoidal velocity, jerk-limited "
            "trapezoidal acceleration, or both."
        ),
    )
    parser.add_argument(
        "--samples",
        type=sample_count,
        default=DEFAULT_SAMPLES,
        help="Number of output trajectory samples.",
    )
    parser.add_argument(
        "--path",
        choices=("joint", "cartesian", "both"),
        default="cartesian",
        help="Plan a synchronized multi-joint path, a straight EEF path, or both.",
    )
    parser.add_argument(
        "--cartesian-distance",
        type=positive_float,
        default=DEFAULT_CARTESIAN_DISTANCE,
        help="Length in metres of the diagonal straight EEF demo path.",
    )
    parser.add_argument(
        "--cartesian-path",
        choices=("bezier", "line"),
        default="line",
        help="Cartesian geometric path (default: line).",
    )
    parser.add_argument(
        "--cartesian-step",
        type=positive_float,
        default=DEFAULT_CARTESIAN_STEP,
        help="Cartesian interpolation spacing in metres before IK.",
    )
    parser.add_argument(
        "--cartesian-velocity",
        type=positive_float,
        default=DEFAULT_CARTESIAN_VELOCITY,
        help="Maximum straight-line EEF speed in m/s.",
    )
    parser.add_argument(
        "--cartesian-acceleration",
        type=positive_float,
        default=DEFAULT_CARTESIAN_ACCELERATION,
        help="Maximum straight-line EEF acceleration in m/s².",
    )
    parser.add_argument(
        "--cartesian-jerk",
        type=positive_float,
        default=DEFAULT_CARTESIAN_JERK,
        help="Maximum straight-line EEF jerk in m/s³.",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "torch", "warp"),
        default="auto",
        help="Backend used to compose sampled joint states.",
    )
    parser.add_argument(
        "--blend-tolerance",
        type=nonnegative_float,
        default=0.0,
        help="Quintic blend tolerance for the multi-waypoint joint path.",
    )
    parser.add_argument(
        "--minimum-duration",
        type=positive_float,
        default=None,
        help="Optional minimum duration in seconds for every planned path.",
    )
    parser.add_argument(
        "--replay-speed",
        type=positive_float,
        default=DEFAULT_REPLAY_SPEED,
        help="Trajectory playback speed multiplier in the simulation window.",
    )
    parser.add_argument(
        "--plot-env",
        type=int,
        default=0,
        help="Batch environment index shown in the diagnostic plot.",
    )
    parser.add_argument(
        "--plot-output",
        type=Path,
        default=None,
        help="Optional PNG path. By default the figure is not saved.",
    )
    parser.add_argument(
        "--show-plot",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Display the plot interactively (default: enabled).",
    )
    return parser.parse_args()


def build_demo_waypoints(robot: Robot, control_part: str) -> list[torch.Tensor]:
    """Create a batched path where every arm joint moves synchronously."""
    start = robot.get_qpos(name=control_part).clone()
    dof = start.shape[1]
    if dof == 6:
        # Same non-singular seed used by the TOPPRA motion-generator tutorial.
        safe_seed = start.new_tensor(
            (0.0, torch.pi / 4.0, -torch.pi / 4.0, 0.0, torch.pi / 4.0, 0.0)
        )
        start = safe_seed.unsqueeze(0).expand_as(start).clone()
    joint_index = torch.arange(dof, dtype=start.dtype, device=start.device)
    direction = torch.where(joint_index.remainder(2) == 0, 1.0, -1.0)
    magnitude = torch.linspace(0.12, 0.30, dof, dtype=start.dtype, device=start.device)
    middle = start + direction * magnitude
    goal = start - direction * magnitude.flip(0) * 0.75
    joint_ids = robot.get_joint_ids(name=control_part)
    limits = robot.get_qpos_limits(joint_ids=joint_ids).to(start)
    margin = torch.minimum(
        torch.full_like(limits[..., 0], 0.05),
        (limits[..., 1] - limits[..., 0]).clamp_min(0.0) * 0.1,
    )
    lower = limits[..., 0] + margin
    upper = limits[..., 1] - margin
    start = torch.maximum(torch.minimum(start, upper), lower)
    middle = torch.maximum(torch.minimum(middle, upper), lower)
    goal = torch.maximum(torch.minimum(goal, upper), lower)
    return [start, middle, goal]


def build_cartesian_line_poses(
    robot: Robot,
    control_part: str,
    start_qpos: torch.Tensor,
    distance: float,
) -> list[torch.Tensor]:
    """Create two poses defining a fixed-orientation straight EEF path."""
    if not torch.isfinite(torch.tensor(distance)) or distance <= 0.0:
        raise ValueError("cartesian distance must be finite and greater than zero.")
    start_pose = robot.compute_fk(qpos=start_qpos, name=control_part, to_matrix=True)
    if start_pose is None:
        raise RuntimeError(f"Forward kinematics is unavailable for {control_part!r}.")
    goal_pose = start_pose.clone()
    # Match the known-reachable first Cartesian segment from the TOPPRA demo.
    direction = start_pose.new_tensor((0.0, 0.0, -1.0))
    goal_pose[:, :3, 3] += distance * direction
    return [start_pose, goal_pose]


def plan_cartesian_line(
    robot: Robot,
    control_part: str,
    start_qpos: torch.Tensor,
    **kwargs,
) -> tuple[PlanResult, torch.Tensor, PlanResult]:
    """Apply the production Cartesian path adapter to the demo's straight line."""
    distance = float(kwargs.pop("distance"))
    start_pose, goal_pose = build_cartesian_line_poses(
        robot, control_part, start_qpos, distance
    )
    return plan_cartesian_path(
        robot,
        control_part,
        start_qpos,
        start_pose,
        goal_pose,
        options=_cartesian_options(**kwargs),
    )


def _cartesian_options(
    *,
    profile: str,
    sample_count: int,
    velocity_limit: float,
    acceleration_limit: float,
    jerk_limit: float,
    backend: str,
    minimum_duration: float | None = None,
) -> TrapezoidalPlanOptions:
    """Describe the sample's scalar distance timing."""
    return TrapezoidalPlanOptions(
        profile=profile,
        constraints={
            "velocity": velocity_limit,
            "acceleration": acceleration_limit,
            "jerk": jerk_limit,
        },
        sample_interval=sample_count,
        minimum_duration=minimum_duration,
        backend=backend,
    )


def plan_cartesian_bezier(
    robot: Robot,
    control_part: str,
    start_qpos: torch.Tensor,
    **kwargs,
) -> tuple[PlanResult, torch.Tensor, PlanResult]:
    """Plan a quintic Cartesian Bézier path with Double-S-compatible timing."""
    distance = float(kwargs["distance"])
    start_pose, goal_pose = build_cartesian_line_poses(
        robot, control_part, start_qpos, distance
    )
    midpoint = 0.5 * (start_pose[:, :3, 3] + goal_pose[:, :3, 3])
    midpoint[:, 0] += 0.35 * distance
    start_position = start_pose[:, :3, 3]
    goal_position = goal_pose[:, :3, 3]
    # Quintic Bézier control polygon with smooth endpoint tangents and a
    # lateral middle section; this is the default production-style path.
    control_points = torch.stack(
        (
            start_position,
            torch.lerp(start_position, midpoint, 0.20),
            torch.lerp(start_position, midpoint, 0.65),
            torch.lerp(midpoint, goal_position, 0.35),
            torch.lerp(midpoint, goal_position, 0.80),
            goal_position,
        ),
        dim=1,
    )
    path = BezierPath(control_points)
    kwargs.pop("distance")
    return plan_cartesian_path(
        robot,
        control_part,
        start_qpos,
        start_pose,
        goal_pose,
        options=_cartesian_options(**kwargs),
        path=path,
    )


def replay_plan(
    sim: SimulationManager,
    robot: Robot,
    control_part: str,
    positions: torch.Tensor,
    dt: torch.Tensor,
    *,
    replay_speed: float = DEFAULT_REPLAY_SPEED,
    realtime: bool = True,
) -> None:
    """Interpolate joint targets onto physics ticks using arrival intervals.

    Zero-time samples do not advance physics. The last tick may be shorter
    than ``physics_dt`` so simulated and wall-clock duration match the plan,
    scaled by ``replay_speed``, independently of the output sample count.
    """
    if (
        positions.ndim != 3
        or min(positions.shape[:2]) == 0
        or dt.shape != positions.shape[:2]
    ):
        raise ValueError("positions and dt must have shapes (B, N, DOF) and (B, N).")
    if not bool(torch.isfinite(dt).all().item()) or bool((dt < 0.0).any().item()):
        raise ValueError("dt must contain finite non-negative arrival intervals.")
    if not math.isfinite(replay_speed) or replay_speed <= 0.0:
        raise ValueError("replay_speed must be finite and greater than zero.")
    if positions.shape[0] > 1 and not torch.allclose(dt, dt[:1].expand_as(dt)):
        raise ValueError(
            "replay_plan requires one environment or identical dt rows across environments."
        )
    physics_dt = float(sim.sim_config.physics_dt)
    if not math.isfinite(physics_dt) or physics_dt <= 0.0:
        raise ValueError("physics_dt must be finite and greater than zero.")
    arrivals = dt[0].detach().to(device="cpu", dtype=torch.float64) / replay_speed
    arrival_times = arrivals.cumsum(dim=0).tolist()
    duration = arrival_times[-1]

    def command_at(elapsed: float) -> torch.Tensor:
        upper = bisect_right(arrival_times, elapsed)
        if upper == len(arrival_times):
            return positions[:, -1]
        if upper == 0:
            return positions[:, 0]
        lower = upper - 1
        alpha = (elapsed - arrival_times[lower]) / (
            arrival_times[upper] - arrival_times[lower]
        )
        return torch.lerp(positions[:, lower], positions[:, upper], alpha)

    robot.set_qpos(command_at(0.0), name=control_part)
    wall_start = time.perf_counter()
    elapsed = 0.0
    for tick in range(1, math.ceil(duration / physics_dt) + 1):
        target_elapsed = min(tick * physics_dt, duration)
        robot.set_qpos(command_at(target_elapsed), name=control_part)
        sim.update(physics_dt=target_elapsed - elapsed, step=1)
        elapsed = target_elapsed
        if realtime:
            remaining = wall_start + target_elapsed - time.perf_counter()
            if remaining > 0.0:
                time.sleep(remaining)


def unwrap_angles(angles: torch.Tensor) -> torch.Tensor:
    """Remove artificial ``2π`` jumps from a sequence of Euler angles."""
    if angles.ndim != 2 or angles.shape[-1] != 3:
        raise ValueError("angles must have shape (N, 3).")
    if angles.shape[0] < 2:
        return angles.clone()
    delta = torch.diff(angles, dim=0)
    wrapped_delta = torch.remainder(delta + torch.pi, 2.0 * torch.pi) - torch.pi
    wrapped_delta = torch.where(
        (wrapped_delta == -torch.pi) & (delta > 0.0), torch.pi, wrapped_delta
    )
    correction = wrapped_delta - delta
    correction = torch.where(delta.abs() < torch.pi, 0.0, correction)
    return torch.cat((angles[:1], angles[1:] + correction.cumsum(dim=0)), dim=0)


def maximum_line_deviation(xyz: torch.Tensor) -> torch.Tensor:
    """Return the largest orthogonal deviation from the endpoint line."""
    if xyz.ndim != 2 or xyz.shape[0] < 2 or xyz.shape[1] != 3:
        raise ValueError("xyz must have shape (N, 3) with N >= 2.")
    line = xyz[-1] - xyz[0]
    squared_length = torch.dot(line, line)
    if squared_length <= torch.finfo(xyz.dtype).eps:
        return torch.linalg.vector_norm(xyz - xyz[:1], dim=-1).max()
    progress = ((xyz - xyz[:1]) * line).sum(dim=-1) / squared_length
    closest = xyz[:1] + progress[:, None] * line
    return torch.linalg.vector_norm(xyz - closest, dim=-1).max()


def set_equal_3d_limits(axis: Axes3D, points: torch.Tensor) -> None:
    """Use one physical scale for all axes of a 3D trajectory plot."""
    if points.ndim != 2 or points.shape[0] < 2 or points.shape[1] != 3:
        raise ValueError("points must have shape (N, 3) with N >= 2.")
    lower = points.amin(dim=0)
    upper = points.amax(dim=0)
    center = 0.5 * (lower + upper)
    largest_span = float((upper - lower).max().item())
    radius = max(0.5 * largest_span * 1.1, 1e-4)
    for setter, coordinate in (
        (axis.set_xlim, center[0]),
        (axis.set_ylim, center[1]),
        (axis.set_zlim, center[2]),
    ):
        midpoint = float(coordinate.item())
        setter(midpoint - radius, midpoint + radius)
    axis.set_box_aspect((1.0, 1.0, 1.0))


def plot_trajectory_diagnostics(
    *,
    dt: torch.Tensor,
    eef_poses: torch.Tensor,
    joint_positions: torch.Tensor,
    joint_velocities: torch.Tensor,
    joint_accelerations: torch.Tensor,
    desired_eef_poses: torch.Tensor | None = None,
    env_index: int,
    output_path: Path | None,
    profile_label: str,
    show: bool = False,
) -> Figure:
    """Plot Cartesian pose and joint derivatives for one batch environment."""
    configure_plot_fonts()
    batch_size = joint_positions.shape[0]
    if not 0 <= env_index < batch_size:
        raise ValueError(f"env_index must be in [0, {batch_size}), got {env_index}.")
    expected_prefix = joint_positions.shape[:2]
    if (
        dt.shape != expected_prefix
        or eef_poses.shape != (expected_prefix[1], 7)
        or joint_velocities.shape != joint_positions.shape
        or joint_accelerations.shape != joint_positions.shape
    ):
        raise ValueError("Trajectory diagnostic tensors have incompatible shapes.")

    time = dt[env_index].cumsum(dim=0).detach().cpu()
    pose = eef_poses.detach().cpu()
    roll, pitch, yaw = euler_xyz_from_quat(pose[:, 3:])
    orientation = unwrap_angles(torch.stack((roll, pitch, yaw), dim=-1))
    orientation_deg = torch.rad2deg(orientation)
    position = joint_positions[env_index].detach().cpu()
    velocity = joint_velocities[env_index].detach().cpu()
    acceleration = joint_accelerations[env_index].detach().cpu()

    xyz = pose[:, :3]
    duration = time[-1].item()
    peak_velocity = velocity.abs().max().item()
    peak_acceleration = acceleration.abs().max().item()
    line_deviation_mm = maximum_line_deviation(xyz).item() * 1000.0

    plt = _pyplot()
    figure = plt.figure(figsize=(16, 13), layout="constrained")
    grid = figure.add_gridspec(3, 2)
    path_axis = figure.add_subplot(grid[0, 0], projection="3d")
    axes = [
        figure.add_subplot(grid[0, 1]),
        figure.add_subplot(grid[1, 0]),
        figure.add_subplot(grid[1, 1]),
        figure.add_subplot(grid[2, 0]),
        figure.add_subplot(grid[2, 1]),
    ]
    path_axis.plot(
        xyz[:, 0].numpy(),
        xyz[:, 1].numpy(),
        xyz[:, 2].numpy(),
        color="tab:blue",
        linewidth=2.5,
        label="FK path",
    )
    reference_xyz = (
        desired_eef_poses[:, :3, 3].detach().cpu()
        if desired_eef_poses is not None
        else torch.stack((xyz[0], xyz[-1]))
    )
    path_axis.plot(
        reference_xyz[:, 0].numpy(),
        reference_xyz[:, 1].numpy(),
        reference_xyz[:, 2].numpy(),
        color="black",
        linestyle="--",
        alpha=0.65,
        label="planned Cartesian line",
    )
    path_axis.scatter(*xyz[0].tolist(), color="tab:green", s=70, label="start")
    path_axis.scatter(*xyz[-1].tolist(), color="tab:red", s=70, label="goal")
    set_equal_3d_limits(path_axis, torch.cat((xyz, reference_xyz), dim=0))
    path_axis.set_title("EEF path in Cartesian space")
    path_axis.set_xlabel("x [m]")
    path_axis.set_ylabel("y [m]")
    path_axis.set_zlabel("z [m]")
    path_axis.legend()

    colors = plt.get_cmap("tab10").colors
    for axis, values, labels, title, ylabel in (
        (axes[0], xyz, ("x", "y", "z"), "EEF XYZ", "position [m]"),
        (
            axes[1],
            orientation_deg,
            ("roll", "pitch", "yaw"),
            "EEF orientation (XYZ Euler)",
            "angle [deg]",
        ),
        (
            axes[2],
            position,
            tuple(f"q{i}" for i in range(position.shape[1])),
            "Joint position",
            "angle [rad]",
        ),
        (
            axes[3],
            velocity,
            tuple(f"dq{i}" for i in range(velocity.shape[1])),
            "Joint velocity",
            "velocity [rad/s]",
        ),
        (
            axes[4],
            acceleration,
            tuple(f"ddq{i}" for i in range(acceleration.shape[1])),
            "Joint acceleration",
            "acceleration [rad/s²]",
        ),
    ):
        for curve_index, (curve, label) in enumerate(
            zip(values.T.numpy(), labels, strict=True)
        ):
            axis.plot(
                time.numpy(),
                curve,
                color=colors[curve_index % len(colors)],
                linewidth=1.8,
                label=label,
            )
        axis.set_title(title)
        axis.set_ylabel(ylabel)
        axis.set_xlabel("time [s]")
        axis.grid(True, alpha=0.22)
        axis.legend(ncol=min(3, len(labels)), frameon=False)
    if desired_eef_poses is not None:
        desired_xyz = desired_eef_poses[:, :3, 3].detach().cpu()
        for coordinate, label, color in zip(
            desired_xyz.T,
            ("x desired", "y desired", "z desired"),
            colors[:3],
            strict=True,
        ):
            axes[0].plot(
                time.numpy(),
                coordinate.numpy(),
                color=color,
                linestyle="--",
                linewidth=1.2,
                alpha=0.8,
                label=label,
            )
        axes[0].legend(ncol=3, frameon=False)
    figure.suptitle(
        f"{profile_label.replace('_', ' ').title()} — env {env_index}\n"
        f"duration {duration:.3f} s  |  max |dq| {peak_velocity:.3f} rad/s  |  "
        f"max |ddq| {peak_acceleration:.3f} rad/s²  |  "
        f"line error {line_deviation_mm:.3f} mm",
    )
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output_path, dpi=160, bbox_inches="tight")
        print(f"[INFO] trajectory plot saved to {output_path.resolve()}")
    if show:
        plt.show()
    return figure


def diagnostic_output_path(
    base_path: Path | None, diagnostic_label: str, multiple: bool
) -> Path | None:
    """Return a stable output path for one requested diagnostic profile."""
    if base_path is None or not multiple:
        return base_path
    suffix = base_path.suffix or ".png"
    return base_path.with_name(f"{base_path.stem}_{diagnostic_label}{suffix}")
