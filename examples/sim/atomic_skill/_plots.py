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

"""Joint and Cartesian diagnostics for trajectory variants."""

from __future__ import annotations

import pathlib
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from embodichain.lab.sim.objects import RigidObject, Robot
from embodichain.utils import logger

if TYPE_CHECKING:
    from embodichain.lab.sim.motion.expansion import (
        TrajectoryVariantSet,
    )


from ._variants import _variant_arm_columns, _variant_operator_name

VARIANT_PLOT_DPI = 130


def _contact_phase_drift(result) -> float:
    """Return the largest contact-phase deviation of any variant.

    Contact phases are never retimed and never touched by an operator, so this
    should be zero. Reporting it turns the plot's visual claim into a number.

    Args:
        result: Accepted variants sharing one reference.

    Returns:
        The maximum absolute joint deviation, in radians.
    """
    batch = result.candidates
    reference = {phase.phase_id: phase for phase in batch.phases[0]}
    worst = 0.0
    for row in range(1, len(result.variants)):
        for phase in batch.phases[row]:
            source = reference.get(phase.phase_id)
            if source is None or phase.kind == "free":
                continue
            variant_window = batch.positions[row, phase.start_index : phase.stop_index]
            reference_window = batch.positions[
                0, source.start_index : source.stop_index
            ]
            if variant_window.shape != reference_window.shape:
                continue
            worst = max(worst, float((variant_window - reference_window).abs().max()))
    return worst


def _free_phase_deviation(result) -> float:
    """Return the largest free-phase deviation from the reference trajectory."""
    batch = result.candidates
    reference = {phase.phase_id: phase for phase in batch.phases[0]}
    worst = 0.0
    for row in range(1, len(result.variants)):
        for phase in batch.phases[row]:
            source = reference.get(phase.phase_id)
            if source is None or phase.kind != "free":
                continue
            variant_window = batch.positions[row, phase.start_index : phase.stop_index]
            reference_window = batch.positions[
                0, source.start_index : source.stop_index
            ]
            if variant_window.shape != reference_window.shape:
                continue
            worst = max(worst, float((variant_window - reference_window).abs().max()))
    return worst


def save_variant_joint_plot(
    result: TrajectoryVariantSet, robot: Robot, path: str | pathlib.Path
) -> None:
    """Plot every variant's controlled joints against time.

    Curves meet inside the shaded contact windows and separate between them,
    which is the claim variant expansion makes: the planned waypoints stay put
    while the free motion differs.

    Args:
        result: Accepted variants from :func:`expand_tutorial_trajectory_variants`.
        robot: Robot supplying joint names for the subplot titles.
        path: Destination ``.png`` path.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    batch = result.candidates
    joint_names = list(robot.joint_names)
    arm = [i for i, name in enumerate(joint_names) if "gripper" not in name]
    rows = (len(arm) + 2) // 3
    figure, axes = plt.subplots(rows, 3, figsize=(13, 3.1 * rows), sharex=True)
    flat = axes.flatten()
    drift = _contact_phase_drift(result)
    free_deviation = _free_phase_deviation(result)
    styles, groups = _variant_styles(result)
    for position, joint in enumerate(arm):
        axis = flat[position]
        for row in range(len(result.variants)):
            length = int(batch.valid_length[row])
            time = batch.dt[row, :length].cumsum(0).cpu()
            values = batch.positions[row, :length, joint].cpu()
            # Only the first subplot contributes to the shared legend.
            style = dict(styles[row])
            if position:
                style.pop("label", None)
            axis.plot(time, values, **style)
        # Shade every row's own contact window. Retimed rows reach theirs
        # later, so shading only the reference would misplace the bands.
        shaded = range(min(len(result.variants), VARIANT_CROWD_THRESHOLD))
        for row in shaded:
            elapsed = batch.dt[row, : int(batch.valid_length[row])].cumsum(0).cpu()
            for phase in batch.phases[row]:
                if phase.kind == "free":
                    continue
                axis.axvspan(
                    float(elapsed[phase.start_index]),
                    float(elapsed[phase.stop_index - 1]),
                    color="0.85",
                    alpha=0.45,
                    linewidth=0,
                    zorder=1,
                )
        axis.set_title(joint_names[joint], fontsize=10)
        axis.grid(alpha=0.3)
    for spare in range(len(arm), len(flat)):
        flat[spare].axis("off")
    for axis in flat[-3:]:
        axis.set_xlabel("time (s)")
    flat[0].set_ylabel("joint position (rad)")
    if groups is None:
        handles, labels = flat[0].get_legend_handles_labels()
        figure.legend(
            handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9
        )
    else:
        # Two legends, because a crowded plot encodes the geometry operator in
        # the colour and the timing signature in the dash pattern.
        for index, (title, anchor) in enumerate(
            (("path geometry", 0.27), ("timing", 0.73))
        ):
            handles, labels = _variant_legend_handles(
                groups["geometry" if index == 0 else "timing"]
            )
            figure.legend(
                handles,
                labels,
                title=title,
                loc="lower center",
                bbox_to_anchor=(anchor, 0.0),
                ncol=2,
                frameon=False,
                fontsize=9,
                title_fontsize=9,
            )
    figure.suptitle(
        f"Trajectory variants: max free-phase joint deviation {free_deviation:.2f} "
        f"rad; max shaded contact-phase deviation {drift:.2e} rad",
        fontsize=11,
    )
    figure.tight_layout(rect=(0, 0.1, 1, 0.97))
    destination = pathlib.Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=VARIANT_PLOT_DPI)
    plt.close(figure)
    logger.log_info(f"Saved variant joint plot to {destination}.")


def _variant_tool_paths(robot: Robot, result, control_part: str) -> list:
    """Return each variant's tool-centre path in the arena frame."""
    solver = robot.get_solver(control_part)
    columns = list(_variant_arm_columns(robot, control_part))
    batch = result.candidates
    paths = []
    for row in range(len(result.variants)):
        length = int(batch.valid_length[row])
        arm_qpos = batch.positions[row, :length][:, columns].to(robot.device)
        paths.append(solver.get_fk(arm_qpos)[:, :3, 3].detach().cpu())
    return paths


VARIANT_CROWD_THRESHOLD = 12
OPERATOR_COLOURS = {
    "none": "black",
    "joint_residual": "tab:blue",
    "via_points": "tab:orange",
    "nullspace_residual": "tab:green",
}
TIMING_DASHES = (
    (5, 2),
    (1, 1.4),
    (6, 2, 1, 2),
    (3, 1, 1, 1, 1, 1),
    (2, 2),
    (9, 2, 1, 2),
    (1, 3),
)
"""Dash patterns that distinguish timing variants once the legend is grouped."""


def _timing_linestyles(count: int) -> list:
    """Return ``count`` visually distinct line styles.

    Reusing a pattern would make two timing signatures look alike, which is
    what the grouped legend exists to avoid, so patterns past the table are
    stretched copies rather than repeats.

    Args:
        count: Number of distinct timing signatures to distinguish.

    Returns:
        One line style per signature, the first of them a plain line.
    """
    styles: list = ["-"]
    for index in range(max(count - 1, 0)):
        base = TIMING_DASHES[index % len(TIMING_DASHES)]
        stretch = 1.0 + 0.6 * (index // len(TIMING_DASHES))
        styles.append((0, tuple(round(value * stretch, 2) for value in base)))
    return styles[:count]


def _timing_key(variant) -> str:
    """Return a variant's timing signature, used as a legend entry."""
    return f"{variant.timing_profile} x{variant.duration_scale:g}"


def _variant_styles(result) -> tuple[list, dict | None]:
    """Return per-variant plot keywords, grouping the legend when crowded.

    Naming a hundred variants individually produces an unreadable legend, so
    past a threshold the curves carry their provenance in two channels
    instead: colour names the spatial operator and the dash pattern names the
    timing signature. Every accepted variant therefore stays identifiable even
    when two of them share a geometry and differ only in their timing.

    Args:
        result: Accepted variants.

    Returns:
        One keyword mapping per variant, and the legend groups to draw when
        grouping was applied, or ``None`` when every variant is named directly.
    """
    from embodichain.lab.sim.motion.expansion import NOMINAL_OPERATOR

    if len(result.variants) <= VARIANT_CROWD_THRESHOLD:
        styles = [
            {
                "color": "black" if variant.is_nominal else None,
                "linewidth": 2.4 if variant.is_nominal else 1.3,
                "linestyle": "--" if variant.is_nominal else "-",
                "zorder": 3 if variant.is_nominal else 2,
                "label": (
                    "reference"
                    if variant.is_nominal
                    else f"{_variant_operator_name(variant)} {_timing_key(variant)}"
                ),
            }
            for variant in result.variants
        ]
        return styles, None

    timings = sorted({_timing_key(variant) for variant in result.variants})
    dashes = dict(zip(timings, _timing_linestyles(len(timings))))
    operators = sorted({_variant_operator_name(variant) for variant in result.variants})
    styles = []
    for variant in result.variants:
        nominal = variant.is_nominal
        styles.append(
            {
                "color": OPERATOR_COLOURS.get(_variant_operator_name(variant)),
                "linewidth": 2.6 if nominal else 0.9,
                "linestyle": "-" if nominal else dashes[_timing_key(variant)],
                "alpha": 1.0 if nominal else 0.35,
                "zorder": 3 if nominal else 2,
            }
        )
    groups = {
        "geometry": [
            ("reference", {"color": "black", "linewidth": 2.6}),
            *(
                (name, {"color": OPERATOR_COLOURS.get(name), "linewidth": 1.8})
                for name in operators
                if name != NOMINAL_OPERATOR
            ),
        ],
        "timing": [
            (key, {"color": "0.35", "linewidth": 1.4, "linestyle": dashes[key]})
            for key in timings
        ],
    }
    return styles, groups


def _variant_legend_handles(entries: list) -> tuple[list, list]:
    """Build proxy lines for one grouped legend column."""
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], **style) for _, style in entries]
    return handles, [label for label, _ in entries]


def _waypoint_tool_positions(result, paths: list) -> torch.Tensor:
    """Return each variant's tool position at every annotated phase boundary.

    Phase endpoints are the waypoints the operators must leave alone, so
    stacking them across variants turns "the waypoints did not move" into
    something measurable.

    Args:
        result: Accepted variants sharing one phase structure.
        paths: Per-variant tool paths in the arena frame.

    Returns:
        Positions with shape ``(rows, boundaries, 3)``.
    """
    batch = result.candidates
    stacked = []
    for row in range(len(result.variants)):
        indices: list[int] = []
        for phase in batch.phases[row]:
            indices.extend((phase.start_index, phase.stop_index - 1))
        stacked.append(paths[row][indices])
    return torch.stack(stacked)


def _robot_link_points(robot: Robot, control_part: str) -> torch.Tensor:
    """Return the arm's link origins at the robot's current configuration.

    The chain continues past the control part into the tool so the drawing
    reaches the point the paths start from. Fingers branch off it and would
    fold the polyline back on itself, so they are left out.
    """
    part = list(robot.get_link_names(control_part) or [])
    tail = [
        name
        for name in (robot.link_names or [])
        if name not in part and "finger" not in name
    ]
    names = part + tail
    points: list[torch.Tensor] = []
    for name in names:
        try:
            pose = robot.get_link_pose(name, to_matrix=True)
        except Exception:  # A control part may name a frame without a body.
            continue
        points.append(pose[0, :3, 3].detach().cpu())
    return torch.stack(points)


def _draw_ground_box(axis, centre: torch.Tensor, size: Sequence[float]) -> None:
    """Draw a solid box centred on ``centre`` with full extents ``size``."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    half = [0.5 * float(value) for value in size]
    lower = [float(centre[index]) - half[index] for index in range(3)]
    upper = [float(centre[index]) + half[index] for index in range(3)]
    x0, y0, z0 = lower
    x1, y1, z1 = upper
    faces = [
        [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)],
        [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)],
        [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)],
        [(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)],
        [(x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (x0, y0, z1)],
        [(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)],
    ]
    axis.add_collection3d(
        Poly3DCollection(
            faces, facecolor="0.55", edgecolor="0.25", alpha=0.75, linewidths=0.6
        )
    )


def save_tool_path_view(
    robot: Robot,
    result: TrajectoryVariantSet,
    path: str | pathlib.Path,
    *,
    target_object: RigidObject | None = None,
    object_size: Sequence[float] = (0.05, 0.05, 0.05),
    control_part: str = "arm",
) -> None:
    """Draw every variant's tool path beside the arm's starting configuration.

    Stars mark the annotated waypoints, and every variant draws its own, so a
    waypoint an operator had moved would show up as a scattered cluster rather
    than a single star.

    Args:
        robot: Robot whose arm solver supplies forward kinematics. Its current
            configuration is drawn, so call this before replaying anything.
        result: Accepted variants from :func:`expand_tutorial_trajectory_variants`.
        path: Destination ``.png`` path.
        target_object: Optional manipulated object, drawn at its current pose.
        object_size: Full extents of that object, in metres.
        control_part: Control part whose tool path is drawn.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = _variant_tool_paths(robot, result, control_part)
    batch = result.candidates
    lowest = min(float(tool[:, 2].min()) for tool in paths)
    waypoints = _waypoint_tool_positions(result, paths)
    spread = float(
        (waypoints.max(dim=0).values - waypoints.min(dim=0).values).abs().max()
    )
    links = _robot_link_points(robot, control_part)
    centre = (
        None
        if target_object is None
        else target_object.get_local_pose(to_matrix=True)[0, :3, 3].detach().cpu()
    )

    figure = plt.figure(figsize=(9.5, 7.4))
    space = figure.add_subplot(1, 1, 1, projection="3d")

    space.plot(
        links[:, 0],
        links[:, 1],
        links[:, 2],
        color="0.25",
        linewidth=4.0,
        marker="o",
        markersize=6,
        markerfacecolor="0.85",
        solid_capstyle="round",
        label="arm at its starting configuration",
        zorder=1,
    )
    if centre is not None:
        _draw_ground_box(space, centre, object_size)

    styles, groups = _variant_styles(result)
    for row, variant in enumerate(result.variants):
        tool = paths[row]
        space.plot(tool[:, 0], tool[:, 1], tool[:, 2], **styles[row])
        marks = waypoints[row]
        space.plot(
            marks[:, 0],
            marks[:, 1],
            marks[:, 2],
            color="0.15",
            marker="*",
            markersize=14,
            markerfacecolor="gold",
            markeredgecolor="0.15",
            markeredgewidth=0.7,
            linestyle="none",
            zorder=6,
            label="waypoints" if row == 0 else None,
        )

    stacked = torch.cat(paths + [links])
    bounds = torch.stack((stacked.min(dim=0).values, stacked.max(dim=0).values))
    if centre is not None:
        extent = torch.tensor(object_size, dtype=bounds.dtype) * 0.5
        bounds[0] = torch.minimum(bounds[0], centre - extent)
        bounds[1] = torch.maximum(bounds[1], centre + extent)
    margin = 0.06
    space.set_xlim(float(bounds[0, 0]) - margin, float(bounds[1, 0]) + margin)
    space.set_ylim(float(bounds[0, 1]) - margin, float(bounds[1, 1]) + margin)
    space.set_zlim(0.0, float(bounds[1, 2]) + margin)
    # Keep the three axes to scale so the arm and the paths are comparable.
    space.set_box_aspect(
        tuple(
            max(float(bounds[1, index] - bounds[0, index]), 0.15) for index in range(3)
        )
    )
    space.locator_params(nbins=5)
    space.view_init(elev=24, azim=-70)
    space.set_xlabel("x (m)")
    space.set_ylabel("y (m)")
    space.set_zlabel("z (m)")
    handles, labels = space.get_legend_handles_labels()
    if groups is not None:
        for entries in (groups["geometry"], groups["timing"]):
            extra, names = _variant_legend_handles(entries)
            handles.extend(extra)
            labels.extend(names)
    space.legend(handles, labels, loc="upper left", fontsize=8, framealpha=0.85)
    space.set_title(
        "Tool paths of every trajectory variant\n"
        f"stars are the annotated waypoints and spread by {spread:.1e} m; "
        f"the lowest tool centre stays {lowest * 100:.1f} cm above the ground",
        fontsize=10,
    )
    figure.tight_layout()
    destination = pathlib.Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=VARIANT_PLOT_DPI)
    plt.close(figure)
    logger.log_info(f"Saved tool-path view to {destination}.")
