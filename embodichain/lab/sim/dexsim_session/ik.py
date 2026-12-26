# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Read-only control-part IK inside a DexSim Runtime host."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from embodichain.robot_registry import resolve_robot_cfg
from .robot_state import _select_dofs

if TYPE_CHECKING:
    from dexsim.runtime import SessionContext

__all__ = ["run"]


def run(
    context: SessionContext,
    *,
    object_ref: str,
    robot_cfg: str,
    control_part: str,
    end_link: str,
    targets: list[dict[str, Any]],
    variant: str | None = None,
    tcp_offset: list[float] | None = None,
    iterations: int = 200,
    restarts: int = 8,
    position_tolerance: float = 0.002,
    rotation_tolerance_deg: float = 1.0,
) -> dict[str, Any]:
    """Query Arena-frame kinematic reachability in configured joint order.

    Targets use a 4x4 pose or position and XYZ Euler angles in degrees.
    The solver does not move the robot or test paths and collisions.
    """
    from dexsim.kit.mcp.dispatch import run as dispatch

    if context.scene is None:
        raise ValueError("The attached World has no finalized scene")
    cfg = resolve_robot_cfg(robot_cfg, variant=variant)
    if control_part not in (cfg.control_parts or {}):
        raise ValueError(f"Unknown control part {control_part!r} for {robot_cfg!r}")
    handle = context.scene.get_articulation(object_ref)
    names, _, units = _select_dofs(
        handle.joint_dof_layout, cfg.control_parts[control_part]
    )
    params = dict(
        object_ref=object_ref,
        end_link=end_link,
        targets=targets,
        joint_names=names,
        iterations=iterations,
        restarts=restarts,
        position_tolerance=position_tolerance,
        rotation_tolerance_deg=rotation_tolerance_deg,
    )
    if tcp_offset is not None:
        params["tcp_offset"] = tcp_offset
    result = dispatch(context, method="articulation.solve_ik", params=params)
    # DexSim restricts motion to joint_names but returns every active joint.
    columns = {name: i for i, name in enumerate(result["joint_names"])}
    rows = [
        {**row, "qpos": [row["qpos"][columns[name]] for name in names]}
        for row in result["results"]
    ]
    return {
        **result,
        "joint_names": names,
        "units": units,
        "results": rows,
        "control_part": control_part,
        "topology_revision": context.scene.topology_revision,
    }
