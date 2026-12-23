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

"""Deployment-specific simulation and imagination."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ...motion_tracking import MotionTrackingEnv
    from .packed import PackedBackend
    from .scene import SceneBackend


__all__: list[str] = []


def backend_type(layout: str) -> type[SceneBackend] | type[PackedBackend]:
    """Load only the implementation selected by the physical deployment."""
    if layout == "scene":
        from .scene import SceneBackend

        return SceneBackend
    if layout == "packed":
        from .packed import PackedBackend

        return PackedBackend
    raise ValueError(f"Unknown motion state layout {layout!r}")


def control_identity(env: MotionTrackingEnv) -> dict:
    """Bind checkpoints to actual calibration, independent of external profile paths."""
    task = env.task
    profile = env.profile
    return dict(
        joints=env.names,
        rest=env.rest.tolist(),
        scale=env.scale.tolist(),
        reference_weight=task.reference_weight.tolist(),
        drives=profile.drives,
        links=(profile.root, profile.torso, profile.tracked_links),
        contact=(profile.head, profile.feet, profile.head_geometry),
        step_dt=env.step_dt,
        solver_steps=env.solver_steps,
        observation=dict(
            reference_displacement=task.reference_displacement,
            reference_orientation_history=task.reference_orientation_history,
            xy_feedback=task.xy_feedback,
            future_offsets=task.cfg.future_offsets,
            align_body_velocity_heading=task.cfg.align_body_velocity_heading,
        ),
    )


def verify_deployment(state: dict, current: dict) -> None:
    """Allow independent motions while checking the saved simulation and controls."""
    if "reference_policy" in state:
        if state["physics"] is not None and state["physics"] != current["physics"]:
            raise ValueError("Registered policy and deployment physics differ")
    elif any(
        state["identity"].get(k) != v for k, v in current.items() if k != "motion"
    ):
        raise ValueError("Checkpoint and deployment physics or controls differ")
