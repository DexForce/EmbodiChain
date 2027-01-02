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

"""Trajectory computations on arrays and tensors.

Interpolation retains keyframe boundaries; resampling treats interior points
as optional path samples. Warping applies keyframe offsets to a trajectory."""

from __future__ import annotations

from .toppra import (
    retime_joint_paths,
    retime_joint_paths_at_arrivals,
    retime_synchronized_joint_paths,
)
from .stability import PositionRangeMonitor
from .floating import resample_floating_trajectory
from .limits import limit_joint_increments
from .interpolation import (
    interpolate_minimum_jerk,
    interpolate_with_distance,
    interpolate_with_nums,
)
from .resampling import resample_with_distance
from .refinement import PoseRefinementResult, refine_pose_trajectory
from .splines import (
    BSplineTrajectoryParam,
    BSplineTrajectorySpec,
    DirectTrajectoryParam,
    TrajectoryParamProtocol,
    bspline_knot_shift_matrix,
    cubic_bspline_basis,
    eval_cubic_bspline,
    knot_hold_penalty,
    knot_smoothness_penalty,
    shift_bspline_knots,
    trajectory_velocity_penalty,
)
from .timing import (
    differentiate_positions,
    resample_in_time,
    retime_to_control_grid,
)
from .warping import sort_and_padding_key_frame, warp_trajectory_qpos

__all__ = [
    "retime_joint_paths",
    "retime_joint_paths_at_arrivals",
    "retime_synchronized_joint_paths",
    "PositionRangeMonitor",
    "resample_floating_trajectory",
    "limit_joint_increments",
    "differentiate_positions",
    "resample_in_time",
    "retime_to_control_grid",
    "interpolate_with_distance",
    "interpolate_minimum_jerk",
    "interpolate_with_nums",
    "resample_with_distance",
    "sort_and_padding_key_frame",
    "warp_trajectory_qpos",
    "PoseRefinementResult",
    "refine_pose_trajectory",
    "BSplineTrajectoryParam",
    "BSplineTrajectorySpec",
    "DirectTrajectoryParam",
    "TrajectoryParamProtocol",
    "bspline_knot_shift_matrix",
    "cubic_bspline_basis",
    "eval_cubic_bspline",
    "knot_hold_penalty",
    "knot_smoothness_penalty",
    "shift_bspline_knots",
    "trajectory_velocity_penalty",
]
