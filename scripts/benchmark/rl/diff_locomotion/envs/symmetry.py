# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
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
"""Exact left-right Z2 sagittal mirror permutations for locomotion robots."""

from __future__ import annotations

from collections.abc import Sequence
import re

__all__ = ["build_loco_z2_symmetry"]

_JOINT_SIGN_FLIP_TOKENS: tuple[str, ...] = (
    "hip_roll",
    "hip_yaw",
    "shoulder_roll",
    "shoulder_yaw",
    "ankle_roll",
    "wrist_roll",
    "wrist_yaw",
    "torso",
    "waist_yaw",
    "waist_roll",
    "_hip_joint",  # quadruped abduction (Unitree Go1/Go2/A1)
    "_haa",  # ANYmal hip abduction/adduction
    "_hx",  # Spot hip X (abduction)
)


def _mirror_joint_name(name: str) -> str:
    """Map a left/right joint name to its sagittal mirror counterpart."""
    clean = re.sub(r"^arena_\d+_", "", name)
    swaps = (
        ("left_", "right_"),
        ("right_", "left_"),
        ("_left", "_right"),
        ("_right", "_left"),
        ("FL_", "FR_"),
        ("FR_", "FL_"),
        ("RL_", "RR_"),
        ("RR_", "RL_"),
        ("LF_", "RF_"),
        ("RF_", "LF_"),
        ("LH_", "RH_"),
        ("RH_", "LH_"),
        ("fl_", "fr_"),
        ("fr_", "fl_"),
        ("hl_", "hr_"),
        ("hr_", "hl_"),
    )
    for src, dst in swaps:
        if src in clean:
            return clean.replace(src, dst, 1)
    return clean


def _joint_mirror_sign(name: str) -> float:
    low = re.sub(r"^arena_\d+_", "", name).lower()
    if any(tok in low for tok in _JOINT_SIGN_FLIP_TOKENS):
        return -1.0
    return 1.0


def build_loco_z2_symmetry(
    joint_names: Sequence[str],
    *,
    height_scan_grid: tuple[int, int] | None = None,
) -> tuple[list[int], list[float], list[int], list[float]]:
    """Build exact involutive ``(obs_perm, obs_sign, act_perm, act_sign)`` maps.

    Matches :meth:`IsaacVelocityDiffEnv._compute_obs` layout:
    ``[v_lin_b(3), omega_b(3), proj_grav(3), cmd(3), q_rel(N), qd(N), last_act(N), hscan?(Nx*Ny)]``.

    Args:
        joint_names: Ordered actuated joint names of the robot.
        height_scan_grid: Optional ``(nx, ny)`` height-scan grid for rough terrain.

    Returns:
        Tuple ``(obs_perm, obs_sign, act_perm, act_sign)`` verified to satisfy
        ``perm[perm] == id`` and ``sign * sign[perm] == 1``.
    """
    clean_names = [re.sub(r"^arena_\d+_", "", j) for j in joint_names]
    index_by_name = {name: i for i, name in enumerate(clean_names)}
    n_j = len(clean_names)

    act_perm: list[int] = []
    act_sign: list[float] = []
    for i, name in enumerate(clean_names):
        mir = _mirror_joint_name(name)
        j = index_by_name.get(mir)
        if j is None:
            raise ValueError(
                f"Cannot construct Z2 symmetry: mirror joint {mir!r} for {name!r} not found in {clean_names}."
            )
        act_perm.append(j)
        act_sign.append(_joint_mirror_sign(name))

    # Base 12 dims: v_lin_b (+,-,+), omega_b (-,+,-), proj_grav (+,-,+), cmd (+,-,-)
    obs_perm: list[int] = list(range(12))
    obs_sign: list[float] = [
        1.0,
        -1.0,
        1.0,  # v_lin_b
        -1.0,
        1.0,
        -1.0,  # omega_b
        1.0,
        -1.0,
        1.0,  # proj_grav
        1.0,
        -1.0,
        -1.0,  # vel_cmd (vx, vy, wz)
    ]

    # Joint blocks: q_rel, qd, last_action
    offset = 12
    for _ in range(3):
        obs_perm.extend(offset + j for j in act_perm)
        obs_sign.extend(act_sign)
        offset += n_j

    # Optional rough terrain height scan (nx rows along x, ny cols along y -> flip y)
    if height_scan_grid is not None:
        nx, ny = int(height_scan_grid[0]), int(height_scan_grid[1])
        for ix in range(nx):
            for iy in range(ny):
                mir_iy = ny - 1 - iy
                obs_perm.append(offset + ix * ny + mir_iy)
                obs_sign.append(1.0)

    # Strict involution invariant verification
    for perm, sign, label in (
        (act_perm, act_sign, "action"),
        (obs_perm, obs_sign, "observation"),
    ):
        for i, p in enumerate(perm):
            if perm[p] != i or sign[i] * sign[p] != 1.0:
                raise ValueError(f"Non-involutive {label} Z2 symmetry at index {i}.")

    return obs_perm, obs_sign, act_perm, act_sign
