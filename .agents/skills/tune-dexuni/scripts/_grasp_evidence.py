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

"""Verify measured grasp identity across repeated trials and held-out poses."""

from __future__ import annotations

import math

__all__: list[str] = []


def _validated_grasp(sample: dict) -> dict:
    """Recover the actual physical label, side and target in the object's frame."""
    import torch
    from embodichain.lab.sim.affordance.sampling import _sample_geometry

    if (
        sample["success"] is not True
        or sample["reused"] is not False
        or not sample["label_keys"]
        or sample["label_ids"] < 0
        or sample["reference_poses"] is None
        or not sample["close_qpos"]
    ):
        raise ValueError("Expected an independently selected physical grasp")
    pose = _sample_geometry(sample)["pose"]
    if not torch.isfinite(pose).all() or not all(
        map(math.isfinite, sample["close_qpos"])
    ):
        raise ValueError("Nonfinite grasp pose or closing target")
    return {
        "label": f"{sample['label_keys']}:{sample['label_ids']}:{sample.get('candidate_sides')}",
        "pose": pose.tolist(),
        "close_qpos": sample["close_qpos"],
    }


def _same_poses(first: list[dict], second: list[dict]) -> bool:
    """Use the Atomic host's pose tolerances, including for closed-loop replanning."""
    import numpy as np

    if not first or len(first) != len(second):
        return False
    a, b = (np.asarray([g["pose"] for g in items]) for items in (first, second))
    return np.allclose(a[:, :3, 3], b[:, :3, 3], atol=1e-4, rtol=0) and np.allclose(
        a[:, :3, :3], b[:, :3, :3], atol=1e-3, rtol=0
    )


def _grasp_scope(grasp: dict) -> tuple:
    return grasp.get("entity_id"), grasp.get("hand", grasp["endpoint"])


def _program_calls(grasps: list[dict]) -> list[tuple]:
    return [(g["skill"], g["endpoint"], _grasp_scope(g)) for g in grasps]


def _check_distinct(
    result: dict, previous: list[dict], *, resampled: bool = False
) -> None:
    """Check used inputs independently of the sampled label file and seed."""
    program = previous[0].get("program_grasps") if resampled else None
    poses = result.get("program_grasps")
    if program and (not poses or _program_calls(poses) != _program_calls(program)):
        raise ValueError("Missing or changed sequence of sampled grasp calls")
    if program and result.get("recorded_picks") != previous[0].get("recorded_picks"):
        raise ValueError("Recorded Pick inputs changed across sampling branches")
    for other in previous:
        if result["fingerprint"] == other["fingerprint"] or (
            result.get("grasp") is not None and result["grasp"] == other.get("grasp")
        ):
            raise ValueError("Repeated holdout inputs or grasp")
        if (
            result.get("affordance")
            and other.get("affordance")
            and _same_poses([result["affordance"]], [other["affordance"]])
        ):
            raise ValueError("Repeated object-relative holdout grasp")
        # Repeated picks can move an old grasp to a different call in the program.
        if poses and any(
            _grasp_scope(new) == _grasp_scope(old)
            and (new["label"] == old["label"] or _same_poses([new], [old]))
            for new in poses
            for old in other.get("program_grasps") or ()
        ):
            raise ValueError("Repeated Task Program grasp label or geometry")


def _check_frozen_grasps(result: dict, reference: dict) -> None:
    """Reject changes in recorded or closed-loop grasp evidence."""
    if any(
        result.get(key) != reference.get(key)
        for key in ("grasp", "affordance", "recording_grasps", "recorded_picks")
    ):
        raise ValueError("Grasp or recorded inputs changed")
    planned, frozen = result.get("program_grasps"), reference.get("program_grasps")
    if planned or frozen:
        if (
            not planned
            or not frozen
            or _program_calls(planned) != _program_calls(frozen)
            or not _same_poses(planned, frozen)
            or any(
                new["label"] != old["label"]
                or new.get("candidate_index") != old.get("candidate_index")
                or new["close_qpos"] != old["close_qpos"]
                for new, old in zip(planned, frozen, strict=True)
            )
        ):
            raise ValueError(
                "Task Program grasp identity, pose or closing command changed"
            )
