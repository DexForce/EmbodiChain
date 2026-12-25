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

"""Export the RP-hand step-up reference as a clip for the RP1 session controller.

Run from the repository root:
``python -m examples.learning.partymimic.export_clip step_up.npz --actor rp1_sparse5.onnx``
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from embodichain.extensions.models.policy.partymimic import PartyMimicPolicy

from embodichain.extensions.playground.scenarios.partymimic._reference import (
    CONTROL_DT,
    make_reference,
    mirror_sparse_poses,
)

__all__ = ["export_step_up_clip", "main"]

_ROBOT_XML = (
    Path.home()
    / ".cache/embodichain/partymimic/upstream/data/rp1_28dof_mjlab/rp1_28dof.xml"
)


def export_step_up_clip(
    output: Path, actor: Path, robot_xml: Path = _ROBOT_XML
) -> None:
    """Write the mirrored step-up poses with the scene they were generated for.

    Args:
        output: ``.npz`` file to write.
        actor: PartyMimic sparse5 ONNX with its deployment YAML beside it.
        robot_xml: RP1 MJCF used to calibrate the standing kinematics.
    """
    policy = PartyMimicPolicy.from_onnx(actor)
    try:
        reference = make_reference(
            "step-up", robot_xml, policy, video_step=True, rp_hands=True
        )
    finally:
        policy.close()
    poses = reference.poses.copy()
    phase = np.clip((np.arange(len(poses)) * CONTROL_DT - 0.72) / 0.90, 0, 1)
    # The qualified DexUni two-wrist carry requires extra swing clearance.
    poses[:, policy.keypoint_names.index("right_ankle_roll_link"), 2] += (
        0.06 * np.sin(np.pi * phase) ** 2
    )
    np.savez(
        output,
        version=1,
        frame="mirrored",  # poses are already in the policy's reflected frame
        poses=mirror_sparse_poses(poses).astype(np.float32),
        keypoint_names=np.asarray(policy.keypoint_names),
        joint_names=np.asarray(policy.joint_names),
        control_dt=CONTROL_DT,
        initial_joints=reference.initial_joints,
        initial_root=reference.poses[0, 0, :3],
        payload_kg=reference.payload_kg,
        payload_size=np.asarray(reference.payload_size),
        platform_size=np.asarray(reference.platform.size),
    )


def main() -> None:
    """Command-line entry: ``export_clip OUTPUT --actor ONNX [--robot-xml XML]``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--actor", required=True, type=Path)
    parser.add_argument("--robot-xml", type=Path, default=_ROBOT_XML)
    args = parser.parse_args()
    export_step_up_clip(args.output, args.actor, args.robot_xml)


if __name__ == "__main__":
    main()
