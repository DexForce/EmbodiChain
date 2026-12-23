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

"""Run the DexForce H1 ONNX actor offline against a local 50 Hz reference.

This example uses the reference as a perfect observation to exercise the
interface. Use evaluate_online.py with a training snapshot for closed-loop scores.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

__all__: list[str] = []


def _clip(directory: Path, name: str, joints: list[str]) -> np.ndarray:
    library = json.loads((directory / "library.json").read_text(encoding="utf-8"))
    if (
        library["model"] != "DexforceH1"
        or library["fps"] != 50
        or library["joints"] != joints
        or library["sim_order"] != "root_xyz wxyz joint_q world_v local_w joint_qd"
    ):
        raise ValueError("Expected the 50 Hz H1 library produced by retarget_h1.py")
    if name not in library["clips"]:
        raise ValueError(f"Unknown clip {name!r}. Available clips: {library['clips']}")
    index = library["clips"].index(name)
    start, length = library["starts"][index], library["lengths"][index]
    states = np.load(directory / "sim_states.npy", mmap_mode="r", allow_pickle=False)
    if (
        states.shape != (library["frames"], 75)
        or states.dtype != np.float32
        or length < 2
        or not 0 <= start <= len(states) - length
    ):
        raise ValueError("Invalid H1 state array or clip bounds")
    return states[start : start + length]


def main() -> None:
    """Print one offline joint target per joint after a short stateful rollout."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Downloaded H1 policy.onnx")
    parser.add_argument(
        "--library", type=Path, required=True, help="Local LAFAN1H1 directory"
    )
    parser.add_argument("--clip", default="dance1_subject1")
    parser.add_argument("--steps", type=int, default=24)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    try:
        import onnxruntime as ort
    except ImportError:
        parser.error(
            "Install the optional dependency with python -m pip install onnxruntime"
        )

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(
        str(args.model), sess_options=options, providers=["CPUExecutionProvider"]
    )
    meta = session.get_modelmeta().custom_metadata_map
    if meta.get("schema") != "dexforce-h1-external-preview-v1":
        parser.error("Expected the external-preview DexForce H1 policy.onnx")
    joints = meta["joint_names"].split(",")
    reference_joints = meta["reference_joint_names"].split(",")
    if (
        len(joints) != 31
        or len(set(joints)) != 31
        or sorted(joints) != sorted(reference_joints)
    ):
        raise ValueError("Inconsistent H1 joint orders")
    order = [reference_joints.index(joint) for joint in joints]
    clip = _clip(args.library, args.clip, reference_joints)
    if args.steps >= len(clip):
        parser.error(f"--steps must be at most {len(clip) - 1} for this clip")

    # Reset once per clip. Only measured joint channels use the I/O permutation.
    memory = np.zeros((1, 922), dtype=np.float32)
    for frame in range(args.steps):
        state = clip[frame]
        future = np.minimum(frame + np.arange(1, 11), len(clip) - 1)
        inputs = {
            "frame": np.array([frame], dtype=np.int64),
            "root_position": state[None, :3],
            "root_quat_wxyz": state[None, 3:7],
            "gyro_body": state[None, 41:44],
            "joint_pos": state[7:38][order][None],
            "joint_vel": state[44:][order][None],
            "reference": clip[future][None],
            "memory": memory,
        }
        targets, memory = session.run(["joint_target_rad", "memory_out"], inputs)
        if not np.isfinite(targets).all() or not np.isfinite(memory).all():
            raise FloatingPointError(f"Non-finite H1 output at frame {frame}")

    # Targets already include reference feedforward and residual scaling.
    print(f"{args.clip}, {args.steps} offline steps, last PD targets (rad)")
    for joint, angle in zip(joints, targets[0], strict=True):
        print(f"{joint:24s} {angle:+.6f}")


if __name__ == "__main__":
    main()
