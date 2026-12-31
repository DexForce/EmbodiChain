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

"""Check streaming ONNX policies without downloading weights or starting simulation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from embodichain.extensions.models.policy.microduck_actor import MicroDuckActor
from embodichain.extensions.models.policy.partymimic import (
    PartyMimicPolicy,
    PartyMimicState,
)

pytestmark = pytest.mark.no_sim


def _actor(path: Path, recurrent: bool) -> Path:
    """Select the leading observations and add a tick counter for recurrent actors."""
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    op = onnx.helper

    def field(name: str, *shape: int):
        return op.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape)

    inputs = [field("obs", 1, 61)]
    outputs = [field("actions", 1, 14)]
    index = op.make_tensor("index", onnx.TensorProto.INT64, [14], list(range(14)))
    constants = [index]
    nodes = [
        op.make_node(
            "Gather", ["obs", "index"], ["base" if recurrent else "actions"], axis=1
        )
    ]
    if recurrent:
        inputs.extend([field("h_in", 1, 1, 1), field("c_in", 1, 1, 1)])
        outputs.extend([field("h_out", 1, 1, 1), field("c_out", 1, 1, 1)])
        constants.append(op.make_tensor("one", onnx.TensorProto.FLOAT, [], [1.0]))
        nodes.extend(
            [
                op.make_node("Add", ["h_in", "one"], ["h_out"]),
                op.make_node("Add", ["c_in", "h_out"], ["c_out"]),
                op.make_node("Flatten", ["c_out"], ["counter"]),
                op.make_node("Add", ["base", "counter"], ["actions"]),
            ]
        )
    graph = op.make_graph(nodes, "microduck", inputs, outputs, initializer=constants)
    onnx.save(
        op.make_model(graph, opset_imports=[op.make_opsetid("", 18)], ir_version=10),
        path,
    )
    return path


def test_microduck_handoff_preserves_memory_and_reset_clears_it(tmp_path: Path) -> None:
    main = _actor(tmp_path / "main.onnx", True)
    fallback = _actor(tmp_path / "standby.onnx", False)
    obs = np.arange(61, dtype=np.float32)
    actor = MicroDuckActor(main, fallback)
    try:
        first = actor.step(obs)
        np.testing.assert_array_equal(actor.step(obs, use_fallback=True), obs[:14])
        np.testing.assert_array_equal(actor.step(obs), obs[:14] + 3)
        actor.reset()
        np.testing.assert_array_equal(first, obs[:14] + 1)
        np.testing.assert_array_equal(actor.step(obs), first)
    finally:
        actor.close()
    with pytest.raises(RuntimeError, match="closed"):
        actor.step(obs)
    with pytest.raises(ValueError, match="feed-forward"):
        MicroDuckActor(main, main)


def test_partymimic_graph_retains_actions_and_scales_joint_targets(
    tmp_path: Path,
) -> None:
    """A deterministic sparse5 actor adds one to the previous raw action."""
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    op = onnx.helper

    def vector(name: str, width: int):
        return op.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [width])

    graph = op.make_graph(
        [
            op.make_node("Gather", ["proprio", "indices"], ["previous"]),
            op.make_node("Add", ["previous", "one"], ["action"]),
        ],
        "sparse5",
        [vector("proprio", 900), vector("root_quat_hist", 80), vector("ref_kp", 462)],
        [vector("action", 28)],
        initializer=[
            op.make_tensor(
                "indices", onnx.TensorProto.INT64, [28], list(range(872, 900))
            ),
            op.make_tensor("one", onnx.TensorProto.FLOAT, [], [1.0]),
        ],
    )
    path = tmp_path / "actor.onnx"
    onnx.save(
        op.make_model(graph, opset_imports=[op.make_opsetid("", 18)], ir_version=10),
        path,
    )
    joints = [f"joint{i}" for i in range(28)]
    keys = ["pelvis", "head", "left_wrist", "right_wrist", "left_ankle", "right_ankle"]
    deployment = {
        "interface": {
            "name": "sparse5",
            "goal_frames": list(range(1, 11)),
            "keypoints": dict(zip(keys, keys)),
        },
        "motion": {"body_names": keys},
        "policy_joint_names": joints,
        "default_joint_pos": dict.fromkeys(joints, 0.25),
        "action_scale": dict.fromkeys(joints, 0.5),
        "joint_kp": dict.fromkeys(joints, 1.0),
        "joint_kd": dict.fromkeys(joints, 0.1),
    }
    path.with_suffix(".yaml").write_text(yaml.safe_dump(deployment))
    ref = np.zeros((11, 6, 7), dtype=np.float32)
    ref[..., 6] = 1
    state = PartyMimicState(np.zeros(28), np.zeros(28), [0, 0, 0, 1], np.zeros(3))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(
        str(path), options, providers=["CPUExecutionProvider"]
    )
    for actor in (
        PartyMimicPolicy.from_onnx(path),
        PartyMimicPolicy(session, deployment),
    ):
        try:
            actor.reset(state, ref)
            np.testing.assert_array_equal(actor.step(state, ref), np.full(28, 0.75))
            np.testing.assert_array_equal(actor.step(state, ref), np.full(28, 1.25))
            actor.reset(state, ref)
            np.testing.assert_array_equal(actor.step(state, ref), np.full(28, 0.75))
        finally:
            actor.close()
