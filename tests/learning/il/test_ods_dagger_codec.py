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

from __future__ import annotations

import inspect
import pytest
import torch

from scripts.benchmark.learning.ods_dagger._factory import ModelFactory
from scripts.benchmark.learning.ods_dagger._train import (
    _phase_cfg,
    _stage_weights,
    train,
)


def _sample_normalizer(action_reference: str = "arm_current_q_delta") -> dict:
    norm = {
        "qpos_mean": [0.0] * 9,
        "qpos_std": [0.2] * 7 + [0.02, 0.02],
        "action_mean": [0.0] * 7 + [0.03, 0.03],
        "action_std": [0.2] * 7 + [0.02, 0.02],
        "joint_low": [-2.8] * 7 + [0.0, 0.0],
        "joint_high": [2.8] * 7 + [0.04, 0.04],
        "finger_indices": [7, 8],
    }
    if action_reference != "absolute":
        norm["action_reference"] = action_reference
    if action_reference == "arm_current_q_delta":
        norm["action_delta_std"] = [
            0.01,
            0.03,
            0.01,
            0.02,
            0.01,
            0.03,
            0.04,
            0.02,
            0.02,
        ]
    return norm


def test_arm_current_q_delta_roundtrip_and_symmetric_fingers() -> None:
    factory = ModelFactory("stack", _sample_normalizer("arm_current_q_delta"))
    assert factory.encoder_id == "native-act-arm-delta-H1-v2"

    qpos = torch.tensor([[0.1, -0.2, 0.05, -2.4, 0.0, 2.5, -0.6, 0.035, 0.035]])
    # Arm delta of +1 sigma on each arm joint, fingers closed (0.0)
    delta = torch.tensor([[0.01, 0.03, 0.01, 0.02, 0.01, 0.03, 0.04, 0.0, 0.0]])
    target = qpos.clone()
    target[:, :7] += delta[:, :7]
    target[:, 7:] = 0.0

    residual = target.clone()
    residual[:, :7] -= qpos[:, :7]
    normed = factory.encode_action(residual)
    torch.testing.assert_close(normed[:, :7], torch.ones((1, 7)))
    torch.testing.assert_close(normed[:, 7:], torch.full((1, 2), -1.0))

    decoded = factory.decode_action(normed, qpos=qpos)
    torch.testing.assert_close(decoded, target)

    # Open finger prediction (+1.0 -> 0.04)
    normed_open = normed.clone()
    normed_open[:, 7:] = 1.0
    decoded_open = factory.decode_action(normed_open, qpos=qpos)
    torch.testing.assert_close(decoded_open[:, 7:], torch.full((1, 2), 0.04))


def test_arm_current_q_delta_rejects_mismatched_checkpoint() -> None:
    factory = ModelFactory("stack", _sample_normalizer("arm_current_q_delta"))
    with pytest.raises(ValueError, match="codec/encoder differs"):
        factory._validate_checkpoint({"encoder_id": "native-act-joint-H1-v1"})
    with pytest.raises(ValueError, match="codec/encoder differs"):
        factory._validate_checkpoint({"encoder_id": "native-act-arm-current-q-H1-v1"})
    factory._validate_checkpoint(
        {
            "action_reference": "arm_current_q_delta",
            "encoder_id": "native-act-arm-delta-H1-v2",
        }
    )


def test_train_does_not_shadow_reference_dict_and_parses_protocol_helpers() -> None:
    import ast

    tree = ast.parse(inspect.getsource(train))
    ref_assigns = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "reference" for t in node.targets)
    ]
    assert len(ref_assigns) == 1
    assert "action_reference = protocol.get(" in inspect.getsource(train)
    proto = {
        "total_updates": 24000,
        "warmup_updates": 3000,
        "beta_rampdown_updates": 4000,
        "nominal_interleave_ratio": 0.35,
        "stage_weights": {"stack": {"0": 0.5, "1": 0.375, "2": 0.125}},
    }
    assert _stage_weights(proto, "stack") == {0: 0.5, 1: 0.375, 2: 0.125}
    assert _stage_weights(proto, "push") is None
    assert _phase_cfg(proto, feedback_enabled=True).nominal_interleave_ratio == 0.35
    assert _phase_cfg(proto, feedback_enabled=False).nominal_interleave_ratio == 0.0
