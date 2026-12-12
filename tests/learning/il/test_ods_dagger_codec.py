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


def test_panda_tcp_fk_and_two_view_mosaic_end_to_end():
    from embodichain.extensions.models.policy.act.dagger import ACTDaggerObjective
    from scripts.benchmark.learning.ods_dagger._factory import (
        ModelFactory,
        _TwoViewBackbone,
        _encoder_id,
        panda_tcp_fk,
    )

    torch.manual_seed(7)
    q7 = torch.randn(4, 7) * 0.5
    pose = panda_tcp_fk(q7)
    assert pose.shape == (4, 4, 4)
    assert torch.isfinite(pose).all()
    rot = pose[:, :3, :3]
    eye = torch.eye(3).unsqueeze(0).expand(4, 3, 3)
    assert torch.allclose(rot.mT @ rot, eye, atol=1e-5)
    assert torch.allclose(torch.linalg.det(rot), torch.ones(4), atol=1e-5)

    norm = {
        "qpos_mean": [0.0] * 9,
        "qpos_std": [0.2] * 7 + [0.02, 0.02],
        "action_mean": [0.0] * 9,
        "action_std": [0.2] * 7 + [0.02, 0.02],
        "action_delta_std": [0.02] * 7 + [0.02, 0.02],
        "joint_low": [-2.8] * 7 + [0.0, 0.0],
        "joint_high": [2.8] * 7 + [0.04, 0.04],
        "finger_indices": [7, 8],
        "action_reference": "arm_current_q_delta",
        "tcp_pos_mean": [0.45, 0.0, 0.15],
        "tcp_pos_std": [0.1, 0.1, 0.1],
        "include_tcp_fk": True,
        "two_view_mosaic": True,
    }
    factory = ModelFactory(
        "stack",
        norm,
        device="cpu",
        action_reference="arm_current_q_delta",
        include_tcp_fk=True,
        two_view_mosaic=True,
    )
    assert factory.encoder_id == "native-act-arm-delta-H1-v2+fk+mosaic"
    assert (
        _encoder_id("arm_current_q_delta", include_tcp_fk=True, two_view_mosaic=True)
        == factory.encoder_id
    )

    # Mismatched checkpoint must be rejected.
    with pytest.raises(ValueError, match="Checkpoint codec/encoder differs"):
        factory._validate_checkpoint(
            {
                "action_reference": "arm_current_q_delta",
                "encoder_id": "native-act-arm-delta-H1-v2",
            }
        )

    # Single-camera push task cleanly ignores two_view_mosaic.
    push_norm = dict(norm)
    push_norm["two_view_mosaic"] = False
    push_factory = ModelFactory(
        "push",
        push_norm,
        device="cpu",
        action_reference="arm_current_q_delta",
        include_tcp_fk=True,
        two_view_mosaic=True,
    )
    assert push_factory.two_view_mosaic is False
    assert push_factory.encoder_id == "native-act-arm-delta-H1-v2+fk"

    # Build model + run encoder + stage-weighted objective forward on CPU.
    model = factory.model(pretrained=False)
    assert isinstance(model.model.backbone, _TwoViewBackbone)
    obs = {
        "images": {
            "front": torch.randint(0, 255, (2, 256, 256, 3), dtype=torch.uint8),
            "wrist": torch.randint(0, 255, (2, 256, 256, 3), dtype=torch.uint8),
        },
        "qpos": torch.zeros(2, 9),
        "tick": torch.tensor([[0.0], [10.0]]),
    }
    encoded_obs = factory.encode_observation(obs)
    assert encoded_obs["observation.state"].shape == (2, 9 + 9 + 36 + 1)
    assert encoded_obs["observation.images.front_wrist"].shape == (2, 3, 224, 448)

    record = {
        "obs": obs,
        "targets": torch.zeros(2, 1, 9),
        "label_valid": torch.ones(2, 1, dtype=torch.bool),
        "target_kind": torch.zeros(2, dtype=torch.long),
        "stage_id": torch.tensor([0, 1], dtype=torch.long),
    }
    batch = factory.encoder()(record)
    obj = ACTDaggerObjective(stage_weights={0: 0.5, 1: 0.375, 2: 0.125})
    result = obj.compute_loss(model, batch)
    assert torch.isfinite(result.loss)
