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

"""ACT labels retain causal supervision and independent lane inference state."""

from __future__ import annotations

from importlib.metadata import version
from types import SimpleNamespace
import copy
import torch
import pytest

from embodichain.extensions.models.policy.act import (
    ACTDaggerEncoder,
    ACTDaggerObjective,
    ACTDaggerPolicy,
    act_expert_segment_batch,
)
from embodichain.learning.sl import SupervisedLearner


def test_step_labels_do_not_acquire_future_targets():
    encoder = ACTDaggerEncoder(4, lambda obs: {"observation.state": obs})
    record = dict(
        obs=torch.ones(2, 2),
        targets=torch.tensor([[[2.0]], [[3.0]]]),
        label_valid=torch.ones(2, 1, dtype=torch.bool),
        target_kind=torch.zeros(2, dtype=torch.long),
    )
    batch = encoder(record)
    assert batch.masks["valid"].tolist() == [[True, False, False, False]] * 2
    assert batch.targets[:, :, 0].tolist() == [[2, 0, 0, 0], [3, 0, 0, 0]]
    record["targets"] = torch.ones(2, 2, 1)
    record["label_valid"] = torch.ones(2, 2, dtype=torch.bool)
    with pytest.raises(ValueError, match="Single-step"):
        encoder(record)


def test_executed_segments_stop_at_handoff_reset_and_label_gap():
    actions = torch.arange(12, dtype=torch.float32).reshape(3, 4, 1)
    valid = torch.tensor([[1, 1, 1, 1], [1, 1, 1, 1], [1, 0, 1, 1]], dtype=torch.bool)
    batch = act_expert_segment_batch(
        {},
        actions,
        valid,
        torch.ones_like(valid),
        torch.tensor([[1, 1, 1, 1], [2, 2, 3, 3], [4, 4, 4, 4]]),
        torch.tensor([[1, 2, 2, 2], [1, 1, 1, 1], [1, 1, 1, 1]]),
    )
    assert batch.masks["valid"].tolist() == [
        [True, False, False, False],
        [True, True, False, False],
        [True, False, False, False],
    ]


class ChunkModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(chunk_size=4, temporal_ensemble_coeff=None)
        self.calls = []

    def predict_action_chunk(self, batch):
        values = batch["x"]
        self.calls.append(values.clone())
        return values[:, None, :] + torch.arange(4)[None, :, None]


def test_lane_reset_discards_only_its_stale_chunk():
    model = ChunkModel()
    policy = ACTDaggerPolicy(
        model, lambda x: {"x": x}, query_period=2, supervision="chunk"
    )
    ids = torch.tensor([0, 1])
    assert policy.act(torch.tensor([[10.0], [20.0]]), ids).flatten().tolist() == [
        10,
        20,
    ]
    policy.reset(torch.tensor([0]))
    assert policy.act(torch.tensor([[30.0], [99.0]]), ids).flatten().tolist() == [
        30,
        21,
    ]
    assert model.calls[-1].flatten().tolist() == [30]


def test_step_inference_never_ensembles_unsupervised_future_outputs():
    model = ChunkModel()
    model.config.temporal_ensemble_coeff = 0.01
    policy = ACTDaggerPolicy(model, lambda x: {"x": x})
    ids = torch.tensor([0])
    policy.act(torch.tensor([[10.0]]), ids)
    assert policy.act(torch.tensor([[50.0]]), ids).item() == 50
    with pytest.raises(ValueError, match="Step supervision"):
        ACTDaggerPolicy(model, lambda x: {"x": x}, query_period=2)


@pytest.mark.skipif(
    version("lerobot") != "0.6.1", reason="Native ACT requires LeRobot 0.6.1"
)
@pytest.mark.parametrize(
    "visual,use_vae", [(False, False), (True, False), (False, True)]
)
def test_native_act_objective_masks_padding_and_updates_real_network(visual, use_vae):
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.configs.types import FeatureType, PolicyFeature

    torch.set_num_threads(2)
    torch.manual_seed(7)
    features = {"observation.state": PolicyFeature(FeatureType.STATE, (2,))}
    observation = {"observation.state": torch.ones(2, 2)}
    if visual:
        features["observation.images.camera"] = PolicyFeature(
            FeatureType.VISUAL, (3, 32, 32)
        )
        observation["observation.images.camera"] = torch.rand(2, 3, 32, 32)
    else:
        features["observation.environment_state"] = PolicyFeature(FeatureType.ENV, (2,))
        observation["observation.environment_state"] = torch.ones(2, 2)
    cfg = ACTConfig(
        device="cpu",
        input_features=features,
        output_features={"action": PolicyFeature(FeatureType.ACTION, (1,))},
        pretrained_backbone_weights=None,
        chunk_size=4,
        n_action_steps=1,
        dim_model=32,
        n_heads=4,
        dim_feedforward=64,
        n_encoder_layers=1,
        n_decoder_layers=1,
        use_vae=use_vae,
        dropout=0,
    )
    model = ACTPolicy(cfg).eval()
    encoder = ACTDaggerEncoder(4, lambda x: x)
    batch = encoder(
        dict(
            obs=observation,
            targets=torch.ones(2, 1, 1),
            label_valid=torch.ones(2, 1, dtype=torch.bool),
            target_kind=torch.zeros(2, dtype=torch.long),
        )
    )
    objective = ACTDaggerObjective()
    baseline = objective.compute_loss(model, batch).loss.detach()
    batch.targets[:, 1:] = float("nan")
    torch.testing.assert_close(
        objective.compute_loss(model, batch).loss.detach(), baseline
    )
    before = copy.deepcopy(model.state_dict())
    learner = SupervisedLearner(
        model, objective, torch.optim.Adam(model.parameters(), lr=0.001)
    )
    result = learner.update(batch)
    assert result["num_updates"] == 1
    assert any(not torch.equal(before[k], v) for k, v in model.state_dict().items())
