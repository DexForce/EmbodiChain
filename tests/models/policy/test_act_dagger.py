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

from importlib.metadata import PackageNotFoundError, version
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


@pytest.mark.parametrize(
    "inference_device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)],
)
def test_action_decoder_owns_native_controller_device_and_dtype(inference_device):
    if inference_device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA inference device is unavailable")

    class DeviceModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("offset", torch.tensor(0.25, device=inference_device))
            self.config = SimpleNamespace(chunk_size=1, temporal_ensemble_coeff=None)

        def predict_action_chunk(self, batch):
            assert batch["x"].device == self.offset.device
            return batch["x"][:, None, :] + self.offset

    policy = ACTDaggerPolicy(
        DeviceModel(),
        lambda obs: {"x": obs.to(inference_device)},
        action_decoder=lambda chunk: chunk.to(device="cpu", dtype=torch.float64),
    )
    actual = policy.act(torch.tensor([[2.0], [3.0]]), torch.tensor([0, 1]))
    assert actual.device.type == "cpu" and actual.dtype == torch.float64
    torch.testing.assert_close(
        actual, torch.tensor([[2.25], [3.25]], dtype=torch.float64)
    )


def _lerobot_version() -> str | None:
    try:
        return version("lerobot")
    except PackageNotFoundError:
        return None


_REQUIRE_LEROBOT_061 = pytest.mark.skipif(
    _lerobot_version() != "0.7.1", reason="Native ACT requires LeRobot 0.7.1"
)


@_REQUIRE_LEROBOT_061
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


@_REQUIRE_LEROBOT_061
def test_act_dagger_objective_stage_weights_balances_stages_and_renormalizes():
    from embodichain.learning.sl import SupervisedBatch

    class _Cfg:
        chunk_size = 1
        use_vae = False
        kl_weight = 1.0
        image_features = {}

    class _Inner(torch.nn.Module):
        def forward(self, inputs):
            # Predict zeros so abs_err == |target|
            return torch.zeros_like(inputs["action"]), (None, None)

    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = _Cfg()
            self.model = _Inner()

        def forward(self, inputs):
            pred, _ = self.model(inputs)
            valid = ~inputs["action_is_pad"][..., None]
            err = (pred - inputs["action"]).abs() * valid
            loss = err.sum() / (valid.sum() * err.shape[-1]).clamp_min(1)
            return loss, {"l1_loss": float(loss.item())}

    model = _Model()
    # 1 anchor of stage 0 (err=2.0), 3 anchors of stage 2 (err=0.2)
    targets = torch.tensor([[[2.0, 2.0]], [[0.2, 0.2]], [[0.2, 0.2]], [[0.2, 0.2]]])
    valid = torch.ones((4, 1), dtype=torch.bool)
    stages = torch.tensor([0, 2, 2, 2], dtype=torch.long)
    batch = SupervisedBatch(
        inputs={"observation.state": torch.zeros((4, 2))},
        targets=targets,
        masks={"valid": valid},
        metadata={"stage_id": stages},
    )

    uniform = ACTDaggerObjective().compute_loss(model, batch)
    assert abs(float(uniform.loss.item()) - 0.65) < 1e-6

    weighted = ACTDaggerObjective({0: 0.5, 1: 0.375, 2: 0.125}).compute_loss(
        model, batch
    )
    # Stage 1 missing -> renormalize {0: 0.5, 2: 0.125} => (0.5*2.0 + 0.125*0.2) / 0.625 = 1.64
    assert abs(float(weighted.loss.item()) - 1.64) < 1e-6
