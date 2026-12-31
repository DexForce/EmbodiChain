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

"""Heading increments, weighted autoregression and frozen-model gradients."""

from __future__ import annotations

import math

import pytest
import torch

from embodichain.extensions.models.dynamics.rwm.kinematic import (
    KinematicWorldModel,
    KinematicWorldModelCfg,
    build_transition_model,
    heading_state_increment,
    integrate_heading_state,
)
from embodichain.extensions.models.dynamics.rwm.model import frozen_world_model
from embodichain.extensions.models.dynamics.rwm.robot_state import rotation_exp
from embodichain.extensions.models.dynamics.rwm.supervised import (
    RobotWorldModelObjective,
    replay_supervised_batch,
)
from embodichain.learning.models.normalizer import EmpiricalNormalizer
from embodichain.learning.sl import SupervisedBatch, SupervisedLearner

URDF = """<robot name="one"><link name="base"/><link name="arm"/>
<joint name="joint" type="revolute"><parent link="base"/><child link="arm"/>
<origin xyz="1 0 0"/><axis xyz="0 0 1"/><limit lower="-3" upper="3"/></joint></robot>"""


def model_and_state(**options):
    model = KinematicWorldModel(
        URDF,
        KinematicWorldModelCfg(
            joint_names=("joint",),
            resting_position=(0.0,),
            action_dim=1,
            context_dim=0,
            hidden_dims=(16, 16),
            **options,
        ),
    )
    state = torch.zeros(2, 20)
    state[:, 2] = 1
    state[:, 3:12] = torch.eye(3).flatten()
    return model, state


def test_heading_increment_moves_horizontal_and_transports_body_angular_velocity():
    _, state = model_and_state()
    # A pitched robot still translates along the ground heading axes.
    rotation = rotation_exp(torch.tensor([[0.0, math.pi / 3, 0.0]]))
    state[:, 3:12] = rotation.flatten()
    state[:, 15:18] = torch.tensor([0.0, 0.0, 1.0])
    delta = torch.zeros(2, 14)
    delta[:, 0] = 0.4
    delta[:, 5] = 0.2
    predicted = integrate_heading_state(state, delta)
    torch.testing.assert_close(
        predicted[:, :3], state[:, :3] + torch.tensor([0.4, 0.0, 0.0])
    )
    expected_rotation = rotation @ rotation_exp(delta[:, 3:6])
    expected_angular = (
        expected_rotation @ rotation.transpose(-1, -2) @ state[:, 15:18, None]
    ).squeeze(-1)
    torch.testing.assert_close(predicted[:, 15:18], expected_angular)
    torch.testing.assert_close(
        heading_state_increment(state, predicted), delta, atol=1e-6, rtol=1e-5
    )


def test_variance_epsilon_normalizer_uses_measured_moments_and_clips():
    normalizer = EmpiricalNormalizer(2, epsilon=0.5, variance_epsilon=True, clip=2)
    normalizer.update(torch.tensor([[1.0, 3.0], [3.0, 3.0]]))
    torch.testing.assert_close(normalizer.scale, torch.tensor([[math.sqrt(1.25), 0.5]]))
    torch.testing.assert_close(
        normalizer(torch.tensor([[2.0, 5.0]])), torch.tensor([[0.0, 2.0]])
    )


@pytest.mark.parametrize("compiled", [False, True])
def test_weighted_time_sum_matches_explicit_objective_and_backward_keeps_first_action(
    compiled, monkeypatch
):
    if compiled:
        compile_fn = torch.compile
        monkeypatch.setattr(
            torch,
            "compile",
            lambda fn, **kwargs: compile_fn(fn, backend="aot_eager", fullgraph=True),
        )
    torch.manual_seed(4)
    model, state = model_and_state()
    actions = torch.tensor(
        [[[0.2], [0.3], [0.1]], [[-0.1], [0.1], [0.4]]], requires_grad=True
    )
    target = state[:, None].expand(-1, 3, -1).clone()
    target[..., 18] = 0.1
    batch = SupervisedBatch(
        {"initial_state": state, "actions": actions},
        target,
        {"valid": torch.ones(2, 3, dtype=torch.bool)},
    )
    weights = (1.0,) * 12 + (2.0, 3.0)
    objective = RobotWorldModelObjective(
        None,
        temporal_reduction="sum",
        error_weights=weights,
        compile_mode="default" if compiled else None,
    )
    with torch.device(actions.device):
        result = objective.compute_loss(model, batch)
    current, expected = state, state.new_zeros(())
    for step in range(3):
        current = model(current, actions[:, step])
        error = (
            model.state_error(current, target[:, step]) / model.output_normalizer.scale
        )
        expected = expected + (error.square() * error.new_tensor(weights)).mean()
    torch.testing.assert_close(result.loss, expected)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    learner = SupervisedLearner(model, objective, optimizer, max_grad_norm=1)
    before = [p.detach().clone() for p in model.parameters()]
    learner.update(batch)
    assert any(
        not torch.equal(old, new) for old, new in zip(before, model.parameters())
    )
    optimizer.zero_grad(set_to_none=True)
    with frozen_world_model(model):
        current = state
        for step in range(3):
            current = model(current, actions[:, step])
        gradient = torch.autograd.grad(current[:, 18:].sum(), actions)[0]
        assert torch.isfinite(gradient).all() and gradient[:, 0].abs().sum() > 0
        with pytest.raises(RuntimeError, match="frozen"):
            model.update_normalization(state, actions[:, 0].detach(), state)
    assert all(p.grad is None for p in model.parameters())


def test_complete_window_adapter_rejects_unusable_physical_transitions():
    _, state = model_and_state()
    windows = {
        "state": state[:, None].repeat(1, 2, 1),
        "next_state": state[:, None].repeat(1, 2, 1),
        "action": torch.zeros(2, 2, 1),
        "context": torch.zeros(2, 2, 0),
        "valid": torch.ones(2, 2, dtype=torch.bool),
        "usable": torch.tensor([[True, False], [True, True]]),
    }
    batch = replay_supervised_batch(windows, complete_windows=True)
    assert batch.targets.shape[0] == 1
    windows["usable"][:] = False
    with pytest.raises(ValueError, match="No complete"):
        replay_supervised_batch(windows, complete_windows=True)


def test_checkpoint_rejects_different_kinematic_geometry(tmp_path):
    model, _ = model_and_state()
    path = tmp_path / "world-model.pt"
    torch.save({"learner": {"model": model.state_dict()}}, path)
    state = torch.load(path, weights_only=True)["learner"]["model"]
    restored, _ = model_and_state()
    restored.load_state_dict(state)
    for left, right in zip(model.parameters(), restored.parameters()):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    other = KinematicWorldModel(URDF.replace('xyz="1 0 0"', 'xyz="2 0 0"'), model.cfg)
    with pytest.raises(ValueError, match="contract"):
        other.load_state_dict(state)


@pytest.mark.parametrize("norm", ["layer", "rms"])
def test_structured_drift_and_loss_statistics(norm: str) -> None:
    from embodichain.extensions.models.dynamics.rwm._structured import (
        StructuredCfg,
        StructuredModel,
    )

    original, state = model_and_state()
    model = StructuredModel(
        URDF, StructuredCfg(**original.cfg.to_dict(), hidden_norm=norm)
    )
    state[:, 12] = 1
    state[:, 19] = 2
    action = torch.zeros(2, 1)
    assert model.inputs(state, action).shape[-1] == 16
    torch.testing.assert_close(
        model.inputs(state, action),
        model.inputs(state, action, features=original.features(state)),
    )
    # Four equal substeps with joint rates 3,4,5,6 integrate to 0.09 rad.
    target = state.clone()
    target[:, 0] += 0.02
    target[:, 19] = 6
    target[:, 18] = 0.09
    model.update_normalization(state, action, target)
    torch.testing.assert_close(model.output_normalizer.mean[0, -2], torch.tensor(0.0))
    torch.testing.assert_close(
        model.increment_normalizer.mean[0, -2], torch.tensor(0.09)
    )
    torch.testing.assert_close(model(state, action), target)
    model(state, action).sum().backward()
    assert model.net[-1].weight.grad.abs().sum() > 0


def test_kinematic_velocity_drift_separates_residual_and_full_statistics() -> None:
    model, state = model_and_state(semi_implicit=0.75)
    state[:, 12] = 1
    state[:, 19] = 2
    target = state.clone()
    target[:, 0] = 0.02
    target[:, 18] = 0.1
    target[:, 19] = 6
    action = torch.zeros(2, 1)
    model.update_normalization(state, action, target)
    torch.testing.assert_close(model.output_normalizer.mean[0, -2], torch.tensor(0.0))
    torch.testing.assert_close(
        model.increment_normalizer.mean[0, -2], torch.tensor(0.1)
    )
    torch.testing.assert_close(model(state, action), target, atol=2e-6, rtol=1e-5)


def test_world_body_error_uses_measured_displacement_and_ignores_padding() -> None:
    model, state = model_and_state(body_loss=2.0, body_links=("arm",))
    action = torch.zeros(2, 1)
    target = state.clone()
    target[:, 0] = 0.02
    model.update_normalization(state, action, target)
    # A one-step translation in x changes one of three position coordinates.
    torch.testing.assert_close(model._body_error(state, target), torch.ones(2))
    actions = action[:, None].expand(-1, 2, -1)
    expected = state[:, None].expand(-1, 2, -1).clone()
    objective = RobotWorldModelObjective(error_floor=1.0)
    dense = objective._complete_loss(model, state, actions, None, expected)[0]
    # The unshared masked path evaluates FK from stacked predictions. The
    # complete path reuses each subsequent input's FK except the final state.
    unshared = objective.compute_loss(
        model,
        SupervisedBatch(
            {"initial_state": state, "actions": actions},
            expected,
            {"valid": torch.ones(2, 2, dtype=torch.bool)},
        ),
    ).loss
    torch.testing.assert_close(dense, unshared)
    torch.testing.assert_close(
        torch.autograd.grad(dense, tuple(model.parameters())),
        torch.autograd.grad(unshared, tuple(model.parameters())),
    )
    mask = torch.tensor([[True, True], [True, False]])
    expected[~mask] = torch.nan
    result = objective.compute_loss(
        model,
        SupervisedBatch(
            {"initial_state": state, "actions": actions}, expected, {"valid": mask}
        ),
    )
    # The model predicts roughly one and two displacements respectively.
    torch.testing.assert_close(dense, torch.tensor(5.0), atol=0.002, rtol=0)
    torch.testing.assert_close(result.loss, torch.tensor(4.0), atol=0.002, rtol=0)
    result.loss.backward()
    assert torch.isfinite(model.net[-1].weight.grad).all()


def test_split_window_compilation_matches_weighted_structured_gradients() -> None:
    """Keep the body loss and BPTT connected across both compiled regions."""
    torch.manual_seed(17)
    urdf = URDF.replace(
        "</robot>",
        """<link name="tip"/>
    <joint name="end" type="fixed"><parent link="arm"/><child link="tip"/>
    <origin xyz="1 0 0"/></joint></robot>""",
    )
    model = build_transition_model(
        urdf,
        KinematicWorldModelCfg(
            joint_names=("joint",),
            resting_position=(0.0,),
            action_dim=1,
            context_dim=1,
            hidden_dims=(16,),
            body_links=("tip", "base"),
            body_loss=1.0,
            semi_implicit=0.625,
        ),
        device=torch.device("cpu"),
        kind="structured",
        hidden_norm="layer",
        substeps=4,
    )
    # Exercise gradients through every layer, including the first action.
    torch.nn.init.normal_(model.net[-1].weight, std=0.005)
    state = torch.zeros(2, model.state_dim)
    state[:, 3:12] = torch.eye(3).flatten()
    actions = torch.randn(2, 3, 1, requires_grad=True)
    contexts = torch.randn_like(actions, requires_grad=True)
    target = state[:, None].repeat(1, 3, 1)
    target[:, :, 18] = torch.randn(2, 3) * 0.1
    target[:, :, 0] = 0.02
    model.update_normalization(state, actions[:, 0], target[:, 0], contexts[:, 0])
    weights = torch.linspace(0.5, 1.5, model.increment_dim)
    objective = RobotWorldModelObjective(
        None, temporal_reduction="sum", error_weights=tuple(weights.tolist())
    )
    # Index one step at a time to independently verify packed window gradients.
    frames = []
    current = state
    for index in range(actions.shape[1]):
        current = model(current, actions[:, index], contexts[:, index])
        frames.append(current)
    reference = objective._window_loss(
        model, torch.stack(frames, 1).flatten(0, 1), None, target, weights
    )
    predict = torch.compile(
        objective._predict_window, backend="aot_eager", fullgraph=True, dynamic=False
    )
    score = torch.compile(
        objective._window_loss, backend="aot_eager", fullgraph=True, dynamic=False
    )
    predicted, positions = predict(model, state, actions, contexts)
    actual = score(model, predicted, positions, target, weights)
    torch.testing.assert_close(actual, reference)
    parameters = (actions, contexts, *model.parameters())
    expected = torch.autograd.grad(reference[0], parameters)
    assert expected[0][:, 0].abs().sum() > 0
    assert expected[1][:, 0].abs().sum() > 0
    torch.testing.assert_close(torch.autograd.grad(actual[0], parameters), expected)


def test_body_frame_contact_and_drive_features_when_pelvis_points_down() -> None:
    """A vertical root x axis is singular in yaw but regular in body axes."""
    original, state = model_and_state()
    original.cfg.context_dim = 5
    model = build_transition_model(
        URDF,
        original.cfg,
        device=torch.device("cpu"),
        kind="structured",
        hidden_norm="rms",
        substeps=4,
        body_frame=True,
        drive_features=((0.5, 20.0, 2.0, 10.0),),
    )
    state[:, 3:12] = torch.tensor([0, 0, 1, 0, 1, 0, -1, 0, 0])
    state[:, 14] = -2.0
    state[:, 15] = 1.0
    state[:, 19] = 0.25
    action = torch.tensor([[1.0], [3.0]], requires_grad=True)
    context = torch.zeros(2, 5)
    context[:, 1] = 0.1
    features = model.inputs(state.requires_grad_(), action, context)
    # One link at body (1, 0, 0) touches the floor, with local velocity
    # (0, 1, 0), and an additional (2, 0, 0) of base translation.
    expected = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 2.0, 1.0, 0.0])
    torch.testing.assert_close(features[:, 12:23], expected.expand(2, -1))
    torch.testing.assert_close(features[:, 23], torch.tensor([0.75, 1.0]))
    ds, da = torch.autograd.grad(features[:, 12:24].sum(), (state, action))
    assert torch.isfinite(ds).all()
    torch.testing.assert_close(da[:, 0], torch.tensor([1.0, 0.0]))
    # Preserve body axes for the increment statistics and for integration.
    target = state.detach().clone()
    target[:, 2] -= 0.04
    target[:, 16] += 0.1
    model.update_normalization(state, action, target, context)
    torch.testing.assert_close(
        model.increment_normalizer.mean[0, :3], torch.tensor([0.04, 0.0, 0.0])
    )
    torch.testing.assert_close(model(state, action, context), target)


def test_discounted_pseudo_huber_preserves_unweighted_diagnostics_and_padding() -> None:
    """Check the graph-ready score and the masked objective against hand values."""
    original, state = model_and_state()
    model = build_transition_model(
        URDF,
        original.cfg,
        device=torch.device("cpu"),
        kind="structured",
        hidden_norm="rms",
        substeps=4,
        body_frame=True,
    )
    actions = torch.zeros(2, 2, 1)
    target = state[:, None].repeat(1, 2, 1)
    target[:, :, 0] = torch.tensor([3.0, 4.0])
    objective = RobotWorldModelObjective(
        error_floor=1.0, huber_delta=3.0, loss_decay=0.5, temporal_reduction="sum"
    )
    loss, first, last, _ = objective._complete_loss(model, state, actions, None, target)
    width = model.increment_dim
    early = 9 * (math.sqrt(2) - 1) / width
    late = 6 / width
    expected = (4 * early + 2 * late) / 3
    assert loss.item() == pytest.approx(expected)
    assert first.item() == pytest.approx(9 / width)
    assert last.item() == pytest.approx(16 / width)
    target[1, 1] = torch.nan
    result = objective.compute_loss(
        model,
        SupervisedBatch(
            inputs=dict(initial_state=state, actions=actions),
            targets=target,
            masks=dict(valid=torch.tensor([[True, True], [True, False]])),
        ),
    )
    assert result.loss.item() == pytest.approx((expected + early) / 2)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_body_step_and_contacts_match_recurrent_torch_derivatives(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check strided origins and independent state and correction adjoints."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    pytest.importorskip("warp")
    from embodichain.extensions.models.dynamics.rwm import _structured

    original, _ = model_and_state()
    original.cfg.context_dim = 5
    model = build_transition_model(
        URDF,
        original.cfg,
        device=torch.device(device),
        kind="structured",
        hidden_norm="rms",
        substeps=4,
        body_frame=True,
        drive_features=((0.5, 20.0, 2.0, 10.0),),
    )
    count = 1024 if device == "cuda" else 16
    generator = torch.Generator().manual_seed(49)

    def sample(*shape):
        return torch.randn(count, *shape, generator=generator).to(device)

    state = sample(20)
    state[:, 3:12] = rotation_exp(sample(3)).flatten(-2)
    delta = sample(14) * 0.3
    # Exercise the Taylor branch and regular rotations in the same batch.
    state[::2, 15:18] = 0
    delta[::2, 3:6] = 1e-6
    delta[::2, 9:12] = 0
    origins = sample(2, 2, 1, 3)[:, 1]
    args = (state, delta, sample(1), sample(5), origins)
    for value in args:
        value.requires_grad_()
    weights = (sample(20), sample(model.input_dim), sample(20))

    def evaluate():
        predicted = model._integrate(state, delta)
        inputs = model.inputs(predicted, args[2], args[3], features=origins.unbind(1))
        # A later stage may already have written a gradient into state.
        return predicted, inputs, state.square()

    expected = evaluate()
    if device == "cpu":
        # On CPU exercise the kernels directly. CUDA uses production dispatch.
        monkeypatch.setattr(_structured, "_supports_body_step", lambda x: True)
    with model.first_order_updates():
        actual = evaluate()
    assert "StepBackward" in type(actual[0].grad_fn).__name__
    exact = {"atol": 0, "rtol": 0} if device == "cuda" else {}
    torch.testing.assert_close(actual, expected, **exact)
    for scale in (1.0, 1e-37):

        def derivatives(outputs):
            seeds = tuple(weight * scale for weight in weights)
            return torch.autograd.grad(outputs, args, seeds, retain_graph=True)

        torch.testing.assert_close(derivatives(actual), derivatives(expected), **exact)

    def curvature(outputs):
        grad = torch.autograd.grad(
            outputs, args, weights, create_graph=True, retain_graph=True
        )
        return torch.autograd.grad(sum(g.sum() for g in grad), args, allow_unused=True)

    # The training scope must not affect subsequent higher-order callers,
    # even when the same shape and kernels are available on this device.
    # Use two fresh graphs. The first one above has already been traversed
    # twice with different cotangents, including subnormal inputs.
    assert not model._first_order
    after = evaluate()
    with monkeypatch.context() as reference:
        reference.setattr(_structured, "_supports_body_step", lambda x: False)
        baseline = evaluate()
    torch.testing.assert_close(curvature(after), curvature(baseline), **exact)
