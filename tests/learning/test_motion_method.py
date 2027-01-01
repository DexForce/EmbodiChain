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

"""Tracking method assembly, weight imports and learning-rate schedules."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from embodichain.extensions.models.dynamics.rwm import (
    KinematicWorldModelCfg,
    TransitionReplay,
    build_transition_model,
)
from embodichain.extensions.models.policy.motion_tracking import (
    MotionTrackingPolicy,
    MotionTrackingPolicyCfg,
)
from embodichain.extensions.tasks.locomotion.tracking._config import compose
from embodichain.extensions.tasks.locomotion.tracking._training.learning.method import (
    TrackingMethod,
)
from embodichain.extensions.tasks.locomotion.tracking._training.learning.online import (
    build_algorithm,
)


def _bind(model: torch.nn.Module, *, task=None, fixed: bool = False):
    config = compose(
        dict(
            trainer=dict(
                gym_config="embodichain/extensions/tasks/configs/tasks/locomotion/tracking/motion_tracking/env.g1.mujoco_warp.yaml"
            ),
            workflow=dict(
                preset="blinkmimic",
                method=dict(
                    muon=dict(
                        actor_encoder=False, actor_decoder=False, world_model=False
                    ),
                    augmentation=dict(mirror_fraction=0.0),
                    symmetry=dict(tie_world_model=task is not None),
                ),
            ),
        ),
        Path.cwd(),
    )
    flow = config["workflow"]
    if fixed:
        flow.update(learning_mode="fixed_world_model", wm_batches=0)

    policy = MotionTrackingPolicy(
        MotionTrackingPolicyCfg(
            history_dim=2,
            goal_dim=2,
            critic_dim=2,
            action_dim=1,
            latent_dim=2,
            encoder_hidden=(4,),
            decoder_hidden=(4,),
            critic_hidden=(4,),
        )
    )
    algorithm = build_algorithm(config["algorithm"], policy, policy.device)
    learner = SimpleNamespace(
        model=model, optimizer=torch.optim.Adam(model.parameters(), lr=0.01)
    )
    replay = TransitionReplay(
        flow["wm_horizon"], 1, 2, 1, extra_fields={"usable": (None, torch.bool)}
    )
    method = TrackingMethod(flow)
    method.bind(
        SimpleNamespace(
            device=policy.device,
            task=task,
            profile=SimpleNamespace(reflection=lambda: ([0], [-1.0])),
        ),
        algorithm,
        learner,
        replay,
    )
    return method, algorithm


def test_blink_phases_apply_to_all_optimizers_after_resume() -> None:
    """The second Blink phase changes critic epochs and all three rates after resume."""
    method, algorithm = _bind(torch.nn.Linear(1, 1))
    for parameter in algorithm.policy.actor.parameters():
        parameter.grad = torch.ones_like(parameter)
    algorithm.optimizer.step()
    clock = SimpleNamespace(iterations=0, policy_updates=0)
    for clock.policy_updates in (1999, 2000, 2999):
        method.update_rates(clock)
        assert algorithm.cfg.critic_epochs == 5
    saved = deepcopy(algorithm.state_dict())
    restored, resumed = _bind(torch.nn.Linear(1, 1))
    resumed.load_state_dict(saved)
    torch.testing.assert_close(
        resumed.optimizer.state_dict()["state"],
        saved["optimizer"]["state"],
        atol=0,
        rtol=0,
    )
    for clock.policy_updates in (3000, 6500):
        restored.update_rates(clock)
        assert resumed.cfg.critic_epochs == 1
    assert [g["lr"] for g in resumed.optimizer.param_groups] == pytest.approx(
        [0.00064 * 0.3]
    )
    assert resumed.critic_optimizer.param_groups[0]["lr"] == pytest.approx(0.0004 * 0.3)
    assert restored.optimizers["world_model"].param_groups[0]["lr"] == pytest.approx(
        0.01 * 0.3
    )


def test_tied_world_import_projects_online_and_verifies_fixed_weights() -> None:
    """Only initial online weights may be changed, even with zero fitting steps."""
    urdf = """<robot name="one"><link name="base"/><link name="arm"/>
    <joint name="joint" type="revolute"><parent link="base"/><child link="arm"/>
    <axis xyz="0 0 1"/><limit lower="-3" upper="3"/></joint></robot>"""
    task = SimpleNamespace()

    def world():
        return build_transition_model(
            urdf,
            KinematicWorldModelCfg(
                joint_names=("joint",),
                resting_position=(0.0,),
                action_dim=1,
                context_dim=0,
                hidden_dims=(8,),
            ),
            device=torch.device("cpu"),
            kind="structured",
            hidden_norm="layer",
            substeps=2,
        )

    online, frozen = world(), world()
    train, _ = _bind(online, task=task)
    fixed, _ = _bind(frozen, task=task, fixed=True)
    weights = deepcopy(online.state_dict())
    # Lateral displacement changes sign, including the residual and loss scales.
    weights["net.3.bias"][1] = 1
    with pytest.raises(ValueError, match="tie_world_model"):
        fixed.import_world_model(frozen, weights)
    weights["net.3.bias"][1] = 0
    weights["increment_normalizer.mean"][0, 1] = 2
    with pytest.raises(ValueError, match="tie_world_model"):
        frozen.load_state_dict(weights)

    weights["net.3.bias"][1] = 1
    weights["output_normalizer.mean"][0, 1] = 3
    weights["input_normalizer.mean"][0, -1] = 4
    train.import_world_model(online, weights)
    assert online.net[-1].bias[1] == 0
    for stats, channel, offset in (
        (online.input_normalizer, -1, 4),
        (online.output_normalizer, 1, 3),
        (online.increment_normalizer, 1, 2),
    ):
        assert stats.mean[0, channel] == 0
        assert stats.variance[0, channel] == 1 + offset**2
    fixed.import_world_model(frozen, online.state_dict())
    saved = frozen.state_dict()
    for name, tensor in online.state_dict().items():
        if isinstance(tensor, torch.Tensor):
            assert torch.equal(saved[name], tensor)


def test_actor_schedule_and_ema_use_successful_updates() -> None:
    """A resumed warmup or cosine tail depends only on its accepted update count."""
    from embodichain.extensions.tasks.locomotion.tracking._training.learning.method import (
        learning_rate_scales,
    )
    from embodichain.extensions.tasks.locomotion.tracking._training.learning.online import (
        update_decay,
    )

    cfg = dict(decay=0.98, final_decay=0.997, ramp_updates=1000, warmup=8.0)
    assert update_decay(cfg, 0) == pytest.approx(0.125)
    assert update_decay(cfg, 150) == pytest.approx(151 / 158)
    assert update_decay(cfg, 500) == pytest.approx(501 / 508)
    assert update_decay(cfg, 2500) == pytest.approx(0.997)
    cfg["warmup"] = 0.0
    assert update_decay(cfg, 500) == pytest.approx(0.9885)
    schedule = dict(
        counter="policy_updates",
        decay_steps=800,
        final_fraction=1.0,
        actor_multiplier=dict(cosine=True, start=200, length=400, final_fraction=0.25),
    )
    for updates, expected in [(199, 1.0), (300, 0.625 + 0.375 * 2**-0.5), (601, 0.25)]:
        assert learning_rate_scales(
            schedule, collections=9000, policy_updates=updates
        ) == pytest.approx((1.0, expected))
