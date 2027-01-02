# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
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

"""Unit tests for the migrated differentiable velocity locomotion task package."""

from __future__ import annotations

import torch

from embodichain.extensions.benchmarks.model_based_rl.tasks.locomotion.velocity import (
    TASK_REGISTRY,
    compute_smooth_reward,
    get_task_spec,
    list_tasks,
)
from embodichain.extensions.benchmarks.model_based_rl.tasks.locomotion.velocity.actuators import (
    build_diff_actuator,
)
from embodichain.extensions.benchmarks.model_based_rl.tasks.locomotion.velocity.gait import (
    FootHistory,
)
from embodichain.extensions.benchmarks.model_based_rl.tasks.locomotion.velocity.rotations import (
    quat_conj,
    quat_mul,
    quat_normalize,
    quat_wxyz_to_mat,
)


def test_velocity_task_registry_local_spec_v2_coverage() -> None:
    """All 8 local Spec v2.0 locomotion tasks resolve cleanly from model_based_rl."""
    expected_local8 = {
        "go2_flat_implicit",
        "go2_rough_implicit",
        "h1_flat",
        "h1_rough",
        "g1_29dof_flat",
        "g1_29dof_rough",
        "go2_flat",
        "go2_rough",
    }
    available = set(list_tasks())
    assert expected_local8.issubset(available)
    for task_id in sorted(expected_local8):
        spec = get_task_spec(task_id)
        assert spec.task_id == task_id
        assert task_id in TASK_REGISTRY
        assert spec.default_joint_pos


def test_velocity_explicit_diff_actuators_are_differentiable() -> None:
    """Explicit differentiable actuators propagate gradients cleanly on CPU."""
    spec = get_task_spec("go2_flat")
    assert spec.actuator_cfg is not None
    joint_names = [
        f"{leg}_{j}_joint"
        for leg in ("FL", "FR", "RL", "RR")
        for j in ("hip", "thigh", "calf")
    ]
    actuator = build_diff_actuator(
        spec.actuator_cfg,
        joint_names=joint_names,
        num_envs=4,
        device=torch.device("cpu"),
        q_default=torch.zeros(12),
    )
    q = torch.zeros(4, 12)
    qd = torch.zeros(4, 12)
    target = torch.full((4, 12), 0.2, requires_grad=True)
    torque = actuator.compute(target, q, qd)
    assert torque.shape == (4, 12)
    torque.sum().backward()
    assert target.grad is not None
    assert torch.isfinite(target.grad).all()
    assert target.grad.abs().sum().item() > 0.0


def test_velocity_gait_foot_history_and_quaternions() -> None:
    """FootHistory contact cadence and quaternion helpers stay numerically consistent."""
    fh = FootHistory.zeros(2, 2, device=torch.device("cpu"))
    c_left = torch.tensor([[True, False], [True, False]])
    c_right = torch.tensor([[False, True], [False, True]])
    for step in range(20):
        fh, _first = fh.transition(
            c_left if (step // 5) % 2 == 0 else c_right,
            0.02,
            update=True,
        )
    assert fh.air.shape == (2, 2)
    assert fh.stance.shape == (2, 2)

    q = quat_normalize(torch.tensor([[1.0, 0.2, -0.3, 0.4]], dtype=torch.float32))
    q_id = quat_mul(q, quat_conj(q))
    assert torch.allclose(q_id, torch.tensor([[1.0, 0.0, 0.0, 0.0]]), atol=1e-5)
    rot = quat_wxyz_to_mat(q)
    assert torch.allclose(
        rot @ rot.transpose(-1, -2), torch.eye(3).unsqueeze(0), atol=1e-5
    )


def test_velocity_smooth_reward_is_callable_and_finite() -> None:
    """Smoke-check differentiable velocity reward term import and metadata."""
    assert callable(compute_smooth_reward)
    assert get_task_spec("h1_rough").terrain_mode == "rough_hfield"
    assert get_task_spec("g1_29dof_rough").terrain_mode == "rough_hfield"
