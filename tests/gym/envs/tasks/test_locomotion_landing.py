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

import pytest
import torch
import warp as wp
from embodichain.lab.sim.sensors.contact.history import ContactHistory
from embodichain.extensions.tasks.locomotion.velocity._anymal_geometry import (
    _mark_ground_contacts,
)
from embodichain.extensions.tasks.locomotion.velocity.contracts.anymal_c.config import (
    load_config,
)
from embodichain.extensions.tasks.locomotion.velocity.contracts.anymal_c.mdp import (
    ANYmalCState,
    _reward_terms,
    compute_termination,
)


def test_anymal_landing_reward_consumes_completed_flight_duration():
    config = load_config()
    history = ContactHistory(
        torch.tensor([[10, 11, 12, 13]]), counterpart_ids=torch.tensor([[0]])
    )
    data = dict(
        user_ids=torch.tensor([[[0, 10]]]),
        is_valid=torch.tensor([[False]]),
        normal=torch.tensor([[[0.0, 0.0, 1.0]]]),
        friction=torch.zeros(1, 1, 3),
        impulse=torch.ones(1, 1),
    )
    for _ in range(3):
        history.begin_control_step()
        history.update(data, 0.1)
    history.begin_control_step()
    data["is_valid"].fill_(True)
    history.update(data, 0.1)
    state = ANYmalCState(
        command=torch.tensor([[1.0, 0.0, 0.0]]),
        base_lin_vel_b=torch.zeros(1, 3),
        base_ang_vel_b=torch.zeros(1, 3),
        illegal_contact_force_by_body=torch.zeros(1, 5),
        joint_pos=torch.zeros(1, 12),
        joint_vel=torch.zeros(1, 12),
        joint_acc=torch.zeros(1, 12),
        joint_torque=torch.zeros(1, 12),
        action=torch.zeros(1, 12),
        last_action=torch.zeros(1, 12),
        projected_gravity_b=torch.zeros(1, 3),
        episode_step=torch.zeros(1, dtype=torch.int64),
        root_height=torch.ones(1),
        foot_air_time=history.current_air_time,
        last_foot_air_time=history.last_air_time,
        first_foot_contact=history.first_contact,
    )
    reward = _reward_terms(config, state)["feet_air_time"].item()
    assert reward == pytest.approx(
        0.4 - config.data["rewards"]["feet_air_time"]["threshold"]
    )
    assert state.foot_air_time[0, 0] == 0


def test_anymal_geometry_events_do_not_require_force_measurements():
    config = load_config()
    state = ANYmalCState(
        command=torch.zeros(2, 3),
        base_lin_vel_b=torch.zeros(2, 3),
        base_ang_vel_b=torch.zeros(2, 3),
        projected_gravity_b=torch.zeros(2, 3),
        joint_pos=torch.zeros(2, 12),
        joint_vel=torch.zeros(2, 12),
        joint_acc=torch.zeros(2, 12),
        joint_torque=None,
        action=torch.zeros(2, 12),
        last_action=torch.zeros(2, 12),
        episode_step=torch.zeros(2, dtype=torch.int64),
        root_height=torch.ones(2),
        foot_air_time=torch.zeros(2, 4),
        last_foot_air_time=torch.zeros(2, 4),
        first_foot_contact=torch.zeros(2, 4, dtype=torch.bool),
        illegal_contact_force_by_body=None,
        illegal_contact_by_body=torch.tensor(
            [[True, False, False, False, False], [False, True, True, False, False]]
        ),
    )
    terms = _reward_terms(config, state)
    assert "dof_torques_l2" not in terms
    torch.testing.assert_close(terms["undesired_contacts"], torch.tensor([0.0, 2.0]))
    terminated, truncated = compute_termination(config, state)
    assert terminated.tolist() == [True, False]
    assert truncated.tolist() == [False, False]


def test_ground_geometry_reduces_pairs_in_either_order_and_ignores_stale_rows():
    hits = wp.zeros(4, dtype=wp.int32, device="cpu")
    wp.launch(
        _mark_ground_contacts,
        dim=5,
        device="cpu",
        inputs=[
            wp.array([4], dtype=wp.int32, device="cpu"),
            wp.array([0, 3, 2, 0, 4], dtype=wp.int32, device="cpu"),
            wp.array([1, 0, 0, 1, 0], dtype=wp.int32, device="cpu"),
            wp.array([True, False, False, False, False], dtype=wp.bool, device="cpu"),
            wp.array([-1, 0, 1, 2, 3], dtype=wp.int32, device="cpu"),
            hits,
        ],
    )
    assert hits.numpy().tolist() == [1, 1, 1, 0]
