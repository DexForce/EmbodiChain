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

"""Exercise manipulation resets, success criteria and the registered GPU environments."""

from __future__ import annotations

import pytest
import torch

from examples.learning.diff_mujoco_rl.core.runner import build_actor_only
from examples.learning.diff_mujoco_rl.tasks.table_lift import TableLift, _lift_status
from examples.learning.diff_mujoco_rl.tasks.panda_pin import _pin_status

pytestmark = pytest.mark.no_sim


def test_pregrasp_changes_only_arm_and_ends_on_table() -> None:
    # Exercise the real sampler with distinct knot values, independent of asset files.
    e = TableLift.__new__(TableLift)
    e.device = torch.device("cpu")
    e.init = torch.zeros(31)
    e.init[7:9] = 0.038
    e.init[11] = 0.025
    e.knots = torch.arange(17).float()[:, None].expand(-1, 14)
    e.spread = 0.012
    e.counts = torch.zeros((4, 2), dtype=torch.long)
    e.curriculum_steps = 1000
    e.interactions = 0
    start = e._sample_initial_state(64, torch.Generator().manual_seed(11))
    e.interactions = 600
    end = e._sample_initial_state(64, torch.Generator().manual_seed(11))
    assert (start[:, 0] >= 14).any() and (start[:, 0] == 0).any()
    assert (end[:, :7] == 0).all()
    torch.testing.assert_close(start[:, 7:], end[:, 7:])
    assert (start[:, 7:9] == 0.038).all() and (start[:, 11] == 0.025).all()
    assert e.counts[3].tolist() == [0, 64]


def test_lift_requires_continuous_two_sided_contact_at_goal() -> None:
    goal = torch.tensor([0.45, 0.0, 0.155])
    cube = goal.repeat(3, 1)
    cube[2, 0] += 0.06
    offset = torch.tensor([0.0, 0.025, 0.0])
    left, right = cube + offset, cube - offset
    contacts = torch.zeros(3, 2, 17)
    contacts[:, :, 1:4] = torch.stack([left, right], dim=1)
    contacts[:, :, 16] = 1
    contacts[1, 1, 16] = 0
    st = torch.zeros(3, 31)
    st[:, 7:9] = 0.025
    *_, held = _lift_status(left, right, cube, goal, st, contacts, torch.full((3,), 14))
    assert held.tolist() == [15, 0, 0]


def test_pin_rejects_prior_penetration_tilt_or_shallow_insertion() -> None:
    target = torch.tensor([0.47, 0.0, 0.025])
    st = torch.zeros(5, 31)
    st[:, 9:12] = target
    st[2, 13] = 0.009
    st[3, 11] += 0.002
    contacts = torch.zeros(5, 2, 17)
    contacts[:, :, 2] = torch.tensor([-0.004, 0.004])
    contacts[:, :, 3] = 0.04
    contacts[:, :, 16] = 1
    contacts[4, 0, 16] = 0
    peak = torch.tensor([57.0, 58.0, 0.0, 0.0, 0.0])
    *_, held = _pin_status(st, contacts, target, peak, torch.full((5,), 7))
    assert held.tolist() == [8, 0, 0, 0, 0]


def test_apg_actor_honors_initial_std() -> None:
    actor = build_actor_only(4, 2, torch.device("cpu"), hidden=(8,), initial_std=0.2)
    torch.testing.assert_close(actor.log_std.exp(), torch.full_like(actor.log_std, 0.2))


@pytest.mark.gpu
@pytest.mark.parametrize(
    "name,asset",
    [
        ("DiffMuJoCoPandaLift-v1", "panda.xml"),
        ("DiffMuJoCoOpenArmLift-v1", "v1.urdf"),
        ("DiffMuJoCoPandaPin-v1", "panda.xml"),
    ],
)
def test_registered_manipulation_reset_matches_solver_dtype(
    name: str, asset: str
) -> None:
    """Exercise the generated IK initial state through the real batched FK path."""
    from embodichain.learning.rl.env import build_learning_env
    from examples.learning.diff_mujoco_rl import register_all_envs
    from examples.learning.diff_mujoco_rl.tasks.lift_models import ASSETS

    if not torch.cuda.is_available() or not (ASSETS / asset).is_file():
        pytest.skip("Requires CUDA and the robot description from MANIPULATION.md")
    pytest.importorskip("dexsim.engine.newton_physics._pure_mujoco_forest_gpu")
    register_all_envs()
    env = build_learning_env(name, num_envs=8, device="cuda:0")
    try:
        obs, _ = env.reset(seed=11)
        assert obs.dtype == torch.float32 and obs.is_cuda
        assert obs.shape == (8, env.obs_dim)
        assert torch.isfinite(obs).all()
        repeated, _ = env.reset(seed=11)
        torch.testing.assert_close(obs, repeated)
    finally:
        env.close()
