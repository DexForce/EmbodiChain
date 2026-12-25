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

"""First-episode masking and same-scene comparison for native cable lift."""

from __future__ import annotations

import numpy as np
import pytest

from examples.learning.diff_mujoco_rl.run_native_cable import _paired, _score

pytestmark = pytest.mark.no_sim


def test_cable_first_episode_hits_and_grip_require_correct_time_alignment() -> None:
    # Row zero terminates before a later reset hits. Row one hits on the
    # terminal sample. Row two reaches the target briefly and moves away.
    distance = np.array([[0.05, 0.2, 0.01], [0.02, 0.03, 0.11], [0.01, 0.1, 0.15]])
    force = np.zeros((3, 3, 16, 2))
    force[1, 0] = 0.2  # New episode, ignored.
    force[1, 1, 0, 0] = force[1, 1, 1, 1] = 0.1  # Different substeps.
    force[1, 2, 4] = 0.1
    trace = dict(
        terminated=np.eye(3, dtype=bool),
        truncated=np.zeros_like(distance, dtype=bool),
        finite=np.ones_like(distance),
        distance=distance,
        nearest=distance.copy(),
        mean_z=np.array([[0.0, 0.0, 0.0], [1.0, 0.1, 0.1], [1.0, 0.0, 0.0]]),
        hit=distance < 0.05,
        success=np.minimum.accumulate(distance, axis=0) < 0.05,
        reward=np.ones_like(distance),
        finger_forces=force,
    )
    result = _score(trace)
    assert trace["ever_hit"].tolist() == [False, True, True]
    assert trace["valid"].sum(axis=0).tolist() == [1, 2, 3]
    assert result["hits"] == 2 and result["eval_return"] == 2.0
    assert result["lifted"] == result["contact"] == 2
    assert result["bilateral"] == result["bilateral_lifted"] == 1


def test_cable_paired_contrast_accounts_for_both_directions() -> None:
    result = _paired(
        np.array([True, True, False, True]), np.array([True, False, True, False])
    )
    assert result == dict(both=1, apg_only=2, other_only=1, neither=0, delta_pp=25.0)


def test_cube_terminal_hit_and_relift_ignore_spawn_and_next_reset() -> None:
    # The first scene begins above 4 cm and never relifts in its first
    # episode. Its only post-settling peak belongs to a second episode.
    z = np.array([[0.052, 0.052], [0.04, 0.02], [0.3, 0.30]])
    distance = np.array([[0.25, 0.25], [0.01, 0.2], [0.01, 0.01]])
    state = np.zeros((*z.shape, 25))
    state[..., 11] = z
    trace = dict(
        state=state,
        mean_z=z,
        nearest=distance.copy(),
        distance=distance,
        reward=z.copy(),
        finite=np.ones_like(z, bool),
        hit=(distance < 0.05) & (z > 0.04),
        success=(distance < 0.05) & (z > 0.04),
        terminated=np.zeros_like(z, bool),
        truncated=np.array([[False, False], [True, False], [False, True]]),
    )
    result = _score(trace)
    assert result["lifted"] == 2 and result["relifted"] == 1
    assert result["hits"] == 1 and trace["ever_hit"].tolist() == [False, True]
