# ----------------------------------------------------------------------------
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------


from __future__ import annotations

import numpy as np
import pytest

from embodichain.compute.geometry._material_slice import _slice_frames, _slice_transit


@pytest.fixture
def loaf() -> np.ndarray:
    """One rectangular material sample above a support in arena coordinates."""
    return np.stack(
        np.meshgrid(
            np.linspace(-0.045, 0.045, 9),
            np.linspace(-0.09, 0.09, 19),
            np.linspace(0.014, 0.073, 7),
            indexing="ij",
        ),
        axis=-1,
    ).reshape(-1, 3)


def _stroke(
    points: np.ndarray,
    edge: np.ndarray,
    *,
    fraction: float = 0.31,
    phase: str = "first_slice",
    reference: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    return _slice_frames(
        points,
        edge,
        0.009,
        fraction,
        approach_clearance=0.01,
        retract_clearance=0.07,
        support_clearance=0.002,
        draw_distance=0.008,
        separation_distance=0.01,
        contact_speed=0.024,
        transit_speed=0.07,
        control_dt=1.0 / 60.0,
        phase=phase,
        reference=reference,
    )


def test_slice_tracks_translated_and_rotated_material(loaf: np.ndarray) -> None:
    edge = np.array([[0.06, -0.055], [0.19, -0.055], [0.23, -0.032]])
    stroke = _stroke(loaf, edge)
    yaw = np.deg2rad(21)
    c, s = np.cos(yaw), np.sin(yaw)
    change = np.eye(4)
    change[:2, :2] = [[c, -s], [s, c]]
    change[:2, 3] = [0.028, -0.013]
    moved = loaf @ change[:3, :3].T + change[:3, 3]

    np.testing.assert_allclose(_stroke(moved, edge), change @ stroke, atol=1e-8)


def test_slice_preserves_clearance_at_the_support(loaf: np.ndarray) -> None:
    edge = np.array([[0.06, -0.055], [0.19, -0.055], [0.23, -0.032]])
    stroke = _stroke(loaf, edge)
    edge_3d = np.column_stack((edge[:, 0], np.zeros(len(edge)), edge[:, 1]))
    positions = edge_3d @ stroke[:, :3, :3].transpose(0, 2, 1) + stroke[:, None, :3, 3]

    assert positions[..., 2].min() == pytest.approx(0.011)
    assert positions[0, :, 2].min() > loaf[:, 2].max()
    assert positions[-1, :, 2].min() > positions[0, :, 2].min()
    deepest = np.argmin(positions[:, 0, 2])
    assert positions[deepest, 0, 1] == pytest.approx(-0.09 + 0.31 * 0.18)
    assert positions[-1, 0, 1] < positions[deepest, 0, 1]


def test_slice_rejects_an_edge_too_short_for_the_material(loaf: np.ndarray) -> None:
    with pytest.raises(ValueError, match="cannot span the material"):
        _stroke(loaf, np.array([[0.06, -0.055], [0.13, -0.055]]))


def test_second_slice_follows_the_remaining_piece(loaf: np.ndarray) -> None:
    edge = np.array([[0.06, -0.055], [0.19, -0.055], [0.23, -0.032]])
    detached = loaf[:, 1] < -0.034
    moved = loaf.copy()
    moved[detached, 1] -= 0.025
    moved[~detached, 1] += 0.006

    stroke = _stroke(
        moved, edge, fraction=0.69, phase="slice", reference=(loaf, detached)
    )
    deepest = np.argmin(stroke[:, 2, 3])
    assert stroke[deepest, 1, 3] == pytest.approx(0.09 * (2 * 0.69 - 1) + 0.006)


def test_transit_starts_at_the_observed_pose_and_respects_its_speed() -> None:
    start = np.eye(4)
    goal = np.eye(4)
    goal[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    goal[:3, 3] = [0.12, -0.06, 0.02]
    control_dt = 1.0 / 60.0
    speed = 0.07

    transit = _slice_transit(start, goal, speed, control_dt)
    positions = np.vstack((start[:3, 3], transit[:, :3, 3]))

    np.testing.assert_allclose(transit[-1], goal, atol=1e-12)
    assert (
        np.linalg.norm(np.diff(positions, axis=0), axis=1).max() <= speed * control_dt
    )
