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

from collections.abc import Sequence
from unittest.mock import MagicMock

import pytest
import torch

from embodichain.lab.sim.sensors.camera import Camera, CameraCfg

pytestmark = pytest.mark.no_sim


# Pose exercises every shared env_ids normalization path. Each look-at
# representation also exercises all, nonempty reordered, and empty slicing.
_INDEX_CASES = [
    ("all", None),
    ("list", [1]),
    ("tuple_one", (1,)),
    ("tuple_ordered", (2, 0)),
    ("tuple_empty", ()),
    ("list_empty", []),
    ("tensor", torch.tensor([2, 0])),
]
_RESET_CASES = [
    pytest.param("pose", env_ids, id=f"pose-{selection}")
    for selection, env_ids in _INDEX_CASES
] + [
    pytest.param(kind, env_ids, id=f"{kind}-{selection}")
    for kind in ("look_at", "look_at_default_up")
    for selection, env_ids in (("all", None), ("tuple_ordered", (2, 0)), ("empty", ()))
]


@pytest.mark.parametrize(("extrinsics_kind", "env_ids"), _RESET_CASES)
def test_reset_preserves_batch_dimension_and_unselected_views(
    monkeypatch: pytest.MonkeyPatch,
    extrinsics_kind: str,
    env_ids: Sequence[int] | torch.Tensor | None,
) -> None:
    """Sequence indices select camera rows for both extrinsics representations."""
    if extrinsics_kind == "pose":
        extrinsics = CameraCfg.ExtrinsicsCfg(pos=(1.0, 2.0, 3.0))
    else:
        extrinsics = CameraCfg.ExtrinsicsCfg(
            eye=(1.0, 2.0, 3.0),
            target=(0.0, 0.0, 0.0),
            up=(0.0, 0.0, 1.0) if extrinsics_kind == "look_at" else None,
        )
    camera = Camera.__new__(Camera)
    camera.cfg = CameraCfg(uid="camera", extrinsics=extrinsics)
    camera.device = torch.device("cpu")
    camera._num_instances = 3
    batch = MagicMock()
    monkeypatch.setattr(Camera, "_batch", batch)
    camera._is_destroyed = False
    camera._ground_plane_visibility = [camera.cfg.ground_plane_visible] * 3
    camera.reset(env_ids)

    expected = camera.cfg.extrinsics.transformation.clone()
    expected[:3, 1:3].neg_()
    rows = None if env_ids is None else list(map(int, env_ids))
    batch.apply_pose.assert_called_once()
    assert batch.apply_pose.call_args.kwargs == {"rows": rows, "frame": "local"}
    count = 3 if rows is None else len(rows)
    torch.testing.assert_close(
        batch.apply_pose.call_args.args[0], expected.expand(count, 4, 4)
    )
