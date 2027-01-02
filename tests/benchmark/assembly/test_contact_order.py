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

"""Check rigid contact block ordering and inverse indices on CPU."""

from __future__ import annotations

import numpy as np
import pytest


@pytest.mark.no_sim
def test_order_dense_contacts_preserves_noncontact_prefix_and_block_sizes() -> None:
    wp = pytest.importorskip("warp")
    from scripts.benchmark.assembly._contact_order import _order_dense_contacts

    with wp.ScopedDevice("cpu"):
        one = wp.array([1], dtype=wp.int32)
        ids = wp.array(np.array([[7, 8, 9, 0, 0, 1, 1, 1, 1, 2, 2]], np.int32))
        addr = wp.full((3, 4), -1, dtype=wp.int32)
        geom = wp.array([[1, 2], [0, 1], [1, 2]], dtype=wp.vec2i)
        pos = wp.array(
            [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=wp.vec3
        )
        wp.launch(
            _order_dense_contacts,
            dim=1,
            inputs=[
                one,
                one,
                one,
                wp.array([11], dtype=wp.int32),
                11,
                geom,
                pos,
                wp.zeros(3, dtype=wp.float32),
                ids,
                addr,
            ],
        )
        assert ids.numpy().tolist() == [[7, 8, 9, 1, 1, 1, 1, 2, 2, 0, 0]]
        assert addr.numpy().tolist() == [[9, 10, -1, -1], [3, 4, 5, 6], [7, 8, -1, -1]]
