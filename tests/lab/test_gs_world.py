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

"""Committed state, decoder selection and Gaussian gradient boundaries."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
import torch

from embodichain.lab.gs_world import FieldDecoder, PinholeViews, StateFrame
from embodichain.lab.gs_world.gaussian import GaussianRenderer

pytestmark = pytest.mark.no_sim


def test_decoder_preserves_source_clock_and_selects_only_requested_fields():
    first = StateFrame("test/branch-1", 1, 0.5, 2.0)
    decoder = FieldDecoder(
        {
            "position": float,
            "unused": lambda _: pytest.fail("Unrequested field evaluated"),
        }
    )
    projected = decoder.decode(first, ["position"])
    assert (projected.stream, projected.step, projected.time_s) == (
        first.stream,
        first.step,
        first.time_s,
    )
    assert projected.value == {"position": 2.0}
    with pytest.raises(KeyError):
        decoder.decode(first, ["hidden"])


def test_gaussian_render_preserves_input_gradients_and_frame_identity(monkeypatch):
    class Cameras:
        def __init__(self, K, W, width, height, arenas, **kwargs):
            self.K = K
            self.arenas = arenas

    monkeypatch.setitem(
        sys.modules, "dexsim.gaussian", SimpleNamespace(GaussianCameras=Cameras)
    )

    class Binding:
        def capture(self, *, object_to_world, cameras, appearance_overrides):
            assert cameras.arenas == ("arena",) and appearance_overrides == ()
            return SimpleNamespace(
                rgb=object_to_world[:, 0, 3] * cameras.K[:, 0, 0], alpha=None
            )

    root = torch.eye(4).unsqueeze(0).requires_grad_()
    frame = StateFrame("candidate", 7, 0.2, root)
    renderer = GaussianRenderer(Binding(), ["arena"])
    cameras = PinholeViews(2 * torch.eye(3)[None], torch.eye(4)[None], 64, 64)
    image = renderer.render(frame, cameras, ["rgb"])
    assert (image.stream, image.step, image.time_s) == ("candidate", 7, 0.2)
    assert tuple(image.value) == ("rgb",)
    image.value["rgb"].sum().backward()
    assert root.grad[0, 0, 3].item() == 2.0
    with pytest.raises(ValueError, match="rgb and alpha"):
        renderer.render(frame, cameras, ["depth"])
