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
from embodichain.lab.gs_world.gaussian_types import (
    GaussianRenderLayout,
    GaussianRigidBinding,
    GaussianTarget,
)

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


def test_rigid_gaussian_binding_uses_ordered_environment_poses_and_fixed_mount():
    root0 = GaussianTarget("ball_visual", 0)
    root1 = GaussianTarget("ball_visual", 1)
    layout = GaussianRenderLayout((root1, root0), (), (), ("rgb",))
    mount = torch.eye(4)
    mount[0, 3] = 0.5
    binding = GaussianRigidBinding(
        layout, {root0: "ball", root1: "ball"}, root_to_body={root1: mount}
    )
    mount[0, 3] = 2.0
    body0 = torch.eye(4)
    body0[0, 3] = 1.0
    body1 = torch.tensor(
        [
            [0.0, -1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 2.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    frame = StateFrame(
        "prediction",
        4,
        0.2,
        {("ball", 0): body0.requires_grad_(), ("ball", 1): body1.requires_grad_()},
    )

    state = binding.render_state(frame)
    assert (state.stream, state.step, state.time_s) == ("prediction", 4, 0.2)
    poses = state.value.object_to_world
    expected = body1.detach().clone()
    expected[1, 3] = 2.5  # The rotated local +X mount shifts the world +Y position.
    torch.testing.assert_close(poses[0], expected)
    torch.testing.assert_close(poses[1], body0.detach())

    (poses[0, 1, 3] + 2.0 * poses[1, 0, 3]).backward()
    assert body0.grad[0, 3].item() == 2.0
    assert body1.grad[1, 3].item() == 1.0
    assert body1.grad[1, 0].item() == 0.5


def test_rigid_gaussian_binding_requires_selected_roots_and_environment_keys():
    root = GaussianTarget("ball_visual", 1)
    layout = GaussianRenderLayout((root,), (), (), ("rgb",))
    with pytest.raises(ValueError, match="one rigid body UID per"):
        GaussianRigidBinding(layout, {})
    binding = GaussianRigidBinding(layout, {root: "ball"})
    frame = StateFrame("prediction", 0, 0.0, {("ball", 0): torch.eye(4)})
    with pytest.raises(KeyError):
        binding.render_state(frame)


def test_gaussian_render_preserves_input_gradients_and_frame_identity(monkeypatch):
    class Cameras:
        def __init__(self, K, W, width, height, arenas, **kwargs):
            self.K = K
            self.arenas = arenas

    monkeypatch.setitem(
        sys.modules, "dexsim.render.gaussian", SimpleNamespace(GaussianCameras=Cameras)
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


def test_dynamic_gaussian_inputs_keep_view_order_and_both_graphs(monkeypatch):
    from embodichain.lab.gs_world.gaussian_types import (
        GaussianPointValues,
        GaussianRenderState,
        GaussianViews,
    )
    from dataclasses import dataclass

    @dataclass
    class Cameras:
        K: torch.Tensor
        W: torch.Tensor
        width: int
        height: int
        arenas: tuple
        near: float
        far: float
        view_ids: tuple

    monkeypatch.setitem(
        sys.modules,
        "dexsim.render.gaussian",
        SimpleNamespace(
            GaussianCameras=Cameras,
            GaussianCaptureInputs=lambda cameras, poses, attributes: (
                cameras,
                poses,
                attributes,
            ),
            GaussianAttributeOverride=lambda path, index, *, sh, opacities: SimpleNamespace(
                sh=sh, opacities=opacities
            ),
        ),
    )

    class Binding:
        layout = SimpleNamespace(
            paths=("ball",),
            visuals=(
                SimpleNamespace(
                    root_index=0, visual_index=0, point_count=1, sh_degree=0
                ),
            ),
            differentiable_fields=("sh",),
            channels=("rgb", "alpha"),
        )

        def capture(self, inputs):
            cameras, poses, attrs = inputs
            assert cameras.arenas == ("right", "left", "right")
            assert cameras.near == (0.2, 0.1, 0.2) and cameras.far == (20.0, 10.0, 20.0)
            return SimpleNamespace(
                rgb=cameras.K[:, 0, 0] * attrs[0].sh.sum() * poses[0, 0, 3]
            )

    renderer = GaussianRenderer(Binding(), arena_names=("left", "right"))
    (visual,) = renderer.layout.visuals
    K = torch.eye(3).repeat(2, 1, 1).requires_grad_()
    views = GaussianViews(
        PinholeViews(
            K,
            torch.eye(4).repeat(2, 1, 1),
            64,
            64,
            near=(0.1, 0.2),
            far=(10.0, 20.0),
            view_ids=("a", "b"),
        ),
        (0, 1),
    ).select([1, 0, 1])
    pose = torch.eye(4)[None]
    pose[0, 0, 3] = 2
    pose.requires_grad_()
    frame = StateFrame("fit", 7, 0.2, pose)

    def evaluate(sh):
        state = GaussianRenderState(pose, {visual: GaussianPointValues(sh=sh)})
        return renderer.render(frame.with_value(state), views, ["rgb"])

    bright = torch.ones(1, 1, 3, requires_grad=True)
    dark = torch.zeros_like(bright, requires_grad=True)
    a, b = evaluate(bright), evaluate(dark)
    assert (a.stream, a.step, a.time_s) == ("fit", 7, 0.2)
    assert a.value.view_ids == ("b", "a", "b") and a.value.env_ids == (1, 0, 1)
    assert tuple(a.value) == ("rgb",)
    (a.value["rgb"] - b.value["rgb"]).sum().backward()
    torch.testing.assert_close(K.grad[:, 0, 0], torch.tensor([6.0, 12.0]))
    torch.testing.assert_close(bright.grad, torch.full_like(bright, 6.0))
    torch.testing.assert_close(dark.grad, -bright.grad)
    assert pose.grad[0, 0, 3].item() == 9
    with pytest.raises(IndexError):
        views.select([-1])

    with pytest.raises(RuntimeError, match="snapshot support"):
        renderer.snapshot()
    with pytest.raises(RuntimeError, match="instance overrides"):
        renderer.render(
            frame.with_value(GaussianRenderState(pose, object_scale=torch.ones(1))),
            views,
            ["rgb"],
        )
    other = GaussianRenderer(Binding(), arena_names=("left", "right"))
    with pytest.raises(ValueError, match="belong"):
        other.render(
            frame.with_value(
                GaussianRenderState(visuals={visual: GaussianPointValues(sh=bright)})
            ),
            views,
            ["rgb"],
        )
