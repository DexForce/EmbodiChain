# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0
"""Source identity, import boundaries and ordered differentiable camera selection."""

from __future__ import annotations

import subprocess
import sys

import pytest
import torch

from embodichain.lab.gs_world import FieldDecoder, PinholeViews, StateFrame
from embodichain.lab.gs_world.gaussian_types import GaussianViews


def test_contract_import_does_not_load_engines_or_policy():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from embodichain.lab.gs_world import StateFrame; assert 'dexsim' not in sys.modules; assert 'torch' not in sys.modules",
        ],
        check=True,
    )


def test_decoder_preserves_identity_and_selects_only_requested_fields():
    frame = StateFrame(
        "execution/one", 2, 0.02, {"q": torch.tensor(3.0, requires_grad=True)}
    )
    decoder = FieldDecoder(
        {
            "q": lambda state: state["q"],
            "unused": lambda _: pytest.fail("Unrequested read"),
        }
    )
    result = decoder.decode(frame, ["q"])
    assert (result.stream, result.step, result.time_s) == (
        frame.stream,
        frame.step,
        frame.time_s,
    )
    result.value["q"].backward()
    assert frame.value["q"].grad.item() == 1
    with pytest.raises(TypeError):
        result.value["extra"] = 0


def test_view_selection_preserves_duplicates_clips_and_gradient_accumulation():
    k = torch.eye(3).repeat(2, 1, 1).requires_grad_()
    views = GaussianViews(
        PinholeViews(
            k,
            torch.eye(4).repeat(2, 1, 1),
            64,
            64,
            near=(0.1, 0.2),
            far=(5.0, 9.0),
            view_ids=("left", "right"),
        ),
        (0, 1),
    )
    selected = views.select([1, 0, 1])
    assert selected.env_ids == (1, 0, 1)
    assert selected.cameras.view_ids == ("right", "left", "right")
    assert selected.cameras.near == (0.2, 0.1, 0.2)
    assert selected.cameras.far == (9.0, 5.0, 9.0)
    selected.cameras.intrinsics.sum().backward()
    torch.testing.assert_close(k.grad[0], torch.ones(3, 3))
    torch.testing.assert_close(k.grad[1], torch.full((3, 3), 2.0))
    with pytest.raises(IndexError):
        views.select([-1])


def test_camera_list_metadata_is_copied_before_selection():
    near = [0.01, 0.2]
    ids = ["a", "b"]
    cameras = PinholeViews(
        torch.eye(3).repeat(2, 1, 1),
        torch.eye(4).repeat(2, 1, 1),
        16,
        16,
        near=near,
        far=[4.0, 8.0],
        view_ids=ids,
    )
    near[0] = 9
    ids[0] = "changed"
    selected = GaussianViews(cameras, (0, 1)).select([1, 0, 1])
    assert selected.cameras.near == (0.2, 0.01, 0.2)
    assert selected.cameras.view_ids == ("b", "a", "b")
