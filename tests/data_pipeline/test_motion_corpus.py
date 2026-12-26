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

"""Mixed motion selection, source isolation and fixed cross-robot evaluation."""

from __future__ import annotations

import json
import numpy as np
import pytest
import torch

from embodichain.data_pipeline.datasets._motion_corpus import (
    build_corpus,
    pack_party,
    read_manifest,
    verify_split,
)
from embodichain.data_pipeline.datasets.motion import MotionLibrary


def _archive(path, names, heights):
    qpos = np.zeros((len(names) * 51, 8), np.float32)
    qpos[:, 2] = np.repeat(heights, 51)
    qpos[:, 6] = 1
    MotionLibrary(
        qpos,
        np.zeros((len(qpos), 7), np.float32),
        [51] * len(names),
        names,
        ["joint"],
        50,
    ).save_npz(path)


def test_party_import_keeps_clip_order_and_world_velocities(tmp_path):
    path = tmp_path / "clip.npz"
    np.savez(
        path,
        body_pos_w=np.array([[[0, 0, 0]], [[1, 0, 0]]]),
        body_quat_w=np.array([[[1, 0, 0, 0]]] * 2),
        joint_pos=np.array([[0.0], [0.5]]),
        fps=[25.0],
    )
    pack_party([path], ("joint",), tmp_path / "packed")
    motion = MotionLibrary.from_npz(
        tmp_path / "packed/motion.npz", ["joint"], quaternion_order="xyzw"
    )
    assert motion.lengths.tolist() == [3]
    mid = motion.frame(torch.tensor(1))
    torch.testing.assert_close(mid["quat"], torch.tensor([0.0, 0.0, 0.0, 1.0]))
    torch.testing.assert_close(mid["v"], torch.tensor([25.0, 0.0, 0.0]))
    torch.testing.assert_close(mid["q"], torch.tensor([0.25]))


def test_selection_covers_rare_cluster_and_reuses_clip_plan(tmp_path):
    _archive(tmp_path / "base.npz", ["walk"], [0.6])
    _archive(tmp_path / "pool.npz", ["a", "b", "rare"], [1, 1, 0])
    _archive(tmp_path / "test.npz", ["crawl"], [0.2])
    config = {
        "train": {
            "base": {"path": "base.npz"},
            "pool": {"path": "pool.npz", "limit": 2, "clusters": 2},
        },
        "heldout": {"ground": {"path": "test.npz"}},
    }
    root = tmp_path / "corpus"
    build_corpus(config, tmp_path, root, ("joint",))
    manifest = read_manifest(root)
    motion = MotionLibrary.from_npz(
        root / "train/motion.npz", ["joint"], quaternion_order="xyzw"
    )
    assert motion.names == ("base/walk", "pool/a", "pool/rare")
    verify_split(manifest["train"], motion.content_digest, motion.names)
    with pytest.raises(ValueError, match="does not match"):
        verify_split(manifest["heldout"], motion.content_digest, motion.names)
    # Another robot would pick b as its rare clip if selection were re-fitted.
    _archive(tmp_path / "pool.npz", ["a", "b", "rare"], [1, 0, 1])
    other = build_corpus(
        config, tmp_path, tmp_path / "other", ("joint",), selection=root
    )
    assert [r["name"] for r in other["train"]["clips"]] == list(motion.names)
    assert other["train"]["content_digest"] != motion.content_digest


@pytest.mark.parametrize("leak", ["cut", "renamed", "recording"])
def test_holdout_leakage_rejected_before_selection(tmp_path, leak):
    _archive(tmp_path / "train.npz", ["walk", "take_p0"], [0.6, 0.7])
    _archive(
        tmp_path / "test.npz",
        ["take_p1_M" if leak == "cut" else "dance"],
        [0.7 if leak == "renamed" else 0.8],
    )
    test = {"path": "test.npz"}
    if leak == "recording":
        (tmp_path / "groups.json").write_text(json.dumps({"dance": "take"}))
        test["groups"] = "groups.json"
    config = {"train": {"a": {"path": "train.npz", "limit": 1}}, "heldout": {"b": test}}
    with pytest.raises(ValueError, match="overlap"):
        build_corpus(config, tmp_path, tmp_path / "out", ("joint",))
    assert not (tmp_path / "out").exists()
