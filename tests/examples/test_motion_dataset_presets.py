# Copyright (c) 2026 The EmbodiChain Project Developers
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Recording isolation in the shipped motion dataset presets."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from embodichain.data_pipeline.datasets.motion import build_corpus
from embodichain.data_pipeline.datasets.motion.sources import pack_clips


@pytest.mark.parametrize(
    "preset, source", [("mixed", "bones_10k"), ("bones_seed", "bones_seed")]
)
def test_bones_mirror_cannot_overlap_heldout(tmp_path, preset, source):
    """Exercise the preset's recording map with distinct poses from the same take."""
    presets = (
        Path(__file__).resolve().parents[2] / "examples/data_pipeline/motion/datasets"
    )
    spec = yaml.safe_load((presets / f"{preset}.yaml").read_text(encoding="utf-8"))[
        "train"
    ][source]
    for pin in ("count", "frames", "names_sha256"):
        spec.pop(pin)
    for folder, name, angle in [(source, "walk_M", -0.3), ("test", "walk", 0.3)]:
        pose = np.zeros((3, 8), dtype=np.float32)
        pose[:, 3] = 1
        pose[:, 7] = angle
        pack_clips(
            [(Path(name), pose, 50)],
            ("joint",),
            tmp_path / folder,
            recording=lambda clip: clip.removesuffix("_M"),
        )
    config = {"train": {source: spec}, "heldout": {"test": {"path": "test/motion.npz"}}}
    with pytest.raises(ValueError, match="overlap by group: walk"):
        build_corpus(config, tmp_path, tmp_path / "corpus", ("joint",))
