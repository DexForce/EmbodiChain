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

"""Camera-grid footage, page recovery and texture fidelity for physical grasps."""

from __future__ import annotations

from dataclasses import replace
import json
from importlib.resources import files
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml


def test_recording_textures_preserve_16bit_rgba_and_usd_material(
    tmp_path: Path,
) -> None:
    from dexsim.spawn import MaterialDesc, MaterialTextureDesc
    from dexsim.spawn.adapters.material_texture import prepare_material_textures
    from PIL import Image, PngImagePlugin

    from embodichain.extensions.benchmarks.grasp_pose_generator._grid_textures import (
        configure_recording_textures,
    )
    from embodichain.lab.sim.spawn._usd_assets import _UsdTextureFiles

    # Each 2 x 2 source block carries one exact 16-bit pixel, including its alpha.
    expected = np.arange(64 * 256 * 4, dtype=np.uint16).reshape(64, 256, 4)
    source = tmp_path / "material.png"
    assert cv2.imwrite(str(source), expected.repeat(2, axis=0).repeat(2, axis=1))
    original = source.read_bytes()
    material = MaterialDesc(
        name="glass",
        base_color_map=str(source),
        opacity_map=str(source),
        color_space="linear",
        has_alpha=True,
        alpha_mode="MASK",
        alpha_cutoff=0.35,
    )
    # USD auto color space and useMetadata addressing are read from the PNG.
    grey = tmp_path / "grey.png"
    info = PngImagePlugin.PngInfo()
    info.add(b"gAMA", (100_000).to_bytes(4, "big"))  # Linear light.
    info.add_text("wrapS", "repeat", zip=True)
    info.add_itxt("wrapT", "mirror")
    Image.new("RGB", (512, 64), (128, 128, 128)).save(grey, pnginfo=info)
    grey_material = MaterialDesc(
        name="grey",
        base_color_map=str(grey),
        texture_settings={
            "base_color_map": MaterialTextureDesc(
                channel="rgb",
                color_space="auto",
                wrap_s="useMetadata",
                wrap_t="useMetadata",
            )
        },
    )
    textures = _UsdTextureFiles()
    sim = SimpleNamespace(_spawn_scene=SimpleNamespace(_usd_texture_files=textures))
    try:
        configure_recording_textures(sim, tmp_path)
        resolved = textures.resolve({"glass": material})["glass"]
        target = Path(resolved.base_color_map)
        assert target != source
        assert resolved == replace(
            material, base_color_map=str(target), opacity_map=str(target)
        )
        reduced = cv2.imread(str(target), cv2.IMREAD_UNCHANGED)
        assert reduced.dtype == np.uint16
        np.testing.assert_array_equal(reduced, expected)
        assert source.read_bytes() == original
        grey_target = textures.resolve({"grey": grey_material})["grey"]
        assert grey_target.base_color_map != str(grey)
        rgba, sampler = prepare_material_textures(grey_target)["base_color_map"]
        np.testing.assert_allclose(rgba[0, 0, :3], 128 / 255)
        assert (sampler.wrap_s, sampler.wrap_t) == ("repeat", "mirror")
    finally:
        textures.close()


@pytest.mark.gpu
@pytest.mark.subprocess_sim
def test_rank_one_movies_preserve_outcomes_padding_and_pages_on_resume(
    tmp_path: Path,
) -> None:
    fixtures = files("embodichain.extensions.benchmarks.grasp_pose_generator")
    block = yaml.safe_load((fixtures / "block.yaml").read_text())
    miss, _, centered = (fixtures / "candidates.jsonl").read_text().splitlines()
    inputs = {"miss": [miss, centered], "empty": [], "centered": [centered, miss]}
    for name, poses in inputs.items():
        (tmp_path / f"{name}.jsonl").write_text("\n".join(poses))

    suite = tmp_path / "suite.yaml"
    suite.write_text(
        yaml.safe_dump(
            {
                "objects": [
                    {"id": name, "category": "block", "rigid": block["rigid"]}
                    for name in inputs
                ],
                "grippers": [block["gripper"]],
                "algorithms": {"frozen": "{object}.jsonl"},
            }
        )
    )
    out = tmp_path / "recording"
    command = [
        sys.executable,
        "-m",
        "embodichain",
        "benchmark",
        "grasp-pose-generator",
        "run",
        "--suite",
        str(suite),
        "--grid",
        "2",
        "--record-grid",
        "--headless",
        "--output",
        str(out),
    ]
    subprocess.run([*command, "--grid-pages", "1"], check=True, timeout=240)
    preview = json.loads((out / "recording.json").read_text())
    assert preview["complete"] and preview["dataset_cases"] == 3
    assert preview["selected_cases"] == 2
    (first_page,) = preview["pages"]
    first_clip = out / first_page["video"]
    written = first_clip.stat().st_mtime_ns

    # Extending a recording reuses the finished page and appends the partial last grid.
    subprocess.run([*command, "--resume"], check=True, timeout=240)
    summary = json.loads((out / "recording.json").read_text())
    assert summary["complete"]
    assert summary["physical_trials"] == 2 and summary["no_candidate_cases"] == 1
    first, second = summary["pages"]
    assert first_clip == out / first["video"]
    assert first_clip.stat().st_mtime_ns == written
    assert summary["selected_cases"] == 3
    assert [[cell["object"] for cell in page["cells"]] for page in (first, second)] == [
        ["miss", "empty"],
        ["centered"],
    ]
    missed, empty = first["cells"]
    (grasped,) = second["cells"]
    assert missed["trial"]["rank"] == 1 and missed["trial"]["failure_stage"] == "lift"
    assert not missed["trial"]["success"]
    assert empty["status"] == "no_candidate" and empty["trial"] is None
    assert grasped["trial"]["rank"] == 1 and grasped["trial"]["success"]
    assert (grasped["row"], grasped["column"]) == (0, 0)
    assert summary["video"] == "mosaic.mp4"
    video = cv2.VideoCapture(str(out / "mosaic.mp4"))
    try:
        assert video.isOpened()
        assert video.get(cv2.CAP_PROP_FPS) == pytest.approx(25)
        frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        assert frames == summary["frames"]
        assert frames == first["frames"] + second["frames"] and second["frames"] > 1
        # The second page has one real cell in the upper left of a 2 x 2 square.
        video.set(cv2.CAP_PROP_POS_FRAMES, first["frames"])
        ok, frame = video.read()
        assert ok and frame.shape == (128, 128, 3)
        assert frame[4:60, 4:60].std() > 3
        assert frame[4:60, 68:124].max() <= 5
        assert frame[68:124, 4:124].max() <= 5
        video.set(cv2.CAP_PROP_POS_FRAMES, frames - 1)
        ok, held = video.read()
        assert ok
        # The lifted block and gripper move in the occupied cell during the trial.
        assert cv2.absdiff(frame[:64, :64], held[:64, :64]).mean() > 1
    finally:
        video.release()
