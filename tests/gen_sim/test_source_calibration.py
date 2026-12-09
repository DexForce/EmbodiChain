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

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import pytest
from scipy.spatial import ConvexHull
import trimesh
import yaml

from embodichain.gen_sim._source_calibration import (
    _Camera,
    calibrate_scene,
    load_source_calibration,
)

_CALIBRATION = {
    "schema_version": "embodichain.gensim-source-calibration/v1",
    "image_size": [320, 240],
    "camera": {
        "position": [-0.032, -0.45, 1.35],
        "forward": [0.0, 0.6, -0.8],
        "left": [-1.0, 0.0, 0.0],
        "fovy_deg": 37.0,
    },
    "table": {
        "center_xy": [0.0, 0.0],
        "size_xy": [1.2, 0.7],
        "surface_z": 0.74,
        "thickness": 0.05,
    },
    "scene_yaw_deg": 180.0,
}


def test_projection_matches_a_known_robotwin_object() -> None:
    # RoboTwin beat_block_hammer places the hammer at (0, -0.06, 0.783); its
    # head-camera frame shows the hammer centred near pixel (176, 132).
    pixels, depth = _Camera(_CALIBRATION).project(np.array([[0.0, -0.06, 0.783]]))
    assert depth[0] > 0
    assert pixels[0] == pytest.approx([176.7, 134.6], abs=1.0)


def test_generated_scene_is_rescaled_onto_the_calibrated_tabletop(
    tmp_path: Path,
) -> None:
    calibration_path = tmp_path / "calibration.json"
    calibration_path.write_text(json.dumps(_CALIBRATION))
    calibration = load_source_calibration(calibration_path)
    export, masks = tmp_path / "export", tmp_path / "masks"
    export.mkdir()
    masks.mkdir()
    # The generated scene is three times too large, as a close-up photograph yields.
    trimesh.creation.box(extents=[0.15, 0.15, 0.15]).export(export / "cube.glb")
    trimesh.creation.box(extents=[2.0, 0.1, 1.6]).export(export / "table.glb")
    # Ground truth: a 0.05 m cube resting on the tabletop at (0.1, -0.05).
    truth = trimesh.creation.box(extents=[0.05, 0.05, 0.05]).vertices
    truth = truth + np.array([0.1, -0.05, 0.74 + 0.025 + 0.001])
    pixels, _ = _Camera(calibration).project(truth)
    mask = Image.new("L", (320, 240), 0)
    ImageDraw.Draw(mask).rectangle(
        [*np.floor(pixels.min(axis=0)), *np.ceil(pixels.max(axis=0)) - 1], fill=255
    )
    mask.save(masks / "cube_001_mask.png")
    data = {
        "format": "embodichain.scene-export/v1",
        "background": [
            {
                "uid": "table",
                "shape": {"fpath": "table.glb"},
                "init_rot": [0, 0, 180],
                "max_convex_hull_num": 16,
            }
        ],
        "rigid_object": [
            {
                "uid": "cube_001",
                "shape": {"fpath": "cube.glb"},
                "init_pos": [0.5, 0.5, 0.5],
                "init_rot": [0, 0, 180],
                "attrs": {"mass_props": {"mass": 2.7}},
            }
        ],
    }

    result, report = calibrate_scene(data, export, masks, calibration)

    (fit,) = report["objects"]
    assert fit["scale"] == pytest.approx(1 / 3, rel=0.03)
    assert fit["center_error_px"] < 1.0
    cube = result["rigid_object"][0]
    assert cube["init_pos"] == pytest.approx([0.1, -0.05, 0.766], abs=0.01)
    assert cube["init_rot"] == pytest.approx([0, 0, 0], abs=1e-6)
    # The mass was estimated for the generated cube; a third of the size keeps
    # its density at a twenty-seventh of the mass.
    assert cube["attrs"]["mass_props"]["mass"] == pytest.approx(2.7 * fit["scale"] ** 3)
    assert data["rigid_object"][0]["attrs"]["mass_props"]["mass"] == 2.7
    table = result["background"][0]
    # Z-up (x, y, z) extents (2.0, 1.6, 0.1) become (1.2, 0.7, 0.05); body_scale
    # is authored in the Y-up axes (x, height, depth).
    assert table["body_scale"] == pytest.approx([0.6, 0.5, 0.4375])
    assert table["init_pos"] == pytest.approx([0.0, 0.0, 0.715])
    # V-HACD keeps the collision surface on the calibrated tabletop height and
    # leaves the table its own hull budget.
    collision = table["shape"]["collision"]
    assert collision["approximation"] == "convex_decomposition"
    assert (collision["max_hulls"], collision["acd_method"]) == (16, "vhacd")
    assert data["rigid_object"][0]["init_pos"] == [0.5, 0.5, 0.5]
    # Deployments are written as YAML; numpy scalars must not leak into them.
    yaml.safe_dump(result)


def _scene_of_boxes(
    tmp_path: Path, generated: dict[str, list[float]], truth: dict[str, list[float]]
) -> tuple[dict, Path, Path]:
    """Write boxes generated three times too large and the masks of their truths.

    ``generated`` maps uid to GLB extents (x, height, depth). ``truth`` maps
    uid to world extents (x, y, z) of the box photographed at (0.1 * index, -0.05).
    """
    export, masks = tmp_path / "export", tmp_path / "masks"
    export.mkdir()
    masks.mkdir()
    trimesh.creation.box(extents=[2.0, 0.1, 1.6]).export(export / "table.glb")
    camera = _Camera(_CALIBRATION)
    entries = []
    for index, (uid, extents) in enumerate(generated.items()):
        trimesh.creation.box(extents=extents).export(export / f"{uid}.glb")
        size = np.asarray(truth[uid])
        corners = trimesh.creation.box(extents=size).vertices + np.array(
            [-0.2 + 0.3 * index, -0.05, 0.74 + size[2] / 2 + 0.001]
        )
        pixels, _ = camera.project(corners)
        mask = Image.new("L", (320, 240), 0)
        ImageDraw.Draw(mask).polygon(
            [tuple(p) for p in pixels[ConvexHull(pixels).vertices]], fill=255
        )
        mask.save(masks / f"{uid}_mask.png")
        entries.append(
            {"uid": uid, "shape": {"fpath": f"{uid}.glb"}, "init_rot": [0, 0, 180]}
        )
    data = {
        "format": "embodichain.scene-export/v1",
        "background": [
            {"uid": "table", "shape": {"fpath": "table.glb"}, "init_rot": [0, 0, 180]}
        ],
        "rigid_object": entries,
    }
    return data, export, masks


def test_an_object_generated_at_the_wrong_heading_is_turned_to_its_mask(
    tmp_path: Path,
) -> None:
    # Photographed lying away from the camera, generated lying across it.
    data, export, masks = _scene_of_boxes(
        tmp_path, {"bar": [0.6, 0.15, 0.15]}, {"bar": [0.05, 0.2, 0.05]}
    )

    result, report = calibrate_scene(data, export, masks, _CALIBRATION)

    (fit,) = report["objects"]
    # Without the turn the wide box is squeezed into the tall mask at a
    # fraction of its size; turned, it keeps the scene's one-third scale.
    assert fit["heading_offset_deg"] in (90.0, 270.0)
    assert fit["matches_mask"] is True
    assert fit["scale"] == pytest.approx(1 / 3, rel=0.05)
    assert abs(result["rigid_object"][0]["init_rot"][2]) == pytest.approx(90, abs=1e-6)
    yaml.safe_dump(report)


def test_an_object_no_heading_matches_is_reported(tmp_path: Path) -> None:
    # The post was generated standing but photographed lying across the view:
    # no turn about the vertical reproduces its mask.
    data, export, masks = _scene_of_boxes(
        tmp_path,
        {"cube": [0.15, 0.15, 0.15], "post": [0.15, 0.6, 0.15]},
        {"cube": [0.05, 0.05, 0.05], "post": [0.2, 0.05, 0.05]},
    )

    with pytest.warns(RuntimeWarning, match="cannot reproduce the mask of 'post'"):
        _, report = calibrate_scene(data, export, masks, _CALIBRATION)

    cube, post = report["objects"]
    assert (cube["heading_offset_deg"], cube["matches_mask"]) == (0.0, True)
    # The generated heading is kept and the fit is flagged, not trusted.
    assert (post["heading_offset_deg"], post["matches_mask"]) == (0.0, False)


def test_calibration_requires_a_mask_for_every_object(tmp_path: Path) -> None:
    trimesh.creation.box(extents=[1, 0.1, 1]).export(tmp_path / "table.glb")
    trimesh.creation.box(extents=[0.1, 0.1, 0.1]).export(tmp_path / "cube.glb")
    data = {
        "background": [{"uid": "table", "shape": {"fpath": "table.glb"}}],
        "rigid_object": [{"uid": "cube_001", "shape": {"fpath": "cube.glb"}}],
    }
    with pytest.raises(ValueError, match="No image mask"):
        calibrate_scene(data, tmp_path, tmp_path, _CALIBRATION)


def test_floor_object_without_a_mask_keeps_its_size_and_place_beside_the_table(
    tmp_path: Path,
) -> None:
    trimesh.creation.box(extents=[2.0, 0.1, 1.6]).export(tmp_path / "table.glb")
    trimesh.creation.box(extents=[0.2, 0.4, 0.2]).export(tmp_path / "bin.glb")
    # The generated 2.0 x 1.6 m table stands at the origin; a 40 cm bin stands
    # on the floor 20 cm beyond its +X edge. It has no mask.
    data = {
        "background": [
            {"uid": "table", "shape": {"fpath": "table.glb"}, "init_rot": [0, 0, 180]}
        ],
        "rigid_object": [
            {
                "uid": "dustbin",
                "shape": {"fpath": "bin.glb"},
                "init_pos": [1.3, 0.2, 0.2],
                "init_rot": [0, 0, 180],
                "placement_support": "floor",
            }
        ],
    }

    result, report = calibrate_scene(data, tmp_path, tmp_path, _CALIBRATION)

    # The scene turns 180 degrees onto the 1.2 x 0.7 m tabletop. The bin stays
    # 20 cm beyond the same edge, now at x = -0.6, at the same fraction of the
    # table depth, and on the ground plane.
    (bin_entry,) = result["rigid_object"]
    assert bin_entry["init_pos"] == pytest.approx([-0.9, -0.0875, 0.201])
    assert bin_entry["init_rot"] == pytest.approx([0, 0, 0], abs=1e-6)
    assert "body_scale" not in bin_entry
    assert report["objects"] == [
        {"uid": "dustbin", "position": bin_entry["init_pos"], "scale": 1.0}
    ]
    yaml.safe_dump(result)


def test_floor_object_is_fitted_to_the_mask_sides_the_image_border_leaves(
    tmp_path: Path,
) -> None:
    # At the 1280 x 960 of a source frame, a mask's whole-pixel edges move a
    # fit through three sides by well under a percent.
    calibration = {**_CALIBRATION, "image_size": [1280, 960]}
    camera = _Camera(calibration)
    trimesh.creation.box(extents=[2.0, 0.1, 1.6]).export(tmp_path / "table.glb")
    # Both bins are generated twice too large, 50 cm beyond the table's edge.
    trimesh.creation.box(extents=[0.6, 1.0, 0.6]).export(tmp_path / "bin.glb")
    entries = []
    # Photographed: a 30 x 30 x 50 cm bin turned 45 degrees, whose left side
    # the image border cuts off together with its highest corner, and one so
    # near the camera that the border cuts its bottom too.
    for uid, centre, turn in (
        ("bin", (-0.7, 0.3), 45.0),
        ("near_bin", (-0.65, 0.05), 0.0),
    ):
        corners = trimesh.creation.box(extents=[0.3, 0.3, 0.5]).vertices
        c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
        corners = corners @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T
        pixels, _ = camera.project(corners + np.array([*centre, 0.251]))
        if uid == "bin":
            assert pixels[np.argmin(pixels[:, 1]), 0] < 0
        mask = Image.new("L", (1280, 960), 0)
        ImageDraw.Draw(mask).polygon(
            [tuple(p) for p in pixels[ConvexHull(pixels).vertices]], fill=255
        )
        mask.save(tmp_path / f"{uid}_mask.png")
        entries.append(
            {
                "uid": uid,
                "shape": {"fpath": "bin.glb"},
                "init_pos": [1.5, -0.4, 0.5],
                "init_rot": [0, 0, 180 + turn],
                "placement_support": "floor",
                "attrs": {"mass_props": {"mass": 8.0}},
            }
        )
    data = {
        "background": [
            {"uid": "table", "shape": {"fpath": "table.glb"}, "init_rot": [0, 0, 180]}
        ],
        "rigid_object": entries,
    }

    result, report = calibrate_scene(data, tmp_path, tmp_path, calibration)

    fitted, kept = result["rigid_object"]
    fit = report["objects"][0]
    # The three sides inside the image fix its size and place on the ground.
    assert fit["border_sides"] == ["left"]
    assert fit["scale"] == pytest.approx(0.5, rel=0.03)
    assert fitted["init_pos"] == pytest.approx([-0.7, 0.3, 0.251], abs=0.01)
    assert fitted["body_scale"] == pytest.approx([fit["scale"]] * 3)
    assert fitted["attrs"]["mass_props"]["mass"] == pytest.approx(
        8.0 * fit["scale"] ** 3
    )
    # Two sides cannot fix both: the near bin keeps its generated size and
    # stays 50 cm beyond the calibrated table edge at x = -0.6.
    assert report["objects"][1] == {
        "uid": "near_bin",
        "position": kept["init_pos"],
        "scale": 1.0,
    }
    assert kept["init_pos"][0] == pytest.approx(-1.1)
    assert "body_scale" not in kept
    yaml.safe_dump(report)


def test_floor_fit_starts_in_front_of_the_camera_and_rejects_a_mismatch(
    tmp_path: Path,
) -> None:
    calibration = {**_CALIBRATION, "image_size": [1280, 960]}
    camera = _Camera(calibration)
    trimesh.creation.box(extents=[2.0, 0.1, 1.6]).export(tmp_path / "table.glb")
    # Photographed: a 30 x 30 cm bin 1 m tall whose left side the image border
    # cuts off, and a 50 cm bin seen whole.
    for uid, extents, centre in (
        ("tall_bin", [0.3, 0.3, 1.0], [-0.7, 0.2, 0.501]),
        ("board", [0.3, 0.3, 0.5], [-0.3, 0.3, 0.251]),
    ):
        corners = trimesh.creation.box(extents=extents).vertices + centre
        pixels, _ = camera.project(corners)
        mask = Image.new("L", (1280, 960), 0)
        ImageDraw.Draw(mask).polygon(
            [tuple(p) for p in pixels[ConvexHull(pixels).vertices]], fill=255
        )
        mask.save(tmp_path / f"{uid}_mask.png")
    # Generated twice too large, the 2 m bin reaches above the camera, so at
    # its generated size part of it is behind the camera. The whole bin is
    # generated as a flat board.
    trimesh.creation.box(extents=[0.6, 2.0, 0.6]).export(tmp_path / "tall_bin.glb")
    trimesh.creation.box(extents=[1.0, 0.05, 1.0]).export(tmp_path / "board.glb")
    data = {
        "background": [
            {"uid": "table", "shape": {"fpath": "table.glb"}, "init_rot": [0, 0, 180]}
        ],
        "rigid_object": [
            {
                "uid": uid,
                "shape": {"fpath": f"{uid}.glb"},
                "init_pos": [1.5, -0.4, 0.5],
                "init_rot": [0, 0, 180],
                "placement_support": "floor",
            }
            for uid in ("tall_bin", "board")
        ],
    }

    result, report = calibrate_scene(data, tmp_path, tmp_path, calibration)

    fitted, kept = result["rigid_object"]
    assert report["objects"][0]["scale"] == pytest.approx(0.5, rel=0.03)
    assert fitted["init_pos"] == pytest.approx([-0.7, 0.2, 0.501], abs=0.01)
    # No size and place on the ground give the board all four sides of the
    # mask: it keeps its generated size and its place beside the table.
    assert report["objects"][1] == {
        "uid": "board",
        "position": kept["init_pos"],
        "scale": 1.0,
    }
    assert "body_scale" not in kept


def test_floor_object_stands_on_its_lowest_vertex(tmp_path: Path) -> None:
    from embodichain.gen_sim._source_calibration import _world_vertices

    trimesh.creation.box(extents=[2.0, 0.1, 1.6]).export(tmp_path / "table.glb")
    # A dense 40 cm bin with a 3 cm foot made of one bottom vertex that the
    # image-fit sample of 4000 vertices skips.
    bin_mesh = trimesh.creation.box(extents=[0.2, 0.4, 0.2])
    while len(bin_mesh.vertices) <= 8000:
        bin_mesh = bin_mesh.subdivide()
    kept = set(np.linspace(0, len(bin_mesh.vertices) - 1, 4000).astype(int))
    foot = next(
        index
        for index, vertex in enumerate(bin_mesh.vertices)
        if vertex[1] == pytest.approx(-0.2) and index not in kept
    )
    vertices = bin_mesh.vertices.copy()
    vertices[foot, 1] -= 0.03
    trimesh.Trimesh(vertices, bin_mesh.faces, process=False).export(
        tmp_path / "bin.glb"
    )
    entry = {
        "uid": "dustbin",
        "shape": {"fpath": "bin.glb"},
        "init_pos": [1.3, 0.2, 0.2],
        "init_rot": [0, 0, 180],
        "placement_support": "floor",
    }
    sampled = _world_vertices(entry, tmp_path, np.eye(3))
    assert sampled[:, 2].min() == pytest.approx(-0.2)
    data = {
        "background": [
            {"uid": "table", "shape": {"fpath": "table.glb"}, "init_rot": [0, 0, 180]}
        ],
        "rigid_object": [entry],
    }

    result, _ = calibrate_scene(data, tmp_path, tmp_path, _CALIBRATION)

    # The foot, not the sampled bottom, rests 1 mm above the ground plane.
    assert result["rigid_object"][0]["init_pos"][2] == pytest.approx(0.231)


def test_calibration_rejects_off_axis_tables(tmp_path: Path) -> None:
    trimesh.creation.box(extents=[1, 0.1, 1]).export(tmp_path / "table.glb")
    data = {"background": [{"uid": "table", "shape": {"fpath": "table.glb"}}]}
    # A box table yawed by 45 degrees cannot match a world-axis tabletop size.
    with pytest.raises(ValueError, match="aligned with the world axes"):
        calibrate_scene(
            data, tmp_path, tmp_path, {**_CALIBRATION, "scene_yaw_deg": 45.0}
        )


def test_articulation_follows_its_fitted_proxy_at_its_generated_size(
    tmp_path: Path,
) -> None:
    export, masks = tmp_path / "export", tmp_path / "masks"
    export.mkdir()
    masks.mkdir()
    trimesh.creation.box(extents=[2.0, 0.1, 1.6]).export(export / "table.glb")
    # The proxy is a Y-up 0.12 m cube; the asset keeps this size.
    trimesh.creation.box(extents=[0.12, 0.12, 0.12]).export(export / "bell.glb")
    truth = trimesh.creation.box(extents=[0.12, 0.12, 0.12]).vertices
    truth = truth + np.array([-0.2, 0.05, 0.74 + 0.06 + 0.001])
    pixels, _ = _Camera(_CALIBRATION).project(truth)
    mask = Image.new("L", (320, 240), 0)
    ImageDraw.Draw(mask).rectangle(
        [*np.floor(pixels.min(axis=0)), *np.ceil(pixels.max(axis=0)) - 1], fill=255
    )
    mask.save(masks / "bell_mask.png")
    # The generated scene puts the proxy origin at (0.5, 0.5, 1.06) and the USD
    # root 0.06 m below it, on the asset's base.
    root = np.eye(4)
    root[:3, 3] = [0.5, 0.5, 1.0]
    data = {
        "format": "embodichain.scene-export/v1",
        "background": [
            {"uid": "table", "shape": {"fpath": "table.glb"}, "init_rot": [0, 0, 180]}
        ],
        "articulation": [
            {
                "uid": "bell",
                "fpath": "bell.usdc",
                "proxy_glb_fpath": "bell.glb",
                "init_pos": [0.5, 0.5, 1.0],
                "init_rot": [0, 0, 0],
                "proxy_init_pos": [0.5, 0.5, 1.06],
                "init_local_pose": root.tolist(),
            }
        ],
    }

    result, report = calibrate_scene(data, export, masks, _CALIBRATION)
    # An exported null tabletop height is no height.
    data["background"][0]["support_surface_z"] = None
    unknown, _ = calibrate_scene(data, export, masks, _CALIBRATION)
    assert unknown["articulation"] == result["articulation"]

    # A generated tabletop height pins the root to the same height above the
    # calibrated tabletop, whatever the proxy origin is.
    data["background"][0]["support_surface_z"] = 0.99
    raised, _ = calibrate_scene(data, export, masks, _CALIBRATION)
    assert raised["articulation"][0]["init_pos"][2] == pytest.approx(0.75)
    # The height is measured in the table's frame: a table scaled twice as tall
    # and raised 9 cm puts the same 0.45 m reading at 0.99 m in the world.
    data["background"][0].update(
        support_surface_z=0.45, body_scale=[1, 2, 1], init_pos=[0, 0, 0.09]
    )
    scaled, _ = calibrate_scene(data, export, masks, _CALIBRATION)
    assert scaled["articulation"][0]["init_pos"][2] == pytest.approx(0.75)
    for key in ("support_surface_z", "body_scale", "init_pos"):
        del data["background"][0][key]

    bell = result["articulation"][0]
    (fit,) = report["objects"]
    assert fit["scale"] == 1.0
    assert bell["proxy_init_pos"] == pytest.approx([-0.2, 0.05, 0.801], abs=0.01)
    # The root keeps its 0.06 m offset below the proxy and turns with the scene.
    moved = np.asarray(bell["init_local_pose"])
    assert moved[:3, 3] == pytest.approx([-0.2, 0.05, 0.741], abs=0.01)
    assert moved[:3, :3] == pytest.approx(np.diag([-1.0, -1.0, 1.0]), abs=1e-6)
    assert bell["init_pos"] == pytest.approx(moved[:3, 3].tolist())
    assert data["articulation"][0]["init_pos"] == [0.5, 0.5, 1.0]
    yaml.safe_dump(result)


def _outline_mask(path: Path, corners: np.ndarray) -> None:
    """Save the 320 x 240 mask of the projected outline of world points."""
    pixels, _ = _Camera(_CALIBRATION).project(corners)
    mask = Image.new("L", (320, 240), 0)
    ImageDraw.Draw(mask).polygon(
        [tuple(p) for p in pixels[ConvexHull(pixels).vertices]], fill=255
    )
    mask.save(path)


def test_calibration_reads_and_writes_rotations_as_the_simulation_does(
    tmp_path: Path,
) -> None:
    from scipy.spatial.transform import Rotation

    export, masks = tmp_path / "export", tmp_path / "masks"
    export.mkdir()
    masks.mkdir()
    trimesh.creation.box(extents=[2.0, 0.1, 1.6]).export(export / "table.glb")
    # A 20 x 10 x 5 cm box, generated at its photographed size, tilted to
    # intrinsic X-Y-Z angles that an extrinsic reading turns 27 degrees away.
    trimesh.creation.box(extents=[0.2, 0.05, 0.1]).export(export / "box.glb")
    angles = [25.0, 0.0, 65.0]
    turned = Rotation.from_euler("z", 180, degrees=True) * Rotation.from_euler(
        "XYZ", angles, degrees=True
    )
    corners = turned.apply(trimesh.creation.box(extents=[0.2, 0.1, 0.05]).vertices)
    # Photographed on the tabletop: the box as a rigid object, and as the proxy
    # of an articulation whose root is 3 cm along the proxy's own -z.
    for uid, x in (("box", -0.15), ("bell", 0.15)):
        _outline_mask(
            masks / f"{uid}_mask.png",
            corners + [x, -0.05, 0.741 - corners[:, 2].min()],
        )
    proxy = np.eye(4)
    proxy[:3, :3] = Rotation.from_euler("XYZ", angles, degrees=True).as_matrix()
    proxy[:3, 3] = [0.5, 0.5, 1.06]
    below = np.eye(4)
    below[2, 3] = -0.03
    root = proxy @ below
    data = {
        "format": "embodichain.scene-export/v1",
        "background": [
            {"uid": "table", "shape": {"fpath": "table.glb"}, "init_rot": [0, 0, 180]}
        ],
        "rigid_object": [
            {"uid": "box", "shape": {"fpath": "box.glb"}, "init_rot": angles}
        ],
        "articulation": [
            {
                "uid": "bell",
                "fpath": "bell.usdc",
                "proxy_glb_fpath": "box.glb",
                "init_pos": root[:3, 3].tolist(),
                "init_rot": angles,
                "proxy_init_pos": proxy[:3, 3].tolist(),
                "proxy_init_rot": angles,
                "init_local_pose": root.tolist(),
            }
        ],
    }

    result, report = calibrate_scene(data, export, masks, _CALIBRATION)

    (box,), (bell,) = result["rigid_object"], result["articulation"]
    assert report["objects"][0]["heading_offset_deg"] == 0.0
    assert report["objects"][0]["scale"] == pytest.approx(1.0, abs=0.03)
    assert box["init_pos"][:2] == pytest.approx([-0.15, -0.05], abs=0.01)
    assert bell["proxy_init_pos"][:2] == pytest.approx([0.15, -0.05], abs=0.01)
    # Read as the simulation reads them, the written angles are the turned box.
    for written in (box["init_rot"], bell["proxy_init_rot"], bell["init_rot"]):
        error = Rotation.from_euler("XYZ", written, degrees=True) * turned.inv()
        assert error.magnitude() == pytest.approx(0.0, abs=1e-6)
    fitted = np.eye(4)
    fitted[:3, :3] = turned.as_matrix()
    fitted[:3, 3] = bell["proxy_init_pos"]
    assert np.linalg.inv(fitted) @ np.asarray(bell["init_local_pose"]) == (
        pytest.approx(below, abs=1e-6)
    )


def test_articulation_stands_on_the_calibrated_top_of_its_support(
    tmp_path: Path,
) -> None:
    export, masks = tmp_path / "export", tmp_path / "masks"
    export.mkdir()
    masks.mkdir()
    trimesh.creation.box(extents=[2.0, 0.1, 1.6]).export(export / "table.glb")
    # A 30 cm stand, photographed 10 cm tall, carries a 12 cm bell.
    trimesh.creation.box(extents=[0.3, 0.3, 0.3]).export(export / "stand.glb")
    trimesh.creation.box(extents=[0.12, 0.12, 0.12]).export(export / "bell.glb")
    cube = trimesh.creation.box(extents=[1.0, 1.0, 1.0]).vertices
    _outline_mask(masks / "stand_mask.png", cube * 0.1 + [-0.2, 0.05, 0.791])
    _outline_mask(masks / "bell_mask.png", cube * 0.12 + [-0.2, 0.05, 0.902])
    # Generated: the stand's top at 0.35 m, the bell's root on it, 6 cm below
    # its proxy origin.
    root = np.eye(4)
    root[:3, 3] = [0.5, 0.5, 0.35]
    data = {
        "format": "embodichain.scene-export/v1",
        "background": [
            {"uid": "table", "shape": {"fpath": "table.glb"}, "init_rot": [0, 0, 180]}
        ],
        "rigid_object": [
            {
                "uid": "stand",
                "shape": {"fpath": "stand.glb"},
                "init_pos": [0.5, 0.5, 0.2],
                "init_rot": [0, 0, 180],
            }
        ],
        "articulation": [
            {
                "uid": "bell",
                "fpath": "bell.usdc",
                "proxy_glb_fpath": "bell.glb",
                "init_pos": [0.5, 0.5, 0.35],
                "init_rot": [0, 0, 0],
                "proxy_init_pos": [0.5, 0.5, 0.41],
                "init_local_pose": root.tolist(),
            }
        ],
    }
    nodes = [("table", None), ("stand", "table"), ("bell", "stand")]
    (export / "scene_graph.json").write_text(
        json.dumps(
            {
                "nodes": [
                    {"object_id": uid, "parent_id": parent} for uid, parent in nodes
                ]
            }
        )
    )

    result, report = calibrate_scene(data, export, masks, _CALIBRATION)

    # The stand shrinks to 10 cm on the tabletop; the bell stands on its top.
    stand_scale = report["objects"][0]["scale"]
    assert stand_scale == pytest.approx(1 / 3, rel=0.03)
    top = 0.741 + 0.3 * stand_scale
    (bell,) = result["articulation"]
    assert bell["init_pos"][2] == pytest.approx(top, abs=1e-6)
    assert bell["proxy_init_pos"] == pytest.approx([-0.2, 0.05, top + 0.061], abs=0.01)

    # Calibration places articulations only on the table or a rigid object.
    nodes[2] = ("bell", "shelf")
    (export / "scene_graph.json").write_text(
        json.dumps(
            {
                "nodes": [
                    {"object_id": uid, "parent_id": parent} for uid, parent in nodes
                ]
            }
        )
    )
    with pytest.raises(ValueError, match="stands on 'shelf'"):
        calibrate_scene(data, export, masks, _CALIBRATION)


def test_incomplete_calibration_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps({**_CALIBRATION, "table": {}}))
    with pytest.raises(ValueError, match="missing camera, table"):
        load_source_calibration(path)
