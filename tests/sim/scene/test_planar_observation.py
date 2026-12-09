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

"""Native planar observations preserve silhouettes, gaps and exact owners."""

from __future__ import annotations

from types import SimpleNamespace
from pathlib import Path
import json

import numpy as np
import pytest
from shapely.geometry import box
import torch
import trimesh

from embodichain.compute.geometry.landing import (
    planar_floor_region,
    select_container_landing,
)
from embodichain.lab.sim.scene.planar_observation import NativePlanarPlacement


def _native(mesh, count=1):
    vertices = torch.tensor(mesh.vertices.copy()).float()[None].repeat(count, 1, 1)
    faces = torch.tensor(mesh.faces.copy()).long()[None].repeat(count, 1, 1)
    return SimpleNamespace(
        get_vertices=lambda **kw: vertices.clone(), get_triangles=lambda: faces.clone()
    )


def _u_mesh(x, y):
    vertices = np.array([(a, b, 0.0) for b in y for a in x])
    faces = []
    for row, column in ((0, 0), (0, 1), (0, 2), (1, 0), (1, 2)):
        first = row * 4 + column
        faces.extend(((first, first + 1, first + 5), (first, first + 5, first + 4)))
    return trimesh.Trimesh(vertices, faces, process=False)


def test_triangle_silhouette_preserves_a_payload_concavity():
    # Migrated source regression: a smaller U fits; its convex hull crosses the notch.
    natives = {
        "floor": _native(_u_mesh((-0.3, -0.1, 0.1, 0.3), (-0.3, -0.1, 0.3))),
        "object": _native(_u_mesh((-0.25, -0.13, 0.13, 0.25), (-0.25, -0.13, 0.25))),
    }
    observer = NativePlanarPlacement(
        SimpleNamespace(get_rigid_object=natives.get), "object", "floor", batch_size=1
    )
    pose = torch.eye(4)[None]
    assert observer.measure(pose, pose)["full_footprint_inside"] == [False]
    exact = observer.measure(pose, pose, exact_silhouette=True)
    assert exact["full_footprint_inside"] == [True]
    assert exact["outside_floor_area_m2"] == [0.0]
    assert exact["support_gap_m"] == [0.0]
    assert exact["footprint_kind"] == "native_triangle_projection/v1"
    assert "accepted" not in exact


def test_native_ownership_batch_and_measured_gaps_are_preserved():
    natives = {
        "floor": _native(trimesh.creation.box(extents=(1, 1, 0.1)), 2),
        "object": _native(trimesh.creation.box(extents=(0.1, 0.1, 0.1)), 2),
    }
    observer = NativePlanarPlacement(
        SimpleNamespace(get_rigid_object=natives.get), "object", "floor", batch_size=2
    )
    ref = torch.eye(4)[None].repeat(2, 1, 1)
    obj = ref.clone()
    obj[:, 2, 3] = torch.tensor([0.11, 0.08])
    measured = observer.measure(obj, ref, exact_silhouette=True)
    assert measured["full_footprint_inside"] == [True, True]
    assert measured["support_gap_m"] == pytest.approx([0.01, -0.02], abs=1e-7)
    # A row outside the support is still an acquired geometric observation.
    obj[1, 0, 3] = 2
    assert observer.measure(obj, ref)["full_footprint_inside"] == [True, False]
    natives["object"] = _native(trimesh.creation.box(extents=(0.1, 0.1, 0.1)), 2)
    with pytest.raises(ValueError, match="native bindings"):
        observer.measure(obj, ref)


@pytest.mark.parametrize("damage", ["scale", "reflection", "tilt"])
def test_invalid_or_unqualified_reference_is_unavailable(damage):
    natives = {
        "floor": _native(trimesh.creation.box()),
        "object": _native(trimesh.creation.box()),
    }
    observer = NativePlanarPlacement(
        SimpleNamespace(get_rigid_object=natives.get), "object", "floor", batch_size=1
    )
    pose = torch.eye(4)[None]
    ref = pose.clone()
    if damage == "scale":
        ref[0, 0, 0] = 2
    elif damage == "reflection":
        ref[0, 0, 0] = -1
    else:
        ref[0, :3, :3] = torch.tensor(
            [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]
        )
    with pytest.raises(ValueError):
        observer.measure(pose, ref)


def test_arm_side_landing_preserves_margin_and_payload_height():
    reference = trimesh.creation.box(extents=(1, 1, 0.1))
    payload = trimesh.creation.box(extents=(0.1, 0.1, 0.2))
    landing = select_container_landing(
        reference, payload.vertices, np.array([2.0, 0.0, 0.0])
    )
    assert landing == pytest.approx((0.43, 0.0, 0.151))
    floor, height = planar_floor_region(reference)
    assert floor.area == pytest.approx(1.0)
    assert height == pytest.approx(0.05)


def test_landing_is_chosen_inside_a_requested_region():
    reference = trimesh.creation.box(extents=(1, 1, 0.1))
    payload = trimesh.creation.box(extents=(0.1, 0.1, 0.2))
    arm = np.array([2.0, 0.0, 0.0])
    # Without a region the landing is the free point nearest the arm side.
    assert select_container_landing(reference, payload.vertices, arm)[0] > 0.4
    landing = select_container_landing(
        reference, payload.vertices, arm, within=box(-0.5, -0.5, 0.0, 0.5)
    )
    assert landing == pytest.approx((0.0, 0.0, 0.151))
    with pytest.raises(ValueError, match="no remaining landing space"):
        select_container_landing(
            reference, payload.vertices, arm, within=box(2.0, 2.0, 3.0, 3.0)
        )


def test_a_floor_split_into_near_coplanar_pieces_is_measured_whole():
    # Five strips 1 mm apart in height, as a generated mesh splits one flat
    # floor; none alone covers a quarter of the footprint. A ledge 1 cm up
    # beside them is not part of the floor.
    pieces = [
        trimesh.creation.box(
            extents=(0.3, 0.08, 0.01),
            transform=trimesh.transformations.translation_matrix(
                (0.0, -0.16 + 0.08 * index, 0.001 * (index % 2))
            ),
        )
        for index in range(5)
    ]
    ledge = trimesh.creation.box(
        extents=(0.3, 0.08, 0.01),
        transform=trimesh.transformations.translation_matrix((0.0, 0.24, 0.01)),
    )
    floor = trimesh.util.concatenate([*pieces, ledge])

    assert planar_floor_region(floor) is None
    region, height = planar_floor_region(floor, height_tolerance=0.002)
    assert region.area == pytest.approx(0.3 * 0.4)
    assert region.bounds == pytest.approx((-0.15, -0.2, 0.15, 0.2))
    assert height == pytest.approx(0.006)


def test_objects_sharing_a_floor_leave_each_other_the_largest_margin():
    tray = trimesh.creation.box(extents=(0.14, 0.10, 0.02))
    cube = trimesh.creation.box(extents=(0.04, 0.04, 0.04)).vertices
    radius = float(np.linalg.norm(cube[:, :2], axis=1).max())
    arm = np.zeros(3)

    # One at a time, the first cube takes the middle and the second has no room.
    first = select_container_landing(tray, cube, arm)
    with pytest.raises(ValueError, match="no remaining landing space"):
        select_container_landing(tray, cube, arm, occupied=[(*first[:2], radius)])

    # Chosen with room for the second, the cubes sit in opposite corners: 2 cm
    # does not fit, and both keep the largest margin that does, about 1.6 cm.
    first = select_container_landing(tray, cube, arm, companions=[cube])
    second = select_container_landing(
        tray, cube, arm, occupied=[(*first[:2], radius)], companions=[]
    )
    # Wall gaps of each 4 cm cube in the 14 x 10 cm tray, then their own gap.
    gaps = [
        *(0.05 - abs(x) for x, _, _ in (first, second)),
        *(0.03 - abs(y) for _, y, _ in (first, second)),
        np.hypot(first[0] - second[0], first[1] - second[1]) - 2 * radius,
    ]
    assert 0.014 <= min(gaps) < 0.02
    assert first[2] == second[2] == pytest.approx(0.031)


def test_floor_under_a_handle_is_not_a_landing():
    # A 20 x 12 cm tray with a 2 cm wide handle bar 10 cm over its middle.
    floor = trimesh.creation.box(
        extents=(0.20, 0.12, 0.01),
        transform=trimesh.transformations.translation_matrix((0.0, 0.0, 0.005)),
    )
    handle = trimesh.creation.box(
        extents=(0.02, 0.12, 0.01),
        transform=trimesh.transformations.translation_matrix((0.0, 0.0, 0.105)),
    )
    tray = trimesh.util.concatenate([floor, handle])
    cube = trimesh.creation.box(extents=(0.04, 0.04, 0.04)).vertices
    arm = np.zeros(3)

    assert select_container_landing(tray, cube, arm)[:2] == pytest.approx((0, 0))
    x, y, height = select_container_landing(tray, cube, arm, clear_above=0.02)
    # 2 cm from the floor under the handle, which ends at |x| = 1 cm.
    assert (abs(x), y) == pytest.approx((0.05, 0.0), abs=1e-6)
    assert height == pytest.approx(0.031)


def test_measurements_equal_frozen_b0_rows_and_transformed_frames():
    reference = json.loads(
        (Path(__file__).parent / "fixtures/planar_placement_b0.json").read_text()
    )
    assert reference["source_commit"] == "89d0b64194aaada87bf2cf81ebb78aa8026d320c"
    natives = {
        name: _native(
            trimesh.Trimesh(values["vertices"], values["faces"], process=False), 2
        )
        for name, values in reference["meshes"].items()
    }
    observer = NativePlanarPlacement(
        SimpleNamespace(get_rigid_object=natives.get), "object", "floor", batch_size=2
    )
    for case in reference["cases"]:
        measured = observer.measure(
            torch.tensor(case["object_pose"]),
            torch.tensor(case["reference_pose"]),
            exact_silhouette=case["exact_silhouette"],
        )
        expected = dict(case["measurements"])
        support = expected.pop("support_tolerance_m")
        penetration = expected.pop("penetration_tolerance_m")
        assert measured == expected, case["name"]
        # Applying the source acceptance thresholds stays a caller decision.
        assert [
            inside and -penetration <= gap <= support
            for inside, gap in zip(
                measured["full_footprint_inside"],
                measured["support_gap_m"],
                strict=True,
            )
        ] == case["accepted"]
