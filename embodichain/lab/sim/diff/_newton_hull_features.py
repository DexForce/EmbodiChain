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

"""Recover a sphere–hull contact feature from Newton's point–hull GJK query."""

from __future__ import annotations

from typing import TYPE_CHECKING

import warp as wp

from newton._src.geometry.simplex_solver import create_solve_closest_distance
from newton._src.geometry.support_function import (
    GenericShapeData,
    _support_map_convex_mesh_exhaustive,
    pack_mesh_ptr,
    unpack_mesh_ptr,
)

from ._newton_contacts import _HULL, _SPHERE, _body_pose

if TYPE_CHECKING:
    import newton

__all__: list[str] = []

# The 30-iteration distance solver can issue two queries in a near-origin iteration.
_MAX_SUPPORTS = 64


@wp.struct
class _SupportCapture:
    points: wp.array2d[wp.vec3]
    count: wp.array[int]
    row: int


@wp.func
def _record_support(
    geometry: GenericShapeData, direction: wp.vec3, capture: _SupportCapture
) -> wp.vec3:
    if geometry.shape_type != _HULL:
        return wp.vec3(0.0)
    point = _support_map_convex_mesh_exhaustive(geometry, direction)
    count = capture.count[capture.row]
    if count < capture.points.shape[1]:
        capture.points[capture.row, count] = point
        capture.count[capture.row] = count + 1
    return point


_gjk = create_solve_closest_distance(_record_support).core


@wp.func
def _support_plane_basis(
    closest: wp.vec3,
    normal: wp.vec3,
    center: wp.vec3,
    capture: _SupportCapture,
    geometry: GenericShapeData,
) -> tuple[wp.vec3, wp.vec3, wp.vec3, bool]:
    # A face may contain several simplex triangles. Use the affine span of
    # the queried supports on GJK's final support plane, independent of the
    # triangulation diagonal.
    tolerance = 1.0e-5 * wp.max(1.0, wp.length(closest))
    origin = wp.vec3(0.0)
    first = wp.vec3(0.0)
    second = wp.vec3(0.0)
    found = bool(False)
    longest = float(0.0)
    for i in range(capture.count[capture.row]):
        candidate = capture.points[capture.row, i]
        if wp.abs(wp.dot(candidate - closest, normal)) > tolerance:
            continue
        if not found:
            origin = candidate
            found = True
        delta = candidate - origin
        length_sq = wp.length_sq(delta)
        if length_sq > longest:
            first = delta
            longest = length_sq
    if not found:
        return origin, first, second, False
    mesh = wp.mesh_get(unpack_mesh_ptr(geometry.auxiliary))
    # On a symmetry line GJK can terminate with a vertex or an edge along a
    # face diagonal. Recover additional directions of that same support plane.
    if longest <= tolerance * tolerance:
        for i in range(mesh.points.shape[0]):
            delta = wp.cw_mul(mesh.points[i], geometry.scale) - origin
            length_sq = wp.length_sq(delta)
            if wp.abs(wp.dot(delta, normal)) <= tolerance and length_sq > longest:
                first = delta
                longest = length_sq
    if longest > tolerance * tolerance:
        first = first / wp.sqrt(longest)
        widest = float(0.0)
        for i in range(capture.count[capture.row]):
            delta = capture.points[capture.row, i] - origin
            if wp.abs(wp.dot(delta, normal)) > tolerance:
                continue
            perpendicular = delta - wp.dot(delta, first) * first
            width_sq = wp.length_sq(perpendicular)
            if width_sq > widest:
                second = perpendicular
                widest = width_sq
        if widest <= tolerance * tolerance:
            for i in range(mesh.points.shape[0]):
                delta = wp.cw_mul(mesh.points[i], geometry.scale) - origin
                if wp.abs(wp.dot(delta, normal)) > tolerance:
                    continue
                perpendicular = delta - wp.dot(delta, first) * first
                width_sq = wp.length_sq(perpendicular)
                if width_sq > widest:
                    second = perpendicular
                    widest = width_sq
        if widest > tolerance * tolerance:
            second = second / wp.sqrt(widest)
        else:
            second = wp.vec3(0.0)
    else:
        first = wp.vec3(0.0)
    delta = center - origin
    reconstructed = (
        origin + wp.dot(delta, first) * first + wp.dot(delta, second) * second
    )
    valid = wp.length_sq(reconstructed - closest) <= 4.0 * tolerance * tolerance
    return origin, first, second, valid


@wp.kernel(enable_backward=False)
def _select_hull_features(
    body_q: wp.array[wp.transform],
    pairs: wp.array[wp.vec2i],
    shape_type: wp.array[int],
    shape_body: wp.array[int],
    shape_transform: wp.array[wp.transform],
    shape_scale: wp.array[wp.vec3],
    shape_source_ptr: wp.array[wp.uint64],
    samples: wp.array2d[wp.vec3],
    counts: wp.array[int],
    feature: wp.array2d[wp.vec3],
    valid: wp.array[int],
):
    row = wp.tid()
    a, b = pairs[row][0], pairs[row][1]
    if a < 0 or b < 0 or a >= shape_type.shape[0] or b >= shape_type.shape[0]:
        return
    sphere, hull = a, b
    if shape_type[a] == _HULL:
        sphere, hull = b, a
    if shape_type[sphere] != _SPHERE or shape_type[hull] != _HULL:
        return
    sphere_q = wp.transform_multiply(
        _body_pose(body_q, shape_body[sphere]), shape_transform[sphere]
    )
    hull_q = wp.transform_multiply(
        _body_pose(body_q, shape_body[hull]), shape_transform[hull]
    )
    center = wp.transform_point(
        wp.transform_inverse(hull_q), wp.transform_get_translation(sphere_q)
    )

    hull_data = GenericShapeData()
    hull_data.shape_type = _HULL
    hull_data.scale = shape_scale[hull]
    hull_data.auxiliary = pack_mesh_ptr(shape_source_ptr[hull])
    point_data = GenericShapeData()
    point_data.shape_type = _SPHERE
    point_data.scale = wp.vec3(0.0)

    capture = _SupportCapture()
    capture.points = samples
    capture.count = counts
    capture.row = row
    separated, closest, point, normal, distance = _gjk(
        hull_data, point_data, wp.quat_identity(), center, 0.0, capture
    )
    if not separated or distance <= 1.0e-5:
        return
    origin, first, second, usable = _support_plane_basis(
        closest, normal, center, capture, hull_data
    )
    if usable:
        feature[row, 0] = origin
        feature[row, 1] = first
        feature[row, 2] = second
        valid[row] = 1


def _select_features(
    model: newton.Model, body_q: wp.array, pairs: wp.array
) -> tuple[wp.array, wp.array]:
    rows = len(pairs)
    features = wp.zeros((rows, 3), dtype=wp.vec3, device=model.device)
    valid = wp.zeros(rows, dtype=int, device=model.device)
    if rows:
        wp.launch(
            _select_hull_features,
            dim=rows,
            inputs=[
                body_q,
                pairs,
                model.shape_type,
                model.shape_body,
                model.shape_transform,
                model.shape_scale,
                model.shape_source_ptr,
                wp.empty((rows, _MAX_SUPPORTS), dtype=wp.vec3, device=model.device),
                wp.zeros(rows, dtype=int, device=model.device),
            ],
            outputs=[features, valid],
            device=model.device,
            record_tape=False,
        )
    return features, valid
