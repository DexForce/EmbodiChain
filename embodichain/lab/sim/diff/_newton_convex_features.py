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

"""Prototype support-feature capture and replay for selected convex contacts."""

from __future__ import annotations

from inspect import signature

import warp as wp

from newton._src.geometry.mpr import Vert, create_solve_mpr
from newton._src.geometry.simplex_solver import Mat83f, create_solve_closest_distance
from newton._src.geometry.support_function import (
    GenericShapeData,
    _support_map_convex_mesh_exhaustive,
    pack_mesh_ptr,
)

from ._newton_contacts import _HULL, _body_pose

__all__: list[str] = []

if (
    "capture_simplex" not in signature(create_solve_closest_distance).parameters
    or "capture_portal" not in signature(create_solve_mpr).parameters
):
    raise ImportError(
        "The convex-pair prototype requires the optional Newton trace patch."
    )


@wp.struct
class _Feature:
    vertices_a: wp.array2d[wp.vec3]
    vertices_b: wp.array2d[wp.vec3]
    rank: wp.array[int]
    method: wp.array[int]


@wp.struct
class _Trace:
    feature: _Feature
    row: int
    a_to_b: wp.transform


@wp.func
def _support(geometry: GenericShapeData, direction: wp.vec3, trace: _Trace) -> wp.vec3:
    return _support_map_convex_mesh_exhaustive(geometry, direction)


@wp.func
def _store(trace: _Trace, i: int, point_b: wp.vec3, b_to_a: wp.vec3):
    trace.feature.vertices_a[trace.row, i] = point_b + b_to_a
    trace.feature.vertices_b[trace.row, i] = wp.transform_point(trace.a_to_b, point_b)


@wp.func
def _simplex(vertices: Mat83f, weights: wp.vec4, usage: wp.uint32, trace: _Trace):
    count = int(0)
    for i in range(4):
        active = (usage & (wp.uint32(1) << wp.uint32(i))) != wp.uint32(0)
        if active and weights[i] > 1.0e-7:
            if count == 3:
                trace.feature.rank[trace.row] = 0
                return
            _store(trace, count, vertices[2 * i], vertices[2 * i + 1])
            count += 1
    trace.feature.rank[trace.row] = count


@wp.func
def _portal(a: Vert, b: Vert, c: Vert, weights: wp.vec3, trace: _Trace):
    _store(trace, 0, a.B, a.BtoA)
    _store(trace, 1, b.B, b.BtoA)
    _store(trace, 2, c.B, c.BtoA)
    trace.feature.rank[trace.row] = 3


_gjk = create_solve_closest_distance(_support, capture_simplex=_simplex).core
_mpr = create_solve_mpr(_support, capture_portal=_portal).portal_core


@wp.func
def _hull(scale: wp.vec3, mesh: wp.uint64) -> GenericShapeData:
    result = GenericShapeData()
    result.shape_type = _HULL
    result.scale = scale
    result.auxiliary = pack_mesh_ptr(mesh)
    return result


@wp.func
def _shape_pose(
    pose: wp.array[wp.transform], body: int, local: wp.transform
) -> wp.transform:
    return wp.transform_multiply(_body_pose(pose, body), local)


@wp.func
def _regular(feature: _Feature, i: int, relative: wp.transform) -> bool:
    rank = feature.rank[i]
    if rank == 1:
        return True
    v0 = feature.vertices_a[i, 0] - wp.transform_point(
        relative, feature.vertices_b[i, 0]
    )
    v1 = feature.vertices_a[i, 1] - wp.transform_point(
        relative, feature.vertices_b[i, 1]
    )
    e1 = v1 - v0
    length_sq = wp.length_sq(e1)
    if rank == 2:
        return length_sq > 1.0e-12
    v2 = feature.vertices_a[i, 2] - wp.transform_point(
        relative, feature.vertices_b[i, 2]
    )
    e2 = v2 - v0
    area_sq = wp.length_sq(wp.cross(e1, e2))
    return area_sq > wp.max(1.0e-24, 1.0e-8 * length_sq * wp.length_sq(e2))


@wp.kernel(enable_backward=False)
def _capture_features(
    pose: wp.array[wp.transform],
    count: wp.array[int],
    shape_a: wp.array[int],
    shape_b: wp.array[int],
    reference_a: wp.array[wp.vec3],
    reference_b: wp.array[wp.vec3],
    reference_n: wp.array[wp.vec3],
    shape_type: wp.array[int],
    shape_body: wp.array[int],
    shape_transform: wp.array[wp.transform],
    shape_scale: wp.array[wp.vec3],
    shape_mesh: wp.array[wp.uint64],
    feature: _Feature,
):
    i = wp.tid()
    if i >= count[0]:
        return
    a, b = shape_a[i], shape_b[i]
    if a < 0 or b < 0 or a >= shape_type.shape[0] or b >= shape_type.shape[0]:
        return
    if shape_type[a] != _HULL or shape_type[b] != _HULL:
        return

    body_a = _body_pose(pose, shape_body[a])
    body_b = _body_pose(pose, shape_body[b])
    A = wp.transform_multiply(body_a, shape_transform[a])
    B = wp.transform_multiply(body_b, shape_transform[b])
    relative = wp.transform_multiply(wp.transform_inverse(A), B)
    translation = wp.transform_get_translation(relative)
    rotation = wp.transform_get_rotation(relative)
    geom_a, geom_b = _hull(shape_scale[a], shape_mesh[a]), _hull(
        shape_scale[b], shape_mesh[b]
    )
    point_a = wp.transform_point(body_a, reference_a[i])
    point_b = wp.transform_point(body_b, reference_b[i])
    normal = reference_n[i]
    distance = wp.dot(point_b - point_a, normal)
    trace = _Trace()
    trace.feature = feature
    trace.row = i
    trace.a_to_b = wp.transform_inverse(relative)
    code = int(0)

    if distance >= 0.0:
        separated, a_local, b_local, n_local, geometric_gap = _gjk(
            geom_a, geom_b, rotation, translation, 0.0, trace
        )
        if separated and geometric_gap > 1.0e-6 and feature.rank[i] > 0:
            code = 1
    else:
        hit, a_local, b_local, n_local, depth, seed, valid = _mpr(
            geom_a, geom_b, rotation, translation, 0.0, trace, wp.vec3(0.0)
        )
        if hit and valid and depth > 1.0e-6 and feature.rank[i] == 3:
            code = 2

    # A collision pair can produce several manifold rows, and MPR can refine
    # past its initial portal. Apply a trace only to a row it reproduces.
    if code != 0 and _regular(feature, i, relative):
        error_a = wp.length(wp.transform_point(A, a_local) - point_a)
        error_b = wp.length(wp.transform_point(A, b_local) - point_b)
        normal_error = wp.length(wp.transform_vector(A, n_local) - normal)
        if wp.max(error_a, error_b) <= 5.0e-5 and normal_error <= 1.0e-3:
            feature.method[i] = code


@wp.kernel
def _replay_features(
    pose: wp.array[wp.transform],
    shape_a: wp.array[int],
    shape_b: wp.array[int],
    shape_body: wp.array[int],
    shape_transform: wp.array[wp.transform],
    feature: _Feature,
    points_a: wp.array[wp.vec3],
    points_b: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
):
    i = wp.tid()
    if feature.method[i] == 0:
        return
    a, b = shape_a[i], shape_b[i]
    A = _shape_pose(pose, shape_body[a], shape_transform[a])
    B = _shape_pose(pose, shape_body[b], shape_transform[b])
    relative = wp.transform_multiply(wp.transform_inverse(A), B)
    a0 = feature.vertices_a[i, 0]
    b0 = wp.transform_point(relative, feature.vertices_b[i, 0])
    s0 = a0 - b0
    a_contact, b_contact = a0, b0
    normal = wp.vec3(0.0)
    rank = feature.rank[i]
    if rank == 1:
        normal = wp.normalize(-s0)
    elif rank == 2:
        delta_a = feature.vertices_a[i, 1] - a0
        delta_b = wp.transform_point(relative, feature.vertices_b[i, 1]) - b0
        edge = delta_a - delta_b
        u = -wp.dot(s0, edge) / wp.dot(edge, edge)
        a_contact = a0 + u * delta_a
        b_contact = b0 + u * delta_b
        normal = wp.normalize(-(s0 + u * edge))
    else:
        da1 = feature.vertices_a[i, 1] - a0
        da2 = feature.vertices_a[i, 2] - a0
        db1 = wp.transform_point(relative, feature.vertices_b[i, 1]) - b0
        db2 = wp.transform_point(relative, feature.vertices_b[i, 2]) - b0
        e1, e2 = da1 - db1, da2 - db2
        cross = wp.cross(e1, e2)
        inv_area_sq = 1.0 / wp.dot(cross, cross)
        u = wp.dot(wp.cross(e2, s0), cross) * inv_area_sq
        v = wp.dot(wp.cross(s0, e1), cross) * inv_area_sq
        a_contact = a0 + u * da1 + v * da2
        b_contact = b0 + u * db1 + v * db2
        normal = wp.normalize(cross)
        if feature.method[i] == 1 and wp.dot(normal, s0) > 0.0:
            normal = -normal

    points_a[i] = wp.transform_point(A, a_contact)
    points_b[i] = wp.transform_point(A, b_contact)
    normals[i] = wp.transform_vector(A, normal)
