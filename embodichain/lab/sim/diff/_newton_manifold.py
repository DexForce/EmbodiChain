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

"""Identify the active features of Newton's emitted convex manifold rows."""

from __future__ import annotations

import math

import torch
import warp as wp
from newton._src.geometry.multicontact import (
    COS_TILT_ANGLE,
    EPS,
    SIN_TILT_ANGLE,
    IncrementalPlaneTracker,
    contact_feature_supports_anchor,
    update_incremental_plane_tracker,
)
from newton._src.geometry.support_function import (
    GenericShapeData,
    _support_map_convex_mesh_exhaustive,
)
from newton._src.math import orthonormal_basis

from ._newton_convex_features import _HULL, _hull, _shape_pose

__all__: list[str] = []

_Points = wp.types.matrix(shape=(5, 3), dtype=wp.float32)


def _multipoint_rows(pairs: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
    """Find repeated pairs independently of contact ordering and padding."""
    key = (pairs[:, 0].long() << 32) | pairs[:, 1].long()
    valid = torch.arange(len(key), device=key.device) < count[0]
    ordered, index = torch.sort(torch.where(valid, key, -1))
    same = ordered[:-1] == ordered[1:]
    repeated = torch.zeros_like(valid)
    repeated[:-1] = same
    repeated[1:] |= same
    return torch.empty_like(valid).scatter_(0, index, repeated).int()


@wp.struct
class _Boundary:
    vertex: bool
    face: wp.vec3
    edge: wp.vec3
    count: int
    samples: _Points


@wp.func
def _boundary(
    shape: GenericShapeData,
    pose: wp.transform,
    witness: wp.vec3,
    normal: wp.vec3,
    tangent: wp.vec3,
    bitangent: wp.vec3,
) -> _Boundary:
    # Match the pentagonal support samples of Newton's build_manifold.
    # Work in shape coordinates so the validation is translation invariant.
    inv = wp.transform_inverse(pose)
    point = wp.transform_point(inv, witness)
    points = _Points()
    result = _Boundary()
    plane = IncrementalPlaneTracker()
    for k in range(5):
        angle = float(k) * wp.static(2.0 * math.pi / 5.0)
        direction = normal * COS_TILT_ANGLE + SIN_TILT_ANGLE * (
            wp.cos(angle) * tangent + wp.sin(angle) * bitangent
        )
        vertex = _support_map_convex_mesh_exhaustive(
            shape, wp.transform_vector(inv, direction)
        )
        unique = bool(True)
        for j in range(result.count):
            if wp.length_sq(points[j] - vertex) <= EPS * EPS:
                unique = False
        if unique:
            points[result.count] = vertex
            plane = update_incremental_plane_tracker(plane, vertex, result.count, True)
            result.count += 1
            if wp.length_sq(point - vertex) <= EPS * EPS:
                result.vertex = True

    if result.count >= 3 and plane.largest_area_sq > 0.0:
        if not contact_feature_supports_anchor(plane, point):
            result.count = 0
            return result
        face = wp.transform_vector(pose, wp.normalize(plane.normal))
        if wp.abs(wp.dot(normal, face)) < COS_TILT_ANGLE:
            result.count = 0
            return result
        result.face = face
    if not result.vertex:
        for k in range(result.count):
            start = points[k]
            delta = points[(k + 1) % result.count] - start
            u = wp.dot(point - start, delta) / wp.max(wp.length_sq(delta), 1.0e-20)
            if (
                u > 0.0
                and u < 1.0
                and wp.length_sq(start + u * delta - point) <= EPS * EPS
            ):
                result.edge = wp.transform_vector(pose, wp.normalize(delta))
    result.samples = points
    return result


@wp.kernel(enable_backward=False)
def _capture_manifold(
    poses: wp.array[wp.transform],
    count: wp.array[int],
    shape_a: wp.array[int],
    shape_b: wp.array[int],
    point_a: wp.array[wp.vec3],
    point_b: wp.array[wp.vec3],
    normal: wp.array[wp.vec3],
    types: wp.array[int],
    bodies: wp.array[int],
    local: wp.array[wp.transform],
    scale: wp.array[wp.vec3],
    mesh: wp.array[wp.uint64],
    multiple: wp.array[int],
    single_method: wp.array[int],
    kind: wp.array[int],
    normal_body: wp.array[int],
    geometry: wp.array2d[wp.vec3],
):
    i = wp.tid()
    if i >= count[0] or multiple[i] == 0:
        return
    a, b = shape_a[i], shape_b[i]
    if a < 0 or b < 0 or a >= types.shape[0] or b >= types.shape[0]:
        return
    if types[a] != _HULL or types[b] != _HULL:
        return
    pose_a = _shape_pose(poses, bodies[a], local[a])
    pose_b = _shape_pose(poses, bodies[b], local[b])
    pa, pb, n = point_a[i], point_b[i], normal[i]
    if wp.length_sq(wp.cross(pb - pa, n)) > EPS * EPS:
        return
    rotation = wp.transform_get_rotation(pose_a)
    t, s = orthonormal_basis(wp.quat_rotate_inv(rotation, n))
    t = wp.quat_rotate(rotation, t)
    s = wp.quat_rotate(rotation, s)
    left = _boundary(_hull(scale[a], mesh[a]), pose_a, pa, n, t, s)
    right = _boundary(_hull(scale[b], mesh[b]), pose_b, pb, -n, -t, -s)
    if left.count < 2 or right.count < 2:
        return

    # Accept only rows whose incident vertex or two intersecting edges
    # reproduce the native witnesses. Parallel faces additionally need
    # the support polygons to identify the two one-sided limiting features.
    err_a = wp.length_sq(wp.cross(n, left.face))
    err_b = wp.length_sq(wp.cross(n, right.face))
    owns_a = wp.length_sq(left.face) > 0.5 and err_a <= 1.0e-8
    owns_b = wp.length_sq(right.face) > 0.5 and err_b <= 1.0e-8
    if not owns_a and not owns_b:
        return
    if left.vertex and right.vertex:
        return
    if left.vertex and wp.abs(wp.dot(right.face, n)) > 0.99:
        kind[i] = 3
        geometry[i, 3] = right.face
    elif right.vertex and wp.abs(wp.dot(left.face, n)) > 0.99:
        kind[i] = 4
        geometry[i, 2] = left.face
    elif wp.abs(wp.dot(wp.cross(left.edge, right.edge), n)) > 1.0e-4:
        kind[i] = 5
        geometry[i, 2] = left.edge
        geometry[i, 3] = right.edge
    else:
        return
    parallel = (
        owns_a and owns_b and wp.length_sq(wp.cross(left.face, right.face)) < 1.0e-12
    )
    if left.count == 2 or right.count == 2:
        # A segment parallel to the incident plane has the same tilt tie.
        segment = wp.transform_vector(pose_a, left.samples[1] - left.samples[0])
        if right.count == 2:
            segment = wp.transform_vector(pose_b, right.samples[1] - right.samples[0])
        parallel = wp.abs(wp.dot(n, wp.normalize(segment))) <= 1.0e-6
    if parallel:
        normal_body[i] = 2
        for k in range(5):
            geometry[i, 5 + k] = wp.transform_point(
                pose_a, left.samples[wp.min(k, left.count - 1)]
            )
            geometry[i, 10 + k] = wp.transform_point(
                pose_b, right.samples[wp.min(k, right.count - 1)]
            )
    elif not owns_a or (owns_b and err_b + 1.0e-12 < err_a):
        normal_body[i] = 1
    geometry[i, 0] = pa
    geometry[i, 1] = pb
    geometry[i, 4] = n
    # A clipped vertex can coincide with the original GJK/MPR anchor.
    # Route the cotangent exactly once.
    single_method[i] = 0
