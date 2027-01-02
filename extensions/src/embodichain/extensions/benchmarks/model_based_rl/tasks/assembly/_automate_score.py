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

"""Batched goal-mesh and ten-step trajectory terms for the AutoMate assembly task."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import warp as wp

from embodichain.utils.device_utils import current_warp_stream

__all__ = ["AutoMateScore"]

_Column = wp.types.vector(length=11, dtype=wp.float32)


@wp.kernel(enable_backward=False)
def _surface(
    meshes: wp.array(dtype=wp.uint64),
    points: wp.array2d(dtype=wp.vec3),
    error: wp.array2d(dtype=float),
    normal: wp.array2d(dtype=wp.vec3),
):
    env, sample = wp.tid()
    mesh = meshes[env]
    pos = points[env, sample]
    result = wp.mesh_query_point(mesh, pos, 1.5)
    # The goal is the plug at its assembled pose. Interior samples contribute zero.
    if result.result:
        if result.sign > 0.0:
            delta = pos - wp.mesh_eval_position(mesh, result.face, result.u, result.v)
            error[env, sample] = wp.length(delta)
            normal[env, sample] = wp.normalize(delta)
    else:
        error[env, sample] = 1.5


@wp.kernel(enable_backward=False)
def _align(
    reference: wp.array2d(dtype=wp.vec3),
    previous: wp.array2d(dtype=wp.vec3),
    current: wp.array(dtype=wp.vec3),
    count: int,
    score: wp.array(dtype=float),
    slope: wp.array(dtype=wp.vec3),
):
    # Isaac Lab stores the previous ten fingertip positions detached. Only the
    # last row of the soft-DTW grid therefore contributes a derivative w.r.t.
    # the live position. Propagate that derivative with the forward recurrence.
    env = wp.tid()
    start = wp.int32(0)
    best = wp.float32(1.0e10)
    for j in range(count):
        x = previous[env, 0] - reference[env, j]
        distance = wp.dot(x, x)
        if distance < best:
            best = distance
            start = j
    stop = wp.int32(0)
    nearest = wp.float32(1.0e10)
    for j in range(start, count):
        x = current[env] - reference[env, j]
        distance = wp.dot(x, x)
        if distance < nearest:
            nearest = distance
            stop = j - start
    # A stationary match uses two copies of the start. Otherwise the stop
    # index is exclusive in the upstream implementation.
    width = wp.where(stop == 0, 2, stop)
    cell = _Column()
    for i in range(1, 11):
        cell[i] = 1.0e20
    jac = wp.vec3(0.0)
    for s in range(width):
        point = reference[env, start + wp.where(stop == 0, 0, s)]
        diag = cell[0]
        cell[0] = 1.0e20
        for i in range(1, 11):
            left = cell[i]
            above = cell[i - 1]
            low = wp.min(wp.min(left, above), diag)
            wl = wp.exp((low - left) * 100.0)
            weight = wl + wp.exp((low - above) * 100.0) + wp.exp((low - diag) * 100.0)
            sample = previous[env, i % 10]
            if i == 10:
                sample = current[env]
                jac = jac * (wl / weight) + 2.0 * (sample - point)
            delta = sample - point
            cell[i] = wp.dot(delta, delta) + low - 0.01 * wp.log(weight)
            diag = left
    progress = 1.0 - float(start) / float(count)
    value = wp.tanh(cell[10])
    score[env] = progress * (1.0 - value)
    slope[env] = -progress * (1.0 - value * value) * jac


def _run(
    kernel: wp.Kernel, grid: int | tuple[int, ...], inputs: list, device: torch.device
) -> None:
    stream = current_warp_stream(device)
    wp.launch(kernel, dim=grid, inputs=inputs, stream=stream, device=str(device))


def _imitation(
    ref: torch.Tensor, prev: torch.Tensor, current: torch.Tensor
) -> torch.Tensor:
    value = torch.empty_like(current[:, 0], memory_format=torch.contiguous_format)
    jac = torch.empty_like(current, memory_format=torch.contiguous_format)
    x = current.contiguous()
    _run(
        _align,
        len(current),
        [wp.from_torch(t.detach(), dtype=wp.vec3) for t in (ref, prev, x)]
        + [ref.shape[1], wp.from_torch(value), wp.from_torch(jac, dtype=wp.vec3)],
        current.device,
    )
    return value + ((x - x.detach()) * jac).sum(-1)


class AutoMateScore:
    """Evaluate the AutoMate assembly terms on a batch of part-specific frames.

    Each scene uses its own inserted CAD plug as the reference surface and the
    archived fingertip track for that part. Samples stay fixed across methods.
    """

    def __init__(self, asset_pack: Path, names: list[str], index: torch.Tensor) -> None:
        wp.init()
        self.geometry = []
        points, paths, counts = [], [], []
        device = str(index.device)
        with np.load(asset_pack, allow_pickle=False) as pack:
            for part in names:
                surface = pack["samples" + part]
                counts.append(len(surface))
                points.append(
                    np.pad(surface, ((0, 1000 - len(surface)), (0, 0)), mode="edge")
                )
                paths.append(pack["path" + part])
                mesh = wp.Mesh(
                    points=wp.array(
                        pack["points" + part], dtype=wp.vec3, device=device
                    ),
                    indices=wp.array(
                        pack["faces" + part], dtype=wp.int32, device=device
                    ),
                )
                self.geometry.append(mesh)
        ids = index.cpu().tolist()
        self.meshes = wp.array(
            [self.geometry[j].id for j in ids], dtype=wp.uint64, device=device
        )
        self.counts = torch.tensor(counts, device=index.device)[index, None]
        self.mask = torch.arange(1000, device=index.device)[None, :] < self.counts
        self.samples = torch.as_tensor(
            np.stack(points), device=index.device, dtype=torch.float32
        )[index]
        self.reference = torch.as_tensor(
            np.stack(paths), device=index.device, dtype=torch.float32
        )[index]

    def surface(self, root: torch.Tensor, rotation: torch.Tensor) -> torch.Tensor:
        """Return negative log mean exterior distance, with a 1 µm numerical floor."""
        points = (
            self.samples @ rotation.transpose(1, 2) + root[:, None, :]
        ).contiguous()
        norm = torch.zeros_like(points)
        value = points.new_zeros(points.shape[:2])
        _run(
            _surface,
            tuple(value.shape),
            [
                self.meshes,
                wp.from_torch(points.detach(), dtype=wp.vec3),
                wp.from_torch(value),
                wp.from_torch(norm, dtype=wp.vec3),
            ],
            points.device,
        )
        # For the distance to a triangle, the derivative of the closest point
        # cancels in the normal projection on each smooth Voronoi region.
        signed = value + ((points - points.detach()) * norm).sum(-1)
        mean = (signed * self.mask).sum(1) / self.counts[:, 0]
        return -torch.log(mean.clamp_min(1.0e-6))

    def imitation(self, history: torch.Tensor, tip: torch.Tensor) -> torch.Tensor:
        """Return the progress-weighted soft-DTW score of the last ten samples."""
        return _imitation(self.reference, history, tip)
