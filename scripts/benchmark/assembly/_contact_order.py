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

"""Canonicalize dense rigid contact rows before Jacobian construction."""

from __future__ import annotations

import warp as wp


@wp.func
def _before(
    a: int,
    b: int,
    geom: wp.array[wp.vec2i],
    pos: wp.array[wp.vec3],
    dist: wp.array[float],
):
    for i in range(2):
        if geom[a][i] != geom[b][i]:
            return geom[a][i] < geom[b][i]
    for j in range(3):
        if pos[a][j] != pos[b][j]:
            return pos[a][j] < pos[b][j]
    return dist[a] < dist[b]


@wp.kernel(module="unique", enable_backward=False)
def _order_dense_contacts(
    ne: wp.array[int],
    nf: wp.array[int],
    nl: wp.array[int],
    nefc: wp.array[int],
    cap: int,
    geom: wp.array[wp.vec2i],
    pos: wp.array[wp.vec3],
    dist: wp.array[float],
    ids: wp.array2d[int],
    addr: wp.array2d[int],
):
    # One thread per world. Sort contact blocks before computing J. Never move limit rows.
    w = wp.tid()
    lo = ne[w] + nf[w] + nl[w]
    hi = nefc[w]
    if hi > cap:
        return
    # Compress the run ids in place, recording their lengths in the existing address array.
    count = int(0)
    i = int(lo)
    while i < hi:
        cur = ids[w, i]
        j = i + 1
        while j < hi:
            if ids[w, j] != cur:
                break
            j += 1
        addr[cur, 0] = j - i
        p = int(count)
        while p > 0:
            other = ids[w, lo + p - 1]
            if not _before(cur, other, geom, pos, dist):
                break
            ids[w, lo + p] = other
            p -= 1
        ids[w, lo + p] = cur
        count += 1
        i = j
    end = int(hi)
    while count > 0:
        count -= 1
        cur = ids[w, lo + count]
        size = addr[cur, 0]
        end -= size
        for k in range(size):
            ids[w, end + k] = cur
            addr[cur, k] = end + k
