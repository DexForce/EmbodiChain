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

"""Reference window clustering shared by library selection and reset sampling."""

from __future__ import annotations

import heapq

import numpy as np
import torch

from .library import MotionLibrary

__all__: list[str] = []


def _features(
    motion: MotionLibrary, lower: torch.Tensor, upper: torch.Tensor, width: int
) -> torch.Tensor:
    """Summarize heading-independent motion without padding across clips."""
    blocks = []
    offsets = torch.arange(width, device=motion.device)
    batch = max(1, 65536 // width)
    for start in range(0, len(lower), batch):
        lo = lower[start : start + batch, None]
        hi = upper[start : start + batch, None]
        frames = lo + offsets
        x = motion.frame(torch.minimum(frames, hi - 1))
        weights = (frames < hi).float() / (hi - lo)
        z = x["pos"][..., 2]
        height = (weights * z).sum(1)
        std = ((z - height[:, None]).square() * weights).sum(1).sqrt()
        speed = x["v"][..., :2].norm(dim=-1)
        yaw = x["w"][..., 2].abs()
        joints = x["qd"].norm(dim=-1)
        signals = torch.stack(
            (speed.log1p(), yaw, joints.log1p(), x["rot"][..., 2, 2]), -1
        )
        blocks.append(
            torch.cat(
                (height[:, None], std[:, None], (weights[..., None] * signals).sum(1)),
                1,
            )
        )
    return torch.cat(blocks).cpu()


def cluster_windows(
    motion: MotionLibrary,
    lower: torch.Tensor,
    upper: torch.Tensor,
    width: int,
    clusters: int,
) -> torch.Tensor:
    """Fit deterministic CPU k-means once, bounding the distance workspace."""
    if type(clusters) is not int or not 1 <= clusters <= 4096:
        raise ValueError("Expected 1 to 4096 motion clusters")
    features = _features(motion, lower, upper, width)
    x = (features - features.mean(0)) / features.std(0, unbiased=False).clamp_min(1e-5)
    count = min(len(x), clusters)
    # Do not consume the training RNG. Fit on a bounded sample of very large libraries.
    order = torch.randperm(len(x), generator=torch.Generator().manual_seed(0))
    sample = x[order[:65536]]
    centers = sample[:count].clone()
    # Repeated poses should not consume every center on imbalanced libraries.
    if len(torch.unique(centers, dim=0)) < count:
        distinct = torch.unique(sample, dim=0)
        count = min(count, len(distinct))
        centers = distinct[
            torch.randperm(len(distinct), generator=torch.Generator().manual_seed(0))[
                :count
            ]
        ]

    def assign(points: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [
                torch.cdist(chunk, centers).argmin(1)
                for chunk in points.split(min(4096, 1048576 // count))
            ]
        )

    previous = None
    for _ in range(25):
        labels = assign(sample)
        if previous is not None and torch.equal(previous, labels):
            break
        previous = labels
        sizes = torch.bincount(labels, minlength=count)[:, None]
        means = torch.zeros_like(centers).index_add_(
            0, labels, sample
        ) / sizes.clamp_min(1)
        centers = torch.where(sizes > 0, means, centers)
    return assign(x)


def diverse_clips(motion: MotionLibrary, limit: int, clusters: int) -> list[int]:
    """Greedily maximize diminishing cluster coverage per clip second plus start cost."""
    if type(limit) is not int or not 1 <= limit <= motion.num_clips:
        raise ValueError("Selection count must be within the source clip count")
    if limit == motion.num_clips:
        return list(range(limit))
    width = max(1, round(motion.fps))
    lengths = motion.lengths.tolist()
    windows = [
        torch.arange(i, max(i + 1, i + n - width + 1), max(1, width // 2))
        for i, n in zip(motion.starts.tolist(), lengths, strict=True)
    ]
    lower = torch.cat(windows)
    ends = torch.repeat_interleave(motion.ends, torch.tensor(list(map(len, windows))))
    labels = cluster_windows(
        motion, lower, torch.minimum(lower + width, ends), width, clusters
    ).numpy()
    parts = np.split(labels, np.cumsum(list(map(len, windows)))[:-1])
    hist = [np.unique(x, return_counts=True) for x in parts]
    # A sqrt target tempers the influence of common motions. Sparse histograms
    # and lazy greedy updates avoid a clip-by-clip distance matrix.
    target = np.sqrt(np.bincount(labels))
    used = np.zeros_like(target)

    def priority(i: int) -> float:
        ids, counts = hist[i]
        gain = (target[ids] * np.log1p(counts / (target[ids] + used[ids]))).sum()
        return -float(gain) / (1 + lengths[i] / motion.fps)

    queue = [(priority(i), i, 0) for i in range(len(hist))]
    heapq.heapify(queue)
    selected = []
    while len(selected) < limit:
        _, i, step = heapq.heappop(queue)
        if step != len(selected):
            heapq.heappush(queue, (priority(i), i, len(selected)))
            continue
        ids, counts = hist[i]
        used[ids] += counts
        selected.append(i)
    return sorted(selected)
