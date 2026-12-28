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

"""Capture partitions, reference residuals and independent error metrics."""

from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np

from embodichain.compute.calibration.estimation import pose_error
from ._capture import _Capture
from .profile import _pose

__all__: list[str] = []


class _Observations:
    def __init__(self, capture: _Capture, split: str) -> None:
        self.capture = capture
        self.frames = [f for f in capture.frames if f["split"] == split]
        self.q = {}
        self.tool = {}
        self.corners = {}
        self.rows = {}
        self.slices = {}
        groups = []
        cursor = 0
        for k, chain in capture.chains.items():
            rows = np.array(
                [i for i, f in enumerate(self.frames) if k in f["arms"]], dtype=int
            )
            if not len(rows):
                raise ValueError(f"No {split} rows for arm {k}")
            self.rows[k] = rows
            data = [self.frames[i]["arms"][k] for i in rows]
            self.q[k] = np.stack([chain.encode(d["encoder"]) for d in data])
            if split in ("candidate", "workspace"):
                continue
            selected = [i for i, d in enumerate(data) if "tool" in d]
            if selected:
                self.tool[k] = (
                    np.array(selected),
                    np.stack(
                        [_pose(data[i]["tool"], "tool").numpy() for i in selected]
                    ),
                )
                groups.extend(np.repeat(rows[selected], 6))
                n = len(selected) * 6
                self.slices[k, "tool"] = slice(cursor, cursor + n)
                cursor += n
            points = []
            pixels = []
            owners = []
            for i, d in enumerate(data):
                if "pixels" in d or "points" in d:
                    if capture.board is None or chain.intrinsics is None:
                        raise ValueError(
                            "Corner data needs a declared board and camera"
                        )
                    xyz, uv = np.asarray(d["points"], dtype=float), np.asarray(
                        d["pixels"], dtype=float
                    )
                    if (
                        xyz.shape != (len(uv), 3)
                        or uv.shape != (len(uv), 2)
                        or not len(uv)
                        or not np.isfinite(xyz).all()
                        or not np.isfinite(uv).all()
                    ):
                        raise ValueError(
                            "Expected matched finite board points and undistorted pixels"
                        )
                    points.append(xyz)
                    pixels.append(uv)
                    owners.extend([i] * len(uv))
                elif "tool" not in d:
                    raise ValueError(f"Missing tool or corner measurement for {k}")
            if owners:
                self.corners[k] = (
                    np.array(owners),
                    np.concatenate(points),
                    np.concatenate(pixels),
                )
                groups.extend(np.repeat(rows[owners], 2))
                n = len(owners) * 2
                self.slices[k, "pixels"] = slice(cursor, cursor + n)
                cursor += n
            if split == "fit" and chain.camera is not None and not owners:
                raise ValueError(f"Missing hand-eye measurements for {k}")
        self.distances = capture.distances if split == "fit" else []
        groups.extend(range(len(self.frames), len(self.frames) + len(self.distances)))
        self.groups = np.asarray(groups, dtype=int)

    def residual(self, x: np.ndarray) -> np.ndarray:
        poses = self.capture.predict(x, self.q)
        board = self.capture.board_at(x)
        errors = []
        for k, p in poses.items():
            if k in self.tool:
                indices, reference = self.tool[k]
                errors.append(
                    (
                        pose_error(reference, p["tool"][indices]) / self.capture.sigma
                    ).ravel()
                )
            if k in self.corners:
                indices, points, pixels = self.corners[k]
                world = points @ board[:3, :3].T + board[:3, 3]
                camera = p["camera"][indices]
                local = np.einsum(
                    "nji,nj->ni", camera[:, :3, :3], world - camera[:, :3, 3]
                )
                if np.any(local[:, 2] <= 1e-6):
                    raise ValueError(
                        f"{k}: board points behind camera, check optical coordinate conventions"
                    )
                uvw = local @ self.capture.chains[k].intrinsics.T
                errors.append(
                    (
                        (uvw[:, :2] / uvw[:, 2:] - pixels) / self.capture.pixel_sigma
                    ).ravel()
                )
        if self.distances:
            bases = self.capture.bases(x)
            errors.append(
                np.array(
                    [
                        (np.linalg.norm(bases[a][:3, 3] - bases[b][:3, 3]) - m) / std
                        for a, b, m, std in self.distances
                    ]
                )
            )
        return np.concatenate(errors)

    def metrics(self, x: np.ndarray) -> dict[str, Any]:
        errors = self.residual(x)
        metrics = {}
        synchronized = {}
        poses = self.capture.predict(x, self.q)
        for (k, kind), section in self.slices.items():
            if kind == "pixels":
                delta = errors[section].reshape(-1, 2) * self.capture.pixel_sigma
                metrics[k + "/reprojection_px"] = _rms(delta)
            else:
                indices, reference = self.tool[k]
                predicted = poses[k]["tool"][indices]
                synchronized[k] = (self.rows[k][indices], reference, predicted)
                metrics.update(_pose_metrics(k, reference, predicted))
        for a, b in combinations(synchronized, 2):
            row_a, ref_a, pred_a = synchronized[a]
            row_b, ref_b, pred_b = synchronized[b]
            _, i, j = np.intersect1d(row_a, row_b, return_indices=True)
            if len(i):
                metrics.update(
                    _pose_metrics(
                        f"{a}~{b}",
                        np.linalg.inv(ref_a[i]) @ ref_b[j],
                        np.linalg.inv(pred_a[i]) @ pred_b[j],
                    )
                )
        return metrics


def _rms(errors: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum(errors**2, axis=1))))


def _pose_metrics(
    key: str, reference: np.ndarray, predicted: np.ndarray
) -> dict[str, float]:
    delta = pose_error(reference, predicted)
    return {
        key + "/position_mm": 1e3 * _rms(delta[:, 3:]),
        key + "/rotation_mrad": 1e3 * _rms(delta[:, :3]),
    }
