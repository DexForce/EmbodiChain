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

"""Convert recorded wrist images to auditable, undistorted corner observations."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["extract_corners"]


def extract_corners(
    capture: dict[str, Any], *, root: str | Path = "."
) -> dict[str, Any]:
    """Resolve image rows into ChArUco measurements without changing frame IDs.

    Args:
        capture: Capture with board.charuco configuration and image paths.
            A camera without intrinsics uses only its fit views to estimate the
            pinhole parameters and five Brown-Conrady distortion coefficients.
        root: Directory for relative image paths.

    Returns:
        An independent capture with board-local points and rectified pixels.
        Missing or ambiguous boards fail explicitly to avoid selection bias.
    """
    import cv2

    data = copy.deepcopy(capture)
    target = data["board"]["charuco"]
    name = target["dictionary"]
    if not name.startswith("DICT_") or not hasattr(cv2.aruco, name):
        raise ValueError("Expected an OpenCV predefined ArUco dictionary")
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))
    board = cv2.aruco.CharucoBoard(
        tuple(target["squares"]), target["square_m"], target["marker_m"], dictionary
    )
    detector = cv2.aruco.CharucoDetector(board)
    observations = {}
    for frame in data["frames"]:
        for arm, row in frame["arms"].items():
            if "image" not in row:
                continue
            if "points" in row or "pixels" in row:
                raise ValueError("Choose an image or measured corners for a row")
            chain = data["chains"][arm]
            path = Path(root) / row.pop("image")
            image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if image is None or image.shape != (chain["height"], chain["width"]):
                raise ValueError(
                    f"{path}: missing image or incorrect camera resolution"
                )
            pixels, ids, _, _ = detector.detectBoard(image)
            if ids is None or len(ids) < 4 or board.checkCharucoCornersCollinear(ids):
                raise ValueError(f"{path}: insufficient ChArUco observations")
            observations.setdefault(arm, []).append(
                (
                    frame["split"],
                    row,
                    board.getChessboardCorners()[ids.ravel()],
                    pixels,
                    path,
                )
            )
    if not observations:
        raise ValueError("No recorded image rows to process")
    for arm, views in observations.items():
        chain = data["chains"][arm]
        if "intrinsics" not in chain:
            if "distortion" in chain:
                raise ValueError("Supply intrinsics with premeasured distortion")
            train = [
                (points, pixels)
                for split, _, points, pixels, _ in views
                if split == "fit"
            ]
            if len(train) < 3:
                raise ValueError(
                    f"{arm}: need at least three tilted board views for intrinsic calibration"
                )
            objects, images = zip(*train, strict=True)
            rms, matrix, distortion, rotations, _ = cv2.calibrateCamera(
                objects, images, (chain["width"], chain["height"]), None, None
            )
            normals = np.stack([cv2.Rodrigues(r)[0][:, 2] for r in rotations])
            if (
                not np.isfinite(rms)
                or not np.isfinite(matrix).all()
                or not np.isfinite(distortion).all()
                or np.linalg.matrix_rank(normals, tol=1e-3) < 3
            ):
                raise ValueError(
                    f"{arm}: degenerate board views for camera calibration"
                )
            chain["intrinsics"] = [
                float(matrix[i, j]) for i, j in ((0, 0), (1, 1), (0, 2), (1, 2))
            ]
            chain["distortion"] = distortion.ravel().tolist()
            data.setdefault("intrinsic_fit_rmse_px", {})[arm] = float(rms)
        fx, fy, cx, cy = chain["intrinsics"]
        matrix = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=float)
        distortion = np.asarray(chain.get("distortion", [0.0] * 5), dtype=float)
        for _, row, points, pixels, path in views:
            undistorted = cv2.undistortPoints(pixels, matrix, distortion, P=matrix)
            row.update(
                points=points.tolist(),
                pixels=undistorted.reshape(-1, 2).tolist(),
                image_source=str(path.resolve()),
            )
    return data
