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

"""Resolve recorded encoders, surveyed targets and robot-local URDF kinematics."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import hashlib

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .profile import CalibrationProfile, _Arm, _name, _pose

__all__: list[str] = []


def _delta(x: np.ndarray) -> np.ndarray:
    t = np.eye(4)
    t[:3, :3] = Rotation.from_rotvec(x[:3]).as_matrix()
    t[:3, 3] = x[3:]
    return t


def _positive(value: float, name: str) -> float:
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return float(value)


class _Chain:
    """One Pinocchio model and reusable data, independent of simulator state."""

    def __init__(self, arm: _Arm, spec: dict[str, Any], root: Path) -> None:
        import pinocchio as pin

        self.pin = pin
        path = (root / spec["urdf"]).resolve(strict=True)
        self.path = path
        self.digest = hashlib.sha256(path.read_bytes()).hexdigest()
        m = self.model = pin.buildModelFromUrdf(str(path))
        self.data = m.createData()
        self.names = list(m.names)[1:]
        if not self.names or any(j.nq != 1 for j in list(m.joints)[1:]):
            raise ValueError(
                "Calibration requires scalar revolute or prismatic URDF joints"
            )
        self.zero_indices = [self.names.index(name) for name in arm.joints]

        def frame(name: str) -> int:
            if not m.existFrame(name, pin.FrameType.BODY):
                raise ValueError(f"{arm.arm_id}: missing URDF link {name}")
            return m.getFrameId(name, pin.FrameType.BODY)

        base = m.frames[frame(arm.base_link)]
        if base.parentJoint != 0:
            raise ValueError(
                "Calibration base link must be rigidly attached to the URDF root"
            )
        self.from_root = base.placement.inverse().homogeneous
        self.tip = frame(spec["tip"])
        self.camera = frame(arm.camera_link) if arm.camera_link else None
        self.errors = []
        for item in spec.get("link_offsets", []):
            link = frame(item["link"])
            axis = np.asarray(item["axis"], dtype=float)
            if axis.shape != (3,) or not np.isclose(np.linalg.norm(axis), 1):
                raise ValueError("Link offset axis must be a unit vector")

            def affected(index: int | None) -> bool:
                while index:
                    if index == link:
                        return True
                    index = m.frames[index].parentFrame
                return False

            targets = (affected(self.tip), affected(self.camera))
            if not any(targets):
                raise ValueError("Link offset must affect the tool or camera")
            self.errors.append((link, axis, targets))
        self.intrinsics = None
        if arm.camera_link:
            fx, fy, cx, cy = spec["intrinsics"]
            if not np.isfinite([fx, fy, cx, cy]).all() or min(fx, fy) <= 0:
                raise ValueError("Invalid wrist pinhole intrinsics")
            self.intrinsics = np.array(
                [[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=float
            )

    def encode(self, encoders: dict[str, float]) -> np.ndarray:
        if set(encoders) != set(self.names):
            raise ValueError(f"Encoder keys must match {self.names}")
        q = np.array([encoders[k] for k in self.names], dtype=float)
        if q.shape != (len(self.names),) or not np.isfinite(q).all():
            raise ValueError("Expected finite scalar encoder positions")
        return q

    def forward(
        self,
        q: np.ndarray,
        base: np.ndarray,
        zeros: np.ndarray,
        mount: np.ndarray | None,
        offsets: np.ndarray,
    ) -> dict[str, np.ndarray]:
        joint = q.copy()
        joint[:, self.zero_indices] += zeros
        links = [self.tip]
        if self.camera is not None:
            links.append(self.camera)
        out = np.empty((len(links), len(q), 4, 4))
        for row, values in enumerate(joint):
            self.pin.framesForwardKinematics(self.model, self.data, values)
            placements = self.data.oMf
            for i, idx in enumerate(links):
                out[i, row] = placements[idx].homogeneous
            for d, (link, axis, affected) in zip(offsets, self.errors, strict=True):
                displacement = placements[link].rotation @ axis * d
                for i in range(len(links)):
                    if affected[i]:
                        out[i, row, :3, 3] += displacement
        out = base @ self.from_root @ out
        result = {"tool": out[0]}
        if mount is not None:
            result["camera"] = out[1] @ mount
        return result


class _Capture:
    """Static geometry, frame-aligned samples and explicit parameter ownership."""

    def __init__(self, raw: dict[str, Any], root: Path) -> None:
        if raw["schema"] != "embodichain.calibration-capture/1":
            raise ValueError("Unknown calibration capture schema")
        self.raw = raw
        self.hardware_id = _name(raw["hardware_id"], "hardware_id")
        self.profile = CalibrationProfile(raw["profile"])
        if self.profile.factor is not None:
            raise ValueError("Supply a nominal baseline without a posterior")
        if set(raw["chains"]) != set(self.profile.arms):
            raise ValueError("Every arm needs one named URDF chain")
        self.chains = {}
        self.offsets = {}
        cursor = self.profile.width
        for k, arm in self.profile.arms.items():
            chain = self.chains[k] = _Chain(arm, raw["chains"][k], root)
            self.offsets[k] = slice(cursor, cursor + len(chain.errors))
            cursor += len(chain.errors)
        self.hardware_end = cursor
        self.board = None
        if "board" in raw:
            self.board = _pose(raw["board"]["pose"], "board.pose").numpy()
            if raw["board"].get("estimate", False):
                cursor += 6
        self.width = cursor
        noise = raw["noise"]
        self.sigma = np.repeat(
            [
                _positive(noise["rotation_rad"], "rotation_rad"),
                _positive(noise["translation_m"], "translation_m"),
            ],
            3,
        )
        self.pixel_sigma = _positive(noise.get("pixel_px", 1.0), "pixel_px")
        self.frames = raw["frames"]
        ids = [_name(f["id"], "frame ID") for f in self.frames]
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("Use unique capture IDs across fit, workspace and holdout")
        for f in self.frames:
            if (
                f["split"] not in {"fit", "holdout", "workspace", "candidate", "check"}
                or not f["arms"]
                or set(f["arms"]) - self.chains.keys()
            ):
                raise ValueError(f"Invalid split or logical arms in {f['id']}")
        self.distances = []
        for d in raw.get("distances", []):
            a, b = d["arms"]
            if a == b or not {a, b} <= self.chains.keys():
                raise ValueError(
                    "Unknown or duplicate baseline for distance observation"
                )
            self.distances.append(
                (
                    a,
                    b,
                    _positive(d["meters"], "distance"),
                    _positive(d["sigma_m"], "sigma_m"),
                )
            )

    def bases(self, x: np.ndarray) -> dict[str, np.ndarray]:
        d = torch.zeros((1, self.profile.sample_width), dtype=torch.float64)
        d[0, : self.profile.width] = torch.from_numpy(x[: self.profile.width])
        return {k: t[0].numpy() for k, t in self.profile.bases(d).items()}

    def board_at(self, x: np.ndarray) -> np.ndarray | None:
        if self.width == self.hardware_end:
            return self.board
        return self.board @ _delta(x[self.hardware_end : self.width])

    def predict(
        self, x: np.ndarray, inputs: dict[str, np.ndarray]
    ) -> dict[str, dict[str, np.ndarray]]:
        bases = self.bases(x)
        poses = {}
        residual = self.width
        for k, q in inputs.items():
            arm = self.profile.arms[k]
            mount = (
                arm.mount_cv.numpy() @ _delta(x[arm.wrist]) if arm.camera_link else None
            )
            if arm.camera_link and len(x) > self.width:
                # Only the deployed interval calculation includes residuals,
                # applied in the camera's own frame after the mount perturbation.
                mount = mount @ _delta(x[residual : residual + 6])
                residual += 6
            poses[k] = self.chains[k].forward(
                q,
                bases[k],
                arm.nominal_zero.numpy() + x[arm.zero],
                mount,
                x[self.offsets[k]],
            )
        return poses

    def recenter(self, x: np.ndarray) -> dict[str, Any]:
        """Make the fitted rigid geometry the new nominal chart before SAEP."""
        bases = self.bases(x)
        data = self.profile.to_dict()
        for item in data["arms"]:
            k = item["arm_id"]
            arm = self.profile.arms[k]
            item["base"] = (
                np.linalg.inv(self.profile.to_world.numpy()) @ bases[k]
            ).tolist()
            item["zero"] = (arm.nominal_zero.numpy() + x[arm.zero]).tolist()
            if arm.camera_link:
                item["camera"]["mount_cv"] = (
                    arm.mount_cv.numpy() @ _delta(x[arm.wrist])
                ).tolist()
        return data
