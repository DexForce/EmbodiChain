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

"""BVH local channels to 50 Hz world landmarks, with an explicit human skeleton map."""

from __future__ import annotations

from pathlib import Path
import re

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
import torch
import yaml

from embodichain.compute.motion import ANKLES, FRAMES, SIDES, Feet, LandmarkMotion

__all__ = ["load_bvh"]


def _read(payload: bytes) -> dict[str, np.ndarray]:
    """Parse a single hierarchy; honor joint-specific intrinsic rotation orders."""
    text = payload.decode("utf-8-sig")
    header, body = re.split(r"(?m)^\s*MOTION\s*$", text)
    tokens = iter(re.findall(r"[{}]|[^\s{}]+", header))
    nodes = {}
    width = 0

    def expect(word: str) -> None:
        if next(tokens) != word:
            raise ValueError(f"Expected {word} in BVH hierarchy")

    def joint(parent: str | None) -> None:
        nonlocal width
        name = next(tokens)
        if name in nodes:
            raise ValueError(f"Duplicate BVH joint {name}")
        expect("{")
        expect("OFFSET")
        offset = np.array([float(next(tokens)) for _ in range(3)])
        expect("CHANNELS")
        count = int(next(tokens))
        channels = [next(tokens) for _ in range(count)]
        if (
            count not in (3, 6)
            or set(channels[-3:]) != {"Xrotation", "Yrotation", "Zrotation"}
            or (
                count == 6
                and set(channels[:3]) != {"Xposition", "Yposition", "Zposition"}
            )
        ):
            raise ValueError(f"Unsupported BVH channels for {name}: {channels}")
        nodes[name] = (parent, offset, channels, width)
        width += count
        while (key := next(tokens)) != "}":
            if key == "End":
                expect("Site")
                expect("{")
                expect("OFFSET")
                for _ in range(3):
                    float(next(tokens))
                expect("}")
            elif key == "JOINT":
                joint(name)
            else:
                raise ValueError(f"Unexpected BVH token {key}")

    try:
        expect("HIERARCHY")
        expect("ROOT")
        joint(None)
    except StopIteration as error:
        raise ValueError("Truncated BVH hierarchy") from error
    meta = re.match(r"\s*Frames:\s*(\d+)\s+Frame\s+Time:\s*(\S+)\s+", body)
    if not meta or next(tokens, None) is not None:
        raise ValueError("Invalid BVH header")
    n, dt = int(meta[1]), float(meta[2])
    values = np.array(body[meta.end() :].split(), dtype=float)
    if (
        n < 2
        or not np.isfinite(dt)
        or dt <= 0
        or values.size != width * n
        or not np.isfinite(values).all()
    ):
        raise ValueError("Invalid BVH frame count, frame time or channel data")
    values = values.reshape(n, width)
    # Decimal BVH frame times often round 1/30 to 0.033333.
    fps = 1 / dt
    if abs(fps - round(fps)) < 0.001 and round(fps) > 0:
        fps = float(round(fps))
    source = np.arange(n) / fps
    t = np.arange(int(np.floor((n - 1) * 50 / fps)) + 1) / 50
    if len(t) < 2:
        raise ValueError("BVH duration is shorter than one 50 Hz interval")
    t = np.minimum(t, source[-1])
    pos, rot = {}, {}
    for name, (parent, offset, channels, start) in nodes.items():
        angles = values[:, start + len(channels) - 3 : start + len(channels)]
        order = "".join(channel[0] for channel in channels[-3:])
        local = Slerp(source, Rotation.from_euler(order, angles, degrees=True))(t)
        # Absolute root translation channels already contain the root offset
        # in LAFAN1. Non-root translations are local displacements.
        xyz = np.tile(offset, (len(t), 1))
        if len(channels) == 6:
            delta = np.column_stack(
                [
                    np.interp(
                        t, source, values[:, start + channels.index(axis + "position")]
                    )
                    for axis in "XYZ"
                ]
            )
            xyz = delta if parent is None else xyz + delta
        pos[name] = xyz if parent is None else pos[parent] + rot[parent].apply(xyz)
        rot[name] = local if parent is None else rot[parent] * local
    return pos


def load_bvh(path: Path, mapping: Path, device: torch.device) -> LandmarkMotion:
    """Infer anatomical axes from named landmarks, independent of BVH bone rolls."""
    return decode_bvh(path.read_bytes(), mapping.read_bytes(), device)


def decode_bvh(payload: bytes, mapping: bytes, device: torch.device) -> LandmarkMotion:
    """Decode precisely the motion and calibration bytes bound to this job."""
    cfg = yaml.safe_load(mapping)
    names = cfg["frames"]
    expected = set(FRAMES) | {"left_toe", "right_toe"}
    if set(names) != expected or len(set(names.values())) != len(expected):
        raise ValueError("Expected distinct bilateral BVH landmarks, including toes")
    scale = float(cfg["meters_per_unit"])
    axes = cfg["axes"]
    if (
        not np.isfinite(scale)
        or scale <= 0
        or len(axes) != 3
        or any(not re.fullmatch("-?[XYZ]", a) for a in axes)
    ):
        raise ValueError("Invalid BVH units or axes")
    basis = np.stack(
        [np.eye(3)["XYZ".index(a[-1])] * (-1 if a.startswith("-") else 1) for a in axes]
    )
    if np.linalg.det(basis) != 1:
        raise ValueError("Expected right-handed BVH axes")
    world = _read(payload)
    if missing := set(names.values()) - world.keys():
        raise ValueError(f"Missing BVH landmarks: {sorted(missing)}")
    points = {key: world[name] @ basis.T * scale for key, name in names.items()}
    p = np.stack([points[key] for key in FRAMES], 1)

    def unit(v: np.ndarray) -> np.ndarray:
        norm = np.linalg.norm(v, axis=-1, keepdims=True)
        if (norm < 1e-7).any() or not np.isfinite(norm).all():
            raise ValueError("Degenerate BVH landmark frame")
        return v / norm

    def body(part: str) -> np.ndarray:
        lateral = unit(points["left_" + part] - points["right_" + part])
        forward = unit(np.cross(lateral, points["chest"] - points["pelvis"]))
        return np.stack((forward, lateral, np.cross(forward, lateral)), axis=-1)

    pelvis, chest = body("hip"), body("shoulder")
    rotations = np.repeat(pelvis[:, None], len(FRAMES), axis=1)
    rotations[:, 1] = chest
    lows, local = [], []
    reference = p[0].copy()
    for side in SIDES:
        hip, knee, ankle, toe = [
            points[side + "_" + x] for x in ("hip", "knee", "ankle", "toe")
        ]
        forward = unit(toe - ankle)
        # At a quarter turn the toe and pelvis lateral axes coincide. Project
        # the shin onto the normal plane and unwrap the sign across frames.
        normal = np.cross(forward, pelvis[:, :, 1])
        singular = np.linalg.norm(normal, axis=1) < 1e-4
        if singular.any():
            f = forward[singular]
            up = (knee - ankle)[singular]
            vertical = up - (up * f).sum(1, keepdims=True) * f
            fallback = np.linalg.norm(vertical, axis=1) < 1e-7
            vertical[fallback] = pelvis[singular, :, 2][fallback]
            normal[singular] = vertical - (vertical * f).sum(1, keepdims=True) * f
        normal = unit(normal)
        if normal[0] @ (knee[0] - ankle[0]) < 0:
            normal *= -1
        flips = (normal[1:] * normal[:-1]).sum(1) < 0
        normal[1:] *= np.cumprod(np.where(flips, -1, 1))[:, None]
        foot = np.stack((forward, np.cross(normal, forward), normal), -1)
        index = FRAMES.index(side + "_ankle")
        rotations[:, index] = foot
        length = np.median(
            np.linalg.norm(hip - knee, axis=1) + np.linalg.norm(knee - ankle, axis=1)
        )
        reference[index] = reference[FRAMES.index(side + "_hip")] - [0.0, 0.0, length]
        lows.append(np.minimum(ankle[:, 2], toe[:, 2]))
        # Track the lower of the declared ankle and toe in the moving foot frame.
        offset = np.where((toe[:, 2] < ankle[:, 2])[:, None], toe - ankle, 0.0)
        local.append(np.einsum("nji,nj->ni", foot, offset))
    low = np.stack(lows, 1)
    # A BVH world origin is arbitrary. Use one ground plane for the entire
    # clip so jumps, stance corrections and offline scoring share the same Z.
    floor = np.quantile(low.min(1), 0.02)
    p[..., 2] -= floor
    reference[..., 2] -= floor

    def tensor(x: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(x, dtype=torch.float32, device=device)

    return LandmarkMotion(
        tensor(p),
        tensor(rotations),
        tensor(reference),
        {},
        Feet(
            tensor(p[:, ANKLES]),
            tensor(rotations[:, ANKLES]),
            tensor(np.stack(local, 1)),
            tensor(low - floor),
        ),
    )
