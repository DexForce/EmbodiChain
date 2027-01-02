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

"""Prepare a read-only AutoMate contact supplement beside existing packs.

Run after prepare_assembly.py. The inputs are only the original OBJ meshes
and the contact packs. Neither episode data nor trained policies are used.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import trimesh

__all__ = ["main", "score_pack"]


def _bad_edges(sdf: np.ndarray, spacing: np.ndarray) -> np.ndarray:
    # Signed distance is 1-Lipschitz. Check the two endpoints of each
    # violation, with 20 micrometres of tolerance for numeric noise.
    flag = np.zeros(sdf.shape, dtype=bool)
    for axis in range(3):
        fault = np.abs(np.diff(sdf, axis=axis)) > spacing[axis] + 2.0e-5
        mark = flag.swapaxes(axis, 0)
        mark[:-1] |= fault.swapaxes(axis, 0)
        mark[1:] |= fault.swapaxes(axis, 0)
    return np.argwhere(flag)


def _repair(
    sdf: np.ndarray, low: np.ndarray, spacing: np.ndarray, socket: trimesh.Trimesh
) -> np.ndarray:
    """Replace suspect signs by majority ray parity, preserving magnitudes."""
    import open3d as o3d

    fixed = sdf.copy()
    ix = _bad_edges(fixed, spacing)
    if not len(ix):
        return fixed
    scene = o3d.t.geometry.RaycastingScene(nthreads=2)
    scene.add_triangles(
        np.asarray(socket.vertices, np.float32), np.asarray(socket.faces, np.uint32)
    )
    directions = np.random.default_rng(11).normal(size=(11, 3)).astype(np.float32)
    for _ in range(24):
        pos = (ix * spacing + low).astype(np.float32)
        rays = np.concatenate(
            np.broadcast_arrays(pos[:, None, :], directions[None, :, :]), axis=-1
        )
        counts = scene.count_intersections(rays, nthreads=2).numpy()
        inside = (counts % 2).sum(1) > len(directions) // 2
        flip = inside != (fixed[tuple(ix.T)] < 0.0)
        if not flip.any():
            break
        fixed[tuple(ix[flip].T)] *= -1.0
        ix = _bad_edges(fixed, spacing)
        if not len(ix):
            return fixed
    raise ValueError(
        f"{len(ix)} inconsistent SDF vertices remain. Inspect the socket mesh."
    )


def _supplement(
    plug: trimesh.Trimesh, pack: dict[str, np.ndarray], field: np.ndarray
) -> np.ndarray:
    """Choose distributed, low-clearance points in small rigid perturbations."""
    candidates = np.vstack(
        (
            np.asarray(plug.vertices),
            plug.triangles_center,
            trimesh.sample.sample_surface(plug, 4096, seed=11)[0],
        )
    )
    gap = cKDTree(pack["points"]).query(candidates)[0]
    selected = []
    offset = np.array([0.0, 0.0, 0.068])
    # A nominally seated sweep misses plug tips entering a deep socket.
    # Probe the 1.2 mm lateral command limit in eight directions at the rim,
    # then repeat with both yaw signs near the assembled shoulders.
    rim = max(0.0, float(pack["travel"]) - 0.004)
    for height, radius, rotate in [
        (rim, 0.0012, False),
        (0.0, 0.0006, True),
        (0.0015, 0.0006, True),
    ]:
        for j, angle in enumerate(np.arange(8) * np.pi / 4):
            yaw = (0.021 if j % 2 == 0 else -0.021) if rotate else 0.0
            rotation = Rotation.from_rotvec([0.0, 0.0, yaw]).as_matrix()
            shift = [radius * np.cos(angle), radius * np.sin(angle), height]
            pos = (candidates - offset) @ rotation.T + offset + shift
            u = ((pos - pack["lo"]) / pack["spacing"]).T
            distance = map_coordinates(field, u, order=1, cval=0.01)
            # Prefer samples far from existing contact points. Suppress
            # duplicates so point multiplicity does not inflate a local load.
            k = np.argmin(
                distance
                - (0.08 if rotate else 0.0) * np.minimum(gap, 0.003)
                + 0.1 * (gap < 0.00008)
            )
            selected.append(k)
            gap = np.minimum(gap, np.linalg.norm(candidates - candidates[k], axis=1))
    return candidates[selected].astype(np.float32)


def score_pack(root: Path, names: list[str]) -> dict[str, np.ndarray]:
    """Freeze plug samples and relative demonstrations for reproducible scoring."""
    import json

    pack = {}
    for part in names:
        directory = root / "automate" / part
        obj = trimesh.load(
            directory / "plug.obj", force="mesh", process=True, skip_materials=True
        )
        samples, _ = trimesh.sample.sample_surface_even(obj, 1000, seed=11)
        raw = json.loads((directory / "disassemble_traj.json").read_text())[0]
        positions = np.asarray(raw["fingertip_centered_pos"]).reshape(-1, 3)
        if not 0 < len(samples) <= 1000 or positions.shape != (128, 3):
            raise ValueError(f"Unexpected surface or trace dimensions for {part}")
        pack["samples" + part] = np.asarray(samples, dtype=np.float32)
        pack["points" + part] = np.asarray(obj.vertices, dtype=np.float32)
        pack["faces" + part] = np.asarray(obj.faces, dtype=np.int32).ravel()
        pack["path" + part] = (positions - positions[0]).astype(np.float32)
    return pack


def main() -> None:
    """Build the 100-part supplement without overwriting any original field."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    parser.add_argument(
        "--out", type=Path, help="Defaults to assets/contact/automate_p0.npz."
    )
    args = parser.parse_args()
    root = args.assets
    paths = sorted(p for p in (root / "contact").glob("*.npz") if p.stem.isdigit())
    if len(paths) != 100:
        raise ValueError("Expected 100 AutoMate contact packs")
    out = args.out or root / "contact" / "automate_p0.npz"
    if out.resolve() in {path.resolve() for path in paths}:
        raise ValueError("Output must be distinct from the original contact packs")
    points = []
    flips = []
    digest = hashlib.sha256()
    for i, path in enumerate(paths):
        digest.update(path.read_bytes())
        with np.load(path, allow_pickle=False) as source:
            pack = dict(source)
        if pack["sdf"].shape != (72,) * 3 or pack["points"].shape != (80, 3):
            raise ValueError(f"Unexpected contact pack layout in {path}")
        plug, socket = [
            trimesh.load(
                root / "automate" / path.stem / f"{name}.obj",
                force="mesh",
                skip_materials=True,
            )
            for name in ("plug", "socket")
        ]
        fixed = _repair(pack["sdf"], pack["lo"], pack["spacing"], socket)
        changed = np.flatnonzero(fixed != pack["sdf"])
        if len(changed):
            print(path.stem, len(changed))
        flips.append(i * fixed.size + changed)
        points.append(_supplement(plug, pack, fixed))
    np.savez_compressed(
        out,
        names=[p.stem for p in paths],
        points=points,
        flips=np.concatenate(flips),
        sha256=digest.hexdigest(),
        **score_pack(root, [p.stem for p in paths]),
    )
    print(out, digest.hexdigest())


if __name__ == "__main__":
    main()
