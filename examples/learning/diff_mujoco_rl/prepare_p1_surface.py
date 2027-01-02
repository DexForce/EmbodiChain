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
"""Build AutoMate contact witnesses and socket BVHs from CAD assets only."""

from __future__ import annotations
import argparse
import hashlib
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
import trimesh

__all__ = ["prepare", "main"]


def _candidates(plug: trimesh.Trimesh) -> tuple[np.ndarray, np.ndarray]:
    # Weld exact copies, including split normals on a sharp rim. Preserve
    # boundary edges on open surfaces, as well as both lips of thin walls.
    v, inv = np.unique(plug.vertices, axis=0, return_inverse=True)
    f = inv.reshape(-1)[plug.faces]
    edges = np.sort(f[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    unique, idx, count = np.unique(
        edges, axis=0, return_inverse=True, return_counts=True
    )
    pairs = idx.ravel().argsort(kind="stable")
    start = count.cumsum() - count
    normals = np.asarray(plug.face_normals)
    dot = (normals[pairs[start] // 3] * normals[pairs[start + count - 1] // 3]).sum(1)
    feature = unique[(count != 2) | (dot < np.cos(np.deg2rad(15.0)))]
    first, last = v[feature].transpose(1, 0, 2)
    bands = (
        np.ceil(np.linalg.norm(first - last, axis=1) / 0.001).astype(int).clip(2, 256)
    )
    edge = np.repeat(np.arange(len(bands)), bands - 1)
    offset = np.arange(len(edge)) - (np.cumsum(bands - 1) - (bands - 1))[edge] + 1
    fill = first[edge] + (last - first)[edge] * (offset / bands[edge])[:, None]
    corners = v[np.unique(feature)]
    faces = trimesh.sample.sample_surface(
        plug, max(2048, int(plug.area / 1.0e-6)), seed=11
    )[0]
    points = np.vstack([corners, fill, v, faces])
    weight = np.ones(len(points))
    weight[: len(corners) + len(fill)] = 1.6
    weight[: len(corners)] = 2.0
    # Keep sharp representatives first when the CAD contains almost
    # coincident patches. Original vertices are never moved onto a voxel grid.
    _, index = np.unique(
        np.round(points / 0.00012).astype(np.int32), axis=0, return_index=True
    )
    return points[index], weight[index]


def _select(
    plug: trimesh.Trimesh, base: np.ndarray, pack: dict[str, np.ndarray], budget: int
) -> np.ndarray:
    candidate, priority = _candidates(plug)
    clearance = np.full(len(candidate), np.inf)
    for h in np.linspace(0, float(pack["travel"]) + 0.002, 15):
        u = ((candidate + [0, 0, h] - pack["lo"]) / pack["spacing"]).T
        distance = map_coordinates(pack["sdf"], u, order=1, cval=0.01)
        clearance = np.minimum(clearance, distance)
    # Allow a larger sweep at large yaw lever arms. Clearance guides allocation
    # only, and cannot exclude a point from the runtime triangle test.
    radius = np.linalg.norm(candidate[:, :2], axis=1)
    priority *= 1 + np.minimum(radius / 0.04, 1.5)
    priority /= 1 + np.maximum(clearance, 0) / (0.0005 + radius * 0.025)
    priority = priority**2
    gap = cKDTree(base).query(candidate)[0] ** 2
    bank = [base]
    for _ in range(1, budget):
        # Store each layer in selection order. The runtime groups all layers
        # by nearest original support. Duplicating a support has no
        # effect on its maximum. Each prefix is a valid coarser bank.
        layer = base.copy()
        for ii in range(len(base)):
            j = int(np.argmax(priority * gap))
            if gap[j] < 1.0e-18:
                break
            q = candidate[j]
            layer[ii] = q
            delta = candidate - q
            np.minimum(gap, np.einsum("ij,ij->i", delta, delta), out=gap)
        bank.append(layer)
    return np.stack(bank, axis=1).astype(np.float32)


def prepare(assets: Path, previous: Path, out: Path, *, budget: int = 8) -> None:
    """Create a separate read-only supplement for the 100-part benchmark."""
    if budget < 2 or budget > 16:
        raise ValueError("Expected between 2 and 16 samples per support")
    files = sorted(p for p in (assets / "contact").glob("*.npz") if p.stem.isdigit())
    names = [p.stem for p in files]
    if out.resolve() in {p.resolve() for p in [previous, *files]}:
        raise ValueError("Choose a distinct destination")
    digest = hashlib.sha256()
    with np.load(previous, allow_pickle=False) as p0:
        if len(names) != 100 or p0["names"].tolist() != names:
            raise ValueError("P0 asset ordering mismatch")
        extra = p0["points"]
        flips = p0["flips"]
        expected = str(p0["sha256"])
    data = {}
    clouds = []
    closed = []
    for i, path in enumerate(files):
        digest.update(path.read_bytes())
        with np.load(path, allow_pickle=False) as raw:
            pack = dict(raw)
        sdf = pack["sdf"]
        sdf.flat[flips[flips // sdf.size == i] % sdf.size] *= -1
        base = np.vstack([pack["points"], extra[i]])
        plug, sock = [
            trimesh.load(
                assets / "automate" / path.stem / (kind + ".obj"),
                force="mesh",
                skip_materials=True,
            )
            for kind in ["plug", "socket"]
        ]
        # Respect an area budget on very large connectors. One tier adds
        # a minimum of one point per support or one per 32 square mm.
        scale = max(1, round(plug.area / (len(base) * 32.0e-6)))
        bank = _select(plug, base, pack, 1 + (budget - 1) * scale)
        clouds.append(bank[:, :budget])
        if scale > 1:
            data["extra" + path.stem] = bank[:, budget:]
        v, inv = np.unique(sock.vertices, axis=0, return_inverse=True)
        f = inv.reshape(-1)[sock.faces]
        mesh = trimesh.Trimesh(v, f, process=False)
        closed.append(bool(mesh.is_volume))
        data["v" + path.stem] = v.astype("f")
        data["f" + path.stem] = f.astype("i").ravel()
        if i % 10 == 0:
            print(i, path.stem, flush=True)
    if digest.hexdigest() != expected:
        raise ValueError("Contact asset hash differs from P0")
    np.savez_compressed(
        out,
        names=names,
        points=np.stack(clouds),
        closed=closed,
        sha256=expected,
        **data,
    )


def main() -> None:
    """Generate contact coverage independent of policies, logs, seeds and task scores."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("assets", type=Path)
    p.add_argument("--p0", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--budget", type=int, default=8)
    args = p.parse_args()
    contact = args.assets / "contact"
    prepare(
        args.assets,
        args.p0 or contact / "automate_p0.npz",
        args.out or contact / "automate_p1.npz",
        budget=args.budget,
    )


if __name__ == "__main__":
    main()
