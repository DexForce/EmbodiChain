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

"""Pack CAD contact samples, signed distances and relative disassembly paths for the study."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

__all__ = ["main"]
_GRID = 72
_SAMPLES = 80


def _usd(base: Path, name: str) -> trimesh.Trimesh:
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(base / f"{name}.usd"))
    options = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        points = np.asarray(mesh.GetPointsAttr().Get())
        trans = np.asarray(
            UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        )
        points = (
            points @ trans[:3, :3] + trans[3, :3]
        ) * UsdGeom.GetStageMetersPerUnit(stage)
        idx = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
        ns = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
        faces = (
            idx.reshape(-1, 3)
            if (ns == 3).all()
            else np.array(
                [
                    [p[0], p[i - 1], p[i]]
                    for p in np.split(idx, ns.cumsum()[:-1])
                    for i in range(2, len(p))
                ]
            )
        )
        options.append(trimesh.Trimesh(points, faces))
    return max(options, key=lambda m: (m.is_watertight, len(m.faces)))


def _pack(
    out: Path,
    name: str,
    part: trimesh.Trimesh,
    fixture: trimesh.Trimesh,
    travel: float,
    path: np.ndarray | None = None,
    pitch: float = 0.0,
) -> None:
    import open3d as o3d

    if (out / f"{name}.npz").exists():
        return
    scene = o3d.t.geometry.RaycastingScene(nthreads=4)
    scene.add_triangles(
        np.asarray(fixture.vertices, np.float32), np.asarray(fixture.faces, np.uint32)
    )

    def sdf(p):
        return scene.compute_signed_distance(
            np.ascontiguousarray(p, dtype=np.float32), nthreads=4, nsamples=3
        ).numpy()

    # Retain both the closest surfaces and the shoulders/teeth farther from the socket.
    cloud = trimesh.sample.sample_surface(part, 4096, seed=11)[0]
    dist = sdf(cloud)
    near = cloud[np.argsort(np.abs(dist))[:1400]]

    def spread(p, n):
        selected = [0]
        d = np.full(len(p), np.inf)
        for _ in range(n - 1):
            d = np.minimum(d, ((p - p[selected[-1]]) ** 2).sum(1))
            selected.append(int(d.argmax()))
        return p[selected]

    samples = np.vstack((spread(near, 56), spread(cloud, 24)))
    lo = part.bounds[0] - 0.004
    hi = part.bounds[1] + 0.004
    hi[2] = min(hi[2] + travel, fixture.bounds[1, 2] + 0.004)
    lo[2] = min(lo[2], -0.002)
    if (lo >= hi).any():
        raise ValueError(name)
    xyz = np.stack(
        np.meshgrid(*(np.linspace(a, b, _GRID) for a, b in zip(lo, hi)), indexing="ij"),
        -1,
    )
    field = sdf(xyz.reshape(-1, 3)).reshape(xyz.shape[:3])
    if path is None:
        path = np.zeros((32, 3))
        path[:, 2] = np.linspace(0, travel, 32)
    assert (field < 0).any() and np.isfinite(field).all() and np.isfinite(path).all()
    np.savez_compressed(
        out / f"{name}.npz",
        points=samples.astype("f"),
        lo=lo.astype("f"),
        spacing=((hi - lo) / (_GRID - 1)).astype("f"),
        sdf=field.astype("f"),
        path=path.astype("f"),
        pitch=pitch,
        travel=travel,
        watertight=fixture.is_watertight,
    )
    print(
        name,
        round(travel * 1000, 2),
        int(fixture.is_watertight),
        round(float(dist.min()) * 1e3, 3),
        flush=True,
    )


def _automate(root: Path, out: Path) -> None:
    dist = json.loads((root / "disassembly_dist.json").read_text())
    ids = sorted(
        key[6:] for key in dist if key.startswith("asset_") and key[6:].isdigit()
    )
    if len(ids) != 100:
        raise ValueError("Expected the 100 numbered AutoMate parts")
    for name in ids:
        d = root / name
        plug, socket = [
            trimesh.load(d / f"{p}.obj", force="mesh", skip_materials=True)
            for p in ("plug", "socket")
        ]
        data = json.loads((d / "disassemble_traj.json").read_text())[0]
        rot = Rotation.from_quat(np.roll(data["init_plug_quat"], -1))
        traj = rot.inv().apply(np.asarray(data["plug_pos"]) - data["init_plug_pos"])
        path = traj[np.linspace(0, len(traj) - 1, 32).round().astype(int)]
        _pack(out, name, plug, socket, dist["asset_" + name], path)


def _nist(root: Path, out: Path) -> None:
    for d, pitch in zip((4, 8, 12, 16), (0.0007, 0.00125, 0.00175, 0.002)):
        for kind in ("round", "rectangular"):
            a, b = [_usd(root, f"{kind}_{p}_{d}mm") for p in ("peg", "hole")]
            _pack(out, f"{kind}{d}", a, b, 0.009)
        nut, bolt = [_usd(root, f"{k}_m{d}") for k in ("nut", "bolt")]
        nut.apply_translation([0, 0, -nut.bounds[0, 2]])
        # Last complete turn at the threaded tip. Preserve the measured mesh phase.
        bolt.apply_translation([0, 0, pitch - bolt.bounds[1, 2]])
        _pack(out, f"nut{d}", nut, bolt, pitch, pitch=pitch)
    medium = _usd(root, "gear_medium")
    fixtures = [_usd(root, k) for k in ("gear_base", "gear_small", "gear_large")]
    offset = -np.array([0.02025, 0, 0.005])
    for mesh in [medium, *fixtures]:
        mesh.apply_translation(offset)
    _pack(out, "gear", medium, trimesh.util.concatenate(fixtures), 0.020)


def main() -> None:
    """Load user-provided Isaac assets. Only the compact packs are needed for training."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    parser.add_argument("--family", choices=("automate", "nist", "all"), default="all")
    args = parser.parse_args()
    out = args.assets / "contact"
    out.mkdir(exist_ok=True)
    if args.family != "automate":
        _nist(args.assets / "nist", out)
    if args.family != "nist":
        _automate(args.assets / "automate", out)


if __name__ == "__main__":
    main()
