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
"""Offline AutoMate mesh checks. Only test.npz, the raw CAD assets, and CPU are needed.

Use --assets with the root containing automate/<part>/{plug,socket}.obj.
Use --pack to also audit 104 and 5224 points if the P0 contact data are available.
All lengths are in meters internally. Output distances use millimeters.
"""

from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation
import trimesh as tm

__all__ = ["main"]
RAYS = np.random.default_rng(117).normal(size=(9, 3)).astype("f")
FOCUS = ("00470", "00446", "00648")
LIMIT = 0.0008
GUARD = 1.0e-7
OFFSET = np.array([0.0, 0.0, 0.068])
SOCKET = np.array([0.47, 0.0, 0.0])


def _winding(tris: np.ndarray, x: np.ndarray) -> float:
    a, b, c = np.transpose(tris - x, (1, 0, 2))
    norms = np.linalg.norm(tris - x, axis=-1)
    den = (
        np.prod(norms, axis=1)
        + np.einsum("ij,ij->i", a, b) * norms[:, 2]
        + np.einsum("ij,ij->i", b, c) * norms[:, 0]
        + np.einsum("ij,ij->i", c, a) * norms[:, 1]
    )
    return float(
        np.arctan2(np.einsum("ij,ij->i", a, np.cross(b, c)), den).sum() / (2 * np.pi)
    )


def _exact(tris: np.ndarray, q: np.ndarray):
    """Project in float64 to all socket triangles. Compare all 3 edge and face interiors."""
    a, b, c = tris.transpose(1, 0, 2)
    e = b - a
    f = c - a
    d = q - a
    n = np.cross(e, f)
    dot = lambda u, v: np.einsum("ij,ij->i", u, v)
    den = dot(n, n)
    good = den > 1e-42
    den = np.maximum(den, 1e-42)
    u = dot(np.cross(d, f), n) / den
    v = dot(np.cross(e, d), n) / den
    foot = a + u[:, None] * e + v[:, None] * f
    delta = foot - q
    dist = np.where(
        good & (u >= 0) & (v >= 0) & (u + v <= 1), dot(delta, delta), np.inf
    )
    for start, end in [(a, b), (b, c), (c, a)]:
        side = end - start
        proj = dot(q - start, side) / np.maximum(dot(side, side), 1.0e-42)
        z = start + proj.clip(0.0, 1.0)[:, None] * side
        err = z - q
        norm = dot(err, err)
        keep = norm < dist
        foot[keep] = z[keep]
        dist[keep] = norm[keep]
    j = int(dist.argmin())
    return foot[j], float(np.sqrt(dist[j])), j


def _load_geometry(root: Path, k: str, pack: Path | None):
    folder = root / "automate" / k
    p, s = [
        tm.load(folder / (a + ".obj"), force="mesh", skip_materials=True)
        for a in ("plug", "socket")
    ]
    v, inv = np.unique(s.vertices, axis=0, return_inverse=True)
    closed = bool(tm.Trimesh(v, inv.reshape(-1)[s.faces], process=False).is_volume)
    scene = o3d.t.geometry.RaycastingScene(nthreads=1)
    scene.add_triangles(np.asarray(s.vertices, "f"), np.asarray(s.faces, "I"))
    v, inv = np.unique(np.asarray(p.vertices), axis=0, return_inverse=True)
    faces = inv.reshape(-1)[p.faces]
    edges = np.unique(
        np.sort(
            np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]),
            axis=1,
        ),
        axis=0,
    )
    feature = np.vstack([v, v[edges].mean(1), v[faces].mean(1)])
    clouds = [feature]
    if pack:
        with (
            np.load(pack, allow_pickle=False) as a,
            np.load(root / "contact" / (k + ".npz"), allow_pickle=False) as b,
        ):
            same = np.vstack(
                [
                    b["points"],
                    a["points"][a["names"].tolist().index(k)],
                    tm.sample.sample_surface(p, 4096, seed=11)[0],
                    tm.sample.sample_surface(p, 1024, seed=11)[0],
                ]
            )
        if same.shape != (5224, 3):
            raise ValueError(f"Unexpected contact pack for {k}")
        clouds.append(same)
    return p, s, closed, scene, np.vstack(clouds), len(feature)


def _parity(scene, pts: np.ndarray, n: int) -> np.ndarray:
    rays = np.empty((len(pts), 6), dtype=np.float32)
    rays[:, :3] = pts
    counts = np.zeros(len(pts), dtype=np.int16)
    for ray in RAYS[:n]:
        rays[:, 3:] = ray
        counts += scene.count_intersections(rays, nthreads=1).numpy().astype("i") % 2
    return counts


def _sample(s, closed, scene, cloud, nf, rot, origin):
    # No grid lookup. Keep only the exact axis-aligned box of the socket.
    lo, hi = s.bounds
    sets = [("feature", 0, nf)]
    if len(cloud) > nf:
        sets.extend([("online", nf, nf + 104), ("same", nf, nf + 5224)])
    out = {name: [0.0, -1, -1, 0.0] for name, _, _ in sets}
    size = max(1, 150000 // len(cloud))
    for start in range(0, len(rot), size):
        batch = slice(start, start + size)
        pts = (cloud @ rot[batch].transpose(0, 2, 1) + origin[batch, None, :]).reshape(
            -1, 3
        )
        ids = np.flatnonzero(
            (pts[:, 0] >= lo[0])
            & (pts[:, 0] <= hi[0])
            & (pts[:, 1] >= lo[1])
            & (pts[:, 1] <= hi[1])
            & (pts[:, 2] >= lo[2])
            & (pts[:, 2] <= hi[2])
        )
        if not len(ids):
            continue
        xyz = pts[ids].astype("f")
        rays = 3 if closed else 9
        keep = _parity(scene, xyz, rays) > rays // 2
        if not keep.any():
            continue
        d = scene.compute_distance(xyz[keep], nthreads=1).numpy().astype(float)
        ix = ids[keep]
        point = ix % len(cloud)
        for name, first, stop in sets:
            # Confirm the winning point with the winding number and all
            # triangles in float64. Resolve candidates within the BVH guard.
            pick = np.flatnonzero(
                (point >= first) & (point < stop) & (d >= out[name][0] - GUARD)
            )
            if not len(pick):
                continue
            for i in pick[np.argsort(-d[pick])]:
                if d[i] < max(out[name][0] - GUARD, 1.0e-9):
                    break
                q = pts[ix[i]]
                winding = _winding(s.triangles, q)
                if abs(winding) <= 0.5:
                    continue
                _, depth, _ = _exact(s.triangles, q)
                if depth > out[name][0]:
                    out[name] = [
                        depth,
                        start + int(ix[i] // len(cloud)),
                        int(point[i] - first),
                        winding,
                    ]
                if depth + GUARD >= d[i]:
                    break
    return out


def _search(
    tris, s, scene, threshold: float, closed: bool, *, resolve_parity: bool = False
):
    """Visit triangle cells until a threshold witness is found or all are ruled out.

    Bounding the signed distance at the center plus the covering radius
    uses the 1-Lipschitz property on a closed socket. A non-closed socket
    can yield a positive witness but cannot be certified clear.
    """
    lo, hi = s.bounds
    ctr = 0
    branch = np.arange(len(tris), dtype=np.int32)
    for depth in range(45):
        keep = np.all(tris.max(axis=1) >= lo + threshold - GUARD, axis=1) & np.all(
            tris.min(axis=1) <= hi - threshold + GUARD, axis=1
        )
        tris = tris[keep]
        branch = branch[keep]
        if len(tris) == 0:
            break
        if len(tris) > 200000:
            return None, ctr, len(tris)
        center = tris.mean(1)
        radius = np.linalg.norm(tris - center[:, None, :], axis=2).max(1)
        pts = center.astype("f")
        dist = scene.compute_distance(pts, nthreads=1).numpy().astype(float)
        ctr += len(pts)
        n = 3 if closed else 9
        votes = _parity(scene, pts, n)
        if resolve_parity:
            # Follow-up for ambiguous ray parity. Keep the same winding > 1/2
            # convention as the witness check. Only resolve cells whose center
            # cannot reach any triangle in the enclosing ball. For open meshes
            # this remains a diagnostic without topological certification.
            mixed = (votes > 0) & (votes < n)
            check = np.flatnonzero(
                mixed & (dist > radius + GUARD) & (dist + radius + GUARD >= threshold)
            )
            for j in check:
                w = abs(_winding(s.triangles, center[j]))
                if w < (1e-5 if closed else 0.05):
                    votes[j] = 0
        signed = np.where(votes > n // 2, dist, -dist)
        candidates = np.flatnonzero(signed >= threshold - GUARD)
        if len(candidates):
            for i in candidates[np.argsort(-signed[candidates])[:12]]:
                q = center[i]
                w = _winding(s.triangles, q)
                if abs(w) > 0.5:
                    foot, mm, face = _exact(s.triangles, q)
                    if mm >= threshold:
                        return (mm, q, w, int(branch[i]), int(face)), ctr, 0
        upper = np.where((votes == 0) | (votes == n), signed, dist) + radius + GUARD
        keep = upper >= threshold
        tris = tris[keep]
        branch = branch[keep]
        if not len(tris):
            break
        longest = np.square(tris - tris[:, [1, 2, 0]]).sum(-1).argmax(1)
        a, b, c = tris[
            np.arange(len(tris))[None], (longest[None] + np.arange(3)[:, None]) % 3
        ]
        mid = (a + b) * 0.5
        tris = np.concatenate(
            [np.stack([a, mid, c], 1), np.stack([b, mid, c], 1)], axis=0
        )
        branch = np.tile(branch, 2)
    return None, ctr, len(tris)


def _bracket(tris, s, scene, lower: float) -> tuple[float, float]:
    """Bound the maximum depth of a violating pose, to one micrometer if resolved."""
    hi = max(0.0016, 2 * lower)
    for j in range(20):
        tested = hi if j == 0 else (hi + lower) * 0.5
        hit, _, n = _search(tris, s, scene, tested, True)
        if n:
            return lower, float("nan")
        if hit is None:
            hi = tested
        else:
            lower = max(lower, hit[0])
            if j == 0:
                return lower, float("nan")
        if hi - lower < 1.0e-6:
            break
    return lower, hi


def _load(path: Path):
    with np.load(path, allow_pickle=False) as a:
        names = a["part"].astype(str)
        if path.stem.startswith("ctrl_"):
            q = a["states"]
            assert names.ndim == 1 and q.shape == (151, len(names), 16)
            assert all(len(k) == 5 and k.isdecimal() for k in names)
            poses = q[:, :, 9:16].astype(float)
            assert (
                np.isfinite(poses).all()
                and np.max(abs(np.linalg.norm(poses[:, :, 3:], axis=2) - 1)) <= 1e-3
            )
            assert a["strict"].shape == a["peak"].shape == (len(names),)
            assert np.isfinite(a["peak"]).all() and np.isin(a["strict"], [0, 1]).all()
            return (
                names,
                poses,
                a["strict"].astype(bool),
                a["peak"].astype(float) * 1e-6,
            )
        q = a["qpos"]
        init = a["initial"]
        tr = a["trace"]
        if (
            names.ndim != 1
            or q.shape != (150, len(names), 16)
            or init.shape[0] != len(names)
            or init.shape[1] < 16
            or tr.shape[:2] != (150, len(names))
            or tr.shape[2] < 8
        ):
            raise ValueError(f"Invalid AutoMate test shapes in {path}")
        if any(len(k) != 5 or not k.isdecimal() for k in names):
            raise ValueError(f"Expected five-digit part IDs in {path}")
        poses = np.concatenate([init[None, :, 9:16], q[:, :, 9:16]], axis=0).astype(
            float
        )
        norms = np.linalg.norm(poses[:, :, 3:], axis=2)
        if (
            not np.isfinite(poses).all()
            or not np.isfinite(tr[:, :, [3, 7]]).all()
            or np.max(abs(norms - 1.0)) > 1e-3
            or not np.isin(tr[-1, :, 3], [0, 1]).all()
        ):
            raise ValueError(f"Invalid pose or trace in {path}")
        return (
            names,
            poses,
            tr[-1, :, 3].astype(bool),
            tr[:, :, 7].max(axis=0).astype(float) * 1e-6,
        )


def _part(job):
    k, samples, assets, pack, all_parts, near = job
    p, s, closed, scene, cloud, nf = _load_geometry(assets, k, pack)
    results = []
    for label, i, x, strict, peak in samples:
        rot = Rotation.from_quat(x[:, 3:], scalar_first=True).as_matrix()
        origin = x[:, :3] - SOCKET - rot[:, :, 2] * 0.068
        sample = _sample(s, closed, scene, cloud, nf, rot, origin)
        risk = max([peak] + [v[0] for v in sample.values()])
        selected = bool(all_parts or k in FOCUS or risk >= near)
        report = dict(
            model=label,
            scene=i,
            part=k,
            strict=int(strict),
            online_grid_mm=peak * 1000,
            socket_closed=int(closed),
            feature_points=nf,
        )
        for key, (d, step, point, wn) in sample.items():
            report.update(
                {
                    key + "_mm": d * 1000,
                    key + "_frame": step,
                    key + "_point": point,
                    key + "_winding": wn,
                }
            )
        checks = unresolved = 0
        hits = []
        if selected:
            for t, (r, b) in enumerate(zip(rot, origin)):
                mesh = p.triangles @ r.T + b
                hit, n, left = _search(mesh, s, scene, LIMIT, closed)
                checks += n
                if left:
                    hit, n, left = _search(
                        mesh, s, scene, LIMIT, closed, resolve_parity=True
                    )
                    checks += n
                    unresolved += int(left > 0)
                if hit is None:
                    continue
                dist, pt, w, source, target = hit
                lower = max([dist] + [v[0] for v in sample.values() if v[1] == t])
                lb, ub = (
                    _bracket(mesh, s, scene, lower) if closed else (lower, float("nan"))
                )
                hits.append(
                    dict(
                        model=label,
                        scene=i,
                        part=k,
                        frame=t,
                        plug_face=source,
                        socket_face=target,
                        winding=w,
                        depth_mm=dist * 1000,
                        lb_mm=lb * 1000,
                        ub_mm=ub * 1000,
                        x_mm=pt[0] * 1000,
                        y_mm=pt[1] * 1000,
                        z_mm=pt[2] * 1000,
                    )
                )
        veto = bool(hits or any(v[0] >= LIMIT for v in sample.values()))
        report.update(
            adaptive_frames=len(x) if selected else 0,
            center_queries=checks,
            unresolved_frames=unresolved,
            hit_frames=len(hits),
            veto=int(veto),
            post_audit=int(bool(strict) and not veto),
        )
        results.append((report, hits))
    return results


def _write(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    """Audit one or many public AutoMate test archives, preserving their scores."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument(
        "--pack",
        type=Path,
        help="Optional P0 supplement or combined pack, for 104 / 5224 point columns.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Fresh audit directory. Never overwrite an earlier audit.",
    )
    parser.add_argument(
        "--near-mm",
        type=float,
        default=0.48,
        help="Refine all 151 poses in a scene if any screen reaches this depth.",
    )
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument(
        "--all",
        action="store_true",
        help="Refine every scene, in addition to sampling every scene.",
    )
    parser.add_argument(
        "--parts",
        type=str,
        nargs="+",
        help="Optional part selection, only for local diagnostics.",
    )
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out must name a new directory")
    if args.jobs < 1 or not 0.0 <= args.near_mm <= 0.8:
        parser.error("Use positive --jobs and 0 <= --near-mm <= .8.")
    if args.out.resolve().is_relative_to(args.assets.resolve()) or any(
        args.out.resolve().is_relative_to(f.parent.resolve()) for f in args.files
    ):
        parser.error(
            "Select a separate output directory outside input and asset folders"
        )
    data = {}
    manifest = {}
    group = {}
    for f in args.files:
        label = f.parent.name if f.stem == "test" else f.stem
        if label in manifest:
            parser.error(f"Duplicate test label {label}")
        names, poses, strict, peak = _load(f)
        manifest[label] = dict(
            sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
            n=len(names),
            initial_sha256=hashlib.sha256(poses[0].tobytes()).hexdigest(),
        )
        for j, k in enumerate(names.tolist()):
            if args.parts and k not in args.parts:
                continue
            group.setdefault(k, []).append(
                (label, j, poses[:, j], bool(strict[j]), float(peak[j]))
            )
    keys = [k for k in FOCUS if k in group] + sorted(set(group) - set(FOCUS))
    if not keys:
        parser.error("No matching part IDs")
    args.out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        work = [
            (k, group[k], args.assets, args.pack, args.all, args.near_mm * 0.001)
            for k in keys
        ]
        combined = []
        for k, rows in zip(keys, pool.map(_part, work)):
            combined.extend(rows)
            print(
                k,
                len(rows),
                [
                    (r["model"], r["scene"], r["hit_frames"])
                    for r, h in rows
                    if r["veto"]
                ],
                flush=True,
            )
    details = sorted([r for r, h in combined], key=lambda r: (r["model"], r["scene"]))
    hits = sorted(
        [item for r, h in combined for item in h],
        key=lambda x: (x["model"], x["scene"], x["frame"]),
    )
    summary = {
        "near_mm": args.near_mm,
        "all": args.all,
        "parts": args.parts,
        "inputs": manifest,
        "groups": {},
    }
    for label in manifest:
        rows = [r for r in details if r["model"] == label]
        summary["groups"][label] = dict(
            n=len(rows),
            online_strict=sum(r["strict"] for r in rows),
            rescored=sum(r["post_audit"] for r in rows),
            online_failed=[r["scene"] for r in rows if not r["strict"]],
            veto_new=[r["scene"] for r in rows if r["strict"] and r["veto"]],
            veto_already_failed=[
                r["scene"] for r in rows if not r["strict"] and r["veto"]
            ],
            adaptive_scenes=[r["scene"] for r in rows if r["adaptive_frames"]],
            adaptive_frames=sum(r["adaptive_frames"] for r in rows),
            unresolved_frames=sum(r["unresolved_frames"] for r in rows),
            non_closed_sockets=sum(1 - r["socket_closed"] for r in rows),
        )
        if not args.parts:
            assert len(rows) == manifest[label]["n"]
        print(label, summary["groups"][label], flush=True)
    _write(args.out / "scenes.csv", details, list(details[0]))
    _write(
        args.out / "hits.csv",
        hits,
        [
            "model",
            "scene",
            "part",
            "frame",
            "plug_face",
            "socket_face",
            "winding",
            "depth_mm",
            "lb_mm",
            "ub_mm",
            "x_mm",
            "y_mm",
            "z_mm",
        ],
    )
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
