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

"""Screen prepared DexUni bodies for COMs outside their collision solids."""

from __future__ import annotations

from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
import trimesh

from _collision_sources import _frame_links, _sources
from run_trials import _COM_TOLERANCE_M, _collision_severity, _solver_path, _write

__all__ = []


def _surface_distance(triangles: np.ndarray, point: np.ndarray) -> float:
    # Trimesh uses absolute thresholds for the barycentric tests. Normalize
    # each face separately so small triangles in a large mesh stay resolvable.
    origin = triangles[:, 0]
    scale = np.ptp(triangles, axis=1).max(axis=1)
    if np.any(scale <= 0):
        raise ValueError("Degenerate collision triangle")
    local = (point - origin) / scale[:, None]
    nearest = trimesh.triangles.closest_point(
        (triangles - origin[:, None]) / scale[:, None, None], local
    )
    return float((np.linalg.norm(nearest - local, axis=1) * scale).min())


def _convex_distance(vertices: np.ndarray, point: np.ndarray) -> float:
    """Euclidean distance to the solid. Facet violations alone understate corner gaps."""
    hull = ConvexHull(vertices)
    if (hull.equations[:, :3] @ point + hull.equations[:, 3]).max() <= 0:
        return 0.0
    return _surface_distance(vertices[hull.simplices], point)


def _inside_mesh(triangles: np.ndarray, point: np.ndarray) -> bool:
    """Use signed solid angles for closed meshes away from the surface."""
    # Overlapping outward shells add their winding numbers. An oppositely
    # oriented inner shell still cancels the outer shell inside a cavity.
    rays = triangles - point
    rays /= np.linalg.norm(rays, axis=2, keepdims=True)
    a, b, c = rays.transpose(1, 0, 2)
    denominator = 1.0 + (a * b + b * c + c * a).sum(axis=1)
    angles = 2.0 * np.arctan2(np.linalg.det(rays), denominator)
    winding = angles.sum() / (4.0 * np.pi)
    return bool(abs(winding) > 0.5)


def _piece(shape, com: np.ndarray) -> tuple[float, np.ndarray]:
    """Test in shape coordinates and return vertices in the common body frame."""
    pose = np.asarray(shape.local_pose, dtype=float)
    rot, shift = pose[:3, :3], pose[:3, 3]
    if (
        pose.shape != (4, 4)
        or not np.isfinite(pose).all()
        or not np.allclose(pose[3], [0, 0, 0, 1])
        or not np.allclose(rot.T @ rot, np.eye(3), atol=2e-5)
        or np.linalg.det(rot) <= 0
    ):
        raise ValueError("Invalid collision pose")
    point = (com - shift) @ rot
    kind = shape.shape_type.name
    if kind == "BOX":
        half = np.asarray(shape.half_extents, dtype=float)
        if not (half > 0).all():
            raise ValueError("Invalid collision box")
        distance = np.linalg.norm(np.maximum(np.abs(point) - half, 0))
        vertices = trimesh.creation.box(2 * half).vertices
    elif kind in ("SPHERE", "CAPSULE"):
        radius = float(shape.radius)
        half = float(shape.half_height) if kind == "CAPSULE" else 0.0
        if radius <= 0 or half < 0:
            raise ValueError("Invalid radius or half height")
        point[2] -= np.clip(point[2], -half, half)
        distance = max(0.0, np.linalg.norm(point) - radius)
        sphere = trimesh.creation.icosphere(radius=radius).vertices
        vertices = np.vstack([sphere + [0, 0, z] for z in (-half, half)])
    elif kind == "CONVEX" and getattr(shape, "radius", None) is not None:
        # Newton cylinders expose a circumscribed convex proxy for planning.
        radius, half = float(shape.radius), float(shape.half_height)
        if not (radius > 0 and half > 0):
            raise ValueError("Invalid cylinder dimensions")
        distance = np.hypot(
            max(0.0, np.linalg.norm(point[:2]) - radius), max(0.0, abs(point[2]) - half)
        )
        vertices = trimesh.creation.cylinder(radius, 2 * half, sections=128).vertices
    elif kind in ("CONVEX", "MESH"):
        # get_*_collision_shapes has applied mesh scaling already.
        vertices = np.asarray(shape.vertices, dtype=float)
        if kind == "CONVEX":
            distance = _convex_distance(vertices, point)
        else:
            mesh = trimesh.Trimesh(vertices, np.asarray(shape.triangles))
            if not mesh.is_watertight or not mesh.is_winding_consistent:
                raise ValueError("Triangle mesh has no reliable closed interior")
            distance = _surface_distance(mesh.triangles, point)
            if distance > _COM_TOLERANCE_M and _inside_mesh(mesh.triangles, point):
                distance = 0.0
    else:
        raise ValueError(f"Unsupported collision geometry {kind}")
    if not np.isfinite(distance) or not np.isfinite(vertices).all():
        raise ValueError("Nonfinite collision geometry")
    return float(distance), vertices @ rot.T + shift


def _classify(com: np.ndarray, shapes: list) -> dict:
    """COM outside every individual piece can still be inside the combined hull."""
    if com.shape != (3,) or not np.isfinite(com).all() or not shapes:
        raise ValueError("Missing finite COM or collision pieces")
    parts = [_piece(shape, com) for shape in shapes]
    nearest = min(range(len(parts)), key=lambda i: parts[i][0])
    distance = parts[nearest][0]
    if distance <= _COM_TOLERANCE_M:
        return {"status": "inside"}
    vertices = parts[0][1] if len(parts) == 1 else np.vstack([v for _, v in parts])
    # Each individual convex solid is already its own hull.
    if len(shapes) == 1 and shapes[0].shape_type.name != "MESH":
        hull_distance = distance
    else:
        hull_distance = _convex_distance(vertices, com)
    finding = {
        "status": "outside_hull" if hull_distance > _COM_TOLERANCE_M else "gap",
        "nearest_shape": shapes[nearest].name or f"shape_{nearest}",
        "distance_mm": 1000 * distance,
        "hull_distance_mm": 1000 * hull_distance,
    }
    if finding["status"] == "outside_hull":
        # Measure the entire body's collision geometry in its local frame.
        diagonal = float(np.linalg.norm(np.ptp(vertices, axis=0)))
        if not 0 < diagonal < np.inf:
            raise ValueError("Invalid collision bounding box")
        finding.update(
            bbox_diagonal_mm=1000 * diagonal, hull_offset_ratio=hull_distance / diagonal
        )
    return finding


def _rigid_shapes(entity, uid: str) -> list:
    # Prefer enabled, cooked Newton parts over the often merged authoring mesh.
    from embodichain.lab.sim.objects.backends.collision import (
        _from_newton_shapes,
        collision_shapes_from_entity,
    )

    binding = getattr(entity, "_physics_binding", None)
    model = getattr(getattr(binding, "_runtime", None), "model", None)
    if model is not None and getattr(binding, "shape_ids", None) is not None:
        return _from_newton_shapes(model, binding.shape_ids)
    return collision_shapes_from_entity(entity, object_uid=uid)


def _inspect_scene(sim, directory: Path, owners: list[str]) -> None:
    """Read the prepared model before replay. Emit all findings from this scene."""
    if not sim.is_newton_backend or sim.sim_config.num_envs != 1:
        raise ValueError(
            "Collision review requires a single prepared Newton environment"
        )
    path, feedback = _solver_path(
        sim.spawn_result.get_solver_diagnostics(include_options=True)
    )
    rows = []

    def inspect_body(uid, cfg, link, position, get_shapes, frames=()):
        row = {"uid": uid, "link": link}
        try:
            com = np.asarray(position, dtype=float)
            shapes = get_shapes()
            row["pieces"] = len(shapes)
            if not shapes and link in frames:
                row["status"] = "helper_frame"
            elif not shapes:
                raise ValueError(
                    "No enabled collision shapes. Check the source geometry and collision flags."
                )
            else:
                row.update(_classify(com, shapes))
                row["com_mm"] = (1000 * com).tolist()
        except (ValueError, RuntimeError, TypeError, IndexError, ImportError) as exc:
            row.update(status="unresolved", error=str(exc)[:400])
        if row["status"] not in ("inside", "helper_frame"):
            row["severity"] = _collision_severity(row)
            try:
                row.update(_sources(cfg, link, owners))
            except (
                OSError,
                ValueError,
                KeyError,
                TypeError,
                AttributeError,
                ImportError,
            ) as exc:
                # Attribution failures must preserve the measured geometry finding.
                row.update(files=owners, assets=[], source_error=str(exc))
        rows.append(row)

    for uids, get in (
        (sim.get_robot_uid_list(), sim.get_robot),
        (sim.get_articulation_uid_list(), sim.get_articulation),
    ):
        for uid in uids:
            robot = get(uid)
            links = robot.get_newton_link_properties()
            frames = _frame_links(robot.cfg)
            for name, body in zip(robot.link_names, links, strict=True):
                inspect_body(
                    uid,
                    robot.cfg,
                    name,
                    body.com_position,
                    lambda: robot.get_link_collision_shapes(name),
                    frames,
                )
    for uid in sim.get_rigid_object_uid_list():
        obj = sim.get_rigid_object(uid)
        if not obj.is_non_dynamic:
            com = obj.body_data.com_pose[0, :3].detach().cpu().numpy()
            inspect_body(
                uid, obj.cfg, None, com, lambda: _rigid_shapes(obj._entities[0], uid)
            )
    for uid in sim.get_rigid_object_group_uid_list():
        group = sim.get_rigid_object_group(uid)
        if not group.is_non_dynamic:
            positions = group.get_com_pose()[0, :, :3].detach().cpu().numpy()
            for (key, cfg), entity, com in zip(
                group.cfg.rigid_objects.items(),
                group._entities[0],
                positions,
                strict=True,
            ):
                inspect_body(
                    f"{uid}/{key}", cfg, None, com, lambda: _rigid_shapes(entity, uid)
                )
    _write(
        directory / "collision.json",
        dict(
            dexsim=version("dexsim-engine"),
            solver=path,
            two_way=feedback,
            tolerance_m=_COM_TOLERANCE_M,
            bodies=rows,
        ),
    )
