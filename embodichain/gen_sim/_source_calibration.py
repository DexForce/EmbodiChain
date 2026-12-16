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

"""Fit a generated scene export into a calibrated source camera and tabletop.

A single photograph fixes object directions but not metric scale. When the
source camera and tabletop are known, each observed object is rescaled and
placed on the tabletop so that its projection reproduces its validated image
mask. The generated table is resized to the calibrated tabletop. An
articulated asset keeps its generated size, at which its joints are authored:
its proxy mesh is placed the same way and its native root follows the proxy.

The fit trusts the generated heading as long as it can reproduce the mask. A
rigid object whose bounding box cannot be matched at that heading is turned
about the vertical to the heading that overlaps its mask best; fitting a scale
to a box the object does not resemble would otherwise return an arbitrary size.

A floor object, which the image border often cuts off, stands on the ground
plane and is fitted to the sides of its mask's bounding box the border leaves.
"""

from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path
from typing import Any
import warnings

__all__: list[str] = []

_SCHEMA = "embodichain.gensim-source-calibration/v1"
# A fit reproduces its mask when the projected bounding box differs from the
# mask's by at most this fraction of the mask's width and height.
_EXTENT_TOLERANCE = 0.1
# Headings tried, about the vertical, for an object the generated one fails.
_HEADING_STEP_DEG = 5


def load_source_calibration(path: Path) -> dict[str, Any]:
    """Read and validate a source camera/tabletop calibration file.

    Args:
        path: JSON with ``image_size``, ``camera`` (``position``, ``forward``,
            ``left``, ``fovy_deg``), ``table`` (``center_xy``, ``size_xy``,
            ``surface_z``, ``thickness``) and ``scene_yaw_deg``.

    Returns:
        The validated calibration mapping.

    Raises:
        ValueError: The file is not a complete calibration.
    """
    value = json.loads(Path(path).read_text())
    if value.get("schema_version") != _SCHEMA:
        raise ValueError(f"source calibration must declare {_SCHEMA}")
    camera, table = value.get("camera", {}), value.get("table", {})
    required = (
        len(value.get("image_size", [])) == 2
        and all(len(camera.get(k, [])) == 3 for k in ("position", "forward", "left"))
        and float(camera.get("fovy_deg", 0)) > 0
        and len(table.get("center_xy", [])) == 2
        and len(table.get("size_xy", [])) == 2
        and float(table.get("thickness", 0)) > 0
        and "surface_z" in table
        and "scene_yaw_deg" in value
    )
    if not required:
        raise ValueError("source calibration is missing camera, table or scene yaw")
    return value


class _Camera:
    """Pinhole camera with RoboTwin-style forward/left/up axes."""

    def __init__(self, calibration: dict[str, Any]) -> None:
        import numpy as np

        camera = calibration["camera"]
        self.position = np.asarray(camera["position"], dtype=float)
        self.forward = np.asarray(camera["forward"], dtype=float)
        self.forward /= np.linalg.norm(self.forward)
        self.left = np.asarray(camera["left"], dtype=float)
        self.left /= np.linalg.norm(self.left)
        self.up = np.cross(self.forward, self.left)
        width, height = calibration["image_size"]
        self.focal = (height / 2) / math.tan(math.radians(camera["fovy_deg"]) / 2)
        self.center = (width / 2, height / 2)

    def project(self, points: Any) -> tuple[Any, Any]:
        """Return pixel coordinates and depths of world points."""
        import numpy as np

        offset = np.asarray(points, dtype=float) - self.position
        depth = offset @ self.forward
        u = self.center[0] - self.focal * (offset @ self.left) / depth
        v = self.center[1] - self.focal * (offset @ self.up) / depth
        return np.stack([u, v], axis=-1), depth

    def plane_hit(self, u: float, v: float, z: float) -> Any:
        """Intersect the pixel ray with the horizontal plane at height ``z``."""
        direction = (
            self.forward
            + (self.center[0] - u) / self.focal * self.left
            + (self.center[1] - v) / self.focal * self.up
        )
        return self.position + direction * (z - self.position[2]) / direction[2]


def _mask_bbox(path: Path, image_size: tuple[int, int]) -> list[float]:
    """Return the mask bounding box in calibrated image pixels."""
    import numpy as np
    from PIL import Image

    with Image.open(path) as image:
        mask = np.asarray(image.convert("L")) > 127
        width, height = image.size
    rows, cols = np.nonzero(mask)
    if rows.size == 0:
        raise ValueError(f"Empty object mask: {path}")
    sx, sy = image_size[0] / width, image_size[1] / height
    return [
        cols.min() * sx,
        rows.min() * sy,
        (cols.max() + 1) * sx,
        (rows.max() + 1) * sy,
    ]


def _mask_overlap(
    points: Any, camera: _Camera, mask: Path, image_size: tuple[int, int]
) -> float:
    """Return the IoU of the mask and the projected convex outline of ``points``."""
    import numpy as np
    from PIL import Image, ImageDraw
    from scipy.spatial import ConvexHull

    pixels, depth = camera.project(points)
    if np.any(depth <= 0):
        return 0.0
    with Image.open(mask) as image:
        observed = (
            np.asarray(image.convert("L").resize(image_size, Image.NEAREST)) > 127
        )
    outline = pixels[ConvexHull(pixels).vertices]
    canvas = Image.new("L", image_size, 0)
    ImageDraw.Draw(canvas).polygon([tuple(pixel) for pixel in outline], fill=255)
    drawn = np.asarray(canvas) > 127
    return float((drawn & observed).sum() / max(1, (drawn | observed).sum()))


def _fit_heading(
    vertices: Any,
    bbox: list[float],
    camera: _Camera,
    surface_z: float,
    clearance: float,
    mask: Path,
    image_size: tuple[int, int],
) -> tuple[dict[str, Any], Any]:
    """Fit an object, turning it about the vertical when its heading fails.

    The generated heading is kept while its fit reproduces the mask's bounding
    box. Otherwise every heading on a regular grid is fitted, and among those
    that do reproduce the box the one whose projected outline overlaps the
    mask most is taken. A bounding box alone cannot tell a heading from its
    mirror image or half turn; the outline can, for an object that is not
    symmetric.

    Returns:
        The fit, with ``heading_offset_deg`` and ``matches_mask``, and the
        rotation applied about the vertical. When no heading matches, the
        generated heading's fit is returned with ``matches_mask`` false.
    """
    import numpy as np
    from scipy.spatial.transform import Rotation

    generated = _fit_object(vertices, bbox, camera, surface_z, clearance)
    best = (generated, np.eye(3), 0.0)
    if generated["relative_extent_error"] > _EXTENT_TOLERANCE:
        best_overlap = -1.0
        for degrees in range(_HEADING_STEP_DEG, 360, _HEADING_STEP_DEG):
            turn = Rotation.from_euler("z", degrees, degrees=True).as_matrix()
            turned = vertices @ turn.T
            fit = _fit_object(turned, bbox, camera, surface_z, clearance)
            if fit["relative_extent_error"] > _EXTENT_TOLERANCE:
                continue
            placed = turned * fit["scale"]
            placed = placed + np.array(
                [*fit["position"][:2], surface_z + clearance - placed[:, 2].min()]
            )
            overlap = _mask_overlap(placed, camera, mask, image_size)
            if overlap > best_overlap:
                best_overlap, best = overlap, (fit, turn, float(degrees))
    fit, turn, degrees = best
    return (
        {
            **fit,
            "heading_offset_deg": degrees,
            "matches_mask": bool(fit["relative_extent_error"] <= _EXTENT_TOLERANCE),
        },
        turn,
    )


def _world_vertices(
    entry: dict[str, Any], export: Path, yaw: Any, *, sample: bool = True
) -> Any:
    """Body-frame mesh vertices rotated into the calibrated world.

    With ``sample`` at most 4000 evenly spaced vertices are kept, enough for an
    image fit but not for the exact lowest point.
    """
    import numpy as np
    from scipy.spatial.transform import Rotation
    from ._run_binding import _EULER, _z_up_mesh

    vertices = np.asarray(_z_up_mesh(entry, export).vertices)
    rotation = Rotation.from_euler(
        _EULER, entry.get("init_rot", [0, 0, 0]), degrees=True
    ).as_matrix()
    if sample and len(vertices) > 4000:
        vertices = vertices[np.linspace(0, len(vertices) - 1, 4000).astype(int)]
    return vertices @ (yaw @ rotation).T


def _top(entry: dict[str, Any], export: Path) -> float:
    """World height of the highest vertex of an exported object."""
    import numpy as np

    vertices = _world_vertices(entry, export, np.eye(3), sample=False)
    return float(vertices[:, 2].max()) + float(entry.get("init_pos", [0, 0, 0])[2])


def _fit_object(
    vertices: Any,
    bbox: list[float],
    camera: _Camera,
    surface_z: float,
    clearance: float,
    *,
    fixed_scale: bool = False,
) -> dict[str, Any]:
    """Fit uniform scale and tabletop XY so the projection matches ``bbox``.

    With ``fixed_scale`` the object keeps its size and only its tabletop XY is
    fitted, to the centre of ``bbox``; the reported extent error still compares
    its projected size with the box.
    """
    import numpy as np
    from scipy.optimize import least_squares

    target = np.array(
        [
            (bbox[0] + bbox[2]) / 2,
            (bbox[1] + bbox[3]) / 2,
            bbox[2] - bbox[0],
            bbox[3] - bbox[1],
        ]
    )

    def place(params: Any) -> Any:
        scale = 1.0 if fixed_scale else math.exp(params[0])
        points = vertices * scale
        offset = np.array(
            [params[1], params[2], surface_z + clearance - points[:, 2].min()]
        )
        return points + offset, offset, scale

    def residual(params: Any) -> Any:
        points, _, _ = place(params)
        pixels, depth = camera.project(points)
        if np.any(depth <= 0):
            return np.full(4, 1e3)
        low, high = pixels.min(axis=0), pixels.max(axis=0)
        error = np.array([*(low + high) / 2, *(high - low)]) - target
        if fixed_scale:
            error[2:] = 0.0
        return error

    bottom = camera.plane_hit((bbox[0] + bbox[2]) / 2, bbox[3], surface_z)
    start = np.array([0.0, bottom[0], bottom[1]])
    pixels, _ = camera.project(place(start)[0])
    extent = np.ptp(pixels, axis=0)
    start[0] = math.log(
        max(1e-3, float(np.mean(target[2:] / np.maximum(extent, 1e-6))))
    )
    start[1:] = camera.plane_hit(*target[:2], surface_z)[:2]
    solution = least_squares(residual, start, x_scale=[0.3, 0.05, 0.05])
    error = residual(solution.x)
    if fixed_scale:
        pixels, _ = camera.project(place(solution.x)[0])
        error[2:] = np.ptp(pixels, axis=0) - target[2:]
    _, offset, scale = place(solution.x)
    return {
        "position": offset.tolist(),
        "scale": float(scale),
        "center_error_px": float(np.hypot(*error[:2])),
        "relative_extent_error": float(np.max(np.abs(error[2:]) / target[2:])),
        "reference_bbox_px": [float(x) for x in bbox],
    }


_FLOOR_Z = 0.0
"""Height of the ground plane, which the room floor shows, in the world frame."""

_BORDER_PX = 1.0
"""A mask side this close to the image border may be cut off by it."""


def _fit_floor_object(
    vertices: Any,
    bbox: list[float],
    camera: _Camera,
    image_size: tuple[int, int],
    clearance: float,
) -> dict[str, Any] | None:
    """Fit uniform scale and ground-plane XY to a mask the image border cuts.

    A floor object beside the table is often partly outside the image. Its
    projected outline is clipped at the border that cuts its mask before its
    bounding box is compared with the mask's, so each other side measures the
    visible part, wherever the object's own extremes fall. Three such sides
    fix the scale and the position on the ground.

    Args:
        vertices: Body-frame vertices rotated into the calibrated world.
        bbox: Mask bounding box in calibrated image pixels.
        camera: Calibrated source camera.
        image_size: Calibrated image width and height.
        clearance: Gap above the ground plane in metres.

    Returns:
        The fit, or None when the border cuts more than one side of the mask
        or no placement in front of the camera reproduces its other sides.
    """
    import numpy as np
    from scipy.optimize import least_squares
    from shapely.geometry import MultiPoint, box

    target = np.asarray(bbox, dtype=float)
    border = np.array([0.0, 0.0, *image_size])
    cut = np.abs(target - border) <= _BORDER_PX
    if cut.sum() > 1:
        return None
    # Only the cutting border clips: past another side the outline stays
    # whole, so a fit that overshoots that side of the image still sees it.
    far = 1e9
    window = box(*np.where(cut, border, [-far, -far, far, far]))

    def place(params: Any) -> Any:
        scale = math.exp(params[0])
        points = vertices * scale
        offset = np.array(
            [params[1], params[2], _FLOOR_Z + clearance - points[:, 2].min()]
        )
        return points + offset, offset, scale

    def visible(params: Any) -> Any:
        """Bounds of the clipped outline.

        None when a vertex is not finite or not in front of the camera, or
        when clipping leaves nothing.
        """
        points, _, _ = place(params)
        if not np.isfinite(points).all():
            return None
        pixels, depth = camera.project(points)
        if np.any(depth <= 0):
            return None
        outline = MultiPoint(pixels).convex_hull.intersection(window)
        return None if outline.is_empty else np.asarray(outline.bounds)

    def residual(params: Any) -> Any:
        bounds = visible(params)
        return np.full(4, 1e3) if bounds is None else bounds - target

    # Where a vertex is behind the camera the residual is constant and gives
    # the solver no direction, so the start, at the generated size on the
    # ground below the mask's centre, shrinks until every vertex is in front.
    centre = camera.plane_hit(
        (target[0] + target[2]) / 2, (target[1] + target[3]) / 2, _FLOOR_Z
    )
    start = np.array([0.0, *centre[:2]])
    for _ in range(30):
        if visible(start) is not None:
            break
        start[0] -= math.log(2.0)
    else:
        return None
    solution = least_squares(residual, start, x_scale=[0.3, 0.05, 0.05])
    # The fit counts when it reproduces each side to within the tolerance of
    # the mask's width (left, right) or height (top, bottom).
    bounds = visible(solution.x)
    extent = np.tile(target[2:] - target[:2], 2)
    if bounds is None or (np.abs(bounds - target) / extent).max() > _EXTENT_TOLERANCE:
        return None
    _, offset, scale = place(solution.x)
    return {
        "position": offset.tolist(),
        "scale": float(scale),
        "border_sides": [
            side for side, on in zip(("left", "top", "right", "bottom"), cut) if on
        ],
        "side_error_px": float(np.abs(solution.fun).max()),
        "reference_bbox_px": [float(x) for x in bbox],
    }


def _beside_table(
    centre: Any, generated: tuple[Any, Any], calibrated: tuple[Any, Any]
) -> Any:
    """Move a point with the table from its generated to its calibrated footprint.

    Per horizontal axis, a point beyond a table edge keeps its distance from
    that edge, and a point within the table keeps its fraction of the width.

    Args:
        centre: Generated XY point.
        generated: Generated table footprint ``(low_xy, high_xy)``.
        calibrated: Calibrated table footprint ``(low_xy, high_xy)``.

    Returns:
        The calibrated XY point.
    """
    import numpy as np

    (low, high), (new_low, new_high) = generated, calibrated
    fraction = (centre - low) / np.maximum(high - low, 1e-9)
    return np.where(
        centre > high,
        new_high + centre - high,
        np.where(
            centre < low,
            new_low + centre - low,
            new_low + fraction * (new_high - new_low),
        ),
    )


def _calibrate_articulation(
    entry: dict[str, Any],
    export: Path,
    mask: Path,
    camera: _Camera,
    yaw: Any,
    calibration: dict[str, Any],
    clearance: float,
    support_z: float,
    generated_support_z: float | None,
) -> dict[str, Any]:
    """Place one exported articulation by fitting its proxy mesh.

    An exported articulation is a native USD root plus a proxy mesh that shows
    where it stands. The proxy is fitted like a rigid object on its support,
    except that the asset keeps its generated size: its joints and link frames
    are authored at that size. The root then follows the proxy rigidly.

    Args:
        entry: Articulation entry of the export, updated in place.
        export: Directory the export's mesh paths are relative to.
        mask: The articulation's image mask.
        camera: Source camera.
        yaw: Scene yaw rotation matrix.
        calibration: Result of :func:`load_source_calibration`.
        clearance: Release gap above the support in metres.
        support_z: Calibrated height of the surface it stands on.
        generated_support_z: Height of that surface in the generated scene, if
            known.

    Returns:
        The fit of the proxy, as reported for rigid objects.
    """
    import numpy as np
    from scipy.spatial.transform import Rotation
    from ._run_binding import _EULER

    if "proxy_glb_fpath" not in entry or "proxy_init_pos" not in entry:
        raise ValueError(
            f"Calibrated articulation {entry['uid']!r} exports no proxy mesh"
        )
    proxy = {
        "shape": {"fpath": entry["proxy_glb_fpath"]},
        "body_scale": entry.get("proxy_body_scale", [1, 1, 1]),
        "init_rot": entry.get("proxy_init_rot", entry.get("init_rot", [0, 0, 0])),
    }
    fit = _fit_object(
        _world_vertices(proxy, export, yaw),
        _mask_bbox(mask, tuple(calibration["image_size"])),
        camera,
        support_z,
        clearance,
        fixed_scale=True,
    )
    if entry.get("init_local_pose") is not None:
        root = np.asarray(entry["init_local_pose"], dtype=float)
    else:
        root = np.eye(4)
        root[:3, :3] = Rotation.from_euler(
            _EULER, entry.get("init_rot", [0, 0, 0]), degrees=True
        ).as_matrix()
        root[:3, 3] = entry["init_pos"]
    moved = np.eye(4)
    moved[:3, :3] = yaw @ root[:3, :3]
    moved[:3, 3] = np.asarray(fit["position"]) + yaw @ (
        root[:3, 3] - np.asarray(entry["proxy_init_pos"], dtype=float)
    )
    if generated_support_z is not None:
        # The proxy origin need not sit at the proxy's base, so the root keeps
        # the height it was generated at above its support.
        moved[2, 3] = support_z + (root[2, 3] - generated_support_z)
    proxy_rotation = (
        yaw @ Rotation.from_euler(_EULER, proxy["init_rot"], degrees=True).as_matrix()
    )
    entry["init_local_pose"] = moved.tolist()
    entry["init_pos"] = moved[:3, 3].tolist()
    entry["init_rot"] = (
        Rotation.from_matrix(moved[:3, :3]).as_euler(_EULER, degrees=True).tolist()
    )
    entry["proxy_init_rot"] = (
        Rotation.from_matrix(proxy_rotation).as_euler(_EULER, degrees=True).tolist()
    )
    entry["proxy_init_pos"] = fit["position"]
    return fit


def calibrate_scene(
    data: dict[str, Any],
    export: Path,
    masks: Path,
    calibration: dict[str, Any],
    *,
    clearance: float = 0.001,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return a calibrated scene export and its per-object fit report.

    Args:
        data: Scene export (``embodichain.scene-export/v1``).
        export: Directory the export's mesh paths are relative to.
        masks: Scene-understanding mask directory (``<uid>_mask.png``).
        calibration: Result of :func:`load_source_calibration`.
        clearance: Release gap above the tabletop in metres.

    Returns:
        The calibrated export and a ``reference_layout`` report.

    Raises:
        ValueError: A tabletop object or an articulation lacks a mask, an
            articulation exports no proxy mesh or stands on something other
            than the table or a rigid object, or the table is missing or
            misaligned.
    """
    import numpy as np
    from scipy.spatial.transform import Rotation
    from ._run_binding import _EULER

    camera = _Camera(calibration)
    table_cal = calibration["table"]
    surface_z = float(table_cal["surface_z"])
    yaw = Rotation.from_euler(
        "z", calibration["scene_yaw_deg"], degrees=True
    ).as_matrix()
    result = deepcopy(data)
    report: dict[str, Any] = {
        "schema_version": "embodichain.gensim-reference-layout/v1",
        "calibration": calibration,
        "objects": [],
    }

    def oriented(entry: dict[str, Any], turn: Any = None) -> list[float]:
        rotation = Rotation.from_euler(
            _EULER, entry.get("init_rot", [0, 0, 0]), degrees=True
        ).as_matrix()
        world = yaw @ rotation if turn is None else turn @ yaw @ rotation
        return Rotation.from_matrix(world).as_euler(_EULER, degrees=True).tolist()

    tables = [e for e in result.get("background", []) if e.get("uid") == "table"]
    if len(tables) != 1:
        raise ValueError("Source calibration requires exactly one generated table")
    table = tables[0]
    from ._run_binding import _z_up_mesh
    from .scene_engine.pipeline.utils.scene_usd import _mesh_collision_cfg

    body = np.asarray(_z_up_mesh(table, export).vertices)
    world_rotation = (
        yaw
        @ Rotation.from_euler(
            _EULER, table.get("init_rot", [0, 0, 0]), degrees=True
        ).as_matrix()
    )
    # The calibrated tabletop is a world-axis rectangle. A box-like table can
    # match it only if its body axes map onto world axes; then the world size
    # maps back to body axes through that axis permutation.
    permutation = np.round(world_rotation)
    if (
        np.abs(world_rotation - permutation).max() > math.sin(math.radians(1.0))
        or np.abs(permutation).sum() != 3
    ):
        raise ValueError(
            "Source calibration requires the generated table, rotated by "
            "scene_yaw_deg, to stay aligned with the world axes"
        )
    want = np.array([*table_cal["size_xy"], table_cal["thickness"]], dtype=float)
    factor = (np.abs(permutation.T) @ want) / np.maximum(np.ptp(body, axis=0), 1e-9)
    scale = np.asarray(table.get("body_scale", [1, 1, 1]), dtype=float)
    # body_scale is authored in the export's Y-up axes: (x, height, depth).
    table["body_scale"] = (scale * factor[[0, 2, 1]]).tolist()
    generated = body @ world_rotation.T + yaw @ np.asarray(
        table.get("init_pos", [0, 0, 0]), dtype=float
    )
    vertices = (body * factor) @ world_rotation.T
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    table["init_pos"] = [
        float(table_cal["center_xy"][0] - (low[0] + high[0]) / 2),
        float(table_cal["center_xy"][1] - (low[1] + high[1]) / 2),
        float(surface_z - high[2]),
    ]
    table["init_rot"] = oriented(table)
    # The default decomposition (``visacd``) returns hulls about 1% of the
    # mesh's longest side larger than the mesh, which raises the collision
    # surface of a table-sized mesh about a centimetre above ``surface_z``.
    # V-HACD keeps the hulls on the mesh, within the table's own hull budget.
    collision = _mesh_collision_cfg(table.get("max_convex_hull_num", 32))
    if collision.approximation == "convex_decomposition":
        collision.acd_method = "vhacd"
    table["shape"]["collision"] = collision.to_dict()
    edges = (
        (generated.min(axis=0)[:2], generated.max(axis=0)[:2]),
        (
            low[:2] + np.asarray(table["init_pos"][:2]),
            high[:2] + np.asarray(table["init_pos"][:2]),
        ),
    )
    image_size = tuple(calibration["image_size"])
    for entry in result.get("rigid_object", []):
        mask = masks / f"{entry['uid']}_mask.png"
        if entry.get("placement_support") == "floor":
            # A floor object is often cut off by the image border. It stands on
            # the ground plane, fitted to the sides of its mask the border
            # leaves; without enough of them, or when no fit reproduces them,
            # it keeps its generated size and its place beside the table.
            vertices = _world_vertices(entry, export, yaw, sample=False)
            fit = (
                _fit_floor_object(
                    vertices,
                    _mask_bbox(mask, image_size),
                    camera,
                    image_size,
                    clearance,
                )
                if mask.is_file()
                else None
            )
            entry["init_rot"] = oriented(entry)
            if fit is None:
                middle = (vertices.min(axis=0) + vertices.max(axis=0)) / 2
                centre = yaw @ np.asarray(entry["init_pos"], dtype=float) + middle
                position = [
                    *(_beside_table(centre[:2], *edges) - middle[:2]),
                    _FLOOR_Z + clearance - vertices[:, 2].min(),
                ]
                entry["init_pos"] = [float(value) for value in position]
                report["objects"].append(
                    {"uid": entry["uid"], "position": entry["init_pos"], "scale": 1.0}
                )
                continue
        else:
            if not mask.is_file():
                raise ValueError(
                    f"No image mask for calibrated object {entry['uid']!r}"
                )
            bbox = _mask_bbox(mask, image_size)
            fit, turn = _fit_heading(
                _world_vertices(entry, export, yaw),
                bbox,
                camera,
                surface_z,
                clearance,
                mask,
                image_size,
            )
            if not fit["matches_mask"]:
                # Its size and pose are then a compromise, not a measurement.
                warnings.warn(
                    f"Source calibration cannot reproduce the mask of "
                    f"{entry['uid']!r} at any heading (bounding box off by "
                    f"{fit['relative_extent_error']:.0%}); its scale is unreliable.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            entry["init_rot"] = oriented(entry, turn)
        entry["init_pos"] = fit["position"]
        entry["body_scale"] = (
            np.asarray(entry.get("body_scale", [1, 1, 1])) * fit["scale"]
        ).tolist()
        # A mass set at the generated size keeps its density at the new size.
        mass_props = (entry.get("attrs") or {}).get("mass_props") or {}
        if mass_props.get("mass") is not None:
            mass_props["mass"] = float(mass_props["mass"]) * fit["scale"] ** 3
        report["objects"].append({"uid": entry["uid"], **fit})
    # The exporter writes a null height when it detected no tabletop. A height
    # is measured in the table's own frame: its world height applies the
    # table's height scale (Y-up body_scale[1]) and vertical position, as the
    # exporter does when it places articulations.
    generated_surface_z = next(
        (
            float(item["support_surface_z"])
            * float(item.get("body_scale", [1, 1, 1])[1])
            + float(item.get("init_pos", [0, 0, 0])[2])
            for item in data.get("background", [])
            if item.get("uid") == "table" and item.get("support_surface_z") is not None
        ),
        None,
    )
    # An articulation stands on its scene-graph parent, as the exporter placed
    # it: the table, or a rigid object whose calibrated top replaces its
    # generated one.
    graph = export / "scene_graph.json"
    parents = (
        {
            node["object_id"]: node.get("parent_id")
            for node in json.loads(graph.read_text(encoding="utf-8"))["nodes"]
        }
        if graph.is_file()
        else {}
    )
    generated_rigid = {item["uid"]: item for item in data.get("rigid_object", [])}
    calibrated_rigid = {item["uid"]: item for item in result.get("rigid_object", [])}
    for entry in result.get("articulation", []):
        mask = masks / f"{entry['uid']}_mask.png"
        if not mask.is_file():
            raise ValueError(f"No image mask for calibrated object {entry['uid']!r}")
        parent = parents.get(entry["uid"]) or "table"
        if parent == "table":
            support = (surface_z, generated_surface_z)
        elif parent in calibrated_rigid:
            support = (
                _top(calibrated_rigid[parent], export),
                _top(generated_rigid[parent], export),
            )
        else:
            raise ValueError(
                f"Source calibration places an articulation on the table or on a "
                f"rigid object; {entry['uid']!r} stands on {parent!r}"
            )
        fit = _calibrate_articulation(
            entry, export, mask, camera, yaw, calibration, clearance, *support
        )
        report["objects"].append({"uid": entry["uid"], **fit})
    return result, report
