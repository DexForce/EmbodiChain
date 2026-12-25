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
"""Native DexSim 3D overlay markers for interactive policy evaluation.

Draws unlit, non-pickable, non-shadow-casting overlay meshes directly onto a
finalized ``dexsim.scene.Scene`` using ``Scene.add_mesh_object`` (the same
native rendering mechanism used by EmbodiChain's ``NativeMarkerRenderer`` and
``VelocityMarkers``).

Marker visual conventions:
- Velocity tasks:
    * Blue straight arrow  (0.05, 0.32, 0.95): commanded planar velocity (m/s)
    * Amber straight arrow (1.00, 0.46, 0.04): measured planar velocity (m/s)
    * Blue curved arrow:   commanded yaw rate (rad/s)
    * Amber curved arrow:  measured yaw rate (rad/s)
- Terrain height-scan:
    * 16x9 sample markers on the scanned ground surface under the robot
      (cyan on level ground, amber/red on step-ups, blue on drops)
- Motion tracking tasks (matching our SuperMimic / FastRT convention):
    * Green spheres (0.02, 1.00, 0.08): reference keypoints (yaw+XY aligned)
    * Red spheres   (1.00, 0.03, 0.03): current / actual robot keypoints
    * Green translucent ghost robot:    side-by-side reference robot pose
    * Floor path dots (green/red):      future reference vs recent actual root path
- PushCube manipulation:
    * Emerald disk:       target goal zone (radius = success threshold)
    * Blue arrow:         cube-to-goal vector
    * Amber sphere:       ideal push-contact point behind cube
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence
from uuid import uuid4

import numpy as np

# ---------------------------------------------------------------------------
# Procedural marker meshes (reusing EmbodiChain _geometry / _viewer_markers)
# ---------------------------------------------------------------------------


def _revolve(profile: np.ndarray, segments: int = 20) -> tuple[np.ndarray, np.ndarray]:
    angles = np.arange(segments, dtype=np.float64) * (math.tau / segments)
    radius, height = profile.T
    vertices = np.stack(
        (
            radius[:, None] * np.cos(angles),
            radius[:, None] * np.sin(angles),
            np.broadcast_to(height[:, None], (len(height), segments)),
        ),
        axis=-1,
    ).reshape(-1, 3)
    faces = []
    for row in range(len(profile) - 1):
        for col in range(segments):
            a = row * segments + col
            b = row * segments + (col + 1) % segments
            faces.append((a, b, a + segments))
            faces.append((b, b + segments, a + segments))
    faces_arr = np.asarray(faces, dtype=np.int32)
    tri = vertices[faces_arr]
    area = np.linalg.norm(
        np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
    )
    return vertices.astype(np.float32), faces_arr[area > 1e-10]


def arrow_mesh() -> tuple[np.ndarray, np.ndarray]:
    """Unit arrow pointing along +X (length 1.0)."""
    profile = np.array(
        [[0.0, 0.0], [0.028, 0.0], [0.028, 0.74], [0.082, 0.74], [0.0, 1.0]],
        dtype=np.float64,
    )
    verts, faces = _revolve(profile, segments=18)
    verts = verts[:, [2, 0, 1]].copy()
    return verts.astype(np.float32), faces.astype(np.int32)


def turn_arrow_mesh() -> tuple[np.ndarray, np.ndarray]:
    """Counterclockwise curved arc arrow in XY (matches EmbodiChain _viewer_markers)."""
    shaft = np.linspace(0.0, 1.55, 15)
    angle = np.r_[shaft, shaft[-1], 2.05]
    thickness = np.r_[np.full(len(shaft), 0.018), 0.052, 0.001]
    profile = np.arange(8) * (math.tau / 8)
    radius = 0.28 + thickness[:, None] * np.cos(profile)
    vertices = np.stack(
        (
            radius * np.cos(angle[:, None]),
            radius * np.sin(angle[:, None]),
            thickness[:, None] * np.sin(profile),
        ),
        axis=-1,
    ).reshape(-1, 3)
    faces = []
    for ring in range(len(angle) - 1):
        for i in range(8):
            a = 8 * ring + i
            b = 8 * ring + (i + 1) % 8
            faces.append((a, a + 8, b))
            faces.append((b, a + 8, b + 8))
    last = 8 * (len(angle) - 1)
    for i in range(1, 7):
        faces.append((0, i, i + 1))
        faces.append((last, last + i + 1, last + i))
    return vertices.astype(np.float32), np.asarray(faces, dtype=np.int32)


def sphere_mesh(
    lat_steps: int = 10, lon_steps: int = 16
) -> tuple[np.ndarray, np.ndarray]:
    """Unit-diameter sphere (radius 0.5)."""
    theta = np.linspace(-math.pi / 2, math.pi / 2, lat_steps)
    profile = np.stack((0.5 * np.cos(theta), 0.5 * np.sin(theta)), axis=1)
    return _revolve(profile, segments=lon_steps)


def cylinder_mesh(segments: int = 24) -> tuple[np.ndarray, np.ndarray]:
    """Unit-diameter, unit-height cylinder centered at origin."""
    profile = np.array(
        [[0.0, -0.5], [0.5, -0.5], [0.5, 0.5], [0.0, 0.5]], dtype=np.float64
    )
    return _revolve(profile, segments=segments)


def _quat_xyzw_to_mat4(pos: Sequence[float], q_xyzw: Sequence[float]) -> np.ndarray:
    x, y, z, w = (float(v) for v in q_xyzw)
    mat = np.eye(4, dtype=np.float32)
    mat[0, 0] = 1.0 - 2.0 * (y * y + z * z)
    mat[0, 1] = 2.0 * (x * y - z * w)
    mat[0, 2] = 2.0 * (x * z + y * w)
    mat[1, 0] = 2.0 * (x * y + z * w)
    mat[1, 1] = 1.0 - 2.0 * (x * x + z * z)
    mat[1, 2] = 2.0 * (y * z - x * w)
    mat[2, 0] = 2.0 * (x * z - y * w)
    mat[2, 1] = 2.0 * (y * z + x * w)
    mat[2, 2] = 1.0 - 2.0 * (x * x + y * y)
    mat[0, 3] = float(pos[0])
    mat[1, 3] = float(pos[1])
    mat[2, 3] = float(pos[2])
    return mat


def _yaw_mat4(pos: Sequence[float], yaw: float, flip_x: bool = False) -> np.ndarray:
    c = math.cos(yaw)
    s = math.sin(yaw)
    mat = np.eye(4, dtype=np.float32)
    if not flip_x:
        mat[0, 0], mat[0, 1] = c, -s
        mat[1, 0], mat[1, 1] = s, c
    else:
        # Rotate 180 deg around local X after yaw: reverses CCW arc into CW arc.
        mat[0, 0], mat[0, 1], mat[0, 2] = c, s, 0.0
        mat[1, 0], mat[1, 1], mat[1, 2] = s, -c, 0.0
        mat[2, 2] = -1.0
    mat[0, 3] = float(pos[0])
    mat[1, 3] = float(pos[1])
    mat[2, 3] = float(pos[2])
    return mat


def _pos_mat4(pos: Sequence[float]) -> np.ndarray:
    mat = np.eye(4, dtype=np.float32)
    mat[0, 3] = float(pos[0])
    mat[1, 3] = float(pos[1])
    mat[2, 3] = float(pos[2])
    return mat


# ---------------------------------------------------------------------------
# Overlay handle helper
# ---------------------------------------------------------------------------


def _spawn_overlay_mesh(
    scene,
    prefix: str,
    vertices: np.ndarray,
    faces: np.ndarray,
    color_rgba: tuple[float, float, float, float],
    *,
    render_mode: str = "scene",
):
    from dexsim import spawn

    name = f"__nabla_marker_{prefix}_{uuid4().hex[:10]}"
    mat = spawn.MaterialDesc(
        name=f"{name}_mat",
        base_color=tuple(float(c) for c in color_rgba),
        unlit=True,
        alpha_mode="blend",
        depth_write=False,
        double_sided=True,
    )
    ren = spawn.RenderDesc.from_geometry(
        spawn.GeometryDesc.mesh(
            vertices=np.ascontiguousarray(vertices, dtype=np.float32),
            triangles=np.ascontiguousarray(faces, dtype=np.int32),
        ),
        render_mode=render_mode,
        cast_shadow=False,
        pickable=False,
        material=mat,
    )
    desc = spawn.MeshObjectDesc(
        name=name,
        renders=[ren],
        render_categories=0,
        physics=None,
        per_env=False,
    )
    return scene.add_mesh_object(desc, arena_name="default")


def _safe_remove(scene, handles: list) -> None:
    for h in handles:
        try:
            if h is not None and h.is_valid:
                scene.remove_mesh_object(h.path)
        except Exception:
            pass
    handles.clear()


# ---------------------------------------------------------------------------
# 1. Velocity Markers (Commanded blue vs Measured amber, straight + curved yaw)
# ---------------------------------------------------------------------------


class DexSimVelocityMarkers:
    """Commanded vs measured velocity arrows above the robot (EmbodiChain style)."""

    BLUE = (0.05, 0.32, 0.95, 0.95)
    AMBER = (1.00, 0.46, 0.04, 0.95)

    def __init__(self, scene, clearance: float = 0.85, *, smoothing: float = 0.15):
        self._scene = scene
        self.clearance = float(clearance)
        self.half_life = float(max(0.0, smoothing))
        self._measured: np.ndarray | None = None
        self._anchor = np.zeros(3, dtype=np.float64)
        self._heading = 0.0
        self._visible = True

        av, af = arrow_mesh()
        tv, tf = turn_arrow_mesh()
        self._cmd_lin = _spawn_overlay_mesh(scene, "vel_cmd_lin", av, af, self.BLUE)
        self._obs_lin = _spawn_overlay_mesh(scene, "vel_obs_lin", av, af, self.AMBER)
        self._cmd_yaw = _spawn_overlay_mesh(scene, "vel_cmd_yaw", tv, tf, self.BLUE)
        self._obs_yaw = _spawn_overlay_mesh(scene, "vel_obs_yaw", tv, tf, self.AMBER)
        self._handles = [self._cmd_lin, self._obs_lin, self._cmd_yaw, self._obs_yaw]

    def set_visible(self, visible: bool) -> None:
        self._visible = bool(visible)
        for h in self._handles:
            h.set_visible(self._visible)

    def update(
        self,
        root_pos: np.ndarray,
        root_yaw: float,
        measured_world_xy: np.ndarray,
        measured_yaw_rate: float,
        command_body: np.ndarray,
        elapsed: float | None = None,
    ) -> None:
        pos = np.asarray(root_pos, dtype=np.float64).reshape(3)
        vel = np.array(
            [
                float(measured_world_xy[0]),
                float(measured_world_xy[1]),
                float(measured_yaw_rate),
            ],
            dtype=np.float64,
        )
        cmd = np.asarray(command_body, dtype=np.float64).reshape(3)

        if elapsed is None or self._measured is None or self.half_life <= 0.0:
            self._measured = vel.copy()
            self._anchor[:] = pos
            self._heading = float(root_yaw)
        else:
            blend = -math.expm1(-math.log(2.0) * float(elapsed) / self.half_life)
            self._anchor[:2] += self._measured[:2] * float(elapsed)
            self._anchor += blend * (pos - self._anchor)
            self._measured += blend * (vel - self._measured)
            self._heading += blend * math.remainder(
                float(root_yaw) - self._heading, math.tau
            )

        vx, vy, wz_obs = self._measured
        heading = self._heading
        cmd_speed = math.hypot(cmd[0], cmd[1])
        obs_speed = math.hypot(vx, vy)
        cmd_heading = (
            heading + math.atan2(cmd[1], cmd[0]) if cmd_speed > 1e-5 else heading
        )
        obs_heading = math.atan2(vy, vx) if obs_speed > 1e-5 else heading

        def _set_lin(handle, z_off: float, yaw: float, speed: float):
            origin = self._anchor + np.array([0.0, 0.0, self.clearance + z_off])
            length = max(1e-4, 0.85 * speed)
            width = min(0.65, 2.0 * length)
            handle.set_world_pose(_yaw_mat4(origin, yaw, flip_x=False))
            handle.set_scale(float(length), float(width), float(width))

        def _set_yaw(handle, z_off: float, rate: float):
            origin = self._anchor + np.array([0.0, 0.0, self.clearance + z_off])
            scale = float(np.clip(abs(rate), 1e-4, 1.9))
            handle.set_world_pose(_yaw_mat4(origin, heading, flip_x=(rate < 0.0)))
            handle.set_scale(scale, scale, scale)

        _set_lin(self._cmd_lin, 0.10, cmd_heading, cmd_speed)
        _set_lin(self._obs_lin, 0.00, obs_heading, obs_speed)
        _set_yaw(self._cmd_yaw, 0.34, float(cmd[2]))
        _set_yaw(self._obs_yaw, 0.24, float(wz_obs))

    def close(self) -> None:
        _safe_remove(self._scene, self._handles)


# ---------------------------------------------------------------------------
# 2. Height-Scan Markers (Terrain exteroception points)
# ---------------------------------------------------------------------------


class DexSimHeightScanMarkers:
    """Renders subsampled terrain height-scan points under the robot."""

    CYAN = (0.05, 0.85, 0.90, 0.85)
    ORANGE = (1.00, 0.50, 0.05, 0.90)

    def __init__(self, scene, num_points: int = 48):
        self._scene = scene
        self._visible = True
        sv, sf = sphere_mesh(lat_steps=6, lon_steps=8)
        self._handles = [
            _spawn_overlay_mesh(scene, f"scan_{i}", sv, sf, self.CYAN)
            for i in range(num_points)
        ]

    def set_visible(self, visible: bool) -> None:
        self._visible = bool(visible)
        for h in self._handles:
            h.set_visible(self._visible)

    def update(self, points_xyz: np.ndarray, ref_z: float = 0.0) -> None:
        pts = np.asarray(points_xyz, dtype=np.float64)
        n = min(len(self._handles), len(pts))
        for i in range(n):
            p = pts[i]
            self._handles[i].set_world_pose(_pos_mat4((p[0], p[1], p[2] + 0.015)))
            elev = abs(float(p[2]) - ref_z)
            r = 0.032 if elev > 0.04 else 0.022
            self._handles[i].set_scale(r, r, r)

    def close(self) -> None:
        _safe_remove(self._scene, self._handles)


# ---------------------------------------------------------------------------
# 3. Motion Tracking Markers (Green ref + Red current keypoints + Ghost robot)
# ---------------------------------------------------------------------------


def _spawn_ghost_mesh(
    scene,
    tag: str,
    vertices: np.ndarray,
    faces: np.ndarray,
    color_rgba: tuple[float, float, float, float],
):
    """Spawn an opaque matte green visual-only mesh for the side-by-side reference robot."""
    from dexsim import spawn

    r, g, b, a = (float(c) for c in color_rgba)
    has_alpha = a < 0.999
    geom = spawn.GeometryDesc.mesh(
        vertices=np.asarray(vertices, dtype=np.float32),
        triangles=np.asarray(faces, dtype=np.int32),
    )
    mat = spawn.MaterialDesc(
        name=f"ghost_mat_{tag}_{uuid4().hex[:6]}",
        base_color=(r, g, b, a),
        roughness=0.95,
        metallic=0.0,
        specular_strength=0.0,
        material_type="GLTF_BSDF" if has_alpha else None,
        alpha_mode="blend" if has_alpha else None,
        has_alpha=has_alpha,
        depth_write=not has_alpha,
    )
    render = spawn.RenderDesc.from_geometry(
        geom,
        render_mode="scene",
        material=mat,
        cast_shadow=False,
        pickable=False,
    )
    return scene.add_mesh_object(
        spawn.MeshObjectDesc(
            name=f"__ghost_{tag}_{uuid4().hex[:6]}",
            renders=[render],
            render_categories=0,
            physics=None,
            per_env=False,
        ),
        arena_name="default",
    )


def _load_trimesh_arrays(
    mesh_path: Path, pos=(0.0, 0.0, 0.0), rotmat: np.ndarray | None = None
):
    import trimesh

    loaded = trimesh.load(str(mesh_path), force="mesh")
    if isinstance(loaded, trimesh.Scene):
        geoms = [
            g
            for g in loaded.geometry.values()
            if isinstance(g, trimesh.Trimesh) and len(g.faces) > 0
        ]
        if not geoms:
            return None
        mesh = trimesh.util.concatenate(geoms)
    else:
        mesh = loaded
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    if len(verts) == 0 or len(faces) == 0:
        return None
    if rotmat is not None:
        verts = verts @ rotmat.T
    verts = verts + np.asarray(pos, dtype=np.float64)[None, :]
    # Filter degenerate triangles so FastRT GPU mesh validation accepts every link cleanly
    tri = verts[faces]
    area = 0.5 * np.linalg.norm(
        np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
    )
    valid_faces = faces[np.isfinite(area) & (area > 1e-10)]
    if len(valid_faces) == 0:
        return None
    return np.ascontiguousarray(verts, dtype=np.float32), np.ascontiguousarray(
        valid_faces, dtype=np.int32
    )


class DexSimGhostRobot:
    """Side-by-side opaque matte green reference robot driven kinematically via MuJoCo FK."""

    GHOST_COLOR = (0.08, 0.83, 0.24, 1.0)

    def __init__(
        self,
        scene,
        body_handles: list[tuple[int, Any]],
        offset: tuple[float, float, float] = (0.30, 1.65, 0.0),
    ):
        self._scene = scene
        self._body_handles = body_handles  # list of (mj_body_id, MeshObjectHandle)
        self._offset = np.asarray(offset, dtype=np.float64)
        self._visible = True

    @classmethod
    def from_mujoco_xml(
        cls,
        scene,
        xml_path: Path,
        mj_model,
        *,
        offset: tuple[float, float, float] = (0.25, 1.35, 0.0),
        color_rgba: tuple[float, float, float, float] = GHOST_COLOR,
    ) -> "DexSimGhostRobot":
        import xml.etree.ElementTree as ET
        from scipy.spatial.transform import Rotation

        xml_path = Path(xml_path)
        root = ET.parse(xml_path).getroot()
        comp = root.find("compiler")
        meshdir = xml_path.parent / (
            comp.get("meshdir", "") if comp is not None else ""
        )
        mesh_map = {
            m.get("name", Path(m.get("file", "")).stem): meshdir / m.get("file", "")
            for m in root.findall("asset/mesh")
            if m.get("file")
        }
        body_handles: list[tuple[int, Any]] = []
        for body in root.findall(".//body"):
            bname = body.get("name", "")
            try:
                bid = int(mj_model.body(bname).id)
            except KeyError:
                continue
            vis_geoms = [
                g
                for g in body.findall("geom")
                if g.get("mesh")
                and g.get("class") != "collision"
                and g.get("group", "0") != "3"
            ]
            if not vis_geoms:
                continue
            v_list, f_list, v_off = [], [], 0
            for g in vis_geoms:
                mp = mesh_map.get(g.get("mesh", ""))
                if mp is None or not mp.exists():
                    continue
                pos = np.fromstring(g.get("pos", "0 0 0"), sep=" ")
                q = np.fromstring(g.get("quat", "1 0 0 0"), sep=" ")
                R = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
                arr = _load_trimesh_arrays(mp, pos=pos, rotmat=R)
                if arr is None:
                    continue
                vv, ff = arr
                v_list.append(vv)
                f_list.append(ff + v_off)
                v_off += len(vv)
            if v_list:
                handle = _spawn_ghost_mesh(
                    scene,
                    bname,
                    np.concatenate(v_list, axis=0),
                    np.concatenate(f_list, axis=0),
                    color_rgba,
                )
                body_handles.append((bid, handle))
        return cls(scene, body_handles, offset=offset)

    @classmethod
    def from_urdf(
        cls,
        scene,
        urdf_path: Path,
        mj_model,
        *,
        offset: tuple[float, float, float] = (0.25, 1.35, 0.0),
        color_rgba: tuple[float, float, float, float] = GHOST_COLOR,
    ) -> "DexSimGhostRobot":
        import xml.etree.ElementTree as ET
        from scipy.spatial.transform import Rotation

        urdf_path = Path(urdf_path)
        root = ET.parse(urdf_path).getroot()
        child_links = {
            j.find("child").get("link", "")
            for j in root.findall("joint")
            if j.find("child") is not None
        }
        all_links = [lk.get("name", "") for lk in root.findall("link")]
        root_links = {lk for lk in all_links if lk and lk not in child_links}
        body_handles: list[tuple[int, Any]] = []
        for link in root.findall("link"):
            lname = link.get("name", "")
            try:
                bid = int(mj_model.body(lname).id)
            except KeyError:
                if lname in root_links:
                    bid = 0
                else:
                    continue
            v_list, f_list, v_off = [], [], 0
            for vis in link.findall("visual"):
                m_el = vis.find("geometry/mesh")
                if m_el is None or not m_el.get("filename"):
                    continue
                mp = (urdf_path.parent / m_el.get("filename")).resolve()
                if not mp.exists():
                    continue
                ori = vis.find("origin")
                pos = (
                    np.fromstring(ori.get("xyz", "0 0 0"), sep=" ")
                    if ori is not None
                    else np.zeros(3)
                )
                rpy = (
                    np.fromstring(ori.get("rpy", "0 0 0"), sep=" ")
                    if ori is not None
                    else np.zeros(3)
                )
                R = Rotation.from_euler("xyz", rpy).as_matrix()
                arr = _load_trimesh_arrays(mp, pos=pos, rotmat=R)
                if arr is None:
                    continue
                vv, ff = arr
                v_list.append(vv)
                f_list.append(ff + v_off)
                v_off += len(vv)
            if v_list:
                handle = _spawn_ghost_mesh(
                    scene,
                    lname,
                    np.concatenate(v_list, axis=0),
                    np.concatenate(f_list, axis=0),
                    color_rgba,
                )
                body_handles.append((bid, handle))
        return cls(scene, body_handles, offset=offset)

    @property
    def visible(self) -> bool:
        return self._visible

    def set_visible(self, visible: bool) -> None:
        self._visible = bool(visible)
        for _, h in self._body_handles:
            h.set_visible(self._visible)

    def update(
        self,
        ref_xpos: np.ndarray,
        ref_xmat: np.ndarray,
        align_rot: np.ndarray,
        translation: np.ndarray,
    ) -> None:
        if not self._visible:
            return
        shift = translation + self._offset
        for bid, handle in self._body_handles:
            mat = np.eye(4, dtype=np.float32)
            R = align_rot @ ref_xmat[bid].reshape(3, 3)
            p = align_rot @ ref_xpos[bid] + shift
            mat[:3, :3] = R.astype(np.float32)
            mat[:3, 3] = p.astype(np.float32)
            handle.set_world_pose(mat)

    def close(self) -> None:
        _safe_remove(self._scene, [h for _, h in self._body_handles])


class DexSimTrackingMarkers:
    """Green reference keypoints, red current keypoints, and subtle floor trajectory dots."""

    REF_KP = (0.02, 1.00, 0.08, 0.95)  # Green = Reference keypoints
    ACT_KP = (1.00, 0.03, 0.03, 0.95)  # Red   = Current / Actual robot keypoints
    REF_TRAIL = (0.08, 0.85, 0.32, 0.85)
    ACT_TRAIL = (0.95, 0.16, 0.14, 0.85)

    def __init__(
        self, scene, num_bodies: int = 14, num_future: int = 12, num_past: int = 12
    ):
        self._scene = scene
        self._visible = True
        sv, sf = sphere_mesh(lat_steps=8, lon_steps=12)

        # Always-on-top overlay spheres so green (reference) and red (actual) keypoints
        # remain visible in front of the robot mesh at every angle.
        self._ref_handles = [
            _spawn_overlay_mesh(
                scene, f"ref_kp_{i}", sv, sf, self.REF_KP, render_mode="overlay"
            )
            for i in range(num_bodies)
        ]
        self._act_handles = [
            _spawn_overlay_mesh(
                scene, f"act_kp_{i}", sv, sf, self.ACT_KP, render_mode="overlay"
            )
            for i in range(num_bodies)
        ]
        self._future_handles = [
            _spawn_overlay_mesh(
                scene, f"ref_trail_{i}", sv, sf, self.REF_TRAIL, render_mode="scene"
            )
            for i in range(num_future)
        ]
        self._past_handles = [
            _spawn_overlay_mesh(
                scene, f"act_trail_{i}", sv, sf, self.ACT_TRAIL, render_mode="scene"
            )
            for i in range(num_past)
        ]
        self._handles = [
            *self._ref_handles,
            *self._act_handles,
            *self._future_handles,
            *self._past_handles,
        ]
        self._past_ring: list[np.ndarray] = []

    @property
    def visible(self) -> bool:
        return self._visible

    def set_visible(self, visible: bool) -> None:
        self._visible = bool(visible)
        for h in self._handles:
            h.set_visible(self._visible)

    def reset_trail(self) -> None:
        self._past_ring.clear()

    def update(
        self,
        ref_body_pos_aligned: np.ndarray,
        act_body_pos: np.ndarray,
        future_root_pos: np.ndarray,
        act_root_pos: np.ndarray,
    ) -> None:
        if not self._visible:
            return
        # Green reference keypoints (radius 2.2 cm -> diameter 0.044 m, matching render_fastrt.py)
        n_r = min(len(self._ref_handles), len(ref_body_pos_aligned))
        for i in range(n_r):
            self._ref_handles[i].set_world_pose(_pos_mat4(ref_body_pos_aligned[i]))
            self._ref_handles[i].set_scale(0.046, 0.046, 0.046)

        # Red actual/current robot keypoints (radius 2.2 cm -> diameter 0.044 m)
        n_a = min(len(self._act_handles), len(act_body_pos))
        for i in range(n_a):
            self._act_handles[i].set_world_pose(_pos_mat4(act_body_pos[i]))
            self._act_handles[i].set_scale(0.044, 0.044, 0.044)

        # Subtle ground-level future reference path (green)
        n_f = min(len(self._future_handles), len(future_root_pos))
        for i in range(n_f):
            p = future_root_pos[i]
            self._future_handles[i].set_world_pose(_pos_mat4((p[0], p[1], 0.014)))
            d = float(0.036 * (1.0 - 0.45 * i / max(1, n_f - 1)))
            self._future_handles[i].set_scale(d, d, 0.010)

        # Subtle ground-level recent actual path (red)
        p_xy = np.asarray(act_root_pos[:2], dtype=np.float64)
        if (
            not self._past_ring
            or float(np.linalg.norm(p_xy - self._past_ring[-1])) >= 0.08
        ):
            self._past_ring.append(p_xy.copy())
            if len(self._past_ring) > len(self._past_handles):
                self._past_ring.pop(0)
        for i, h in enumerate(self._past_handles):
            if i < len(self._past_ring):
                pt = self._past_ring[i]
                h.set_visible(True)
                h.set_world_pose(_pos_mat4((pt[0], pt[1], 0.012)))
                h.set_scale(0.032, 0.032, 0.008)
            else:
                h.set_visible(False)

    def close(self) -> None:
        _safe_remove(self._scene, self._handles)


# ---------------------------------------------------------------------------
# 4. PushCube Manipulation Markers (Goal zone + vector + push spot)
# ---------------------------------------------------------------------------


class DexSimPushCubeMarkers:
    """Target goal zone disk, cube-to-goal vector, and push-spot marker."""

    GOAL_COLOR = (0.10, 0.85, 0.35, 0.72)
    VEC_COLOR = (0.05, 0.32, 0.95, 0.95)
    PUSH_COLOR = (1.00, 0.55, 0.05, 0.85)

    def __init__(self, scene, success_radius: float = 0.04):
        self._scene = scene
        self._radius = float(success_radius)
        self._visible = True
        cv, cf = cylinder_mesh(segments=28)
        av, af = arrow_mesh()
        sv, sf = sphere_mesh(lat_steps=8, lon_steps=12)

        self._goal_disk = _spawn_overlay_mesh(
            scene, "push_goal_disk", cv, cf, self.GOAL_COLOR
        )
        self._vec_arrow = _spawn_overlay_mesh(
            scene, "push_vec_arrow", av, af, self.VEC_COLOR
        )
        self._push_spot = _spawn_overlay_mesh(
            scene, "push_spot", sv, sf, self.PUSH_COLOR
        )
        self._handles = [self._goal_disk, self._vec_arrow, self._push_spot]

    def set_visible(self, visible: bool) -> None:
        self._visible = bool(visible)
        for h in self._handles:
            h.set_visible(self._visible)

    def update(self, cube_xy: np.ndarray, goal_xy: np.ndarray) -> None:
        cx, cy = float(cube_xy[0]), float(cube_xy[1])
        gx, gy = float(goal_xy[0]), float(goal_xy[1])
        dx, dy = gx - cx, gy - cy
        dist = math.hypot(dx, dy)

        # Goal disk on floor (diameter = 2 * success_radius)
        diam = max(0.08, 2.0 * self._radius)
        self._goal_disk.set_world_pose(_pos_mat4((gx, gy, 0.008)))
        self._goal_disk.set_scale(diam, diam, 0.012)

        # Cube-to-goal arrow above cube
        yaw = math.atan2(dy, dx) if dist > 1e-4 else 0.0
        length = max(1e-4, dist)
        self._vec_arrow.set_world_pose(_yaw_mat4((cx, cy, 0.11), yaw))
        self._vec_arrow.set_scale(
            length, min(0.35, 1.5 * length), min(0.35, 1.5 * length)
        )

        # Ideal push-spot behind cube opposite the goal direction
        if dist > 1e-4:
            ux, uy = dx / dist, dy / dist
        else:
            ux, uy = 1.0, 0.0
        px, py = cx - 0.075 * ux, cy - 0.075 * uy
        self._push_spot.set_world_pose(_pos_mat4((px, py, 0.045)))
        self._push_spot.set_scale(0.032, 0.032, 0.032)

    def close(self) -> None:
        _safe_remove(self._scene, self._handles)
