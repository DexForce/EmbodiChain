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


from __future__ import annotations

__all__: list[str] = []

import json
import hashlib
import os
from contextlib import contextmanager
from pathlib import Path
import shutil
import stat
import struct
from tempfile import TemporaryDirectory, mkdtemp
import time
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial.transform import Rotation

from embodichain.gen_sim.scene_engine.core.scene import Scene
from embodichain.gen_sim.scene_engine.core.scene_graph import SceneGraph
from embodichain.gen_sim.scene_engine.core.scene_object import SceneObject
from embodichain.utils.logger import log_warning
from embodichain.gen_sim.asset_engine.utils.articulated_usdc_utils import (
    _articulation_root_bottom_z,
)
from embodichain.gen_sim.scene_engine.pipeline.utils._articulation_proxy_alignment import (
    align_articulation_proxy,
)
from embodichain.gen_sim.scene_engine.pipeline.utils.scene_layout_utils import (
    load_scene_object_z_up_mesh,
    measure_scene_object_z_up_world_aabb,
)
from embodichain.lab.sim.scene.articulation_geometry import read_articulation_geometry
from embodichain.lab.sim.spawn.source_geometry import read_usd_source

if TYPE_CHECKING:
    from collections.abc import Iterator

    from embodichain.gen_sim.services.compat import VisionClient

_STALE_DELIVERY = (
    Path("scene_package.zip"),
    Path("scene_usd/scene.usda"),
    Path("scene_usd/scene_usd_manifest.json"),
    Path("scene_usd/scene.usdz"),
)

_Y_UP_TO_Z_UP_ROTATION = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=float,
)


@contextmanager
def _scene_export_lock(output_root: Path) -> Iterator[None]:
    """Serialize export writers while they read and replace the live assets."""
    lock_path = output_root / ".scene-export.lock"
    if lock_path.is_symlink():
        raise ValueError(f"Scene export lock must not be a symlink: {lock_path}")
    with lock_path.open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            if lock.tell() == 0:
                lock.write(b"0")
                lock.flush()
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        yield


def _copy_export_tree(source: Path, destination: Path) -> None:
    """Keep existing sidecars in staging without writing through live links."""
    if source.is_symlink():
        raise ValueError(f"Scene export directory must not be a symlink: {source}")
    if not source.exists():
        return

    def check_links(directory: str, names: list[str]) -> tuple[str, ...]:
        for name in names:
            path = Path(directory) / name
            if path.is_symlink() and not path.resolve(strict=True).is_relative_to(
                source
            ):
                raise ValueError(f"Scene export dependency escapes its export: {path}")
        return ()

    shutil.copytree(source, destination, ignore=check_links)


def _copy_asset(source: Path, destination: Path) -> None:
    """Copy into staging where an existing asset can be read-only."""
    if destination.is_file() and source.samefile(destination):
        return
    destination.unlink(missing_ok=True)
    shutil.copy2(source, destination)


def _rebase_staged_usd_dependencies(staged_export: Path, previous_export: Path) -> None:
    """Keep legacy absolute references to workspace-local USD dependencies portable."""
    if not previous_export.is_dir():
        return
    config = json.loads(
        (staged_export / "scene_config.json").read_text(encoding="utf-8")
    )
    articulations = config["articulation"]
    if not articulations:
        return

    from pxr import Sdf, UsdUtils

    layer_paths = set()
    for entry in articulations:
        for field in ("fpath", "source_usdc_fpath"):
            if field in entry:
                asset = staged_export / entry[field]
                layer_paths.add(asset)
                layers, _, _ = UsdUtils.ComputeAllDependencies(str(asset))
                for layer in layers:
                    path = Path(layer.realPath)
                    if path.is_relative_to(previous_export):
                        path = staged_export / path.relative_to(previous_export)
                    if path.is_relative_to(staged_export):
                        layer_paths.add(path)
    for path in sorted(layer_paths):
        references = UsdUtils.ExtractExternalReferences(str(path))
        if not any(
            Path(dependency).is_relative_to(previous_export)
            for group in references
            for dependency in group
        ):
            continue

        def rebase(dependency: str) -> str:
            local = Path(dependency)
            if local.is_relative_to(previous_export):
                target = (staged_export / local.relative_to(previous_export)).resolve()
                if target.is_relative_to(staged_export):
                    return os.path.relpath(target, path.parent)
            return dependency

        layer = Sdf.Layer.FindOrOpen(str(path))
        UsdUtils.ModifyAssetPaths(layer, rebase)
        mode = stat.S_IMODE(path.stat().st_mode)
        path.chmod(mode | stat.S_IWUSR)
        try:
            if not layer.Save():
                raise RuntimeError(f"Could not save staged USD dependencies: {path}")
        finally:
            path.chmod(mode)


def _publish_scene_export(
    *, output_root: Path, staged_root: Path, include_delivery: bool
) -> None:
    """Replace the staged paths and retain the old versions until all moves succeed."""
    relative_paths = (Path("scene_export"),)
    if include_delivery:
        relative_paths += (Path("scene_usd"), Path("scene_package.zip"))
    else:
        relative_paths += _STALE_DELIVERY

    backup_root = Path(mkdtemp(prefix=".scene-export-backup-", dir=output_root))
    saved: list[Path] = []
    installed: list[Path] = []
    try:
        for relative in relative_paths:
            live = output_root / relative
            if live.exists() or live.is_symlink():
                backup = backup_root / relative
                backup.parent.mkdir(parents=True, exist_ok=True)
                live.rename(backup)
                saved.append(relative)
        for relative in relative_paths:
            staged = staged_root / relative
            if staged.exists():
                staged.rename(output_root / relative)
                installed.append(relative)
    except BaseException:
        try:
            for relative in reversed(installed):
                (output_root / relative).rename(staged_root / relative)
            for relative in reversed(saved):
                (backup_root / relative).rename(output_root / relative)
        except OSError as error:
            raise RuntimeError(
                f"Scene export rollback failed. Previous artifacts are in {backup_root}."
            ) from error
        shutil.rmtree(backup_root, ignore_errors=True)
        raise
    shutil.rmtree(backup_root, ignore_errors=True)


class SceneExporter:
    """Write one generated scene and its SimReady meshes as a scene export.

    ``scene_z_rotation_degrees`` is the world-z turn applied to the generated
    scene before export, which turns the source photograph's view with it.
    Articulation orientation review compares candidates from that view.
    """

    def __init__(
        self,
        *,
        scene: Scene,
        scene_graph: SceneGraph,
        output_root: str | Path,
        vision_client: VisionClient | None = None,
        scene_z_rotation_degrees: float = 0.0,
    ) -> None:
        self.scene = scene
        self.scene_graph = scene_graph
        self.output_root = Path(output_root).expanduser().resolve()
        self.vision_client = vision_client
        self.scene_z_rotation_degrees = float(scene_z_rotation_degrees)
        self.export_root = self.output_root / "scene_export"
        self.scene_config_path: Path | None = None
        self.scene_graph_path: Path | None = None
        self.scene_json_path: Path | None = None

    def export(self, *, include_delivery: bool = False) -> Path:
        """Write a scene-only config and copy runtime and proxy scene assets.

        Scene layouts are y-up. The simulator automatically converts each y-up
        GLB to z-up, so this exporter copies each GLB unchanged and converts
        only its world position and rotation for ``init_pos`` and ``init_rot``.
        ``body_scale`` remains the original y-up scale associated with the GLB.
        This is not a complete ``EmbodiedEnv``/``run-task`` configuration because
        a generated scene does not determine a robot, its placement, or control.

        Args:
            include_delivery: Build USDA, USDZ, and ZIP before publishing the
                editable export. An editable-only success invalidates old deliveries.

        Returns:
            The published editable scene configuration path.
        """
        self.output_root.mkdir(parents=True, exist_ok=True)
        with (
            _scene_export_lock(self.output_root),
            TemporaryDirectory(
                prefix=".scene-export-", dir=self.output_root
            ) as directory,
        ):
            if (self.output_root / "scene_usd").is_symlink():
                raise ValueError("Scene USD directory must not be a symlink.")
            staged_root = Path(directory)
            staged_export = staged_root / "scene_export"
            _copy_export_tree(self.export_root, staged_export)
            self._write_export(staged_export)
            if include_delivery:
                self._build_delivery(staged_root, staged_export)
            _publish_scene_export(
                output_root=self.output_root,
                staged_root=staged_root,
                include_delivery=include_delivery,
            )
        self.scene_config_path = self.export_root / "scene_config.json"
        self.scene_graph_path = self.export_root / "scene_graph.json"
        self.scene_json_path = self.export_root / "scene.json"
        return self.scene_config_path

    def _build_delivery(self, staged_root: Path, staged_export: Path) -> None:
        from embodichain.gen_sim.scene_engine.pipeline.utils.scene_usd import (
            build_scene_usd,
            build_scene_usdz,
        )

        _rebase_staged_usd_dependencies(staged_export, self.export_root)
        scene_usd_path = build_scene_usd(output_root=staged_root)
        build_scene_usdz(scene_usd_path=scene_usd_path)
        for path in (
            scene_usd_path,
            scene_usd_path.with_suffix(".usdz"),
            staged_root / "scene_package.zip",
        ):
            if not path.is_file():
                raise FileNotFoundError(f"Staged scene delivery is missing: {path}")

    def _write_export(self, export_root: Path) -> None:
        if self.scene.table is None:
            raise ValueError("Cannot export a scene without a table.")
        if self.scene.table.is_articulated:
            raise ValueError("The exported table must remain a rigid support object.")

        scene_objects = self.scene.objects
        for scene_object in scene_objects:
            scene_object.validate_placement_support()
        mesh_assets_root = export_root / "mesh_assets"
        articulated_assets_root = export_root / "articulated_assets"
        mesh_assets_root.mkdir(parents=True, exist_ok=True)
        articulated_assets_root.mkdir(parents=True, exist_ok=True)
        object_ids = [scene_object.id for scene_object in scene_objects]
        if len(set(object_ids)) != len(object_ids):
            raise ValueError("Scene export requires unique table and asset ids.")
        self.scene_graph.validate()
        if set(self.scene_graph.node_by_id()) != set(object_ids):
            raise ValueError("Scene graph nodes must match exported scene object ids.")

        exported_entries = {
            scene_object.id: self._copy_scene_object_to_assets(
                scene_object=scene_object,
                mesh_assets_root=mesh_assets_root,
            )
            for scene_object in scene_objects
        }
        exported_articulated_entries = {
            asset.id: self._copy_articulated_usdc_to_assets(
                scene_object=asset,
                articulated_assets_root=articulated_assets_root,
            )
            for asset in self.scene.assets
            if asset.is_articulated
        }
        scene_config = {
            "format": "embodichain.scene-export/v1",
            # This identifies the exported scene data only. It is deliberately not
            # a Gymnasium environment ID because scene exports do not register or
            # instantiate an EmbodiedEnv.
            "scene_id": f"scene-engine-{int(time.time() * 1000)}",
            "background": [
                self._scene_object_config(
                    scene_object=self.scene.table,
                    asset_relative_path=exported_entries[self.scene.table.id],
                    export_root=export_root,
                )
            ],
            "rigid_object": [
                self._scene_object_config(
                    scene_object=asset,
                    asset_relative_path=exported_entries[asset.id],
                    export_root=export_root,
                )
                for asset in self.scene.assets
                if not asset.is_articulated
            ],
            "articulation": [
                self._articulation_config(
                    scene_object=asset,
                    articulated_relative_path=exported_articulated_entries[asset.id],
                    proxy_glb_relative_path=exported_entries[asset.id],
                    export_root=export_root,
                )
                for asset in self.scene.assets
                if asset.is_articulated
            ],
        }
        (export_root / "scene_config.json").write_text(
            json.dumps(scene_config, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (export_root / "scene_graph.json").write_text(
            json.dumps(self.scene_graph.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (export_root / "scene.json").write_text(
            json.dumps(self.scene.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        # Remove only assets absent from the completed scene export.
        self._remove_stale_mesh_assets(
            mesh_assets_root=mesh_assets_root,
            object_ids=set(object_ids),
        )
        self._remove_stale_mesh_assets(
            mesh_assets_root=articulated_assets_root,
            object_ids=set(exported_articulated_entries),
        )

    @staticmethod
    def _copy_scene_object_to_assets(
        *,
        scene_object: SceneObject,
        mesh_assets_root: Path,
    ) -> str:
        """Copy one referenced SimReady GLB and return its config-relative path."""
        object_id = scene_object.id
        if (
            Path(object_id).name != object_id
            or "\\" in object_id
            or object_id in {"", ".", ".."}
        ):
            raise ValueError(
                f"Scene object id is not safe for a GLB filename: {object_id!r}"
            )
        if scene_object.simready_glb_path is None:
            raise ValueError(f"Scene object {object_id!r} has no SimReady GLB path.")

        source_glb_path = Path(scene_object.simready_glb_path).expanduser().resolve()
        if not source_glb_path.is_file():
            raise FileNotFoundError(
                "SimReady GLB for scene object "
                f"{object_id!r} not found: {source_glb_path}"
            )
        destination_glb_path = mesh_assets_root / object_id / f"{object_id}.glb"
        destination_glb_path.parent.mkdir(parents=True, exist_ok=True)
        _copy_asset(source_glb_path, destination_glb_path)
        return destination_glb_path.relative_to(mesh_assets_root.parent).as_posix()

    @staticmethod
    def _copy_articulated_usdc_to_assets(
        *,
        scene_object: SceneObject,
        articulated_assets_root: Path,
    ) -> str:
        """Copy one runtime USDC and return its config-relative path."""
        object_id = scene_object.id
        if scene_object.articulated_usdc_path is None:
            raise ValueError(
                f"Articulated scene object {object_id!r} has no USDC path."
            )
        source_usdc_path = (
            Path(scene_object.articulated_usdc_path).expanduser().resolve()
        )
        if not source_usdc_path.is_file():
            raise FileNotFoundError(
                f"Articulated USDC for scene object {object_id!r} not found: "
                f"{source_usdc_path}"
            )
        destination_usdc_path = (
            articulated_assets_root / object_id / f"{object_id}.usdc"
        )
        destination_usdc_path.parent.mkdir(parents=True, exist_ok=True)
        _copy_asset(source_usdc_path, destination_usdc_path)
        return destination_usdc_path.relative_to(
            articulated_assets_root.parent
        ).as_posix()

    @staticmethod
    def _remove_stale_mesh_assets(
        *,
        mesh_assets_root: Path,
        object_ids: set[str],
    ) -> None:
        """Remove copied asset directories that no longer belong to the scene."""
        for asset_root in mesh_assets_root.iterdir():
            if asset_root.name in object_ids:
                continue
            if asset_root.is_dir():
                shutil.rmtree(asset_root)
            else:
                asset_root.unlink()

    def _scene_object_config(
        self,
        *,
        scene_object: SceneObject,
        asset_relative_path: str,
        export_root: Path,
    ) -> dict[str, object]:
        """Build one z-up scene-only object config from a final y-up object."""
        pos_y_up = SceneExporter._scene_vector(scene_object, "pos")
        rot_y_up = SceneExporter._scene_vector(scene_object, "rot")
        scale_y_up = SceneExporter._scene_vector(scene_object, "scale")
        if scene_object.physics is None:
            raise ValueError(
                f"Scene object {scene_object.id!r} has no SimReady physics settings."
            )

        pos_z_up = _Y_UP_TO_Z_UP_ROTATION @ np.asarray(pos_y_up, dtype=float)
        rotation_y_up = Rotation.from_euler("xyz", rot_y_up, degrees=True).as_matrix()
        rotation_z_up = (
            _Y_UP_TO_Z_UP_ROTATION @ rotation_y_up @ _Y_UP_TO_Z_UP_ROTATION.T
        )
        rot_z_up = Rotation.from_matrix(rotation_z_up).as_euler(
            # RigidObjectCfg.init_rot is interpreted with uppercase XYZ.
            "XYZ",
            degrees=True,
        )

        return {
            **self._appearance_metadata(export_root / asset_relative_path),
            "uid": scene_object.id,
            "category": scene_object.category,
            "name": scene_object.name,
            "description": scene_object.description,
            "is_articulated": scene_object.is_articulated,
            **(
                {"table_state": scene_object.table_state}
                if scene_object.kind == "table"
                else {}
            ),
            "shape": {
                "shape_type": "Mesh",
                "fpath": asset_relative_path,
                "compute_uv": False,
            },
            "attrs": scene_object.physics.attrs,
            "body_type": scene_object.physics.body_type,
            "init_pos": pos_z_up.tolist(),
            "init_rot": rot_z_up.tolist(),
            # Do not permute this scale: it belongs to the original y-up GLB,
            # which SimulationManager itself converts to z-up.
            "body_scale": scale_y_up,
            "center_xy": scene_object.center_xy,
            "support_surface_z": scene_object.support_surface_z,
            "support_contour_xy": scene_object.support_contour_xy,
            "support_optimization_rect_xy": scene_object.support_optimization_rect_xy,
            **(
                {"placement_support": scene_object.placement_support}
                if scene_object.placement_support is not None
                else {}
            ),
            "max_convex_hull_num": scene_object.physics.max_convex_hull_num,
        }

    @staticmethod
    def _opaque_glb_materials(path: Path) -> bool:
        """Accept only self-contained core-material GLBs before color quantization."""
        try:
            with path.open("rb") as stream:
                magic, version, length, size, kind = struct.unpack(
                    "<4sIIII", stream.read(20)
                )
                if (
                    magic != b"glTF"
                    or version != 2
                    or kind != 0x4E4F534A
                    or length != path.stat().st_size
                    or size > length - 20
                ):
                    return False
                document = json.loads(stream.read(size))
            # The proof hashes only this GLB. Relative/remote buffers can change
            # rendered colors without changing that digest.
            if any(
                "uri" in buffer and not buffer["uri"].startswith("data:")
                for buffer in document.get("buffers", [])
            ):
                return False
            materials = document.get("materials", [])
            for mesh in document.get("meshes", []):
                for primitive in mesh["primitives"]:
                    material = (
                        materials[primitive["material"]]
                        if "material" in primitive
                        else {}
                    )
                    # Extensions may replace the core alpha/color source (e.g.
                    # pbrSpecularGlossiness.diffuseFactor). Do not certify their
                    # appearance until an extension-specific reader owns it.
                    if material.get("extensions"):
                        return False
                    # Missing images may disappear from Trimesh's loaded material.
                    # Authored texture use is ineligible even if decoding failed.
                    if "baseColorTexture" in material.get("pbrMetallicRoughness", {}):
                        return False
                    mode = material.get("alphaMode", "OPAQUE")
                    if mode == "OPAQUE":
                        continue
                    # Non-opaque vertex alpha needs its own accessor decoder.
                    if "COLOR_0" in primitive.get("attributes", {}):
                        return False
                    alpha = material.get("pbrMetallicRoughness", {}).get(
                        "baseColorFactor", [1, 1, 1, 1]
                    )[3]
                    if (
                        isinstance(alpha, bool)
                        or not isinstance(alpha, (int, float))
                        or not np.isfinite(alpha)
                        or not 0 <= alpha <= 1
                    ):
                        return False
                    if mode == "MASK":
                        cutoff = material.get("alphaCutoff", 0.5)
                        if (
                            isinstance(cutoff, bool)
                            or not isinstance(cutoff, (int, float))
                            or not np.isfinite(cutoff)
                            or not 0 <= cutoff <= 1
                            or alpha < cutoff
                        ):
                            return False
                    elif mode != "BLEND" or alpha != 1:
                        return False
            return True
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            AttributeError,
            struct.error,
        ):
            return False

    @staticmethod
    def _appearance_metadata(path: Path) -> dict[str, object]:
        """Measure only uniform opaque palette colors in the exported GLB.

        Descriptions, default material colors, textures, combined material/vertex
        channels and mixed appearance cannot certify a named color through this
        conservative adapter.
        """
        import trimesh

        palette = {
            "red": (255, 0, 0),
            "green": (0, 255, 0),
            "blue": (0, 0, 255),
            "white": (255, 255, 255),
            "black": (0, 0, 0),
            "yellow": (255, 255, 0),
        }
        if not SceneExporter._opaque_glb_materials(path):
            return {}
        try:
            scene = trimesh.load_scene(path, process=False)
        except (OSError, ValueError, TypeError, NotImplementedError):
            return {}
        measured = []
        for mesh in scene.geometry.values():
            if not isinstance(mesh, trimesh.Trimesh):
                return {}
            visual = mesh.visual
            material = getattr(visual, "material", None)
            if visual.kind == "vertex":
                colors = np.asarray(visual.vertex_colors)
            elif visual.kind == "face":
                colors = np.asarray(visual.face_colors)
            elif visual.kind == "texture":
                material = visual.material
                if (
                    getattr(material, "baseColorTexture", None) is not None
                    or getattr(material, "image", None) is not None
                    # glTF multiplies COLOR_0 by the material factor. The
                    # single-channel palette adapter cannot qualify both.
                    or visual.vertex_attributes.get("color") is not None
                ):
                    return {}
                color = getattr(material, "baseColorFactor", None)
                if color is None:
                    return {}
                colors = np.asarray(color).reshape(1, -1)
            else:
                return {}
            if (
                colors.ndim != 2
                or colors.shape[1] not in {3, 4}
                or not len(colors)
                or not np.isfinite(colors).all()
            ):
                return {}
            labels = [
                name
                for name, rgb in palette.items()
                if (np.abs(colors[:, :3].astype(float) - rgb) <= 32).all()
            ]
            if len(labels) != 1:
                return {}
            measured.append(labels[0])
        if not measured or len(set(measured)) != 1:
            return {}
        color = measured[0]
        return {
            "properties": {"color": color},
            "property_evidence": {
                "color": {
                    "value": color,
                    "method": "uniform_opaque_srgb_palette/v1",
                    "source": path.relative_to(path.parents[2]).as_posix(),
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            },
        }

    def _articulation_config(
        self,
        *,
        scene_object: SceneObject,
        articulated_relative_path: str,
        proxy_glb_relative_path: str,
        export_root: Path,
    ) -> dict[str, object]:
        """Fit native articulation geometry to the final editable proxy pose."""
        pos_y_up = SceneExporter._scene_vector(scene_object, "pos")
        rot_y_up = SceneExporter._scene_vector(scene_object, "rot")
        proxy_scale_y_up = SceneExporter._scene_vector(scene_object, "scale")
        pos_z_up = _Y_UP_TO_Z_UP_ROTATION @ np.asarray(pos_y_up, dtype=float)
        rotation_y_up = Rotation.from_euler("xyz", rot_y_up, degrees=True).as_matrix()
        rotation_z_up = (
            _Y_UP_TO_Z_UP_ROTATION @ rotation_y_up @ _Y_UP_TO_Z_UP_ROTATION.T
        )
        proxy_rot_z_up = Rotation.from_matrix(rotation_z_up).as_euler(
            "XYZ", degrees=True
        )
        parent_id = self.scene_graph.node_by_id()[scene_object.id].parent_id
        parent = next(o for o in self.scene.objects if o.id == parent_id)
        if parent.kind == "table" and parent.support_surface_z is not None:
            # Table support metadata is measured in canonical z-up coordinates.
            parent_rot = Rotation.from_euler(
                "xyz", parent.rot, degrees=True
            ).as_matrix()
            parent_rot = _Y_UP_TO_Z_UP_ROTATION @ parent_rot @ _Y_UP_TO_Z_UP_ROTATION.T
            if not np.allclose(parent_rot[2], [0, 0, 1], atol=1e-5):
                raise ValueError(
                    "Articulation height placement requires a horizontal table."
                )
            support_z = parent.support_surface_z * self._scene_vector(parent, "scale")[
                1
            ] + float((_Y_UP_TO_Z_UP_ROTATION @ np.asarray(parent.pos))[2])
        else:
            support_z = measure_scene_object_z_up_world_aabb(scene_object=parent)[1][2]
        native_position, native_rotation, native_scale, original_path, yaw_offset = (
            self._fit_articulation_pose(
                scene_object=scene_object,
                proxy_position=pos_z_up,
                proxy_rotation=rotation_z_up,
                support_z=support_z,
                runtime_usdc_path=export_root / articulated_relative_path,
            )
        )
        native_pose = np.eye(4)
        native_pose[:3, :3] = Rotation.from_euler(
            "XYZ", native_rotation, degrees=True
        ).as_matrix()
        native_pose[:3, 3] = native_position
        return {
            "uid": scene_object.id,
            "category": scene_object.category,
            "name": scene_object.name,
            "description": scene_object.description,
            "is_articulated": True,
            "fpath": articulated_relative_path,
            **(
                {
                    "source_usdc_fpath": original_path.relative_to(
                        export_root
                    ).as_posix(),
                    "articulation_yaw_offset_degrees": yaw_offset,
                }
                if original_path is not None
                else {}
            ),
            # The proxy stays in the export so scene edit can keep using GLB AABBs.
            "proxy_glb_fpath": proxy_glb_relative_path,
            # Runtime and editable geometry can use different root frames.
            "init_pos": native_position,
            "proxy_init_pos": pos_z_up.tolist(),
            "init_rot": native_rotation,
            "init_local_pose": native_pose.tolist(),
            "proxy_init_rot": proxy_rot_z_up.tolist(),
            "body_scale": native_scale,
            "proxy_body_scale": proxy_scale_y_up,
            "fix_base": True,
        }

    def _fit_articulation_pose(
        self,
        *,
        scene_object: SceneObject,
        proxy_position: np.ndarray,
        proxy_rotation: np.ndarray,
        support_z: float,
        runtime_usdc_path: Path,
    ) -> tuple[list[float], list[float], list[float], Path | None, int | None]:
        """Compute the runtime frame against the settled GLB and source links."""
        from pxr import Sdf, UsdGeom

        from ._articulation_scale import (
            _has_unbakeable_visual_geometry,
            bake_articulation_scale,
        )

        source_path = Path(scene_object.articulated_usdc_path).resolve()
        existing_asset_dir = self.export_root / "articulated_assets" / scene_object.id
        # Inspect authored arcs without composing them in an anonymous stage.
        layer = (
            Sdf.Layer.OpenAsAnonymous(str(source_path))
            if source_path.parent == existing_asset_dir
            else None
        )
        legacy_composed = bool(
            layer is not None
            and (layer.subLayerPaths or layer.GetExternalReferences())
            and layer.pseudoRoot.GetInfo("upAxis") == UsdGeom.Tokens.z
            and layer.pseudoRoot.GetInfo("metersPerUnit") == 1.0
        )
        source = None if legacy_composed else read_usd_source(source_path)
        legacy_status = None
        native = None
        if source is None:
            assert layer is not None
            legacy_status = (
                "legacy_z_up_sublayers"
                if layer.subLayerPaths
                else "legacy_z_up_references"
            )
        elif UsdGeom.GetStageUpAxis(source.stage) == UsdGeom.Tokens.y:
            legacy_status = "legacy_y_up"
        else:
            native = read_articulation_geometry(source, reset_to_default=True)
            if _has_unbakeable_visual_geometry(source.stage):
                # Retain visual primitives rather than approximating them or
                # loosening the mesh-collision requirements of the fitted path.
                legacy_status = "legacy_z_up_visual_primitives"

        audit_path = runtime_usdc_path.with_name("alignment.json")
        original_path = None
        yaw_offset = scene_object.articulation_yaw_offset_degrees
        if legacy_status is not None:
            if legacy_composed:
                from ._scene_package_metadata import _usd_dependencies

                # Preserve the old height fit for a composed local export.
                # The shared geometry reader still requires self-contained USD.
                _usd_dependencies(source_path, self.export_root)
                staged_source = runtime_usdc_path.with_name(
                    f"{scene_object.id}.source.usdc"
                )
                if source_path.name == staged_source.name:
                    original_path = staged_source
            scale = SceneExporter._articulated_usdc_scale(scene_object)
            rotation = (
                Rotation.from_matrix(proxy_rotation)
                .as_euler("XYZ", degrees=True)
                .tolist()
            )
            position = proxy_position.tolist()
            position[2] = (
                support_z
                + 0.001
                - _articulation_root_bottom_z(source_path, scale, rotation)
            )
            audit = {
                "status": legacy_status,
                "support_z_m": support_z,
            }
        else:
            assert source is not None and native is not None
            proxy = load_scene_object_z_up_mesh(scene_object=scene_object)
            review = None
            if (
                self.vision_client is not None
                and yaw_offset is None
                and scene_object.visible_rgba_path is not None
                and Path(scene_object.visible_rgba_path).is_file()
            ):
                from embodichain.gen_sim.scene_engine.pipeline.utils._articulation_orientation_review import (
                    review_articulation_orientation,
                )

                vision_client = self.vision_client
                reference_image = Path(scene_object.visible_rgba_path)
                view_yaw = self.scene_z_rotation_degrees

                def review(
                    yaw: float, native_upright: np.ndarray
                ) -> tuple[int | None, str]:
                    return review_articulation_orientation(
                        reference_image=reference_image,
                        source=source,
                        geometry=native,
                        native_to_upright=native_upright,
                        proxy_yaw_degrees=yaw,
                        category=scene_object.category,
                        description=scene_object.description,
                        vision_client=vision_client,
                        output_root=audit_path.parent,
                        view_yaw_degrees=view_yaw,
                    )

            alignment = align_articulation_proxy(
                proxy_oriented_vertices=proxy.vertices,
                proxy_world_rotation=proxy_rotation,
                proxy_world_position=proxy_position,
                native_footprint_vertices=native.vertices,
                native_collision_vertices=native.vertices,
                native_root_up=native.root_local_up,
                support_z=support_z,
                saved_heading_degrees=yaw_offset,
                review_heading=review,
            )
            yaw_offset = alignment.native_heading_degrees
            fit = alignment.fit
            position = fit.position_z_up.tolist()
            rotation = (
                Rotation.from_matrix(fit.rotation_z_up)
                .as_euler("XYZ", degrees=True)
                .tolist()
            )
            original_path = runtime_usdc_path.with_name(
                f"{scene_object.id}.source.usdc"
            )
            _copy_asset(source.path, original_path)
            bake_articulation_scale(
                original_path,
                runtime_usdc_path,
                native_scale_matrix=fit.native_scale_transform,
            )
            scale = [1.0] * 3
            audit = {
                "status": "fitted",
                "support_z_m": support_z,
                "proxy_yaw_degrees": alignment.proxy_yaw_degrees,
                "native_root_up": native.root_local_up.tolist(),
                "native_to_standard": alignment.native_to_standard.tolist(),
                "orientation_source": alignment.orientation_source,
                "orientation_reason": alignment.orientation_reason,
                "native_heading_degrees": alignment.native_heading_degrees,
                "shape_score": alignment.shape_score,
                "near_equal_frames": alignment.near_equal_frames,
                "standard_scale": fit.standard_scale.tolist(),
                "scale_baked_into_usdc": True,
                "proxy_footprint_m": fit.proxy_footprint_size.tolist(),
                "native_footprint_m": fit.fitted_footprint_size.tolist(),
                "axis_coverage": fit.axis_coverage.tolist(),
            }
            if alignment.orientation_source == "geometry" and (
                self.vision_client is not None or alignment.near_equal_frames > 1
            ):
                log_warning(
                    f"Articulation {scene_object.id!r} used geometry to select its "
                    f"heading; see {audit_path}."
                )
        audit_path.write_text(
            json.dumps(
                {**audit, "init_pos": position, "init_rot": rotation, "scale": scale},
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return position, rotation, scale, original_path, yaw_offset

    @staticmethod
    def _articulated_usdc_scale(scene_object: SceneObject) -> list[float]:
        """Return the finite positive y-up scale for one USDC asset."""
        scale = scene_object.articulated_usdc_scale
        if not isinstance(scale, list) or len(scale) != 3:
            raise ValueError(
                f"Articulated scene object {scene_object.id!r} has no USDC scale."
            )
        typed_scale = [float(value) for value in scale]
        if not np.all(np.isfinite(typed_scale)) or any(
            value <= 0.0 for value in typed_scale
        ):
            raise ValueError(
                f"Articulated scene object {scene_object.id!r} has invalid USDC scale."
            )
        return typed_scale

    @staticmethod
    def _scene_vector(scene_object: SceneObject, field_name: str) -> list[float]:
        """Read one finite final y-up layout vector from a scene object."""
        values = getattr(scene_object, field_name)
        if not isinstance(values, list) or len(values) != 3:
            raise ValueError(
                f"Scene object {scene_object.id!r} has no final "
                f"{field_name!r} vector."
            )
        vector = [float(value) for value in values]
        if not np.all(np.isfinite(vector)):
            raise ValueError(
                f"Scene object {scene_object.id!r} has non-finite " f"{field_name!r}."
            )
        return vector
