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

"""Film the MicroDuck Motion Lab in EmbodiChain's OfflineRT renderer."""

from __future__ import annotations

import argparse
from hashlib import file_digest
import json
import math
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d
import torch

from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import DLSSCfg, DenoisingCfg, RenderCfg, VisualObjectCfg
from embodichain.lab.sim.material import VisualMaterialCfg
from embodichain.lab.sim.sensors import CameraCfg
from embodichain.lab.sim.shapes import CubeCfg, CylinderCfg, MeshCfg, SphereCfg
from embodichain.lab.visualization import VisualizationCfg

from embodichain.extensions.models.policy._microduck._catalog import (
    REPLAYS,
    require_download,
)
from ._assets import DEFAULT_CACHE, resources
from ._venue import LAYOUT_PATH, Surface, add_venue, load_layout


def _material(row: dict, texture: Path | None = None) -> VisualMaterialCfg:
    """Use satin finishes for the robot and physically readable task props."""
    name = row["material"] or row["name"]
    color = row["color"][:3] + [1.0]
    roughness, metallic = 0.48, 0.08
    if row["actor"]:
        roughness = 0.29
        if any(
            word in name for word in ("leg", "yaw", "bearing", "ankle", "case", "xl330")
        ):
            roughness, metallic = 0.40, 0.20
        if any(word in name for word in ("lens", "noenoeil", "camera")):
            roughness, metallic = 0.21, 0.17
        if any(word in name for word in ("sole", "tire", "wheel")):
            roughness, metallic = 0.58, 0.04
    elif "mat_collision" in name:
        color, roughness = [0.24, 0.40, 0.46, 1], 0.71
    elif "corridor" in name or "wall" in name:
        color, roughness = [0.41, 0.47, 0.50, 1], 0.56
    elif "pillar" in name or "desk_leg" in name:
        color, roughness, metallic = [0.25, 0.31, 0.34, 1], 0.48, 0.22
    elif "platform" in name or "desktop" in name:
        color, roughness = [0.60, 0.57, 0.49, 1], 0.36
    elif "tread" in name or "rail" in name:
        color, roughness, metallic = [0.35, 0.44, 0.46, 1], 0.42, 0.22
    elif "ball" in name:
        color, roughness = [0.94, 0.46, 0.14, 1], 0.42
    if texture:
        color, roughness, metallic = [1, 1, 1, 1], 0.54, 0.0
    return VisualMaterialCfg(
        uid=f"part_{name.replace('/', '_')}",
        base_color=color,
        roughness=roughness,
        metallic=metallic,
        base_color_texture=str(texture) if texture else None,
    )


def _shape(row: dict, material: VisualMaterialCfg, archive):
    kind = row["type"]
    size = np.asarray(row["size"])
    if kind == "mesh":
        mesh = row["mesh"]
        return (
            MeshCfg(
                vertices=archive[mesh + "_vertices"],
                triangles=archive[mesh + "_faces"],
                normals=(
                    archive[mesh + "_normals"] if mesh + "_normals" in archive else None
                ),
                uv_coords=archive[mesh + "_uv"] if mesh + "_uv" in archive else None,
                visual_material=material,
            ),
            None,
        )
    if kind == "box":
        return CubeCfg(size=(2 * size).tolist(), visual_material=material), None
    if kind == "cylinder":
        return (
            CylinderCfg(radius=size[0], half_height=size[1], visual_material=material),
            None,
        )
    if kind == "sphere":
        return SphereCfg(radius=size[0], resolution=36, visual_material=material), None
    if kind == "ellipsoid":
        return SphereCfg(radius=1.0, resolution=28, visual_material=material), tuple(
            size
        )
    if kind == "capsule":
        from trimesh.creation import capsule

        mesh = capsule(height=2 * size[1], radius=size[0])
        return (
            MeshCfg(
                vertices=mesh.vertices,
                triangles=mesh.faces,
                normals=mesh.vertex_normals,
                visual_material=material,
            ),
            None,
        )
    raise ValueError(f"Unsupported measured presentation shape {kind!r}")


def _add_fixture_markings(
    scene: SimulationManager, parts: list[dict], first: np.ndarray
) -> None:
    """Mark real take-off and contact surfaces using their recorded world sizes."""
    accents = Surface()
    for i, part in enumerate(parts):
        name = part["name"]
        if part["actor"] or part["type"] != "box":
            continue
        x, y, z = first[i, :3, 3]
        hx, hy, hz = part["size"]
        if (
            "platform_collision" in name
            or "platform_a_collision" in name
            or "platform_b_collision" in name
        ):
            for side in (-1, 1):
                a, b = x - hx + 0.018, x + hx - 0.018
                accents.line(
                    (a, y + side * (hy - 0.021)),
                    (b, y + side * (hy - 0.021)),
                    0.008,
                    z + hz + 0.001,
                )
        if "mat_collision" in name:
            for xx, sign in ((x - hx + 0.046, 1), (x + hx - 0.046, -1)):
                for yy, ys in ((y - hy + 0.035, 1), (y + hy - 0.035, -1)):
                    accents.line(
                        (xx, yy), (xx + sign * 0.065, yy), 0.007, z + hz + 0.0008
                    )
                    accents.line(
                        (xx, yy), (xx, yy + ys * 0.045), 0.007, z + hz + 0.0009
                    )
        if "corridor" in name:
            # The ruler is placed on the front exterior, away from the bracing faces.
            y_front = y - hy - 0.001
            exterior = x + math.copysign(hx * 0.50, x)
            for level in np.arange(max(0.05, z - hz + 0.08), z + hz - 0.035, 0.10):
                half = 0.011 if int(round(level * 10)) % 5 == 0 else 0.006
                accents.face(
                    (
                        (exterior - half, y_front, level - 0.002),
                        (exterior + half, y_front, level - 0.002),
                        (exterior + half, y_front, level + 0.002),
                        (exterior - half, y_front, level + 0.002),
                    )
                )
    accents.bind(
        scene,
        "fixture_markings",
        VisualMaterialCfg(
            uid="lab_fixture_marks", base_color=[0.86, 0.72, 0.48, 1], roughness=0.51
        ),
    )


def _view(
    policy: str,
    root: np.ndarray,
    wide: bool = False,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Select a camera rail that includes both the contact point and the task prop."""
    center = gaussian_filter1d(root, 5.0, axis=0, mode="nearest")
    targets = center.copy()
    if policy.startswith("kick"):
        targets[:] = [0.57, 0, 0.115]
        offset, focal = (0.49, -1.51, 0.46), 0.86
    elif policy == "basketball":
        targets[:, 2] = 0.247
        offset, focal = (0.55, -0.95, 0.27), 0.93
    elif policy == "backflip":
        targets[:] = [0.44, -0.012, 0.70]
        offset, focal = (1.02, -2.50, 0.48), 0.83
    elif policy == "long-jump":
        targets[:] = [0.12, -0.018, 0.244]
        offset, focal = (0.55, -1.45, 0.45), 0.91
    elif policy.startswith("chimney"):
        targets[:, :2] = (0, 0)
        targets[:, 2] = np.clip(center[:, 2], 0.33, 2.29)
        offset, focal = (0.071, -1.27, 0.14), 1.11
    elif policy.startswith("desk"):
        targets[:] = [0.47, -0.02, 0.41]
        offset, focal = (-0.79, -1.57, 0.20), 0.97
    elif "swizzle" in policy or policy.startswith("roller"):
        targets[:, 0] = 0.32 + 0.47 * (center[:, 0] - center[0, 0])
        targets[:, 1] *= 0.45
        targets[:, 2] = 0.100
        offset, focal = (0.59, -1.02, 0.26), 1.04
    else:
        targets[:, 0] = 0.06 + 0.78 * (center[:, 0] - center[0, 0])
        targets[:, 1] = 0.35 * (center[:, 1] - center[0, 1])
        targets[:, 2] = 0.121 + 0.25 * (center[:, 2] - 0.12)
        offset, focal = (0.45, -0.83, 0.24), 1.13
    if wide:
        if policy.startswith("chimney"):
            targets[:] = (0, 0, 1.23)
            offset, focal = (0.10, -3.84, 0.45), 0.82
        else:
            targets[:, 2] += 0.14
            offset = (0.86 * offset[0], 1.49 * offset[1], 0.60 * offset[2])
            focal *= 0.87
    return targets + offset, targets, focal


def render(args: argparse.Namespace) -> None:
    textures = args.h1_assets or resources(args.assets_cache)
    textures = textures.expanduser().resolve()
    if (textures / "cinema_assets").is_dir():
        textures = textures / "cinema_assets"
    layout = load_layout(args.layout)
    zones = layout["zones"]
    zone = args.bay
    if zone is None:
        replay = REPLAYS.get(args.policy)
        motion = replay.motion if replay is not None else args.policy
        matches = [name for name, bay in zones.items() if motion in bay["motions"]]
        if len(matches) != 1:
            raise ValueError(f"Choose a --bay for {args.policy}: {', '.join(zones)}")
        (zone,) = matches
    elif zone not in zones:
        raise ValueError(f"Unknown bay {zone!r}; choose from: {', '.join(zones)}")
    source = args.traces / f"{args.policy}.npz"
    if not source.is_file():
        raise FileNotFoundError(source)
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = np.load(source, allow_pickle=False)
    meta = json.loads(str(protocol["metadata"]))
    poses = protocol["poses"]
    root = protocol["root"]
    fps = int(meta["fps"])
    if (
        meta["version"] not in (1, 2)
        or meta["policy"] != args.policy
        or poses.shape != (len(root), len(meta["parts"]), 4, 4)
    ):
        raise ValueError(
            "The recorded solver scene does not match the requested policy"
        )
    geometry = protocol
    if meta["version"] == 2:
        geometry = np.load(
            require_download(
                source.with_suffix(".geometry.npz"), meta["geometry_sha256"]
            ),
            allow_pickle=False,
        )
    config = RenderCfg(
        renderer="rt",
        spp=args.spp,
        tone_mapping_enabled=True,
        tone_mapping_type="aces",
        tone_mapping_exposure=args.exposure,
        min_bounces=3,
        max_bounces=7,
        denoising=DenoisingCfg(window=args.denoiser, offscreen=args.denoiser),
        dlss=DLSSCfg(
            dlss_quality=3, tiled_enabled=False, frame_time_delta_ms=1000 / fps
        ),
    )
    sim = SimulationManager(
        SimulationManagerCfg(
            headless=True,
            visualization=VisualizationCfg(backend="none"),
            device="cpu",
            startup_summary="off",
            robot_ik_gizmo=None,
            enable_ground_plane=False,
            render_cfg=config,
        )
    )
    try:
        with TemporaryDirectory(dir=args.output) as scratch_dir:
            scratch = Path(scratch_dir)
            add_venue(sim, layout, zone, textures, scratch)
            objects = []
            textures_by_key = {}
            for i, row in enumerate(meta["parts"]):
                texture = None
                key = row.get("texture")
                if key and key in geometry:
                    if key not in textures_by_key:
                        texture = scratch / f"replay_texture_{i:03d}.png"
                        Image.fromarray(geometry[key]).save(texture)
                        textures_by_key[key] = texture
                    texture = textures_by_key[key]
                shape, scale = _shape(row, _material(row, texture), geometry)
                objects.append(
                    sim.add_visual_object(
                        VisualObjectCfg(
                            uid=f"replay_part_{i:03d}", shape=shape, body_scale=scale
                        ),
                    )
                )
            _add_fixture_markings(sim, meta["parts"], poses[0])
            eyes, targets, focal = _view(args.policy, root, args.wide)
            lens = focal * args.width
            camera = sim.add_sensor(
                CameraCfg(
                    uid="lab_camera",
                    width=args.width,
                    height=args.height,
                    near=0.013,
                    far=30,
                    enable_color=True,
                    enable_depth=False,
                    intrinsics=(lens, lens, args.width / 2, args.height / 2),
                    extrinsics=CameraCfg.ExtrinsicsCfg(
                        eye=tuple(eyes[0]),
                        target=tuple(targets[0]),
                        up=(0, 0, 1),
                    ),
                )
            )
            sim.prepare()
            sim.enable_physics(False)
            moving = np.flatnonzero(
                np.max(np.abs(poses - poses[0]), axis=(0, 2, 3)) > 1e-6
            )
            for i, obj in enumerate(objects):
                obj.set_local_pose(torch.from_numpy(poses[:1, i]))

            def update(index: int) -> None:
                for i in moving:
                    objects[i].set_local_pose(
                        torch.from_numpy(poses[index : index + 1, i])
                    )
                camera.look_at(
                    torch.from_numpy(eyes[index : index + 1].astype(np.float32)),
                    torch.from_numpy(targets[index : index + 1].astype(np.float32)),
                )

            def image() -> np.ndarray:
                sim.render_camera_group([camera.group_id])
                camera.update(fetch_only=True)
                rgb = camera.get_data()["color"][0].cpu().numpy()[..., :3]
                if rgb.shape != (args.height, args.width, 3):
                    raise RuntimeError(f"Unexpected native camera frame {rgb.shape}")
                return np.ascontiguousarray(rgb)

            first = int(
                round((args.still if args.still is not None else args.start) * fps)
            )
            if first >= len(poses):
                raise ValueError(
                    "The requested start is later than the recorded episode"
                )
            update(first)
            for _ in range(7):
                sim.render_camera_group([camera.group_id])
            if args.still is not None:
                name = f"{args.policy}{'-wide' if args.wide else ''}"
                output = args.output / f"{name}-{first:04d}.png"
                Image.fromarray(image()).save(output)
                print(f"STILL {output}", flush=True)
                return

            last = (
                min(len(poses), int(round(args.stop * fps)))
                if args.stop is not None
                else len(poses)
            )
            if last <= first:
                raise ValueError("The recorded clip contains no selected frames")
            output = args.output / f"{args.policy}.mp4"
            temporary = output.with_suffix(".rendering.mp4")
            writer = subprocess.Popen(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-f",
                    "rawvideo",
                    "-pixel_format",
                    "rgb24",
                    "-video_size",
                    f"{args.width}x{args.height}",
                    "-framerate",
                    str(fps),
                    "-i",
                    "-",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-crf",
                    "18",
                    "-threads",
                    "3",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(temporary),
                ],
                stdin=subprocess.PIPE,
            )
            assert writer.stdin is not None
            try:
                for index in range(first, last):
                    update(index)
                    writer.stdin.write(image().tobytes())
                    if (index - first + 1) % 50 == 0:
                        print(
                            f"FRAME {args.policy} {index-first+1}/{last-first}",
                            flush=True,
                        )
            finally:
                writer.stdin.close()
                status = writer.wait()
            if status != 0:
                raise RuntimeError(f"FFmpeg could not encode {args.policy}")
            temporary.replace(output)
            with source.open("rb") as handle:
                digest = file_digest(handle, "sha256").hexdigest()
            (args.output / f"{args.policy}.json").write_text(
                json.dumps(
                    {
                        "policy": args.policy,
                        "zone": zone,
                        "renderer": "EmbodiChain DexSim OfflineRT",
                        "trace_sha256": digest,
                        "frame_start": first,
                        "frame_count": last - first,
                        "fps": fps,
                        "resolution": [args.width, args.height],
                        "h1_texture_directory": str(textures),
                        "video": str(output),
                    },
                    indent=2,
                )
                + "\n"
            )
            print(f"VIDEO {output}", flush=True)
    except BaseException:
        import traceback

        traceback.print_exc()
        raise
    finally:
        if geometry is not protocol:
            geometry.close()
        protocol.close()
        sim.destroy()
        SimulationManager.flush_cleanup_queue()


def main() -> None:
    """Run one preset camera through a native policy's recorded timeline."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", help="Policy ID stored in the trace")
    parser.add_argument("--bay", help="Override the bay selected for the policy")
    parser.add_argument("--traces", type=Path)
    parser.add_argument("--h1-assets", type=Path)
    parser.add_argument("--assets-cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--prepare-assets", action="store_true")
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/microduck_motion_lab")
    )
    parser.add_argument("--layout", type=Path, default=LAYOUT_PATH)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--spp", type=int, default=5)
    parser.add_argument("--exposure", type=float, default=1.15)
    parser.add_argument("--denoiser", choices=("dlss", "optix"), default="dlss")
    parser.add_argument("--still", type=float)
    parser.add_argument(
        "--wide", action="store_true", help="Use the venue establishing camera"
    )
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--stop", type=float)
    args = parser.parse_args()
    args.assets_cache = args.assets_cache.expanduser().resolve()
    if args.prepare_assets:
        print(resources(args.assets_cache, prepare=True))
        return
    if args.policy is None or args.traces is None:
        parser.error("--policy and --traces are required to render")
    if re.fullmatch(r"[a-z0-9][a-z0-9_-]*", args.policy) is None:
        parser.error("--policy must be a lowercase policy ID")
    if min(args.width, args.height, args.spp) <= 0 or args.width % 2 or args.height % 2:
        parser.error("Use positive even image dimensions and a positive sample count")
    cuts = [x for x in (args.still, args.start, args.stop) if x is not None]
    if not np.isfinite(cuts).all() or min(cuts) < 0:
        parser.error("Shot times must be finite and nonnegative")
    render(args)


if __name__ == "__main__":
    main()
