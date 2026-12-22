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
import json
import re
import subprocess
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from embodichain.extensions.playground.presentations.motion_lab._assets import (
    DEFAULT_CACHE,
    resources,
)
from embodichain.extensions.playground.scenarios.microduck._catalog import (
    require_download,
)
from embodichain.extensions.playground.presentations.motion_lab._motion_lab import (
    MotionLab,
    camera_rail,
    render_cfg,
    zone_for,
)
from embodichain.extensions.playground.presentations.motion_lab._venue import (
    LAYOUT_PATH,
    load_layout,
)
from PIL import Image
from scipy.ndimage import gaussian_filter1d

from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.visualization import VisualizationCfg


def render(args: argparse.Namespace) -> None:
    textures = args.h1_assets or resources(args.assets_cache)
    textures = textures.expanduser().resolve()
    if (textures / "cinema_assets").is_dir():
        textures = textures / "cinema_assets"
    layout = load_layout(args.layout)
    zone = zone_for(args.policy, layout, args.bay)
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
    config = render_cfg(fps, args.spp, args.exposure, args.denoiser)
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
            eyes, targets, focal = camera_rail(
                args.policy,
                gaussian_filter1d(root, 5.0, axis=0, mode="nearest"),
                args.wide,
            )
            lab = MotionLab(
                sim,
                layout,
                zone,
                textures,
                scratch,
                meta["parts"],
                geometry,
                poses[0],
                eyes[0],
                targets[0],
                focal,
                args.width,
                args.height,
            )
            sim.prepare()
            sim.enable_physics(False)
            moving = np.flatnonzero(
                np.max(np.abs(poses - poses[0]), axis=(0, 2, 3)) > 1e-6
            )
            first = int(
                round((args.still if args.still is not None else args.start) * fps)
            )
            if first >= len(poses):
                raise ValueError(
                    "The requested start is later than the recorded episode"
                )
            lab.update(poses[first], eyes[first], targets[first])
            if args.still is not None:
                name = f"{args.policy}{'-wide' if args.wide else ''}"
                output = args.output / f"{name}-{first:04d}.png"
                Image.fromarray(lab.image()).save(output)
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
                    lab.update(poses[index], eyes[index], targets[index], moving)
                    writer.stdin.write(lab.image().tobytes())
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
        try:
            if geometry is not protocol:
                geometry.close()
            protocol.close()
        finally:
            sim.close()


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
