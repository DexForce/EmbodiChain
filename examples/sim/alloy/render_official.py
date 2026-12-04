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

"""Replay measured poses and vertices with Alloy's official full-material camera.

Run once per case. The upstream checkout supplies both scene recipes and camera
gate look dictionaries. No dynamics are advanced during rendering.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
from types import ModuleType
from typing import Any
import runpy
import sys
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

# Fixed eye/target/FOV per comparison. These physical examples have no upstream
# video cameras; the framing is shared by the two replays.
VIEWS = {
    "01_drop_box": ((1.12, -1.30, 1.70), (0.0, 0.0, 0.49), 40.0),
    "02_gripper_lift": ((0.30, -0.038, 0.278), (0.0, 0.0, 0.10), 42.0),
    "cloth_on_ball": ((0.83, -0.88, 1.09), (0.0, 0.0, 0.37), 42.0),
    "cloth_and_rigid": ((0.61, -0.68, 0.75), (0.0, 0.0, 0.28), 42.0),
    "soft_fluid_cup": ((0.086, -0.105, 0.284), (0.0, 0.0, 0.045), 34.0),
    "tilt_pour": ((0.190, -0.323, 0.371), (-0.012, 0.0, 0.113), 41.0),
}
REFERENCES = {
    "01_drop_box": "api/01_drop_box",
    "02_gripper_lift": "api/02_gripper_lift",
    "cloth_on_ball": "api/04_cloth_on_ball",
    "cloth_and_rigid": "basics/10_cloth_and_rigid",
    "soft_fluid_cup": "soft/soft_fluid_cup",
    "tilt_pour": "api/06_tilt_pour",
}


def source_scene(checkout: Path, case: str, alloy: ModuleType) -> Any:
    """Load the original declarations up to the call to alloy.build."""

    class Ready(Exception):
        pass

    recipe = checkout / "examples" / (REFERENCES[case] + ".py")

    def stop(scene):
        raise Ready(scene)

    with (
        patch.object(alloy, "build", new=stop),
        patch.object(sys, "argv", [str(recipe)]),
    ):
        try:
            runpy.run_path(str(recipe), run_name="__main__")
        except Ready as result:
            return result.args[0]
    raise RuntimeError(f"Missing scene build in {recipe}")


def gate_look(checkout: Path, case: str) -> dict[str, Any]:
    """Apply the upstream gate studio and material library to the example labels."""
    water = case in ("soft_fluid_cup", "tilt_pour")
    script = "liquid_gate_scene.py" if water else "deform_gate_scenes.py"
    look = deepcopy(runpy.run_path(str(checkout / "examples/camera" / script))["LOOK"])
    for rule in look["assign"]:
        if rule["match"] == "towel":
            rule["match"] = "cloth|sheet"
    if water:
        # The source API pours sit directly on the floor. Apply the camera
        # gate's slate tabletop finish to that support so the pale cup and
        # clear water remain visible under the gate's area light.
        for rule in look["assign"]:
            if rule["match"] == "ground":
                rule["material"] = "table_top"
    if not water:
        # Match otherwise unnamed primitive/robot shapes to material presets
        # shipped in the Alloy look library rather than its debug colours.
        look["materials"].update(
            {
                "palm_metal": {
                    "preset": "aluminum_bare",
                    "base_color": [0.20, 0.22, 0.24],
                    "roughness": 0.36,
                },
                "finger_pad": {
                    "preset": "rubber_black",
                    "base_color": [0.032, 0.036, 0.04],
                    "roughness": 0.60,
                },
                "block_finish": {
                    "preset": "plastic_matte",
                    "base_color": [0.50, 0.15, 0.035],
                    "roughness": 0.38,
                },
                "ball_finish": {"preset": "brass"},
            }
        )
        look["assign"][:0] = [
            {"match": "finger", "material": "finger_pad"},
            {"match": "palm", "material": "palm_metal"},
            {"match": "cube|box", "material": "block_finish"},
            {"match": "ball", "material": "ball_finish"},
        ]
    if case == "tilt_pour":
        look["assign"].append({"match": "jug", "material": "cup_glaze"})
    return look


def restore(
    sim: Any,
    case: str,
    row: int,
    data: dict[str, np.ndarray],
    native: bool,
    initial: np.ndarray,
    elapsed: float,
) -> None:
    state = sim.engine.state
    poses = initial.copy()
    bodies = sim.index.bodies

    def put(name, xyz, quat=None):
        i = bodies[name]
        poses[i, :3] = np.asarray(xyz).reshape(3)
        if quat is not None:
            poses[i, 3:] = np.asarray(quat).reshape(4)

    if case == "01_drop_box":
        put(
            "box",
            data["box.pos"][row],
            data["box.quat_wxyz"][row].reshape(4)[[1, 2, 3, 0]],
        )
    elif case == "02_gripper_lift":
        if native:
            for name in ("cube", "gripper/finger_left", "gripper/finger_right"):
                put(name, data[name + ".pos"][row], data[name + ".quat_xyzw"][row])
            # The palm only translates on Z; its fixed offset above both slide
            # joints is defined by the original MJCF.
            palm = (
                poses[bodies["gripper/finger_left"], :3]
                + poses[bodies["gripper/finger_right"], :3]
            ) / 2 + [0, 0, 0.04]
            put("gripper/palm", palm)
        else:
            for name in ("cube", "palm", "finger_left", "finger_right"):
                pose = data[name][row].reshape(7)
                put(name if name == "cube" else "gripper/" + name, pose[:3], pose[3:])
    else:
        name = {"cloth_on_ball": "cloth", "cloth_and_rigid": "sheet"}.get(case, "water")
        points = data[name + ".points"][row]
        if points.shape != (sim.engine.model.particle_count, 3):
            raise ValueError("Particle count differs from the render model")
        state.particle_q.assign(np.ascontiguousarray(points, dtype=np.float32))
        if case == "cloth_and_rigid":
            put("ball", data["ball.pos"][row])
        if case == "tilt_pour":
            # Both records save water; reconstruct the prescribed vessel motion
            # from the exact upstream kinematic drive around the jug's lip.
            i = bodies["jug"]
            pivot = np.array([-0.031, 0, 0.174])
            turn = Rotation.from_rotvec([0, np.deg2rad(min(90.0, 40.0 * elapsed)), 0])
            put(
                "jug",
                pivot + turn.apply(initial[i, :3] - pivot),
                (turn * Rotation.from_quat(initial[i, 3:])).as_quat(),
            )
    if state.body_q is not None:
        state.body_q.assign(poses)


def render(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(args.checkout.resolve()))
    import alloy
    from alloy.camera import Camera, camera_scene, write_png

    case = args.case
    sim = alloy.build(source_scene(args.checkout, case, alloy), device="cuda:0")
    dest = args.out / case
    dest.mkdir(parents=True, exist_ok=True)
    try:
        look = gate_look(args.checkout, case)
        sc = camera_scene(sim, look=look, quality="full", device="cuda:0")
        eye, target, fov = VIEWS[case]
        cam = Camera(
            "review",
            look_at=(eye, target),
            width=args.width,
            height=args.height,
            fov=fov,
            spp=args.spp,
            denoise=args.denoise,
            backend="warp",
        )
        initial = (
            sim.engine.state.body_q.numpy()
            if sim.engine.state.body_q is not None
            else np.empty((0, 7))
        )
        sources = [
            args.results / case / "traj.npz",
            next((args.reference / Path(REFERENCES[case]).name).glob("*.npz")),
        ]
        clocks = []
        for path in sources:
            with np.load(path) as npz:
                clocks.append(np.round(npz["t"] - npz["t"][0], 6))
        common = np.intersect1d(*clocks)
        if len(common) < 2 or common[0] != 0 or abs(common[-1] - clocks[0][-1]) > 1e-5:
            raise ValueError("No common timeline covering both recordings")
        outputs = {}
        for side, path in zip(("host", "upstream"), sources):
            if side == "host" and args.reference_only:
                continue
            with np.load(path) as npz:
                data = {k: npz[k] for k in npz.files}
            ts = data["t"] - data["t"][0]
            frames = []
            times = (
                np.linspace(0, ts[-1], args.frames)
                if not args.preview
                else [ts[-1] * 0.52]
            )
            cache = {}
            for t in times:
                sample = common[np.abs(common - t).argmin()]
                idx = int(np.abs(ts - sample).argmin())
                if idx not in cache:
                    restore(
                        sim,
                        case,
                        idx,
                        data,
                        side == "upstream",
                        initial,
                        float(ts[idx]),
                    )
                    rgb = cam.render(sc, sim.engine.state, seed=17).numpy()[0].copy()
                    file = dest / f"{side}-{idx:04d}.png"
                    write_png(file, rgb)
                    cache[idx] = file.name
                frames.append({"file": cache[idx], "time": float(ts[idx])})
            outputs[side] = frames
        (dest / ("preview.json" if args.preview else "frames.json")).write_text(
            json.dumps(
                {
                    "case": case,
                    "quality": "full",
                    "denoise": args.denoise,
                    "spp": args.spp,
                    "seed": 17,
                    "eye": eye,
                    "target": target,
                    "fov": fov,
                    "look": look,
                    **outputs,
                },
                indent=2,
            )
        )
        print("Rendered", case, flush=True)
    finally:
        sim.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("checkout", "results", "reference", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("case", choices=VIEWS)
    p.add_argument(
        "--reference-only",
        action="store_true",
        help="Render only upstream frames at timestamps shared with the host recording",
    )
    p.add_argument("--preview", action="store_true")
    p.add_argument("--denoise", choices=("oidn", "learned"))
    p.add_argument("--spp", type=int, default=128)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=400)
    p.add_argument("--frames", type=int, default=61)
    render(p.parse_args())
