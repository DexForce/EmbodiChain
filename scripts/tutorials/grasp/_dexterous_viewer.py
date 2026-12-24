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

"""Interactive FK and recorded-state playback for the Revo1 grasp tutorial."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import time
from typing import Any
from xml.etree import ElementTree

import numpy as np
from scipy.spatial.transform import Rotation
import viser
from viser.extras import ViserUrdf
import yourdfpy

__all__ = ["browse"]


def _hand(server: viser.ViserServer, urdf: Path) -> ViserUrdf:
    # Remove mimic tags only in the in-memory viewer model. This lets each
    # follower display its actual measured state instead of recomputing it.
    root = ElementTree.parse(urdf).getroot()
    for joint in root.findall("joint"):
        for mimic in joint.findall("mimic"):
            joint.remove(mimic)
    model = yourdfpy.URDF.load(
        io.BytesIO(ElementTree.tostring(root)),
        mesh_dir=str(urdf.parent),
        build_scene_graph=False,
        build_collision_scene_graph=True,
        load_meshes=False,
        load_collision_meshes=True,
    )
    return ViserUrdf(
        server,
        model,
        root_node_name="/hand",
        load_meshes=False,
        load_collision_meshes=True,
        collision_mesh_color_override=(0.59, 0.73, 0.87),
    )


def _status(trial: dict[str, Any]) -> str:
    if trial["status"] != "ok":
        return "Unverified"
    return "Passed" if trial["success"] else "Failed"


def _wxyz(pose: np.ndarray) -> np.ndarray:
    return Rotation.from_matrix(pose[..., :3, :3]).as_quat()[..., [3, 0, 1, 2]]


def _show(
    server: viser.ViserServer,
    urdf: Path,
    archive: np.lib.npyio.NpzFile,
    trials: list[dict[str, Any]],
    dt: float,
) -> None:
    data = {key: archive[key] for key in archive.files if not key.startswith("trial_")}
    ids = data["candidate_ids"]
    if list(ids) != [t["candidate_id"] for t in trials]:
        raise ValueError("Candidate and trial IDs do not match")
    server.gui.configure_theme(
        show_logo=False, show_share_button=False, brand_color=(22, 122, 124)
    )
    server.scene.set_up_direction("+z")
    server.scene.add_grid(
        "/floor", width=0.6, height=0.6, cell_size=0.02, section_size=0.1
    )
    obj = server.scene.add_mesh_simple(
        "/object",
        data["mesh_vertices"],
        data["mesh_triangles"],
        color=(237, 157, 53),
        opacity=0.85,
    )
    initial = np.eye(4)
    initial[2, 3] = -data["mesh_vertices"][:, 2].min()
    palm = server.scene.add_frame("/hand", show_axes=False)
    hand = _hand(server, urdf)
    names = hand.get_actuated_joint_names()
    order = [data["full_joint_names"].tolist().index(name) for name in names]
    active = set(data["joint_names"])
    poses = initial @ data["object_from_tcp"]
    axes = server.scene.add_batched_axes(
        "/candidates",
        _wxyz(poses),
        poses[:, :3, 3],
        axes_length=0.022,
        axes_radius=0.0006,
    )

    @server.on_client_connect
    def _camera(client: viser.ClientHandle) -> None:
        client.camera.position = (0.32, -0.38, 0.27)
        client.camera.look_at = (0.0, 0.0, 0.11)
        client.camera.fov = np.deg2rad(42)

    statuses = [_status(t) for t in trials]
    labels = {f"#{int(cid)} · {statuses[i]}": i for i, cid in enumerate(ids)}
    gui = server.gui
    gui.add_markdown(
        f"### Revo1 · {len(ids)} {'grasp' if len(ids)==1 else 'grasps'}\n"
        f"{statuses.count('Passed')} passed · {statuses.count('Failed')} failed · "
        f"{statuses.count('Unverified')} unverified"
    )
    group = gui.add_dropdown("Filter", ("All", *sorted(set(statuses))))
    choice = gui.add_dropdown(
        "Candidate", tuple(labels), hint="Select a row here or click a TCP frame."
    )
    mode = gui.add_dropdown("View", ("Geometry", "Measured"))
    close = gui.add_slider("Finger curl (%)", 0, 100, 1, 100)
    frame = gui.add_slider("Physics step", 1, 2, 1, 1)
    playing = gui.add_checkbox("Play", False)
    show_hand = gui.add_checkbox("Hand", True)
    show_axes = gui.add_checkbox("TCP frames", True)
    contacts = gui.add_checkbox("Contacts", True)
    details = gui.add_markdown("")
    joints = gui.add_markdown("")

    @axes.on_click
    def _select(event: viser.SceneNodePointerEvent) -> None:
        if event.instance_index is not None:
            label = tuple(labels)[event.instance_index]
            if label in choice.options:
                choice.value = label

    previous_group = previous_state = previous_index = None
    while True:
        time.sleep(1 / 30)
        if group.value != previous_group:
            previous_group = group.value
            visible = [group.value in ("All", status) for status in statuses]
            axes.batched_scales = np.asarray(visible, dtype=np.float32)
            choice.options = tuple(k for k, i in labels.items() if visible[i])
        i = labels[choice.value]
        if previous_index != i:
            previous_index = i
            trial = trials[i]
            prefix = trial.get("trajectory_prefix")
            mode.options = ("Geometry", "Measured") if prefix else ("Geometry",)
            if prefix:
                trace = {
                    k: archive[prefix + k]
                    for k in (
                        "world_from_palm",
                        "world_from_object",
                        "measured_qpos_full",
                        "phase",
                    )
                }
                measured_order = [
                    trial["full_joint_names"].index(name) for name in names
                ]
                frame.max = len(trace["phase"])
            frame.value = 1
            mask = data["contact_mask"][i]
            points = data["contact_points"][i, mask]
            starts = points - 0.014 * data["contact_normals"][i, mask]
            tips = server.scene.add_point_cloud(
                "/object/tips",
                points,
                (22, 220, 176),
                point_size=0.006,
                point_shape="circle",
                precision="float32",
            )
            normals = server.scene.add_line_segments(
                "/object/normals",
                np.stack([starts, points], 1),
                (5, 131, 119),
                line_width=3.0,
            )
            result = trial.get("reason") or statuses[i]
            if statuses[i] == "Failed":
                result = f"Failed at {trial['failure_stage']}"
            if "top_down" in data:
                approach = "Top" if data["top_down"][i] else "Side"
                if data.get("explicit_directions", False):
                    approach = f"Direction {data['approach_id'][i]}"
                if "roll_rad" in data:
                    approach += f" · roll {np.rad2deg(data['roll_rad'][i]):.1f}° · pair {data['pair_id'][i]}"
                result += f" · {approach} · preshape {data['preshape_id'][i]}"
            details.content = (
                f"**{result}**  \n"
                f"{len(points)} geometric contacts · cost {data['costs'][i]:.3f}"
            )

        measured = mode.value == "Measured" and prefix is not None
        slider = frame if measured else close
        if playing.value:
            advance = max(1, round(1 / (30 * dt))) if measured else 2
            slider.value = (
                slider.min
                if slider.value >= slider.max
                else min(slider.max, slider.value + advance)
            )
            if slider.value == slider.max:
                playing.value = False
        state = (
            i,
            measured,
            slider.value,
            contacts.value,
            show_axes.value,
            show_hand.value,
        )
        if state == previous_state:
            continue
        previous_state = state
        if measured:
            j = frame.value - 1
            world_obj, world_palm = (
                trace["world_from_object"][j],
                trace["world_from_palm"][j],
            )
            q = trace["measured_qpos_full"][j, measured_order]
            phase = f"{trace['phase'][j].title()} · {(j+1)*dt:.2f} s"
        else:
            world_obj, world_palm = initial, initial @ data["object_from_palm"][i]
            start = data["pregrasp_qpos_full"][i]
            q = (start + (data["qpos_full"][i] - start) * close.value / 100)[order]
            phase = "Pregrasp → contact"
        with server.atomic():
            frame.visible = measured
            close.visible = contacts.visible = show_axes.visible = show_hand.visible = (
                not measured
            )
            palm.visible = measured or show_hand.value
            tips.visible = normals.visible = contacts.value and not measured
            axes.visible = show_axes.value and not measured
            obj.position, obj.wxyz = world_obj[:3, 3], _wxyz(world_obj)
            palm.position, palm.wxyz = world_palm[:3, 3], _wxyz(world_palm)
            hand.update_cfg(q)
            joints.content = f"**{phase}**\n\nJoint | Drive | rad\n---|---|---:\n" + "\n".join(
                f"{name.removeprefix('RIGHT_').removeprefix('HAND_')} | {'active' if name in active else 'follower'} | {angle:.3f}"
                for name, angle in zip(names, q, strict=True)
            )


def browse(directory: Path, port: int, urdf: Path | None = None) -> None:
    """Browse a saved run without constructing a generator or physics scene."""
    meta = json.loads((directory / "trials.json").read_text())
    if not meta["trials"]:
        print("No candidates to display.")
        return
    urdf = urdf or Path(meta["hand_urdf"])
    if hashlib.sha256(urdf.read_bytes()).hexdigest() != meta["hand_urdf_sha256"]:
        raise ValueError("Use --urdf to supply the same model as the saved run")
    with np.load(directory / "candidates.npz", allow_pickle=False) as archive:
        server = viser.ViserServer(
            host="127.0.0.1", port=port, label="Revo1 · Grasp explorer"
        )
        try:
            _show(
                server,
                urdf,
                archive,
                meta["trials"],
                meta.get("simulation", {}).get("dt_s", 0.01),
            )
        except KeyboardInterrupt:
            pass
        finally:
            server.stop()
