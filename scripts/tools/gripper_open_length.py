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

"""Inspect physical pad spacing and replay position-driven parallel jaw grasps."""

from __future__ import annotations

import argparse
from contextlib import closing, contextmanager, ExitStack
from dataclasses import dataclass
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from embodichain.lab.sim.affordance.grasp.config import DEFAULT_PRELOAD_RATIO
from embodichain.lab.sim.utility._gripper_setup import (
    _mounted_gripper,
    _prepared_gripper,
    _requires_mujoco,
    _resolve_hand,
)
from embodichain.lab.sim.utility.gripper_geometry import (
    GripperOpeningCalibration,
    calibrate_gripper_opening,
)

__all__: list[str] = []


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    hand = parser.add_mutually_exclusive_group(required=True)
    hand.add_argument(
        "--gripper",
        help="Catalog ID, e.g. SO101Follower, DHPGI14080 or RobotiqArg2F140",
    )
    hand.add_argument(
        "--hand-config",
        type=Path,
        help="Exported hand.json or a gripper description with gripper_urdf",
    )
    parser.add_argument("--variant")
    parser.add_argument(
        "--physics",
        choices=("default", "newton"),
        help="Defaults to Newton for AlohaMini and SO101Follower, PhysX otherwise",
    )
    parser.add_argument(
        "--open-length", type=float, help="Total contact width in metres"
    )
    parser.add_argument("--preload-ratio", type=float)
    parser.add_argument(
        "--measure",
        action="store_true",
        help="Check the interpolated command against live collision surfaces using FK",
    )
    parser.add_argument("--labels", type=Path)
    parser.add_argument(
        "--label-id", type=int, help="Zero-based label row within one file"
    )
    parser.add_argument("--object-mesh", type=Path)
    parser.add_argument(
        "--test-block",
        action="store_true",
        help="Run a PD trial on a 50 g cube of the specified width",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Also test fixed closure and zero preload",
    )
    viewer = parser.add_mutually_exclusive_group()
    viewer.add_argument("--viser", action="store_true")
    viewer.add_argument(
        "--window",
        action="store_true",
        help="Repeat the grasp in the native DexSim window until it is closed",
    )
    parser.add_argument("--viser-port", type=int, default=8080)
    parser.add_argument(
        "--json", type=Path, help="Write machine-readable measurements here"
    )
    args = parser.parse_args()
    if args.hand_config and (args.variant or args.physics):
        parser.error("The hand config already selects the variant and physics backend.")
    if args.label_id is not None:
        if args.test_block or args.open_length is not None:
            parser.error("A label supplies both the object and its contact width.")
    elif (
        args.labels
        or args.object_mesh
        or not args.open_length
        or not 0 < args.open_length < float("inf")
    ):
        parser.error(
            "Specify a positive --open-length, or --label-id with a label file and object mesh."
        )
    if args.compare and not (args.test_block or args.label_id is not None):
        parser.error("--compare needs --test-block or --label-id.")
    if args.window and not (args.test_block or args.label_id is not None):
        parser.error("--window needs --test-block or --label-id.")
    return args


@dataclass
class _Preview:
    cfg: object
    hand: object | None
    calibration: GripperOpeningCalibration


@contextmanager
def _scene(args):
    cfg = json.loads(args.hand_config.read_text()) if args.hand_config else {}
    options = {}
    hand = args.gripper
    if cfg:
        urdf = Path(cfg["gripper_urdf"])
        if args.label_id is None:
            hand, opts = _resolve_hand(cfg["gripper"], urdf)
            options.update(opts, gripper_urdf=urdf)
    else:
        options["variant"] = args.variant
    physics = cfg.get("physics", args.physics)
    if physics is None:
        physics = "newton" if hand is not None and _requires_mujoco(hand) else "default"
    i = args.label_id
    ratio = args.preload_ratio
    if ratio is None and i is None:
        ratio = (
            DEFAULT_PRELOAD_RATIO
            if cfg.get("closing_mode") == "fixed"
            else cfg.get("preload_ratio", DEFAULT_PRELOAD_RATIO)
        )
    if i is None and not args.test_block:
        with (
            _mounted_gripper(hand, physics=physics, **options) as mounted,
            ExitStack() as stack,
        ):
            physics_config = cfg.get("validation_physics_config")
            robot = None
            if args.viser or args.measure:
                robot = stack.enter_context(
                    _prepared_gripper(mounted, physics, physics_config)
                )
                cal = calibrate_gripper_opening(robot, mounted)
            else:
                cal = GripperOpeningCalibration._cached(
                    mounted, physics, None, physics_config=physics_config
                )
            yield _Preview(mounted, robot, cal), {}, args.open_length, ratio, physics
        return

    from embodichain.lab.sim.affordance.grasp.grasp_validation import GraspValidator
    from embodichain.lab.sim.cfg import RigidObjectCfg

    options.update(
        physics=physics,
        close_wait_steps=60,
        physics_config=cfg.get("validation_physics_config"),
    )
    if i is None:
        w = args.open_length
        obj = RigidObjectCfg.from_dict(
            dict(
                uid="block",
                shape=dict(shape_type="Cube", size=[w] * 3),
                init_pos=[0.0, 0.0, w / 2 + 0.001],
                attrs=dict(
                    mass_props=dict(mass=0.05),
                    material_props=dict(static_friction=0.99, dynamic_friction=0.97),
                ),
            )
        )
        labels = {}
    else:
        path = args.labels or cfg.get("labels")
        mesh = args.object_mesh or cfg.get("mesh")
        if not path or not mesh:
            raise ValueError(
                "Supply --labels and --object-mesh or use an exported --hand-config."
            )
        labels = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        if not 0 <= i < len(labels["grasp_pose"]):
            raise ValueError(f"Invalid label index {i}.")
        if labels.get("closing_mode") != "open_length":
            raise ValueError(
                "Regenerate the file with width-aware labels before replay."
            )
        w = float(labels["open_length"][i])
        if cfg:
            from embodichain.lab.sim.affordance.grasp.labeling import (
                _label_scene_inputs,
            )

            obj, hand, options = _label_scene_inputs(cfg, Path(mesh), urdf)
            if "physics" not in cfg and _requires_mujoco(hand):
                options["physics"] = "newton"
        else:
            obj = RigidObjectCfg.from_dict(
                dict(
                    uid="target",
                    init_pos=[0.0, 0.0, 0.25],
                    shape=dict(shape_type="Mesh", fpath=str(mesh)),
                )
            )
        options["settle_on_init"] = "object_pose" not in labels
        if ratio is None:
            ratio = labels["preload_ratio"]
    window = getattr(args, "window", False)
    if window:
        options["headless"] = False
    with closing(GraspValidator(obj, hand, **options)) as validator:
        try:
            yield validator, labels, w, ratio, options["physics"]
        except KeyboardInterrupt:
            # GraspValidator interrupts an active trial when the window closes.
            if not window or validator.sim.is_viewer_open:
                raise


def _target(v, width, ratio):
    cal = v.calibration
    widths = cal.gaps.new_tensor([width])
    q, gap, valid = cal.solve(widths, ratio)
    low, high = cal.gaps[[-1, 0]].tolist()
    if not valid.item():
        raise ValueError(
            f"Unreachable width {width} m for physical gap range [{low}, {high}] m."
        )
    residual = None
    if v.hand is not None:
        measured, _ = cal.measure(v.hand, q)
        residual = (measured.item() - gap.item()) * 1000
    types = {
        j.get("name"): j.get("type")
        for j in ET.parse(v.cfg.fpath).getroot().findall("joint")
    }
    contact = cal.solve(widths, 0.0)[0]
    delta = cal.contact_offsets(widths)[0].cpu().numpy()
    return dict(
        gripper=v.cfg.model_id,
        contact_qpos=dict(zip(cal.joint_names, contact[0].tolist(), strict=True)),
        contact_rotation_vector_rad=Rotation.from_matrix(delta[:3, :3])
        .as_rotvec()
        .tolist(),
        contact_offset=delta.tolist(),
        tcp_pose_right_offset=cal.tcp_offsets(widths)[0].tolist(),
        gap_range_m=[low, high],
        open_length_m=width,
        preload_ratio=ratio,
        preload_m=width - gap.item(),
        target_gap_m=gap.item(),
        saturated=bool((widths - ratio * cal.gaps[0] < cal.gaps[-1]).item()),
        residual_mm=residual,
        joint_units={
            n: "m" if types[n] == "prismatic" else "rad" for n in cal.joint_names
        },
        close_qpos=dict(zip(cal.joint_names, q[0].tolist(), strict=True)),
    )


def _placement(v, labels, i, report):
    if not labels:
        # Point the contact frame downwards even with a rotated tool TCP.
        return (
            np.diag([1.0, -1.0, -1.0, 1.0])
            @ (torch.linalg.inv(v.root_contact) @ v.root_tcp).cpu().numpy()
            @ np.asarray(report["tcp_pose_right_offset"])
        )[None]
    cal = v.calibration
    if labels["calibration_fingerprint"] != cal.fingerprint or list(
        labels["joint_names"]
    ) != list(cal.joint_names):
        raise ValueError(
            "Label calibration mismatch. Check the hand, backend and label revision."
        )
    if "root_from_tcp" in labels:
        recorded = torch.as_tensor(labels["root_from_tcp"]).to(v.root_tcp)
        if recorded.shape != v.root_tcp.shape or not torch.allclose(
            recorded, v.root_tcp, atol=1e-6, rtol=0
        ):
            raise ValueError(
                "Label root_from_tcp differs from the current TCP. "
                "Replay with the hand configuration used for labeling."
            )
    saved, _, _ = cal.solve(
        cal.gaps.new_tensor([report["open_length_m"]]), labels["preload_ratio"]
    )
    if not torch.allclose(saved[0].cpu(), labels["close_qpos"][i], atol=1e-6, rtol=0):
        raise ValueError("Cached command disagrees with the calibrated label.")
    if "object_pose" in labels:
        v.restore_placement(labels["object_pose"][labels["object_pose_index"][i]])
    pose = labels["grasp_pose"][i : i + 1].numpy()
    report.update(
        label_id=i,
        object_from_tcp=pose[0].tolist(),
        placement=(
            "recorded" if "object_pose" in labels else "newly settled (compact cache)"
        ),
        label_preload_ratio=labels["preload_ratio"],
        label_target_gap_m=float(labels["target_gap"][i]),
        label_close_qpos=labels["close_qpos"][i].tolist(),
    )
    return pose


@dataclass
class _Frame:
    time: float
    links: np.ndarray
    obj: np.ndarray
    qpos: np.ndarray
    command: np.ndarray
    gap: float
    endpoints: np.ndarray
    contacts: list[bool]


def _record(v, elapsed, links):
    hand = v.hand
    ids = [hand.joint_names.index(n) for n in v.calibration.joint_names]
    gap, points = v.calibration.measure(hand)
    return _Frame(
        elapsed,
        torch.stack([hand.get_link_pose(n, to_matrix=True)[0] for n in links])
        .cpu()
        .numpy(),
        v.obj.get_local_pose(to_matrix=True)[0].cpu().numpy().copy(),
        hand.get_qpos()[0, ids].cpu().numpy(),
        hand.get_qpos(target=True)[0, ids].cpu().numpy(),
        gap.item(),
        points[0].cpu().numpy(),
        v._contacts()[0][0].tolist(),
    )


def _trial(v, pose, width, ratio, frames=None, links=()):
    from embodichain.lab.sim.affordance.grasp.grasp_validation import (
        DT,
        _APPROACH_STEPS,
        _CLOSE_STEPS,
    )

    elapsed = 0.0
    pre_lift = (_APPROACH_STEPS + _CLOSE_STEPS + v.close_wait_steps) * DT
    speeds, travel = [], []
    origin = v.initial.reshape(-1, 4, 4)[0, :2, 3]

    def observe(dt):
        nonlocal elapsed
        elapsed += dt
        if _APPROACH_STEPS * DT < elapsed <= pre_lift + 1e-6:
            speeds.append(v.obj.body_data.lin_vel[0].norm())
            travel.append(
                (v.obj.get_local_pose(to_matrix=True)[0, :2, 3] - origin).norm()
            )
        if frames is not None and (
            not frames or elapsed - frames[-1].time >= 0.04 - 1e-6
        ):
            frames.append(_record(v, elapsed, links))

    # Both the test block and stored labels already include the TCP correction.
    kwargs = {} if ratio is None else dict(open_length=[width], preload_ratio=ratio)
    result = v.validate(
        pose, poses_are_corrected=True, after_substep=observe, **kwargs
    )[0]
    result.update(
        peak_closing_speed_m_s=torch.stack(speeds).max().item(),
        peak_lateral_travel_mm=torch.stack(travel).max().item() * 1000,
        final_gap_mm=v.calibration.measure(v.hand)[0].item() * 1000,
    )
    if frames is not None:
        start = v.hand.get_qpos(target=True).clone()
        opened = v.opened[None].clone()
        opened[:, v.axes] = start[:, v.axes]
        for step in range(1, _CLOSE_STEPS + 1):
            v.hand.set_qpos(torch.lerp(start, opened, step / _CLOSE_STEPS))
            v.sim.update(step=1, after_substep=observe)
    return result


def _mass_properties(v) -> dict:
    """Read the prepared block and hand in their respective local frames."""
    # A replacement hand can omit accessories such as the wrist camera.
    links = [link for link in v.cfg.collision_links if link in v.hand.link_names]
    masses = v.hand.get_mass(links)[0].tolist()
    centers = v.hand.get_com_pose(links)[0, :, :3].tolist()
    moments = v.hand.get_inertia(links)[0].tolist()
    return {
        "block": {
            "mass_kg": v.obj.get_mass()[0].item(),
            "com_local_m": v.obj.body_data.com_pose[0, :3].tolist(),
            "principal_inertia_kg_m2": v.obj.get_inertia()[0].tolist(),
        },
        "links": {
            name: {
                "mass_kg": mass,
                "com_local_m": center,
                "principal_inertia_kg_m2": inertia,
            }
            for name, mass, center, inertia in zip(
                links, masses, centers, moments, strict=True
            )
        },
    }


def _main():
    args = _arguments()
    with _scene(args) as (v, labels, width, ratio, physics):
        report = _target(v, width, ratio)
        report["physics"] = physics
        if (
            physics == "newton"
            and (args.test_block or labels)
            and _requires_mujoco(v.cfg)
        ):
            features = v.sim.spawn_result.get_solver_diagnostics()["features"]
            report["solver_type"] = v.sim.physics.solver_type
            report["solver_backend"] = features["backend"]
            report["vbd_body_count"] = features["vbd_body_count"]
            if args.test_block:
                report["mass_properties"] = _mass_properties(v)
        pose = (
            _placement(v, labels, args.label_id, report)
            if args.test_block or labels
            else None
        )
        links = []
        if args.viser:
            links = list(
                dict.fromkeys(
                    [
                        v.cfg.root_link,
                        *v.cfg.pad_links,
                        *(n for n in v.hand.link_names if not n.startswith("stage_")),
                    ]
                )
            )
        frames = [] if args.viser else None
        if args.compare:
            report["fixed"] = _trial(v, pose, width, None)
            report["zero_preload"] = _trial(v, pose, width, 0.0)
        if args.test_block or labels:
            report["trial"] = _trial(v, pose, width, ratio, frames, links)
        output = json.dumps(
            report, indent=2, default=lambda x: x.item(), allow_nan=False
        )
        print(output, flush=True)
        if args.json:
            args.json.write_text(output + "\n")
        if args.viser:
            _view(v, report, frames, links, pose, args.viser_port)
        if args.window:
            # Keep the first trial's report and camera while repeating live physics.
            while v.sim.is_viewer_open:
                _trial(v, pose, width, ratio)


def _set_pose(node, mat):
    node.position = mat[:3, 3]
    node.wxyz = Rotation.from_matrix(mat[:3, :3]).as_quat(scalar_first=True)


def _view(v, report, frames, links, pose, port):
    import viser
    from queue import SimpleQueue

    server = viser.ViserServer(host="127.0.0.1", port=port, label="Jaw opening")
    try:
        _show(server, v, report, frames, links, pose, SimpleQueue())
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()


def _show(server, v, report, frames, links, pose, actions):
    scene, gui = server.scene, server.gui
    gui.configure_theme(
        control_width="large", show_share_button=False, brand_color=(14, 120, 127)
    )
    cal, hand = v.calibration, v.hand
    mount = np.asarray(v.cfg.root_from_contact_frame)
    center = frames[0].obj[:3, 3] if frames else np.zeros(3)
    # Face the opening even when the cached object's resting orientation
    # would otherwise put the two pads behind one another.
    yaw = 0.0
    if frames:
        axis = (frames[0].links[0] @ mount)[:3, 0]
        yaw = np.arctan2(axis[1], axis[0])
    heading = Rotation.from_euler("z", yaw).as_matrix()
    server.initial_camera.position = center + heading @ [0.11, -0.39, 0.20]
    server.initial_camera.look_at = center + [0.0, 0.0, 0.07]
    scene.add_grid(
        "/table",
        width=0.6,
        height=0.6,
        cell_size=0.025,
        section_size=0.1,
        position=(0.0, 0.0, 0.0 if frames else -0.08),
    )
    contact = scene.add_frame("/contact", axes_length=0.02, axes_radius=0.0006)
    nominal = (
        scene.add_frame("/nominal", axes_length=0.012, axes_radius=0.00035)
        if cal.is_hinged
        else None
    )

    def mesh(name, data, color, opacity):
        verts, faces = data
        return scene.add_mesh_simple(
            name,
            verts.detach().cpu().numpy().reshape(-1, 3),
            faces.detach().cpu().numpy().reshape(-1, 3),
            color=color,
            opacity=opacity,
            side="double",
        )

    visuals = {
        i: mesh(f"/hand/{n}", data, (144, 161, 177), 0.62)
        for i, n in enumerate(links)
        if (data := hand.get_link_vert_face(n))[0].numel()
    }
    pads = {}
    for name, color, opacity in (
        ("open", (112, 158, 230), 0.15),
        ("width", (115, 219, 173), 0.3),
        ("target", (255, 163, 58), 0.5),
        ("measured", (0, 198, 228), 0.75),
    ):
        pads[name] = [
            mesh(f"/contact/{name}/{i}", data, color, opacity)
            for i, data in enumerate(cal.pad_meshes)
        ]
    line = scene.add_line_segments(
        "/contact/gap",
        np.zeros((1, 2, 3), dtype=np.float32),
        (236, 56, 93),
        line_width=4,
    )
    dots = [
        scene.add_icosphere(f"/contact/hit{i}", radius=0.0018, color=(236, 56, 93))
        for i in range(2)
    ]
    width, ratio = report["open_length_m"], report["preload_ratio"]
    low, high = report["gap_range_m"]
    gui.add_markdown(
        f"### {report['gripper']} · {report['physics']}\n"
        f"**{low*1000:.2f} – {high*1000:.2f} mm** physical gap\n\n"
        "Blue · open &nbsp; Green · contact &nbsp; Orange · target &nbsp; Cyan · measured"
    )
    if "label_id" in report:
        gui.add_markdown(
            f"Label **{report['label_id']}** · {report['placement']}  \n"
            f"Original target {report['label_target_gap_m']*1000:.3f} mm"
        )
    measured = gui.add_checkbox(
        "PD recording", initial_value=bool(frames), visible=bool(frames)
    )
    if frames:
        obj = mesh("/object", v.obj.get_semantic_mesh([0]), (226, 204, 164), 0.88)
        timeline = gui.add_slider("Frame", 0, len(frames) - 1, 1, 0)
        for action in ("Play / pause", "Step", "Reset"):
            gui.add_button(action).on_click(lambda _, a=action: actions.put(a))
        info = gui.add_markdown(
            f"Recorded at {width*1000:.3f} mm and {ratio:.1%} preload. "
            "Uncheck PD recording to preview a new target."
        )
    distance = gui.add_slider(
        "Width (mm)",
        max(0.001, low * 1000),
        high * 1000,
        0.001,
        min(width, high) * 1000,
    )
    preload = gui.add_slider("Preload (%)", 0.0, 100.0, 0.1, ratio * 100)
    if frames:
        rerun = gui.add_button(f"Test preload at {width*1000:.3f} mm", visible=False)
        rerun.on_click(lambda _: actions.put("trial"))
    show_hand = gui.add_checkbox("Visual meshes", initial_value=True)
    ghosts = gui.add_checkbox("Open and contact pads", initial_value=True)
    show_pads = gui.add_checkbox("Collision pads", initial_value=True)
    status = gui.add_markdown("")
    playing = False
    previous = None
    while True:
        while not actions.empty():
            action = actions.get()
            if action == "trial":
                # Only this thread touches physics. Keep the actual target
                # geometry and pose fixed when testing a different preload.
                rerun.disabled = True
                distance.value = min(width, high) * 1000
                ratio = preload.value / 100
                status.content = "**Running a fresh PD trial…**"
                frames = []
                report["trial"] = _trial(v, pose, width, ratio, frames, links)
                info.content = (
                    f"New trial at {width*1000:.3f} mm and {ratio:.1%} preload."
                )
                preload.value = ratio * 100
                timeline.value = 0
                previous = None
                rerun.disabled = False
            measured.value = True
            playing = action == "Play / pause" and not playing
            if action == "Reset" or playing and timeline.value == len(frames) - 1:
                timeline.value = 0
            elif action == "Step":
                timeline.value = min(len(frames) - 1, timeline.value + 1)
        playback = measured.value
        distance.disabled = preload.disabled = playback
        if frames:
            timeline.disabled = not playback
            rerun.visible = not playback
            obj.visible = playback
        if not playback:
            playing = False
        elif playing:
            timeline.value = min(len(frames) - 1, timeline.value + 1)
            playing = timeline.value < len(frames) - 1
        key = (
            timeline.value if playback else None,
            distance.value,
            preload.value,
            show_hand.value,
            ghosts.value,
            show_pads.value,
        )
        if key != previous:
            previous = key
            w, r = (
                (width, ratio)
                if playback
                else (distance.value / 1000, preload.value / 100)
            )
            widths = cal.gaps.new_tensor([w])
            q, gap, valid = cal.solve(widths, r)
            if not valid.item():
                status.content = "Choose a width above the mechanical minimum."
                continue
            equal = cal.solve(widths, 0.0)[0]
            states = (
                cal.pad_poses(hand, torch.cat([cal.qpos[:1], equal, q])).cpu().numpy()
            )
            text = f"**Target {gap.item()*1000:.3f} mm**"
            if playback:
                frame = frames[timeline.value]
                transforms = frame.links
                origin = transforms[0] @ mount
                _set_pose(obj, frame.obj)
                measured_pads = np.linalg.inv(origin) @ np.stack(
                    [transforms[links.index(name)] for name in v.cfg.pad_links]
                )
                points = frame.endpoints
                command = frame.command
                result = report["trial"]
                delta = np.linalg.norm(frame.obj[:3, 3] - frames[0].obj[:3, 3]) * 1000
                contacts = " / ".join("yes" if hit else "no" for hit in frame.contacts)
                text += (
                    f" · measured **{frame.gap*1000:.3f} mm**  \n"
                    f"{frame.time:.2f} s · pad contacts {contacts}  \n"
                    f"Object travel {delta:.2f} mm  \n"
                )
                outcome = (
                    "passed"
                    if result.get("success")
                    else result.get("failure_stage", "missing")
                )
                text += f"Trial {outcome}"
                if hold := result.get("hold"):
                    text += f" · hold slip {hold['slip_mm']:.4f} mm"
            else:
                full = cal._fk_states(hand, q)
                fk = (
                    hand.compute_fk(
                        full, link_names=links, qpos_joint_names=hand.joint_names
                    )[0]
                    .cpu()
                    .numpy()
                )
                origin = np.diag([1.0, -1.0, -1.0, 1.0])
                origin[:3, :3] = heading @ origin[:3, :3]
                delta = cal.contact_offsets(widths)[0].cpu().numpy()
                if nominal is not None:
                    _set_pose(nominal, origin)
                origin = origin @ delta
                transforms = origin @ np.linalg.inv(fk[0] @ mount) @ fk
                measured_pads = states[-1]
                points = cal.measure(hand, q)[1][0].cpu().numpy()
                command = q[0].tolist()
                text += " · unloaded preview"
                if cal.is_hinged:
                    rot = Rotation.from_matrix(delta[:3, :3]).as_rotvec()
                    text += (
                        f"  \nContact qpos {equal[0, 0].item():.5f} rad"
                        f"  \nContact rotation (rad) {rot.round(5)}"
                        f"  \nTranslation (mm) {(delta[:3, 3] * 1000).round(2)}"
                    )
            with server.atomic():
                if nominal is not None:
                    nominal.visible = not playback
                _set_pose(contact, origin)
                for i, node in visuals.items():
                    node.visible = show_hand.value
                    _set_pose(node, transforms[i])
                for name, poses in zip(pads, (*states, measured_pads), strict=True):
                    for node, mat in zip(pads[name], poses, strict=True):
                        node.visible = show_pads.value and (
                            name == "target"
                            or (playback if name == "measured" else ghosts.value)
                        )
                        _set_pose(node, mat)
                line.visible = bool(np.isfinite(points).all())
                if line.visible:
                    line.points = points[None]
                for node, point in zip(dots, points, strict=True):
                    node.visible = line.visible
                    if line.visible:
                        node.position = point
                text += "\n\nJoint | Command | Measured\n---|---:|---:\n"
                for i, n in enumerate(cal.joint_names):
                    actual = f"{frame.qpos[i]:.5f}" if playback else "—"
                    text += f"{n} ({report['joint_units'][n]}) | {command[i]:.5f} | {actual}\n"
                status.content = text
        time.sleep(0.04)


if __name__ == "__main__":
    _main()
