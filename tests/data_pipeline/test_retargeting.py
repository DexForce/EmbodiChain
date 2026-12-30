# Copyright (c) 2026 The EmbodiChain Project Developers
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Regression coverage for semantic motion import, publication and fitting."""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import TYPE_CHECKING
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import torch
import yaml

from embodichain.data_pipeline.datasets.motion import (
    MotionLibrary,
    MotionCorpus,
    build_corpus,
)
from embodichain.data_pipeline.retargeting import load_bvh, retarget
from embodichain.compute.motion import RetargetRig, FRAMES, Feet, FittedClip
from embodichain.extensions.robots.motion import (
    load_retarget_rig,
    load_motion_profile,
)

if TYPE_CHECKING:
    import mujoco as mj

ROBOTS = ("unitree/g1", "dexforce/h1", "roboparty/rp1")


def _human(root: Path) -> tuple[Path, Path]:
    names = [*FRAMES, "left_toe", "right_toe"]
    mapping = root / "map.yaml"
    mapping.write_text(
        yaml.safe_dump(
            dict(
                frames={n: n for n in names}, axes=["X", "Y", "Z"], meters_per_unit=0.01
            )
        )
    )
    nodes = [
        "HIERARCHY",
        "ROOT pelvis { OFFSET 0 0 100 CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation",
    ]
    offsets = dict(
        hip=(0, 10, 0),
        knee=(0, 10, -40),
        ankle=(0, 10, -80),
        toe=(12, 10, -80),
        shoulder=(0, 18, 35),
        elbow=(0, 18, 10),
        wrist=(20, 18, 10),
        chest=(0, 0, 24),
    )
    for n in names[1:]:
        x, y, z = offsets[n.split("_")[-1]]
        y = -y if n.startswith("right") else y
        nodes.append(
            f"JOINT {n} {{ OFFSET {x} {y} {z} CHANNELS 3 Yrotation Xrotation Zrotation End Site {{ OFFSET 0 0 0 }} }}"
        )
    nodes += ["}", "MOTION", "Frames: 2", "Frame Time: 0.04"]
    nodes += [
        f"{x} 0 100 {yaw} 0 0" + " 0 0 0" * (len(names) - 1)
        for x, yaw in [(0, 0), (20, 90)]
    ]
    bvh = root / "take.bvh"
    bvh.write_text("\n".join(nodes))
    return bvh, mapping


def test_bvh_uses_declared_intrinsic_channels_and_interpolates_before_fk(
    tmp_path: Path,
) -> None:
    """The halfway pose of a 90 degree turn lies on a circle, not a chord."""
    bvh, mapping = _human(tmp_path)
    motion = load_bvh(bvh, mapping, torch.device("cpu"))
    np.testing.assert_allclose(
        motion.positions[:, 0], [[0, 0, 0.8], [0.1, 0, 0.8], [0.2, 0, 0.8]], atol=1e-6
    )
    arm = FRAMES.index("left_shoulder")
    a = 0.18 / np.sqrt(2)
    np.testing.assert_allclose(motion.positions[1, arm], [0.1 - a, a, 1.15], atol=1e-6)
    np.testing.assert_allclose(motion.rotations[-1, 0, :, 0], [0, 1, 0], atol=1e-6)
    lines = bvh.read_text().splitlines()
    for i in (-2, -1):
        fields = lines[i].split()
        fields[2] = "300"
        lines[i] = " ".join(fields)
    bvh.write_text("\n".join(lines))
    shifted = load_bvh(bvh, mapping, torch.device("cpu"))
    torch.testing.assert_close(shifted.positions, motion.positions)
    torch.testing.assert_close(shifted.reference, motion.reference)
    torch.testing.assert_close(shifted.feet.points(), motion.feet.points())
    torch.testing.assert_close(shifted.feet.height, motion.feet.height)
    bvh.write_text(bvh.read_text().replace("Frames: 2", "Frames: 3"))
    with pytest.raises(ValueError, match="frame count"):
        load_bvh(bvh, mapping, torch.device("cpu"))


@pytest.mark.parametrize("dt,frames", [(0.03, 16), (0.0299, 15)])
def test_bvh_ends_on_the_last_50_hz_grid_point(
    tmp_path: Path, dt: float, frames: int
) -> None:
    """A 1 m/s translation ends at 0.30 s or just short of that grid point."""
    bvh, mapping = _human(tmp_path)
    lines = bvh.read_text().splitlines()
    row = lines[-2].split()
    lines[-4:] = ["Frames: 11", f"Frame Time: {dt}"]
    for i in range(11):
        row[0] = str(i * dt * 100)
        lines.append(" ".join(row))
    bvh.write_text("\n".join(lines))
    motion = load_bvh(bvh, mapping, torch.device("cpu"))
    np.testing.assert_allclose(motion.positions[:, 0, 0], np.arange(frames) / 50)


@pytest.mark.parametrize("drop", [0, 2])
def test_bvh_foot_orientation_is_continuous_through_a_quarter_turn(
    tmp_path: Path, drop: int
) -> None:
    bvh, mapping = _human(tmp_path)
    template = bvh.read_text().splitlines()[:-2]
    # Rotate the toe offset around a stationary ankle, independently of the pelvis.
    toe = next(line for line in template if line.startswith("JOINT left_toe "))
    template.remove(toe)
    i = next(
        i for i, line in enumerate(template) if line.startswith("JOINT left_ankle ")
    )
    template[i] = (
        template[i].split("End Site")[0]
        + toe.replace("12 10 -80", f"12 0 {-drop}")
        + " }"
    )
    yaw = np.arange(60, 121)
    template[-2:] = [f"Frames: {len(yaw)}", "Frame Time: 0.02"]
    ankle = FRAMES.index("left_ankle")
    values = np.zeros((len(yaw), 6 + 3 * (len(FRAMES) + 1)))
    values[:, 2] = 100
    values[:, 6 + (ankle - 1) * 3 + 2] = yaw
    bvh.write_text("\n".join(template + [" ".join(map(str, row)) for row in values]))
    rotations = load_bvh(bvh, mapping, torch.device("cpu")).rotations[:, ankle]
    # Yaw rotates the entire foot at fixed pitch, without inducing roll.
    c, s = np.cos(np.deg2rad(yaw)), np.sin(np.deg2rad(yaw))
    length = np.hypot(12, drop)
    forward = np.column_stack((12 * c, 12 * s, np.full(len(yaw), -drop))) / length
    normal = np.column_stack((drop * c, drop * s, np.full(len(yaw), 12))) / length
    np.testing.assert_allclose(rotations[:, :, 0], forward, atol=1e-6)
    np.testing.assert_allclose(rotations[:, :, 2], normal, atol=1e-6)


def test_selected_corpus_is_atomic_bound_to_inputs_and_resumable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed clip must not publish a partial corpus or change candidate groups."""
    from embodichain.data_pipeline.retargeting import _pipeline

    asset = tmp_path / "r.urdf"
    mesh = tmp_path / "body.obj"
    xml = '<robot><link><collision><geometry><mesh filename="body.obj"/></geometry></collision></link></robot>'
    asset.write_text(xml)
    mesh.write_bytes(b"original")
    rig = RetargetRig(
        asset=asset,
        joints=("hinge",),
        rest=(0.0,),
        root="pelvis",
        frames=dict(zip(FRAMES, FRAMES)),
        speed_limit=1.0,
    )
    rig.check()
    with pytest.raises(ValueError, match="hip roll"):
        rig.replace(foot_gap=0.02, max_abduction=0.2).check()
    with pytest.raises(ValueError, match="rotation weights"):
        rig.replace(ik_weights={"chest": (1.0, -1.0)}).check()
    with pytest.raises(ValueError, match="foot constraints"):
        rig.replace(leg_adjustment=-0.01).check()
    with pytest.raises(ValueError, match="speed limit"):
        rig.replace(rates=(3.0,), speed_limit=float("nan")).check()
    calls = []
    inspections = []

    class Convert:
        def clip(self, x, *, source_quality):
            calls.append(float(x[0, 0]))
            if len(calls) == 2:
                raise ValueError("collision")
            if source_quality is None:
                inspections.append(float(x[0, 0]))
                source_quality = {"source_peak_floor_m": float(x[0, 0])}
            p = x.copy()
            p[:, 2] += 0.1
            return FittedClip(
                p,
                np.zeros((len(x), 7), np.float32),
                source_quality,
                np.full((len(x), 2), x[0, 0], dtype=np.float32),
            )

    monkeypatch.setattr(_pipeline, "create_solver", lambda *_: Convert())
    config = {}
    for i, split in enumerate(["train", "heldout"]):
        x = np.zeros((3, 8), np.float32)
        x[:, 0] = i
        x[:, 6] = 1.0
        path = tmp_path / f"{split}.npz"
        MotionLibrary(x, np.zeros((3, 7)), [3], [split], rig.joints, 50).save_npz(path)
        config[split] = {"moves": {"path": path.name}}
    root, out = tmp_path / "selected", tmp_path / "export"
    build_corpus(config, tmp_path, root, rig.joints)
    kwargs = dict(
        source_profile=rig, target_profile=rig, cache=tmp_path / "cache", device="cpu"
    )
    with pytest.raises(ValueError, match="moves/heldout"):
        retarget(root, out, **kwargs)
    assert not out.exists()

    # The train hit defers solver creation until heldout. An edit between
    # splits must not publish new geometry or calibration under the old key.
    with monkeypatch.context() as patch:

        def change_inputs(message):
            if "moves/train" in message:
                patch.setitem(rig.frames, "chest", "changed")
                asset.write_text("<robot/>")
                mesh.write_bytes(b"changed")

        def create(source, target, *_):
            for snapshot in (source, target):
                assert snapshot.frames["chest"] == "chest"
                name = ET.parse(snapshot.asset).find(".//mesh").attrib["filename"]
                assert (snapshot.asset.parent / name).read_bytes() == b"original"
            return Convert()

        patch.setattr(_pipeline, "create_solver", create)
        retarget(root, out, progress=change_inputs, **kwargs)
    asset.write_text(xml)
    mesh.write_bytes(b"original")
    assert calls == [0, 1, 1]
    assert inspections == [0, 1]
    # A complete hit must not initialize a solver, even with spawned workers.
    with monkeypatch.context() as patch:
        patch.setattr(
            _pipeline, "create_solver", lambda *_: pytest.fail("solver on cache hit")
        )
        repeat = retarget(root, tmp_path / "repeat", workers=2, **kwargs)
        assert (
            json.loads((repeat / "train/quality.json").read_text())["cache"][
                "clip_hits"
            ]
            == 1
        )
    with pytest.raises(ValueError, match="workers"):
        retarget(root, tmp_path / "invalid", workers=0, **kwargs)
    changed = dict(kwargs, target_profile=rig.replace(leg_adjustment=0.01))
    other = retarget(root, tmp_path / "other", **changed)
    assert inspections == [0, 1]
    assert calls[-2:] == [0, 1]
    for i, label in enumerate(("train", "heldout")):
        info = json.loads((other / label / "quality.json").read_text())
        assert info["cache"] == dict(clip_hits=0, source_hits=1, solves=1)
        assert info["clips"]["moves/" + label]["source_peak_floor_m"] == i
    retarget(
        root,
        tmp_path / "geometry",
        **dict(kwargs, source_profile=rig.replace(capsule_length="total")),
    )
    assert inspections == [0, 1, 0, 1]
    manifest = json.loads((out / "manifest.json").read_text())
    corpus = MotionCorpus(out)
    for split, bank in (("train", corpus.train), ("heldout", corpus.heldout)):
        item = manifest[split]
        lib = MotionLibrary.from_npz(bank.path, rig.joints, quaternion_order="xyzw")
        bank.verify(lib.content_digest, lib.names)
        with np.load(out / split / "corrections.npz") as trace:
            assert str(trace["content_digest"]) == lib.content_digest
            np.testing.assert_array_equal(
                trace["floor_lift_m"], np.full(3, split == "heldout")
            )
        assert item["source_digest"] != item["content_digest"]
        assert item["clips"][0]["group"] == split
        assert lib.names == ("moves/" + split,)
    with pytest.raises(FileExistsError):
        retarget(root, out, **kwargs)
    # A structurally valid cache entry can still contain an invalid rotation.
    for cached in kwargs["cache"].glob("*.npz"):
        with np.load(cached) as data:
            packet = dict(data)
        packet["qpos"][:, 3:7] = 0
        np.savez(cached, **packet)
    with pytest.raises(ValueError, match="quaternions"):
        retarget(root, tmp_path / "invalid_rotation", **kwargs)
    assert not (tmp_path / "invalid_rotation").exists()
    manifest["sources"]["../extra"] = {}
    (out / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Inconsistent"):
        retarget(out, tmp_path / "bad", **kwargs)
    del manifest["sources"]["../extra"]
    manifest["train"]["content_digest"] = "invalid"
    (out / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="does not match"):
        retarget(out, tmp_path / "bad", **kwargs)


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("src,dst", list(itertools.permutations(ROBOTS, 2)))
def test_bidirectional_ik_keeps_separate_stances_and_physical_axes(
    tmp_path: Path, src: str, dst: str
) -> None:
    """Two identical stances at a large offset exercise a partial IK batch."""
    from embodichain.data.constants import EMBODICHAIN_DEFAULT_DATA_ROOT

    for key in (src, dst):
        asset = Path(load_motion_profile(key).replay_asset)
        root = Path(EMBODICHAIN_DEFAULT_DATA_ROOT)
        extracted = root / "extract" / asset.parts[0]
        if not (root / asset).is_file() and not any(extracted.rglob(asset.name)):
            pytest.skip(f"Requires prepared motion URDF {asset}")
    a, b = load_retarget_rig(src), load_retarget_rig(dst)
    root = tmp_path / "source"
    root.mkdir()
    q = np.zeros((10, 7 + len(a.joints)), np.float32)
    # Exercise the first strided quaternion batch and the repeated stance
    # with a non-identity rotation as well as a nonzero root displacement.
    q[:, 5:7] = [np.sin(0.31), np.cos(0.31)]
    q[:, 2] = 1.2
    q[5:, 0] = 5
    name = a.seeds["left_elbow"]
    q[:, 7 + a.joints.index(name.lstrip("-"))] = -0.4 if name.startswith("-") else 0.4
    MotionLibrary(
        q, np.zeros((10, q.shape[1] - 1)), [5, 5], ["a", "b"], a.joints, 50
    ).save_npz(root / "motion.npz")
    out = retarget(
        root, tmp_path / "out", source_profile=a, target_profile=b, batch_frames=4
    )
    with np.load(out / "motion.npz") as archive:
        pos = archive["qpos"]
        assert tuple(archive["joint_names"]) == b.joints
        np.testing.assert_allclose(pos[5:, 1:], pos[:5, 1:], atol=1e-6)
        assert pos[5, 0] - pos[0, 0] > 4
        np.testing.assert_allclose(archive["qvel"], 0, atol=0.002)
        name = b.seeds["left_elbow"]
        angle = pos[:, 7 + b.joints.index(name.lstrip("-"))]
        assert np.all(angle * (-1 if name.startswith("-") else 1) > 0.15)

    if (src, dst) == ROBOTS[:2]:
        parallel = retarget(
            root,
            tmp_path / "parallel",
            source_profile=a,
            target_profile=b,
            batch_frames=4,
            workers=2,
        )
        with np.load(parallel / "motion.npz") as repeated:
            assert repeated["names"].tolist() == ["a", "b"]
            np.testing.assert_array_equal(repeated["qpos"], pos)


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.usefixtures("h1_motion_asset")
def test_bvh_to_tracking_archive(tmp_path: Path) -> None:
    """Check the complete human path including a partial last IK block."""
    bvh, mapping = _human(tmp_path)
    rig = load_retarget_rig("dexforce/h1")
    dest = retarget(
        bvh,
        tmp_path / "human",
        source_profile=mapping,
        target_profile=rig,
        batch_frames=2,
    )
    lib = MotionLibrary.from_npz(
        dest / "motion.npz", rig.joints, quaternion_order="xyzw"
    )
    assert lib.names == ("take",)
    assert lib.num_frames == 3
    assert lib.fps == 50
    report = json.loads((dest / "quality.json").read_text())
    assert report["content_digest"] == lib.content_digest
    assert report["clips"]["take"]["self_penetration_m"] <= 0.0001


def test_stance_follows_a_rolling_contact_and_releases_a_swing() -> None:
    """A toe pivot can have a moving ankle without sliding on the floor."""
    from embodichain.lab.sim.motion.solvers.retargeting._support import stabilize

    n = 24
    angle = torch.linspace(0.0, 0.6, n)
    c, s = angle.cos(), angle.sin()
    rot = torch.eye(3).expand(n, 2, 3, 3).clone()
    rot[:, :, 0, 0] = rot[:, :, 2, 2] = c[:, None]
    rot[:, :, 0, 2] = s[:, None]
    rot[:, :, 2, 0] = -s[:, None]
    toe = torch.tensor([0.1, 0.0, -0.04]).expand(n, 2, 3)
    origin = -(rot @ toe.unsqueeze(-1)).squeeze(-1)
    foot = Feet(origin, rot, toe, torch.zeros(n, 2))
    travel = torch.zeros(n, 2)
    travel[9:15, 0] = 0.012
    zero = torch.zeros_like(travel)
    shift, info = stabilize(foot, foot, travel, zero, 0.008)
    np.testing.assert_array_equal(shift[0], 0)
    assert 0 < info["peak_support_shift_m"] <= 0.008
    assert np.abs(np.diff(travel.numpy()[:, 0] + shift[:, 0])).max() < 0.012
    static, _ = stabilize(foot, foot, zero, zero, 0.008)
    np.testing.assert_allclose(static, 0, atol=1e-6)
    high = foot._replace(height=torch.full_like(foot.height, 0.1))
    for src, dst in [(foot, high), (high, foot)]:
        free, stats = stabilize(src, dst, travel, zero, 0.008)
        assert stats["support_weight"] == 0
        np.testing.assert_array_equal(free, 0)


def test_support_goals_separate_sliding_feet_and_release_flight() -> None:
    """A common root correction cannot resolve two opposite slips."""
    from embodichain.lab.sim.motion.solvers.retargeting._support import (
        contact_offsets,
        leg_offsets,
    )

    n = 32
    zero = torch.zeros(n, 2, 3)
    foot = Feet(zero, torch.eye(3).expand(n, 2, 3, 3), zero, torch.zeros(n, 2))
    sliding = zero.clone()
    sliding[:, 0, 0] = torch.linspace(-0.02, 0.02, n)
    sliding[:, 1, 0] = -sliding[:, 0, 0]
    high = foot._replace(
        position=sliding, height=torch.tensor([[0.0, 0.03]]).expand(n, 2)
    )
    args = (torch.zeros(n, 2), torch.zeros(n, 2), torch.ones(n), torch.ones(n, 1), 0.01)
    offset = leg_offsets(foot, high, *args)
    assert offset[-1, 0, 0] < 0 < offset[-1, 1, 0]
    torch.testing.assert_close(offset[:, 0, 0], -offset[:, 1, 0])
    torch.testing.assert_close(offset[:, 0, 2], torch.full((n,), 0.01))
    assert (offset[:, 1, 2] < 0).all()
    flying = foot._replace(height=torch.ones(n, 2))
    torch.testing.assert_close(leg_offsets(flying, high, *args), zero)

    # Small source pad offsets must not turn a stance into a swing.
    low = foot._replace(height=torch.full_like(foot.height, 0.014))
    residual, support = contact_offsets(low, high, *args[:2])
    torch.testing.assert_close(support, torch.ones_like(support))
    assert residual[-1, 0, 0] < 0 < residual[-1, 1, 0]
    assert (residual[:, 0, 2] > 0).all() and (residual[:, 1, 2] < 0).all()
    # During a deliberate horizontal slide the normal still applies.
    moving = zero.clone()
    moving[:, :, 0] = torch.arange(n)[:, None] * 0.03
    slide, support = contact_offsets(low._replace(position=moving), high, *args[:2])
    torch.testing.assert_close(slide[..., :2], zero[..., :2])
    torch.testing.assert_close(slide[..., 2], residual[..., 2])
    moving[:, :, 2] = moving[:, :, 0]
    for src in (flying, low._replace(position=moving)):
        free, support = contact_offsets(src, high, *args[:2])
        torch.testing.assert_close(free, zero)
        torch.testing.assert_close(support, torch.zeros_like(support))


def test_packed_stance_windows_do_not_share_anchors_or_velocity() -> None:
    """A jump between nonadjacent repair windows cannot pull either foot."""
    from embodichain.lab.sim.motion.solvers.retargeting._support import _foot_shifts

    n = 24
    zeros = torch.zeros(n, 2, 3)
    feet = Feet(zeros, torch.eye(3).expand(n, 2, 3, 3), zeros, torch.zeros(n, 2))
    travel = torch.zeros(n, 2)
    travel[12:, 0] = 10
    travel[16:20, 1] = 0.015
    anchor = torch.zeros_like(travel)
    anchor[12:, 0] = 0.08
    weight = torch.ones(n - 1, 2)
    shifts = _foot_shifts(
        feet, travel, anchor, weight, 0.045, boundaries=np.array([0, 12, n])
    )
    np.testing.assert_array_equal(shifts[:13], 0)
    np.testing.assert_array_equal(shifts[:, :, 0], 0)
    assert shifts[17, 0, 1] < 0


def test_contact_jacobian_leaves_the_shared_waist_fixed(tmp_path: Path) -> None:
    """A rotated, chest-rooted tree with a hinge, a slide and shuffled columns."""
    from embodichain.lab.sim.motion.solvers.retargeting._kinematics import Skeleton

    xml = []
    for link in FRAMES:
        pad = (
            '<collision><geometry><sphere radius="0.02"/></geometry></collision>'
            if link.endswith("_ankle")
            else ""
        )
        xml.append(f'<link name="{link}">{pad}</link>')
        if link == "chest":
            continue
        parent, kind, axis = {
            "pelvis": ("chest", "revolute", "0 0 1"),
            "left_hip": ("pelvis", "revolute", "0 -1 0"),
            "left_ankle": ("left_hip", "fixed", "1 0 0"),
            "right_ankle": ("pelvis", "prismatic", "2 0 0"),
        }.get(link, ("pelvis", "fixed", "1 0 0"))
        xml.append(
            f'<joint name="{link}" type="{kind}"><parent link="{parent}"/>'
            f'<child link="{link}"/><origin xyz="0 0 -0.3"/>'
            f'<axis xyz="{axis}"/><limit lower="-3" upper="3"/></joint>'
        )
    path = tmp_path / "legs.urdf"
    path.write_text('<robot name="legs">' + "".join(xml) + "</robot>")
    rig = RetargetRig(
        asset=path,
        joints=("right_ankle", "pelvis", "left_hip"),
        rest=(0.0,) * 3,
        speed_limit=1.0,
        root="chest",
        frames={n: n for n in FRAMES},
    )
    skeleton = Skeleton(rig, torch.device("cpu"))
    poses = torch.zeros((2, 10))
    poses[:, 6] = 1
    poses[:, 8] = torch.pi / 2
    feet = skeleton.feet(*skeleton.forward(poses))
    points = feet.position + (feet.rotation @ feet.local[..., None]).squeeze(-1)
    desired = torch.zeros_like(points)
    desired[0, 0, 1] = desired[1, 1, 1] = 0.005
    result = skeleton.correct_feet(poses, points, desired)
    torch.testing.assert_close(result[:, 1], poses[:, 8])
    assert result[0, 0] == result[1, 2] == 0
    moved = skeleton.feet(*skeleton.forward(torch.cat((poses[:, :7], result), 1)))
    actual = moved.position + (moved.rotation @ feet.local[..., None]).squeeze(-1)
    assert ((actual - points - desired).norm(dim=-1).amax(1) < 0.002).all()


def _sliding_spheres(
    axes: str, *, radius: float = 0.05, offset_y: float = 0, floor: bool = True
) -> mj.MjModel:
    """A free sphere and a second sphere sliding relative to it."""
    import mujoco as mj

    plane = '<geom type="plane" size="0 0 0.01"/>' if floor else ""
    directions = {"x": "1 0 0", "y": "0 1 0", "z": "0 0 1"}
    joints = "".join(
        f'<joint name="{axis}" type="slide" axis="{directions[axis]}" range="-1 1"/>'
        for axis in axes
    )
    return mj.MjModel.from_xml_string(f"""
    <mujoco>
      <option><flag filterparent="disable"/></option>
      <worldbody>
        {plane}
        <body>
          <freejoint/>
          <geom type="sphere" size="{radius}"/>
          <body pos="0 {offset_y} 0">
            {joints}
            <geom type="sphere" size="{radius}"/>
          </body>
        </body>
      </worldbody>
    </mujoco>""")


def test_repair_only_the_window_around_a_trapped_subframe() -> None:
    """The slider cannot separate the spheres along the midpoint normal."""
    from embodichain.lab.sim.motion.solvers.retargeting._recovery import refine
    from embodichain.lab.sim.motion.solvers.retargeting._projection import (
        Projector,
        swept,
    )

    model = _sliding_spheres("x", offset_y=0.08, floor=False)
    projector = Projector(model, ("x",), (25.0,), {})
    poses = np.zeros((256, 8))
    poses[:, 6] = 1
    poses[:, 7] = -0.2
    poses[128, 7] = 0.2
    assert not projector.inspect(poses)[1].any()
    assert np.count_nonzero(projector.inspect(swept(poses))[1]) == 2
    nominal = poses.copy()
    nominal[:, 6] = -1
    nominal[:, 7] = -0.35
    fixed, _, stats = refine(projector, poses, nominal=nominal)
    assert stats["residual_windows"] == 1
    assert stats["residual_frames"] == 83
    np.testing.assert_array_equal(fixed[:89], poses[:89].astype(np.float32))
    np.testing.assert_array_equal(fixed[-88:], poses[-88:].astype(np.float32))
    assert (fixed[:, 6] == 1).all()
    assert (abs(np.diff(fixed[:, 7])) <= projector.rates[0]).all()
    assert not projector.inspect(swept(fixed))[1].any()
    with pytest.raises(ValueError, match="Unresolved swept contact"):
        refine(projector, poses, nominal=poses)


def test_project_swept_contact_between_clear_keyframes() -> None:
    """A moving sphere crosses another pad only halfway through a 20 ms step."""
    from embodichain.lab.sim.motion.solvers.retargeting._recovery import refine
    from embodichain.lab.sim.motion.solvers.retargeting._projection import (
        Projector,
        swept,
    )

    model = _sliding_spheres("xy")
    projector = Projector(model, ("y", "x"), (1.0, 25.0), {})
    x = np.zeros((2, 9))
    x[:, 2] = 0.04
    x[:, 6] = [1, -1]
    x[:, 7] = 0.08
    x[:, 8] = [-0.2, 0.2]
    assert not projector.inspect(x)[1].any()
    aligned = x.copy()
    aligned[:, 6] = 1
    assert projector.inspect(swept(aligned))[1][2] == pytest.approx(0.02)
    dirty = np.array([0, 2, 3, 4])
    np.testing.assert_array_equal(swept(aligned, dirty), swept(aligned)[dirty])
    result, depths, stats = refine(projector, x)
    floor, depth, _ = projector.inspect(swept(result))
    np.testing.assert_allclose(depths, depth, atol=1e-7)
    assert stats["projection_passes"] > 0
    assert depth.max() <= 0.0001
    assert floor.max() == 0
    assert (result[:, 6] == 1).all()
    np.testing.assert_allclose(result[:, 8], x[:, 8])


def test_ground_and_self_contact_share_the_vertical_correction() -> None:
    """A trapped lower sphere can slide sideways instead of lifting the whole body."""
    from embodichain.lab.sim.motion.solvers.retargeting._recovery import refine
    from embodichain.lab.sim.motion.solvers.retargeting._projection import (
        Projector,
        swept,
    )

    model = _sliding_spheres("yz", radius=0.1)
    solver = Projector(model, ("y", "z"), (3.0, 3.0), {})
    x = np.zeros((3, 9))
    x[:, 2] = 0.18
    x[:, 6] = 1
    x[:, 7:] = [0.09, -0.1]
    fixed, _, _ = refine(solver, x)
    floor, self_depth, _ = solver.inspect(swept(fixed))
    assert not floor.any() and self_depth.max() <= 1e-4
    assert fixed[:, 7].min() > 0.16
    assert (fixed[:, 2] - x[:, 2]).max() < 0.04

    # A legitimate reversed stance with clearance has no reason to open.
    x[:, 7:] = [-0.25, 0.0]
    result, _, _ = refine(solver, x, np.full((3, 2), 0.2))
    np.testing.assert_array_equal(result, x.astype(np.float32))


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize(
    "target,clip,frame,peak,batch",
    [
        ("roboparty/rp1", "fallAndGetUp1_subject1", 6458, 0.20, 128),
        ("roboparty/rp1", "fallAndGetUp2_subject2", 4106, 0.19, 128),
        ("dexforce/h1", "fallAndGetUp2_subject2", 331, 0.15, 128),
        ("dexforce/h1", "fallAndGetUp1_subject4", 6004, 0.21, 128),
        ("roboparty/rp1", "fallAndGetUp1_subject4", 6004, 0.19, 128),
        ("dexforce/h1", "fightAndSports1_subject4", 11522, 0.055, 128),
        # A small centered window does not reproduce the difficult final IK batch.
        ("dexforce/h1", "fightAndSports1_subject4", 11522, 0.055, 1024),
        ("roboparty/rp1", "sprint1_subject4", 8802, 0.12, 128),
        ("dexforce/h1", "run1_subject5", 9741, 0.05, 128),
        ("roboparty/rp1", "dance2_subject3", 6425, 0.07, 128),
    ],
)
def test_difficult_lafan_poses_clear_contacts_without_height_spikes(
    target: str, clip: str, frame: int, peak: float, batch: int
) -> None:
    """Cover folded legs, a side roll, hip contacts and shallow running crossovers."""
    import mujoco as mj
    from embodichain.data.constants import EMBODICHAIN_DEFAULT_DATA_ROOT
    from embodichain.lab.sim.motion.solvers.retargeting import RetargetSolver
    from embodichain.lab.sim.motion.solvers.retargeting._projection import swept

    root = Path(EMBODICHAIN_DEFAULT_DATA_ROOT)
    source = root / "LAFAN1G1/motion.npz"
    if not source.is_file():
        pytest.skip("Requires the prepared LAFAN1G1 archive")
    a, b = load_retarget_rig("unitree/g1"), load_retarget_rig(target)
    with np.load(source) as data:
        index = data["names"].tolist().index(clip)
        start = data["starts"][index]
        center = start + frame
        assert data["joint_names"].tolist() == list(a.joints)
        if batch == 1024:
            x = data["qpos"][
                start + (frame // batch) * batch : start + data["lengths"][index]
            ]
        else:
            x = data["qpos"][center - 100 : center + 101]

    def hip_height(rig: RetargetRig, poses: np.ndarray) -> tuple[np.ndarray, float]:
        # Independently score both hips in the URDF's world frame, including
        # robots whose floating body is attached to the chest.
        m = RetargetSolver.collision_model(rig)
        d = mj.MjData(m)
        hips, feet = [
            [m.body(rig.frames[s + "_" + label]).id for s in ("left", "right")]
            for label in ("hip", "ankle")
        ]
        mj.mj_kinematics(m, d)
        reach = np.linalg.norm(d.xpos[hips] - d.xpos[feet], axis=1).mean()
        columns = [
            0,
            1,
            2,
            6,
            3,
            4,
            5,
            *(7 + rig.joints.index(m.joint(i).name) for i in range(1, m.njnt)),
        ]
        height = []
        for row in poses[:, columns]:
            d.qpos[:] = row
            mj.mj_kinematics(m, d)
            height.append(d.xpos[hips, 2].mean())
        return np.asarray(height), reach

    converter = RetargetSolver(a, b, "cuda:0", batch)
    fit = converter.clip(x)
    if clip == "fallAndGetUp2_subject2" and target == "roboparty/rp1":
        # During this side roll the original projection left the sole
        # roughly 86 mm in the air. Recompute the pad heights from the URDF.
        assert fit.quality["support_accepted"] > 0
        model = RetargetSolver.collision_model(b)
        data = mj.MjData(model)
        ankle = model.body(b.frames["left_ankle"]).id
        pads = np.flatnonzero(model.geom_bodyid == ankle)
        for pose in fit.poses[95:106]:
            data.qpos[converter.projection.columns] = pose
            mj.mj_fwdPosition(model, data)
            axis = data.geom_xmat[pads, 8]
            radius, half = model.geom_size[pads, :2].T
            extent = half * abs(axis) + radius * np.sqrt(np.maximum(0, 1 - axis**2))
            assert abs((data.geom_xpos[pads, 2] - extent).min()) < 0.010
    elif clip in ("fallAndGetUp1_subject1", "fallAndGetUp2_subject2"):
        assert fit.quality["abduction_frames"] > 0
    if clip == "dance2_subject3":
        # A wrist brushing the hip must not spread the legs.
        assert fit.quality["abduction_frames"] == 0
    floor, self_depth, _ = converter.projection.inspect(swept(fit.poses))
    assert max(floor.max(), self_depth.max()) <= 1e-4
    assert fit.quality["self_penetration_m"] == pytest.approx(
        self_depth.max(), abs=1e-7
    )
    source_z, source_reach = hip_height(a, x)
    target_z, target_reach = hip_height(b, fit.poses)
    if clip == "fallAndGetUp1_subject4":
        assert fit.quality["source_peak_floor_m"] > 0.15
        assert 0 < fit.quality["peak_tilt_rad"] <= np.deg2rad(5) + 1e-7
    if clip == "fightAndSports1_subject4":
        assert fit.quality["floor_lift_m"] < 0.02
        assert fit.quality["max_joint_correction_rad"] < 0.6
    assert np.max(abs(target_z - source_z * (target_reach / source_reach))) < peak
    assert fit.corrections[:, 0].min() >= 0
    assert fit.corrections[:, 0].max() == pytest.approx(
        fit.quality["floor_lift_m"], abs=2e-5
    )
    assert fit.corrections[:, 1].max() == pytest.approx(
        fit.quality["max_joint_correction_rad"], abs=1e-6
    )
    assert np.all(abs(np.diff(fit.poses[:, 7:], axis=0)) * 50 <= np.asarray(b.limits))


def test_continuous_joint_survives_contact_projection(tmp_path: Path) -> None:
    from embodichain.lab.sim.motion.solvers.retargeting._recovery import refine
    from embodichain.lab.sim.motion.solvers.retargeting._projection import (
        Projector,
        collision_model,
    )

    asset = tmp_path / "continuous.urdf"
    asset.write_text("""<robot name="turn">
    <link name="root"><collision><geometry><sphere radius="0.05"/></geometry></collision></link>
    <link name="wheel"><collision><geometry><sphere radius="0.04"/></geometry></collision></link>
    <joint name="j" type="continuous"><parent link="root"/><child link="wheel"/>
    <origin xyz="0 0 0.2"/><axis xyz="0 0 1"/><limit effort="1" velocity="10"/></joint>
    </robot>""")
    model = collision_model(asset, "root", "segment")
    projector = Projector(model, ("j",), (10.0,), {})
    pose = np.zeros((3, 8), np.float32)
    pose[:, 2] = pose[:, 6] = 1
    pose[:, 7] = [0.1, 0.2, 0.3]
    np.testing.assert_array_equal(refine(projector, pose)[0][:, 7], pose[:, 7])

    model.jnt_limited[1] = True
    model.jnt_range[1] = [0, 5e-5]
    narrow = Projector(model, ("j",), (10.0,), {})
    np.testing.assert_allclose(refine(narrow, pose)[0][:, 7], 2.5e-5)


def test_projection_checks_each_stored_joint_speed() -> None:
    """One float32 step at 0.625 exceeds the slow axis limit at 50 Hz."""
    from embodichain.lab.sim.motion.solvers.retargeting._projection import Projector
    from embodichain.lab.sim.motion.solvers.retargeting._recovery import (
        project_support,
        refine,
    )

    model = _sliding_spheres("xy", floor=False)
    projector = Projector(model, ("y", "x"), (1.0, 2.5e-6), {})
    poses = np.zeros((20, 9))
    poses[:, 6] = 1
    poses[:, 7] = np.arange(len(poses)) * 0.001
    poses[:, 8] = 0.625
    # The faster axis sets the overall peak and stays within its own limit.
    fixed, _, stats = refine(projector, poses)
    poses[:, 8] += poses[:, 7]
    with pytest.raises(ValueError, match="speed limit.*x"):
        refine(projector, poses)
    # An optional support correction must leave the feasible clip available.
    assert project_support(projector, poses, fixed, 0, len(fixed)) is None
    assert stats["peak_joint_speed"] == pytest.approx(0.05, abs=1e-6)
    np.testing.assert_array_equal(fixed[:, 8], 0.625)


def test_compact_fortran_archive_is_shared_by_training_and_retargeting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from embodichain.data_pipeline.retargeting import _pipeline

    asset = tmp_path / "r.urdf"
    asset.write_text("<robot/>")
    rig = RetargetRig(
        asset=asset,
        joints=("hinge",),
        rest=(0.0,),
        root="pelvis",
        frames=dict(zip(FRAMES, FRAMES)),
        speed_limit=1.0,
    )
    source = tmp_path / "source"
    source.mkdir()
    raw = source / "motion.npz"
    p = np.zeros((3, 8), np.float32, order="F")
    p[:, 6] = 1
    p[:, 7] = [0.1, 0.2, 0.3]
    v = np.zeros((3, 7), np.float32)
    np.savez(raw, qpos=p, qvel=v, names=["one"], lengths=[3], fps=50.0)
    (source / "preparation.json").write_text('{"joints":29}')
    selected = tmp_path / "selected"
    build_corpus({"train": {"one": {"path": raw.name}}}, source, selected, rig.joints)

    class Solver:
        def clip(self, x, *, source_quality):
            np.testing.assert_array_equal(x, p)
            return FittedClip(x, v, {}, np.zeros((3, 2), np.float32))

    monkeypatch.setattr(_pipeline, "create_solver", lambda *_: Solver())
    for folder in (source, selected):
        target = retarget(
            folder,
            tmp_path / (folder.name + "-out"),
            source_profile=rig,
            target_profile=rig,
            device="cpu",
        )
        if folder == source:
            assert not (target / "preparation.json").exists()
            assert json.loads((target / "sources/preparation.json").read_text()) == {
                "joints": 29
            }
            assert json.loads((target / "retargeting.json").read_text())[
                "joint_names"
            ] == ["hinge"]
        else:
            target = target / "train"
        library = MotionLibrary.from_npz(
            target / "motion.npz", rig.joints, quaternion_order="xyzw"
        )
        np.testing.assert_array_equal(library.positions(), p)


def test_offline_rig_requires_explicit_geometry_without_configured_asset(
    tmp_path, monkeypatch
):
    from embodichain.extensions.robots import motion

    folder = tmp_path / "vendor/test"
    folder.mkdir(parents=True)
    (folder / "motion.yaml").write_text(
        "robot: Test\nroot: pelvis\njoint_names: [hinge]\nrest: [0.0]\n"
    )
    (folder / "retargeting.yaml").write_text(
        yaml.safe_dump(dict(frames=dict(zip(FRAMES, FRAMES)), speed_limit=2.0))
    )
    monkeypatch.setattr(motion, "files", lambda _: tmp_path)
    with pytest.raises(ValueError, match="URDF asset"):
        load_retarget_rig("vendor/test")
    override = tmp_path / "explicit.urdf"
    override.write_text("<robot/>")
    assert load_retarget_rig("vendor/test", asset=override).asset == override
    override.unlink()
    with pytest.raises(FileNotFoundError):
        load_retarget_rig("vendor/test", asset=override)


def test_bvh_cache_uses_one_calibration_and_rejects_changed_input(
    tmp_path, monkeypatch
):
    """A long job must never cache newly decoded motions under a stale key."""
    from embodichain.data_pipeline.retargeting import _pipeline, _jobs

    source = tmp_path / "human"
    source.mkdir()
    bvh, mapping = _human(source)
    other = source / "z.bvh"
    other.write_bytes(bvh.read_bytes() + b"\n")
    asset = tmp_path / "robot.urdf"
    asset.write_text("<robot/>")
    rig = RetargetRig(
        asset=asset,
        joints=("hinge",),
        root="pelvis",
        rest=(0.0,),
        frames=dict(zip(FRAMES, FRAMES)),
        speed_limit=2.0,
    )

    class Echo:
        device = torch.device("cpu")

        def clip(self, x, *, source_quality):
            pos = np.zeros((len(x.positions), 8), dtype=np.float32)
            pos[:, 6] = 1
            pos[:, :3] = x.positions[:, 0].numpy()
            return FittedClip(
                pos,
                np.zeros((len(pos), 7), np.float32),
                {},
                np.zeros((len(pos), 2), np.float32),
            )

    monkeypatch.setattr(_pipeline, "create_solver", lambda *_: Echo())
    initial = mapping.read_bytes()

    def recalibrate(message):
        if message.startswith("[1]"):
            mapping.write_bytes(initial.replace(b"0.01", b"0.02"))

    kwargs = dict(
        source_profile=mapping,
        target_profile=rig,
        device="cpu",
        cache=tmp_path / "cache",
    )
    retarget(source, tmp_path / "first", progress=recalibrate, **kwargs)
    mapping.write_bytes(initial)
    out = retarget(source, tmp_path / "reuse", **kwargs)
    with np.load(out / "motion.npz") as data:
        np.testing.assert_allclose(data["qpos"][:, 2], 0.8)
    job = next(_jobs.jobs(iter([("take", bvh)]), tmp_path, "id", "source", None))
    bvh.write_bytes(other.read_bytes())
    with pytest.raises(ValueError, match="changed after scheduling"):
        _jobs.convert(job, Echo(), initial, save=True)
    assert not job.result.exists()


def _benchmark_rig(path: Path, roll: float = 0.0) -> RetargetRig:
    """One chest hinge and two ground pads with independently calibrated axes."""
    links = []
    for name in FRAMES:
        foot = name.endswith("_ankle")
        pad = ""
        if foot or name in ("pelvis", "chest"):
            pad = '<collision><geometry><sphere radius="0.02"/></geometry></collision>'
        links.append(f'<link name="{name}">{pad}</link>')
        if name != "pelvis":
            y = (0.1 if name.startswith("left") else -0.1) if foot else 0
            z = -0.98 if foot else 0.2 if name == "chest" else 0
            kind = "continuous" if name == "chest" else "fixed"
            links.append(
                f'<joint name="{name}" type="{kind}"><parent link="pelvis"/><child link="{name}"/>'
                f'<origin xyz="0 {y} {z}" rpy="{roll if name == "chest" else 0} 0 0"/></joint>'
            )
    path.write_text('<robot name="test">' + "".join(links) + "</robot>")
    return RetargetRig(
        asset=path,
        joints=("chest",),
        rest=(0.0,),
        root="pelvis",
        frames=dict(zip(FRAMES, FRAMES)),
        speed_limit=1.0,
    )


def test_benchmark_pools_whole_clips_and_calibrates_chest_axes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.benchmark.robotics import motion_retargeting as score

    def archive(label: str, roll: float):
        # The two chest frames differ by a fixed quarter-turn. Root yaw
        # makes left and right multiplication by this offset distinguishable.
        path = tmp_path / f"{label}.urdf"
        rig = _benchmark_rig(path, roll)
        poses = np.zeros((9, 8), np.float32)
        poses[:, 2] = 1
        poses[:, 5:7] = [np.sin(0.3), np.cos(0.3)]
        if roll:
            poses[5:, 0] = 2
            poses[-1, 2] += 0.2
        packed = path.with_suffix(".npz")
        MotionLibrary(
            poses, np.zeros((9, 7)), [2, 3, 4], ["a", "b", "c"], rig.joints, 50
        ).save_npz(packed)
        return score._Archive(rig, packed, tmp_path / label)

    source = archive("source", 0)
    target = archive("target", np.pi / 2)
    monkeypatch.setattr(score, "_BATCH_FRAMES", 5)
    assert list(target.batches()) == [slice(0, 2), slice(2, 3)]
    summary, rows, *_ = score._compare(source, target, None, True, tmp_path)
    values = summary.split(" | ")
    # Eight zero errors and one 200 mm peak. The six within-clip stance
    # intervals exclude the XY jump between clips. Five stay near ground.
    assert values[2:7] == ["0.00", "0.00", "22.22", "120.00", "200.00"]
    assert values[9:12] == ["0.00", "83.33", "0.00"]
    assert rows[-1].split(" | ")[6:8] == ["200.00", "3"]


def test_retargeting_ablation_preserves_external_fit_and_counts_missing_clips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The external chest angle must survive repairs even when input order differs."""
    from argparse import Namespace
    from embodichain.lab.sim.motion.solvers.retargeting import _ik
    from scripts.benchmark.robotics import motion_retargeting_ablation as ablation

    rig = _benchmark_rig(tmp_path / "robot.urdf")
    monkeypatch.setattr(ablation, "load_retarget_rig", lambda *args, **kwargs: rig)

    # Only replace the Newton fit. Exercise real FK, contact repair and scoring.
    class Seed:
        def __init__(self, *args):
            pass

        def solve(self, seed, goals):
            return seed

    monkeypatch.setattr(_ik, "PoseFitter", Seed)
    poses = np.zeros((9, 8), np.float32)
    poses[:, 0] = 4.5
    poses[:, 2] = poses[:, 6] = 1
    MotionLibrary(
        poses, np.zeros((9, 7)), [3, 3, 3], ["a", "b", "c"], rig.joints, 50
    ).save_npz(tmp_path / "motion.npz")
    external = poses[:6].copy()
    external[:, 7] = 0.2
    external[:3, 2] -= 0.1
    path = tmp_path / "external.npz"
    MotionLibrary(
        external, np.zeros((6, 7)), [3, 3], ["b", "a"], rig.joints, 50
    ).save_npz(path)
    out = tmp_path / "out"
    ablation.run_all_benchmarks(
        Namespace(
            source=tmp_path,
            source_profile="source",
            target_profile="target",
            source_urdf=None,
            target_urdf=None,
            bvh_map=None,
            candidate=path,
            output=out,
            device="cpu",
            batch_frames=4,
        )
    )
    audit = json.loads((out / "failures.json").read_text())
    assert audit["common"] == ["a", "b"]
    assert list(audit["failures"]["external_repaired"]) == ["c"]
    assert not audit["failures"]["embodi_full"]
    for label in ("embodi_initial", "embodi_full"):
        with np.load(out / label / "motion.npz") as data:
            np.testing.assert_allclose(data["qpos"], poses, atol=1e-6)
    with np.load(out / "external_initial" / "motion.npz") as data:
        np.testing.assert_array_equal(data["qpos"], np.roll(external, 3, axis=0))
    with np.load(out / "external_repaired" / "motion.npz") as data:
        expected = poses[:6].copy()
        expected[:, 7] = 0.2
        np.testing.assert_allclose(data["qpos"], expected, atol=1e-6)
    rows = (out / "report.md").read_text().splitlines()
    header = next(r for r in rows if r.startswith("| Stage | Clip |")).split(" | ")
    floor = {
        row[1]: row[header.index("Floor mm")]
        for line in rows
        if line.startswith("| external_initial | ")
        if (row := line.split(" | "))[1] in audit["common"]
    }
    assert floor == {"a": "0.000", "b": "100.000"}
