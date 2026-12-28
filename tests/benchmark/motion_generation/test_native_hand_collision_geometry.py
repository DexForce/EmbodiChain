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

"""Actual native hand asset regressions; CPU geometry only, no simulator."""

from __future__ import annotations

_GRIPPER_IDS = {
    "franka_panda_hand": "FrankaPandaHand",
    "dh_pgi_140_80": "DHPGI14080",
    "cobotmagic_v100_gripper": "CobotMagicV100Gripper",
    "pika_gripper": "PikaGripper",
    "tianji_marvin_gripper": "TianjiMarvinGripper",
    "robotiq_2f85": "RobotiqArg2F85",
    "robotiq_arg2f_140": "RobotiqArg2F140",
}

from embodichain.robot_registry import resolve_gripper_defaults


from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
import torch
import trimesh

from embodichain.data import get_data_path

from embodichain.toolkits.graspkit.pg_grasp import (
    GripperCollisionCfg,
    GripperCollisionChecker,
)
from embodichain.extensions.benchmarks.motion_generation._atomic_fixtures import (
    create_parallel_jaw_grasp_pose_generator,
)


def test_native_open_hand_mesh_rejects_real_collision_without_false_palm_collision() -> (
    None
):
    native = create_parallel_jaw_grasp_pose_generator(
        n_sample=32,
        force_refresh=False,
        gripper_data=resolve_gripper_defaults("FrankaPandaHand"),
    )
    geometry = native.collision_geometry
    assert geometry.provenance["joint_positions"] == {
        "fr3_finger_joint1": 0.04,
        "fr3_finger_joint2": 0.04,
    }
    assert geometry.provenance["point_spacing_m"] == 0.012
    bounds = {}
    for part in geometry.provenance["parts"]:
        key = part["link"]
        low, high = np.array(part["bounds_m"])
        if key in bounds:
            low = np.minimum(low, bounds[key][0])
            high = np.maximum(high, bounds[key][1])
        bounds[key] = np.array([low, high])
        if key in {"fr3_leftfinger", "fr3_rightfinger"}:
            # In the open hand, a shoulder 5 mm behind the nominal pad plane
            # must clear both fingers at hand Z=80 mm. A full hull blocks it.
            vertices = trimesh.load_mesh(part["mesh_path"]).vertices
            pose = np.array(part["grasp_from_mesh"])
            planes = ConvexHull(vertices @ pose[:3, :3].T + pose[:3, 3]).equations
            side = 1 if key == "fr3_leftfinger" else -1
            shoulder = np.array([side * 0.045, 0.0, 0.080 - 0.1034])
            assert (planes[:, :3] @ shoulder + planes[:, 3]).max() > 0.001
            # Probe both grooves away from their intersection, 0.7 mm
            # inside the nominal pad. Each point must clear every part.
            for probe in ([side * 0.0407, 0.004, 0.0], [side * 0.0407, 0.0, 0.004]):
                assert (planes[:, :3] @ probe + planes[:, 3]).max() > 0.0001
    # Independently read native asset bounds and URDF offsets: TCP z=.1034,
    # finger origins z=.0584, opening +/- .04, and native +Y -> canonical +X.
    np.testing.assert_allclose(
        bounds["fr3_hand"][:, 2],
        [-0.12932480182647704, -0.03743784930706025],
        atol=1e-9,
    )
    np.testing.assert_allclose(
        bounds["fr3_leftfinger"][:, 0],
        [0.03991623569803778, 0.06634548954665662],
        atol=1e-9,
    )
    np.testing.assert_allclose(
        bounds["fr3_rightfinger"][:, 0],
        [-0.06634548954665662, -0.03991623569803778],
        atol=1e-9,
    )
    np.testing.assert_allclose(
        bounds["fr3_leftfinger"][:, 2],
        [-0.04486666800396052, 0.008899880498647685],
        atol=1e-9,
    )
    # Complete palm width must remain represented, not shrink to the old 80x22mm box.
    assert np.diff(bounds["fr3_hand"], axis=0)[0, 0] > 0.2
    assert np.diff(bounds["fr3_hand"], axis=0)[0, 1] > 0.06

    can = trimesh.load(
        get_data_path("SodaCan/simple_cola_can.obj"), force="mesh", process=False
    )
    vertices = np.asarray(can.vertices) * 0.56
    planes = torch.tensor(ConvexHull(vertices).equations, dtype=torch.float32)
    # The can is separated from each complete native mesh by coordinate bounds.
    # This proves triangle separation, independently of finite point sampling.
    assert vertices[:, 2].min() > bounds["fr3_hand"][1, 2]
    assert vertices[:, 0].max() < bounds["fr3_leftfinger"][0, 0]
    assert vertices[:, 0].min() > bounds["fr3_rightfinger"][1, 0]

    def query(batch_points, collision_threshold, **_):
        distance = (batch_points @ planes[:, :3].T + planes[:, 3]).amax(-1)
        return distance <= collision_threshold, distance

    def make_checker(fixed):
        checker = object.__new__(GripperCollisionChecker)
        checker.device = torch.device("cpu")
        checker.obj_mesh_verts = torch.tensor(vertices, dtype=torch.float32)
        checker.cfg = GripperCollisionCfg()
        checker.surface_points = fixed.points
        checker._checker = SimpleNamespace(query_batch_points=query)
        return checker

    poses = torch.eye(4).repeat(2, 1, 1)
    poses[1, 2, 3] = 0.05  # Place the actual hand surface into the can.
    full_contact_width = torch.full((2,), float(np.ptp(vertices[:, 0])))
    new_flags, new_distances = make_checker(geometry).query(
        torch.eye(4), poses, is_filter_ground_collision=False
    )
    assert new_flags.tolist() == [False, True]
    assert new_distances[0] > 0 and new_distances[1] < 0

    # A non-identity common world transform must not apply the TCP conversion twice.
    world = torch.eye(4)
    world[:3, :3] = torch.tensor(
        Rotation.from_euler("xyz", [0.3, -0.4, 0.2]).as_matrix(), dtype=torch.float32
    )
    world[:3, 3] = torch.tensor([0.31, -0.27, 0.64])
    flags, distances = make_checker(geometry).query(
        world, world @ poses, is_filter_ground_collision=False
    )
    torch.testing.assert_close(flags, new_flags)
    torch.testing.assert_close(distances, new_distances, rtol=1e-4, atol=1e-7)

    legacy = create_parallel_jaw_grasp_pose_generator(n_sample=32, force_refresh=False)
    assert legacy.collision_geometry.provenance["parts"]


@pytest.mark.parametrize(
    "model_id, expected_tcp_z, expected_offset",
    [("dh_pgi_140_80", 0.17, 0.02), ("robotiq_arg2f_140", 0.20, 0.0)],
)
def test_benchmark_mounted_hand_uses_bound_solver_tcp(
    model_id: str, expected_tcp_z: float, expected_offset: float
) -> None:
    from embodichain.extensions.benchmarks.motion_generation._atomic_fixtures import (
        create_ur5_gripper_robot_cfg,
    )
    from embodichain.extensions.benchmarks.motion_generation.scenarios.atomic_skill import (
        AtomicSkillScenario,
    )

    scenario = AtomicSkillScenario()
    if model_id == "dh_pgi_140_80":
        cfg = create_ur5_gripper_robot_cfg()
    else:
        from embodichain.extensions.benchmarks.motion_generation import load_suite
        from embodichain.extensions.benchmarks.motion_generation.registry import (
            create_robot_provider,
        )

        import embodichain.extensions.benchmarks.motion_generation.robots.dual_arm

        cfg = create_robot_provider(
            load_suite("atomic_dual_franka_robotiq_hand_over").robot
        ).build_cfg()
        scenario.control_part = "left_arm"
    scenario.robot = SimpleNamespace(cfg=cfg)
    scenario.grasp_model = lambda: resolve_gripper_defaults(
        _GRIPPER_IDS.get(model_id, model_id),
        variant="left" if model_id == "tianji_marvin_gripper" else None,
    )
    actual_tcp = scenario.grasp_root_from_tcp()
    assert actual_tcp[2][3] == expected_tcp_z
    sampler = create_parallel_jaw_grasp_pose_generator(
        n_sample=32,
        force_refresh=False,
        gripper_data=scenario.grasp_model(),
        root_from_tcp=actual_tcp,
    )
    offset = np.array(sampler.collision_geometry.provenance["grasp_from_tcp"])
    np.testing.assert_allclose(offset[:3, 3], [0, 0, expected_offset], atol=1e-9)
    scenario.grasp_model = lambda: resolve_gripper_defaults("FrankaPandaHand")
    assert scenario.grasp_root_from_tcp() is None  # Native uses its named hand TCP.


@pytest.mark.parametrize(
    "suite_name",
    ["atomic_franka_robotiq_smoke", "atomic_ur5_pgi_randomized"],
)
def test_frozen_grasp_pools_validate_the_replayed_hand_commands(
    monkeypatch: pytest.MonkeyPatch, suite_name: str
) -> None:
    from embodichain.extensions.benchmarks.motion_generation import load_suite
    from embodichain.extensions.benchmarks.motion_generation.scenarios.atomic_skill import (
        AtomicSkillScenario,
    )
    from embodichain.lab.sim.affordance.grasp.cache import ValidatedGraspCache

    scenario = AtomicSkillScenario()
    scenario.track = load_suite(suite_name).tracks[0]
    scenario.robot = SimpleNamespace(device=torch.device("cpu"))
    scenario.grasp_root_from_tcp = lambda: None
    gripper = scenario.track.config["gripper"]
    scenario.end_effector_part = gripper["control_part"]
    opened = torch.tensor(gripper["open_qpos"])
    closed = torch.tensor(gripper["grasp_qpos"])
    if len(closed) == 1:
        # Exercise non-default commands on the PGI's single mounted leader.
        opened.fill_(0.002)
        closed.fill_(0.032)
    scenario._gripper_states = {scenario.end_effector_part: (opened, closed)}
    entity = Mock(uid="cube")
    cube = trimesh.creation.box(extents=[0.05] * 3)
    entity.get_vertices.return_value = [torch.tensor(cube.vertices).float()]
    entity.get_triangles.return_value = [torch.tensor(cube.faces)]
    entity.cfg.attrs.to_dict.return_value = {}

    def check_commands(labels, *_):
        assert labels.closing_mode == "fixed"
        commands = labels.hand["joint_commands"]
        names = labels.hand["control_parts"]["eef"]
        for key, command in (("open", opened), ("grasp", closed)):
            assert [commands[key][name] for name in names] == pytest.approx(
                command.expand(len(names)).tolist()
            )

    def rank(labels, **kwargs):
        check_commands(labels)
        return [(kwargs["obj_poses"], torch.zeros(1))]

    monkeypatch.setattr(ValidatedGraspCache, "precompute", check_commands)
    monkeypatch.setattr(ValidatedGraspCache, "ranked_world_poses", rank)
    scenario._ranked_antipodal_grasp_pools(
        SimpleNamespace(object_id="cube", entity=entity),
        torch.eye(4)[None],
        torch.tensor([0.0, 0.0, -1.0]),
        seed=11,
        n_sample=32,
        max_candidates=1,
    )


def test_grasp_depth_moves_contact_toward_hand_and_rebases_collision_surfaces() -> None:
    """Depth changes physical contact, rather than only relabelling the TCP."""
    tcp = np.eye(4)
    tcp[:3, :3] = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    tcp[2, 3] = 0.20
    arguments = dict(
        n_sample=32,
        force_refresh=False,
        gripper_data=resolve_gripper_defaults("RobotiqArg2F140"),
        root_from_tcp=tcp,
    )
    original = create_parallel_jaw_grasp_pose_generator(**arguments).collision_geometry
    deeper = create_parallel_jaw_grasp_pose_generator(
        **arguments, grasp_depth_offset_m=0.01
    ).collision_geometry
    # Moving the contact origin 1 cm toward the root moves all hand surfaces
    # 1 cm forward in contact coordinates, before candidate collision checks.
    torch.testing.assert_close(
        deeper.points,
        original.points + original.points.new_tensor([0, 0, 0.01]),
        atol=1e-7,
        rtol=0,
    )
    world_contact = torch.eye(4, dtype=torch.float64)
    world_contact[:3, :3] = torch.tensor(
        Rotation.from_euler("xyz", [0.3, -0.4, 0.2]).as_matrix()
    )
    world_contact[:3, 3] = torch.tensor([0.1, -0.2, 0.6])
    for geometry, expected_depth in ((original, 0.20), (deeper, 0.19)):
        world_tcp = geometry.canonical_to_tcp_poses(world_contact)
        world_hand = world_tcp @ torch.tensor(np.linalg.inv(tcp))
        hand_contact = torch.linalg.inv(world_hand) @ world_contact
        torch.testing.assert_close(
            hand_contact[:3, 3],
            torch.tensor([0, 0, expected_depth], dtype=torch.float64),
            atol=1e-9,
            rtol=0,
        )
        np.testing.assert_allclose(
            geometry.provenance["root_from_contact_frame"][2][3], expected_depth
        )
