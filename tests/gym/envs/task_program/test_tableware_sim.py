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

"""Physical outcome regressions for configured production manipulation experts."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import traceback
from typing import Any

import pytest

_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
# Slow transfers preserve native timing, then replay the complete command stream.
_SUBPROCESS_TIMEOUT_SECONDS = 360
# Keep room for the configured contact offsets on both scene assets.
_MIN_STAND_CLEARANCE_M = 0.015
_RUN_EPISODE = (
    "import runpy, sys; "
    "module = runpy.run_path(sys.argv[1]); "
    "module['_run_child'](sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5])"
)


def _physical_state(env: Any, task_name: str) -> dict[str, object]:
    """Read object poses and speeds independently of semantic acceptance."""
    import torch

    uids = (
        ("handover_object",)
        if task_name == "hand_over"
        else (
            ("cube",)
            if task_name == "repeated_pick_place"
            else (
                ("carton",)
                if task_name == "carton_stocking"
                else ("block_1", "block_2")
            )
        )
    )
    if task_name == "blocks_ranking_rgb":
        uids += ("block_3",)
    result = {}
    for uid in uids:
        obj = env.sim.get_rigid_object(uid)
        result[uid] = {
            "pose": obj.get_local_pose(to_matrix=True)[0].cpu().tolist(),
            "linear_speed": torch.linalg.vector_norm(obj.body_data.lin_vel[0]).item(),
            "angular_speed": torch.linalg.vector_norm(obj.body_data.ang_vel[0]).item(),
        }
    return result


def _tianji_stand_clearance(env: Any) -> float:
    """Measure the fixed stand against the tabletop's actual mesh height band."""
    import xml.etree.ElementTree as ET

    import numpy as np
    from scipy.spatial.transform import Rotation
    import trimesh

    from embodichain.data import get_data_path

    assert env.robot.cfg.root_props.fixed_base
    urdf = Path(get_data_path(env.robot.cfg.fpath))
    collision = ET.parse(urdf).getroot().find("link[@name='base_link']/collision")
    assert collision is not None
    geometry = collision.find("geometry/mesh")
    assert geometry is not None
    stand = trimesh.load(
        urdf.parent / geometry.attrib["filename"], force="mesh", process=False
    )
    stand.apply_scale(np.fromstring(geometry.attrib.get("scale", "1 1 1"), sep=" "))
    origin = collision.find("origin")
    transform = np.eye(4)
    if origin is not None:
        transform[:3, :3] = Rotation.from_euler(
            "xyz", np.fromstring(origin.attrib.get("rpy", "0 0 0"), sep=" ")
        ).as_matrix()
        transform[:3, 3] = np.fromstring(origin.attrib.get("xyz", "0 0 0"), sep=" ")
    root_pose = env.robot.get_link_pose("base_link", to_matrix=True)[0].cpu().numpy()
    stand.apply_transform(root_pose @ transform)

    table = env.sim.get_rigid_object("table")
    tabletop = trimesh.load(
        get_data_path(table.cfg.shape.fpath), force="mesh", process=False
    )
    tabletop.apply_scale(table.get_body_scale()[0].cpu().numpy())
    tabletop.apply_transform(table.get_local_pose(to_matrix=True)[0].cpu().numpy())
    # Feet may extend below the table. Only the stand's geometry at tabletop
    # height can penetrate the slab in this fixed-base, rear-facing layout.
    column = stand.slice_plane([0, 0, tabletop.bounds[0, 2]], [0, 0, 1])
    column = column.slice_plane([0, 0, tabletop.bounds[1, 2]], [0, 0, -1])
    assert not column.is_empty
    return float(tabletop.bounds[0, 0] - column.bounds[1, 0])


def _write_handover_labels(env: Any, output_dir: Path) -> None:
    """Export recorded can grasps under the keys used by the mounted hands."""
    import torch
    import yaml

    from embodichain.lab.gym.envs.task_program._grasp_preparation import (
        _program_grasp_inputs,
    )
    from embodichain.lab.sim.affordance.grasp.cache import _cache_key, _target_digest

    fixture = Path(__file__).parent / "data" / "handover_grasps.yaml"
    recorded = yaml.safe_load(fixture.read_text(encoding="utf-8"))
    adapter = env.task_program_adapter
    program = adapter.compile(env.cfg.task_program)
    assembly = adapter.assemble_runtime(program.integration)
    for source in _program_grasp_inputs(assembly, program):
        target = source.affordance
        vertices, triangles = target.mesh_vertices, target.mesh_triangles
        for commands in source.commands:
            cache = source.cache.with_commands(commands)
            key, urdf, signature, _ = cache._label_job(
                vertices, triangles, target.validation_attrs, source.pose_adjustment
            )
            # Match every physical input with the recording, including the scaled
            # mesh, collision shape, hand commands and TCP. The installed engine
            # version can differ from the one used to validate the fixture.
            recorded_key = _cache_key(
                urdf, vertices, triangles, signature | {"engine": recorded["engine"]}
            )
            labels = recorded["labels"][recorded_key].copy()
            for field in ("grasp_pose", "open_length", "target_gap", "close_qpos"):
                labels[field] = torch.tensor(labels[field], dtype=torch.float32)
            labels["variant_pairs"] = torch.tensor(
                labels["variant_pairs"], dtype=torch.long
            )
            labels["saturated"] = torch.tensor(labels["saturated"], dtype=torch.bool)
            # Verify the archived commands before rebinding to the installed engine.
            assert labels["target_digest"] == _target_digest(recorded_key, labels)
            labels["target_digest"] = _target_digest(key, labels)
            torch.save(labels, output_dir / f"{key}.pt")


def _run_real_sim_episode(
    task_name: str, seed: int, output_dir: Path, variant: str = "cobotmagic"
) -> dict[str, Any]:
    """Execute the production deployment and then replay only recorded actions."""
    import torch

    from embodichain.lab.gym.envs.demo import execute_demo_episode
    from embodichain.lab.gym.envs.wrapper import ReplayWrapper
    from embodichain.lab.gym.utils.gym_utils import config_to_cfg
    from embodichain.lab.gym.utils.registration import discover_task_packages, make
    from embodichain.lab.sim import SimulationManager
    from embodichain.utils.utility import load_config

    discover_task_packages()
    source = (
        _REPOSITORY_ROOT
        / "extensions/src/embodichain/extensions/tasks/configs/tasks/manipulation"
        / (
            task_name
            if task_name in {"hand_over", "repeated_pick_place", "carton_stocking"}
            else f"tableware/{task_name}"
        )
        / f"task.{variant}.yaml"
    )
    payload = load_config(source)
    payload.update(
        num_envs=1,
        headless=True,
        renderer="no-render",
        device="cpu",
        enable_sensor=False,
        seed=seed,
    )
    cfg = config_to_cfg(payload, source_path=source)
    cfg.dataset = None
    cfg.filter_dataset_saving = True
    cfg.filter_visual_rand = True
    cfg.init_rollout_buffer = False
    cfg.record_trajectory = True
    cfg.trajectory_auto_save = False
    env = None
    try:
        env = make(payload["id"], cfg=cfg)
        env.reset(seed=seed, options={"save_data": False})
        stand_clearance = None
        if variant == "tianji_marvin" and task_name == "stack_blocks_two":
            stand_clearance = _tianji_stand_clearance(env)
            assert stand_clearance >= _MIN_STAND_CLEARANCE_M
        if task_name == "hand_over":
            from embodichain.lab.sim.affordance.grasp.cache import (
                _external_grasp_label_files,
            )

            _write_handover_labels(env, output_dir)
            with _external_grasp_label_files([output_dir]):
                result = execute_demo_episode(env)
        else:
            result = execute_demo_episode(env)
        report = {
            "episode": result.to_metadata(),
            "expert_final": _physical_state(env, task_name),
            "stand_table_clearance_m": stand_clearance,
        }
        (output_dir / "outcome.json").write_text(
            json.dumps(report, allow_nan=False), encoding="utf-8"
        )
        assert result.completed and result.all_success, report["episode"]
        trajectory_path = output_dir / "trajectory.pt"
        env.save_trajectory(str(trajectory_path))
        trajectory = torch.load(trajectory_path, weights_only=False)
        replay = ReplayWrapper(env, trajectory, mode="dynamic")
        replay.reset(seed=seed, options={"save_data": False})
        length = int(trajectory["meta"]["lengths"][0])
        assert length == result.length and length > 0
        for _ in range(length):
            _, _, _, truncated, _ = replay.step(None)
        assert truncated.tolist() == [True]
        report["replay_final"] = _physical_state(env, task_name)
        return report
    finally:
        if env is not None:
            env.close(exit_process=False)
        SimulationManager.flush_cleanup_queue()


def _run_child(
    task_name: str, seed: int, output_directory: str, variant: str = "cobotmagic"
) -> None:
    """Keep native interpreter teardown from masking a checked simulation result."""
    os.environ["EMBODICHAIN_SIM_EXIT_PROCESS"] = "0"
    exit_code = 1
    try:
        output_dir = Path(output_directory)
        report = _run_real_sim_episode(task_name, seed, output_dir, variant)
        (output_dir / "outcome.json").write_text(
            json.dumps(report, allow_nan=False), encoding="utf-8"
        )
        exit_code = 0
    except BaseException:
        traceback.print_exc()
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(exit_code)


def _assert_physical_goal(
    task_name: str, state: dict[str, Any], variant: str = "cobotmagic"
) -> None:
    """Check measured placement, upright poses, and resting speeds directly."""
    poses = {uid: value["pose"] for uid, value in state.items()}
    positions = {
        uid: [pose[axis][3] for axis in range(3)] for uid, pose in poses.items()
    }
    for uid, value in state.items():
        assert all(math.isfinite(item) for row in poses[uid] for item in row)
        if task_name == "stack_blocks_two":
            assert poses[uid][2][2] > math.cos(math.pi / 4), (uid, state)
        elif task_name == "blocks_ranking_rgb":
            # A colored cube may rest on any face; RGB ranking has no up axis.
            assert max(abs(value) for value in poses[uid][2][:3]) > math.cos(
                math.pi / 4
            ), (uid, state)
        assert value["linear_speed"] < 0.03, (uid, state)
        assert value["angular_speed"] < 0.20, (uid, state)
    if task_name == "hand_over":
        # Authored delivery_rest_pose in the shared tabletop hand-over program.
        destination = (
            (0.0, -0.2, 0.5582232)
            if variant == "dual_franka_robotiq_arg2f_140"
            else (0.45, -0.18, 0.782)
        )
        error = math.dist(positions["handover_object"], destination)
        assert error < (
            0.04 if variant == "dual_franka_robotiq_arg2f_140" else 0.05
        ), state
        if variant == "dual_franka_robotiq_arg2f_140":
            assert poses["handover_object"][2][1] > 0.98, state
    elif task_name == "carton_stocking":
        assert (
            math.dist(positions["carton"][:2], (0.656938142745868, 0.01285806378570287))
            < 0.025
        ), state
        assert abs(positions["carton"][2] - 0.0618918780165142) < 0.01, state
        assert poses["carton"][2][2] > math.cos(math.pi / 4), state
        yaw = math.atan2(poses["carton"][1][0], poses["carton"][0][0])
        target_yaw = math.radians(-40.27074248457973)
        assert (
            abs(math.atan2(math.sin(yaw - target_yaw), math.cos(yaw - target_yaw)))
            < math.pi / 18
        ), state
    elif task_name == "repeated_pick_place":
        destination = (
            (0.60, 0.22, 0.925)
            if variant == "dexforce_w1_030_pika"
            else (-0.10, -0.05, 0.775)
        )
        assert math.dist(positions["cube"], destination) < 0.02, state
        assert poses["cube"][2][2] > math.cos(math.pi / 12), state
    elif task_name == "stack_blocks_two":
        separation = [a - b for a, b in zip(positions["block_2"], positions["block_1"])]
        assert abs(separation[0]) < 0.025, state
        assert abs(separation[1]) < 0.025, state
        assert abs(separation[2] - 0.05) < 0.012, state
    else:
        for uid, offset in (("block_1", -0.08), ("block_3", 0.08)):
            assert (
                abs(positions[uid][0] - positions["block_2"][0] - offset) < 0.035
            ), state
            assert abs(positions[uid][1] - positions["block_2"][1]) < 0.03, state


@pytest.mark.requires_sim
@pytest.mark.subprocess_sim
@pytest.mark.slow
@pytest.mark.parametrize(
    ("task_name", "variant", "seed"),
    [
        (task, variant, 0)
        for task in ("stack_blocks_two", "blocks_ranking_rgb")
        for variant in (
            "cobotmagic",
            "dual_ur5_dh_pgi_140_80",
            "tianji_marvin",
        )
    ]
    + [
        ("stack_blocks_two", "cobotmagic", 2),
        ("hand_over", "tianji_marvin", 0),
        ("hand_over", "dual_franka_robotiq_arg2f_140", 0),
        ("repeated_pick_place", "dexforce_w1_030_pika", 0),
        ("repeated_pick_place", "dual_franka_robotiq_arg2f_140", 0),
        ("repeated_pick_place", "dual_ur10_robotiq_arg2f_140", 0),
        ("repeated_pick_place", "dual_franka_robotiq_arg2f_140_gensim", 0),
        ("repeated_pick_place", "dual_ur10_robotiq_arg2f_140_gensim", 0),
        ("carton_stocking", "panda.rgbd", 0),
    ],
)
def test_production_expert_and_dynamic_replay_satisfy_physical_goal(
    task_name: str, variant: str, seed: int, tmp_path: Path
) -> None:
    """The shared Task Program expert and action replay reach the same physical goal."""
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            _RUN_EPISODE,
            str(Path(__file__).resolve()),
            task_name,
            str(seed),
            str(tmp_path),
            variant,
        ],
        cwd=_REPOSITORY_ROOT,
        capture_output=True,
        text=True,
        timeout=_SUBPROCESS_TIMEOUT_SECONDS,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    report = json.loads((tmp_path / "outcome.json").read_text(encoding="utf-8"))
    episode = report["episode"]
    assert episode["completed"] and episode["success"] == [True], episode
    segments = episode["segments"]
    assert (
        len(segments)
        == {
            "stack_blocks_two": 2,
            "blocks_ranking_rgb": 4,
            "hand_over": 1,
            "repeated_pick_place": 6,
            "carton_stocking": 3,
        }[task_name]
    )
    for segment in segments:
        assert segment["success"], segment
        validation = segment["metadata"]["validation"]
        assert validation["accepted_mask"] == [True], segment
        if not (task_name == "carton_stocking" and segment["name"] == "transport"):
            assert validation["validators"], segment
        for trace in validation["validators"]:
            assert (
                trace["result_mask"] == trace["result"]["accepted_mask"] == [True]
            ), trace
        for trace in segment["metadata"]["post_policies"]:
            assert trace["result_mask"] == [True], trace
            if "state" in trace["result"]:
                assert trace["result"]["state"]["settled_mask"] == [True], trace
            else:
                assert trace["result"]["accepted_mask"] == [True], trace
                assert min(trace["result"]["measurements"]["alignment"]) >= 0.98, trace
    _assert_physical_goal(task_name, report["expert_final"], variant)
    _assert_physical_goal(task_name, report["replay_final"], variant)
