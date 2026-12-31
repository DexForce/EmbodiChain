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

"""CPU-only contracts for concurrent grasp benchmark processes."""

from __future__ import annotations

import json
import multiprocessing
import os
from itertools import accumulate
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from embodichain.extensions.benchmarks.grasp_pose_generator import cli


def _simulate_worker_exit(spec, method, source, root, out, args):
    name = spec["object"]
    assert os.getpid() != args.parent_pid
    args.events.append((name, args.retry, "start"))
    if name == "cup":
        if not args.retry:
            assert args.peer_started.wait(timeout=15)
            args.events.append((name, args.retry, "exit"))
            os._exit(1)  # Simulate an abrupt native solver failure.
        args.retry_started.set()
    elif name == "book":
        args.peer_started.set()
        assert args.retry_started.wait(timeout=15)
    args.events.append((name, args.retry, "exit"))
    return dict(spec, finished=True, trials=[], count=0)


def test_native_worker_exit_only_retries_its_own_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli, "_run_case", _simulate_worker_exit)
    jobs = [
        (dict(object=name, category="test", gripper=hand), "antipodal", None)
        for name, hand in [("cup", "A"), ("book", "B"), ("spoon", "A")]
    ]
    with multiprocessing.get_context("spawn").Manager() as manager:
        args = SimpleNamespace(
            output=tmp_path,
            workers=2,
            resume=False,
            parent_pid=os.getpid(),
            events=manager.list(),
            peer_started=manager.Event(),
            retry_started=manager.Event(),
        )
        cases = list(cli._run_individual(jobs, tmp_path, args, None))
        events = list(args.events)
    assert max(accumulate(1 if event == "start" else -1 for _, _, event in events)) == 2
    assert sorted(
        (name, retry) for name, retry, event in events if event == "start"
    ) == [
        ("book", False),
        ("cup", False),
        ("cup", True),
        ("spoon", False),
    ]
    assert sorted((c["object"], c["gripper"], c["finished"]) for c in cases) == [
        ("book", "B", True),
        ("cup", "A", True),
        ("spoon", "A", True),
    ]


def test_worker_applies_pair_capacity_to_each_native_scene(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import dexsim
    from embodichain.lab.sim.affordance.grasp import grasp_validation

    configure = Mock()
    monkeypatch.setattr(dexsim, "set_physics_gpu_memory_config", configure)
    validator = Mock()
    scene = validator.sim.get_physics_scene.return_value
    snapshots = []

    def create(**kwargs):
        # World construction snapshots the current process settings. The
        # subsequent backend activation installs defaults for the next World.
        capacity = (
            configure.call_args.kwargs["found_lost_pairs_capacity"]
            if configure.called
            else None
        )
        snapshots.append(capacity)
        desc = {"gpuDynamicsConfig": {"foundLostPairsCapacity": capacity}}
        scene.dump_scene_config.return_value = json.dumps(
            {"scene_desc": {"PxSceneDesc": desc}}
        )
        configure.reset_mock()
        return validator

    monkeypatch.setattr(grasp_validation, "GraspValidator", create)
    cli._make_validator({}, num_envs=1, pair_capacity=None)
    scene.dump_scene_config.assert_not_called()
    for arenas in (1, 256):
        cli._make_validator({}, num_envs=arenas, pair_capacity=262144)
    assert snapshots == [None, 262144, 262144]
    monkeypatch.setattr(dexsim, "set_physics_gpu_memory_config", lambda **kwargs: None)
    with pytest.raises(RuntimeError):
        cli._make_validator({}, num_envs=1, pair_capacity=262144)
    validator.close.assert_called_once_with()


def test_resume_keeps_long_protocol_separate_from_short_protocol_and_limits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # This v9 key was produced by the default 1.2 s shake and 3 s hold.
    # Fix dependency versions and catalog data so the filename is portable.
    name = "af6973da3c9fe978907dd4c6325fb111bcf9ef78bb7b638b12bc626130e67bb0"
    previous = dict(finished=True, trial_id_prefix=name, count=0, trials=[])
    (tmp_path / (name + ".json")).write_text(json.dumps(previous))
    spec = dict(
        object="block",
        category="blocks",
        gripper="FrankaPandaHand",
        seed=0,
        placement="default",
        rigid={"uid": "target"},
    )
    args = SimpleNamespace(
        command="run",
        physics="default",
        num_envs=256,
        candidate_limit=256,
        physx_found_lost_pairs_capacity=None,
        resume=True,
        headless=True,
    )
    monkeypatch.setattr(cli, "version", Mock(return_value="fixture"))
    monkeypatch.setattr(cli, "resolve_gripper_defaults", Mock(return_value={}))
    evaluate = Mock(wraps=cli._evaluate_case)
    monkeypatch.setattr(cli, "_evaluate_case", evaluate)

    def run():
        return cli._run_case(spec, "external", [], tmp_path, tmp_path, args)

    # A v10 PhysX run with the old four-substep default cannot be resumed.
    four_steps = "278a1ae8ebb06223b34dadc12802fad59458d4d61d9df4ff38059160da30734f"
    (tmp_path / (four_steps + ".json")).write_text(json.dumps(dict(finished=True)))
    current = run()
    assert current["finished"]
    assert current["trial_id_prefix"] != four_steps
    assert current["protocol"]["solver_substeps"] == 32
    assert current["provenance"]["solver_substeps"] == 32
    assert current["protocol"]["leg_s"] == 0.2
    assert current["protocol"]["hold_s"] == 0.4
    assert run() == current
    evaluate.assert_called_once()
    assert json.loads((tmp_path / (name + ".json")).read_text()) == previous
    args.physx_found_lost_pairs_capacity = 262144
    tuned = run()
    assert tuned["trial_id_prefix"] != current["trial_id_prefix"]
    assert tuned["provenance"]["physx_found_lost_pairs_capacity"] == 262144
    assert tuned["protocol"]["physx_found_lost_pairs_capacity"] == 262144
    args.physx_found_lost_pairs_capacity = None
    args.candidate_limit = 512
    wider = run()
    assert wider["trial_id_prefix"] != current["trial_id_prefix"]
    assert wider["protocol"]["candidate_limit"] == 512

    # Old DexUni checkpoints used authored shapes or VisACD with two-way coupling.
    authored = "183b8c57cc9b494fb1d669b775a21ccc943c211ef02911d8d081ab009c6dc91f"
    two_way = "9f9cc70d112690caa32fb541c8220f27fac583b8ebd187dc352bc15876196a50"
    auto_sixteen = "0347c8abec4b6592e494b4e8624ab4760f5c38f6a6d8ca53090e6800d8611af6"
    for key in (authored, two_way, auto_sixteen):
        (tmp_path / (key + ".json")).write_text(json.dumps(dict(finished=True)))
    args.physics = "newton"
    args.candidate_limit = 256
    with monkeypatch.context() as legacy:
        legacy.setattr(cli, "MAX_HULLS", 32)
        previous_limit = run()["trial_id_prefix"]
    rebuilt = run()
    assert rebuilt["trial_id_prefix"] not in (
        authored,
        two_way,
        auto_sixteen,
        previous_limit,
    )
    assert rebuilt["protocol"]["hand_collision_filter"] == "negative_group"
    assert rebuilt["protocol"]["mujoco_multiccd"] is True
    assert rebuilt["protocol"]["support_geometry"] == "plane"
    assert rebuilt["protocol"]["coupling"] == "auto"
    assert rebuilt["protocol"]["target_mesh_collision"] == {
        "source": "semantic_shape_or_visual_mesh",
        "algorithm": "visacd",
        "max_hulls": 16,
    }
    assert run() == rebuilt

    # A completed case from before hand-specific tuning must be recomputed.
    suite, _, _ = cli._load_suite(Path(cli.__file__).with_name("suite.yaml"))
    for gripper, settings in suite["grippers"].items():
        if "dexuni" not in settings:
            continue
        spec["gripper"] = gripper
        spec["dexuni"] = {
            "solver_substeps": 4,
            "pad_solref": None,
            "pad_condim": None,
            "pad_mu_torsional": None,
            "finger_mass_props": None,
            "link_masses_kg": {},
            "collision_link_mass_scale": 1,
            "stiffness": None,
            "damping": None,
            "max_effort": None,
        }
        old = run()
        del spec["dexuni"]
        assert old["protocol"]["solver_substeps"] == 4
        tuned = run()
        assert tuned["trial_id_prefix"] != old["trial_id_prefix"]
        checkpoint = json.loads(
            (tmp_path / (tuned["trial_id_prefix"] + ".json")).read_text()
        )
        for metadata in (checkpoint["protocol"], checkpoint["provenance"]):
            for field, value in settings["dexuni"].items():
                assert metadata[field] == value
            assert "gripper_overrides" not in metadata
        evaluate.reset_mock()
        assert run() == checkpoint
        evaluate.assert_not_called()


@pytest.mark.parametrize(
    "options",
    [
        ["--candidate-limit", "0"],
        ["--preload-ratio", "nan"],
        ["--physx-found-lost-pairs-capacity", "0", "--physics", "default"],
        ["--physx-found-lost-pairs-capacity", str(2**32), "--physics", "default"],
        ["--physx-found-lost-pairs-capacity", "262144"],
    ],
)
def test_cli_rejects_invalid_limits(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], options: list[str]
) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(
            [
                "run",
                "--suite",
                str(tmp_path / "unused.yaml"),
                "--output",
                str(tmp_path),
                *options,
            ]
        )
    assert exc.value.code == 2
    assert options[0] in capsys.readouterr().err.split("error:")[-1]
