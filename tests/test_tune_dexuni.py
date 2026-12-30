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

"""CPU checks for the DexUni trial driver and Revo1 replay contract."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS = _ROOT / ".agents/skills/tune-dexuni/scripts"
_ASSETS = _ROOT / "examples/sim/atomic_skill/assets"
_ADAPTERS = _ASSETS.parent / "tuning"
_PREFLIGHT = dict(solver="pure_vbd", two_way=False, dexsim="test")
_DIAG = {
    "solver_type": "dexuni",
    "kernel": "composed",
    "features": {"backend": "pure_vbd", "two_way_coupling_enabled": False},
    "dt": 0.01,
    "num_substeps": 1,
    "last_substep_dt": 0.01,
}


def test_dexuni_uses_the_authored_newton_variant_without_changing_the_cli_default(
    monkeypatch,
    tmp_path,
):
    monkeypatch.syspath_prepend(str(_SCRIPTS))
    from inspect_task import _inspect, _newton_config
    from embodichain.cli.task_program import _inspect_deployment

    path = (
        _ROOT
        / "extensions/src/embodichain/extensions/tasks/configs/tasks/manipulation/repeated_pick_place/task.franka.yaml"
    )
    assert _inspect_deployment(path)["physics"] == "default"
    summary = _inspect(str(path))
    config, env_owner_dir = _newton_config(path)
    assert summary["physics"] == config["physics"] == "newton"
    assert env_owner_dir == path.parent / "envs"
    assert (
        Path(summary["components"]["environment"]) == path.parent / "envs/newton.yaml"
    )

    nested = shutil.copytree(path.parent, tmp_path / "task") / path.name
    payload = yaml.safe_load(nested.read_text(encoding="utf-8"))
    payload["environment"] = {"variants": payload["environment"]}
    nested.write_text(yaml.safe_dump(payload), encoding="utf-8")
    report = _inspect_deployment(
        nested, selected_backend="newton", check_readiness=True
    )
    assert "--physics newton" in report["readiness"]["prepare_command"]


def test_pickup_resampling_checks_the_whole_recorded_batch(tmp_path, monkeypatch):
    import torch

    monkeypatch.syspath_prepend(str(_SCRIPTS))
    monkeypatch.syspath_prepend(str(_ADAPTERS))
    from pickup_trial import _grasps, _pickup_history, _recording
    from prepare_pickup import _select_fresh

    def pose_at(i):
        pose = np.eye(4)
        pose[0, 3] = i * 0.01
        return pose.tolist()

    rows = []
    for i in range(4):
        sample = dict(
            label_keys="cube",
            label_ids=i,
            success=True,
            reused=False,
            reference_poses=pose_at(0),
            selected_poses=pose_at(i),
            close_qpos=[0.01],
        )
        rows.append(dict(row_index=i, env_id=i, affordance_samples={"grasp": sample}))
    stages = [dict(skill_id="pick_up", rows=rows)]
    cfg = dict(
        skill="pickup",
        physics="newton",
        robot="ur5",
        gripper="so101",
        variants=4,
        expansion="affordance",
    )
    record = dict(
        status="executed",
        trajectory_path="/original/replay.pt",
        stages=stages,
        hold_durations={"1": 0.2},
    )
    manifest = dict(status="executed", config=cfg, replays=[record])
    (tmp_path / "expansion_manifest.json").write_text(json.dumps(manifest))
    positions = torch.zeros(4, 2, 1)
    dt = torch.ones(4, 1)
    payload = dict(
        stages=tuple(stages),
        env_ids=torch.arange(4),
        hold_durations=record["hold_durations"],
        planned_positions=positions,
        planned_dt=dt,
        positions=positions,
        velocities=positions,
        dt=dt,
    )
    torch.save(payload, tmp_path / "replay.pt")

    # Unscored siblings of the search and manual holdout overlap the new
    # recording by label and by pose respectively.
    grasps = _grasps(record)
    search = grasps[0] | {"label": "search", "pose": pose_at(-1)}
    manual = grasps[1] | {"label": "manual", "pose": pose_at(-2)}
    first = dict(
        affordance=search, recording_grasps=[search, grasps[0] | {"pose": pose_at(-3)}]
    )
    second = dict(
        affordance=manual, recording_grasps=[manual, grasps[1] | {"label": "other"}]
    )
    used = _pickup_history([first, second, first])
    assert len(used) == 4
    _select_fresh(tmp_path, used)
    assert json.loads((tmp_path / "fresh_grasps.json").read_text()) == {
        "2": grasps[2],
        "3": grasps[3],
    }

    # A different same-name PT must fail even when the selected row matches.
    rows[-1]["affordance_samples"]["grasp"]["label_ids"] = 99
    torch.save(payload, tmp_path / "replay.pt")
    with pytest.raises(ValueError, match="metadata disagree"):
        _recording(tmp_path, 0)


def test_pickup_rejects_ground_overlap_despite_final_lift_and_contact(
    tmp_path, monkeypatch
):
    monkeypatch.syspath_prepend(str(_SCRIPTS))
    monkeypatch.syspath_prepend(str(_ADAPTERS))
    from pickup_trial import _measure

    robot = SimpleNamespace(dof=2, get_joint_ids=lambda part: [int(part == "eef")])
    poses = np.stack([np.eye(4), np.eye(4)])
    joints = np.zeros((2, 2))
    for initial_height, expected in [(0.02, True), (0.005, False)]:
        # A 40 mm cube starts flush with the ground or 15 mm below it.
        poses[:, 2, 3] = [initial_height, 0.15]
        result = _measure(
            tmp_path,
            0.01,
            0,
            initial_height,
            robot,
            np.full(3, 0.04),
            poses,
            poses,
            joints,
            joints,
            joints,
            np.array([[1.0, 0, 0, 1, 0]] * 2),
        )
        assert result["height_pass"] and result["final_contacts"] == 1
        assert result["success"] is expected
        assert result["severe_overlap"] is not expected


def test_program_holdouts_exclude_each_prior_grasp_on_the_same_object_and_hand(
    monkeypatch,
):
    monkeypatch.syspath_prepend(str(_SCRIPTS))
    import run_trials

    def grasp(x_mm, entity_id="cube", hand="left_eef"):
        pose = np.eye(4)
        pose[0, 3] = x_mm / 1000
        return dict(
            skill="pick_up",
            endpoint="grasp",
            entity_id=entity_id,
            hand=hand,
            label=str(x_mm),
            pose=pose.tolist(),
        )

    search = [grasp(0), grasp(4), grasp(8, "cap"), grasp(12, hand="right_eef")]
    previous = [dict(fingerprint="search", program_grasps=search)]
    # A pose seen only on a different object or hand is still eligible.
    fresh = [grasp(8), grasp(12), grasp(0, "cap"), grasp(4, hand="right_eef")]
    first = dict(fingerprint="first", program_grasps=fresh)
    run_trials._check_distinct(first, previous, resampled=True)
    with pytest.raises(ValueError, match="Recorded Pick inputs changed"):
        run_trials._check_distinct(
            dict(first, recorded_picks=[{"unit_id": "new"}]), previous, resampled=True
        )
    previous.append(first)

    # Move a prior grasp to a different call and change its label or its pose.
    for reused in (search[1] | {"label": "other"}, grasp(16) | {"label": "12"}):
        poses = [reused, grasp(20), grasp(24, "cap"), grasp(28, hand="right_eef")]
        second = dict(fingerprint="second", program_grasps=poses)
        with pytest.raises(ValueError, match="Repeated Task Program grasp"):
            run_trials._check_distinct(second, previous, resampled=True)


@pytest.mark.parametrize(
    "message",
    [
        "nefc overflow - please increase njmax beyond 32",
        "Warning: Per-body rigid contact buffer overflowed 33 > 32.",
        "Warning: Narrow phase cache overflowed 33 > 32.",
        "Warning: Contact reduction hashtable insert failures 2.",
    ],
)
def test_solver_overflow_invalidates_a_clean_subprocess_exit(
    tmp_path, monkeypatch, message
):
    monkeypatch.syspath_prepend(str(_SCRIPTS))
    from run_trials import _run_script

    with pytest.raises(ValueError, match="Solver capacity overflow"):
        _run_script(tmp_path / "run.log", "-c", f"print({message!r})")


@pytest.mark.parametrize(
    "repeat, failed_baseline",
    [
        (dict(success=False, loss=0.1), False),
        (dict(success=True, loss=0.8), False),
        (None, False),
        (dict(success=True, loss=0.8), True),
    ],
)
def test_trial_selection_checks_repeats_and_qualifies_baselines(
    tmp_path, monkeypatch, repeat, failed_baseline
):
    monkeypatch.syspath_prepend(str(_SCRIPTS))
    import run_trials

    def adapter(_, directory):
        request = json.loads((directory / "request.json").read_text())
        backend = "pure_vbd" if request["case"] == "search" else "pure_mujoco"
        if request.get("preflight"):
            inside = dict(uid="box", status="inside", pieces=1, com_mm=[0, 0, 0])
            run_trials._write(
                directory / "collision.json",
                dict(_PREFLIGHT, solver=backend, bodies=[inside]),
            )
            return
        params = {"gain": 1, "damping": 0.1} | request["overrides"]
        params["damping"] = float(np.float32(params["damping"]))
        metrics = dict(success=True, loss={1: 1.0, 2: 0.1, 3: 0.2}[params["gain"]])
        if failed_baseline and not request["overrides"]:
            # Neither the search nor the holdout may use this slip as a bound.
            metrics.update(loss=0.0, success=False)
        if "damping" in request["overrides"] and request["case"] == "search":
            if repeat is None:
                raise ValueError("Failed before parameter readback")
            # One readback uses double precision for the same damping.
            params["damping"] = request["overrides"]["damping"]
            metrics = repeat
        run_trials._write(
            directory / "result.json",
            dict(
                solver_diagnostics=dict(
                    _DIAG, features=dict(_DIAG["features"], backend=backend)
                ),
                dexsim="test",
                parameters=params,
                metrics=dict(metrics, error=0.012),
                fingerprint=request["case"],
            ),
        )

    output = tmp_path / "out"
    args = [
        "run_trials.py",
        "--adapter",
        __file__,
        "--case",
        "search",
        "--holdout",
        "other",
        "--output",
        str(output),
    ]
    for candidate in ({"gain": 2}, {"gain": 3}, {"damping": 0.1, "gain": 2}):
        args.extend(["--candidate", json.dumps(candidate)])
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(run_trials, "_run_adapter", adapter)
    if repeat is None:
        with pytest.raises(SystemExit, match="Invalid trials"):
            run_trials._main()
        report = yaml.safe_load((output / "best_config.yaml").read_text())
        assert report == {"verdict": "Invalid trials", "overrides": {}}
        assert json.loads((output / "parameter_diff.json").read_text()) == {}
        assert not (output / "regression.csv").exists()
        return
    run_trials._main()
    with (output / "trials.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len([r for r in rows if r["name"] == "baseline"]) == 2
    assert all(float(r["error"]) == 0.012 and "trial_error" not in r for r in rows)
    report = yaml.safe_load((output / "best_config.yaml").read_text())
    assert report["verdict"] == "Holdout passed"
    assert report["overrides"] == {"gain": 3}


@pytest.mark.parametrize("mismatch", [False, True])
def test_adapter_supplies_holdouts_and_report_columns(tmp_path, monkeypatch, mismatch):
    monkeypatch.syspath_prepend(str(_SCRIPTS))
    import run_trials

    output = tmp_path / "out"
    inspected = []
    fresh = ["smooth", "rough"]

    def adapter(_, directory):
        request = json.loads((directory / "request.json").read_text())
        case = request["case"]
        if request.get("preflight"):
            inspected.append(case)
            body = dict(uid="box", status="inside", pieces=1, com_mm=[0, 0, 0])
            run_trials._write(
                directory / "collision.json", dict(_PREFLIGHT, bodies=[body])
            )
        elif request.get("resample"):
            assert request["overrides"] == {"gain": 2}
            assert request["reference"] == request["history"][0]
            assert [
                json.loads((Path(path) / "result.json").read_text())["surface"]
                for path in request["history"]
            ] == ["search", "manual"]
            run_trials._write(
                directory / "holdouts.json",
                [{"case": name, "expected": {"surface": name}} for name in fresh],
            )
        else:
            if case in fresh:
                assert inspected == ["search", "manual", *fresh]
            gain = request["overrides"].get("gain", 1)
            run_trials._write(
                directory / "result.json",
                dict(
                    dexsim="test",
                    solver_diagnostics=_DIAG,
                    parameters={"gain": gain},
                    fingerprint=case,
                    surface="wrong" if mismatch and case == "rough" else case,
                    resample=True,
                    metrics=dict(success=True, loss=1 / gain, peak_ground_overlap_m=0),
                    report=dict(
                        description="Measure settling time.",
                        columns={"Settling (ms)": f"{1000 / gain:.1f}"},
                    ),
                ),
            )

    monkeypatch.setattr(run_trials, "_run_adapter", adapter)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_trials.py",
            "--adapter",
            __file__,
            "--output",
            str(output),
            "--case",
            "search",
            "--holdout",
            "manual",
            "--repeats",
            "1",
            "--candidate",
            '{"gain":2}',
        ],
    )
    if mismatch:
        with pytest.raises(SystemExit, match="Holdout failed"):
            run_trials._main()
    else:
        run_trials._main()
    profile = yaml.safe_load((output / "best_config.yaml").read_text())
    assert profile["overrides"] == ({} if mismatch else {"gain": 2})
    report = (output / "report.md").read_text()
    assert "Measure settling time." in report and "| Settling (ms) |" in report
    assert "| 500.0 |" in report
    with (output / "regression.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    if mismatch:
        assert "planned holdout evidence" in rows[-1]["trial_error"]
    else:
        assert [(r["case"], r["name"]) for r in rows] == [
            (case, name)
            for case in ("manual", *fresh)
            for name in ("holdout-baseline", "holdout-candidate")
        ]


def test_custom_metrics_and_solver_clock_validation(monkeypatch):
    monkeypatch.syspath_prepend(str(_SCRIPTS))
    from run_trials import _validate

    result = dict(
        solver_diagnostics=_DIAG,
        dexsim="test",
        parameters={"gain": 1},
        metrics=dict(success=True, loss=0.1),
        fingerprint="case",
    )
    inspected = ("pure_vbd", False, "test")
    for key in ("trial", "wall_s", "trial_error", "overrides"):
        with pytest.raises(ValueError, match="Reserved trial fields"):
            _validate(
                dict(result, metrics=result["metrics"] | {key: 1}), None, {}, inspected
            )
    for clock in (
        dict(num_substeps=True),
        dict(num_substeps=1.0),
        dict(dt=True, last_substep_dt=1.0),
        dict(dt=1.0, last_substep_dt=True),
        dict(dt=float("inf"), last_substep_dt=float("inf")),
    ):
        with pytest.raises(ValueError, match="timestep"):
            _validate(
                dict(result, solver_diagnostics=_DIAG | clock), None, {}, inspected
            )


@pytest.mark.parametrize(
    "body",
    [
        dict(uid="tip", status="inside", pieces=True, com_mm=[0, 0, 0]),
        dict(uid="tip", status="inside", pieces=1, com_mm=[False, 0, 0]),
        dict(status="unresolved"),
        dict(uid="tip", status="unresolved", assets=[{}]),
    ],
)
def test_malformed_collision_evidence_still_writes_a_report(
    tmp_path, monkeypatch, body
):
    monkeypatch.syspath_prepend(str(_SCRIPTS))
    import run_trials

    def adapter(_, directory):
        run_trials._write(directory / "collision.json", dict(_PREFLIGHT, bodies=[body]))

    monkeypatch.setattr(run_trials, "_run_adapter", adapter)
    with pytest.raises(SystemExit, match="Incomplete collision inspection"):
        run_trials._preflight(tmp_path, ["case"], _ADAPTERS / "pickup_trial.py")
    assert "Stopped before tuning" in (tmp_path / "preflight.md").read_text()


def test_preflight_grades_the_combined_hull_offset_across_cases(tmp_path, monkeypatch):
    pytest.importorskip("trimesh")
    monkeypatch.syspath_prepend(str(_SCRIPTS))
    import collision_check
    import run_trials

    # The two pads span 20 x 40 x 40 mm. Their joint bounding box has a
    # 60 mm diagonal. Even the midpoint is 8 mm from the nearest pad.
    pads = []
    for x in (-0.009, 0.009):
        pose = np.eye(4)
        pose[0, 3] = x
        pads.append(
            SimpleNamespace(
                name=f"pad{len(pads)}",
                shape_type=SimpleNamespace(name="BOX"),
                half_extents=[0.001, 0.02, 0.02],
                local_pose=pose,
            )
        )

    def adapter(_, directory):
        case = json.loads((directory / "request.json").read_text())["case"]
        z = {"gap": 0, "small": 23, "limit": 26, "large": 27}[case]
        result = collision_check._classify(np.array([0, 0, z / 1000]), pads)
        row = dict(uid=case, pieces=2, com_mm=[0, 0, z], **result)
        run_trials._write(directory / "collision.json", dict(_PREFLIGHT, bodies=[row]))

    monkeypatch.setattr(run_trials, "_run_adapter", adapter)
    script = _ADAPTERS / "pickup_trial.py"
    run_trials._preflight(tmp_path, ["gap", "small"], script)
    report = (tmp_path / "preflight.md").read_text()
    assert "gap · warning" in report and "outside_hull · warning" in report
    assert "5.00%" in report and "Stopped" not in report

    for case in ("limit", "large"):
        root = tmp_path / case
        root.mkdir()
        with pytest.raises(SystemExit, match="Stopped before tuning"):
            run_trials._preflight(root, ["gap", case], script)
        report = (root / "preflight.md").read_text()
        assert "gap · warning" in report and "outside_hull · block" in report


def test_collision_report_follows_selected_attachment_and_versioned_mesh(
    tmp_path, monkeypatch
):
    import embodichain.data

    monkeypatch.syspath_prepend(str(_SCRIPTS))
    from _collision_sources import _sources
    from run_trials import _collision_findings

    mesh = tmp_path / "extract/ToolV4/pad.stl"
    mesh.parent.mkdir(parents=True)
    mesh.touch()
    fragment = tmp_path / "gripper.urdf"
    fragment.write_text("""<robot name="gripper">
      <link name="mount"/><link name="tip"><collision><geometry>
        <mesh filename="asset://Tool/pad.stl"/>
      </geometry></collision></link><link name="unused"/>
      <joint name="pad" type="fixed"><parent link="mount"/><child link="tip"/></joint>
    </robot>""")
    files = {"Tool/gripper.urdf": str(fragment), "Tool/pad.stl": str(mesh)}
    monkeypatch.setattr(embodichain.data, "get_data_path", files.__getitem__)
    # The simulation's temporary assembly has already been removed.
    generated = tmp_path / "embodichain-urdf-test/robot.urdf"
    cfg = SimpleNamespace(
        fpath=generated,
        urdf_attachments=[dict(file_path="Tool/gripper.urdf", root_links=["mount"])],
    )
    sources = _sources(cfg, "tip", [])
    assert sources["files"] == [str(fragment), str(mesh), str(generated)]
    assert str(fragment) not in _sources(cfg, "unused", [])["files"]
    row = dict(sources, uid="robot", link="tip", status="unresolved", severity="block")
    assert f"Generated file `{generated}`" in "\n".join(_collision_findings([row]))


def test_missing_finger_stops_preflight_but_fixed_frame_is_exempt(
    tmp_path, monkeypatch
):
    pytest.importorskip("trimesh")
    monkeypatch.syspath_prepend(str(_SCRIPTS))
    import collision_check
    import run_trials

    urdf = tmp_path / "hand.urdf"
    urdf.write_text("""<robot name="hand">
      <link name="palm"/><link name="tip"/><link name="frame"/>
      <link name="pad"><collision><geometry><sphere radius="0.01"/></geometry></collision></link>
      <joint name="bend" type="revolute"><parent link="palm"/><child link="tip"/></joint>
      <joint name="mount" type="fixed"><parent link="palm"/><child link="frame"/></joint>
      <joint name="attach" type="fixed"><parent link="tip"/><child link="pad"/></joint>
    </robot>""")
    box = SimpleNamespace(
        shape_type=SimpleNamespace(name="BOX"),
        half_extents=[0.01] * 3,
        local_pose=np.eye(4),
    )
    links = ["palm", "tip", "frame", "pad"]
    body = SimpleNamespace(com_position=[0, 0, 0])
    robot = SimpleNamespace(
        cfg=SimpleNamespace(fpath=urdf),
        link_names=links,
        get_newton_link_properties=lambda: [body] * len(links),
        get_link_collision_shapes=lambda name: [box] if name == "palm" else [],
    )
    sim = SimpleNamespace(
        is_newton_backend=True,
        sim_config=SimpleNamespace(num_envs=1),
        spawn_result=SimpleNamespace(get_solver_diagnostics=lambda **kwargs: _DIAG),
        get_robot_uid_list=lambda: ["hand"],
        get_robot=lambda uid: robot,
        get_articulation_uid_list=list,
        get_articulation=None,
        get_rigid_object_uid_list=list,
        get_rigid_object_group_uid_list=list,
    )
    monkeypatch.setattr(
        run_trials,
        "_run_adapter",
        lambda _, path: collision_check._inspect_scene(sim, path, []),
    )
    with pytest.raises(SystemExit, match="Stopped before tuning"):
        run_trials._preflight(tmp_path, ["case"], _ADAPTERS / "revo1_trial.py")
    report = (tmp_path / "preflight.md").read_text()
    assert "hand/tip" in report and "hand/pad" in report and str(urdf) in report
    assert "hand/frame" not in report


def test_revo1_solver_fraction_limits_and_fixed_effort(monkeypatch):
    from examples.sim.atomic_skill import revo1_qpos

    # Construct the solver options without loading robot assets.
    hand = SimpleNamespace(fpath="hand.urdf", control_parts={})
    monkeypatch.setattr(revo1_qpos.BrainCoRevo1Cfg, "from_dict", lambda _: hand)
    monkeypatch.setattr(revo1_qpos.URRobotCfg, "from_dict", lambda _: None)
    data = dict(joint_names=np.array([]), q0=np.array([]))
    for key in (
        "coupling_options.proxy_relaxation",
        "vbd_options.rigid_avbd_contact_alpha",
    ):
        group, name = key.split(".")
        for value in (0.0, 1.0):
            physics, _ = revo1_qpos._configs(data, {key: value})
            assert physics.solver_cfg[group][name] == value
        for value in (-0.001, 1.001):
            with pytest.raises(ValueError, match="Invalid"):
                revo1_qpos._configs(data, {key: value})
    with pytest.raises(ValueError, match="Unsupported override eef.max_effort"):
        revo1_qpos._configs(data, {"eef.max_effort": 0.5})


def test_revo1_contact_requires_nonpositive_distance_on_a_current_object_pair():
    import torch
    from examples.sim.atomic_skill.revo1_qpos import _object_contacts

    # Robot self-contact, a positive gap, exact touch, penetration, stale row.
    report = SimpleNamespace(
        actor_ids=torch.tensor([[1, 2], [1, 3], [3, 1], [2, 3], [3, 2]]),
        distance=torch.tensor([-0.01, 0.002, 0.0, -0.0005, -0.1]),
        count_device=torch.tensor([2]),
    )
    rows = torch.arange(5)
    candidates, contacts, distance = _object_contacts(report, rows, 3)
    assert (candidates, contacts) == (1, 0)
    assert distance.item() == pytest.approx(0.002)
    report.count_device.fill_(4)
    candidates, contacts, distance = _object_contacts(report, rows, 3)
    assert (candidates, contacts) == (3, 2)
    assert distance.item() == pytest.approx(-0.0005)


def test_revo1_holdout_identity_follows_executed_commands(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(_SCRIPTS))
    monkeypatch.syspath_prepend(str(_ADAPTERS))
    from revo1_trial import _recording_identity
    from run_trials import _check_distinct, _validate

    path = _ASSETS / "grasp155.npz"
    with np.load(path) as source:
        data = dict(source)
    original = _recording_identity(path, data, 288)
    assert original["grasp"] == "155"

    # Reverse command columns, expand holds into ticks and renumber the mesh.
    ticks = data["steps"].astype(np.int64)
    copy = dict(
        data,
        candidate_id=999,
        driven_joint_ids=data["driven_joint_ids"][::-1],
        targets=np.repeat(data["targets"][:, ::-1], ticks, axis=0).astype(np.float64),
        steps=np.ones(ticks.sum(), dtype=np.int64),
        vertices=data["vertices"][::-1].astype(np.float64),
        triangles=len(data["vertices"]) - 1 - data["triangles"][::-1],
    )
    alias = _recording_identity(tmp_path / "copy.npz", copy, int(ticks[:288].sum()))
    assert alias["frozen_inputs"] == original["frozen_inputs"]
    with pytest.raises(ValueError, match="Repeated holdout"):
        _check_distinct(alias, [original])

    # Shifting the scoring window neither creates a holdout nor preserves a trial.
    shifted = _recording_identity(tmp_path / "copy.npz", data, 289)
    with pytest.raises(ValueError, match="Repeated holdout"):
        _check_distinct(shifted, [original])
    baseline = dict(
        original,
        dexsim="test",
        solver_diagnostics=_DIAG,
        metrics=dict(success=True, loss=0),
        parameters={},
    )
    with pytest.raises(ValueError, match="frozen inputs changed"):
        _validate(
            dict(baseline, frozen_inputs=shifted["frozen_inputs"]),
            baseline,
            {},
            ("pure_vbd", False, "test"),
        )

    # A different timing in an unrelated file named grasp155.npz has no built-in ID.
    ticks[0] += 1
    changed = _recording_identity(tmp_path / path.name, dict(data, steps=ticks), 288)
    _check_distinct(changed, [original])


def test_revo1_trial_is_relative_to_the_recording_but_standalone_yaml_replaces_it(
    tmp_path,
):
    from examples.sim.atomic_skill.revo1_qpos import _load_overrides

    path = tmp_path / "best_config.yaml"
    delta = {"vbd_options.iterations": 20, "eef.damping": 0.15}
    path.write_text(yaml.safe_dump({"verdict": "Holdout passed", "overrides": delta}))
    tuned = yaml.safe_load((_ASSETS / "revo1_cylinder_134_155.yaml").read_text())[
        "overrides"
    ]
    for grasp in ("grasp134.npz", "grasp155.npz"):
        assert _load_overrides(_ASSETS / grasp, path) == tuned | delta
    assert _load_overrides(tmp_path / "grasp155.npz", path) == delta
    path.write_text(yaml.safe_dump({"overrides": delta}))
    assert _load_overrides(_ASSETS / "grasp155.npz", path) == delta


@pytest.mark.parametrize(
    ("parallel", "code"),
    [(False, "planning_wall_budget_exhausted"), (True, "final_velocity_limit")],
)
def test_planning_failure_invalidates_physical_trial(monkeypatch, parallel, code):
    monkeypatch.syspath_prepend(str(_SCRIPTS))
    from task_trial import _check_planning

    event = dict(kind="skill_planning_failed", failure_code=code)
    result = dict(events=[event])
    runtime = dict(branches={"arm": result}) if parallel else result
    segment = dict(name="place", success=False, metadata={"runtime": runtime})
    with pytest.raises(RuntimeError, match="Planning failed in place"):
        _check_planning({"segments": [segment], "truncated": [False]})

    result.update(events=[], failures=[dict(phase="preparation")])
    with pytest.raises(RuntimeError, match="Preparation failed in place"):
        _check_planning({"segments": [segment], "truncated": [False]})

    # A physical effect failure is a valid negative measurement.
    result.update(
        events=[dict(kind="effect_verification_failed")],
        failures=[dict(phase="execution")],
    )
    _check_planning({"segments": [segment], "truncated": [False]})
    with pytest.raises(RuntimeError, match="Truncated episode"):
        _check_planning({"segments": [segment], "truncated": [False, True]})


def test_cylinder_containment_uses_native_dimensions(monkeypatch):
    newton = pytest.importorskip("newton")
    pytest.importorskip("trimesh")
    monkeypatch.syspath_prepend(str(_SCRIPTS))
    from collision_check import _classify
    from embodichain.lab.sim.objects.backends.collision import _from_newton_shapes

    model = SimpleNamespace(
        shape_type=[int(newton.GeoType.CYLINDER)],
        shape_flags=[int(newton.ShapeFlags.COLLIDE_SHAPES)],
        shape_scale=[[0.05, 0.1, 0]],
        shape_transform=[[0, 0, 0, 0, 0, 0, 1]],
    )
    shapes = _from_newton_shapes(model, [0])
    assert shapes[0].shape_type.name == "CONVEX"
    assert float(shapes[0].vertices[:, 0].max()) > 0.05001
    assert _classify(np.array([0.05, 0, 0]), shapes)["status"] == "inside"
    for point, offset in [([0.05001, 0, 0], 0.01), ([0.05003, 0, 0.10004], 0.05)]:
        result = _classify(np.array(point), shapes)
        assert result["status"] == "outside_hull"
        assert result["distance_mm"] == pytest.approx(offset, abs=2e-6)


def test_mesh_com_inside_overlapping_shells_but_outside_a_hollow_solid(monkeypatch):
    trimesh = pytest.importorskip("trimesh")
    monkeypatch.syspath_prepend(str(_SCRIPTS))
    from collision_check import _classify

    def at_origin(*shells):
        mesh = trimesh.util.concatenate(shells)
        shape = SimpleNamespace(
            name="shells",
            shape_type=SimpleNamespace(name="MESH"),
            vertices=mesh.vertices,
            triangles=mesh.faces,
            local_pose=np.eye(4),
        )
        return _classify(np.zeros(3), [shape])

    box = trimesh.creation.box(extents=[0.2] * 3)
    other = box.copy().apply_translation([0.05, 0, 0])
    assert at_origin(box, other)["status"] == "inside"
    cavity = box.copy().apply_scale(0.5)
    cavity.invert()
    result = at_origin(box, cavity)
    assert result["status"] == "gap"
    assert result["distance_mm"] == pytest.approx(50.0)


@pytest.mark.parametrize("kind", ["CONVEX", "MESH"])
def test_small_face_projection_respects_micron_tolerance(monkeypatch, kind):
    trimesh = pytest.importorskip("trimesh")
    monkeypatch.syspath_prepend(str(_SCRIPTS))
    from collision_check import _classify, _piece

    cube = trimesh.creation.box(extents=[0.001] * 3)
    shape = SimpleNamespace(
        shape_type=SimpleNamespace(name=kind),
        vertices=cube.vertices,
        triangles=cube.faces,
        local_pose=np.eye(4),
    )
    point = np.array([0.0005005, 0.00018, -0.00012])
    assert _piece(shape, point)[0] == pytest.approx(0.5e-6)
    assert _classify(point, [shape])["status"] == "inside"


@pytest.mark.parametrize(
    "evidence, stopped_before_trial",
    [
        ({"solver": "unknown"}, True),
        ({"two_way": 0}, True),
        ({"dexsim": ""}, True),
        ({"solver": "pure_mujoco"}, False),
        ({"solver": "coupled", "two_way": True}, False),
        ({"dexsim": "different"}, False),
    ],
)
def test_preflight_solver_evidence_cannot_be_replaced_by_the_baseline(
    tmp_path, monkeypatch, evidence, stopped_before_trial
):
    monkeypatch.syspath_prepend(str(_SCRIPTS))
    import run_trials

    def adapter(_, directory):
        if json.loads((directory / "request.json").read_text()).get("preflight"):
            body = dict(uid="box", status="inside", pieces=1, com_mm=[0, 0, 0])
            run_trials._write(
                directory / "collision.json", dict(_PREFLIGHT, bodies=[body]) | evidence
            )
            return
        diag = (
            dict(
                _DIAG, features=dict(backend="coupled", two_way_coupling_enabled=False)
            )
            if evidence.get("two_way")
            else _DIAG
        )
        run_trials._write(
            directory / "result.json",
            dict(
                solver_diagnostics=diag,
                dexsim="test",
                parameters={"gain": 1},
                fingerprint="case",
                metrics=dict(success=True, loss=1),
            ),
        )

    out = tmp_path / "out"
    monkeypatch.setattr(run_trials, "_run_adapter", adapter)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_trials.py",
            "--adapter",
            __file__,
            "--case",
            "case",
            "--output",
            str(out),
        ],
    )
    with pytest.raises(
        SystemExit,
        match=(
            "Stopped before tuning" if stopped_before_trial else "Incomplete baseline"
        ),
    ):
        run_trials._main()
    assert (out / "000").exists() != stopped_before_trial
    if not stopped_before_trial:
        assert "differs from preflight" in (out / "trials.csv").read_text()
    assert not (out / "best_config.yaml").exists()


def _grasp_binding(*slots: str):
    from embodichain.lab.sim.atomic_skills.bindings import (
        EndpointBinding,
        JointPositionTarget,
        SkillBinding,
    )

    return SkillBinding(
        owner_id="test",
        endpoints=tuple(
            EndpointBinding(
                slot_id=slot,
                endpoint_id=kind,
                resource_id=slot,
                adapter_id="robot",
                target=JointPositionTarget(f"{slot}_{kind}", (2 * index + offset,)),
            )
            for index, slot in enumerate(slots)
            for offset, kind in enumerate(("motion", "grasp"))
        ),
    )


def test_grasp_identity_follows_the_executing_arm_or_named_slot(monkeypatch):
    monkeypatch.syspath_prepend(str(_SCRIPTS))
    from task_trial import _grasp_endpoint

    binding = _grasp_binding("left", "right")
    swapped = _grasp_endpoint(binding, "pickup_grasp", "right_motion")
    assert swapped.target.target_id == "right_grasp"
    assert _grasp_endpoint(binding, "left").target.target_id == "left_grasp"
    with pytest.raises(ValueError, match="unique grasp endpoint"):
        _grasp_endpoint(binding, "pickup_grasp")


def test_recorded_pick_does_not_consume_a_sampled_branch(monkeypatch):
    from dataclasses import make_dataclass
    import torch
    from embodichain.lab.sim.atomic_skills import AtomicSkillEngine, _grasp_selection

    monkeypatch.syspath_prepend(str(_SCRIPTS))
    from task_trial import _record_grasps

    request = SimpleNamespace(
        skill_id="pick_up",
        binding=_grasp_binding("tool"),
        goal=SimpleNamespace(semantics=SimpleNamespace(entity_id="cube")),
    )
    context = make_dataclass("Context", ["affordance_sampling"])(None)
    engine = SimpleNamespace(grasp_pose_generators={})
    selected, recorded = [], []
    trajectory = SimpleNamespace(
        positions=torch.zeros(1, 2, 2), dt=torch.tensor([[0.0, 0.1]])
    )
    provenance = dict(
        source_id="src",
        source_revision="r",
        unit_id="u",
        authority="qpos",
        prototype_sha256="a" * 64,
        gripper_mode="recorded",
        affordance_sample=None,
    )
    labels = dict(
        grasp=dict(
            success=[True],
            reused=[False],
            label_keys=["cube"],
            label_ids=[2],
            reference_poses=[np.eye(4).tolist()],
            selected_poses=[np.eye(4).tolist()],
            close_qpos=[[0.1]],
        )
    )

    def plan(_, request, current, *, nominal_source=None):
        if nominal_source is not None:
            assert current is context
            diagnostics = SimpleNamespace(
                backend="external_nominal", metadata=provenance
            )
        else:
            assert current.affordance_sampling.branch_override == 2
            diagnostics = SimpleNamespace(metadata=dict(affordance_sample=labels))
        return SimpleNamespace(
            diagnostics=diagnostics,
            plan_success=torch.tensor([True]),
            joint_trajectory=trajectory,
        )

    monkeypatch.setattr(AtomicSkillEngine, "_plan_request", plan)
    monkeypatch.setattr(
        _grasp_selection, "_grasp_label_inputs", lambda *a, **kw: [True]
    )
    with _record_grasps(selected, recorded, branch=2, seed=7):
        AtomicSkillEngine._plan_request(
            engine, request, context, nominal_source=object()
        )
        assert not selected and recorded[0]["prototype_sha256"] == "a" * 64
        trajectory.dt[0, 1] += 0.01
        AtomicSkillEngine._plan_request(
            engine, request, context, nominal_source=object()
        )
        assert recorded[0]["command_sha256"] != recorded[1]["command_sha256"]
        AtomicSkillEngine._plan_request(engine, request, context)
        assert len(selected) == 1 and selected[0]["entity_id"] == "cube"
        assert selected[0]["hand"] == recorded[0]["hand"] == "tool_grasp"
        labels.clear()
        with pytest.raises(ValueError, match="Missing physical grasp selection"):
            AtomicSkillEngine._plan_request(engine, request, context)


def test_refined_external_pick_freezes_the_selected_grasp_and_resamples(monkeypatch):
    from dataclasses import make_dataclass
    import torch
    from embodichain.lab.sim.atomic_skills import AtomicSkillEngine

    monkeypatch.syspath_prepend(str(_SCRIPTS))
    from task_trial import _record_grasps
    from run_trials import _validate, _check_distinct

    request = SimpleNamespace(
        skill_id="pick_up",
        binding=_grasp_binding("tool"),
        goal=SimpleNamespace(
            semantics=SimpleNamespace(entity_id="cube"), grasp_xpos=None
        ),
        skill_options=SimpleNamespace(fixed_object_to_eef=None),
    )
    context = make_dataclass("Context", ["affordance_sampling"])(None)
    source = SimpleNamespace(refinement=object())

    def plan(_, request, current, *, nominal_source):
        assert nominal_source is source
        index = (
            current.affordance_sampling.branch_override
            if current.affordance_sampling
            else 0
        )
        pose = torch.eye(4)[None]
        pose[0, 0, 3] = 0.005 * index
        held = SimpleNamespace(object_to_eef=pose, grasp_qpos=torch.tensor([[0.01]]))
        metadata = dict(
            source_id="src",
            source_revision="r",
            unit_id="u",
            authority="eef_pose",
            prototype_sha256="a" * 64,
            gripper_mode="semantic",
            refinement=dict(
                anchor_origin="affordance_mesh",
                candidate_index=index,
                label_key="cube",
                label_id=10 + index,
            ),
        )
        return SimpleNamespace(
            diagnostics=SimpleNamespace(backend="external_nominal", metadata=metadata),
            plan_success=torch.tensor([True]),
            expected_effects=SimpleNamespace(held_object_updates={"tool_grasp": held}),
        )

    monkeypatch.setattr(AtomicSkillEngine, "_plan_request", plan)
    trials = []
    for branch in (0, 1, 2):
        selected, recorded = [], []
        with _record_grasps(selected, recorded, branch=branch, seed=7):
            AtomicSkillEngine._plan_request(
                object(), request, context, nominal_source=source
            )
        assert selected[0]["label"] == f"cube:{10 + branch}:None"
        assert selected[0]["candidate_index"] == branch
        assert selected[0]["pose"][0][3] == pytest.approx(0.005 * branch)
        assert selected[0]["close_qpos"] == pytest.approx([0.01])
        result = dict(
            solver_diagnostics=_DIAG,
            dexsim="test",
            parameters={},
            metrics=dict(success=True, loss=0.1),
            fingerprint=str(branch),
            recorded_picks=recorded,
            program_grasps=selected,
        )
        if branch:
            _check_distinct(result, trials, resampled=True)
        trials.append(result)

    baseline = trials[0]
    grasp = baseline["program_grasps"][0]
    for change in (
        dict(label="other:10:None"),
        dict(candidate_index=1),
        dict(pose=trials[1]["program_grasps"][0]["pose"]),
        dict(close_qpos=[0.02]),
    ):
        changed = dict(baseline, program_grasps=[grasp | change])
        with pytest.raises(
            ValueError, match="grasp identity, pose or closing command changed"
        ):
            _validate(changed, baseline, {}, ("pure_vbd", False, "test"))
