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

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS = _ROOT / ".agents/skills/tune-dexuni/scripts"
_ASSETS = _ROOT / "examples/sim/atomic_skill/assets"
_DIAG = {
    "solver_type": "dexuni",
    "kernel": "composed",
    "features": {"backend": "pure_vbd", "two_way_coupling_enabled": False},
    "dt": 0.01,
    "num_substeps": 1,
    "last_substep_dt": 0.01,
}


def test_pickup_resampling_checks_the_whole_recorded_batch(tmp_path, monkeypatch):
    import torch

    monkeypatch.syspath_prepend(str(_SCRIPTS))
    from pickup_trial import _grasps, _recording
    from prepare_pickup import _select_fresh
    from run_trials import _pickup_history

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
    run_trials._check_distinct(first, previous, search)
    previous.append(first)

    # Move a prior grasp to a different call and change its label or its pose.
    for reused in (search[1] | {"label": "other"}, grasp(16) | {"label": "12"}):
        poses = [reused, grasp(20), grasp(24, "cap"), grasp(28, hand="right_eef")]
        second = dict(fingerprint="second", program_grasps=poses)
        with pytest.raises(ValueError, match="Repeated Task Program grasp"):
            run_trials._check_distinct(second, previous, search)


@pytest.mark.parametrize(
    "repeat", [dict(success=False, loss=0.1), dict(success=True, loss=0.8), None]
)
def test_repeated_setting_cannot_hide_a_failed_or_worse_trial(
    tmp_path, monkeypatch, repeat
):
    monkeypatch.syspath_prepend(str(_SCRIPTS))
    import run_trials

    def adapter(_, directory):
        request = json.loads((directory / "request.json").read_text())
        if request.get("preflight"):
            inside = dict(uid="box", status="inside", pieces=1, com_mm=[0, 0, 0])
            run_trials._write(directory / "collision.json", {"bodies": [inside]})
            return
        params = {"gain": 1, "damping": 0.1} | request["overrides"]
        params["damping"] = float(np.float32(params["damping"]))
        metrics = dict(success=True, loss={1: 1.0, 2: 0.1, 3: 0.2}[params["gain"]])
        if "damping" in request["overrides"] and request["case"] == "search":
            if repeat is None:
                raise ValueError("Failed before parameter readback")
            # One readback uses double precision for the same damping.
            params["damping"] = request["overrides"]["damping"]
            metrics = repeat
        run_trials._write(
            directory / "result.json",
            dict(
                solver_diagnostics=_DIAG,
                parameters=params,
                metrics=metrics,
                fingerprint=request["case"],
            ),
        )

    output = tmp_path / "out"
    args = [
        "run_trials.py",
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
    report = yaml.safe_load((output / "best_config.yaml").read_text())
    assert report["verdict"] == "Holdout passed"
    assert report["overrides"] == {"gain": 3}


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
        run_trials._write(directory / "collision.json", {"bodies": [row]})

    monkeypatch.setattr(run_trials, "_run_adapter", adapter)
    script = _SCRIPTS / "pickup_trial.py"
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
        run_trials._preflight(tmp_path, ["case"], _SCRIPTS / "revo1_trial.py")
    report = (tmp_path / "preflight.md").read_text()
    assert "hand/tip" in report and "hand/pad" in report and str(urdf) in report
    assert "hand/frame" not in report


def test_revo1_holdout_identity_follows_executed_commands(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(_SCRIPTS))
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
    assert alias["carry_tick"] == original["carry_tick"]
    with pytest.raises(ValueError, match="Repeated holdout"):
        _check_distinct(alias, [original], None)

    # Shifting the scoring window neither creates a holdout nor preserves a trial.
    shifted = _recording_identity(tmp_path / "copy.npz", data, 289)
    with pytest.raises(ValueError, match="Repeated holdout"):
        _check_distinct(shifted, [original], None)
    baseline = dict(
        original,
        solver_diagnostics=_DIAG,
        metrics=dict(success=True, loss=0),
        parameters={},
    )
    with pytest.raises(ValueError, match="frozen inputs changed"):
        _validate(dict(baseline, carry_tick=shifted["carry_tick"]), baseline, {})

    # A different timing in an unrelated file named grasp155.npz has no built-in ID.
    ticks[0] += 1
    changed = _recording_identity(tmp_path / path.name, dict(data, steps=ticks), 288)
    _check_distinct(changed, [original], None)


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
        _check_planning({"segments": [segment]})

    result.update(events=[], failures=[dict(phase="preparation")])
    with pytest.raises(RuntimeError, match="Preparation failed in place"):
        _check_planning({"segments": [segment]})

    # A physical effect failure is a valid negative measurement.
    result.update(
        events=[dict(kind="effect_verification_failed")],
        failures=[dict(phase="execution")],
    )
    _check_planning({"segments": [segment]})
