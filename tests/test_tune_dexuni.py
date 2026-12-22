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


@pytest.mark.parametrize(
    "repeat", [dict(success=False, loss=0.1), dict(success=True, loss=0.8)]
)
def test_repeated_setting_cannot_hide_a_drop_or_worse_loss(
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
    run_trials._main()
    report = yaml.safe_load((output / "best_config.yaml").read_text())
    assert report["verdict"] == "Holdout passed"
    assert report["overrides"] == {"gain": 3}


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
