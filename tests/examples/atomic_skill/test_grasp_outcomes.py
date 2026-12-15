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

"""Check the simulated object, including the handoff and the end of each hold."""

from __future__ import annotations

import math
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

_ROOT = Path(__file__).resolve().parents[3]
_RIGID = {
    "pickup": "cube",
    "axis_align": "cube",
    "handover": "handover_object",
    "coordinated_pickment": "plastic_tray",
}
_JOINTS = {
    "slide": ("drawer", "cabinet_to_drawer"),
    "open_door": ("microwave", "door_hinge"),
}
_SCENES = (*_RIGID, *_JOINTS)


def test_every_sampled_skill_has_a_physical_regression() -> None:
    """Require a measured outcome when another skill starts sampling grasps."""
    from embodichain.lab.sim.atomic_skills._grasp_selection import SAMPLED_GRASP_SKILLS

    ids = {"pickup": "pick_up", "handover": "hand_over"}
    assert {ids.get(scene, scene) for scene in _SCENES} == SAMPLED_GRASP_SKILLS


@pytest.mark.gpu
@pytest.mark.subprocess_sim
@pytest.mark.parametrize("skill", _SCENES)
def test_validated_grasp_outcome(tmp_path: Path, skill: str) -> None:
    """Run one nominal scene with real labeling, planning and physical playback."""
    output = tmp_path / "observations.pt"
    log = tmp_path / "simulation.log"
    try:
        _launch_scene(skill, output, log)
    except subprocess.TimeoutExpired:
        pytest.fail(
            f"Timed out running {skill}\n{log.read_text()[-8000:]}", pytrace=False
        )
    runs = torch.load(output, weights_only=True)
    assert len(runs) == (2 if skill == "slide" else 1), log.read_text()[-8000:]
    _assert_outcome(skill, runs)


def _launch_scene(skill: str, output: Path, log: Path) -> None:
    with log.open("w") as stream:
        result = subprocess.run(
            [
                sys.executable,
                "-u",
                str(_ROOT / "scripts/ci/subprocess_watchdog.py"),
                __file__,
                skill,
                str(output),
            ],
            cwd=_ROOT,
            stdout=stream,
            stderr=subprocess.STDOUT,
            timeout=600,
            env={
                **os.environ,
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
            },
        )
    assert result.returncode == 0 and output.is_file(), log.read_text()[-8000:]


def _assert_outcome(skill: str, runs: list[dict]) -> None:
    dual = skill in ("handover", "coordinated_pickment")
    for run in runs:
        assert torch.isfinite(run["states"]).all()
        assert set(run["grasps"]) == ({"left_eef", "right_eef"} if dual else {"eef"})
        for hand, grasp in run["grasps"].items():
            assert grasp["label_id"] >= 0
            assert 0 <= grasp["gap"] < grasp["width"], hand
            # The commanded target includes preload. Contact can stop the real
            # fingers short of it, so check their command and the object separately.
            torch.testing.assert_close(grasp["command"], grasp["target"])

    if skill == "slide":
        pull, push = (run["states"] for run in runs)
        assert pull[0].item() == pytest.approx(0.0, abs=0.005)
        assert pull[-1].item() == pytest.approx(0.18, abs=0.01)
        assert push[0].item() == pytest.approx(pull[-1].item(), abs=0.005)
        assert push[-1].item() == pytest.approx(0.0, abs=0.01)
        return

    run = runs[0]
    states = run["states"]
    if skill == "open_door":
        assert states[0].item() == pytest.approx(0.0, abs=0.02)
        assert states[-1].item() == pytest.approx(math.radians(60), abs=0.1)
        return

    xyz = states[:, :3, 3]
    delta = xyz[-1] - xyz[0]
    if skill in ("pickup", "axis_align"):
        assert delta[2].item() == pytest.approx(0.16, abs=0.02)
        assert delta[:2].norm() < 0.025
        if skill == "axis_align":
            # Upright means local +X points along world +Z, with the correct sign.
            assert states[-1, 2, 0] > math.cos(math.radians(15))
    elif skill == "handover":
        # Check the entire handoff, including the first hand's withdrawal.
        ends = run["ends"]
        held = xyz[ends["pickup_transport"] : ends["source_retreat"] + 1]
        assert held[:, 2].min() > xyz[0, 2] + 0.10
        target = run["goal"][:3, 3]
        assert (xyz[ends["place"]] - target).norm() < 0.03
        assert (xyz[-1, :2] - target[:2]).norm() < 0.03
        assert abs(delta[2]) < 0.01
        assert states[-1, 2, 1] > math.cos(math.radians(15))  # Y-up can
    elif skill == "coordinated_pickment":
        assert delta[2] > 0.08
        assert (xyz[-1] - run["goal"][:3, 3]).norm() < 0.025
        # A tray can still reach the right center after dropping or spinning.
        carried = states[run["ends"]["lift"] :]
        assert (carried[:, 2, 3] - xyz[0, 2]).min() > 0.04
        # trace(R_goal.T @ R) = 1 + 2 cos(angle).
        trace = (carried[:, :3, :3] * run["goal"][:3, :3]).sum((1, 2))
        assert trace.min() > 1 + 2 * math.cos(math.radians(15))
    else:
        pytest.fail(f"Missing object state check for {skill}")


def _run_scene(skill: str, output: Path) -> None:
    """Observe the real example in its own interpreter before native teardown."""
    from functools import partial
    import runpy
    from unittest.mock import patch

    sys.path.insert(0, str(_ROOT))
    from embodichain.lab.sim.affordance.grasp import config
    from examples.sim.atomic_skill import support

    # Bound cold labeling work for the cube and can scenes.
    # Keep all contact, lift, disturbance and hold stages in GraspValidator.
    if skill in ("pickup", "axis_align", "handover"):
        if skill == "handover":
            sampling = dict(stable_poses=2, directions=8)
        else:
            sampling = dict(directions=16, candidates_per_direction=10)
        config.GraspSamplingCfg = partial(config.GraspSamplingCfg, **sampling)
        config.DEFAULT_NUM_ENVS = 1600

    runs = []
    compile_demo = support._compile_demo
    replay = support.replay_trajectory

    def compile_scene(engine, args, invocations, context):
        invocations = tuple(invocations)
        compiled = compile_demo(engine, args, invocations, context)
        (plan,) = compiled.skill_plans
        assert compiled.plan_success.all(), plan.diagnostics
        record = {
            # Index 0 is the initial observation. The half-open segment stop
            # therefore indexes the measurement at the end of that segment.
            "ends": {s.name: s.stop for s in plan.segments},
            "samples": plan.diagnostics.metadata["affordance_sample"],
        }
        goal = invocations[0].goal
        if skill == "handover":
            record["goal"] = goal.target_pose.cpu()
        elif skill == "coordinated_pickment":
            record["goal"] = goal.object_target_pose[0].cpu()
        runs.append(record)
        return compiled

    def observe(sim, robot, trajectory, args, *, on_trajectory_step=None, **kwargs):
        record = runs[-1]
        samples = record.pop("samples")
        if skill == "handover":
            arm_to_hand = {"left_arm": "left_eef", "right_arm": "right_eef"}
            hands = {
                name: (arm_to_hand[samples[name]["control_parts"][0]], phase)
                for name, phase in (
                    ("pickup_grasp", "pickup_close"),
                    ("receive_grasp", "receive_close"),
                )
            }
        elif skill == "coordinated_pickment":
            hands = {"left": ("left_eef", "close"), "right": ("right_eef", "close")}
        else:
            hands = {"grasp": ("eef", "close")}
        record["grasps"] = {}
        for name, (hand, phase) in hands.items():
            sample = samples[name]
            ids = robot.get_joint_ids(name=hand)
            end = record["ends"][phase] - 1
            record["grasps"][hand] = {
                "label_id": sample["label_ids"][0],
                "width": sample["open_length"][0],
                "gap": sample["target_gap"][0],
                "target": torch.tensor(sample["close_qpos"][0]),
                "command": trajectory.positions[0, end, ids].cpu(),
            }

        if skill in _JOINTS:
            uid, joint = _JOINTS[skill]
            articulation = sim.get_articulation(uid)
            index = articulation.joint_names.index(joint)

            def read():
                return articulation.get_qpos(target=False)[0, index].clone()

        else:
            body = sim.get_rigid_object(_RIGID[skill])

            def read():
                return body.get_local_pose(to_matrix=True)[0].clone()

        states = [read()]

        def on_step(index, count):
            if on_trajectory_step is not None:
                on_trajectory_step(index, count)
            states.append(read())

        replay(sim, robot, trajectory, args, on_trajectory_step=on_step, **kwargs)
        assert len(states) == trajectory.positions.shape[1] + 1
        record["states"] = torch.stack(states).cpu()

    sys.argv = [skill, "--headless", "--renderer", "no-render"]
    module = "examples.sim.atomic_skill"
    if skill == "coordinated_pickment":
        module += ".coordinated_pickment"
        sys.argv.append("--headless_play")
    else:
        sys.argv.extend(["--skill", skill, "--output-dir", str(output.parent)])
    with (
        patch.object(support, "_compile_demo", compile_scene),
        patch.object(support, "replay_trajectory", observe),
    ):
        runpy.run_module(module, run_name="__main__")
    torch.save(runs, output)


if __name__ == "__main__":
    _run_scene(sys.argv[1], Path(sys.argv[2]))
