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

from collections.abc import Callable
import math
from pathlib import Path
import sys

import pytest
import torch

_ROOT = Path(__file__).resolve().parents[3]
_RIGID = {
    "pickup": "cube",
    "axis_align": "cube",
    "handover": "handover_object",
    "horizontal": "handover_object",
    "coordinated_pickment": "plastic_tray",
}
_JOINTS = {
    "slide": ("drawer", "cabinet_to_drawer"),
    "open_door": ("microwave", "door_hinge"),
}
_SCENES = (*_RIGID, *_JOINTS)
_HANDOVERS = ("handover", "horizontal")


def test_every_sampled_skill_has_a_physical_regression() -> None:
    """Require a measured outcome when another skill starts sampling grasps."""
    from embodichain.lab.sim.atomic_skills._grasp_selection import SAMPLED_GRASP_SKILLS

    ids = {"pickup": "pick_up", **dict.fromkeys(_HANDOVERS, "hand_over")}
    assert {ids.get(scene, scene) for scene in _SCENES} == SAMPLED_GRASP_SKILLS


@pytest.mark.gpu
@pytest.mark.subprocess_sim
@pytest.mark.parametrize(
    "skill",
    [
        *(scene for scene in _SCENES if scene not in _HANDOVERS),
        "handover_small",
        *(pytest.param(scene, marks=pytest.mark.slow) for scene in _HANDOVERS),
        "placement_cpu",
        "placement_cuda",
    ],
)
def test_validated_grasp_outcome(
    tmp_path: Path, skill: str, run_atomic_example: Callable[..., None]
) -> None:
    """Run a scene with isolated labels and check the object after playback."""
    output = tmp_path / "observations.pt"
    log = tmp_path / "simulation.log"
    run_atomic_example(
        [
            sys.executable,
            "-u",
            str(_ROOT / "scripts/ci/subprocess_watchdog.py"),
            __file__,
            skill,
            str(output),
        ],
        log,
        timeout=2400 if skill in _HANDOVERS else 600,
    )
    assert output.is_file(), log.read_text(errors="replace")[-8000:]
    runs = torch.load(output, weights_only=True)
    assert len(runs) == (2 if skill == "slide" else 1), log.read_text(errors="replace")[
        -8000:
    ]
    if skill.startswith("placement_"):
        (result,) = runs
        assert result["covered"]
        assert 0 <= result["gap"] <= 0.008
        assert result["pan_height"] > 0.03
        assert result["bread_clearance"] > 0.02
    else:
        _assert_outcome(skill.removesuffix("_small"), runs)


def _assert_outcome(skill: str, runs: list[dict]) -> None:
    dual = skill in _HANDOVERS or skill == "coordinated_pickment"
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
        for run, phase in zip(runs, ("pull", "push"), strict=True):
            ends = run["ends"]
            # Contact index 0 follows the first command. Limit the check to
            # translation, excluding finger closure, release and retreat.
            contact = run["contacts"][ends["close"] : ends[phase]]
            assert len(contact) > 0 and contact.all(), (phase, contact.sum(dim=0))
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
            # Match the motion benchmark at motion end and after the hold.
            assert (states[-2:, 2, 0] >= math.cos(0.1)).all()
    elif skill in _HANDOVERS:
        # Check the entire handoff, including the first hand's withdrawal.
        ends = run["ends"]
        held = xyz[ends["pickup_transport"] : ends["source_retreat"] + 1]
        assert held[:, 2].min() > xyz[0, 2] + 0.10
        # The receiver must lower the load under control before opening.
        lowering = xyz[ends["source_retreat"] : ends["place"] + 1]
        assert lowering[:, 2].min() > xyz[0, 2]
        target = run["goal"][:3, 3]
        assert (xyz[ends["place"]] - target).norm() < 0.03
        assert (xyz[-1, :2] - target[:2]).norm() < 0.03
        assert abs(delta[2]) < 0.01
        if skill == "handover":
            assert states[-1, 2, 1] > math.cos(math.radians(15))  # Y-up can
        else:
            # The stick's long axis is local Y. It must rest horizontally.
            assert abs(states[-1, 2, 1]) < math.sin(math.radians(5))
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


def _drawer_contacts(sim, robot):
    """Read positive, valid handle impulses for each pad in either pair order."""
    from embodichain.lab.sim.sensors import (
        ArticulationContactFilterCfg,
        ContactSensorCfg,
    )

    pads = ["gripper_finger1_link_1", "gripper_finger2_link_1"]
    handle = ["large_handle_bar"]
    sensor = sim.add_sensor(
        ContactSensorCfg(
            uid="pad_contacts",
            articulation_cfg_list=[
                ArticulationContactFilterCfg(
                    articulation_uid=robot.uid, link_name_list=pads
                ),
                ArticulationContactFilterCfg(
                    articulation_uid="drawer", link_name_list=handle
                ),
            ],
            max_contacts_per_env=128,
        )
    )
    finger_ids = sensor.get_actor_ids(robot.uid, pads)[0]
    handle_id = sensor.get_actor_ids("drawer", handle)[0, 0]

    def read():
        sensor.update()
        assert not sensor.get_latest_contact_loss_mask().any()
        data = sensor.get_data()
        valid = data["is_valid"] & data["impulse_valid"] & (data["impulse"] > 0)
        pairs = data["user_ids"][valid]
        touching = pairs[(pairs == handle_id).any(dim=1)]
        return torch.isin(finger_ids, touching)

    return read


def _run_placement(device: str) -> list[dict]:
    """Observe the example's settled support check after both picks and release."""
    from unittest.mock import patch

    from examples.sim.atomic_skill import coordinated_placement as scene

    sys.argv.extend(["--device", device, "--no_vis_eef_axis"])
    observations = []
    qualify = scene._placement_input_geometry

    def measure(bread, faces, pan, triangles, placed, support, **kwargs):
        evidence = qualify(bread, faces, pan, triangles, placed, support, **kwargs)
        (row,) = evidence["rows"]
        bottom = (bread @ placed[0, 2, :3]).amin() + placed[0, 2, 3]
        observations.append(
            {
                "covered": bool(row["footprint_covered"]),
                "gap": float(row["minimum_sampled_floor_gap_m"]),
                "pan_height": float(support[0, 2, 3]) - scene.TABLE_TOP_Z,
                "bread_clearance": float(bottom) - scene.TABLE_TOP_Z,
            }
        )
        return evidence

    with patch.object(scene, "_placement_input_geometry", measure):
        scene.run_tutorial(scene.main)
    return observations


def _run_scene(skill: str, output: Path) -> None:
    """Observe the real example in its own interpreter before native teardown."""
    from functools import partial
    import runpy
    from unittest.mock import patch

    sys.path.insert(0, str(_ROOT))
    from embodichain.lab.sim.affordance.grasp import cache, config
    from examples.sim.atomic_skill import support

    sys.argv = [
        skill,
        "--headless",
        "--renderer",
        "no-render",
        "--robot",
        "ur5",
        "--physics",
        "default",
        "--planner",
        "trapezoidal",
        "--num-envs",
        "1",
    ]
    if skill.startswith("placement_"):
        torch.save(_run_placement(skill.removeprefix("placement_")), output)
        return

    # Each scene starts cold. The two hands may share identical labels.
    cache._LABEL_CACHE_DIR = output.parent / "labels"
    # Bound routine PR coverage. The slow handoff cases use full defaults.
    if skill in ("pickup", "handover_small"):
        if skill == "handover_small":
            skill = "handover"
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
        if skill in _HANDOVERS:
            record["goal"] = goal.target_pose.cpu()
        elif skill == "coordinated_pickment":
            record["goal"] = goal.object_target_pose[0].cpu()
        runs.append(record)
        return compiled

    read_contacts = None

    def observe(sim, robot, trajectory, args, *, on_trajectory_step=None, **kwargs):
        nonlocal read_contacts
        record = runs[-1]
        samples = record.pop("samples")
        if skill in _HANDOVERS:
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

        contacts = []
        if skill == "slide" and read_contacts is None:
            read_contacts = _drawer_contacts(sim, robot)
        states = [read()]

        def on_step(index, count):
            if on_trajectory_step is not None:
                on_trajectory_step(index, count)
            states.append(read())
            if read_contacts is not None:
                contacts.append(read_contacts())

        replay(sim, robot, trajectory, args, on_trajectory_step=on_step, **kwargs)
        assert len(states) == trajectory.positions.shape[1] + 1
        record["states"] = torch.stack(states).cpu()
        if contacts:
            record["contacts"] = torch.stack(contacts).cpu()

    sys.argv.extend(["--device", "cpu"])
    module = "examples.sim.atomic_skill"
    if skill == "coordinated_pickment":
        module += ".coordinated_pickment"
        sys.argv.extend(["--object", "plastic_tray"])
    elif skill == "horizontal":
        module += ".handover"
        sys.argv.append("--is_horizontal")
    else:
        sys.argv.extend(
            [
                "--skill",
                skill,
                "--seed",
                "0",
                "--no-expansion",
                "--no-save-video",
                "--output-dir",
                str(output.parent),
            ]
        )
    with (
        patch.object(support, "_compile_demo", compile_scene),
        patch.object(support, "replay_trajectory", observe),
    ):
        runpy.run_module(module, run_name="__main__")
    torch.save(runs, output)


if __name__ == "__main__":
    _run_scene(sys.argv[1], Path(sys.argv[2]))
