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

"""Check measured object states during execution and for a second afterwards."""

from __future__ import annotations

from collections.abc import Callable
import math
from pathlib import Path
import sys

import pytest
import torch

from collections.abc import Mapping
from types import MappingProxyType

TOLERANCES: Mapping[str, float] = MappingProxyType(
    {
        "primitive_position_m": 0.01,
        "primitive_joint_l2_rad": 0.1,
        "task_position_m": 0.01,
        "task_rotation_rad": 0.1,
        "grasp_contact_distance_m": 0.005,
        "pick_min_lift_m": 0.04,
        "press_min_stroke_ratio": 0.80,
        "drop_margin_m": 0.15,
        "handover_xy_m": 0.03,
        "handover_z_lower_m": -0.10,
        "handover_z_upper_m": 0.03,
    }
)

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
_HANDOVERS = ("handover", "horizontal")
_REGULAR_SCENES = (
    *(scene for scene in _RIGID if scene not in _HANDOVERS),
    *_JOINTS,
    "handover_small",
)


def test_every_sampled_skill_has_a_physical_regression() -> None:
    """Require a measured outcome when another skill starts sampling grasps."""
    from embodichain.lab.sim.atomic_skills._grasp_selection import SAMPLED_GRASP_SKILLS

    ids = {"pickup": "pick_up", "handover_small": "hand_over"}
    assert {ids.get(scene, scene) for scene in _REGULAR_SCENES} == SAMPLED_GRASP_SKILLS


@pytest.mark.gpu
@pytest.mark.subprocess_sim
@pytest.mark.parametrize(
    "skill",
    [
        *_REGULAR_SCENES,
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
        pan, bread = result["settled"].unbind(dim=1)
        _assert_stable(pan)
        # The bread can turn on the pan floor. Check the resting face (local
        # -Z points up), height relative to the pan and actual mesh support.
        relative = torch.linalg.inv(pan) @ bread
        assert torch.isfinite(relative).all()
        assert (-relative[:, 2, 2]).min() > math.cos(math.radians(15))
        assert (relative[:, 2, 3] - relative[0, 2, 3]).abs().max() <= 0.01
        assert result["release_error"] < 0.002
        assert result["qualified"]
        assert result["covered"]
        assert 0 <= result["gap"] <= 0.012
        assert result["pan_height"] > 0.03
        assert result["bread_clearance"] > 0.02
    else:
        _assert_outcome(skill.removesuffix("_small"), runs)


def _assert_stable(poses: torch.Tensor) -> None:
    """Bound drift from the measured end pose at every subsequent sample."""
    assert torch.isfinite(poses).all()
    drift = (poses[:, :3, 3] - poses[0, :3, 3]).norm(dim=1)
    assert drift.max() <= 0.01, drift
    # trace(R_end.T @ R) = 1 + 2 cos(angle).
    trace = (poses[:, :3, :3] * poses[0, :3, :3]).sum((1, 2))
    assert trace.min() >= 1 + 2 * math.cos(0.1), trace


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

    settled = runs[-1]["settled"]
    if skill == "slide":
        pull, push = (run["states"] for run in runs)
        for run, phase in zip(runs, ("pull", "push"), strict=True):
            ends = run["ends"]
            # Contact index 0 follows the first command. Limit the check to
            # translation, excluding finger closure, release and retreat.
            contact = run["contacts"][ends["close"] : ends[phase]]
            assert len(contact) > 0 and contact.all(), (phase, contact.sum(dim=0))
            # Keep the drawer on target through finger opening and withdrawal.
            target = 0.18 if phase == "pull" else 0.0
            released = run["states"][ends[phase] :]
            assert (released - target).abs().max() <= 0.01, phase
        assert pull[0].item() == pytest.approx(0.0, abs=0.005)
        assert push[0].item() == pytest.approx(pull[-1].item(), abs=0.005)
        assert settled.abs().max() <= 0.01
        return

    run = runs[0]
    states = run["states"]
    if skill == "open_door":
        assert states[0].item() == pytest.approx(0.0, abs=0.02)
        opened = torch.cat((states[run["ends"]["open"] :], settled))
        assert (opened - math.radians(60)).abs().max() <= 0.1
        return

    _assert_stable(settled)
    xyz = states[:, :3, 3]
    final = settled[:, :3, 3]
    delta = final - xyz[0]
    if skill in ("pickup", "axis_align"):
        assert (delta[:, 2] - 0.16).abs().max() <= 0.02
        assert delta[:, :2].norm(dim=1).max() < 0.025
        if skill == "axis_align":
            # Upright means local +X points along world +Z, with the correct sign.
            # Match the motion benchmark at motion end and after the hold.
            assert (states[-2:, 2, 0] >= math.cos(0.1)).all()
            assert settled[:, 2, 0].min() >= math.cos(0.1)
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
        assert (final[:, :2] - target[:2]).norm(dim=1).max() < 0.03
        assert delta[:, 2].abs().max() < 0.01
        if skill == "handover":
            assert settled[:, 2, 1].min() > math.cos(math.radians(15))  # Y-up can
        else:
            # Keep the stick horizontal and aligned with the target's long axis.
            assert settled[:, 2, 1].abs().max() < math.sin(math.radians(5))
            alignment = settled[:, :3, 1] @ run["goal"][:3, 1]
            assert alignment.abs().min() > math.cos(math.radians(15))
    elif skill == "coordinated_pickment":
        ends = run["ends"]
        goal = run["goal"]
        # Opposing single pads can carry the tray without pinching either rim.
        # Check all four pads through the hold, before sleeping bodies can
        # stop producing contact reports during passive settling.
        contacts = run["contacts"][ends["close"] - 1 : ends["hold"]]
        assert len(contacts) > 0 and contacts.all(), contacts.sum(dim=0)
        assert delta[:, 2].min() > 0.08
        # Check the move itself, before the hold can hide tracking error.
        reached = torch.cat((states[ends["move"] :], settled))
        error = (reached[:, :3, 3] - goal[:3, 3]).norm(dim=1)
        assert error.max() <= TOLERANCES["task_position_m"], error
        trace = (reached[:, :3, :3] * goal[:3, :3]).sum((1, 2))
        assert trace.min() >= 1 + 2 * math.cos(TOLERANCES["task_rotation_rad"]), trace
        # A tray can still reach the right center after dropping or spinning.
        carried = states[ends["lift"] : ends["move"] + 1]
        assert (carried[:, 2, 3] - xyz[0, 2]).min() >= TOLERANCES["pick_min_lift_m"]
        # trace(R_goal.T @ R) = 1 + 2 cos(angle).
        trace = (carried[:, :3, :3] * goal[:3, :3]).sum((1, 2))
        assert trace.min() > 1 + 2 * math.cos(math.radians(15))
    else:
        pytest.fail(f"Missing object state check for {skill}")


def _pad_contacts(sim, robot, skill: str):
    """Read the target contacts of each finger in either pair order."""
    from embodichain.lab.sim.sensors import (
        ArticulationContactFilterCfg,
        ContactSensorCfg,
    )

    drawer = skill == "slide"
    prefixes = ("",) if drawer else ("left_", "right_")
    pads = [f"{prefix}gripper_finger{i}_link_1" for prefix in prefixes for i in (1, 2)]
    target = "drawer" if drawer else _RIGID[skill]
    links = ["large_handle_bar"] if drawer else None
    filters = [
        ArticulationContactFilterCfg(articulation_uid=robot.uid, link_name_list=pads)
    ]
    if drawer:
        filters.append(
            ArticulationContactFilterCfg(articulation_uid=target, link_name_list=links)
        )
    sensor = sim.add_sensor(
        ContactSensorCfg(
            uid="pad_contacts",
            articulation_cfg_list=filters,
            rigid_uid_list=[] if drawer else [target],
            max_contacts_per_env=128,
        )
    )
    finger_ids = sensor.get_actor_ids(robot.uid, pads)[0]
    target_id = sensor.get_actor_ids(target, links)[0, 0]

    def read():
        sensor.update()
        assert not sensor.get_latest_contact_loss_mask().any()
        data = sensor.get_data()
        if drawer:
            valid = data["is_valid"] & data["impulse_valid"] & (data["impulse"] > 0)
        else:
            valid = data["is_valid"] & (
                data["distance"] < TOLERANCES["grasp_contact_distance_m"]
            )
        pairs = data["user_ids"][valid]
        touching = pairs[(pairs == target_id).any(dim=1)]
        return torch.isin(finger_ids, touching)

    return read


def _observe_settling(
    sim, read: Callable[[], torch.Tensor], initial: torch.Tensor | None = None
) -> torch.Tensor:
    """Sample one more second of physics without commanding or resetting anything."""
    samples = [read() if initial is None else initial]
    steps = max(1, round(0.1 / sim.sim_config.physics_dt))
    for _ in range(10):
        sim.update(step=steps)
        samples.append(read())
    return torch.stack(samples).cpu()


def _run_placement(device: str) -> list[dict]:
    """Measure the released bread and held pan before the simulation is destroyed."""
    from examples.sim.atomic_skill import coordinated_placement as scene

    sys.argv.extend(["--device", device, "--no_vis_eef_axis"])
    observations = []

    def measure(sim):
        robot = scene.create_dual_robot(sim, args.robot)
        scene.run_coordinated_placement_demo(args, sim, robot)
        pan = sim.get_rigid_object("pan")
        bread = sim.get_rigid_object("bread")
        left_open, _ = scene.get_hand_open_close_qpos(
            robot, hand_control_part="left_eef"
        )
        release_errors = []

        def read():
            actual = robot.get_qpos(name="left_eef", target=False)[0]
            release_errors.append((actual - left_open).abs().max())
            return torch.stack(
                [obj.get_local_pose(to_matrix=True)[0] for obj in (pan, bread)]
            )

        settled = _observe_settling(sim, read)
        support, placed = settled.unbind(dim=1)
        vertices = scene.get_local_vertices(bread).cpu()
        bottom = (placed[:, 2, :3] @ vertices.T).amin(dim=1) + placed[:, 2, 3]
        # Qualify the measured meshes again after settling, independently of
        # the example's own check at the end of playback.
        evidence = scene._placement_input_geometry(
            vertices,
            bread.get_triangles(env_ids=[0])[0],
            scene.get_local_vertices(pan),
            pan.get_triangles(env_ids=[0])[0],
            placed[-1:],
            support[-1:],
            maximum_support_gap_m=scene.MAX_SUPPORT_GAP_M,
        )
        (row,) = evidence["rows"]
        observations.append(
            {
                "settled": settled,
                "release_error": float(torch.stack(release_errors).max()),
                "qualified": bool(row["qualified"]),
                "covered": bool(row["footprint_covered"]),
                "gap": row["minimum_sampled_floor_gap_m"],
                "pan_height": float(support[:, 2, 3].min()) - scene.TABLE_TOP_Z,
                "bread_clearance": float(bottom.min()) - scene.TABLE_TOP_Z,
            }
        )

    args = scene.parse_arguments()
    with scene._placement_simulation(args) as sim:
        measure(sim)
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
    if skill == "pickup":
        # Qualify the upright cube's top approach, as in AxisAlign. A small
        # hemisphere sample can leave no physical labels in the live TCP cone.
        support.create_parallel_jaw_grasp_pose_generator = partial(
            support.create_parallel_jaw_grasp_pose_generator,
            validation_support_up_axis=(0.0, 0.0, 1.0),
        )
        # One batch for five placements, 100 candidates and both jaw rolls.
        config.DEFAULT_NUM_ENVS = 5 * 100 * 2
    elif skill == "handover_small":
        skill = "handover"
        # Use four diagonal headings for the fixed scene. The slow case
        # covers the complete ring and all five stable placements.
        make_generator = support.create_parallel_jaw_grasp_pose_generator

        def reduced_handover_generator(*, validation_approach_directions, **kwargs):
            return make_generator(
                validation_approach_directions=validation_approach_directions[1::2],
                **kwargs,
            )

        support.create_parallel_jaw_grasp_pose_generator = reduced_handover_generator
        config.GraspSamplingCfg = partial(
            config.GraspSamplingCfg, stable_poses=1, max_drops=16
        )
        config.DEFAULT_NUM_ENVS = 4 * 100 * 2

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
        if skill in ("slide", "coordinated_pickment") and read_contacts is None:
            read_contacts = _pad_contacts(sim, robot, skill)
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
        # Slide plans the push from the observed pull result. Leave that handoff
        # untouched and advance extra physics only after the final replay.
        if skill != "slide" or "push" in record["ends"]:
            record["settled"] = _observe_settling(sim, read, states[-1])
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
