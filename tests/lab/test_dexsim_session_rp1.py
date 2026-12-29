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

"""Guard the RP1 reference clip, its finite horizon and the host clock contract."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from dexsim.kit.motion_policy.types import PolicyContext, RobotDescription

from embodichain.lab.sim.dexsim_session.rp1 import RP1ClipAdapter


def test_rp1_clock_matches_training_grid() -> None:
    adapter = RP1ClipAdapter.__new__(RP1ClipAdapter)
    adapter.actor = Mock()
    robot = RobotDescription(("right", "left"), ("base",), "base")
    with pytest.raises(ValueError, match="grid"):
        adapter.setup(PolicyContext(robot, 0.01, 2, 0.02))
    adapter.setup(PolicyContext(robot, 0.005, 4, 0.02))
    adapter.actor.joint_indices.assert_called_once_with(robot.joint_names)


def test_final_command_is_emitted_once_then_terminates() -> None:
    adapter = RP1ClipAdapter.__new__(RP1ClipAdapter)
    adapter.poses = np.zeros((401, 6, 7), dtype=np.float32)
    adapter.index = 399
    adapter.actor = Mock(joint_names=("joint",))
    adapter.actor.step.return_value = np.array([0.2])
    adapter.mirror = Mock()
    adapter.mirror.joints.side_effect = lambda q: q
    adapter._state = Mock()
    frame = Mock()
    last = adapter.infer(frame)
    assert last.action.joint_names == ("joint",)
    np.testing.assert_array_equal(last.action.position, [0.2])
    assert adapter.busy() is True
    assert adapter.report()["state"] == "running"
    assert adapter.infer(frame).termination_reason == "reference complete"
    assert adapter.busy() is False
    assert adapter.report() == {
        "state": "completed",
        "commands": 400,
        "total_commands": 400,
        "outcome": {"commands": 400.0},
    }
    assert adapter.metrics()["commands"] == 400
    adapter.actor.step.assert_called_once()


def test_rp1_control_hub_completion_and_step_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real ControlHub scheduling finishes a 401-frame clip cleanly and honors tight step caps."""
    from dexsim.kit.motion_policy import controllers
    from dexsim.kit.motion_policy.types import RobotState

    class _FakeHandle:
        def __init__(self) -> None:
            self.q = np.zeros(1, dtype=np.float32)
            self.target_q = np.zeros(1, dtype=np.float32)
            self.target_dq = np.zeros(1, dtype=np.float32)

        def get_current_qpos(self) -> np.ndarray:
            return self.q.copy()

        def get_target_qpos(self) -> np.ndarray:
            return self.target_q.copy()

        def get_target_qvel(self) -> np.ndarray:
            return self.target_dq.copy()

        def set_target_qpos(self, val: np.ndarray) -> None:
            self.target_q = np.asarray(val, dtype=np.float32).copy()

        def set_target_qvel(self, val: np.ndarray) -> None:
            self.target_dq = np.asarray(val, dtype=np.float32).copy()

    def _make_hub_and_adapter() -> tuple[controllers.ControlHub, RP1ClipAdapter]:
        adapter = RP1ClipAdapter.__new__(RP1ClipAdapter)
        adapter.poses = np.zeros((401, 6, 7), dtype=np.float32)
        adapter.index = 0
        adapter._terminated = False
        adapter.actor = Mock(joint_names=("joint",))
        adapter.actor.step.return_value = np.array([0.2], dtype=np.float32)
        adapter.mirror = Mock()
        adapter.mirror.joints.side_effect = lambda q: q
        adapter._state = Mock()

        world = SimpleNamespace(update=lambda dt: None)
        hub = controllers.ControlHub(world, SimpleNamespace())
        topology = SimpleNamespace(
            joint_names=("joint",),
            joint_indices={"joint": 0},
        )
        ctx = PolicyContext(
            robot=RobotDescription(("joint",), ("pelvis",), "pelvis"),
            physics_dt=0.005,
            sim_steps_per_control=4,
            policy_dt=0.02,
        )
        hub._controllers["/rp1"] = controllers._Controller(
            controller_id="ctl_rp1",
            robot_path="/rp1",
            handle=_FakeHandle(),
            topology=topology,
            adapter=adapter,
            context=ctx,
            source={},
            state_link_names=None,
        )
        return hub, adapter

    fake_state = RobotState(
        joint_names=("joint",),
        qpos=np.zeros(1, dtype=np.float32),
        qvel=np.zeros(1, dtype=np.float32),
        target_qpos=np.zeros(1, dtype=np.float32),
        target_qvel=np.zeros(1, dtype=np.float32),
        joint_effort=np.zeros(1, dtype=np.float32),
        root_name="pelvis",
        root_pose=np.eye(4, dtype=np.float32),
        root_velocity=np.zeros(6, dtype=np.float32),
        link_names=(),
        link_poses=np.zeros((0, 4, 4), dtype=np.float32),
        link_velocities=np.zeros((0, 6), dtype=np.float32),
    )
    monkeypatch.setattr(
        controllers, "capture_robot_state", lambda handle, topology, links: fake_state
    )

    # Full run with until="controllers_idle" finishes all 400 commands and pauses on step 1601.
    hub_full, adapter_full = _make_hub_and_adapter()
    stepped = hub_full.step(dt=0.005, steps=5000, until="controllers_idle")
    assert stepped["until_reached"] is True
    assert stepped["steps"] == 1601
    status = hub_full.status("/rp1")
    assert status["state"] == "paused"
    assert status["reason"] == "reference complete"
    assert status["control_step"] == 400
    assert status["busy"] is False
    assert status["adapter_report"]["state"] == "completed"
    assert adapter_full.busy() is False

    # Tight step budget stops early without bypassing the caller's upper bound.
    hub_cap, adapter_cap = _make_hub_and_adapter()
    capped = hub_cap.step(dt=0.005, steps=100, until="controllers_idle")
    assert capped["until_reached"] is False
    assert capped["steps"] == 100
    cap_status = hub_cap.status("/rp1")
    assert cap_status["state"] == "running"
    assert cap_status["control_step"] == 25
    assert cap_status["busy"] is True
    assert cap_status["adapter_report"]["state"] == "running"
    assert adapter_cap.busy() is True


def _carrying_scene(welds):
    crate = SimpleNamespace(
        object_desc=SimpleNamespace(name="crate", physics=SimpleNamespace(mass=1.5))
    )
    box = SimpleNamespace(
        geometry_type=SimpleNamespace(value="cube"),
        local_transform=np.eye(4),
        size=(1.0, 1.0, 0.48),
    )
    pose = np.eye(4)
    pose[2, 3] = 0.24
    platform = SimpleNamespace(
        object_desc=SimpleNamespace(collisions=[box]),
        get_actor_type=lambda: SimpleNamespace(name="STATIC"),
        get_world_pose=lambda: pose,
    )
    return SimpleNamespace(
        get_solver_diagnostics=lambda: {"solver_type": "dexuni"},
        get_object={"/crate": crate, "/platform": platform}.__getitem__,
        get_weld_constraints=lambda: welds,
    )


def test_bind_requires_both_wrists_welded_to_the_payload() -> None:
    adapter = RP1ClipAdapter.__new__(RP1ClipAdapter)
    adapter.crate, adapter.platform = "/crate", "/platform"
    adapter.clip = {"payload_kg": 1.5, "platform_size": np.asarray([1.0, 1.0, 0.48])}
    adapter.actor = SimpleNamespace(keypoint_names=("a", "b", "l_wrist", "r_wrist"))
    weld = lambda wrist, on=True: {
        "name": wrist,
        "body1": f"robot/{wrist}",
        "body2": "world/crate",
        "enabled": on,
    }
    adapter.bind(_carrying_scene([weld("l_wrist"), weld("r_wrist")]))
    for welds in ([weld("l_wrist")], [weld("l_wrist"), weld("r_wrist", on=False)]):
        with pytest.raises(ValueError, match="r_wrist"):
            adapter.bind(_carrying_scene(welds))


def _clip(tmp_path, actor, **overrides):
    values = {
        "version": 1,
        "frame": "mirrored",
        "poses": np.zeros((3, 6, 7), np.float32),
        "keypoint_names": np.asarray(actor.keypoint_names),
        "joint_names": np.asarray(actor.joint_names),
        "control_dt": 0.02,
        "initial_joints": np.zeros(2, np.float32),
        "initial_root": np.zeros(3),
        "payload_kg": 1.5,
        "payload_size": np.ones(3),
        "platform_size": np.asarray([0.56, 0.65, 0.48]),
    }
    path = tmp_path / "clip.npz"
    np.savez(path, **{**values, **overrides})
    return path


def test_clip_must_match_the_actor(tmp_path, monkeypatch) -> None:
    from embodichain.lab.sim.dexsim_session import rp1
    from embodichain.extensions.models.policy import partymimic, _partymimic_mirror

    actor = SimpleNamespace(keypoint_names=("pelvis", "torso"), joint_names=("a", "b"))
    monkeypatch.setattr(partymimic.PartyMimicPolicy, "from_onnx", lambda path: actor)
    monkeypatch.setattr(rp1.mujoco.MjModel, "from_xml_path", lambda path: None)
    monkeypatch.setattr(
        _partymimic_mirror, "SagittalMirror", lambda model, names: "mirror"
    )

    def request(clip):
        return SimpleNamespace(
            models={"actor": "actor.onnx"},
            resources={"reference_clip": clip, "reference_mjcf": "step_up.xml"},
            config={"crate": "/crate", "platform": "/platform"},
        )

    adapter = RP1ClipAdapter(request(_clip(tmp_path, actor)))
    assert adapter.poses.shape == (3, 6, 7) and adapter.mirror == "mirror"
    for overrides, match in (
        ({"frame": "policy"}, "mirrored"),
        ({"joint_names": np.asarray(["b", "a"])}, "order"),
        ({"control_dt": 0.01}, "period"),
    ):
        with pytest.raises(ValueError, match=match):
            RP1ClipAdapter(request(_clip(tmp_path, actor, **overrides)))
