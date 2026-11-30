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

"""A native ACT policy as a DexSim ControlHub controller."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from embodichain.lab.sim.dexsim_session import act
from embodichain.utils.math import look_at_to_pose

JOINTS = ("j1", "j2", "finger1", "finger2")
CAMERA = {
    "name": "cam",
    "width": 4,
    "height": 3,
    "intrinsics": [200.0, 200.0, 2.0, 1.5],
    "extrinsics": {"eye": [-0.5, -0.5, 0.6], "target": [-0.4, -0.1, 0.1]},
}


class _Model:
    def __init__(self, action):
        self.metadata = {
            "schema": {
                # State order differs from the session joint order on purpose.
                "observation": {"names": ["finger1", "j2", "j1"]},
                "action": {"names": ["j2", "j1", "gripper"], "step_dt": 0.1},
            }
        }
        self.action = torch.as_tensor([action], dtype=torch.float32)
        self.calls = []
        self.resets = 0

    def reset(self):
        self.resets += 1

    def select_action(self, rgb, state):
        self.calls.append((rgb, state))
        return self.action


class _Camera:
    def __init__(self, desc):
        self.desc = desc
        self.rendered = 0

    def set_world_pose(self, pose):
        self.pose = np.asarray(pose)

    def open_camera(self):
        self.opened = True

    def render(self):
        self.rendered += 1

    def get_rgb_map(self):
        return np.full((3, 4, 4), 7, dtype=np.uint8)


class _Scene:
    def __init__(self):
        self.cameras = []

    def add_camera(self, desc):
        self.cameras.append(_Camera(desc))
        return self.cameras[-1]

    def get_articulation(self, path):
        assert path == "franka"
        limits = np.asarray([[-1.0, 1.0], [-0.5, 0.5], [0.0, 0.04], [0.0, 0.04]])
        return SimpleNamespace(get_joint_position_limits=lambda: limits)


def _adapter(monkeypatch, action, *, policy_dt=0.1):
    model = _Model(action)
    monkeypatch.setattr(act, "load_act_policy", lambda path, device: model)
    adapter = act.ACTAdapter(
        SimpleNamespace(
            config={
                "policy": "/policy",
                "camera": CAMERA,
                "gripper": {"joints": ["finger1"], "lower": 0.0, "upper": 0.04},
            },
            models={},
        )
    )
    adapter.setup(
        SimpleNamespace(robot=SimpleNamespace(joint_names=JOINTS), policy_dt=policy_dt)
    )
    scene = _Scene()
    adapter.reset(SimpleNamespace(observation=scene, task_state={"robot": "franka"}))
    return adapter, model, scene


def _frame(qpos):
    return SimpleNamespace(
        robot_state=SimpleNamespace(qpos=np.asarray(qpos, np.float32))
    )


def test_observation_and_action_follow_the_manifest(monkeypatch):
    adapter, model, scene = _adapter(monkeypatch, [0.9, -3.0, 0.5])
    output = adapter.infer(_frame([0.1, 0.2, 0.03, 0.03]))
    rgb, state = model.calls[0]
    assert rgb.dtype == torch.uint8 and tuple(rgb.shape) == (1, 3, 3, 4)
    assert state[0].tolist() == pytest.approx([0.03, 0.2, 0.1])
    command = output.action
    assert command.joint_names == ("j2", "j1", "finger1")
    # Arm targets are clipped to joint limits; gripper 0.5 -> 75 % open.
    assert command.position.tolist() == pytest.approx([0.5, -1.0, 0.03])
    assert scene.cameras[0].rendered == 1
    assert adapter.metrics()["image_mean"] == 7.0
    assert adapter.metrics()["action/gripper"] == 0.5


def test_camera_matches_an_embodichain_sensor_look_at(monkeypatch):
    _, model, scene = _adapter(monkeypatch, [0.0, 0.0, 0.0])
    camera = scene.cameras[0]
    assert camera.desc.width == 4 and camera.desc.height == 3
    assert camera.desc.intrinsic[0, 0] == 200.0 and camera.desc.intrinsic[1, 2] == 1.5
    # Camera.look_at in embodichain.lab.sim.sensors.camera:
    expected = look_at_to_pose(
        torch.tensor([CAMERA["extrinsics"]["eye"]]),
        torch.tensor([CAMERA["extrinsics"]["target"]]),
        torch.tensor([[0.0, 0.0, 1.0]]),
    )[0]
    expected[:3, 1] = -expected[:3, 1]
    expected[:3, 2] = -expected[:3, 2]
    np.testing.assert_allclose(camera.pose, expected.numpy(), atol=1e-6)
    assert model.resets == 1


_POLICY = os.environ.get("EMBODICHAIN_ACT_POLICY")


@pytest.mark.gpu
@pytest.mark.skipif(
    not _POLICY,
    reason="Set EMBODICHAIN_ACT_POLICY to a native ACT directory trained by "
    "examples/learning/act (Python 3.12, lerobot 0.6.1).",
)
def test_act_policy_controls_the_push_cube_franka_in_a_session():
    """The visual PushCube Franka, camera and action contract in a session."""
    from dexsim.runtime import Session

    from embodichain.data import get_data_path  # noqa: F401  (asset cache)

    urdf = (
        Path.home()
        / ".cache/embodichain_data/assembled/franka_fr3_panda_hand"
        / "franka_fr3_panda_hand.urdf"
    )
    if not urdf.is_file():
        pytest.skip("Run the visual PushCube task once to assemble the Franka URDF.")
    scene_script = """
def run(context, urdf):
    import numpy as np
    from dexsim import spawn
    from dexsim.types import DriveType
    base = np.diag([-1.0, -1.0, 1.0, 1.0]).astype(np.float32)
    context.builder.add_articulation(spawn.ArticulationDesc(
        name="franka", urdf_path=urdf, pose=base, fixed_base=True))
    context.builder.add_light(spawn.LightDesc(
        name="sun", light_type="direction", direction=(0.0, 0.0, -1.0), intensity=5.0))
    robot = context.builder.finalize().get_articulation("franka")
    for name in robot.get_actived_joint_names(True):
        finger = "finger" in name
        robot.set_drive(joint_name=name, stiffness=1e3 if finger else 1e4,
                        damping=1e2 if finger else 1e3, max_force=1e4 if finger else 1e5,
                        max_velocity=100.0, drive_type=DriveType.FORCE, armature=0.0)
    q = np.asarray([0.0, -0.569, 0.0, -2.81, 0.0, 3.037, 0.741, 0.04, 0.04], np.float32)
    robot.set_current_qpos(q)
    robot.set_target_qpos(q)
"""
    camera = {
        "name": "cam_high",
        "width": 224,
        "height": 224,
        "intrinsics": [200.0, 200.0, 112.0, 112.0],
        "extrinsics": {"eye": [-0.52, -0.48, 0.65], "target": [-0.42, -0.08, 0.1]},
    }
    control = "dexsim.kit.motion_policy.session_control"
    session = Session.create(
        backend="dexsim", headless=True, renderer="hybrid", request_timeout=300
    )
    try:
        session.run(scene_script, arguments={"urdf": str(urdf)})
        session.invoke(
            control,
            action="attach",
            robot="franka",
            entrypoint="embodichain.lab.sim.dexsim_session.act:ACTAdapter",
            config={
                "policy": _POLICY,
                "device": "cuda:0",
                "camera": camera,
                "gripper": {
                    "joints": ["fr3_finger_joint1"],
                    "lower": 0.0,
                    "upper": 0.04,
                },
            },
            physics_dt=1.0 / 240.0,
            sim_steps_per_control=8,
        )
        stepped = session.invoke(control, action="step", dt=1.0 / 240.0, steps=80)
        status = session.invoke(control, action="status", robot="franka")
    finally:
        session.shutdown()
    assert stepped["events"] == []
    assert stepped["controllers"][0]["control_step"] == 10
    assert 0.0 < status["metrics"]["image_mean"] < 255.0
    assert -1.0 <= status["metrics"]["action/gripper"] <= 1.0
