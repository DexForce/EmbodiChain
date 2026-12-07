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

"""Exercise the community observation and motor timing contract on a local fixture."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch  # noqa: F401  (load CUDA dependencies before DexSim)


def test_community_control_preserves_source_joint_order_and_lags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mujoco = pytest.importorskip("mujoco")
    pytest.importorskip("dexsim.kit.motion_policy.evaluator")

    from examples.learning.microduck_policies import _native_scene
    from examples.learning.microduck_policies._catalog import JOINTS, REPLAYS
    from examples.learning.microduck_policies._fixture import NativeFixtureReplay

    links = "".join(
        f'<body name="link_{i}"><joint name="robot/{joint}"/>'
        '<geom size=".015" mass=".05"/></body>'
        for i, joint in enumerate(JOINTS)
    )
    motors = "".join(f'<motor joint="robot/{joint}"/>' for joint in reversed(JOINTS))
    xml = (
        '<mujoco><worldbody><body name="robot/trunk_base" pos="0 0 .2">'
        '<freejoint name="root"/><geom size=".04" mass=".1"/>'
        f"{links}</body></worldbody><actuator>{motors}</actuator></mujoco>"
    )
    (tmp_path / "scene.xml").write_text(xml)
    model = mujoco.MjModel.from_xml_string(xml)
    home = np.linspace(-0.1, 0.1, 14)
    joint_position = np.linspace(0.05, 0.18, 14)
    joint_velocity = np.linspace(0.1, 1.4, 14)
    command = np.linspace(-0.7, 0.7, 13)
    qpos = model.qpos0.copy()
    qpos[7:] = joint_position
    qvel = np.concatenate(([0, 0, 0, 0.1, 0.2, 0.3], joint_velocity))
    np.savez(tmp_path / "initial.npz", qpos=qpos, qvel=qvel, command=command)
    (tmp_path / "profile.json").write_text(
        json.dumps(
            {
                "physics_dt": 0.005,
                "decimation": 4,
                "joint_position_offset": home.tolist(),
                "action_scale": [0.25] * 14,
                "action_clip": None,
                "actuator": {
                    "kp": 200,
                    "vin": 7.4,
                    "kp_scale": [1.0],
                    "velocity_scale": [1.0],
                    "friction_scale": [1.0],
                    "delay_min": 1,
                    "delay_max": 1,
                    "voltage_drop": 0.0,
                    "min_voltage": 6.0,
                },
                "observation_lag": [1, 0, 1],
                "azimuth": 110,
                "distance": 2.0,
            }
        )
    )

    commands: list[np.ndarray] = []
    physics_steps: list[int] = []

    class RecordedNativeScene:
        def __init__(
            self, xml: Path, model: mujoco.MjModel, data: mujoco.MjData, dt: float
        ) -> None:
            self.model, self.data, self.dt = model, data, dt
            self.sim = SimpleNamespace(simulation_time=0.0)

        def install_bam(self, *args: object, **kwargs: object) -> None:
            pass

        def advance(self, target: np.ndarray, steps: int) -> None:
            commands.append(target.copy())
            physics_steps.append(steps)
            self.sim.simulation_time += steps * self.dt

        def refresh(self) -> None:
            self.data.qvel[3:] = 2.0
            self.data.body("robot/trunk_base").xmat[:] = [1, 0, 0, 0, 0, -1, 0, 1, 0]

        def close(self) -> None:
            pass

    monkeypatch.setattr(_native_scene, "NativeScene", RecordedNativeScene)
    motor = SimpleNamespace(actuator=SimpleNamespace())
    monkeypatch.setitem(
        sys.modules, "bam.model", SimpleNamespace(load_model=lambda **_: motor)
    )
    replay = NativeFixtureReplay(
        "desk-climb", REPLAYS["desk-climb"], tmp_path, None, seed=12
    )

    try:
        initial = replay.reset()
        action = np.linspace(-0.3, 0.3, 14, dtype=np.float32)
        next_frame = replay.step(action).frame

        np.testing.assert_allclose(initial.observation[6:20], joint_position - home)
        np.testing.assert_allclose(
            next_frame.observation[:6], [0.1, 0.2, 0.3, 0, -1, 0]
        )
        np.testing.assert_allclose(next_frame.observation[20:34], joint_velocity)
        np.testing.assert_allclose(next_frame.observation[34:48], action)
        np.testing.assert_allclose(next_frame.observation[48:], command)

        np.testing.assert_allclose(commands[0], joint_position[::-1])
        expected_target = (home + 0.25 * action)[::-1]
        np.testing.assert_allclose(commands[1:], np.tile(expected_target, (3, 1)))
        assert physics_steps == [2, 2, 2, 2]
        assert next_frame.simulation_step == 8
        assert next_frame.simulation_time == pytest.approx(0.02)
    finally:
        replay.close()
