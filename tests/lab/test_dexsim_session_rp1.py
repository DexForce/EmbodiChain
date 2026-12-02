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

"""Guard the finite RP1 reference horizon and its host clock contract."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from dexsim.kit.motion_policy.types import PolicyContext, RobotDescription

from embodichain.lab.sim.dexsim_session.rp1 import RP1StepUpAdapter


def test_rp1_clock_matches_training_grid() -> None:
    adapter = RP1StepUpAdapter.__new__(RP1StepUpAdapter)
    adapter.actor = Mock()
    robot = RobotDescription(("right", "left"), ("base",), "base")
    with pytest.raises(ValueError, match="grid"):
        adapter.setup(PolicyContext(robot, 0.01, 2, 0.02))
    adapter.setup(PolicyContext(robot, 0.005, 4, 0.02))
    adapter.actor.joint_indices.assert_called_once_with(robot.joint_names)


def test_final_command_is_emitted_once_then_terminates() -> None:
    adapter = RP1StepUpAdapter.__new__(RP1StepUpAdapter)
    adapter.reference = SimpleNamespace(control_steps=400)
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
    assert adapter.infer(frame).termination_reason == "reference complete"
    assert adapter.metrics()["commands"] == 400
    adapter.actor.step.assert_called_once()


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
    adapter = RP1StepUpAdapter.__new__(RP1StepUpAdapter)
    adapter.crate, adapter.platform = "/crate", "/platform"
    adapter.reference = SimpleNamespace(payload_kg=1.5)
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
