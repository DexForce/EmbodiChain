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

"""Unit tests for JointOrderBridge and MotionPolicyAdapterController."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from dexsim.kit.motion_policy import JointCommand, PolicyOutput

from embodichain.lab.gym.utils.control_timing import resolve_control_timing
from embodichain.lab.policy.controller import (
    JointOrderBridge,
    MotionPolicyAdapterController,
)
from embodichain.policy_registry import (
    PolicyInterfaceSpec,
    PolicyRuntimeSpec,
    PolicySpec,
    RobotBindingSpec,
)

pytestmark = pytest.mark.no_sim


class _FakeRobot:
    def __init__(self, joint_names: tuple[str, ...]) -> None:
        self.uid = "fake_robot"
        self.joint_names = list(joint_names)
        self.link_names = ["base"]
        self.device = torch.device("cpu")
        self._qpos = torch.tensor([[0.1, 0.2, 0.3]], dtype=torch.float32)
        self._qvel = torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float32)
        self.body_data = SimpleNamespace(
            root_pose=torch.tensor([[0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0]]),
            root_lin_vel=torch.tensor([[0.1, 0.0, 0.0]]),
            root_ang_vel=torch.tensor([[0.0, 0.0, 0.2]]),
        )
        self.applied: list[tuple[np.ndarray, list[int] | None]] = []

    def get_qpos(self) -> torch.Tensor:
        return self._qpos

    def get_qvel(self) -> torch.Tensor:
        return self._qvel

    def set_qpos(
        self,
        qpos: torch.Tensor,
        joint_ids: list[int] | None = None,
        target: bool = True,
    ) -> None:
        assert target is True
        self.applied.append((qpos.detach().cpu().numpy().copy(), joint_ids))


class _EchoAdapter:
    def __init__(self) -> None:
        self.setup_context: Any | None = None
        self.reset_called = False
        self.closed = False
        self.last_command: Any | None = None

    def setup(self, context: Any) -> None:
        self.setup_context = context

    def reset(self, frame: Any) -> None:
        self.reset_called = True
        self.last_command = frame.controls.get("command")

    def infer(self, frame: Any) -> PolicyOutput:
        self.last_command = frame.controls.get("command")
        cmd_scale = (
            float(self.last_command[0]) if self.last_command is not None else 0.0
        )
        return PolicyOutput(
            action=JointCommand(
                joint_names=("j2", "j0"),
                position=np.asarray([cmd_scale, -cmd_scale], dtype=np.float32),
            ),
            termination_reason="done_test" if frame.control_step >= 1 else None,
        )

    def metrics(self) -> dict[str, float]:
        return {
            "vx_cmd": (
                float(self.last_command[0]) if self.last_command is not None else 0.0
            )
        }

    def close(self) -> None:
        self.closed = True


def test_joint_order_bridge_remaps_and_validates() -> None:
    """JointOrderBridge maps arbitrary subsets and rejects missing/duplicate names."""
    bridge = JointOrderBridge(("j0", "j1", "j2"), ("j2", "j0"))
    assert bridge.robot_joint_ids == (2, 0)
    assert np.allclose(bridge.to_policy(np.array([10.0, 20.0, 30.0])), [30.0, 10.0])
    scattered = bridge.to_robot(np.array([5.0, 1.0]), base=np.array([0.0, 9.0, 0.0]))
    assert np.allclose(scattered, [1.0, 9.0, 5.0])

    with pytest.raises(ValueError, match="missing required policy joints"):
        JointOrderBridge(("j0", "j1"), ("j0", "j9"))
    with pytest.raises(ValueError, match="unique"):
        JointOrderBridge(("j0", "j0"), ("j0",))


def test_motion_policy_adapter_controller_lifecycle() -> None:
    """MotionPolicyAdapterController binds, clips commands, steps, remaps joints, and closes."""
    spec = PolicySpec(
        policy_id="echo-policy",
        title="Echo",
        description="Echo test policy",
        family="custom",
        provider_path="test:Provider",
        robot=RobotBindingSpec(robot_id="Fake"),
        runtime=PolicyRuntimeSpec(
            physics_backends=("default",),
            default_physics_backend="default",
            physics_dt=0.005,
            sim_steps_per_control=4,
        ),
        interface=PolicyInterfaceSpec(
            kind="velocity_command",
            default_command=(0.2, 0.0, 0.0),
            command_bounds=((-1.0, -0.5, -1.0), (1.0, 0.5, 1.0)),
        ),
    )
    timing = resolve_control_timing(physics_dt=0.005, sim_steps_per_control=4)
    adapter = _EchoAdapter()
    controller = MotionPolicyAdapterController(
        policy_spec=spec,
        control_timing=timing,
        adapter=adapter,
    )
    robot = _FakeRobot(("j0", "j1", "j2"))
    sim = SimpleNamespace(cfg=SimpleNamespace(physics_dt=0.005))

    controller.bind(robot, sim=sim)
    assert adapter.setup_context.robot.joint_names == ("j0", "j1", "j2")

    # Command is clipped to declared bounds.
    controller.reset(command=(5.0, 0.0, 0.0))
    assert adapter.reset_called
    assert np.allclose(adapter.last_command, [1.0, 0.0, 0.0])

    first = controller.step()
    assert not first.terminated
    assert first.metrics["vx_cmd"] == pytest.approx(1.0)
    assert len(robot.applied) == 1
    applied_values, applied_ids = robot.applied[0]
    assert applied_ids == [2, 0]
    assert np.allclose(applied_values, [[1.0, -1.0]])

    second = controller.step()
    assert second.terminated
    assert second.termination_reason == "done_test"

    controller.close()
    assert adapter.closed

    # Mismatched simulation dt fails fast at bind.
    bad_sim = SimpleNamespace(cfg=SimpleNamespace(physics_dt=0.01))
    with pytest.raises(ValueError, match="physics_dt"):
        controller.bind(robot, sim=bad_sim)
