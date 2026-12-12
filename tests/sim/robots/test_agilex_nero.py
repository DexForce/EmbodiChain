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

"""Exercise the Nero asset through the catalog and simulation."""

from __future__ import annotations

import json

import pytest
import torch
from dexsim.types import DriveType

from embodichain.extensions.robots import AgilexNeroCfg
from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import DefaultPhysicsCfg
from embodichain.lab.sim.motion.solvers import SSIKSolver
from embodichain.robot_registry import resolve_robot_cfg

pytestmark = [pytest.mark.slow, pytest.mark.requires_sim]

_JOINTS = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "joint7"]
_ELBOW_LIMITS = (-1.01, 2.14)  # Asymmetric joint4 limits from the official URDF.
_URDF_MAX_EFFORT = 100.0
_URDF_MAX_VELOCITY = 5.0


class TestAgilexNero:
    def setup_method(self) -> None:
        self.sim = SimulationManager(
            SimulationManagerCfg(
                headless=True,
                device="cpu",
                physics_cfg=DefaultPhysicsCfg(device="cpu", physics_dt=0.001),
                startup_summary="off",
                robot_ik_gizmo=None,
            ),
            requires_native_renderer=False,
        )

    def teardown_method(self) -> None:
        self.sim.destroy(exit_process=False)
        SimulationManager.flush_cleanup_queue()

    def test_flange_kinematics_and_joint_drives(self) -> None:
        cfg = resolve_robot_cfg("AgilexNero")
        assert type(cfg) is AgilexNeroCfg
        cfg = AgilexNeroCfg.from_dict(json.loads(json.dumps(cfg.to_dict())))
        cfg.validate()

        chain = cfg.build_pk_serial_chain()["arm"]
        assert chain.get_joint_parameter_names() == cfg.control_parts["arm"] == _JOINTS
        assert (chain.low[3], chain.high[3]) == pytest.approx(_ELBOW_LIMITS)

        robot = self.sim.add_robot(cfg)
        self.sim.prepare()
        solver = robot.get_solver("arm")
        assert isinstance(solver, SSIKSolver)
        assert (solver.cfg.backend, solver.cfg.geometry_mode, solver.family) == (
            "warp",
            "strict",
            "srs",
        )
        assert robot.get_qpos_limits(name="arm")[0, 3].tolist() == pytest.approx(
            _ELBOW_LIMITS
        )
        assert robot.get_joint_drive_type() == [[DriveType.FORCE] * len(_JOINTS)]
        arm_ids = robot.get_joint_ids(name="arm")
        torch.testing.assert_close(
            robot.get_joint_drive(joint_ids=arm_ids)[2],
            torch.full((1, len(_JOINTS)), _URDF_MAX_EFFORT),
        )
        torch.testing.assert_close(
            robot.get_qvel_limits(name="arm"),
            torch.full((1, len(_JOINTS)), _URDF_MAX_VELOCITY),
        )

        home = robot.get_qpos(name="arm").clone()
        target = home + torch.tensor([[0.2, 0.15, -0.12, 0.3, 0.15, -0.1, 0.12]])
        robot.set_qpos(target, name="arm")
        self.sim.update(step=1000, render_final_step=False)
        measured = robot.get_qpos(name="arm")
        torch.testing.assert_close(measured, target, atol=0.06, rtol=0)

        flange_pose = robot.get_link_pose("flange_link", to_matrix=True)
        fk = robot.compute_fk(measured, name="arm", to_matrix=True)
        torch.testing.assert_close(fk, flange_pose, atol=2e-5, rtol=0)
        success, solution = robot.compute_ik(fk, joint_seed=home, name="arm")
        assert success.item()
        recovered = robot.compute_fk(
            solution.reshape(1, len(_JOINTS)), name="arm", to_matrix=True
        )
        torch.testing.assert_close(recovered, fk, atol=1e-3, rtol=0)


if __name__ == "__main__":
    from embodichain.lab.scripts.preview_robot import cli

    cli(["--robot", "AgilexNero"])
