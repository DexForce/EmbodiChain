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

"""Run the CUDA DexUni qualification suite and fail on any skipped case."""

from __future__ import annotations

import sys

import pytest

__all__ = ["main"]


class _RequireExecution:
    def __init__(self) -> None:
        self.skipped: list[str] = []
        self.deselected: list[str] = []
        self.executed: int = 0

    def pytest_collectreport(self, report: pytest.CollectReport) -> None:
        if report.skipped:
            self.skipped.append(report.nodeid)

    def pytest_deselected(self, items: list[pytest.Item]) -> None:
        self.deselected.extend(item.nodeid for item in items)

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if report.skipped:
            self.skipped.append(report.nodeid)
        elif report.when == "call":
            self.executed += 1


def main() -> int:
    """Run the adjoint tests in the current SDK environment from the repo root."""
    gate = _RequireExecution()
    result = pytest.main(
        [
            "-o",
            "addopts=",
            "--run-gpu",
            "-q",
            "-rs",
            "tests/learning/test_diff_mujoco_e2e_gpu.py",
            "tests/gym/envs/test_differentiable_gym.py::test_differentiable_gym_training[dynamics]",
            "tests/sim/test_sim_manager_cfg.py::test_newton_dexuni_adjoint_gradient_mode",
            "tests/sim/test_sim_manager_cfg.py::test_newton_dexuni_adjoint_requires_matching_gradient_mode",
        ],
        plugins=[gate],
    )
    if result == pytest.ExitCode.OK and (
        gate.skipped or gate.deselected or gate.executed == 0
    ):
        print(
            "DexUni qualification requires CUDA and a DexSim build with the MuJoCo adjoint. "
            f"executed={gate.executed}, skipped={len(gate.skipped)}, "
            f"deselected={len(gate.deselected)}.",
            file=sys.stderr,
        )
        return pytest.ExitCode.TESTS_FAILED
    return result


if __name__ == "__main__":
    raise SystemExit(main())
