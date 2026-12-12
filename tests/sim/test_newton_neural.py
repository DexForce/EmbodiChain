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

"""Regression tests for optional Newton Neural solver admission and lifecycle."""

from __future__ import annotations

import builtins
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from embodichain.extensions.solvers.physics.newton_neural import _NewtonNeuralProvider
from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import ArticulationCfg, NewtonPhysicsCfg, RenderCfg

_DT = 0.02
_WORLDS = 2
_HINGE = Path(__file__).resolve().parents[2] / "examples/sim/sensors/state/hinge.urdf"


@pytest.mark.no_sim
def test_optional_dependency_error_is_local_to_provider(monkeypatch, tmp_path):
    old_import = builtins.__import__

    def without_newton_neural(name, *args, **kwargs):
        if name.startswith("newton_neural"):
            raise ModuleNotFoundError(name="newton_neural")
        return old_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_newton_neural)
    with pytest.raises(ImportError, match="optional newton-neural"):
        _NewtonNeuralProvider().register_custom_attributes(
            None, {"checkpoint": str(tmp_path / "model.pt")}
        )


@pytest.mark.no_sim
def test_ppo_replay_rejects_missing_reference_falls():
    pytest.importorskip("newton_neural")
    from examples.learning.newton_neural._qualification import (
        _compare_ppo_replay,
        _compare_replays,
        _HORIZONS,
        _Replay,
    )

    steps, worlds = _HORIZONS[-1], 4
    actions = torch.zeros(steps, worlds, 12)
    pose = torch.zeros(steps + 1, worlds, 7)
    pose[..., 6] = 1.0
    alive = torch.ones(steps, worlds, dtype=torch.bool)
    alive[steps // 2 :, 0] = False
    reference = _Replay(
        actions=actions,
        targets=actions,
        pose=pose,
        velocity=torch.zeros(steps + 1, worlds, 6),
        contact=torch.zeros(steps, worlds, 4, dtype=torch.bool),
        tracking=torch.ones(steps, worlds, 2),
        alive=alive,
    )
    tape = {
        "seed": 142,
        "policy": "ppo.pt",
        "config": "ppo.yaml",
        "targets": reference.targets,
        "initial_pose": reference.pose[0],
        "initial_velocity": reference.velocity[0],
    }
    optimistic = replace(reference, alive=torch.ones_like(alive))
    assert _compare_replays(reference, optimistic)["passed"]
    assert not _compare_ppo_replay(reference, optimistic, tape)["passed"]
    assert _compare_ppo_replay(reference, reference, tape)["passed"]


@contextmanager
def _scene(device: str, solver: object, dt: float = _DT) -> Iterator:
    sim = SimulationManager(
        SimulationManagerCfg(
            headless=True,
            num_envs=_WORLDS,
            startup_summary="off",
            render_cfg=RenderCfg(renderer="no-render"),
            enable_ground_plane=False,
            physics_cfg=NewtonPhysicsCfg(
                device=device,
                physics_dt=dt,
                num_substeps=1,
                use_cuda_graph=False,
                collision_cfg=None,
                solver_cfg=solver,
            ),
        )
    )
    try:
        hinge = sim.add_articulation(
            ArticulationCfg(uid="hinge", fpath=str(_HINGE), init_qpos=[0.15])
        )
        sim.prepare()
        yield sim, hinge
    finally:
        sim.destroy(exit_process=False)
        SimulationManager.flush_cleanup_queue()


def _check_native_checkpoint_controls_and_partial_reset(
    tmp_path: Path, device: str
) -> None:
    pytest.importorskip("newton_neural")
    from dexsim.engine.newton_physics import ProviderNewtonSolverCfg
    from dexsim.engine.newton_physics.backend_registry import get_newton_backend
    from newton_neural.data import TrajectoryBatch
    from newton_neural.models import FlashNeRD
    from newton_neural.systems import SystemArticulation

    baseline = {"solver_type": "featherstone"}
    checkpoint = tmp_path / "hinge.pt"
    with _scene(device, baseline) as (sim, _):
        model = get_newton_backend(sim.get_world()).model
        nerd = FlashNeRD(SystemArticulation.from_model(model), frame_dt=_DT)
        q = torch.linspace(-0.2, 0.2, 32).reshape(1, 32, 1).expand(_WORLDS, -1, -1)
        nerd.fit_normalization(
            [
                TrajectoryBatch(
                    {"joint_q": q, "joint_qd": torch.ones_like(q), "joint_target_q": q},
                    torch.ones(_WORLDS, dtype=torch.bool),
                    _DT,
                )
            ]
        )
        nerd.save(checkpoint)
        del model
    provider = ProviderNewtonSolverCfg(
        provider_factory=_NewtonNeuralProvider, options={"checkpoint": str(checkpoint)}
    )
    with pytest.raises(ValueError, match="must match the Newton solver substep"):
        with _scene(device, provider, dt=_DT / 2):
            pass
    with _scene(device, provider) as (sim, hinge):
        backend = get_newton_backend(sim.get_world())
        initial = backend.solver.stepper.export_history()
        targets = torch.tensor([[0.25], [0.4]], device=device)
        hinge.set_qpos(targets)
        torch.testing.assert_close(hinge.get_qpos(target=True), targets)
        sim.update(_DT, 2, render_final_step=False)
        before = backend.solver.stepper.export_history()
        assert any(
            not torch.equal(initial[key], value) for key, value in before.items()
        )
        untouched = hinge.get_qpos()[1].clone()
        reset_q = torch.tensor([[0.35]], device=device)
        hinge.set_state(env_ids=[0], qpos=reset_q, clear_dynamics=True)
        torch.testing.assert_close(
            hinge.get_qpos(), torch.stack((reset_q[0], untouched))
        )
        for key, value in backend.solver.stepper.export_history().items():
            torch.testing.assert_close(value[0], initial[key][0])
            torch.testing.assert_close(value[1], before[key][1])
        del backend


@pytest.mark.subprocess_sim
@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)]
)
def test_native_checkpoint_controls_and_partial_reset(tmp_path, device):
    pytest.importorskip("newton_neural")
    result = subprocess.run(
        [sys.executable, __file__, str(tmp_path), device],
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr


if __name__ == "__main__":
    _check_native_checkpoint_controls_and_partial_reset(Path(sys.argv[1]), sys.argv[2])
