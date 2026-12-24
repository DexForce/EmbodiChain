# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for optional Newton Neural solver admission and lifecycle."""

from __future__ import annotations

import builtins
from collections.abc import Iterator
from contextlib import contextmanager
import math
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
import warp as wp

from embodichain.extensions.solvers.physics.newton_neural.provider import (
    NewtonNeuralProvider,
)
from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import (
    ArticulationCfg,
    NewtonCollisionPipelineCfg,
    NewtonPhysicsCfg,
    RenderCfg,
)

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
        NewtonNeuralProvider().register_custom_attributes(
            None, {"checkpoint": str(tmp_path / "model.pt")}
        )


@pytest.mark.no_sim
def test_provider_option_validation_and_class_capabilities(tmp_path):
    caps = NewtonNeuralProvider.capabilities
    assert caps.reset
    assert caps.cuda_graph
    assert caps.reduced_coordinates
    assert not caps.contact_reports
    assert not caps.external_wrenches
    assert not caps.runtime_controls
    assert caps.supported_particle_kinds == ()

    provider = NewtonNeuralProvider()
    with pytest.raises(ValueError, match="Unknown newton_neural options"):
        provider.register_custom_attributes(
            None, {"checkpoint": str(tmp_path / "m.pt"), "bad": 1}
        )
    with pytest.raises(ValueError, match="checkpoint file path"):
        provider.register_custom_attributes(None, {})
    with pytest.raises(TypeError, match="Boolean"):
        provider.register_custom_attributes(
            None, {"checkpoint": str(tmp_path / "m.pt"), "compile": 1}
        )


@pytest.mark.no_sim
def test_analytic_plane_contact_kernel_matches_sphere_and_cylinder_geometry():
    from examples.learning.newton_neural._anymal_bench import _analytic_plane_contacts

    # 3 links in 1 world:
    # 0: sphere r=0.03 at z=0.029 -> touching (dist - r = -0.001 <= 0)
    # 1: vertical cylinder r=0.06, h=0.04 at z=0.05 -> NOT touching (0.05 - 0.04 = 0.01 > 0)
    # 2: horizontal cylinder (rotated 90 deg about Y) r=0.06, h=0.04 at z=0.055 -> touching (0.055 - 0.06 = -0.005 <= 0)
    s45 = math.sin(math.pi / 4.0)
    body_q = wp.array(
        [
            wp.transform(wp.vec3(0.0, 0.0, 0.029), wp.quat_identity()),
            wp.transform(wp.vec3(0.0, 0.0, 0.050), wp.quat_identity()),
            wp.transform(wp.vec3(0.0, 0.0, 0.055), wp.quat(0.0, s45, 0.0, s45)),
        ],
        dtype=wp.transform,
        device="cpu",
    )
    hits = wp.zeros(3, dtype=wp.bool, device="cpu")
    wp.launch(
        _analytic_plane_contacts,
        dim=3,
        device="cpu",
        inputs=[
            body_q,
            wp.array([0, 1, 2], dtype=wp.int32, device="cpu"),
            wp.array([wp.vec3(0.0, 0.0, 0.0)] * 3, dtype=wp.vec3, device="cpu"),
            wp.array([wp.vec3(0.0, 0.0, 1.0)] * 3, dtype=wp.vec3, device="cpu"),
            wp.array([0.03, 0.06, 0.06], dtype=wp.float32, device="cpu"),
            wp.array([0.0, 0.04, 0.04], dtype=wp.float32, device="cpu"),
            wp.array([0.0, 0.0, 0.0], dtype=wp.float32, device="cpu"),
            wp.vec3(0.0, 0.0, 1.0),
            0.0,
            3,
            hits,
        ],
    )
    assert hits.numpy().tolist() == [True, False, True]


@contextmanager
def _scene(
    device: str,
    solver: object,
    *,
    dt: float = _DT,
    use_cuda_graph: bool = False,
    collision_cfg: NewtonCollisionPipelineCfg | None = None,
    enable_ground_plane: bool = False,
) -> Iterator:
    sim = SimulationManager(
        SimulationManagerCfg(
            headless=True,
            num_envs=_WORLDS,
            startup_summary="off",
            render_cfg=RenderCfg(renderer="no-render"),
            enable_ground_plane=enable_ground_plane,
            physics_cfg=NewtonPhysicsCfg(
                device=device,
                physics_dt=dt,
                num_substeps=1,
                use_cuda_graph=use_cuda_graph,
                collision_cfg=collision_cfg,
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
        sim.close()


def _build_hinge_checkpoints(tmp_path: Path, device: str) -> tuple[Path, Path, Path]:
    from dexsim.engine.newton_physics.backend_registry import get_newton_backend
    from newton_neural.contacts import ContactInputProbes, ContactInputSet
    from newton_neural.data import TrajectoryBatch
    from newton_neural.models import FlashNeRD
    from newton_neural.systems import SystemArticulation

    plain_ckpt = tmp_path / "hinge_plain.pt"
    probe_ckpt = tmp_path / "hinge_probes.pt"
    set_ckpt = tmp_path / "hinge_set.pt"
    with _scene(device, {"solver_type": "featherstone"}, enable_ground_plane=True) as (
        sim,
        _,
    ):
        model = get_newton_backend(sim.get_world()).model
        system = SystemArticulation.from_model(model)
        q = torch.linspace(-0.2, 0.2, 32).reshape(1, 32, 1).expand(_WORLDS, -1, -1)
        base_frames = {
            "joint_q": q,
            "joint_qd": torch.ones_like(q),
            "joint_target_q": q,
        }

        nerd_plain = FlashNeRD(system, frame_dt=_DT)
        nerd_plain.fit_normalization(
            [TrajectoryBatch(base_frames, torch.ones(_WORLDS, dtype=torch.bool), _DT)]
        )
        nerd_plain.save(plain_ckpt)

        leaf_body = system.spec.body_labels[-1]
        probes = ContactInputProbes(
            [{"body": leaf_body, "point": [0.0, 0.0, 0.0], "radius": 0.02}],
            ground={"normal": [0.0, 0.0, 1.0], "offset": 0.0},
        )
        nerd_probes = FlashNeRD(system, contact_input=probes, frame_dt=_DT)
        probe_frames = {
            **base_frames,
            "contact_probes": torch.zeros((_WORLDS, 32, 1, 8)),
        }
        nerd_probes.fit_normalization(
            [TrajectoryBatch(probe_frames, torch.ones(_WORLDS, dtype=torch.bool), _DT)]
        )
        nerd_probes.save(probe_ckpt)

        contact_set = ContactInputSet.from_system(system)
        nerd_set = FlashNeRD(system, contact_input=contact_set, frame_dt=_DT)
        set_frames = {
            **base_frames,
            "contact_rows": torch.zeros((_WORLDS, 32, contact_set.capacity, 14)),
            "contact_links": torch.full(
                (_WORLDS, 32, contact_set.capacity), -1, dtype=torch.int32
            ),
            "contact_count": torch.zeros((_WORLDS, 32), dtype=torch.int32),
        }
        nerd_set.fit_normalization(
            [TrajectoryBatch(set_frames, torch.ones(_WORLDS, dtype=torch.bool), _DT)]
        )
        nerd_set.save(set_ckpt)
        del model
    return plain_ckpt, probe_ckpt, set_ckpt


def _check_native_checkpoint_controls_and_partial_reset(
    tmp_path: Path, device: str
) -> None:
    pytest.importorskip("newton_neural")
    from dexsim.engine.newton_physics.backend_registry import get_newton_backend

    plain_ckpt, probe_ckpt, set_ckpt = _build_hinge_checkpoints(tmp_path, device)
    named_solver = {
        "solver_type": "newton_neural",
        "options": {"checkpoint": str(plain_ckpt)},
    }
    with pytest.raises(ValueError, match="must match the Newton solver substep"):
        with _scene(device, named_solver, dt=_DT / 2):
            pass

    # ContactInputSet requires an external collision pipeline without reduction.
    set_solver = {
        "solver_type": "newton_neural",
        "options": {"checkpoint": str(set_ckpt)},
    }
    with pytest.raises(ValueError, match="ContactInputSet requires"):
        with _scene(device, set_solver, collision_cfg=None):
            pass
    with _scene(
        device,
        set_solver,
        collision_cfg=NewtonCollisionPipelineCfg(reduce_contacts=False),
        enable_ground_plane=True,
    ) as (sim, _):
        sim.update(step=1)
        # Also verify body-pair reduced contacts are rejected explicitly.
        backend = get_newton_backend(sim.get_world())
        reduced_provider = NewtonNeuralProvider()
        reduced_provider.register_custom_attributes(None, set_solver["options"])
        reduced_contacts = SimpleNamespace(
            rigid_contact_max=16, rigid_contact_body_pair_reduced=True
        )
        reduced_ctx = SimpleNamespace(
            model=backend.model,
            control=backend.control,
            contacts=reduced_contacts,
            device=backend.model.device,
            dt=_DT,
            scene_indices={},
        )
        with pytest.raises(ValueError, match="ContactInputSet requires"):
            reduced_provider.create(reduced_ctx, set_solver["options"])

    # ContactInputProbes runs without an external collision pipeline.
    probe_solver = {
        "solver_type": "newton_neural",
        "options": {"checkpoint": str(probe_ckpt)},
    }
    with _scene(device, probe_solver, collision_cfg=None) as (sim, hinge):
        sim.update(_DT, 1, render_final_step=False)
        assert torch.isfinite(hinge.get_qpos()).all()

    # Verify named entry-point stepping, control readback, selective reset, and close.
    with _scene(device, named_solver, use_cuda_graph=False) as (sim, hinge):
        backend = get_newton_backend(sim.get_world())
        initial = backend.solver.stepper.export_history()
        targets = torch.tensor([[0.25], [0.4]], device=device)
        hinge.set_qpos(targets)
        torch.testing.assert_close(hinge.get_qpos(target=True), targets)
        sim.update(_DT, 2, render_final_step=False)
        eager_qpos = hinge.get_qpos().clone()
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

    # On CUDA, verify outer DexSim CUDA Graph capture with in-place history
    # preservation matches eager stepping and supports fp16 + compile + close.
    if device.startswith("cuda"):
        graphed_solver = {
            "solver_type": "newton_neural",
            "options": {"checkpoint": str(plain_ckpt), "precision": "fp32"},
        }
        with _scene(device, graphed_solver, use_cuda_graph=True) as (sim, hinge):
            backend = get_newton_backend(sim.get_world())
            targets = torch.tensor([[0.25], [0.4]], device=device)
            hinge.set_qpos(targets)
            sim.update(_DT, 2, render_final_step=False)
            assert backend.cuda_graph_status == "captured"
            torch.testing.assert_close(
                hinge.get_qpos(), eager_qpos, atol=1e-5, rtol=1e-4
            )
            del backend

        fp16_probe_solver = {
            "solver_type": "newton_neural",
            "options": {
                "checkpoint": str(probe_ckpt),
                "precision": "fp16",
                "compile": True,
                "use_cuda_graph": False,
            },
        }
        with _scene(
            device, fp16_probe_solver, use_cuda_graph=True, collision_cfg=None
        ) as (sim, hinge):
            backend = get_newton_backend(sim.get_world())
            hinge.set_qpos(torch.tensor([[0.25], [0.4]], device=device))
            sim.update(_DT, 2, render_final_step=False)
            assert backend.cuda_graph_status == "captured"
            assert torch.isfinite(hinge.get_qpos()).all()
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
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


if __name__ == "__main__":
    _check_native_checkpoint_controls_and_partial_reset(Path(sys.argv[1]), sys.argv[2])
