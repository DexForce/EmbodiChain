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

"""Small CUDA integration test of the public fluid lifecycle."""

from __future__ import annotations

import gc
import json
from pathlib import Path
import subprocess
import sys
import traceback

import pytest
import torch
from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import (
    CableObjectCfg,
    FluidObjectCfg,
    FluidSpawnCfg,
    FluidRenderCfg,
    NewtonPhysicsCfg,
    RenderCfg,
)

pytestmark = [pytest.mark.gpu, pytest.mark.subprocess_sim]


def _fluid_case_key(num_envs: int, automatic: bool) -> str:
    return f"{num_envs}-{int(automatic)}"


@pytest.fixture(scope="module")
def _fluid_lifecycle_reports(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> dict[str, dict[str, object]]:
    """Run all selected fluid lifecycle configurations in one NoRender subprocess."""
    from dexsim.engine.newton_physics import DexUniSolverCfg

    if "sph_cfg" not in getattr(DexUniSolverCfg, "__dataclass_fields__", {}):
        pytest.skip("This DexSim build lacks DexUni fluid composition.")
    selected = [
        (int(item.callspec.params["num_envs"]), bool(item.callspec.params["automatic"]))
        for item in request.session.items
        if getattr(item, "function", None)
        is TestFluidRuntime.test_prepare_write_reset_and_repeat
    ]
    assert selected
    # Include the single-env reference in the same worker whenever a multi-env
    # case is selected so we never launch a duplicate reference subprocess.
    cases: list[tuple[int, bool]] = []
    for num_envs, automatic in selected:
        if (num_envs, automatic) not in cases:
            cases.append((num_envs, automatic))
        if num_envs > 1 and (1, automatic) not in cases:
            cases.append((1, automatic))
    if any(num_envs > 1 for num_envs, _ in cases):
        from dexsim.engine.newton_physics.solver_runtime import ensure_solver_available

        ensure_solver_available("dexuni")
    result_path = tmp_path_factory.mktemp("fluid-runtime") / "batch.json"
    result = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            str(result_path),
            json.dumps(cases),
        ],
        capture_output=True,
        text=True,
        timeout=180 * len(cases),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result_path.is_file(), result.stdout + result.stderr
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    assert all(row["cleanup_passed"] is True for row in payload["results"])
    return {row["key"]: row for row in payload["results"]}


class TestFluidRuntime:
    @pytest.mark.parametrize(
        "num_envs,automatic",
        [(1, False), (2, False), (1, True)],
        ids=["single-explicit", "two-explicit", "single-default"],
    )
    def test_prepare_write_reset_and_repeat(
        self,
        _fluid_lifecycle_reports: dict[str, dict[str, object]],
        num_envs: int,
        automatic: bool,
    ) -> None:
        entry = _fluid_lifecycle_reports[_fluid_case_key(num_envs, automatic)]
        assert entry["status"] == "passed", entry.get("error", entry)
        state = entry["state"]
        assert state["num_particles"] == 64
        assert state["num_envs"] == num_envs
        assert state["automatic"] is automatic
        if num_envs > 1:
            ref_entry = _fluid_lifecycle_reports[_fluid_case_key(1, automatic)]
            assert ref_entry["status"] == "passed", ref_entry.get("error", ref_entry)
            reference = ref_entry["state"]
            assert reference["num_particles"] == 64
            assert reference["num_envs"] == 1
            assert reference["automatic"] is automatic
            torch.testing.assert_close(
                torch.tensor(state["first_velocity"]),
                torch.tensor(reference["first_velocity"]),
                rtol=1e-4,
                atol=1e-5,
            )


def _run_fluid_lifecycle(num_envs: int, automatic: bool) -> dict[str, object]:
    """Run the complete NoRender lifecycle in a fresh native process."""
    from dexsim.engine.newton_physics import DexUniSolverCfg
    from dexsim.engine.newton_physics.backend_registry import get_newton_backend
    from embodichain.lab.sim.cfg import RigidObjectCfg
    from embodichain.lab.sim.shapes import CubeCfg

    sim = SimulationManager(
        SimulationManagerCfg(
            headless=True,
            device="cuda",
            num_envs=num_envs,
            # The two fluid volumes overlap in world space. DexUni fluid worlds must
            # remain isolated even when their particles are nearby.
            arena_space=0.02,
            physics_dt=0.001,
            render_cfg=RenderCfg(renderer="no-render"),
            physics_cfg=NewtonPhysicsCfg(
                num_substeps=2,
                collision_cfg=None,
                solver_cfg=(
                    None
                    if automatic
                    else DexUniSolverCfg(
                        sph_cfg={
                            "sph_method": "dfsph",
                            "particle_support_radius": 0.0225,
                            "volume_map_boundary_enabled": False,
                        }
                    )
                ),
            ),
        )
    )
    fluid = rigid = moving = None
    try:
        rigid = sim.add_rigid_object(
            RigidObjectCfg(
                uid="boundary", body_type="kinematic", shape=CubeCfg(size=[0.1] * 3)
            )
        )
        moving = sim.add_rigid_object(
            RigidObjectCfg(
                uid="moving",
                body_type="dynamic",
                init_pos=(0.2, 0.0, 1.0),
                shape=CubeCfg(size=[0.04] * 3),
            )
        )
        fluid = sim.add_fluid_object(
            FluidObjectCfg(
                uid="water",
                particle_spacing=0.01,
                init_pos=(0.0, 0.0, 1.0),
                spawn=FluidSpawnCfg(kind="box", size=(0.04, 0.04, 0.04)),
                render=FluidRenderCfg(mode="none"),
            )
        )
        with pytest.raises(NotImplementedError, match="same arena"):
            sim.add_cable_object(
                CableObjectCfg(
                    uid="wire",
                    points=[[0, 0, 0], [0, 0, 0.1], [0, 0, 0.2]],
                    radius=0.01,
                )
            )
        assert "wire" not in sim.asset_uids
        with pytest.raises(RuntimeError, match="prepare"):
            _ = fluid.data
        sim.prepare()
        backend = get_newton_backend(sim.spawn_result.world)
        assert backend.solver_type == "dexuni"
        assert backend.sph_solver is not None
        assert backend.cfg.solver_cfg.sph_cfg.sph_method == "dfsph"
        assert sim.get_fluid_object("water") is fluid
        assert sim.get_asset("water") is fluid
        assert fluid.num_particles == 64
        original = fluid.data.default_particle_state_w
        assert original.shape == (num_envs, 64, 6)
        if num_envs > 1:
            assert torch.cdist(original[0, :, :3], original[1, :, :3]).min() < 0.0225
        sim.update(step=3, render_final_step=False)
        first = fluid.data.particle_state_w
        assert torch.isfinite(first).all()
        assert torch.all(first[..., 2].mean(dim=1) < original[..., 2].mean(dim=1))
        diagnostics = sim.get_fluid_diagnostics("water")
        assert diagnostics["particle_density"].shape == (num_envs, 64)
        assert torch.isfinite(diagnostics["particle_density"]).all()
        if num_envs > 1:
            torch.testing.assert_close(
                first[0, :, 3:], first[1, :, 3:], rtol=1e-4, atol=1e-5
            )
            body_before = moving.body_state.clone()
            fluid.reset(env_ids=[0])
            torch.testing.assert_close(moving.body_state, body_before, rtol=0, atol=0)
            selected = fluid.data.particle_state_w
            torch.testing.assert_close(selected[0], original[0], rtol=0, atol=0)
            torch.testing.assert_close(selected[1:], first[1:], rtol=0, atol=0)
            sim.update(step=3, render_final_step=False)
            continued = fluid.data.particle_state_w
            torch.testing.assert_close(continued[0], first[0], rtol=1e-5, atol=1e-6)
            assert continued[1, :, 2].mean() < first[1, :, 2].mean()
            sim.reset_objects_state(env_ids=[1])
            selected = fluid.data.particle_state_w
            torch.testing.assert_close(selected[0], continued[0], rtol=0, atol=0)
            torch.testing.assert_close(selected[1], original[1], rtol=0, atol=0)
        sim.reset_objects_state()
        torch.testing.assert_close(fluid.data.particle_state_w, original)
        sim.update(step=3, render_final_step=False)
        torch.testing.assert_close(
            fluid.data.particle_state_w, first, rtol=1e-5, atol=1e-6
        )
        with pytest.raises(NotImplementedError, match="before prepare"):
            sim.add_fluid_object(FluidObjectCfg(uid="late"))
        return {
            "num_particles": fluid.num_particles,
            "num_envs": num_envs,
            "automatic": automatic,
            "first_velocity": first[0, :, 3:].cpu().tolist(),
        }
    finally:
        fluid = rigid = moving = None
        sim.destroy(exit_process=False)
        SimulationManager.flush_cleanup_queue()


def _run_fluid_lifecycle_batch(result_path: Path, cases: list[list[object]]) -> int:
    import dexsim
    from dexsim.engine.newton_physics import teardown_newton_physics

    results: list[dict[str, object]] = []
    for num_envs_raw, automatic_raw in cases:
        num_envs = int(num_envs_raw)
        automatic = bool(automatic_raw)
        errors: list[str] = []
        cleanup_passed = True
        state: dict[str, object] = {}
        try:
            state = _run_fluid_lifecycle(num_envs, automatic)
        except Exception:
            errors.append(traceback.format_exc())
        finally:
            gc.collect()
            try:
                SimulationManager.flush_cleanup_queue()
                teardown_newton_physics()
                assert not SimulationManager._instances
                assert dexsim.get_world_num() == 0
            except Exception:
                cleanup_passed = False
                errors.append(traceback.format_exc())
        row: dict[str, object] = {
            "key": _fluid_case_key(num_envs, automatic),
            "status": "failed" if errors else "passed",
            "cleanup_passed": cleanup_passed,
            "state": state,
        }
        if errors:
            row["error"] = "\n".join(errors)
        results.append(row)
        if not cleanup_passed:
            break
    result_path.write_text(json.dumps({"results": results}) + "\n", encoding="utf-8")
    return (
        0
        if len(results) == len(cases)
        and all(row["cleanup_passed"] is True for row in results)
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(
        _run_fluid_lifecycle_batch(Path(sys.argv[1]), json.loads(sys.argv[2]))
    )
