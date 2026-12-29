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

"""Exercise physical attachment loads, ordered seams and per-arena commands."""

from __future__ import annotations

import gc
import json
import subprocess
import sys
import traceback
from pathlib import Path

import numpy as np
import pytest
import torch

from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import (
    ArticulationCfg,
    ClothPlasticityCfg,
    SurfaceDeformablePhysicsCfg,
    SurfaceElementPropertiesCfg,
    DeformableAttachmentCfg,
    MassPropertiesCfg,
    NewtonCollisionPropertiesCfg,
    NewtonJointDrivePropertiesCfg,
    NewtonPhysicsCfg,
    ParticleCurveDriveCfg,
    ParticleSeamReleaseCfg,
    RenderCfg,
    RigidBodyPhysicsCfg,
    RigidObjectCfg,
    SurfaceDeformableObjectCfg,
    TriangleSurfaceModelCfg,
    TetrahedralModelCfg,
    VolumeDeformableObjectCfg,
)
from embodichain.lab.sim.shapes import CubeCfg, MeshCfg

pytestmark = [pytest.mark.gpu, pytest.mark.subprocess_sim]


def _simulate(graph: bool, solver: dict) -> SimulationManager:
    return SimulationManager(
        SimulationManagerCfg(
            num_envs=2,
            arena_space=2.0,
            headless=True,
            enable_entity_gizmo=False,
            robot_ik_gizmo=None,
            enable_ground_plane=False,
            render_cfg=RenderCfg(renderer="no-render"),
            physics_cfg=NewtonPhysicsCfg(
                device="cuda:0",
                gravity=(0.0, 0.0, 0.0),
                physics_dt=0.001,
                num_substeps=1,
                use_cuda_graph=graph,
                collision_cfg=None,
                solver_cfg={
                    "solver_type": "dexuni",
                    "vbd_options": {"iterations": 12},
                    **solver,
                },
            ),
        )
    )


def _check_mount(graph: bool, joint_file: Path, feedback: float) -> None:
    sim = _simulate(
        graph,
        {
            "mujoco_articulation_paths": [f"arena_{i}/carriage" for i in range(2)],
            "coupling": "two_way",
            "coupling_options": {"proxy_relaxation": feedback},
        },
    )
    try:
        carriage = sim.add_articulation(
            ArticulationCfg(
                uid="carriage",
                fpath=str(joint_file),
                init_qpos=[0.1],
                build_pk_chain=False,
                asset_physics_mode="overlay",
                joint_drive_props=NewtonJointDrivePropertiesCfg(
                    target_mode="none", passive_damping=0.0, stiffness=0.0, damping=0.0
                ),
            )
        )
        points = np.array([[0.04, 0.02, 0.0], [0.06, 0.02, 0.0], [0.04, 0.04, 0.0]])
        cloth = sim.add_deformable_object(
            SurfaceDeformableObjectCfg(
                uid="cloth",
                particle_radius=0.001,
                model=TriangleSurfaceModelCfg(
                    shape=MeshCfg(vertices=points, triangles=[[0, 1, 2]]),
                    particle_masses=0.01,
                    particle_selections={"mount": [1, 0]},
                ),
            )
        )
        soft_points = np.array(
            [
                [-0.04, 0.02, 0.0],
                [-0.06, 0.02, 0.0],
                [-0.04, 0.04, 0.0],
                [-0.04, 0.02, 0.02],
            ]
        )
        soft = sim.add_deformable_object(
            VolumeDeformableObjectCfg(
                uid="pad",
                particle_radius=0.001,
                model=TetrahedralModelCfg(
                    shape=MeshCfg(vertices=soft_points),
                    tetrahedra=[[0, 2, 1, 3]],
                    particle_masses=0.01,
                    particle_selections={"mount": [0, 1]},
                ),
            )
        )
        for obj in (cloth, soft):
            sim.add_deformable_attachment(
                DeformableAttachmentCfg(
                    uid=obj.uid + "_mount",
                    source=obj.uid,
                    target="carriage",
                    link_name="slider",
                    particles="mount",
                    stiffness=200.0,
                    damping=0.1,
                )
            )
        sim.prepare()
        np.testing.assert_array_equal(cloth.get_particle_selection("mount"), [1, 0])
        np.testing.assert_array_equal(soft.get_particle_selection("mount"), [0, 1])
        initial = cloth.data.nodal_state_w.clone()
        q0 = carriage.get_qpos().clone()
        torch.testing.assert_close(q0, torch.full_like(q0, 0.1), rtol=0, atol=1e-7)
        sim.update(step=3)
        torch.testing.assert_close(
            cloth.data.nodal_pos_w, initial[:, :, :3], rtol=0, atol=2e-6
        )
        motion = initial.clone()
        motion[:, :, 4] = 0.2
        cloth.set_nodal_state(motion)
        sim.update(step=16)
        if feedback:
            assert torch.all(carriage.get_qpos() > 0.10001)
            assert torch.all(carriage.get_qvel() > 0.001)
        else:
            torch.testing.assert_close(carriage.get_qpos(), q0, rtol=0, atol=1e-7)
        peer = cloth.data.nodal_state_w[1].clone()
        peer_joint = carriage.get_qpos()[1].clone()
        clock = sim.simulation_time
        sim.reset_objects_state([0])
        assert sim.simulation_time == clock
        torch.testing.assert_close(
            cloth.data.nodal_state_w[0], initial[0], rtol=0, atol=1e-7
        )
        torch.testing.assert_close(cloth.data.nodal_state_w[1], peer, rtol=0, atol=0)
        torch.testing.assert_close(carriage.get_qpos()[1], peer_joint, rtol=0, atol=0)
        torch.testing.assert_close(carriage.get_qpos()[0], q0[0], rtol=0, atol=1e-7)
        if graph:
            sim.update(step=2)
            assert sim.physics.cuda_graph_status == "captured"
    finally:
        sim.close()


def _check_controls(graph: bool) -> None:
    sim = _simulate(graph, {"mujoco_articulations": ()})
    try:
        points = [
            [0, 0, 0.4],
            [0.02, 0, 0.4],
            [0, 0.02, 0.4],
            [0.03, 0, 0.4],
            [0.05, 0, 0.4],
            [0.03, 0.02, 0.4],
        ]
        cloth = sim.add_deformable_object(
            SurfaceDeformableObjectCfg(
                uid="fabric",
                particle_radius=0.0001,
                model=TriangleSurfaceModelCfg(
                    shape=MeshCfg(vertices=points, triangles=[[0, 1, 2], [3, 4, 5]]),
                    particle_masses=0.02,
                    attrs=SurfaceDeformablePhysicsCfg(
                        plasticity=ClothPlasticityCfg(tri_yield_strain=0.5)
                    ),
                    particle_selections={
                        "lip": [1, 2],
                        "opposite": [3, 5],
                        "rail": [0, 1],
                    },
                ),
            )
        )
        slider = sim.add_rigid_object(
            RigidObjectCfg(
                uid="slider",
                body_type="dynamic",
                init_pos=(0, 0.002, 0.4),
                shape=CubeCfg(size=[0.001] * 3),
                attrs=RigidBodyPhysicsCfg(
                    mass_props=MassPropertiesCfg(mass=0.03, inertia=[0.001] * 3),
                    collision_props=NewtonCollisionPropertiesCfg(
                        has_particle_collision=False
                    ),
                ),
            )
        )
        sim.add_deformable_attachment(
            DeformableAttachmentCfg(
                uid="zip",
                source="fabric",
                target="fabric",
                particles="lip",
                target_particles="opposite",
                stiffness=400.0,
                damping=0.1,
            )
        )
        release = sim.add_deformable_control(
            ParticleSeamReleaseCfg(uid="open", attachment="zip")
        )
        drive = sim.add_deformable_control(
            ParticleCurveDriveCfg(
                uid="pull",
                source="fabric",
                target="slider",
                particle_curves=["rail"],
                body_points=[[0, 0, 0]],
                stiffness=5.0,
                damping=0.0,
            )
        )
        sim.prepare()
        initial = cloth.data.nodal_state_w.clone()
        start = slider.get_local_pose().clone()
        sim.get_deformable_controls("open", [0])[0].set_progress(0.5)
        drive[0].set_progress(0.8)
        drive[1].set_progress(0.3)
        sim.update(step=9)
        assert slider.get_local_pose()[0, 0] > start[0, 0] + 1e-5
        assert cloth.data.nodal_vel_w[0, :, 0].sum() < 0.0
        assert [c.progress for c in release] == [0.5, 0.0]
        peer = cloth.data.nodal_state_w[1].clone()
        peer_pose = slider.get_local_pose()[1].clone()
        release[1].set_progress(1.0)
        for excluded in ("open", "pull", "zip"):
            with pytest.raises(NotImplementedError, match="cannot be excluded"):
                sim.reset_objects_state([0], excluded_uids=["slider", excluded])
        assert [c.progress for c in release] == [0.5, 1.0]
        assert [c.progress for c in drive] == [0.8, 0.3]
        sim.reset_objects_state([0])
        assert [c.progress for c in release] == [0.0, 1.0]
        assert [c.progress for c in drive] == [0.0, 0.3]
        torch.testing.assert_close(
            cloth.data.nodal_state_w[0], initial[0], rtol=0, atol=1e-7
        )
        torch.testing.assert_close(cloth.data.nodal_state_w[1], peer, rtol=0, atol=0)
        torch.testing.assert_close(
            slider.get_local_pose()[1], peer_pose, rtol=0, atol=0
        )
        sim.update(step=3)
        assert torch.any(cloth.data.nodal_state_w[1] != peer)
        if graph:
            assert sim.physics.cuda_graph_status == "captured"
    finally:
        sim.close()


def _check_plasticity(graph: bool, joint_file: Path) -> None:
    """Reset one of two yielded sheets in one replica, leaving the drive intact."""
    sim = _simulate(
        graph,
        {
            "mujoco_articulation_paths": ("arena_0/carriage", "arena_1/carriage"),
            "coupling": "two_way",
        },
    )
    try:
        carriage = sim.add_articulation(
            ArticulationCfg(
                uid="carriage",
                fpath=str(joint_file),
                init_qpos=[0.0],
                build_pk_chain=False,
                asset_physics_mode="overlay",
                joint_drive_props=NewtonJointDrivePropertiesCfg(
                    target_mode="position", stiffness=500.0, damping=10.0
                ),
            )
        )
        sheets = [
            sim.add_deformable_object(
                SurfaceDeformableObjectCfg(
                    uid=name,
                    init_pos=(0.0, y, 0.5),
                    particle_radius=0.001,
                    particle_flags=[0, 0, 0, 1],
                    model=TriangleSurfaceModelCfg(
                        shape=MeshCfg(
                            vertices=[
                                (0.0, -0.06, 0.0),
                                (0.0, 0.06, 0.0),
                                (-0.06, 0.0, 0.0),
                                (0.06, 0.0, 0.0),
                            ],
                            triangles=[[0, 1, 2], [1, 0, 3]],
                        ),
                        attrs=SurfaceDeformablePhysicsCfg(
                            density=0.5,
                            surface_props=SurfaceElementPropertiesCfg(
                                tri_ke=3000.0,
                                tri_ka=3000.0,
                                tri_kd=0.01,
                                edge_ke=0.02,
                                edge_kd=0.001,
                            ),
                            plasticity=ClothPlasticityCfg(edge_bend_yield_angle=0.08),
                        ),
                    ),
                )
            )
            for name, y in (("first", 0.0), ("second", 0.3))
        ]
        sim.prepare()
        carriage.set_qpos(torch.full((2, 1), 0.05, device=sim.device), target=True)
        for sheet in sheets:
            loaded = sheet.data.default_nodal_state_w
            loaded[:, 3, 0] = loaded[:, 0, 0] + 0.036
            loaded[:, 3, 2] += 0.048
            sheet.set_nodal_state(loaded)
        sim.update(step=20)
        first, second = sheets
        links = ["slider", "base"]
        rows = torch.tensor([1, 0], device=sim.device)
        friction = torch.tensor([[0.21, 0.32], [0.43, 0.54]], device=sim.device)
        assert (
            sim.set_newton_contact_properties(
                "carriage",
                link_names=links,
                env_ids=rows,
                dynamic_friction=friction,
                kd=[10.0, 20.0],
            )
            == 2
        )
        actual_fields = sim.get_newton_contact_properties(
            "carriage", link_names=links[::-1], fields=["dynamic_friction", "kd"]
        )
        torch.testing.assert_close(
            actual_fields["dynamic_friction"], friction.flip((0, 1))
        )
        torch.testing.assert_close(
            actual_fields["kd"],
            torch.tensor([[20.0, 20.0], [10.0, 10.0]], device=sim.device),
        )
        invalid = friction.clone()
        invalid[-1, -1] = float("nan")
        with pytest.raises(ValueError, match="mu"):
            sim.set_newton_contact_properties(
                "carriage",
                link_names=links,
                env_ids=rows,
                dynamic_friction=invalid,
                kd=30.0,
            )
        with torch.cuda.stream(torch.cuda.Stream(device=sim.device)):
            unchanged = sim.get_newton_contact_properties(
                "carriage", link_names=links[::-1], fields=["dynamic_friction", "kd"]
            )
            for name, reference in actual_fields.items():
                torch.testing.assert_close(unchanged[name], reference)
        assert (
            sim.set_newton_contact_properties(
                "carriage", link_name="slider", env_ids=[0], dynamic_friction=0.72
            )
            == 1
        )
        sim.update(step=1)
        assert torch.all(second.data.nodal_pos_w[:, 3, 2] > 0.52)
        other_env = first.data.nodal_state_w[1].clone()
        neighbor = second.data.nodal_state_w.clone()
        actual = carriage.get_qpos().clone()
        target = carriage.get_qpos(target=True).clone()
        clock = sim.simulation_time, sim.physics_step_index
        first.reset([0])
        torch.testing.assert_close(
            first.data.nodal_state_w[0], first.data.default_nodal_state_w[0]
        )
        torch.testing.assert_close(
            first.data.nodal_state_w[1], other_env, rtol=0, atol=0
        )
        torch.testing.assert_close(second.data.nodal_state_w, neighbor, rtol=0, atol=0)
        sim.reset_objects_state([1], excluded_uids=["carriage", "first"])
        torch.testing.assert_close(
            second.data.nodal_state_w[1], second.data.default_nodal_state_w[1]
        )
        torch.testing.assert_close(
            second.data.nodal_state_w[0], neighbor[0], rtol=0, atol=0
        )
        torch.testing.assert_close(carriage.get_qpos(), actual, rtol=0, atol=0)
        torch.testing.assert_close(
            carriage.get_qpos(target=True), target, rtol=0, atol=0
        )
        assert (sim.simulation_time, sim.physics_step_index) == clock
        sim.update(step=6)
        assert first.data.nodal_pos_w[0, 3, 2].item() == pytest.approx(0.5, abs=1.0e-5)
        assert second.data.nodal_pos_w[0, 3, 2] > 0.52
        sim.reset_objects_state()
        torch.testing.assert_close(
            first.data.nodal_state_w, first.data.default_nodal_state_w
        )
        torch.testing.assert_close(
            second.data.nodal_state_w, second.data.default_nodal_state_w
        )
    finally:
        sim.close()


def _deformable_key(case: str, graph: bool) -> str:
    return f"{case}-{int(graph)}"


@pytest.fixture(scope="module")
def _deformable_reports(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> dict[str, dict[str, object]]:
    """Run all selected deformable attachment cases in one NoRender subprocess."""
    import dexsim.spawn as spawn

    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for DexUni deformable connections.")
    if not hasattr(spawn, "AttachmentDesc"):
        pytest.skip("This DexSim SDK predates deformable attachments.")
    cases = [
        (str(item.callspec.params["case"]), bool(item.callspec.params["graph"]))
        for item in request.session.items
        if getattr(item, "obj", None) is test_deformable_connections
    ]
    assert cases
    work_dir = tmp_path_factory.mktemp("deformable-attachments")
    joint_file = work_dir / "carriage.urdf"
    joint_file.write_text(
        """<robot name="carriage"><link name="base">
<collision><origin xyz="0 0 -2"/><geometry><sphere radius=".001"/></geometry></collision></link>
<link name="slider"><inertial><mass value="0.4"/><inertia ixx=".002" iyy=".002" izz=".002" ixy="0" ixz="0" iyz="0"/></inertial>
<collision><origin xyz="0 0 -1"/><geometry><sphere radius=".001"/></geometry></collision></link>
<joint name="slide" type="prismatic"><parent link="base"/><child link="slider"/>
<axis xyz="0 1 0"/><limit lower="-.5" upper=".5" effort="5" velocity="2"/></joint></robot>""",
        encoding="utf-8",
    )
    report_path = work_dir / "report.json"
    child = subprocess.run(
        [
            sys.executable,
            __file__,
            json.dumps(cases),
            str(joint_file),
            str(report_path),
        ],
        capture_output=True,
        text=True,
        timeout=280 * len(cases),
    )
    assert child.returncode == 0, child.stdout + child.stderr
    assert report_path.is_file(), child.stdout + child.stderr
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert all(row["cleanup_passed"] is True for row in payload["results"])
    return {str(row["key"]): row for row in payload["results"]}


@pytest.mark.parametrize("case", ["mount", "controls", "plasticity"])
@pytest.mark.parametrize("graph", [False, True])
def test_deformable_connections(
    case: str,
    graph: bool,
    _deformable_reports: dict[str, dict[str, object]],
) -> None:
    entry = _deformable_reports[_deformable_key(case, graph)]
    assert entry["status"] == "passed", entry.get("error", entry)


def _run_deformable_batch(
    cases: list[list[object]], joint_file: Path, report_path: Path
) -> int:
    import dexsim
    from dexsim.engine.newton_physics import teardown_newton_physics

    results: list[dict[str, object]] = []
    for case_raw, graph_raw in cases:
        case = str(case_raw)
        graph = bool(graph_raw)
        errors: list[str] = []
        cleanup_passed = True
        try:
            if case == "controls":
                _check_controls(graph)
            elif case == "plasticity":
                _check_plasticity(graph, joint_file)
            else:
                for feedback in (0.0, 1.0):
                    _check_mount(graph, joint_file, feedback)
        except Exception:
            errors.append(traceback.format_exc())
        finally:
            gc.collect()
            try:
                teardown_newton_physics()
                assert not SimulationManager._instances
                assert dexsim.get_world_num() == 0
            except Exception:
                cleanup_passed = False
                errors.append(traceback.format_exc())
        row: dict[str, object] = {
            "key": _deformable_key(case, graph),
            "status": "failed" if errors else "passed",
            "cleanup_passed": cleanup_passed,
        }
        if errors:
            row["error"] = "\n".join(errors)
        results.append(row)
        if not cleanup_passed:
            break
    report_path.write_text(json.dumps({"results": results}), encoding="utf-8")
    return (
        0
        if len(results) == len(cases)
        and all(row["cleanup_passed"] is True for row in results)
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(
        _run_deformable_batch(
            json.loads(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
        )
    )
