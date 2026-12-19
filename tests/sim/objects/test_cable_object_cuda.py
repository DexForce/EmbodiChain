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

from __future__ import annotations

import gc
import json
from pathlib import Path
import subprocess
import sys
import traceback

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import (
    ArticulationCfg,
    CableAttachmentCfg,
    CableObjectCfg,
    CablePhysicsCfg,
    FluidObjectCfg,
    JointDrivePropertiesCfg,
    NewtonPhysicsCfg,
    RenderCfg,
    RigidObjectCfg,
    RobotCfg,
    UsdImportCfg,
    UsdSourceCfg,
    VisualObjectCfg,
)
from embodichain.lab.sim.material import VisualMaterialCfg
from embodichain.lab.sim.shapes import CubeCfg

pytestmark = [
    pytest.mark.subprocess_sim,
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CableObject requires CUDA"
    ),
]


def _volume_import(tmp_path: Path) -> UsdImportCfg:
    path = tmp_path / "volume_particle.usda"
    return UsdImportCfg(name="volume", source=UsdSourceCfg(file_path=str(path)))


class _CableObjectCUDAScenario:
    """Replicated cable assertions executed only inside a fresh process."""

    def setup_method(self, method) -> None:
        if not torch.cuda.is_available():
            pytest.skip("CableObject requires CUDA")
        solver = {"solver_type": "dexuni"}
        if "expert_trajectory" in method.__name__:
            solver.update(
                {
                    "coupling": "two_way",
                    "mujoco_options": {
                        "enable_sleeping": True,
                        "update_data_interval": 1,
                        "iterations": 10,
                        "ls_iterations": 10,
                    },
                    "vbd_options": {"iterations": 10, "cable_dahl_eps_max": 0.2},
                }
            )
        cfg = SimulationManagerCfg(
            width=128,
            height=128,
            headless=True,
            device="cuda:0",
            num_envs=2,
            arena_space=3,
            physics_dt=1 / 120,
            enable_entity_gizmo=False,
            robot_ik_gizmo=None,
            render_cfg=RenderCfg(renderer="no-render"),
            physics_cfg=NewtonPhysicsCfg(
                solver_cfg=solver,
                num_substeps=2,
            ),
        )
        self.sim = SimulationManager(cfg)

    def teardown_method(self) -> None:
        if hasattr(self, "sim"):
            self.sim.destroy(exit_process=False)
            SimulationManager.flush_cleanup_queue()

    def test_replicated_state_force_and_cleanup(self, tmp_path: Path) -> None:
        frames = Rotation.from_euler("z", [[37], [-19]], degrees=True).as_quat()
        cable = self.sim.add_cable_object(
            CableObjectCfg(
                uid="wire",
                points=[[0, 0, 0], [0, 0, 0.1], [0, 0, 0.2]],
                radius=0.01,
                init_pos=(0.5, 0.2, 1),
                segment_quaternions=frames,
                attrs=CablePhysicsCfg(bend_stiffness=0.1, twist_stiffness=0.1),
            )
        )
        with pytest.raises(NotImplementedError, match="same arena"):
            self.sim.add_fluid_object(FluidObjectCfg(uid="water"))
        with pytest.raises(NotImplementedError, match="(?i)cable"):
            self.sim.add_usd(_volume_import(tmp_path))
        assert "water" not in self.sim.asset_uids
        assert cable.data is None and cable.num_instances == 2
        assert self.sim.get_asset("wire") is cable
        assert "wire" in self.sim.asset_uids
        self.sim.prepare()
        assert cable.is_spawn_bound and cable.data.num_segments == 2
        with pytest.raises(NotImplementedError, match="topology changes"):
            self.sim.add_rigid_object(
                RigidObjectCfg(
                    uid="blocked",
                    shape=CubeCfg(
                        size=(0.1, 0.1, 0.1),
                        visual_material=VisualMaterialCfg(
                            uid="reserved", base_color=(1, 0, 0, 1)
                        ),
                    ),
                )
            )
        visual = self.sim.add_visual_object(
            VisualObjectCfg(
                uid="allowed",
                shape=CubeCfg(
                    size=(0.1, 0.1, 0.1),
                    visual_material=VisualMaterialCfg(
                        uid="reserved", base_color=(0, 1, 0, 1)
                    ),
                ),
            )
        )
        assert self.sim.get_visual_object("allowed") is visual
        initial = cable.data.segment_state_w
        assert initial.shape == (2, 2, 13)
        assert torch.isfinite(initial).all()
        scene = self.sim.spawn_result
        for env_id, path in enumerate(cable.data.batch.paths):
            handle = scene.get_cable(path)
            matrices = handle.get_segment_poses()
            np.testing.assert_allclose(
                initial[env_id, :, :3].cpu(), matrices[:, :3, 3], atol=2e-6
            )
            np.testing.assert_allclose(
                Rotation.from_quat(initial[env_id, :, 3:7].cpu()).as_matrix(),
                matrices[:, :3, :3],
                atol=2e-6,
            )
        offsets = torch.tensor(
            np.asarray(scene.arenas.root_offsets)[list(cable.data.batch.arena_indices)],
            device=cable.device,
        )
        torch.testing.assert_close(
            initial[:, :, :3] - offsets[:, None, :],
            torch.tensor(
                [[0.5, 0.2, 1.05], [0.5, 0.2, 1.15]], device=cable.device
            ).expand(2, 2, 3),
        )
        self.sim.prepare()
        for _ in range(3):
            self.sim.update(step=1, render_final_step=False)
        before = cable.data.segment_state_w
        assert before[0, :, 2].mean() < initial[0, :, 2].mean()
        cable.set_force([0, 0.1, 0], env_ids=[1])
        self.sim.update(step=1, render_final_step=False)
        after = cable.data.segment_state_w
        displacement = after[:, -1, 1] - before[:, -1, 1]
        assert displacement[1] > displacement[0] + 1e-6
        cable.clear_wrenches(env_ids=[1])
        torch.testing.assert_close(cable.data.default_segment_state_w, initial)
        self.sim.reset_objects_state(env_ids=[1])
        reset = cable.data.segment_state_w
        torch.testing.assert_close(reset[0], after[0], rtol=0, atol=0)
        torch.testing.assert_close(reset[1], initial[1], rtol=0, atol=0)
        state = reset[[0]].clone()
        state[..., 0] += 0.025
        cable.write_segment_state_to_sim(state, env_ids=[0])
        torch.testing.assert_close(cable.data.segment_state_w[0], state[0])
        torch.testing.assert_close(
            cable.data.segment_state_w[1], initial[1], rtol=0, atol=0
        )
        with pytest.raises(ValueError, match="finite"):
            cable.write_segment_state_to_sim(torch.full_like(state, float("nan")), [0])
        torch.testing.assert_close(cable.data.segment_state_w[0], state[0])
        data = cable.data
        self.sim.destroy(exit_process=False)
        SimulationManager.flush_cleanup_queue()
        assert cable.data is None
        with pytest.raises(RuntimeError, match="invalid"):
            _ = data.segment_state_w
        del self.sim

    def test_imported_particles_survive_rejected_cable(self, tmp_path: Path) -> None:
        imported = self.sim.add_usd(_volume_import(tmp_path))
        soft = imported["/World/Soft"]
        with pytest.raises(NotImplementedError, match="(?i)cable"):
            self.sim.add_cable_object(
                CableObjectCfg(uid="wire", points=[[0, 0, 0], [0, 0, 0.1]], radius=0.01)
            )
        assert self.sim.get_cable_object("wire") is None
        assert self.sim.get_deformable_object(soft.uid) is soft
        self.sim.prepare()
        initial = soft.data.nodal_state_w.clone()
        assert initial.shape == (2, 4, 6)
        self.sim.update(step=3, render_final_step=False)
        moved = soft.data.nodal_state_w.clone()
        assert torch.all(moved[..., 2] < initial[..., 2])
        self.sim.reset_objects_state(env_ids=[1])
        reset = soft.data.nodal_state_w
        torch.testing.assert_close(reset[0], moved[0], rtol=0, atol=0)
        torch.testing.assert_close(reset[1], initial[1])

    def test_usd_cable_state_selective_reset_and_viser(self, tmp_path: Path) -> None:
        from embodichain.lab.visualization import SceneExporter, VisualizationCfg

        path = tmp_path / "wire.usda"
        path.write_text(
            """#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 1
    upAxis = "Z"
)
def Xform "World" {
    def BasisCurves "Wire" (
        prepend apiSchemas = ["PhysicsCurvesDeformableSimAPI"]
    ) {
        int[] curveVertexCounts = [3]
        point3f[] points = [(0, 0, 0), (0.1, 0, 0), (0.3, 0, 0)]
        uniform token type = "linear"
        uniform token wrap = "nonperiodic"
        float[] physics:thicknesses = [0.02]
        token physics:thicknesses:elementType = "constant"
        double3 xformOp:translate = (0.25, 0.5, 1)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
}
""",
            encoding="utf-8",
        )
        imported = self.sim.add_usd(
            UsdImportCfg(name="wire", source=UsdSourceCfg(file_path=str(path)))
        )
        key = "/World/Wire"
        cable = imported[key]
        uid = imported.resource_uids[key]
        assert self.sim.get_asset(uid) is self.sim.get_cable_object(uid) is cable
        assert cable.num_instances == 2 and cable.data is None

        self.sim.prepare()
        initial = cable.data.default_segment_state_w
        assert initial.shape == (2, 2, 13)
        expected_centres = initial.new_tensor([[0.3, 0.5, 1], [0.45, 0.5, 1]])
        torch.testing.assert_close(
            initial[..., :3] - self.sim.arena_offsets[:, None, :],
            expected_centres.expand(2, 2, 3),
            atol=1e-6,
            rtol=0,
        )

        self.sim.update(step=3, render_final_step=False)
        moved = cable.data.segment_state_w
        assert torch.all(moved[..., 2] < initial[..., 2])
        self.sim.reset_objects_state(env_ids=[1])
        reset = cable.data.segment_state_w
        torch.testing.assert_close(reset[0], moved[0], rtol=0, atol=0)
        torch.testing.assert_close(reset[1], initial[1], rtol=0, atol=0)

        state = reset[[1]].clone()
        state[..., 0] += 0.125
        cable.write_segment_state_to_sim(state, env_ids=[1])
        torch.testing.assert_close(
            cable.data.segment_state_w[0], moved[0], rtol=0, atol=0
        )
        torch.testing.assert_close(cable.data.segment_state_w[[1]], state)

        exporter = SceneExporter(
            self.sim, VisualizationCfg(backend="viser", env_ids=[1])
        )
        manifest = exporter.build_manifest()
        frame = exporter.capture(sim_step=3, sim_time=self.sim.simulation_time).frame
        nodes = [node for node in manifest.nodes if node.kind == "cable_segment"]
        assert len(nodes) == 2
        geometries = {
            geometry.geometry_id: geometry for geometry in manifest.geometries
        }
        for segment_index, node in enumerate(nodes):
            assert node.env_id == 1
            assert exporter.resolve_node_target(node.node_id) == (uid, "cable")
            index = frame.node_ids.index(node.node_id)
            pose = state[0, segment_index].cpu().numpy()
            np.testing.assert_allclose(frame.positions[index], pose[:3], atol=1e-6)
            np.testing.assert_allclose(frame.wxyz[index], pose[[6, 3, 4, 5]], atol=1e-6)
            vertices = geometries[node.geometry_id].vertices
            np.testing.assert_allclose(
                np.ptp(vertices, axis=0), [0.02, 0.02, (0.12, 0.22)[segment_index]]
            )

    def test_attached_articulation_expert_trajectory_repeats_after_reset(
        self, tmp_path: Path
    ) -> None:
        """Public commands, seeded initial state, and recorded repeated episodes."""
        urdf = tmp_path / "linear_tool.urdf"
        urdf.write_text("""<robot name="linear_tool">
<link name="base"><inertial><mass value="1"/><inertia ixx=".01" iyy=".01" izz=".01" ixy="0" ixz="0" iyz="0"/></inertial></link>
<link name="tool"><inertial><mass value=".1"/><inertia ixx=".001" iyy=".001" izz=".001" ixy="0" ixz="0" iyz="0"/></inertial></link>
<joint name="slide" type="prismatic"><parent link="base"/><child link="tool"/><axis xyz="0 1 0"/><limit lower="-.2" upper=".2" effort="100" velocity="1"/></joint>
</robot>""")
        robot = self.sim.add_articulation(
            ArticulationCfg(
                uid="expert_tool",
                fpath=str(urdf),
                init_pos=(0, 0, 1),
                init_qpos=[0.0],
                asset_physics_mode="overlay",
                joint_drive_props=JointDrivePropertiesCfg(
                    stiffness=100.0, damping=5.0, target_mode="position"
                ),
            )
        )
        cable = self.sim.add_cable_object(
            CableObjectCfg(
                uid="wire",
                points=[[0, 0, 0], [0.1, 0, 0], [0.2, 0, 0], [0.3, 0, 0]],
                init_pos=(0, 0, 1),
                radius=0.005,
                start_attachment=CableAttachmentCfg(
                    target="expert_tool", link_name="tool"
                ),
                attrs=CablePhysicsCfg(bend_stiffness=0.01, twist_stiffness=0.01),
            )
        )
        self.sim.prepare()
        seed = 73
        generator = torch.Generator(device=cable.device).manual_seed(seed)
        initial = cable.data.default_segment_state_w
        # Small tail-only perturbation leaves the attached segment and anchor
        # unchanged. Rest geometry remains engine-owned.
        initial[:, 1:, :3] += 0.001 * (
            torch.rand((2, 2, 3), device=cable.device, generator=generator) - 0.5
        )
        initial[..., 7:] = 0
        frames = 40
        commands = (
            torch.linspace(0, 0.03, frames, device=cable.device)[:, None, None]
            .expand(-1, 2, 1)
            .contiguous()
        )
        episodes, joint_episodes = [], []
        for _ in range(2):
            self.sim.reset_objects_state()
            cable.write_segment_state_to_sim(initial)
            torch.testing.assert_close(
                robot.get_qpos(),
                torch.zeros_like(robot.get_qpos()),
                atol=1e-7,
                rtol=0,
            )
            torch.testing.assert_close(
                robot.get_qpos(target=True),
                torch.zeros_like(robot.get_qpos()),
                atol=1e-7,
                rtol=0,
            )
            states, joints = [], []
            for command in commands:
                robot.set_qpos(command, target=True)
                self.sim.update(step=1, render_final_step=False)
                states.append(cable.data.segment_state_w)
                joints.append(robot.get_qpos().clone())
            episodes.append(torch.stack(states))
            joint_episodes.append(torch.stack(joints))
        states = torch.stack(episodes)
        joints = torch.stack(joint_episodes)
        assert torch.isfinite(states).all() and torch.isfinite(joints).all()
        assert joints[0, -1, :, 0].min() > 0.01
        assert states[0, -1, :, 0, 1].min() > 0.01
        torch.testing.assert_close(states[0], states[1], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(joints[0], joints[1], atol=1e-6, rtol=1e-5)
        np.savez_compressed(
            tmp_path / "expert_trajectory.npz",
            seed=seed,
            physics_dt=self.sim.sim_config.physics_dt,
            commands=commands.cpu().numpy(),
            qpos=joints.cpu().numpy(),
            cable_state_w=states.cpu().numpy(),
        )

    def test_nonzero_joint_creation_defaults_and_targets_survive_reset(
        self, tmp_path: Path
    ) -> None:
        """An initialization hook must seed defaults without driving later frames."""
        urdf = tmp_path / "linear_tool.urdf"
        urdf.write_text("""<robot name="linear_tool">
<link name="base"><inertial><mass value="1"/><inertia ixx=".01" iyy=".01" izz=".01" ixy="0" ixz="0" iyz="0"/></inertial></link>
<link name="tool"><inertial><mass value=".1"/><inertia ixx=".001" iyy=".001" izz=".001" ixy="0" ixz="0" iyz="0"/></inertial></link>
<joint name="slide" type="prismatic"><parent link="base"/><child link="tool"/><axis xyz="0 1 0"/><limit lower="-.2" upper=".2" effort="100" velocity="1"/></joint>
</robot>""")

        from dexsim.engine.newton_physics.runtime_control import RuntimeControl

        initialized = []

        class CallerControl(RuntimeControl):
            graph_safe = True

            def initialize(self, context):
                initialized.append(self)

            def __call__(self, context, substep_index, substep_count, substep_dt):
                pass

            def prepare_episode_reset(self, arena_indices):
                return lambda: None

        caller_control = CallerControl()
        self.sim.add_runtime_control(caller_control)
        # The discarded robot supplies two qpos values for a one-joint URDF.
        # Retry with one UID removed and the other carrying a new initial pose.
        self.sim.add_robot(
            RobotCfg(uid="discarded", fpath=str(urdf), init_qpos=[0.09, 0.10])
        )
        self.sim.add_robot(RobotCfg(uid="tool", fpath=str(urdf), init_qpos=[0.05]))
        self.sim.add_cable_object(
            CableObjectCfg(
                uid="wire",
                points=[[0, 0, 0], [0.1, 0, 0]],
                init_pos=(1, 0, 1),
                radius=0.005,
            )
        )
        with pytest.raises(ValueError, match="discarded.*expects 1 .*got 2"):
            self.sim.prepare()
        assert self.sim.remove_asset("discarded")
        assert self.sim.remove_asset("tool")
        robot = self.sim.add_robot(
            RobotCfg(
                uid="tool",
                fpath=str(urdf),
                init_pos=(0, 0, 1),
                init_qpos=torch.tensor([0.025], device=self.sim.device),
                asset_physics_mode="overlay",
                joint_drive_props=JointDrivePropertiesCfg(
                    stiffness=100.0, damping=5.0, target_mode="position"
                ),
            )
        )
        self.sim.prepare()
        assert initialized == [caller_control]
        expected = torch.full_like(robot.get_qpos(), 0.025)
        torch.testing.assert_close(robot.get_qpos(), expected, rtol=0, atol=1e-7)
        torch.testing.assert_close(
            robot.get_qpos(target=True), expected, rtol=0, atol=1e-7
        )
        self.sim.reset_objects_state()
        torch.testing.assert_close(robot.get_qpos(), expected, rtol=0, atol=1e-7)
        torch.testing.assert_close(
            robot.get_qpos(target=True), expected, rtol=0, atol=1e-7
        )
        robot.set_qpos(torch.full_like(expected, 0.075), target=True)
        for _ in range(15):
            self.sim.update(step=1, render_final_step=False)
        moved = robot.get_qpos().clone()
        assert moved.min() > 0.03
        self.sim.reset_objects_state(env_ids=[0])
        torch.testing.assert_close(robot.get_qpos()[0], expected[0], rtol=0, atol=1e-7)
        torch.testing.assert_close(
            robot.get_qpos(target=True)[0], expected[0], rtol=0, atol=1e-7
        )
        torch.testing.assert_close(robot.get_qpos()[1], moved[1], rtol=0, atol=0)


def _run_cable_case(case_name: str, tmp_path: Path) -> None:
    """Run one lifecycle case and release its native world even after failure."""
    scenario = _CableObjectCUDAScenario()
    case = getattr(scenario, case_name)
    try:
        scenario.setup_method(case)
        case(tmp_path)
    finally:
        scenario.teardown_method()


def _run_cable_batch(cases: list[list[str]], report_path: Path) -> None:
    """Run all selected cable lifecycle cases inside one NoRender subprocess."""
    import dexsim
    from dexsim.engine.newton_physics import teardown_newton_physics

    results: list[dict[str, object]] = []
    for case_name, case_dir in cases:
        errors: list[str] = []
        cleanup_passed = True
        try:
            _run_cable_case(case_name, Path(case_dir))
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
            "case": case_name,
            "status": "failed" if errors else "passed",
            "cleanup_passed": cleanup_passed,
        }
        if errors:
            row["error"] = "\n".join(errors)
        results.append(row)
        if not cleanup_passed:
            break
    report_path.write_text(json.dumps({"results": results}), encoding="utf-8")
    if len(results) != len(cases) or not all(
        row["cleanup_passed"] is True for row in results
    ):
        raise SystemExit(1)


class TestCableObjectCUDA:
    """NoRender cable lifecycle coverage sharing one fresh native process."""

    @pytest.fixture(scope="class")
    @classmethod
    def _cable_reports(
        cls,
        request: pytest.FixtureRequest,
        tmp_path_factory: pytest.TempPathFactory,
    ) -> dict[str, dict[str, object]]:
        selected = [
            item.originalname
            for item in request.session.items
            if getattr(item, "cls", None) is cls
        ]
        assert selected
        work_root = tmp_path_factory.mktemp("cable-cuda-batch")
        cases: list[list[str]] = []
        for case_name in selected:
            case_dir = work_root / case_name
            case_dir.mkdir(parents=True, exist_ok=True)
            if case_name in {
                "test_replicated_state_force_and_cleanup",
                "test_imported_particles_survive_rejected_cable",
            }:
                from pxr import Sdf, Usd, UsdGeom

                usd_path = case_dir / "volume_particle.usda"
                stage = Usd.Stage.CreateNew(str(usd_path))
                UsdGeom.SetStageMetersPerUnit(stage, 1.0)
                UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
                UsdGeom.Xform.Define(stage, "/World")
                soft = UsdGeom.Xform.Define(stage, "/World/Soft").GetPrim()
                soft.AddAppliedSchema("PhysicsDeformableBodyAPI")
                mesh = stage.DefinePrim("/World/Soft/sim", "TetMesh")
                mesh.AddAppliedSchema("PhysicsVolumeDeformableSimAPI")
                mesh.CreateAttribute("points", Sdf.ValueTypeNames.Point3fArray).Set(
                    [(0, 0, 1), (0.1, 0, 1), (0, 0.1, 1), (0, 0, 1.1)]
                )
                mesh.CreateAttribute(
                    "tetVertexIndices", Sdf.ValueTypeNames.Int4Array
                ).Set([(0, 1, 2, 3)])
                stage.GetRootLayer().Save()
                cases.append([case_name, str(case_dir)])
            else:
                cases.append([case_name, str(case_dir)])
        report_path = work_root / "report.json"
        script = (
            "import json, runpy, sys; from pathlib import Path; "
            "module = runpy.run_path(sys.argv[1]); "
            "module['_run_cable_batch'](json.loads(sys.argv[2]), Path(sys.argv[3]))"
        )
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                script,
                str(Path(__file__).resolve()),
                json.dumps(cases),
                str(report_path),
            ],
            capture_output=True,
            text=True,
            timeout=300 * len(cases),
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert report_path.is_file(), result.stdout + result.stderr
        payload = json.loads(report_path.read_text(encoding="utf-8"))
        assert all(row["cleanup_passed"] is True for row in payload["results"])
        return {str(row["case"]): row for row in payload["results"]}

    def _assert_case(
        self, _cable_reports: dict[str, dict[str, object]], name: str
    ) -> None:
        entry = _cable_reports[name]
        assert entry["status"] == "passed", entry.get("error", entry)

    def test_replicated_state_force_and_cleanup(
        self, _cable_reports: dict[str, dict[str, object]]
    ) -> None:
        self._assert_case(_cable_reports, "test_replicated_state_force_and_cleanup")

    def test_imported_particles_survive_rejected_cable(
        self, _cable_reports: dict[str, dict[str, object]]
    ) -> None:
        self._assert_case(
            _cable_reports, "test_imported_particles_survive_rejected_cable"
        )

    def test_usd_cable_state_selective_reset_and_viser(
        self, _cable_reports: dict[str, dict[str, object]]
    ) -> None:
        self._assert_case(
            _cable_reports, "test_usd_cable_state_selective_reset_and_viser"
        )

    @pytest.mark.usefixtures("requires_dexuni_two_way")
    def test_attached_articulation_expert_trajectory_repeats_after_reset(
        self, _cable_reports: dict[str, dict[str, object]]
    ) -> None:
        self._assert_case(
            _cable_reports,
            "test_attached_articulation_expert_trajectory_repeats_after_reset",
        )

    def test_nonzero_joint_creation_defaults_and_targets_survive_reset(
        self, _cable_reports: dict[str, dict[str, object]]
    ) -> None:
        self._assert_case(
            _cable_reports,
            "test_nonzero_joint_creation_defaults_and_targets_survive_reset",
        )
