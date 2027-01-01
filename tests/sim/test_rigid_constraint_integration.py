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

"""Real-sim integration smoke test for rigid constraints.

Mirrors the dexsim ``test_constraint.py`` contract at the EmbodiChain
:class:`SimulationManager` layer: two dynamic objects welded by a fixed
constraint keep their relative transform under physics, and detaching lets
them separate.

Skipped when the required asset is not present on disk (it is downloaded on
demand by ``embodichain.data.get_data_path``) or when CUDA is unavailable.
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from embodichain.data import get_data_path
from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import (
    ArticulationCfg,
    ArticulationRootPropertiesCfg,
    BodyRefCfg,
    DefaultPhysicsCfg,
    NewtonPhysicsCfg,
    RenderCfg,
    RigidObjectCfg,
    RigidConstraintCfg,
    RigidBodyPhysicsCfg,
)
from embodichain.lab.sim.objects import RigidObject
from embodichain.lab.sim.shapes import CubeCfg, MeshCfg

DUCK_PATH = "ToyDuck/toy_duck.glb"


def _can_run_sim(device: str) -> bool:
    """True only if the device is usable and the test asset is present."""
    if device == "cuda" and not torch.cuda.is_available():
        return False
    try:
        return os.path.isfile(get_data_path(DUCK_PATH))
    except Exception:
        return False


class BaseRigidConstraintTest:
    """Shared setup for the CPU and CUDA integration tests."""

    def _relative_pose(self) -> np.ndarray:
        """Measure B in A's frame independently of the constraint API."""
        pose_a = self.duck_a.get_local_pose(to_matrix=True)[0]
        pose_b = self.duck_b.get_local_pose(to_matrix=True)[0]
        return (torch.linalg.inv(pose_a) @ pose_b).cpu().numpy()

    def setup_simulation(self, device: str) -> None:
        if not _can_run_sim(device):
            pytest.skip(f"Cannot run rigid-constraint integration test on {device}.")
        config = SimulationManagerCfg(headless=True, device=device, num_envs=1)
        self.sim = SimulationManager(config)
        self.sim.enable_physics(False)

        duck_path = get_data_path(DUCK_PATH)
        # Two dynamic ducks at different heights; with default (None) local
        # frames the constraint welds them at their current relative pose.
        attrs_a = RigidBodyPhysicsCfg()
        attrs_a.mass = 0.2
        attrs_b = RigidBodyPhysicsCfg()
        attrs_b.mass = 0.1
        self.duck_a = self.sim.add_rigid_object(
            cfg=RigidObjectCfg(
                uid="duck_a",
                shape=MeshCfg(fpath=duck_path),
                body_type="dynamic",
                init_pos=[0.0, 0.0, 1.4],
                attrs=attrs_a,
            ),
        )
        self.duck_b = self.sim.add_rigid_object(
            cfg=RigidObjectCfg(
                uid="duck_b",
                shape=MeshCfg(fpath=duck_path),
                body_type="dynamic",
                init_pos=[0.0, 0.0, 1.2],
                attrs=attrs_b,
            ),
        )

        self.sim.prepare()
        self.sim.enable_physics(True)

    def teardown_method(self):
        """Close the simulation when setup completed before a possible skip."""
        import gc

        if getattr(self, "sim", None) is not None:
            self.sim.close()
            self.__dict__.clear()
        gc.collect()

    def test_fixed_constraint_holds_relative_pose(self):
        """Welded objects keep their relative transform; detaching lets them move."""
        constraint = self.sim.create_rigid_constraint(
            RigidConstraintCfg(
                name="weld",
                rigid_object_a_uid="duck_a",
                rigid_object_b_uid="duck_b",
            )
        )
        assert constraint.is_valid() == [True]

        initial = self._relative_pose()

        # Step physics; the constraint should hold the relative transform.
        for _ in range(120):
            self.sim.update(step=1)

        rel = constraint.get_relative_transform()[0]
        np.testing.assert_allclose(rel, np.eye(4), atol=2e-2)
        # The welded assembly can tumble on impact, changing the world Z gap.
        held = self._relative_pose()
        np.testing.assert_allclose(held, initial, atol=2e-2)

        # Once free, the bodies move relative to each other.
        self.sim.remove_rigid_constraint("weld")
        assert "weld" not in self.sim.get_rigid_constraint_uid_list()
        for _ in range(120):
            self.sim.update(step=1)
        final = self._relative_pose()
        assert np.linalg.norm(final[:3, 3] - held[:3, 3]) > 2e-2


class TestRigidConstraintCPU(BaseRigidConstraintTest):
    def setup_method(self) -> None:
        self.setup_simulation("cpu")


@pytest.mark.gpu
class TestRigidConstraintCUDA(BaseRigidConstraintTest):
    def setup_method(self) -> None:
        self.setup_simulation("cuda")


@pytest.mark.gpu
@pytest.mark.subprocess_sim
@pytest.mark.parametrize(
    "case",
    [
        "selection",
        "link",
        "articulation_link",
        "solref_stiffness",
        "split",
        "dexuni_lifecycle",
        "default_lifecycle",
        "default_cuda_lifecycle",
        "default_link",
        "default_articulation_link",
        "default_cuda_articulation_link",
    ],
)
def test_batched_rigid_constraint(case: str, tmp_path: Path) -> None:
    """Isolate NoRender from the process-wide renderer used by other tests."""
    subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), case, str(tmp_path)],
        check=True,
    )


def _cube(sim: SimulationManager, uid: str, x: float) -> RigidObject:
    return sim.add_rigid_object(
        RigidObjectCfg(
            uid=uid,
            shape=CubeCfg(size=[0.1] * 3),
            init_pos=(x, 0, 1),
        )
    )


def _exercise_selection(sim: SimulationManager) -> None:
    a = _cube(sim, "a", 0.0)
    b = _cube(sim, "b", 0.3)
    c = _cube(sim, "c", -0.5)
    cfg = RigidConstraintCfg(
        name="weld", rigid_object_a_uid="a", rigid_object_b_uid="b"
    )
    sim.prepare()
    # As in an on-demand event, first request the pair after preparation.
    with torch.inference_mode():
        weld = sim.create_rigid_constraint(cfg, torch.tensor([2, 0], device=sim.device))
    revision = sim.spawn_result.topology_revision
    assert weld.is_valid() == [True, True]
    assert weld.is_valid([1]) == []
    np.testing.assert_allclose(
        weld.get_local_pose(1)[0][:3, 3], [-0.3, 0, 0], atol=1e-5
    )
    with pytest.raises(RuntimeError, match="already exists"):
        sim.create_rigid_constraint(cfg, [1, 2])
    assert weld.is_valid([1]) == []

    def kick() -> None:
        b.set_velocity(
            lin_vel=torch.tensor([[1.0, 0.0, 0.0]] * 3, device=sim.device),
            ang_vel=torch.tensor([[2.0, 0.0, 0.0]] * 3, device=sim.device),
        )
        sim.update(step=150)

    def relative() -> np.ndarray:
        return (
            (torch.linalg.inv(a.get_local_pose(True)) @ b.get_local_pose(True))
            .cpu()
            .numpy()
        )

    # Only the free replica gains 1 m/s * 0.3 s in relative translation.
    kick()
    np.testing.assert_allclose(relative()[:, 0, 3], [0.3, 0.6, 0.3], atol=5e-4)
    assert sim.create_rigid_constraint(cfg, [1]) is weld
    sim.remove_rigid_constraint("weld", env_ids=[0])
    before = relative()
    assert sim.spawn_result.topology_revision == revision
    # Adding a second pair rebuilds the model. Preserve the first pair's
    # nonidentity frames and its inactive arena through that change.
    frames = np.tile(np.eye(4, dtype=np.float32), (3, 1, 1))
    frames[0, 0, 3] = -0.5
    second = sim.create_rigid_constraint(
        RigidConstraintCfg(
            name="second",
            rigid_object_a_uid="a",
            rigid_object_b_uid="c",
            local_frame_a=frames,
            local_frame_b=np.eye(4),
        ),
        [0],
    )
    np.testing.assert_allclose(second.get_local_pose(0)[0], frames[0])
    revision = sim.spawn_result.topology_revision
    c.set_velocity(
        lin_vel=torch.tensor([[-1.0, 0.0, 0.0]], device=sim.device), env_ids=[0]
    )
    kick()
    after = relative()
    np.testing.assert_allclose(second.get_relative_transform()[0], np.eye(4), atol=5e-4)
    sim.remove_rigid_constraint("second")
    assert after[0, 0, 3] > 0.4
    np.testing.assert_allclose(after[[1, 2]], before[[1, 2]], atol=5e-4)
    np.testing.assert_allclose(
        weld.get_relative_transform(torch.tensor([2, 1], device=sim.device)),
        np.stack([np.eye(4)] * 2),
        atol=5e-4,
    )

    # The new offset and orientation must not pull env 1 back after reset.
    sim.reset_objects_state(env_ids=torch.tensor([1], device=sim.device))
    assert weld.is_valid([1]) == []
    assert weld.is_valid([2]) == [True]
    np.testing.assert_allclose(relative()[1, 0, 3], 0.3, atol=5e-4)
    kick()
    np.testing.assert_allclose(relative()[[1, 2], 0, 3], [0.6, 0.3], atol=5e-4)
    sim.create_rigid_constraint(cfg, [0])
    assert sim.spawn_result.topology_revision == revision
    sim.reset_objects_state()
    assert sim.get_rigid_constraint_uid_list() == []
    assert weld.is_valid() == []
    kick()
    np.testing.assert_allclose(relative()[:, 0, 3], 0.6, atol=5e-4)
    # A released legacy name can target another pair after a model rebuild.
    rebound = sim.create_rigid_constraint(cfg.replace(rigid_object_b_uid="c"), [0])
    assert not weld.is_bound
    assert rebound.data.active.tolist() == [True, False, False]
    c.set_velocity(
        lin_vel=torch.tensor([[1.0, 0.0, 0.0]], device=sim.device), env_ids=[0]
    )
    sim.update(step=150)
    np.testing.assert_allclose(
        rebound.get_relative_transform()[0], np.eye(4), atol=5e-4
    )


def _exercise_lifecycle(sim: SimulationManager) -> None:
    """Prove selective activation, frame capture, reset and physical destruction."""
    a = _cube(sim, "a", 0.0)
    b = _cube(sim, "b", 0.3)
    frame_a = np.eye(4, dtype=np.float32)
    frame_a[0, 3] = 0.05
    frame_a[:2, :2] = [[0, -1], [1, 0]]
    cfg = RigidConstraintCfg(
        uid="join",
        body_a=BodyRefCfg(uid="a"),
        body_b=BodyRefCfg(uid="b"),
        enabled=True,
        local_frame_a=frame_a,
    )
    joint = sim.add_rigid_constraint(cfg)
    assert not joint.is_bound
    assert sim.rigid_constraints["join"] is joint
    sim.prepare()
    revision = sim.spawn_result.topology_revision
    assert joint.data.active.tolist() == [True] * 3
    assert joint.data.active.device == sim.device
    assert joint.data.relative_pose.shape == (3, 7)
    assert joint.data.local_pose_a.shape == joint.data.local_pose_b.shape == (3, 7)
    assert joint.data.pose_error.shape == (3, 6)
    np.testing.assert_allclose(joint.data.pose_error.cpu(), 0.0, atol=2e-5)
    np.testing.assert_allclose(joint.data.local_pose_b[:, 0].cpu(), -0.25, atol=2e-5)

    def kick() -> None:
        b.set_velocity(lin_vel=torch.tensor([[1.0, 0.0, 0.0]] * 3, device=sim.device))
        sim.update(step=150)

    def gap() -> torch.Tensor:
        # A welded pair can rotate together after contact. Compare in A's frame.
        return (torch.linalg.inv(a.get_local_pose(True)) @ b.get_local_pose(True))[
            :, 0, 3
        ]

    joint.set_enabled(torch.tensor([False, True, False], device=sim.device))
    kick()
    moved = gap()
    assert moved[0] > 0.5 and moved[2] > 0.5
    assert moved[1].item() == pytest.approx(0.3, abs=0.003)
    joint.attach(torch.tensor([True, False, False], device=sim.device))
    assert joint.data.active.tolist() == [True, True, False]
    np.testing.assert_allclose(joint.data.pose_error[:2].cpu(), 0.0, atol=0.003)
    sim.reset_objects_state(env_ids=[0], excluded_uids=["a", "b"])
    assert gap()[0].item() == pytest.approx(moved[0].item(), abs=0.001)
    sim.reset_objects_state(env_ids=[2])
    assert joint.data.active.tolist() == [True] * 3
    kick()
    np.testing.assert_allclose(gap().cpu(), [moved[0].item(), 0.3, 0.3], atol=0.003)
    np.testing.assert_allclose(joint.data.pose_error.cpu(), 0.0, atol=0.003)
    sim.reset_objects_state(env_ids=[0])
    assert joint.data.local_pose_b[0, 0].item() == pytest.approx(-0.25, abs=2e-5)
    joint.detach()
    assert sim.get_rigid_constraint("join") is None
    assert sim.get_rigid_constraint("join", include_inactive=True) is joint
    assert sim.create_rigid_constraint(cfg, [1]) is joint
    sim.reset_objects_state()
    assert joint.data.active.tolist() == [True] * 3
    assert sim.spawn_result.topology_revision == revision
    joint.destroy()
    assert "join" not in sim.rigid_constraints
    assert not joint.is_bound
    kick()
    assert (gap() > 0.5).all()


def _exercise_link(sim: SimulationManager, tmp_path: Path, *, split: bool) -> None:
    path = tmp_path / "arm.urdf"
    path.write_text(
        """<robot name="arm"><link name="base"/>
    <link name="tip"><inertial><mass value="1"/>
    <inertia ixx=".01" ixy="0" ixz="0" iyy=".01" iyz="0" izz=".01"/></inertial>
    <collision><geometry><box size=".1 .1 .1"/></geometry></collision></link>
    <joint name="slide" type="prismatic"><parent link="base"/><child link="tip"/>
    <axis xyz="0 1 0"/><limit lower="-1" upper="1" effort="10" velocity="1"/></joint></robot>"""
    )
    arm = ArticulationCfg(
        uid="arm", fpath=str(path), init_pos=(0, 0, 1), build_pk_chain=False
    )
    box = _cube(sim, "box", 0.3)
    cfg = RigidConstraintCfg(
        name="hold",
        rigid_object_a_uid="arm",
        link_name_a="tip",
        rigid_object_b_uid="box",
    )
    if split:
        # Adding a mechanism shifts both free cubes from MuJoCo to VBD.
        _cube(sim, "other", 0.6)
        prior = sim.create_rigid_constraint(
            RigidConstraintCfg("pair", "box", "other"), [0]
        )
        sim.update(step=1)
        with pytest.raises(NotImplementedError, match="MuJoCo partition"):
            sim.add_articulation(arm)
        assert not prior.is_bound
        prior.destroy()
        assert "pair" not in sim.rigid_constraints
        sim.prepare()
        with pytest.raises(NotImplementedError, match="MuJoCo partition"):
            sim.create_rigid_constraint(cfg)
        assert sim.get_rigid_constraint_uid_list() == []
        sim.update(step=1)
        return
    sim.add_articulation(arm)
    sim.declare_rigid_constraint(cfg)
    sim.prepare()
    revision = sim.spawn_result.topology_revision
    assert sim.get_rigid_constraint_uid_list() == []
    weld = sim.create_rigid_constraint(cfg, [1])
    assert sim.spawn_result.topology_revision == revision
    box.set_velocity(lin_vel=torch.tensor([[1.0, 0.0, 0.0]] * 3, device=sim.device))
    sim.update(step=150)
    x = box.get_local_pose()[:, 0]
    assert x[1].item() == pytest.approx(0.3, abs=0.003)
    assert x[0] > 0.5 and x[2] > 0.5
    sim.remove_asset("box")
    assert sim.get_rigid_constraint_uid_list() == []
    assert weld.is_valid() == []


def _exercise_articulation_link(sim: SimulationManager, tmp_path: Path) -> None:
    """Weld a link of one articulation to a link of a second articulated tool."""
    arm_urdf = tmp_path / "arm.urdf"
    arm_urdf.write_text(
        """<robot name="arm"><link name="base"/>
    <link name="tip"><inertial><mass value="1"/>
    <inertia ixx=".01" ixy="0" ixz="0" iyy=".01" iyz="0" izz=".01"/></inertial>
    <collision><geometry><box size=".08 .08 .08"/></geometry></collision></link>
    <joint name="slide" type="prismatic"><parent link="base"/><child link="tip"/>
    <axis xyz="1 0 0"/><limit lower="-1" upper="1" effort="50" velocity="2"/></joint></robot>"""
    )
    tool_urdf = tmp_path / "tool.urdf"
    tool_urdf.write_text("""<robot name="tool">
    <link name="body"><inertial><mass value="0.5"/>
    <inertia ixx=".005" ixy="0" ixz="0" iyy=".005" iyz="0" izz=".005"/></inertial>
    <collision><geometry><box size=".06 .06 .12"/></geometry></collision></link>
    <link name="button"><inertial><mass value="0.05"/>
    <inertia ixx=".0005" ixy="0" ixz="0" iyy=".0005" iyz="0" izz=".0005"/></inertial>
    <collision><geometry><box size=".02 .02 .02"/></geometry></collision></link>
    <joint name="btn" type="prismatic"><parent link="body"/><child link="button"/>
    <origin xyz="0 0 0.07"/><axis xyz="0 0 -1"/>
    <limit lower="0" upper="0.01" effort="10" velocity="1"/></joint></robot>""")
    sim.add_articulation(
        ArticulationCfg(
            uid="arm",
            fpath=str(arm_urdf),
            init_pos=(0, 0, 1.0),
            root_props=ArticulationRootPropertiesCfg(fixed_base=True),
            build_pk_chain=False,
        )
    )
    tool = sim.add_articulation(
        ArticulationCfg(
            uid="tool",
            fpath=str(tool_urdf),
            init_pos=(0.3, 0, 1.0),
            root_props=ArticulationRootPropertiesCfg(fixed_base=False),
            build_pk_chain=False,
        )
    )
    solref = (0.004, 1.0)
    solimp = (0.95, 0.99, 0.001, 0.5, 2.0)
    cfg = RigidConstraintCfg(
        uid="arm_tool",
        body_a=BodyRefCfg("arm", "tip"),
        body_b=BodyRefCfg("tool", "body"),
        newton_solref=solref,
        newton_solimp=solimp,
    )
    weld = sim.add_rigid_constraint(cfg)
    sim.prepare()
    revision = sim.spawn_result.topology_revision

    if sim.physics.name == "newton":
        from dexsim.engine.newton_physics.backend_registry import get_newton_backend

        solver = get_newton_backend(sim.get_world()).mujoco_solver
        np.testing.assert_allclose(
            solver.mjw_model.eq_solref.numpy()[:, 0, :],
            np.tile(solref, (3, 1)),
            atol=1e-6,
        )
        np.testing.assert_allclose(
            solver.mjw_model.eq_solimp.numpy()[:, 0, :],
            np.tile(solimp, (3, 1)),
            atol=1e-6,
        )

    weld.attach([1])
    assert sim.spawn_result.topology_revision == revision
    sim.update(step=120)
    z = tool.get_link_pose("body", to_matrix=True)[:, 2, 3]
    assert z[1].item() == pytest.approx(1.0, abs=0.01)
    assert z[0].item() < 0.8 and z[2].item() < 0.8
    np.testing.assert_allclose(weld.data.pose_error[1].cpu(), 0.0, atol=0.01)

    # Detaching lets the previously welded articulation fall under gravity.
    weld.detach([1])
    sim.update(step=120)
    assert tool.get_link_pose("body", to_matrix=True)[1, 2, 3].item() < 0.8

    # Reset restores poses and keeps the weld cleanly reusable without rebuild.
    sim.reset_objects_state(env_ids=[1])
    assert weld.data.active.tolist() == [False, False, False]
    weld.attach([1])
    assert sim.spawn_result.topology_revision == revision
    sim.update(step=80)
    assert tool.get_link_pose("body", to_matrix=True)[1, 2, 3].item() == pytest.approx(
        1.0, abs=0.01
    )

    sim.remove_asset("tool")
    assert "arm_tool" not in sim.rigid_constraints
    assert not weld.is_bound


def _exercise_solref_stiffness(sim: SimulationManager) -> None:
    """Verify per-weld solref/solimp values compile distinctly and affect stiffness."""
    from dexsim.engine.newton_physics.backend_registry import get_newton_backend

    a1 = _cube(sim, "a1", 0.0)
    b1 = _cube(sim, "b1", 0.3)
    a2 = _cube(sim, "a2", 0.0)
    b2 = _cube(sim, "b2", -0.3)
    extra = _cube(sim, "extra", 0.6)
    del a1, a2, extra

    stiff_solref = (0.004, 1.0)
    stiff_solimp = (0.95, 0.99, 0.001, 0.5, 2.0)
    soft_solref = (0.08, 1.0)

    stiff = sim.add_rigid_constraint(
        RigidConstraintCfg(
            uid="stiff",
            body_a=BodyRefCfg("a1"),
            body_b=BodyRefCfg("b1"),
            enabled=True,
            newton_solref=stiff_solref,
            newton_solimp=stiff_solimp,
        )
    )
    soft = sim.add_rigid_constraint(
        RigidConstraintCfg(
            uid="soft",
            body_a=BodyRefCfg("a2"),
            body_b=BodyRefCfg("b2"),
            enabled=True,
            newton_solref=soft_solref,
        )
    )
    sim.prepare()

    def _check_compiled_params() -> None:
        backend = get_newton_backend(sim.get_world())
        solver = backend.mujoco_solver
        proj = backend.get_mujoco_index_map("mujoco:equality_constraint").numpy()
        mapping = solver.mjc_eq_to_newton_eq.numpy()
        labels = backend.model.mujoco.equality_constraint_label
        mjw_ref = solver.mjw_model.eq_solref.numpy()
        mjw_imp = solver.mjw_model.eq_solimp.numpy()
        found = {}
        for mjc_idx, newton_idx in enumerate(mapping[0].tolist()):
            if newton_idx >= 0:
                label = labels[proj[newton_idx]]
                for key in ("stiff", "soft", "default_extra"):
                    if label.endswith(f"/embodichain_weld_{key}"):
                        found[key] = mjc_idx
        np.testing.assert_allclose(
            mjw_ref[:, found["stiff"], :], np.tile(stiff_solref, (3, 1)), atol=1e-6
        )
        np.testing.assert_allclose(
            mjw_imp[:, found["stiff"], :], np.tile(stiff_solimp, (3, 1)), atol=1e-6
        )
        np.testing.assert_allclose(
            mjw_ref[:, found["soft"], :], np.tile(soft_solref, (3, 1)), atol=1e-6
        )
        np.testing.assert_allclose(
            mjw_imp[:, found["soft"], :],
            np.tile((0.9, 0.95, 0.001, 0.5, 2.0), (3, 1)),
            atol=1e-6,
        )
        if "default_extra" in found:
            np.testing.assert_allclose(
                mjw_ref[:, found["default_extra"], :],
                np.tile((0.02, 1.0), (3, 1)),
                atol=1e-6,
            )

    _check_compiled_params()

    # Apply the same impulse kick to both welded partners and compare transient error.
    vel = torch.tensor([[3.0, 0.0, 0.0]] * 3, device=sim.device)
    b1.set_velocity(lin_vel=vel)
    b2.set_velocity(lin_vel=vel)
    peak_stiff = 0.0
    peak_soft = 0.0
    for _ in range(15):
        sim.update(step=1)
        peak_stiff = max(
            peak_stiff, float(stiff.data.pose_error[:, :3].norm(dim=-1).max().item())
        )
        peak_soft = max(
            peak_soft, float(soft.data.pose_error[:, :3].norm(dim=-1).max().item())
        )
    assert peak_stiff < peak_soft * 0.5

    # Adding a third default weld triggers a topology rebuild and preserves prior params.
    sim.create_rigid_constraint(
        RigidConstraintCfg(
            uid="default_extra", body_a=BodyRefCfg("a1"), body_b=BodyRefCfg("extra")
        ),
        [0],
    )
    _check_compiled_params()


if __name__ == "__main__":
    case = sys.argv[1]
    solver = {"solver_type": "dexuni", "kernel": "composed"}
    if case == "split":
        # A dynamic mechanism with explicit coupling leaves the free box in VBD.
        solver["coupling"] = "two_way"
    gravity = (0, 0, -9.81) if "articulation_link" in case else (0, 0, 0)
    with SimulationManager(
        SimulationManagerCfg(
            headless=True,
            num_envs=3,
            enable_entity_gizmo=False,
            render_cfg=RenderCfg(renderer="no-render"),
            physics_cfg=(
                DefaultPhysicsCfg(
                    device="cuda:0" if "cuda" in case else "cpu",
                    gravity=gravity,
                    physics_dt=0.002,
                )
                if case.startswith("default")
                else NewtonPhysicsCfg(
                    device="cuda:0",
                    gravity=gravity,
                    physics_dt=0.002,
                    num_substeps=1,
                    solver_cfg=solver,
                )
            ),
        )
    ) as sim:
        if case == "selection":
            _exercise_selection(sim)
        elif case.endswith("lifecycle"):
            _exercise_lifecycle(sim)
        elif "articulation_link" in case:
            _exercise_articulation_link(sim, Path(sys.argv[2]))
        elif case == "solref_stiffness":
            _exercise_solref_stiffness(sim)
        else:
            _exercise_link(sim, Path(sys.argv[2]), split=case == "split")
