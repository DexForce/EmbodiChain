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
from dataclasses import replace
import pytest
import torch
from embodichain.lab.sim.scene.query import SceneView
from embodichain.lab.sim.scene.state import capture_state, restore_state
from embodichain.lab.sim.scene.validation import compare_states
from ._runtime_ports import Sim, Rigid, Visual


def test_capture_owns_batches_and_restores_targets_effort_and_velocity():
    sim = Sim()
    view = SceneView(sim)
    saved = capture_state(view)
    sim.rigid["cube"].value[:, 0] = 9
    for value in sim.articulations["drawer"].state.values():
        value.zero_()
    assert saved.env_ids == (0,) and len(saved.batches) == 1
    restore_state(view, saved)
    assert compare_states(saved, capture_state(view)).passed
    assert sim.steps == 0 and sim.syncs == 1
    assert sim.articulations["drawer"].state["qf"].item() == pytest.approx(0.5)


def test_mixed_group_snapshot_retains_only_selected_physical_state():
    sim = Sim(4)
    sim.visuals["scan"] = Visual(4)
    view = SceneView(sim, env_ids=(3, 1), entity_uids=("scan", "cube"))
    saved = capture_state(view)
    assert [[row.uid for row in batch] for batch in saved.batches] == [
        ["cube"],
        ["cube"],
    ]
    sim.rigid["cube"].value[[3, 1], 0] = 9
    sim.visuals["scan"].value[:, 0, 3] = 5
    restore_state(view, saved)
    torch.testing.assert_close(
        sim.rigid["cube"].value[[3, 1], 0], torch.full((2,), 0.2)
    )
    assert sim.rigid["other"].writes == 0
    assert sim.visuals["scan"].writes == 0
    assert sim.visuals["scan"].value[:, 0, 3].tolist() == [5.0] * 4


def test_foreign_and_rebound_snapshots_rejected_before_writes():
    sim = Sim()
    view = SceneView(sim)
    saved = capture_state(view)
    other = Sim()
    with pytest.raises(ValueError, match="another"):
        restore_state(SceneView(other), saved)
    assert other.rigid["cube"].writes == 0
    sim.rigid["other"] = Rigid()
    with pytest.raises(ValueError, match="bindings changed"):
        restore_state(view, saved)
    assert sim.rigid["cube"].writes == 0


def test_restore_preflights_all_entity_capabilities():
    sim = Sim()
    view = SceneView(sim)
    saved = capture_state(view)
    sim.rigid["other"].set_velocity = None
    with pytest.raises(ValueError, match="does not support"):
        restore_state(view, saved)
    assert sim.rigid["cube"].writes == 0


def test_state_comparison_allows_quaternion_sign_and_joint_limit_rounding():
    sim = Sim()
    view = SceneView(sim)
    saved = capture_state(view)
    sim.rigid["cube"].value[:, 3:7] *= -1
    sim.articulations["drawer"].state["qpos"] += 5e-5
    assert compare_states(saved, capture_state(view)).passed
    sim.articulations["drawer"].state["target_qpos"] += 5e-5
    assert not compare_states(saved, capture_state(view)).passed


def test_restore_native_failure_reports_partial_state_without_stepping():
    sim = Sim()
    view = SceneView(sim)
    saved = capture_state(view)

    def fail(*args, **kwargs):
        raise OSError("backend failure")

    sim.rigid["other"].set_local_pose = fail
    with pytest.raises(RuntimeError, match="partially restored"):
        restore_state(view, saved)
    assert sim.steps == 0


def test_restore_backend_overflow_preflight_does_not_clear_earlier_entities():
    sim = Sim()
    view = SceneView(sim)
    saved = capture_state(view)
    rows = tuple(
        replace(row, pose=(1e100, *row.pose[1:])) if row.uid == "other" else row
        for row in saved.batches[0]
    )
    altered = replace(saved, batches=(rows,))
    sim.articulations["drawer"].state["qf"][:] = 7.0
    with pytest.raises(ValueError, match="backend"):
        restore_state(view, altered)
    assert all(body.writes == 0 for body in sim.rigid.values())
    assert sim.articulations["drawer"].state["qf"].item() == 7.0
    assert sim.syncs == 0


@pytest.mark.parametrize("field", ["qpos", "target_qpos"])
@pytest.mark.parametrize("position", [-1.001, 1.001])
def test_restore_rejects_limit_excursions_before_any_write(
    field: str, position: float
) -> None:
    sim = Sim()
    articulation = sim.articulations["drawer"]
    articulation.state[field][:] = position
    view = SceneView(sim)
    saved = capture_state(view)
    articulation.state[field][:] = 0.0
    before = capture_state(view)

    def unexpected_write(**kwargs):
        pytest.fail("Snapshot rejection must precede all articulation writes")

    articulation.set_state = unexpected_write
    with pytest.raises(ValueError, match=rf"drawer\.{field} exceeds"):
        restore_state(view, saved)
    assert compare_states(before, capture_state(view)).passed
    assert all(body.writes == 0 for body in sim.rigid.values())
    assert sim.syncs == 0 and sim.steps == 0


def test_restore_rechecks_limits_changed_since_capture() -> None:
    sim = Sim()
    articulation = sim.articulations["drawer"]
    view = SceneView(sim)
    saved = capture_state(view)
    articulation.body_data.qpos_limits[..., 1] = 0.1
    with pytest.raises(ValueError, match="drawer.qpos exceeds"):
        restore_state(view, saved)
    assert compare_states(saved, capture_state(view)).passed
    assert sim.syncs == 0


@pytest.mark.parametrize("position,tolerance", [(-1.0, 0.0), (-1.00005, 1e-4)])
def test_boundary_positions_round_trip_through_production_articulation_setter(
    position: float, tolerance: float
) -> None:
    from types import MethodType, SimpleNamespace
    from embodichain.lab.sim.objects.articulation import Articulation

    sim = Sim()
    articulation = sim.articulations["drawer"]
    articulation.state["qpos"][:] = position
    articulation.state["target_qpos"][:] = 1.0
    articulation.device = sim.device
    articulation._resolve_env_ids = lambda ids: torch.tensor([0])
    articulation._resolve_joint_ids = lambda ids: torch.tensor([0])
    articulation._stabilize_newton_mimic_target_write = lambda *args, **kwargs: None
    articulation._world = SimpleNamespace(
        update=lambda dt: None,
        get_physics_scene=lambda: SimpleNamespace(is_direct_gpu=lambda: False),
    )
    articulation.body_data.is_newton_backend = False
    port_write = articulation.set_state
    articulation.body_data.articulation_view = SimpleNamespace(
        apply_state=lambda rows, columns, **fields: port_write(env_ids=rows, **fields)
    )
    articulation._data = articulation.body_data
    articulation._record_written_targets = MethodType(
        Articulation._record_written_targets, articulation
    )
    articulation.set_state = MethodType(Articulation.set_state, articulation)
    view = SceneView(sim)
    saved = capture_state(view)
    articulation.state["qpos"][:] = 0.0
    articulation.state["target_qpos"][:] = 0.0
    restore_state(view, saved, qpos_tolerance=tolerance)
    assert compare_states(saved, capture_state(view)).passed


@pytest.mark.parametrize("tolerance", [True, -1.0, float("nan"), float("inf")])
def test_invalid_qpos_tolerance_rejected_before_writes(tolerance: object) -> None:
    sim = Sim()
    view = SceneView(sim)
    saved = capture_state(view)
    with pytest.raises(ValueError, match="qpos_tolerance"):
        restore_state(view, saved, qpos_tolerance=tolerance)
    assert all(body.writes == 0 for body in sim.rigid.values())
    assert sim.syncs == 0


def test_ordered_partial_snapshot_restores_only_selected_rows():
    sim = Sim(4)
    sim.rigid["cube"].value[:, 0] = torch.arange(4)
    sim.articulations["drawer"].state["target_qpos"][:, 0] = torch.arange(4) * 0.1
    view = SceneView(sim, env_ids=(3, 1))
    saved = capture_state(view)
    assert [next(e for e in b if e.uid == "cube").pose[0] for b in saved.batches] == [
        3,
        1,
    ]
    sim.rigid["cube"].value[:, 0] = 9
    sim.articulations["drawer"].state["target_qpos"].zero_()
    restore_state(view, saved)
    assert compare_states(saved, capture_state(view)).passed
    assert sim.rigid["cube"].value[:, 0].tolist() == [9, 1, 9, 3]
    assert sim.articulations["drawer"].state["target_qpos"][[0, 2]].count_nonzero() == 0
    assert sim.steps == 0


def test_invalid_last_arena_prevents_every_native_write():
    sim = Sim(4)
    view = SceneView(sim, env_ids=(3, 1))
    sim.articulations["drawer"].state["qpos"][1] = 2
    saved = capture_state(view)
    sim.articulations["drawer"].state["qpos"].zero_()
    with pytest.raises(ValueError, match="exceeds"):
        restore_state(view, saved)
    assert all(entity.writes == 0 for entity in sim.rigid.values())
    assert sim.syncs == 0


def test_newton_multi_articulation_restore_uses_coordinated_dynamics_clear():
    from ._runtime_ports import Articulation

    sim = Sim(2)
    sim.physics_backend = "newton"
    sim.articulations["microwave"] = Articulation(2)

    clear_calls: list[list[int]] = []
    set_state_flags: dict[str, list[bool]] = {"drawer": [], "microwave": []}

    def clear_articulation_dynamics(*, env_ids):
        clear_calls.append(list(env_ids))

    sim.clear_articulation_dynamics = clear_articulation_dynamics
    for uid, art in sim.articulations.items():
        orig = art.set_state

        def _wrapped(*, env_ids, clear_dynamics, root_velocity, _u=uid, _o=orig, **kw):
            set_state_flags[_u].append(clear_dynamics)
            _o(
                env_ids=env_ids,
                clear_dynamics=clear_dynamics,
                root_velocity=root_velocity,
                **kw,
            )

        art.set_state = _wrapped

    view = SceneView(sim, env_ids=(0, 1))
    saved = capture_state(view)
    for art in sim.articulations.values():
        art.state["qpos"].zero_()

    restore_state(view, saved)
    assert clear_calls == [[0, 1]]
    assert set_state_flags["drawer"] and all(
        flag is False for flag in set_state_flags["drawer"]
    )
    assert set_state_flags["microwave"] and all(
        flag is False for flag in set_state_flags["microwave"]
    )
    assert compare_states(saved, capture_state(view)).passed


def test_newton_partial_articulation_restore_preserves_per_entity_clear():
    from ._runtime_ports import Articulation

    sim = Sim(1)
    sim.physics_backend = "newton"
    sim.articulations["microwave"] = Articulation(1)

    clear_calls: list[list[int]] = []
    drawer_flags: list[bool] = []
    sim.clear_articulation_dynamics = lambda *, env_ids: clear_calls.append(
        list(env_ids)
    )
    orig = sim.articulations["drawer"].set_state

    def _wrapped(*, env_ids, clear_dynamics, root_velocity, **kw):
        drawer_flags.append(clear_dynamics)
        orig(
            env_ids=env_ids,
            clear_dynamics=clear_dynamics,
            root_velocity=root_velocity,
            **kw,
        )

    sim.articulations["drawer"].set_state = _wrapped

    # Selecting only one of the two world articulations cannot clear all world articulations.
    view = SceneView(sim, env_ids=(0,), entity_uids=("drawer",))
    saved = capture_state(view)
    sim.articulations["drawer"].state["qpos"].zero_()

    restore_state(view, saved)
    assert clear_calls == []
    assert drawer_flags == [True]
    assert compare_states(saved, capture_state(view)).passed
