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

"""Production reset ordering and selected-row scene initial-state restoration."""

from __future__ import annotations

from embodichain.lab.gym.envs.episode_context import EpisodeContext

from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict

from embodichain.lab.gym.envs.embodied_env import EmbodiedEnv
from embodichain.lab.sim.motion.expansion import ValidationCheck, ValidationResult
from embodichain.lab.sim.scene.expansion import ScenePoseChange, SceneVariant
from embodichain.lab.task_program.integrations.simulation.scene_expansion import (
    SimulationSceneExpansionHost,
)
from embodichain.utils.math import quat_from_matrix

_DEFAULT_CUBE_X = 0.1
_CANDIDATE_CUBE_X = 0.6
_SETTLE_DELTA = 0.03


def test_static_work_surface_can_prepare_and_restore_without_body_data() -> None:
    env = _Environment()
    table = _Rigid(0.0)
    table.body_type = "static"
    table.body_data = None
    table.value[:, 7:] = 0.0
    table.default = table.value.clone()
    env.sim.rigid["support_surface"] = table
    host = SimulationSceneExpansionHost(env, initial_validator=lambda row: _passed())
    prepared = host({0: _variant()})[0]
    assert prepared.validation.accepted
    snapshot = host.initial_states[0]
    assert any(
        row["uid"] == "support_surface" and row["body_type"] == "static"
        for row in snapshot.to_metadata()["entities"]
    )
    assert host.restore_initial_states({0: snapshot})[0].validation.accepted


class _Rigid:
    body_type = "dynamic"

    def __init__(self, x: float, num_envs: int = 1) -> None:
        self.value = torch.tensor(
            [[x, 0.0, 0.1, 0.0, 0.0, 0.0, 1.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.3]]
        )
        self.value = self.value.repeat(num_envs, 1)
        self.default = self.value.clone()
        self.body_data = SimpleNamespace(
            mass=torch.ones(num_envs),
            inertia=torch.ones(num_envs, 3),
            com_pose=torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]).repeat(
                num_envs, 1
            ),
            body_view=SimpleNamespace(is_ready=True),
        )
        self._friction = torch.ones(num_envs)
        self._damping = torch.zeros(num_envs, 2)

    def get_mass(self, *, env_ids):
        return self.body_data.mass[env_ids]

    def get_inertia(self, *, env_ids):
        return self.body_data.inertia[env_ids]

    def set_inertia(self, values: torch.Tensor, *, env_ids) -> None:
        self.body_data.inertia[env_ids] = values

    def get_friction(self, *, env_ids):
        return self._friction[env_ids]

    def set_friction(self, values: torch.Tensor, *, env_ids) -> None:
        self._friction[env_ids] = values

    def set_mass(self, values: torch.Tensor, *, env_ids) -> None:
        self.body_data.mass[env_ids] = values

    def get_damping(self, *, env_ids):
        return self._damping[env_ids]

    def set_damping(self, values: torch.Tensor, *, env_ids) -> None:
        self._damping[env_ids] = values

    @property
    def body_state(self) -> torch.Tensor:
        return self.value

    def clear_dynamics(self, *, env_ids: list[int]) -> None:
        self.value[env_ids, 7:] = 0

    def set_local_pose(self, value: torch.Tensor, *, env_ids: list[int]) -> None:
        if value.ndim == 3:
            self.value[env_ids, :3] = value[:, :3, 3]
            self.value[env_ids, 3:7] = quat_from_matrix(value[:, :3, :3])
        else:
            self.value[env_ids, :7] = value

    def set_velocity(
        self, *, lin_vel: torch.Tensor, ang_vel: torch.Tensor, env_ids: list[int]
    ) -> None:
        self.value[env_ids, 7:10] = lin_vel
        self.value[env_ids, 10:13] = ang_vel


class _Articulation:
    joint_names = ("joint_a", "joint_b")

    def __init__(self, num_envs: int = 1) -> None:
        self.state = {
            "root_pose": torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]),
            "root_lin_vel": torch.tensor([[0.1, 0.2, 0.3]]),
            "root_ang_vel": torch.tensor([[0.4, 0.5, 0.6]]),
            "qpos": torch.tensor([[0.1, 0.2]]),
            "qvel": torch.tensor([[0.3, 0.4]]),
            "target_qpos": torch.tensor([[0.5, 0.6]]),
            "target_qvel": torch.tensor([[0.7, 0.8]]),
            "qf": torch.tensor([[0.9, 1.0]]),
        }
        self.state = {
            name: value.repeat(num_envs, 1) for name, value in self.state.items()
        }
        self.default = deepcopy(self.state)
        self.body_data = SimpleNamespace(
            fetch_state=lambda: self.state,
            qpos_limits=torch.tensor([[[-2.0, 2.0], [-2.0, 2.0]]]).repeat(
                num_envs, 1, 1
            ),
            qvel_limits=torch.tensor([[[-10.0, 10.0], [-10.0, 10.0]]]).repeat(
                num_envs, 1, 1
            ),
            mass=torch.ones(num_envs, 2),
            inertia=torch.ones(num_envs, 2, 3),
            com_pose=torch.tensor([[[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]] * 2]).repeat(
                num_envs, 1, 1
            ),
            joint_stiffness=torch.ones(num_envs, 2),
            joint_damping=torch.ones(num_envs, 2),
            joint_friction=torch.zeros(num_envs, 2),
            joint_armature=torch.zeros(num_envs, 2),
        )

    def get_qpos(self, *, target: bool = False) -> torch.Tensor:
        return self.state["target_qpos" if target else "qpos"]

    def set_qpos(
        self,
        qpos: torch.Tensor,
        *,
        env_ids: list[int],
        joint_ids=None,
        target: bool = False,
    ) -> None:
        del target
        if joint_ids is None:
            self.state["qpos"][env_ids] = qpos
            self.state["target_qpos"][env_ids] = qpos
        else:
            self.state["qpos"][env_ids, joint_ids] = qpos
            self.state["target_qpos"][env_ids, joint_ids] = qpos

    def get_qvel(self, *, target: bool = False) -> torch.Tensor:
        return self.state["target_qvel" if target else "qvel"]

    def get_qf(self) -> torch.Tensor:
        return self.state["qf"]

    def set_state(
        self,
        *,
        env_ids: list[int],
        clear_dynamics: bool,
        root_velocity: torch.Tensor,
        **kwargs,
    ) -> None:
        assert clear_dynamics
        for key, value in kwargs.items():
            self.state[key][env_ids] = value
        for name in ("qpos", "target_qpos"):
            self.state[name][env_ids] = self.state[name][env_ids].clamp(
                self.body_data.qpos_limits[env_ids, :, 0],
                self.body_data.qpos_limits[env_ids, :, 1],
            )
        self.state["root_lin_vel"][env_ids] = root_velocity[:, :3]
        self.state["root_ang_vel"][env_ids] = root_velocity[:, 3:]


class _Simulation:
    device = torch.device("cpu")
    physics_backend = "default"

    def __init__(self, events: list[str], num_envs: int = 1) -> None:
        self.events = events
        self.num_envs = num_envs
        self.rigid = {
            "cube": _Rigid(_DEFAULT_CUBE_X, num_envs),
            "other": _Rigid(-0.4, num_envs),
        }
        self.robots = {"robot": _Articulation(num_envs)}
        self.articulations = {"drawer": _Articulation(num_envs)}
        self.groups = []
        self.deformables = []
        self.constraints = []
        self.updated_steps = 0

    def get_rigid_object_uid_list(self) -> list[str]:
        return list(self.rigid)

    def get_robot_uid_list(self) -> list[str]:
        return list(self.robots)

    def get_articulation_uid_list(self) -> list[str]:
        return list(self.articulations)

    def get_rigid_object_group_uid_list(self) -> list[str]:
        return self.groups

    def get_deformable_object_uid_list(self) -> list[str]:
        return self.deformables

    def get_rigid_constraint_uid_list(self) -> list[str]:
        return self.constraints

    def get_rigid_object(self, uid: str) -> _Rigid | None:
        return self.rigid.get(uid)

    def get_robot(self, uid: str) -> _Articulation | None:
        return self.robots.get(uid)

    def get_articulation(self, uid: str) -> _Articulation | None:
        return self.articulations.get(uid)

    def reset_objects_state(self, **kwargs) -> None:
        self.events.append("reset_objects")
        ids = kwargs.get("env_ids", list(range(self.num_envs)))
        for obj in self.rigid.values():
            obj.value[ids] = obj.default[ids]
        for obj in (*self.robots.values(), *self.articulations.values()):
            for name in obj.state:
                obj.state[name][ids] = obj.default[name][ids]

    def update(self, *, step: int) -> None:
        self.events.append("settle")
        self.updated_steps += step
        self.rigid["cube"].value[:, 0] += _SETTLE_DELTA

    def render_frame(self, **kwargs):
        self.events.append("render")
        return nullcontext()


class _Environment(EmbodiedEnv):
    """Run the actual BaseEnv/EmbodiedEnv reset with CPU scene state doubles."""

    def __init__(self, num_envs: int = 1) -> None:
        self.events = []
        self.sim = _Simulation(self.events, num_envs)
        self._num_envs = num_envs
        self.episode_context = EpisodeContext(num_envs)
        self.cfg = SimpleNamespace(sim_steps_per_control=4, events=None)
        self.sim_cfg = SimpleNamespace(physics_dt=0.01)
        self._profiler = SimpleNamespace(section=lambda *a, **k: nullcontext())
        self._detached_uids_for_reset = []
        self._elapsed_steps = torch.ones(num_envs, dtype=torch.int32)
        self.sensors = {
            "contact": SimpleNamespace(
                uid="contact", reset=lambda **k: self.events.append("sensor_reset")
            )
        }
        self.observation_manager = SimpleNamespace(
            has_raw_channels=False,
            has_history=False,
            reset=lambda **k: self.events.append("observation_reset"),
        )
        self.rollout_buffer = TensorDict(
            {"obs": torch.zeros(num_envs, 4, 1)}, batch_size=[num_envs, 4]
        )
        self.rollout_steps = torch.zeros(num_envs, dtype=torch.long)
        self._rollout_buffer_mode = "expert"
        self._max_rollout_steps = 4
        self._traj_buffer = None
        self._active_task_program_bridge = object()

    def is_task_success(self) -> torch.Tensor:
        return torch.zeros(self.num_envs, dtype=torch.bool)

    def _before_episode_reset(self, env_ids, **kwargs) -> None:
        pass

    def _initialize_episode(self, env_ids, **kwargs) -> None:
        assert "episode_prepare" not in kwargs
        self.events.append("reset_events")
        self.sim.rigid["cube"].value[env_ids, 0] = 0.2

    def _reset_physical_objective(self, env_ids) -> None:
        self.events.append("objective")
        self.objective_initial_x = self.sim.rigid["cube"].value[0, 0].item()

    def get_obs(self, **kwargs) -> torch.Tensor:
        assert "episode_prepare" not in kwargs
        self.events.append("observation")
        return self.sim.rigid["cube"].value[:, :1].clone()

    def get_info(self, **kwargs) -> dict:
        return {}

    def _seed_recording_state(self, obs: torch.Tensor, env_ids: torch.Tensor) -> None:
        super()._seed_recording_state(obs, env_ids)
        self.events.append("seed_recording")


def _passed() -> ValidationResult:
    return ValidationResult((ValidationCheck("actual.initial", "passed"),))


def _variant() -> SceneVariant:
    pose = torch.eye(4)
    pose[0, 3] = _CANDIDATE_CUBE_X
    pose[2, 3] = 0.1
    return SceneVariant(
        "asset-revision:1", 7, 0, (ScenePoseChange("cube", pose.tolist()),)
    )


def test_selected_rows_prepare_restore_and_validate_independently() -> None:
    env = _Environment(num_envs=4)
    env.sim.rigid["cube"].value[:, 0] = torch.tensor([0.1, 0.2, 0.3, 0.4])
    peers = env.sim.rigid["cube"].value[[0, 2]].clone()
    checked = []

    def validate(row: int) -> ValidationResult:
        checked.append(row)
        return ValidationResult(
            (ValidationCheck("actual.initial", "failed" if row == 3 else "passed"),)
        )

    host = SimulationSceneExpansionHost(env, env_ids=(3, 1), initial_validator=validate)
    initial = host.capture_initial_states(parent_scene_ids={3: "scene", 1: "scene"})
    other = replace(_variant(), ordinal=1)
    results = host({3: _variant(), 1: other})
    assert tuple(results) == (3, 1) and checked == [3, 1]
    assert not results[3].validation.accepted and results[1].validation.accepted
    torch.testing.assert_close(env.sim.rigid["cube"].value[[0, 2]], peers)
    env.sim.rigid["cube"].value[[3, 1], 0] = -0.5
    restored = host.restore_initial_states(initial)
    torch.testing.assert_close(
        env.sim.rigid["cube"].value[:, 0], torch.tensor([0.1, 0.2, 0.3, 0.4])
    )
    assert restored[1].validation.accepted and not restored[3].validation.accepted
    assert env.sim.updated_steps == 0


def test_later_row_errors_prevent_reset_and_snapshot_rows_cannot_be_swapped() -> None:
    env = _Environment(num_envs=4)
    host = SimulationSceneExpansionHost(
        env, env_ids=(3, 1), initial_validator=lambda row: _passed()
    )
    original = env.sim.rigid["cube"].value.clone()
    unknown = replace(
        _variant(), pose_changes=(ScenePoseChange("missing", torch.eye(4).tolist()),)
    )
    with pytest.raises(ValueError, match="existing rigid"):
        host({3: _variant(), 1: unknown})
    states = host.capture_initial_states(parent_scene_ids={3: "scene", 1: "scene"})
    assert states[3].initial_state_id == states[1].initial_state_id
    with pytest.raises(ValueError, match="environment row"):
        host.restore_initial_states({3: states[1], 1: states[3]})
    assert env.events == []
    torch.testing.assert_close(env.sim.rigid["cube"].value, original)


def test_batch_settling_steps_once_and_partial_selection_rejects_before_mutation() -> (
    None
):
    env = _Environment(num_envs=4)
    with pytest.raises(ValueError, match="all environment rows"):
        SimulationSceneExpansionHost(
            env, env_ids=(3, 1), initial_validator=lambda row: _passed(), settle_steps=2
        )
    assert env.events == []
    host = SimulationSceneExpansionHost(
        env, initial_validator=lambda row: _passed(), settle_steps=2
    )
    results = host({row: replace(_variant(), ordinal=row) for row in range(4)})
    assert all(result.validation.accepted for result in results.values())
    assert env.sim.updated_steps == 2 and env.events.count("settle") == 1


def test_preparation_uses_final_settled_state_for_objective_and_first_recording() -> (
    None
):
    env = _Environment()
    host = SimulationSceneExpansionHost(
        env, initial_validator=lambda row: _passed(), settle_steps=2
    )
    result = host({0: _variant()})[0]
    expected = _CANDIDATE_CUBE_X + _SETTLE_DELTA
    assert result.validation.accepted
    assert env.objective_initial_x == pytest.approx(expected)
    assert env.rollout_buffer["obs"][0, 0, 0].item() == pytest.approx(expected)
    assert env._active_task_program_bridge is None
    assert env.sim.updated_steps == 2
    assert env._elapsed_steps.tolist() == [0]
    assert (
        env.events.index("reset_events")
        < env.events.index("settle")
        < env.events.index("objective")
        < env.events.index("observation")
        < env.events.index("seed_recording")
    )


def test_initial_checks_reject_actual_pose_after_settling() -> None:
    env = _Environment()

    def validate() -> ValidationResult:
        allowed = env.sim.rigid["cube"].value[0, 0] <= _CANDIDATE_CUBE_X
        return ValidationResult(
            (ValidationCheck("support.bounds", "passed" if allowed else "failed"),)
        )

    host = SimulationSceneExpansionHost(
        env, initial_validator=lambda row: validate(), settle_steps=1
    )
    assert not host({0: _variant()})[0].validation.accepted
    assert host.initial_states is not None


def test_snapshot_owns_every_entity_and_control_target_after_live_buffers_change() -> (
    None
):
    env = _Environment()
    host = SimulationSceneExpansionHost(env, initial_validator=lambda row: _passed())
    snapshot = host.capture_initial_states(parent_scene_ids={0: "assets:1"})[0]
    metadata = deepcopy(snapshot.to_metadata())
    for obj in env.sim.rigid.values():
        obj.value.add_(1)
    for obj in (*env.sim.robots.values(), *env.sim.articulations.values()):
        for value in obj.state.values():
            value.add_(1)
    assert snapshot.to_metadata() == metadata
    states = {entry["uid"]: entry for entry in metadata["entities"]}
    assert set(states) == {"cube", "other", "robot", "drawer"}
    assert states["robot"]["qpos"] != states["robot"]["target_qpos"]
    assert states["robot"]["qvel"] != states["robot"]["target_qvel"]


def test_restore_overwrites_reset_side_effects_for_all_state_and_first_frame() -> None:
    env = _Environment()
    host = SimulationSceneExpansionHost(env, initial_validator=lambda row: _passed())
    host({0: _variant()})[0]
    snapshot = host.initial_states[0]
    assert snapshot is not None
    for obj in env.sim.rigid.values():
        obj.value.add_(1)
    for obj in (*env.sim.robots.values(), *env.sim.articulations.values()):
        for value in obj.state.values():
            value.add_(1)
    restored = host.restore_initial_states({0: snapshot})[0]
    assert restored.initial_state_id == snapshot.initial_state_id
    assert host.initial_states[0].to_metadata() == snapshot.to_metadata()
    assert env.rollout_buffer["obs"][0, 0, 0].item() == pytest.approx(_CANDIDATE_CUBE_X)
    assert env.sim.updated_steps == 0


@pytest.mark.parametrize("delta,accepted", [(1e-7, True), (1e-3, False)])
def test_restore_checks_actual_round_trip_state_and_preserves_actual_identity(
    delta: float,
    accepted: bool,
) -> None:
    env = _Environment()
    host = SimulationSceneExpansionHost(env, initial_validator=lambda row: _passed())
    snapshot = host.capture_initial_states(parent_scene_ids={0: "assets:1"})[0]
    cube = env.sim.rigid["cube"]
    original = cube.set_local_pose

    def round_trip(pose: torch.Tensor, *, env_ids: list[int]) -> None:
        original(pose, env_ids=env_ids)
        cube.value[:, 0] += delta

    cube.set_local_pose = round_trip
    result = host.restore_initial_states({0: snapshot})[0]
    assert result.validation.accepted is accepted
    assert result.validation.checks[0].check_id == "scene.restore_state"
    assert result.initial_state_id != snapshot.initial_state_id
    assert (
        result.metadata["restored_from_initial_state_id"] == snapshot.initial_state_id
    )


def test_restoration_allows_equivalent_quaternion_signs() -> None:
    env = _Environment()
    host = SimulationSceneExpansionHost(env, initial_validator=lambda row: _passed())
    snapshot = host.capture_initial_states(parent_scene_ids={0: "assets:1"})[0]
    cube = env.sim.rigid["cube"]
    original = cube.set_local_pose

    def opposite_sign(pose: torch.Tensor, *, env_ids: list[int]) -> None:
        original(pose, env_ids=env_ids)
        cube.value[:, 3:7].neg_()

    cube.set_local_pose = opposite_sign
    assert host.restore_initial_states({0: snapshot})[0].validation.accepted


@pytest.mark.parametrize(
    "field,delta,accepted",
    [
        ("qpos", 1.2e-5, True),  # Observed native UR5 joint-limit round-trip clamp.
        ("qpos", 1.1e-4, False),
        ("target_qpos", 1.2e-5, False),
        ("qvel", 1.2e-5, False),
        ("target_qvel", 1.2e-5, False),
        ("qf", 1.2e-5, False),
    ],
)
def test_restoration_joint_clamp_tolerance_does_not_relax_other_saved_fields(
    field: str,
    delta: float,
    accepted: bool,
) -> None:
    env = _Environment()
    host = SimulationSceneExpansionHost(env, initial_validator=lambda row: _passed())
    snapshot = host.capture_initial_states(parent_scene_ids={0: "assets:1"})[0]
    robot = env.sim.robots["robot"]
    write = robot.set_state

    def native_round_trip(**kwargs) -> None:
        write(**kwargs)
        robot.state[field][0, 0] += delta

    robot.set_state = native_round_trip
    result = host.restore_initial_states({0: snapshot})[0]
    assert result.validation.accepted is accepted
    metrics = result.validation.checks[0].metrics
    assert metrics["absolute_tolerance"] == 1e-5
    assert metrics["qpos_absolute_tolerance"] == 1e-4
    assert metrics[
        "max_abs_qpos_error" if field == "qpos" else "max_abs_other_state_error"
    ] == pytest.approx(delta, abs=1e-7)


@pytest.mark.parametrize(
    "field,value",
    [
        ("qpos", (0.1,)),
        ("qvel", (float("nan"), 0.1)),
        ("joint_names", ("same", "same")),
        ("pose", (0.0,) * 7),
    ],
)
def test_malformed_snapshot_replacement_is_rejected_before_restore_writes(
    field: str,
    value: tuple,
) -> None:
    env = _Environment()
    host = SimulationSceneExpansionHost(env, initial_validator=lambda row: _passed())
    snapshot = host.capture_initial_states(parent_scene_ids={0: "assets:1"})[0]
    articulation = next(
        state for state in snapshot._states if state.kind == "articulation"
    )
    with pytest.raises(ValueError, match="Snapshot"):
        replace(articulation, **{field: value})
    assert env.events == []


def test_foreign_snapshot_is_rejected_before_reset() -> None:
    first_env = _Environment()
    first = SimulationSceneExpansionHost(
        first_env, initial_validator=lambda row: _passed()
    )
    snapshot = first.capture_initial_states(parent_scene_ids={0: "assets:1"})[0]
    second_env = _Environment()
    second = SimulationSceneExpansionHost(
        second_env, initial_validator=lambda row: _passed()
    )
    with pytest.raises(ValueError, match="another scene host"):
        second.restore_initial_states({0: snapshot})[0]
    assert second_env.events == []


def test_valid_but_different_snapshot_joint_names_fail_before_reset() -> None:
    env = _Environment()
    host = SimulationSceneExpansionHost(env, initial_validator=lambda row: _passed())
    snapshot = host.capture_initial_states(parent_scene_ids={0: "assets:1"})[0]
    states = tuple(
        (
            replace(state, joint_names=("different_a", "different_b"))
            if state.kind == "robot"
            else state
        )
        for state in snapshot._states
    )
    altered = replace(snapshot, _states=states)
    with pytest.raises(ValueError, match="joint names"):
        host.restore_initial_states({0: altered})[0]
    assert env.events == []


def test_state_identity_changes_with_unmoved_object_or_controller_targets() -> None:
    env = _Environment()
    host = SimulationSceneExpansionHost(env, initial_validator=lambda row: _passed())
    first = host.capture_initial_states(parent_scene_ids={0: "assets:1"})[
        0
    ].initial_state_id
    env.sim.rigid["other"].value[0, 0] += 0.1
    second = host.capture_initial_states(parent_scene_ids={0: "assets:1"})[
        0
    ].initial_state_id
    env.sim.robots["robot"].state["target_qvel"][0, 0] += 0.1
    third = host.capture_initial_states(parent_scene_ids={0: "assets:1"})[
        0
    ].initial_state_id
    assert len({first, second, third}) == 3


@pytest.mark.parametrize("collection", ["groups", "deformables", "constraints"])
def test_unsupported_physical_state_fails_before_reset(collection: str) -> None:
    env = _Environment()
    getattr(env.sim, collection).append("unsupported")
    with pytest.raises(ValueError, match="do not support"):
        SimulationSceneExpansionHost(env, initial_validator=lambda row: _passed())
    assert env.events == []


def test_changed_or_missing_entities_fail_before_any_reset_write() -> None:
    env = _Environment()
    host = SimulationSceneExpansionHost(env, initial_validator=lambda row: _passed())
    env.sim.rigid["extra"] = _Rigid(0.5)
    with pytest.raises(ValueError, match="entity set"):
        host({0: _variant()})[0]
    assert env.events == []


def test_fixed_robot_or_unknown_entity_pose_change_fails_before_reset() -> None:
    env = _Environment()
    host = SimulationSceneExpansionHost(env, initial_validator=lambda row: _passed())
    variant = SceneVariant(
        "assets:1", 0, 0, (ScenePoseChange("robot", torch.eye(4).tolist()),)
    )
    with pytest.raises(ValueError, match="existing rigid object"):
        host({0: variant})[0]
    assert env.events == []


@pytest.mark.parametrize("selection", [[1], [False], [0.0], [[0]]])
def test_invalid_reset_rows_fail_before_state_writes(selection):
    env = _Environment()
    with pytest.raises(ValueError):
        env.reset(options={"reset_ids": selection, "episode_prepare": lambda: None})
    assert env.events == []


def test_empty_reset_does_not_advance_episode_identity():
    env = _Environment()
    before = env.episode_context.snapshot()
    env.reset(options={"reset_ids": [], "episode_prepare": lambda: None})
    assert env.episode_context.snapshot() == before


def test_invalid_callback_rejected_before_seed_or_reset_mutation() -> None:
    env = _Environment()
    env._set_seed = lambda seed: pytest.fail("seed must not run")
    with pytest.raises(TypeError, match="must be callable"):
        env.reset(seed=4, options={"episode_prepare": 2})
    assert env.events == []


@pytest.mark.parametrize("signature", ["positional", "keyword"])
def test_callback_arity_rejected_before_seed_or_reset(signature: str) -> None:
    env = _Environment()
    env._set_seed = lambda seed: pytest.fail("Invalid callbacks must not seed")

    def positional(required):
        pytest.fail("Invalid callback must not run")

    def keyword(*, required):
        pytest.fail("Invalid callback must not run")

    with pytest.raises(TypeError, match="zero arguments"):
        env.reset(
            seed=4,
            options={
                "episode_prepare": (
                    positional if signature == "positional" else keyword
                )
            },
        )
    assert env.events == []


def test_initial_validator_arity_rejected_before_preparation() -> None:
    env = _Environment()
    with pytest.raises(TypeError, match="environment ID"):
        SimulationSceneExpansionHost(env, initial_validator=lambda: _passed())
    assert env.events == []


@pytest.mark.parametrize("mode", ["restore", "convergence"])
def test_auxiliary_success_cannot_replace_missing_initial_checks(mode: str) -> None:
    from embodichain.lab.sim.scene.validation import SettlingCfg

    env = _Environment()
    settings = {}
    if mode == "convergence":
        settings["settling"] = SettlingCfg(
            mode="convergence", max_steps=1, consecutive_steps=1
        )
        for obj in env.sim.rigid.values():
            obj.value[:, 7:].zero_()
            obj.default[:, 7:].zero_()
        for obj in (*env.sim.robots.values(), *env.sim.articulations.values()):
            for key in ("root_lin_vel", "root_ang_vel", "qvel"):
                obj.state[key].zero_()
                obj.default[key].zero_()
    host = SimulationSceneExpansionHost(
        env, initial_validator=lambda row: ValidationResult(()), **settings
    )
    result = (
        host.restore_initial_states(
            {0: host.capture_initial_states(parent_scene_ids={0: "assets:1"})[0]}
        )[0]
        if mode == "restore"
        else host({0: _variant()})[0]
    )
    assert not result.validation.accepted
    assert any(
        check.check_id == "scene.initial_checks" and check.status == "unavailable"
        for check in result.validation.checks
    )
    assert any(check.status == "passed" for check in result.validation.checks)


@pytest.mark.parametrize("field", ["mass", "inertia", "com_pose"])
@pytest.mark.parametrize("kind", ["rigid", "robots", "articulations"])
def test_restore_rejects_reset_physical_parameter_changes(
    field: str, kind: str
) -> None:
    env = _Environment()
    host = SimulationSceneExpansionHost(env, initial_validator=lambda row: _passed())
    snapshot = host.capture_initial_states(parent_scene_ids={0: "assets:1"})[0]
    initialize = env._initialize_episode

    def randomized_reset(*args, **kwargs):
        initialize(*args, **kwargs)
        obj = next(iter(getattr(env.sim, kind).values()))
        getattr(obj.body_data, field).add_(0.25)

    env._initialize_episode = randomized_reset
    with pytest.raises(ValueError, match="physical parameters changed"):
        host.restore_initial_states({0: snapshot})[0]
    assert "observation" not in env.events and "seed_recording" not in env.events


@pytest.mark.parametrize("excursion", [-5e-5, 5e-5])
def test_restoration_allows_small_measured_limit_excursion(excursion: float) -> None:
    env = _Environment()
    robot = env.sim.robots["robot"]
    robot.state["qpos"][0, 0] = (-2.0 if excursion < 0 else 2.0) + excursion
    host = SimulationSceneExpansionHost(env, initial_validator=lambda row: _passed())
    saved = host.capture_initial_states(parent_scene_ids={0: "assets:1"})[0]
    result = host.restore_initial_states({0: saved})[0]
    assert result.validation.accepted
    assert robot.state["qpos"][0, 0].item() == (-2.0 if excursion < 0 else 2.0)
    assert result.initial_state_id != saved.initial_state_id


@pytest.mark.parametrize("field,excursion", [("qpos", 2e-4), ("target_qpos", 5e-5)])
def test_restoration_keeps_large_excursions_and_targets_strict(
    field, excursion
) -> None:
    env = _Environment()
    env.sim.robots["robot"].state[field][0, 0] = 2.0 + excursion
    host = SimulationSceneExpansionHost(env, initial_validator=lambda row: _passed())
    saved = host.capture_initial_states(parent_scene_ids={0: "assets:1"})[0]
    with pytest.raises(ValueError, match="joint position limits"):
        host.restore_initial_states({0: saved})[0]
    assert env.events == []


def test_initial_validator_reads_contacts_without_replaying_history() -> None:
    from dexsim.scene import ContactActorInfo, ContactBuffer, ContactQueryCapabilities
    from embodichain.lab.sim.sensors import ContactSensor, ContactSensorCfg

    env = _Environment()
    buffer = ContactBuffer.allocate(2, "cpu")
    buffer.count = 1
    buffer.data[0] = torch.tensor(
        [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.1, -0.01]
    )
    buffer.actor_ids[0] = torch.tensor([4, -1], dtype=torch.int32)
    buffer.env_ids[0] = 0
    actor = ContactActorInfo(4, "arena_0/cube", None, "arena_0", 0)
    query = SimpleNamespace(
        capabilities=ContactQueryCapabilities(True, True, True),
        selected_actor_ids=(4,),
        actors=(actor,),
        actor_info=lambda actor_id: actor,
        fetch_solver_report=lambda: buffer,
    )
    owner = SimpleNamespace(
        num_envs=1,
        physics_step_index=0,
        spawn_result=SimpleNamespace(
            create_contact_query=lambda targets, **kwargs: query
        ),
        _spawn_scene=SimpleNamespace(
            handles=lambda uid: (SimpleNamespace(path="arena_0/cube"),)
        ),
        arena_offsets=torch.zeros(1, 3),
    )
    sensor = ContactSensor(
        ContactSensorCfg(
            uid="contact", rigid_uid_list=["cube"], max_contacts_per_env=2
        ),
        torch.device("cpu"),
        owner=owner,
    )
    history = sensor.create_history("episode", actor_ids=torch.tensor([[4]]))
    env.sensors = {"contact": sensor}

    def validate() -> ValidationResult:
        assert sensor.total_current_contacts == 1
        assert sensor.get_data()["is_valid"][0, 0].item()
        assert not history.found.any()
        return _passed()

    host = SimulationSceneExpansionHost(
        env, initial_validator=lambda row: validate(), settle_steps=2
    )
    result = host({0: _variant()})[0]
    assert result.validation.accepted
    assert env.sim.updated_steps == 2
    restored = host.restore_initial_states({0: host.initial_states[0]})[0]
    assert restored.validation.accepted and env.sim.updated_steps == 2


def test_preparation_error_prevents_final_observation_and_recorder_seeding() -> None:
    env = _Environment()

    def fail() -> None:
        raise RuntimeError("scene preparation failed")

    with pytest.raises(RuntimeError, match="scene preparation failed"):
        env.reset(options={"episode_prepare": fail})
    assert "reset_events" in env.events
    assert "objective" not in env.events
    assert "observation" not in env.events
    assert "seed_recording" not in env.events


def test_reset_does_not_mutate_callers_options() -> None:
    env = _Environment()
    options = {"episode_prepare": lambda: env.events.append("prepare")}
    env.reset(options=options)
    assert "episode_prepare" in options
    assert (
        env.events.index("reset_events")
        < env.events.index("prepare")
        < env.events.index("objective")
    )


def test_opt_in_convergence_failure_rejects_prepared_candidate() -> None:
    from embodichain.lab.sim.scene.validation import SettlingCfg

    env = _Environment()
    host = SimulationSceneExpansionHost(
        env,
        initial_validator=lambda row: _passed(),
        settling=SettlingCfg(mode="convergence", max_steps=2),
    )
    result = host({0: _variant()})[0]
    assert not result.validation.accepted
    assert result.validation.checks[0].check_id == "scene.stability"
    assert result.validation.checks[0].status == "failed"
    assert result.metadata["settle_steps"] == 2


def test_opt_in_convergence_is_measured_but_not_repeated_on_restore() -> None:
    from embodichain.lab.sim.scene.validation import SettlingCfg

    env = _Environment()
    original_update = env.sim.update

    def update(*, step: int) -> None:
        original_update(step=step)
        for rigid in env.sim.rigid.values():
            rigid.value[:, 7:] = 0
        for articulated in (*env.sim.robots.values(), *env.sim.articulations.values()):
            for key in ("root_lin_vel", "root_ang_vel", "qvel"):
                articulated.state[key].zero_()

    env.sim.update = update
    host = SimulationSceneExpansionHost(
        env,
        initial_validator=lambda row: _passed(),
        settling=SettlingCfg(mode="convergence", max_steps=5, consecutive_steps=2),
    )
    assert host({0: _variant()})[0].validation.accepted
    snapshot = host.initial_states[0]
    assert env.sim.updated_steps == 2
    restored = host.restore_initial_states({0: snapshot})[0]
    assert restored.validation.accepted
    assert env.sim.updated_steps == 2
    assert restored.metadata["settle_steps"] == 0


@pytest.mark.parametrize(
    ("field", "value"), [("max_steps", -1), ("mode", "fixed_steps")]
)
def test_mutated_convergence_configuration_is_rejected_before_reset(
    field, value
) -> None:
    from embodichain.lab.sim.scene.validation import SettlingCfg

    env = _Environment()
    cfg = SettlingCfg(mode="convergence")
    host = SimulationSceneExpansionHost(
        env, initial_validator=lambda row: _passed(), settling=cfg
    )
    setattr(cfg, field, value)
    with pytest.raises(ValueError):
        host({0: _variant()})[0]
    assert env.events == []


def test_backend_overflow_variant_is_rejected_before_reset() -> None:
    env = _Environment()
    host = SimulationSceneExpansionHost(env, initial_validator=lambda row: _passed())
    pose = torch.eye(4).tolist()
    pose[0][3] = 1e100
    variant = SceneVariant("assets:1", 0, 0, (ScenePoseChange("cube", pose),))
    with pytest.raises(ValueError, match="backend"):
        host({0: variant})[0]
    assert env.events == []


def test_previous_recording_is_consumed_before_any_physical_reset():
    env = _Environment()
    env.episode_context._begin_episode([0])
    env.episode_context._finish_initialization([0])
    original = env.sim.rigid["cube"].value.clone()
    observed = []

    def before(rows, **kwargs):
        assert env.events == []
        assert env.episode_context.snapshot([0])[0]["episode"] == 0
        torch.testing.assert_close(env.sim.rigid["cube"].value, original)
        observed.append("saved")

    env._before_episode_reset = before
    env.reset(options={"save_data": False})
    assert observed == ["saved"]
    assert env.episode_context.snapshot([0])[0]["episode"] == 1


def test_failed_old_recording_does_not_advance_or_reset_scene():
    env = _Environment()
    env.episode_context._begin_episode([0])
    env.episode_context._finish_initialization([0])
    previous = env.episode_context.snapshot()

    def before(rows, **kwargs):
        raise OSError("disk full")

    env._before_episode_reset = before
    with pytest.raises(OSError, match="disk full"):
        env.reset()
    assert env.events == []
    assert env.episode_context.snapshot() == previous


def test_failed_first_frame_never_completes_initialization():
    env = _Environment()

    def fail(*args, **kwargs):
        raise RuntimeError("first frame failed")

    env._seed_recording_state = fail
    with pytest.raises(RuntimeError, match="first frame failed"):
        env.reset()
    snapshot = env.episode_context.snapshot()[0]
    assert not snapshot["recordable"] and not snapshot["initialized"]
    assert "reset" in snapshot["rejections"]


def test_host_applies_multimodal_physics_and_joints_restores_baseline_and_rejects_swaps() -> (
    None
):
    """SimulationSceneExpansionHost applies extras, records them, restores baseline, rejects swaps."""
    from embodichain.lab.sim.scene.expansion import (
        SceneAssetSwapChange,
        SceneJointInitChange,
        ScenePhysicsChange,
    )

    env = _Environment(num_envs=2)
    host = SimulationSceneExpansionHost(env, initial_validator=lambda row: _passed())

    pose_only = _variant()
    multimodal = replace(
        _variant(),
        ordinal=1,
        physics_changes=(ScenePhysicsChange("cube", mass=0.25, static_friction=0.65),),
        joint_init_changes=(SceneJointInitChange("drawer", {"joint_a": 0.85}),),
    )

    # First candidate applies multimodal mass, friction, and drawer joint_a.
    res_mm = host({0: multimodal, 1: pose_only})
    assert res_mm[0].validation.accepted and res_mm[1].validation.accepted
    assert float(env.sim.rigid["cube"].body_data.mass[0]) == pytest.approx(0.25)
    assert float(env.sim.rigid["cube"].get_friction(env_ids=[0])[0]) == pytest.approx(
        0.65
    )
    assert float(env.sim.articulations["drawer"].get_qpos()[0, 0]) == pytest.approx(
        0.85
    )
    # Row 1 stayed at baseline 1.0 kg / 1.0 friction / 0.10 rad.
    assert float(env.sim.rigid["cube"].body_data.mass[1]) == pytest.approx(1.0)
    assert float(env.sim.articulations["drawer"].get_qpos()[1, 0]) == pytest.approx(0.1)

    snap_mm = host.initial_states[0]
    snap_pose = host.initial_states[1]
    assert "applied_physics" in snap_mm.to_metadata()
    assert "applied_physics" not in snap_pose.to_metadata()
    assert snap_mm.initial_state_id != snap_pose.initial_state_id

    # A rejected next batch (e.g. unknown joint on row 1) must NOT restore/mutate
    # row 0's live mass/friction before rejecting the batch.
    env.events.clear()
    bad_joint = replace(
        _variant(),
        ordinal=3,
        joint_init_changes=(SceneJointInitChange("drawer", {"unknown_joint": 0.2}),),
    )
    with pytest.raises(ValueError, match="unknown_joint"):
        host({0: pose_only, 1: bad_joint})
    assert env.events == []
    assert float(env.sim.rigid["cube"].body_data.mass[0]) == pytest.approx(0.25)
    assert float(env.sim.rigid["cube"].get_friction(env_ids=[0])[0]) == pytest.approx(
        0.65
    )
    assert float(env.sim.rigid["cube"].body_data.mass[1]) == pytest.approx(1.0)
    assert float(env.sim.rigid["cube"].get_friction(env_ids=[1])[0]) == pytest.approx(
        1.0
    )

    # An unauthorized reset-event change to unmodified row 1 (1.0 -> 1.25 kg) must
    # raise during BOTH preparation and snapshot restore instead of silently resetting row 1.
    orig_init = env._initialize_episode

    def _mutate_row1_mass(env_ids, **kwargs) -> None:
        orig_init(env_ids, **kwargs)
        env.sim.rigid["cube"].body_data.mass[1] = 1.25

    env._initialize_episode = _mutate_row1_mass
    with pytest.raises(ValueError, match="physical parameters changed"):
        host({0: pose_only, 1: pose_only})
    env.sim.rigid["cube"].body_data.mass[1] = 1.0
    with pytest.raises(ValueError, match="physical parameters changed"):
        host.restore_initial_states({0: snap_mm, 1: snap_pose})

    # Conversely, a normal backend reset returning modified row 0 to baseline 1.0 kg is allowed.
    def _reset_to_defaults(env_ids, **kwargs) -> None:
        orig_init(env_ids, **kwargs)
        env.sim.rigid["cube"].body_data.mass[0] = 1.0
        env.sim.rigid["cube"].body_data.inertia[0] = torch.ones(3)
        env.sim.rigid["cube"].set_friction(torch.tensor([1.0]), env_ids=[0])

    env.sim.rigid["cube"].body_data.mass[1] = 1.0
    env._initialize_episode = _reset_to_defaults
    res_default_reset = host({0: multimodal, 1: pose_only})
    assert res_default_reset[0].validation.accepted
    assert res_default_reset[1].validation.accepted
    env._initialize_episode = orig_init

    # Next candidate (pose-only on row 0) must restore the 1.0 kg baseline cleanly.
    res_next = host({0: pose_only, 1: pose_only})
    assert res_next[0].validation.accepted
    assert float(env.sim.rigid["cube"].body_data.mass[0]) == pytest.approx(1.0)
    assert float(env.sim.rigid["cube"].get_friction(env_ids=[0])[0]) == pytest.approx(
        1.0
    )
    assert float(env.sim.articulations["drawer"].get_qpos()[0, 0]) == pytest.approx(0.1)

    # Restoring the multimodal snapshot re-applies its recorded physics while
    # preserving the pose-only row's exact initial_state_id without leaking physics metadata.
    restored = host.restore_initial_states({0: snap_mm, 1: snap_pose})
    assert restored[0].validation.accepted
    assert restored[1].validation.accepted
    assert host.initial_states[0].initial_state_id == snap_mm.initial_state_id
    assert host.initial_states[1].initial_state_id == snap_pose.initial_state_id
    assert "applied_physics" in host.initial_states[0].to_metadata()
    assert "applied_physics" not in host.initial_states[1].to_metadata()
    assert float(env.sim.rigid["cube"].body_data.mass[0]) == pytest.approx(0.25)
    assert float(env.sim.articulations["drawer"].get_qpos()[0, 0]) == pytest.approx(
        0.85
    )

    # Unsupported asset_swaps fail closed before resetting simulation state.
    env.events.clear()
    with_swap = replace(
        _variant(),
        ordinal=2,
        asset_swaps=(SceneAssetSwapChange("cube", "slot", "other_mesh"),),
    )
    with pytest.raises(ValueError, match="asset_swaps"):
        host({0: with_swap, 1: pose_only})
    assert env.events == []
