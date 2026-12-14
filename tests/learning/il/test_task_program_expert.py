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
"""Expert cursor and controller contract tests; no simulated physics claims."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace
import pytest
import torch
from tensordict import TensorDict

from embodichain.learning.il.task_program import (
    TaskProgramExpert,
    TaskProgramExpertCfg,
    TaskProgramExpertUnavailable,
)
from embodichain.lab.gym.envs.types import ControllerAction
from embodichain.lab.gym.envs.demo import DemoSegment
from embodichain.lab.task_program.compiler.program import TaskProgramCompiler
from embodichain.lab.task_program.language.schema import (
    TaskProgramCfg,
    TaskProgramIntegrationCfg,
    InvokeCfg,
    PickCfg,
)
from embodichain.lab.task_program.semantics.integration import (
    SceneManifest,
    SceneEntityManifest,
)
from embodichain.lab.task_program.semantics.scene import SceneObjectRef


class _Bridge:
    def __init__(self, env):
        self.env = env
        self.clock = SimpleNamespace(step_index=0)
        self.program_completed = False
        self.completion_mask = torch.tensor([True])
        self.receipts = []
        self.abandoned = False

    def policy_feedback_rejections(self):
        return self.env.rejections

    def enable_control_feedback(self, *, allow_student=False):
        if allow_student and self.env.rejections:
            raise ValueError("projected_effects")

    def confirm_control_step(self, action, *, expected_step, proposal_executed):
        self.receipts.append((action, proposal_executed))
        self.clock.step_index += 1

    def abandon_before_reset(self, reason):
        self.abandoned = True

    def iter_segments(self):
        def actions():
            for _ in range(2):
                qpos = self.env.qpos + 1
                value = (
                    qpos
                    if self.env.mode == "position"
                    else TensorDict(
                        {"qpos": qpos, "qvel": torch.full_like(qpos, 2)}, batch_size=[1]
                    )
                )
                yield ControllerAction(value)

        yield DemoSegment(
            actions=actions(), name="pick", validator=lambda: torch.tensor([True])
        )
        self.program_completed = True


class _Env:
    def __init__(self, mode="position", rejections=()):
        self.unwrapped = self
        self.num_envs = 1
        self.mode = mode
        self.rejections = rejections
        self.qpos = torch.zeros(1, 3)
        self.robot = SimpleNamespace(
            get_qpos=lambda: self.qpos, joint_names=["a", "b", "c"]
        )
        self.task_program_adapter = SimpleNamespace(
            joint_command_mode=mode,
            registration_fingerprint="integration-v1",
            step_dt=0.1,
        )
        self.episode_context = SimpleNamespace(episode_ids=(0,))
        self.elapsed_steps = torch.zeros(1, dtype=torch.long)
        manifest = SceneManifest([SceneEntityManifest(ref=SceneObjectRef("cube"))])
        self.program = TaskProgramCompiler(manifest).compile(
            TaskProgramCfg(
                program_id="pick",
                integration=TaskProgramIntegrationCfg(
                    scene_registry="scene", robot_profile="robot", runtime_preset="safe"
                ),
                program=InvokeCfg(call=PickCfg(object="cube")),
            )
        )
        self.cfg = SimpleNamespace(
            task_program=self.program, task_program_execution="expert"
        )
        self.task_program_bridge_scope = lambda bridge: nullcontext()
        self.commands = []

    def create_task_program_bridge(self, program):
        self.bridge = _Bridge(self)
        return self.bridge

    def step(self, command):
        self.commands.append(command)
        self.qpos.copy_(
            command.value if self.mode == "position" else command.value["qpos"]
        )
        self.elapsed_steps += 1
        return (
            self.qpos.clone(),
            torch.zeros(1),
            torch.tensor([False]),
            torch.tensor([False]),
            {},
        )

    def is_task_success(self):
        return torch.tensor([True])


@pytest.mark.parametrize("mode", ["position", "position_velocity"])
def test_queries_are_owned_and_actual_student_action_drives_next_label(mode):
    env = _Env(mode)
    expert = TaskProgramExpert(env)
    ids = torch.tensor([0])
    first = expert.label(None, ids).actions
    first.zero_()
    second = expert.label(None, ids).actions
    assert second[0, :3].tolist() == [1, 1, 1]
    assert env.elapsed_steps.item() == 0
    actual = second.clone()
    actual[:, :3] = 0.25
    expert.environment.step(actual)
    assert env.bridge.receipts[0][1] is False
    assert env.elapsed_steps.item() == env.bridge.clock.step_index == 1
    next_label = expert.label(None, ids).actions
    assert next_label[0, :3].tolist() == [1.25, 1.25, 1.25]
    if mode == "position_velocity":
        assert env.commands[0].value["qvel"].tolist() == [[2, 2, 2]]
    _, _, done, _, info = expert.environment.step(next_label)
    assert done.tolist() == [True]
    assert expert.completed and info["success"].tolist() == [True]
    expert.close()
    assert env._demo_no_auto_reset is False


def test_nominal_or_stale_actions_are_rejected_before_physics():
    env = _Env()
    expert = TaskProgramExpert(env, TaskProgramExpertCfg(mode="nominal"))
    proposed = expert.label(None, torch.tensor([0])).actions
    with pytest.raises(ValueError, match="exact expert action"):
        expert.environment.step(proposed + 1)
    assert not env.commands
    with pytest.raises(ValueError, match="dtype/device"):
        expert.environment.step(proposed.double())
    assert not env.commands
    env.elapsed_steps += 1
    with pytest.raises(
        TaskProgramExpertUnavailable, match="without an actual-action receipt"
    ):
        expert.environment.step(proposed)
    assert not env.commands
    expert.close()
    assert env.bridge.abandoned


def test_feedback_rejects_unqualified_program_and_can_close():
    env = _Env(rejections=("projected_effects",))
    expert = TaskProgramExpert(env)
    with pytest.raises(TaskProgramExpertUnavailable, match="projected_effects"):
        expert.label(None, torch.tensor([0]))
    assert not env.commands
    expert.close()
    assert env.bridge.abandoned
    assert not env._demo_no_auto_reset


def test_terminal_step_does_not_query_a_new_segment():
    env = _Env()
    expert = TaskProgramExpert(env)
    proposal = expert.label(None, torch.tensor([0])).actions
    original_step = env.step

    def terminal_step(command):
        obs, reward, _, truncated, info = original_step(command)
        return obs, reward, torch.tensor([True]), truncated, info

    env.step = terminal_step
    expert.environment.step(proposal)
    assert len(env.bridge.receipts) == 1
    with pytest.raises(ValueError, match="active environment"):
        expert.label(None, torch.tensor([0]))
    expert.close()
    assert env.bridge.abandoned


@pytest.mark.parametrize("changed", ["registration", "joint_order", "cadence"])
def test_expert_identity_binds_integration_layout_and_control_cadence(changed):
    original, altered = _Env(), _Env()
    if changed == "registration":
        altered.task_program_adapter.registration_fingerprint = (
            "different-planning-policy"
        )
    elif changed == "joint_order":
        altered.robot.joint_names.reverse()
    else:
        altered.task_program_adapter.step_dt = 0.2
    first, second = TaskProgramExpert(original), TaskProgramExpert(altered)
    assert first.expert_id != second.expert_id
    first.close()
    second.close()


def test_discard_cannot_restart_program_from_an_unreset_world():
    env = _Env()
    expert = TaskProgramExpert(env)
    expert.environment.step(expert.label(None, torch.tensor([0])).actions)
    expert.discard("attempted_restart")
    with pytest.raises(TaskProgramExpertUnavailable, match="freshly reset"):
        expert.label(None, torch.tensor([0]))
    assert len(env.commands) == 1
    expert.close()


def test_last_action_at_time_limit_still_validates_completed_program():
    env = _Env()
    expert = TaskProgramExpert(env)
    original_step = env.step

    def time_limited_step(command):
        obs, reward, terminated, _, info = original_step(command)
        return obs, reward, terminated, env.elapsed_steps >= 2, info

    env.step = time_limited_step
    ids = torch.tensor([0])
    expert.environment.step(expert.label(None, ids).actions)
    _, _, terminated, truncated, info = expert.environment.step(
        expert.label(None, ids).actions
    )
    assert expert.completed
    assert expert.segment_results == [{"name": "pick", "accepted": True}]
    assert info["success"].tolist() == [True]
    assert terminated.tolist() == truncated.tolist() == [True]
    assert len(env.commands) == 2
    expert.close()


def test_standard_collector_labels_student_states_and_resets_program_per_episode():
    from embodichain.learning.il import CollectionRequest, DaggerCollector

    env = _Env()

    def reset(seed=None, options=None):
        env.qpos.zero_()
        env.elapsed_steps.zero_()
        env.episode_context.episode_ids = (env.episode_context.episode_ids[0] + 1,)
        return env.qpos.clone(), {}

    env.reset = reset
    student = SimpleNamespace(
        begin_collection=lambda request: None,
        reset=lambda ids: None,
        act=lambda obs, ids: torch.full_like(obs, 0.25),
    )
    expert = TaskProgramExpert(env)
    request = CollectionRequest(
        round_index=0, policy_version=0, episodes=2, beta=0, seed=0
    )
    with pytest.raises(ValueError, match="auto_reset=False"):
        list(
            DaggerCollector(env, max_episode_steps=3).collect(student, expert, request)
        )
    assert not env.commands
    records = list(
        DaggerCollector(
            expert.environment, max_episode_steps=3, auto_reset=False
        ).collect(student, expert, request)
    )
    assert len(records) == 4
    assert [r["targets"][0, 0, 0].item() for r in records] == [1, 1.25, 1, 1.25]
    assert [r["episode_id"].item() for r in records] == [0, 0, 1, 1]
    assert all(
        not r["control_source"].item() and r["label_valid"].all() for r in records
    )
    assert len(env.commands) == 4
    expert.close()


def test_nominal_mode_rejects_truncate_on_unavailable():
    env = _Env()
    with pytest.raises(ValueError, match="Nominal Task Programs cannot truncate"):
        TaskProgramExpert(
            env, TaskProgramExpertCfg(mode="nominal", truncate_on_unavailable=True)
        )


def test_feedback_expert_truncates_cleanly_when_post_step_unavailable():
    from embodichain.learning.il import CollectionRequest, DaggerCollector

    class _FailingBridge(_Bridge):
        def iter_segments(self):
            def actions():
                yield ControllerAction(self.env.qpos + 1)
                if float(self.env.qpos[0, 0]) > 5.0:
                    yield ControllerAction(
                        self.env.qpos.clone(), metadata={"runtime_status": "failed"}
                    )
                else:
                    yield ControllerAction(self.env.qpos + 1)

            yield DemoSegment(
                actions=actions(), name="pick", validator=lambda: torch.tensor([True])
            )
            self.program_completed = True

    class _FailEnv(_Env):
        def create_task_program_bridge(self, program):
            self.bridge = _FailingBridge(self)
            return self.bridge

    def make_env():
        e = _FailEnv()

        def reset(seed=None, options=None):
            e.qpos.zero_()
            e.elapsed_steps.zero_()
            e.episode_context.episode_ids = (e.episode_context.episode_ids[0] + 1,)
            return e.qpos.clone(), {}

        e.reset = reset
        return e

    # Default truncate_on_unavailable=False still raises strictly.
    strict_env = make_env()
    strict_expert = TaskProgramExpert(strict_env, TaskProgramExpertCfg(mode="feedback"))
    ids = torch.tensor([0])
    assert strict_expert.label(None, ids).valid.all()
    with pytest.raises(TaskProgramExpertUnavailable, match="Semantic runtime failed"):
        strict_expert.environment.step(torch.full((1, 3), 10.0))
    strict_expert.close()

    # With truncate_on_unavailable=True, episode 0 truncates after valid frame 0
    # and episode 1 resets cleanly and runs to completion.
    env = make_env()
    expert = TaskProgramExpert(
        env, TaskProgramExpertCfg(mode="feedback", truncate_on_unavailable=True)
    )
    episode_counter = {"n": 0}

    def act(obs, env_ids):
        if episode_counter["n"] == 0:
            episode_counter["n"] += 1
            return torch.full_like(obs, 10.0)
        return torch.full_like(obs, 0.25)

    student = SimpleNamespace(
        begin_collection=lambda request: None,
        reset=lambda ids: None,
        act=act,
    )
    request = CollectionRequest(
        round_index=0, policy_version=0, episodes=2, beta=0, seed=0
    )
    records = list(
        DaggerCollector(
            expert.environment, max_episode_steps=3, auto_reset=False
        ).collect(student, expert, request)
    )
    # Episode 0: 1 valid frame truncated; Episode 1: 2 valid frames completed.
    assert len(records) == 3
    assert [r["episode_id"].item() for r in records] == [0, 1, 1]
    assert [r["frame_index"].item() for r in records] == [0, 0, 1]
    assert [bool(r["truncated"].item()) for r in records] == [True, False, False]
    assert [bool(r["terminated"].item()) for r in records] == [False, False, True]
    assert all(r["label_valid"].all() for r in records)
    assert [r["targets"][0, 0, 0].item() for r in records] == [1.0, 1.0, 1.25]
    expert.close()
