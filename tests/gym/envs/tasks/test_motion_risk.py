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

"""Reference geometry, clip-local starts and delayed physical review."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from embodichain.compute.kinematics import TreeKinematics
from embodichain.data_pipeline.datasets.motion import MotionLibrary, MotionStartSampler
from embodichain.extensions.tasks.locomotion.tracking._curriculum import (
    CurriculumCfg,
    MotionCurriculum,
)
from embodichain.extensions.tasks.locomotion.tracking._risk import _classes
from embodichain.extensions.tasks.locomotion.tracking._training.practice import (
    PhysicalCollection,
)


def test_geometric_events_require_clip_local_duration():
    # Two airborne single samples straddle a clip edge. A later, uninterrupted
    # airborne pair must be classified. One-foot stance requires six samples.
    feet = torch.zeros(17, 2)
    feet[:3] = 0.1
    feet[3:9, 0] = 0.1
    body = torch.ones(17)
    body[11] = 0.01
    height = torch.ones(17)
    height[10] = 0.6
    height[12] = 0.4
    turn = torch.zeros(17)
    turn[13] = -3.5
    first = torch.tensor([0, 1, 1, 3, 3, 3, 3, 3, 3, 9, 9, 11, 12, 13, 14, 14, 14])
    assert _classes(feet, body, height, turn, first).tolist() == [
        0,
        0,
        1,
        0,
        0,
        0,
        0,
        0,
        3,
        0,
        2,
        4,
        5,
        6,
        0,
        0,
        0,
    ]


def _kinematics() -> TreeKinematics:
    return TreeKinematics(
        """<robot name="test">
    <link name="base"/><link name="a"/><link name="b"/>
    <joint name="knee" type="revolute"><parent link="base"/><child link="a"/>
    <origin xyz="0 0 -.95"/><axis xyz="0 1 0"/><limit lower="-2" upper="2"/></joint>
    <joint name="support" type="fixed"><parent link="base"/><child link="b"/>
    <origin xyz="0 0 -.95"/></joint></robot>""",
        ["knee"],
    )


def _course(m: MotionLibrary, rows: int, **options) -> MotionCurriculum:
    return MotionCurriculum(
        MotionStartSampler(m),
        CurriculumCfg(kind="review", reverse_share=0, carry_slots=0, **options),
        rows,
        torch.Generator().manual_seed(848),
        profile="custom",
        history_shape=(1, 2),
        kinematics=_kinematics(),
        clearance={
            "left_leg": [("base", "a", 0.05)],
            "right_leg": [("base", "b", 0.05)],
        },
    )


def _motion(n: int, width: int) -> tuple[torch.Tensor, torch.Tensor]:
    qpos = torch.zeros(n * width, 8)
    qpos[:, 2] = qpos[:, 6] = 1
    return qpos, torch.zeros(n * width, 7)


def test_run_up_and_delayed_physical_recheck_resume():
    qpos, qvel = _motion(3, 71)
    qvel[71 + 50, 5] = 5
    qpos[142, 2] = 0.75  # Initial ground penetration of both supports.
    m = MotionLibrary(
        qpos, qvel, [71] * 3, ["standing", "spin", "low"], ["knee"], 10, compact=True
    )
    options = dict(
        review_start=2, risk_share=1, review_share=0, train_steps=5, velocity_share=0.25
    )
    c = _course(m, 128, **options)
    ids = torch.arange(128)
    frames = c.sample(ids)
    # The spin is visible for frames 50 through 58, starts lead by 15–29.
    assert (((frames >= 71 + 21) & (frames <= 71 + 43)) | (frames == 142)).all()
    assert (frames == 142).any() and (frames < 142).any()
    assert c.statistics()["recheck_starts"] == 0
    c.set_progress(2)
    assert c.sample(ids[:1]).item() == 71
    assert not c.timeout(torch.full_like(ids, 77), torch.full_like(ids, 6))[0]
    snap = c.state_dict()
    twin = _course(m, 128, **options)
    twin.load_state_dict(snap)
    starts = c.sample(ids)
    assert starts[0] == 142 and torch.equal(twin.sample(ids), starts)
    assert c.statistics()["recheck_starts"] == 2
    # Sharing a push mask for root and joint velocities avoids unphysical
    # independent component selection and must not edit the reference.
    state = m.frame(starts)
    c.perturb(ids, state)
    reference = m.frame(starts)
    impact = state["qd"].any(1)
    assert 0 < impact.sum() < len(ids)
    assert c.clean_mask[0] and not impact[0]
    for key, limit in zip(("v", "w", "qd"), (0.96, 1.92, 2.4), strict=True):
        diff = (state[key] - reference[key]).abs()
        assert (diff <= limit).all() and torch.equal(diff.any(1), impact)
    assert torch.equal(reference["qd"], torch.zeros_like(reference["qd"]))


def test_rare_postures_need_distinct_clips_and_exclude_terminal_frames():
    qpos, qvel = _motion(200, 4)
    qpos[: 8 * 4, 2] = 0.30
    qpos[8 * 4 : 15 * 4, 2] = 0.1
    m = MotionLibrary(qpos, qvel, [4] * 200, [str(i) for i in range(200)], ["knee"], 10)
    c = _course(m, 256, rare_share=1, review_share=0)
    ids = c.sample(torch.arange(256))
    # Eight clips are both the minimum count and 4% of 200. Seven are too few.
    assert set(m.clip_ids(ids).tolist()) == set(range(8))
    assert (m.remaining(ids) > 0).all()
    assert c.statistics()["rare_starts"] == 256


def test_delayed_review_includes_real_near_misses():
    qpos, qvel = _motion(2, 14)
    m = MotionLibrary(qpos, qvel, [14, 14], ["normal", "close"], ["knee"], 10)
    c = _course(m, 32, review_start=3, review_share=1)
    ids = torch.arange(32)
    c.sample(ids)
    zero = torch.zeros_like(ids, dtype=torch.bool)
    c.observe(
        torch.full_like(ids, 16),
        zero,
        zero,
        ~zero,
        torch.full((32,), 0.95),
        state={},
        action=torch.empty(0),
        context=torch.empty(0),
        history=torch.empty(0),
    )
    assert c.near.sum() > 0 and c.falls.sum() == 0
    c.sample(ids)
    assert c.statistics()["review"] == 0
    c.set_progress(3)
    assert (c.sample(ids) == 14).all()
    assert c.statistics()["review"] == 32
    with pytest.raises(ValueError, match="mixture"):
        CurriculumCfg(kind="review", risk_share=0.95, rare_share=0.1)


def test_ema_selection_only_changes_recheck_rows():
    qpos, qvel = _motion(2, 40)
    qvel[30, 5] = 4
    m = MotionLibrary(qpos, qvel, [40, 40], ["turn", "still"], ["knee"], 10)
    c = _course(m, 3, actor="ema", review_start=3, risk_share=1, review_share=0)
    collect = PhysicalCollection(SimpleNamespace(curriculum=c), starts=None)
    measured = []

    def select(source):
        measured.append(source)
        return torch.nn.Identity()

    action = torch.zeros(3, 1)
    obs = torch.arange(1.0, 4.0)[:, None]
    assert collect.actions(obs, action, 2, select) is action
    assert collect.actions(obs, action, 3, select) is action
    c.sample(torch.tensor([1, 2]))
    output = collect.actions(obs, action, 3, select)
    assert measured == ["ema"]
    assert torch.equal(output.flatten(), torch.tensor([0.0, 2.0, 0.0]))
    assert action.count_nonzero() == 0
    c.exclude(torch.tensor([1]))
    assert collect.actions(obs, action, 4, select) is action


@pytest.mark.parametrize("kind", ["review", "exam"])
def test_schema9_legacy_course_resumes_without_new_reset_controls(kind: str):
    qpos, qvel = _motion(2, 14)
    m = MotionLibrary(qpos, qvel, [14, 14], ["a", "b"], ["knee"], 10)

    def create() -> MotionCurriculum:
        return MotionCurriculum(
            MotionStartSampler(m),
            CurriculumCfg(kind=kind),
            8,
            torch.Generator().manual_seed(7),
            profile="custom",
            history_shape=(1, 2),
        )

    original, resumed = create(), create()
    ids = torch.arange(8)
    original.sample(ids)
    snapshot = original.state_dict()
    fields = ("review_start", "risk_share", "velocity_share", "rare_share")
    assert not set(fields).intersection(snapshot["identity"][0])
    assert not {"risk_starts", "rare_starts", "recheck_starts"}.intersection(
        snapshot["buffers"]
    )
    resumed.load_state_dict(snapshot)
    assert torch.equal(resumed.sample(ids), original.sample(ids))

    snapshot["identity"][0].update(dict.fromkeys(fields, 0))
    resumed.validate_state_dict(snapshot)
    snapshot["identity"][0]["velocity_share"] = 0.25
    with pytest.raises(ValueError, match="configuration"):
        resumed.validate_state_dict(snapshot)


def test_physical_actor_reuses_fk_until_affected_rows_change(monkeypatch):
    from embodichain.extensions.tasks.locomotion.tracking.motion_tracking import (
        MotionTrackingEnv,
    )
    from embodichain.extensions.tasks.locomotion.tracking._task import (
        MotionTrackingCfg,
        MotionTrackingTask,
    )

    qpos, qvel = _motion(2, 40)
    qvel[30, 5] = 4
    m = MotionLibrary(qpos, qvel, [40, 40], ["turn", "stand"], ["knee"], 10)
    course = _course(m, 3, actor="ema", review_start=2, risk_share=1, review_share=0)
    task = MotionTrackingTask(
        _kinematics(),
        torch.zeros(1),
        torch.ones(1),
        torch.tensor([[-1.0, 1.0]]),
        torch.ones(1),
        ["base", "a"],
        MotionTrackingCfg(
            history_steps=2,
            future_offsets=(1, 2),
            actor_body_errors=True,
            reference_heading_preview=True,
        ),
    )
    env = object.__new__(MotionTrackingEnv)
    env.motion, env.task, env.curriculum = m, task, course
    env._num_envs, env.sim = 3, SimpleNamespace(device=m.device)
    env._friction, env._com_offset = torch.ones(3, 1), torch.zeros(3, 3)
    env.position_action = SimpleNamespace(position_bias=torch.zeros(3, 1))
    generator = torch.Generator().manual_seed(39)
    env.get_generator = lambda _: generator
    env.motion_cfg = SimpleNamespace(observation_noise=True)
    env.motion_frame = torch.tensor([0, 1, 2])
    env._history = torch.zeros(3, 2, task.observation_dim)
    env._goal = torch.zeros(3, task.goal_dim)
    env._critic_goal = torch.zeros_like(env._goal)
    env._features = torch.zeros(3, task.feature_dim)
    state = m.frame(env.motion_frame)
    actor, critic = task.goals(
        state, state, m.future(env.motion_frame, task.future_offsets)
    )
    analytics = dict(
        observation=task.observation(state, torch.zeros(3, 1), torch.zeros(3, 1)),
        goal=actor,
        critic_goal=critic,
        features=env._features.clone(),
    )
    samples = []
    encode = task.actor_input

    def record(history, goal):
        samples.append(len(history))
        return encode(history, goal)

    monkeypatch.setattr(task, "actor_input", record)

    # Gym and the collector see independent copies of the same measured state.
    for step in range(2):
        env._refresh(None, reset_history=False, analytics=analytics)
        expected = encode(env._history, env._goal)
        physical = env.get_obs()["policy"]
        assert torch.equal(physical, expected)
        physical.zero_()
        assert torch.equal(env.policy_observation(), expected)
        assert len(samples) == step + 1

    # A first-frame recheck disables noise. An optional restored history is
    # installed after the physical rows refresh and before the next read.
    course.set_progress(2)
    ids = torch.tensor([1])
    course.sample(ids)
    env._refresh(ids, reset_history=True, analytics=analytics)
    assert course.clean_mask[1]
    assert torch.equal(env._history[1, -1], analytics["observation"][1])
    env._history[1, -1, 4] = 1.75
    expected = encode(env._history, env._goal)
    assert torch.equal(env.get_obs()["policy"], expected)
    assert torch.equal(env.policy_observation(), expected)
    assert samples == [3, 3, 1]

    # Two pending resets cannot silently drop one edit. A new control layout
    # also invalidates the derived body features.
    for i in (0, 2):
        env._refresh(torch.tensor([i]), reset_history=True, analytics=analytics)
    assert torch.equal(env.policy_observation(), encode(env._history, env._goal))
    assert samples[-1] == 3
    task.cfg.reference_heading_preview = False
    assert torch.equal(env.policy_observation(), encode(env._history, env._goal))
    task.cfg.actor_body_errors = False
    assert torch.equal(
        env.policy_observation(), torch.cat((env._history.flatten(1), env._goal), -1)
    )
    task.cfg.actor_body_errors = True
    assert torch.equal(env.policy_observation(), encode(env._history, env._goal))
