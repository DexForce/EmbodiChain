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

"""Replay-seeded imagination, gradient boundaries and clip validity."""

from __future__ import annotations

import numpy as np
import torch
import pytest
from tensordict import TensorDict
from embodichain.compute.kinematics import TreeKinematics
from embodichain.data_pipeline.datasets.motion import MotionLibrary
from embodichain.extensions.models.dynamics.rwm import (
    KinematicWorldModel,
    KinematicWorldModelCfg,
    build_transition_model,
)
from embodichain.extensions.models.dynamics.rwm.model import frozen_world_model
from embodichain.extensions.models.dynamics.rwm.robot_state import pack_robot_state
from embodichain.extensions.models.policy.motion_tracking import (
    MotionTrackingPolicy,
    MotionTrackingPolicyCfg,
)
from embodichain.extensions.tasks.locomotion.tracking._task import (
    MotionTrackingTask,
    MotionTrackingCfg,
)
from embodichain.extensions.tasks.locomotion.tracking.motion_model import (
    MotionModelEnv,
    MotionModelCfg,
    MotionModelStart,
)

URDF = """<robot name="one"><link name="base"/><link name="tip"/>
<joint name="joint" type="revolute"><parent link="base"/><child link="tip"/>
<origin xyz="1 0 0"/><axis xyz="0 0 1"/><limit lower="-2" upper="2"/></joint></robot>"""


def make_env(
    noise=False,
    compile_mode=None,
    actor_cost=None,
    device="cpu",
    *,
    structured=False,
    actor_geometry="step",
    horizon=3,
    profile=None,
    adjoint_clip=0.0,
    adjoint_clip_mode="median",
    action_adjoint_rms_clip=0.0,
    task_options=None,
    reference_delta=(0.0, 0.0),
    contact=False,
):
    qpos = np.zeros((8, 8), dtype=np.float32)
    qpos[:, :2] = np.arange(8)[:, None] * reference_delta
    qpos[:, 2] = 1
    qpos[:, 6] = 1
    qvel = np.zeros((8, 7), dtype=np.float32)
    if task_options:
        qpos[:, 7] = 0.25
        qvel[:, 6] = 0.2
    motion = MotionLibrary(
        qpos,
        qvel,
        [8],
        ["stand"],
        ["joint"],
        50,
        device=device,
    )
    urdf = URDF.replace("revolute", "prismatic") if contact else URDF
    kin = TreeKinematics(urdf, ["joint"], device=device)
    task = MotionTrackingTask(
        kin,
        torch.zeros(1, device=device),
        torch.ones(1, device=device) * 0.5,
        torch.tensor([[-1.0, 1.0]], device=device),
        torch.ones(1, device=device),
        ["base", "tip"],
        MotionTrackingCfg(
            history_steps=2, future_offsets=(1, 2), **(task_options or {})
        ),
        kd_over_kp=torch.full((1,), 0.5, device=device),
    )
    wm = build_transition_model(
        urdf,
        KinematicWorldModelCfg(
            joint_names=("joint",),
            resting_position=(0.0,),
            action_dim=1,
            context_dim=5,
            hidden_dims=(16, 16),
        ),
        device=torch.device(device),
        kind="structured" if structured else "kinematic",
        hidden_norm="layer" if structured else None,
        substeps=4,
        body_frame=contact,
        drive_features=((0.5, 2.0, 0.2, 8.0),) if contact else (),
    )
    env = MotionModelEnv(
        2,
        device,
        model=wm,
        motion=motion,
        task=task,
        actor_cost=actor_cost,
        profile=profile,
        cfg=MotionModelCfg(
            actor_geometry=actor_geometry,
            adjoint_clip=adjoint_clip,
            adjoint_clip_mode=adjoint_clip_mode,
            action_adjoint_rms_clip=action_adjoint_rms_clip,
            horizon=horizon,
            observation_noise=noise,
            goal_position_noise=0.05 if noise else 0.0,
            action_noise=0.0,
            compile_mode=compile_mode,
        ),
    )
    frame = torch.tensor([0, 6], device=device)
    state = motion.frame(frame)
    prev = torch.zeros(2, 1, device=device)
    starts = MotionModelStart(
        pack_robot_state(state),
        torch.zeros(2, 5, device=device),
        frame,
        task.observation(state, prev, torch.zeros_like(prev))[:, None].expand(
            -1, 2, -1
        ),
        prev,
        torch.ones(2, dtype=torch.bool, device=device),
    )
    env.set_starts(starts)
    return env, wm


def _physical_fixture():
    from types import SimpleNamespace

    source, _ = make_env()
    task = source.task
    env = SimpleNamespace(
        urdf=URDF,
        names=("joint",),
        rest=torch.zeros(1),
        step_dt=0.02,
        solver_steps=4,
        context_dim=5,
        num_envs=2,
        device=torch.device("cpu"),
        motion=source.motion,
        task=task,
        single_observation_space=source.single_observation_space,
        single_action_space=source.single_action_space,
        motion_cfg=SimpleNamespace(observation_noise=False),
        curriculum=None,
        profile=SimpleNamespace(model_weights=()),
        policy_dimensions=dict(
            history_dim=task.observation_dim * task.cfg.history_steps,
            goal_dim=task.goal_dim,
            critic_dim=source.single_observation_space["critic"].shape[0],
            action_dim=1,
        ),
    )

    return env


def test_frozen_prediction_uses_evaluation_capacity_and_saved_precision():
    """A shorter evaluation must never construct the training window sampler."""
    from embodichain.extensions.tasks.locomotion.tracking.evaluation.rollout import (
        load_prediction,
    )
    from embodichain.extensions.tasks.locomotion.tracking._world import (
        build_model,
    )

    env = _physical_fixture()
    cfg = dict(
        kind="kinematic",
        hidden_dims=[16, 16],
        normalization_epsilon=0.001,
        amp_bfloat16=False,
    )
    model = build_model(env, cfg)
    policy = MotionTrackingPolicy(
        MotionTrackingPolicyCfg(
            **env.policy_dimensions,
            latent_dim=4,
            encoder_hidden=(8,),
            decoder_hidden=(8,),
            critic_hidden=(8,),
            amp_bfloat16=True,
        ),
        device=env.device,
    )
    saved = dict(
        config=dict(
            workflow=dict(
                wm_horizon=65,
                prefill_steps=80,
                execution=dict(replay_cuda_graph=True),
                method=dict(world_model=cfg),
            )
        ),
        policy=policy.state_dict(),
        model=dict(model=model.state_dict()),
    )
    frozen, actor, replay = load_prediction(env, saved, collect_steps=64, seed=0)
    assert not frozen.training and not actor.training
    assert actor.cfg.amp_bfloat16 and not frozen.cfg.amp_bfloat16
    assert replay.capacity == 64 and "policy_action" in replay.extra_fields
    for module, expected in (
        (frozen, saved["model"]["model"]),
        (actor, saved["policy"]),
    ):
        actual = module.state_dict()
        assert actual.pop("_extra_state") == expected["_extra_state"]
        for name, tensor in actual.items():
            assert torch.equal(tensor, expected[name])


def test_paired_ablation_keeps_policy_and_rollout_starts_fixed(tmp_path, monkeypatch):
    """Changing model construction or window draws must not shift a paired policy."""
    from embodichain.extensions.tasks.locomotion.tracking._config import (
        compose,
        Deployment,
    )
    from embodichain.extensions.tasks.locomotion.tracking._training import session

    env = _physical_fixture()
    env.reset = lambda *, seed: torch.manual_seed(seed)
    env.close = lambda: None
    monkeypatch.setattr(session, "build_measured_env", lambda *_: env)
    monkeypatch.setattr(session, "training_identity", lambda *args, **kwargs: {})

    def draw(kind="kinematic", sampling="uniform"):
        config = compose(
            dict(
                trainer=dict(gym_config="fixture.yaml"),
                policy=dict(
                    cfg=dict(
                        encoder_hidden=[8],
                        decoder_hidden=[8],
                        critic_hidden=[8],
                        latent_dim=4,
                    )
                ),
                workflow=dict(
                    preset="supermimic",
                    paired_ablation=True,
                    learning_batch=16,
                    wm_batch=8,
                    wm_horizon=2,
                    buffer_steps=8,
                    execution=dict(compile_mode=None),
                    method=dict(
                        world_model=dict(kind=kind, hidden_dims=[16, 16]),
                        sampling=dict(kind=sampling),
                    ),
                ),
            ),
            tmp_path,
        )
        run = session.TrackingSession(config, Deployment({}, None), tmp_path)
        assert run.imagined.model is run.model
        assert run.imagined.task is env.task
        assert run.imagined.motion is env.motion
        for frame in range(7):
            ids = torch.full((2,), frame)
            state = pack_robot_state(env.motion.frame(ids))
            run.replay.append(
                state,
                torch.zeros(2, 1),
                state,
                context=torch.zeros(2, 5),
                extras=dict(
                    usable=torch.ones(2, dtype=torch.bool),
                    frame=ids,
                    previous_action=torch.zeros(2, 1),
                ),
            )
        run.learning.windows()
        starts = run.imagined.start_provider()
        result = run.policy.state_dict(), starts.frame, torch.randperm(32)
        run.close()
        return result

    with torch.random.fork_rng(devices=[]):
        baseline = draw()
        torch.testing.assert_close(draw(kind="structured"), baseline, rtol=0, atol=0)
        torch.testing.assert_close(
            draw(sampling="tilted_reference"), baseline, rtol=0, atol=0
        )


def test_actor_tracks_reference_displacement_without_robot_position() -> None:
    env, _ = make_env()
    task = env.task
    reference = env.motion.frame(env._start.frame)
    future = env.motion.future(env._start.frame, task.future_offsets)
    state = {k: v.clone() for k, v in reference.items()}
    reference["rot"][:] = torch.tensor(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    )
    future["pos"][:, :, 1] += 0.5
    actor, critic = task.goals(state, reference, future)
    torch.testing.assert_close(
        actor[:, :3], torch.tensor([[0.5, 0.0, 0.0]]).expand(2, -1)
    )
    torch.testing.assert_close(
        critic[:, :3], torch.tensor([[0.0, 0.5, 0.0]]).expand(2, -1)
    )
    torch.testing.assert_close(
        actor, task.goal({"rot": state["rot"]}, future, position_frame=reference)
    )
    torch.testing.assert_close(
        actor.view(2, 2, -1)[..., 3:], critic.view(2, 2, -1)[..., 3:]
    )

    # Horizontal translation preserves dynamics, including the predicted step.
    action = torch.zeros(2, 1)
    before, _ = env.reset()
    step = env.step(action)[0]
    env._start.state[:, :2] += torch.tensor([0.25, -0.125])
    moved, _ = env.reset()
    moved_step = env.step(action)[0]
    for a, b in ((before, moved), (step, moved_step)):
        torch.testing.assert_close(a["policy"], b["policy"])
        assert not torch.equal(a["critic"], b["critic"])
    task.reference_displacement = False
    legacy, _ = env.reset()
    assert not torch.equal(legacy["policy"], moved["policy"])
    torch.testing.assert_close(legacy["critic"], moved["critic"])


def test_heading_preview_uses_only_reference_yaw_and_position() -> None:
    env, _ = make_env(
        task_options=dict(reference_heading_preview=True, critic_root_error=True)
    )
    task = env.task
    reference = env.motion.frame(env._start.frame)
    future = env.motion.future(env._start.frame, task.future_offsets)
    state = {k: v.clone() for k, v in reference.items()}
    # The reference is tilted with heading +Y. Future poses face +X.
    reference["rot"][:] = torch.tensor(
        [[0.0, -1.0, 0.0], [0.8, 0.0, 0.6], [-0.6, 0.0, 0.8]]
    )
    future["pos"][:, :, 1] += 0.5
    actor, critic = task.goals(state, reference, future)
    torch.testing.assert_close(
        actor[:, :9],
        torch.tensor([[0.5, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0]]).expand(2, -1),
    )
    state["pos"][:, 0] += 1
    state["rot"] = reference["rot"]
    moved, privileged = task.goals(state, reference, future)
    torch.testing.assert_close(moved, actor)
    torch.testing.assert_close(privileged[:, :-3], actor)
    assert not torch.equal(privileged[:, -3:], critic[:, -3:])

    # Without an explicit root error, the critic still uses measured displacement.
    task.cfg.critic_root_error = False
    _, before = task.goals(state, reference, future)
    state["pos"][:, 0] += 0.3
    moved, after = task.goals(state, reference, future)
    torch.testing.assert_close(moved, actor)
    assert not torch.equal(before, after)


def test_critic_tracking_errors_use_aligned_bodies_without_changing_model_inputs():
    env, _ = make_env(
        task_options=dict(critic_tracking_errors=True, critic_root_error=True)
    )
    task = env.task
    ref = env.motion.frame(env._start.frame)
    moved = {k: v.clone() for k, v in ref.items()}
    moved["pos"][:, :2] += 1
    x = task.critic_features(moved, ref)
    assert x.shape[-1] == task.critic_feature_dim
    torch.testing.assert_close(x[:, : task.feature_dim], task.features(moved))
    torch.testing.assert_close(
        x[:, task.feature_dim : -6], torch.zeros_like(x[:, task.feature_dim : -6])
    )
    moved["q"] += 0.5
    v = task.critic_features(moved, ref)
    torch.testing.assert_close(
        v[:, task.feature_dim : task.feature_dim + task.dof], ref["q"] - moved["q"]
    )
    obs = env.reset()[0]
    assert obs["critic"].shape[-1] == env.single_observation_space["critic"].shape[0]
    assert env._features.shape[-1] == task.feature_dim


def test_progress_cost_matches_overlapping_reference_displacements() -> None:
    torch.manual_seed(47)
    env, wm = make_env(
        structured=True,
        actor_geometry="batched",
        reference_delta=(0.0, -0.01),
        actor_cost=dict(
            progress_weight=0.1, progress_steps=2, progress_speed_scale=0.5
        ),
    )
    env._start.state[:, :2] += torch.tensor([1.0, -0.25])
    actions = torch.full((3, 2, 1), 0.02, requires_grad=True)
    with frozen_world_model(wm):
        env.reset()
        positions, costs = [env.state[0, 1]], []
        for action in actions:
            costs.append(env.step(action)[-1]["actor_cost"])
            positions.append(env.state[0, 1])
        costs = torch.stack(costs)
        # One incomplete window at t=1, then two overlapping full windows.
        # The second clip ends before its first full window.
        y = torch.stack(positions)
        error = (y[2:] - y[:-2] + 0.02) / 0.02
        expected = 0.1 * env.task.max_step_reward * (1 - torch.exp(-error.square()))
        torch.testing.assert_close(costs[1:, 0], expected)
        assert not costs[0].any() and not costs[:, 1].any()
        assert costs[:, 0].sum() > 0
        grad = torch.autograd.grad(costs.sum(), actions)[0]

        env.reset()
        remaining = iter(actions)

        def act(_):
            return TensorDict({"action": next(remaining)}, [2])

        batched = torch.stack(
            [
                step[-1]["actor_cost"]
                for count in (1, 2)
                for _, step in env._batched_steps(count, act)
            ]
        )
        torch.testing.assert_close(batched, costs)
        torch.testing.assert_close(torch.autograd.grad(batched.sum(), actions)[0], grad)


def test_imagined_contact_uses_each_clip_floor_and_each_foot_speed() -> None:
    from types import SimpleNamespace
    from embodichain.extensions.tasks.locomotion.tracking._contact import (
        ImaginedContact,
    )

    env, _ = make_env()
    qpos = np.zeros((8, 8), dtype=np.float32)
    qpos[:, 2] = [0.020, 0.037, 0.041, 0.12, 0.1, 0.1, 0.1, 0.1]
    qpos[:, 6] = 1
    qvel = np.zeros((8, 7), dtype=np.float32)
    qvel[5, 0] = 0.5  # Both feet move at the cutoff.
    qvel[6, 5] = 0.5  # Only the offset tip moves.
    qvel[7, 2] = 1.0  # Vertical speed is ignored.
    motion = MotionLibrary(qpos, qvel, [4, 4], ["low", "high"], ["joint"], 50)
    contact = ImaginedContact(motion, env.task, SimpleNamespace(feet=("base", "tip")))
    # The low clip's interpolated fifth percentile is 0.02255 m, so 0.037
    # qualifies. A single global floor would reject the entire high clip.
    expected = [[1, 1], [1, 1], [0, 0], [0, 0], [1, 1], [0, 0], [1, 0], [1, 1]]
    torch.testing.assert_close(contact.labels, torch.tensor(expected, dtype=torch.bool))


def test_imagined_contact_rewards_stance_without_changing_physical_score() -> None:
    from types import SimpleNamespace
    from math import exp

    with pytest.raises(ValueError, match="profile feet"):
        make_env(task_options=dict(imagined_contact_weight=0.25))
    env, _ = make_env(
        profile=SimpleNamespace(feet=("base", "tip")),
        task_options=dict(imagined_contact_weight=0.25, imagined_contact_height=1.0),
    )
    env.reset()
    ref = env.motion.frame(torch.tensor([1, 7]))
    state = {k: v.clone() for k, v in ref.items()}
    state["v"][:, 0] = 0.3
    state["pos"].requires_grad_()
    state["v"].requires_grad_()
    action = torch.zeros(2, 1)
    physical, terms = env.task.reward(state, ref, action, action)
    assert "contact" not in terms
    assert env.task.max_step_reward == pytest.approx(0.1)
    assert env.task.max_imagined_step_reward == pytest.approx(0.11)
    # At the sigmoid midpoint, only stance gets the exp(-1) stillness bonus.
    ref["contact"] = torch.tensor([[1.0, 1.0], [0.0, 0.0]])
    _, reward, terms, *_ = env._score(
        pack_robot_state(state),
        ref,
        action,
        action,
        env.task.links(ref),
        torch.ones(2, 1),
    )
    still = exp(-1.0)
    expected = 0.25 * torch.tensor([0.75 + still, 0.75])
    torch.testing.assert_close(terms["contact"], expected)
    torch.testing.assert_close(reward, physical + 0.02 * expected)
    position, velocity = torch.autograd.grad(
        (reward - physical).sum(), (state["pos"], state["v"])
    )
    torch.testing.assert_close(position[:, 2], torch.tensor([-0.25, 0.25]))
    torch.testing.assert_close(velocity[:, 0], torch.tensor([-0.01 * still / 0.3, 0.0]))


def test_model_rollout_preserves_early_action_gradient_and_clip_end_validity():
    torch.manual_seed(14)
    env, wm = make_env()
    env.reset()
    actions = torch.full((3, 2, 1), 0.02, requires_grad=True)
    with frozen_world_model(wm):
        rewards = []
        valid = []
        for index, action in enumerate(actions, start=1):
            # Each captured FK input must be dense, including clip-end holds.
            reference = env.motion.future(env._start.frame, torch.tensor([index]))
            expected = env.task.links({k: v[:, 0] for k, v in reference.items()})
            for key, value in vars(expected).items():
                frame = env._reference_links[key][index]
                assert frame.is_contiguous()
                torch.testing.assert_close(frame, value)
            _, reward, terminated, truncated, info = env.step(action)
            rewards.append(reward)
            valid.append(info["next_valid"])
            assert not terminated.any() and not truncated.any()
        torch.testing.assert_close(
            torch.stack(valid),
            torch.tensor([[True, True], [True, False], [True, False]]),
        )
        torch.stack(rewards)[-1].sum().backward()
    assert torch.isfinite(actions.grad).all() and actions.grad[0].abs().sum() > 0
    assert all(p.grad is None for p in wm.parameters())
    with pytest.raises(RuntimeError, match="Reset"):
        env.step(actions[0])


def test_batched_actor_preserves_rollout_and_policy_gradient(monkeypatch):
    """The terminal critic and score must still backpropagate across noisy steps."""
    from types import SimpleNamespace
    from embodichain.learning.rl.algo import APGActorCritic, APGActorCriticCfg
    from embodichain.learning.rl.collector.differentiable import DifferentiableCollector

    compile_fn = torch.compile
    compiled_batches = []
    compiled_steps = []

    def compile_region(fn, **kwargs):
        # Trace an actual full AOTAutograd region on CPU and verify that the
        # collector sent a time-major batch through the optimized path.
        compiled = compile_fn(fn, backend="aot_eager", fullgraph=True)

        def run(predicted, *args):
            if torch.is_tensor(predicted):
                compiled_batches.append(predicted.shape[0])
            else:
                compiled_steps.append(args[0].shape[0])
            return compiled(predicted, *args)

        return run

    monkeypatch.setattr(torch, "compile", compile_region)
    profile = SimpleNamespace(
        tracked_links=("base", "tip"),
        clearance=dict(
            left_leg=[("base", "base", 0.48)],
            right_leg=[("tip", "tip", 0.49)],
        ),
    )

    def run(mode, clip=0.0, *, hooks=True, paired=False, clean=None):
        torch.manual_seed(9 if clean is not None else 13)
        env, wm = make_env(
            noise=True,
            structured=True,
            actor_geometry=mode,
            contact=paired,
            horizon=3 if hooks else 5,
            adjoint_clip=clip,
            adjoint_clip_mode="median" if hooks else "rms",
            action_adjoint_rms_clip=0.0 if hooks else 0.8,
            task_options=(
                dict(
                    critic_root_error=True,
                    reference_heading_preview=paired or not hooks,
                    actor_body_errors=paired,
                    critic_tracking_errors=not hooks,
                    imagined_contact_weight=0.25,
                    imagined_contact_height=1.23,
                    setpoint_history=True,
                    velocity_feedforward=0.25,
                )
                if clip
                else None
            ),
            profile=profile,
            actor_cost={"leg_weight": 1.0, "failure_weight": 0.3},
        )
        env._start.state[:, 2] += 0.23
        if paired:
            env._start.context[:, 1] = 0.015
            env._start.history[..., 0] += 0.015
        env.cfg.action_noise = 0.03 if clean is None else 0.0
        env.cfg.clean_previous_action = bool(clean)
        torch.nn.init.normal_(wm.net[-1].weight, std=0.002)
        size = env.single_observation_space["policy"].shape[0]
        policy = MotionTrackingPolicy(
            MotionTrackingPolicyCfg(
                history_dim=env.task.observation_dim * env.task.cfg.history_steps,
                goal_dim=env.task.goal_dim,
                body_dim=env.task.body_dim,
                critic_dim=env.single_observation_space["critic"].shape[0],
                action_dim=1,
                reflection=(
                    dict(observation=list(range(-size, 0)), action=[-1])
                    if not hooks
                    else None
                ),
                latent_dim=4,
                encoder_hidden=(8,),
                decoder_hidden=(8,),
                critic_hidden=(8,),
            )
        )
        algo = APGActorCritic(APGActorCriticCfg(device="cpu"), policy)
        collector = DifferentiableCollector(
            env,
            policy,
            torch.device("cpu"),
            action_adjoint_max_norm=0.01 if hooks else 0.0,
        )
        collector.reset(seed=42)
        with frozen_world_model(wm):
            algo.begin_update()
            rollout = collector.collect(env.cfg.horizon, deterministic=True)
            result = algo.fixed_backward(rollout)
            assert result.metrics[4] and not result.metrics[5]
            assert all(p.grad is None for p in wm.parameters())
            assert any(g.abs().sum() > 0 for g in result.gradients)
            return (
                env.state.detach(),
                env.history.detach(),
                rollout.observations.detach(),
                result.metrics,
                result.batch.inputs,
                result.batch.successors,
                result.batch.weights,
                result.batch.rewards,
                result.batch.continuation,
                [t.info["actor_cost"].detach() for t in rollout.transitions],
                [t.info["hard_failure"] for t in rollout.transitions],
                [t.info["reward_terms"] for t in rollout.transitions],
                result.gradients,
            )

    reference = run("step")
    for mode in ("batched", "compiled"):
        torch.testing.assert_close(run(mode), reference, rtol=1e-4, atol=1e-6)
    assert compiled_batches == [3 * 2]
    torch.testing.assert_close(
        run("batched", 0.5), run("step", 0.5), rtol=1e-4, atol=1e-6
    )
    torch.testing.assert_close(
        run("fused", 0.5), run("step", 0.5), rtol=1e-4, atol=1e-6
    )
    # Per-action backward hooks opt out of fusion, while recurrent adjoint
    # clipping must remain active inside fullgraph regions without those hooks.
    assert not compiled_steps
    torch.testing.assert_close(
        run("fused", 0.5, hooks=False),
        run("step", 0.5, hooks=False),
        rtol=1e-4,
        atol=1e-6,
    )
    assert compiled_steps == [2] * 3
    # Pair noisy actor and clean dynamics FK only after the joint adjoint
    # boundary. A prismatic tip exposes any leaked pitch, velocity or bias.
    for hooks in (True, False):
        torch.testing.assert_close(
            run("batched", 0.5, paired=True, hooks=hooks),
            run("step", 0.5, paired=True, hooks=hooks),
            rtol=1e-4,
            atol=1e-6,
        )
    # Without exploration the two history conventions have identical
    # values. Sharing a setpoint across the history and model changes the
    # summation order at the action fork and breaks exact gradient parity.
    torch.testing.assert_close(
        run("batched", 0.5, hooks=False, paired=True, clean=False),
        run("batched", 0.5, hooks=False, paired=True, clean=True),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("clean", [False, True])
def test_setpoint_history_keeps_control_and_action_noise_conventions(clean):
    snapshots = []
    for enabled in (False, True):
        torch.manual_seed(7)
        env, wm = make_env(
            structured=True,
            task_options=dict(setpoint_history=enabled, velocity_feedforward=0.25),
        )
        env.cfg.clean_previous_action = clean
        env.cfg.action_noise = 0.1
        env.reset(seed=42)
        action = torch.full((2, 1), 0.2)
        with frozen_world_model(wm):
            _, _, _, _, info = env.step(action)
        recorded = env.history[:, -1, -1:]
        torch.testing.assert_close(recorded, env.previous_action)
        torch.testing.assert_close(
            info["reward_terms"]["action_rate"], -0.1 * recorded[:, 0].square()
        )
        snapshots.append((env.state, recorded))
    # Only the history and rate penalty change. Both predictions receive the
    # same noisy total setpoint, with the velocity lead applied exactly once.
    torch.testing.assert_close(snapshots[0][0], snapshots[1][0])
    residual = snapshots[0][1]
    assert torch.equal(residual, action) is clean
    torch.testing.assert_close(
        snapshots[1][1], residual + (0.25 + 0.25 * 0.5 * 0.2) / 0.5
    )


@pytest.mark.parametrize(
    "mode,first,factor,outlier_scale",
    [
        ("median", 1.0, 2.0, 0.25),
        ("rms", 1.0, 1.0, (65 / 2) ** 0.5 / 8),
        ("rms", 0.0, 2.0, 1.0),  # An expired row cannot erase the remaining gradient.
    ],
)
def test_adjoint_clip_scales_only_the_joint_carry_between_steps(
    mode, first, factor, outlier_scale
):
    def run(factor):
        torch.manual_seed(7)
        env, wm = make_env(structured=True, adjoint_clip=factor, adjoint_clip_mode=mode)
        torch.nn.init.normal_(wm.net[-1].weight, std=0.002)
        env.reset(seed=42)
        action = torch.full((2, 1), 0.2, requires_grad=True)
        with frozen_world_model(wm):
            _, reward, _, _, _ = env.step(action)
            # Every component sees the same row ratio. Only their joint
            # recurrent gradient is clipped, never the immediate reward.
            carry = torch.cat(
                (env.state, env.history.flatten(1), env.previous_action), 1
            )
            loss = first * carry[0].sum() + 8 * carry[1].sum()
            immediate = torch.autograd.grad(reward.sum(), action, retain_graph=True)[0]
            recurrent = torch.autograd.grad(loss, action)[0]
        return carry.detach(), immediate, recurrent

    plain, clipped = run(0.0), run(factor)
    torch.testing.assert_close(clipped[:2], plain[:2])
    assert plain[2][1].abs().sum() > 0
    torch.testing.assert_close(
        clipped[2], plain[2] * torch.tensor([[1.0], [outlier_scale]])
    )


def test_action_adjoint_rms_clips_the_combined_action_gradient_only():
    def run(factor):
        torch.manual_seed(7)
        env, wm = make_env(structured=True, action_adjoint_rms_clip=factor)
        env.reset(seed=42)
        action = torch.full((2, 1), 0.2, requires_grad=True)
        with frozen_world_model(wm):
            _, reward, _, _, _ = env.step(action)
            loss = env.previous_action[0].sum() + 10000 * reward[1]
            grad = torch.autograd.grad(loss, action)[0]
        return env.state, reward, grad

    plain, clipped = run(0), run(1)
    torch.testing.assert_close(clipped[:2], plain[:2])
    rms = plain[2].square().mean().sqrt()
    assert plain[2][0].abs() < rms < plain[2][1].abs()
    torch.testing.assert_close(clipped[2], plain[2].clamp(-rms, rms))


def test_imagined_failure_cost_excludes_natural_clip_end() -> None:
    torch.manual_seed(14)
    env, wm = make_env(actor_cost={"failure_weight": 3.0})
    env._start.state[:, 2] += env.task.cfg.height_threshold
    env.reset()
    action = torch.full((2, 1), 0.1, requires_grad=True)
    with frozen_world_model(wm):
        _, _, _, _, info = env.step(action)
        # Both rows see the same state. Only the second row runs out of data.
        assert info["continuation"][0] > 0 and info["continuation"][1] == 0
        expected = 3 * (1 - info["continuation"][0])
        torch.testing.assert_close(info["actor_cost"], expected.expand(2))
        info["actor_cost"].sum().backward()
        assert torch.isfinite(action.grad).all() and action.grad.abs().sum() > 0


def test_signed_capsule_gap_and_reference_relative_body_cost() -> None:
    from types import SimpleNamespace
    from embodichain.extensions.tasks.locomotion.tracking._clearance import (
        ActorCostCfg,
        SelfClearance,
    )

    profile = SimpleNamespace(
        tracked_links=("a", "b", "c", "d", "e", "f"),
        clearance=dict(
            left_leg=[["a", "b", 0.05]],
            right_leg=[["c", "d", 0.05]],
            left_arm=[["e", "f", 0.05]],
        ),
    )
    geometry = SelfClearance(profile, torch.device("cpu"))
    position = torch.tensor(
        [
            [
                [0.0, 0, 0],
                [0, 0, 1],
                [0.12, 0, 0],
                [0.12, 0, 1],
                [-0.105, 0, 0],
                [-0.105, 0, 1],
            ]
        ],
        requires_grad=True,
    )
    # Parallel limbs, two-centimetre leg clearance and 5 mm arm clearance.
    torch.testing.assert_close(geometry.leg_gap(position), torch.tensor([0.02]))
    cfg = ActorCostCfg(leg_weight=1, body_weight=0.1)
    torch.testing.assert_close(
        geometry.cost(position, position, cfg), torch.tensor([0.6])
    )
    reference = position.detach().clone()
    reference[:, 4:, 0] = -0.13
    value = geometry.cost(position, reference, cfg)
    torch.testing.assert_close(value, torch.tensor([0.65]))
    value.sum().backward()
    assert position.grad[:, 2:4, 0].sum() < 0 and position.grad[:, 4:, 0].sum() > 0
    coincident = torch.zeros_like(position, requires_grad=True)
    geometry.leg_gap(coincident).sum().backward()
    assert torch.isfinite(coincident.grad).all()


def test_last_reference_frame_keeps_reward_without_bootstrapping() -> None:
    from embodichain.learning.rl.algo.apg_actor_critic import (
        differentiable_lambda_returns,
    )

    torch.manual_seed(14)
    env, _ = make_env()
    env._start.frame[1] = 4
    env.reset()
    for _ in range(3):
        _, reward, done, _, info = env.step(torch.full((2, 1), 0.02))
    assert info["next_valid"].all() and not info["hard_failure"].any()
    target = differentiable_lambda_returns(
        reward[None],
        torch.ones_like(reward[None]),
        info["continuation"][None],
        done[None],
        gamma=0.99,
        gae_lambda=0.95,
    )[0]
    assert target[0] > reward[0]
    assert target[1] == reward[1] > 0


def test_detach_preserves_noisy_observation_and_reference_progress():
    env, wm = make_env(noise=True)
    first, _ = env.reset(seed=43)
    before, _, _, _, _ = env.step(torch.ones(2, 1, requires_grad=True) * 0.01)
    before = before.clone()
    state = env.state.detach().clone()
    after = env.detach_state()
    for key in ("policy", "critic"):
        torch.testing.assert_close(after[key], before[key], rtol=0, atol=0)
        assert not after[key].requires_grad
    torch.testing.assert_close(env.state, state, rtol=0, atol=0)
    _, _, _, _, info = env.step(torch.zeros(2, 1))
    assert info["next_valid"].tolist() == [True, False]


def test_policy_actor_and_critic_have_independent_inputs_and_statistics():
    cfg = MotionTrackingPolicyCfg(
        history_dim=18,
        goal_dim=34,
        critic_dim=57,
        action_dim=1,
        latent_dim=4,
        encoder_hidden=(8,),
        decoder_hidden=(8,),
        critic_hidden=(8,),
    )
    p = MotionTrackingPolicy(cfg)
    x = torch.randn(3, 52, requires_grad=True)
    p.update_actor_normalization(x.detach())
    count = p.critic_obs_normalizer.count.clone()
    p.get_differentiable_action(TensorDict({"obs": x}, [3]))["action"].sum().backward()
    assert x.grad[:, :18].abs().sum() > 0 and x.grad[:, 18:].abs().sum() > 0
    assert all(v.grad is None for v in p.critic.parameters())
    assert p.critic_obs_normalizer.count == count
    p.update_critic_normalization(torch.randn(3, 57))
    assert p.critic_obs_normalizer.count == 3
    clone = MotionTrackingPolicy(cfg)
    clone.load_state_dict(p.state_dict())
    torch.testing.assert_close(clone.actor(x), p.actor(x), rtol=0, atol=0)


def test_local_decoder_features_use_measured_gyro_without_world_translation():
    env, _ = make_env(
        task_options=dict(actor_body_errors=True, reference_heading_preview=True)
    )
    task = env.task
    base, _ = env.reset()
    observation = base["policy"]
    assert observation.shape[-1] == 18 + 34 + 16
    torch.testing.assert_close(observation[:, -16:-10], torch.zeros(2, 6))
    env.state[:, :3] += torch.tensor((10.0, -3.0, 5.0))
    torch.testing.assert_close(env._refresh()["policy"], observation)
    history = env.history.clone()
    # A tip one metre forward travels at 2 m/s sideways at this yaw rate.
    history[:, -1, 4] = 2.0
    history.requires_grad_()
    goal = observation[:, 18:52]
    inputs = task.actor_input(history, goal)
    torch.testing.assert_close(
        inputs[:, -13:-10], torch.tensor([[0.0, 2.0, 0.0]]).expand(2, 3)
    )
    inputs[:, -12].sum().backward()
    torch.testing.assert_close(history.grad[:, -1, 4], torch.ones(2))
    assert not history.grad[:, 0].any()


def test_mirrored_local_policy_and_histogram_critic_after_apg_step():
    from embodichain.extensions.tasks.locomotion.tracking._training.learning.symmetry import (
        Mirror,
        TiedActor,
        TiedCritic,
        actor_reflection,
    )
    from embodichain.learning.rl.algo import APGActorCritic, APGActorCriticCfg
    from embodichain.learning.rl import DifferentiableTrainer, DifferentiableTrainerCfg

    env, wm = make_env(
        task_options=dict(
            actor_body_errors=True,
            reference_heading_preview=True,
            critic_root_error=True,
            critic_tracking_errors=True,
        ),
    )
    cfg = MotionTrackingPolicyCfg(
        history_dim=18,
        goal_dim=34,
        action_dim=1,
        critic_dim=env.single_observation_space["critic"].shape[-1],
        latent_dim=4,
        encoder_hidden=(8,),
        decoder_hidden=(8,),
        critic_hidden=(8,),
        near_frames=1,
        body_dim=env.task.body_dim,
        critic_bins=32,
        critic_limit=10.0,
    )
    policy = MotionTrackingPolicy(cfg)
    algorithm = APGActorCritic(
        APGActorCriticCfg(
            device="cpu",
            critic_epochs=1,
            critic_minibatches=1,
            critic_target_tau=0.5,
            update_critic_normalization=True,
        ),
        policy,
    )
    mapping = ([0], [-1.0])
    mirror = Mirror(mapping, torch.device("cpu"))
    tied = TiedActor(policy.actor, mirror, env.task)
    tied.bind(algorithm.optimizer)
    critic = TiedCritic(policy, mirror, env.task)
    critic.bind(algorithm.critic_optimizer)
    algorithm.sync_critic_target()
    policy.critic_normalization_hook = critic.normalize
    trainer = DifferentiableTrainer(
        DifferentiableTrainerCfg(deterministic_actions=True, rollout_mode="complete"),
        env,
        policy,
        algorithm,
    )
    with frozen_world_model(wm):
        metrics = trainer.update_once()
    assert metrics["critic_updates"] == 1 and metrics["critic_loss"] > 0
    x = torch.randn(3, policy.obs_dim, requires_grad=True)
    indices = torch.tensor(actor_reflection(env.task, mapping)["observation"])
    flipped = x[:, indices.abs() - 1] * indices.sign()
    torch.testing.assert_close(policy.actor(x), -policy.actor(flipped))
    with torch.no_grad():
        for parameter in policy.actor.encoder.parameters():
            parameter.zero_()
    policy.actor(x).sum().backward()
    assert x.grad[:, 18:35].abs().sum() > 0
    assert not x.grad[:, 35:52].any()
    assert x.grad[:, 52:].abs().sum() > 0

    def value(obs):
        return policy.get_value(TensorDict({"critic_obs": obs}, [3]))["value"]

    obs = torch.randn(3, cfg.critic_dim, requires_grad=True)
    v = value(obs)
    mirrored = obs[:, critic.inputs[0]] * critic.inputs[1]
    torch.testing.assert_close(v, value(mirrored))
    torch.testing.assert_close(algorithm._value(obs), algorithm._value(mirrored))
    v.sum().backward()
    assert obs.grad.abs().sum() > 0
    clone = MotionTrackingPolicy(MotionTrackingPolicyCfg(**policy.get_extra_state()))
    clone.load_state_dict(policy.state_dict())
    torch.testing.assert_close(clone.actor(x), policy.actor(x))


def test_histogram_targets_integrate_gaussian_over_bins():
    cfg = MotionTrackingPolicyCfg(
        history_dim=2,
        goal_dim=2,
        critic_dim=3,
        action_dim=1,
        latent_dim=4,
        encoder_hidden=(8,),
        decoder_hidden=(8,),
        critic_hidden=(8,),
        critic_bins=4,
        critic_limit=2.0,
    )
    policy = MotionTrackingPolicy(cfg)
    y = torch.tensor([-6.0, 0.0, 0.5, 5.0])
    cdf = torch.distributions.Normal(y.clamp(-2.0, 2.0)[:, None], 0.75).cdf(
        torch.arange(-2.0, 3.0)
    )
    probs = cdf.diff() / (cdf[:, -1:] - cdf[:, :1])
    logits = torch.randn(4, 4)
    expected = torch.nn.functional.cross_entropy(logits, probs, reduction="none")
    torch.testing.assert_close(policy.critic_criterion(logits, y), expected)
    data = TensorDict({"critic_obs": torch.randn(4, 3)}, [4])
    torch.testing.assert_close(policy.get_value(data)["value"], torch.zeros(4))


def test_compiled_transition_matches_eager_values_noise_and_multistep_gradients(
    monkeypatch,
):
    compile_fn = torch.compile
    monkeypatch.setattr(
        torch,
        "compile",
        lambda fn, **kwargs: compile_fn(fn, backend="aot_eager", fullgraph=True),
    )
    results = []
    for mode in (None, "default"):
        torch.manual_seed(14)
        env, wm = make_env(noise=True, compile_mode=mode)
        env.cfg.action_noise = 0.1
        env.reset(seed=42)
        actions = torch.full((3, 2, 1), 0.02, requires_grad=True)
        with frozen_world_model(wm), torch.device(actions.device):
            rewards = []
            for action in actions:
                observation, reward, _, _, info = env.step(action)
                rewards.append(reward)
            objective = torch.stack(rewards).sum() + 0.01 * observation["policy"].sum()
            gradient = torch.autograd.grad(objective, actions)[0]
        results.append(
            (
                env.state.detach(),
                env.history.detach(),
                observation["policy"].detach(),
                info["continuation"].detach(),
                objective.detach(),
                gradient,
            )
        )
    for eager, compiled in zip(*results):
        torch.testing.assert_close(compiled, eager, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("compiled", [False, True])
def test_task_analytics_preserves_values_and_state_gradients(compiled):
    """The physical task fusion retains the independently callable objectives."""
    env, _ = make_env()
    task = env.task
    frame = torch.tensor([1, 3])
    reference = env.motion.frame(frame)
    future = env.motion.future(frame, task.future_offsets)
    state = {k: v.clone() for k, v in reference.items()}
    state["q"] = (state["q"] + 0.17).requires_grad_()
    state["v"] = (state["v"] + 0.12).requires_grad_()
    action = torch.full((2, 1), 0.08, requires_grad=True)
    previous = torch.full_like(action, -0.03)
    bias = torch.full_like(action, 0.01)
    expected_reward, expected_terms = task.reward(state, reference, action, previous)
    expected_failed, expected_continuation = task.termination(state, reference)
    expected = {
        "reward": expected_reward,
        "reward_terms": expected_terms,
        "tracking_errors": task.tracking_errors(state, reference),
        "failed": expected_failed,
        "continuation": expected_continuation,
        "observation": task.observation(state, action, bias),
        "goal": task.goal(state, future, position_frame=reference),
        "critic_goal": task.goal(state, future),
        "features": task.features(state),
    }
    evaluate = task.analytics
    if compiled:
        evaluate = torch.compile(evaluate, backend="aot_eager", fullgraph=True)
    actual = evaluate(state, reference, future, action, previous, bias)
    torch.testing.assert_close(actual, expected)
    inputs = (state["q"], state["v"], action)
    expected_gradient = torch.autograd.grad(
        expected_reward.sum(), inputs, retain_graph=True
    )
    actual_gradient = torch.autograd.grad(actual["reward"].sum(), inputs)
    torch.testing.assert_close(actual_gradient, expected_gradient)


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("solver_failure", [False, True])
def test_physical_transition_excludes_invalid_rows(compiled, solver_failure):
    """Divergent state rows terminate with finite features and zero return."""
    from embodichain.extensions.tasks.locomotion.tracking.motion_tracking import (
        MotionTrackingEnv,
    )

    env, _ = make_env()
    frame = torch.tensor([1, 3])
    reference = env.motion.frame(frame)
    state = {key: value.clone() for key, value in reference.items()}
    state["q"][0] += 0.17
    if not solver_failure:
        state["q"][1] = float("nan")
    state["q"].requires_grad_()
    action = torch.full((2, 1), 0.08)
    zero = torch.zeros_like(action)
    owner = object.__new__(MotionTrackingEnv)
    owner.motion, owner.task = env.motion, env.task
    evaluate = owner._compute_transition
    if compiled:
        evaluate = torch.compile(evaluate, backend="aot_eager", fullgraph=True)
    invalid = torch.tensor([0, int(solver_failure)], dtype=torch.int32)
    result = evaluate(state, frame, action, zero, zero, invalid)
    assert result["valid"].tolist() == [True, False]
    assert result["failed"][1]
    assert result["reward"][1] == 0
    assert result["continuation"][1] == 0
    for key in ("observation", "goal", "critic_goal", "features"):
        assert torch.isfinite(result[key]).all()
    for key, value in reference.items():
        torch.testing.assert_close(result["state"][key][1], value[1])
    expected, _ = env.task.reward(result["state"], reference, action, zero)
    torch.testing.assert_close(result["reward"][0], expected[0])
    gradient = torch.autograd.grad(result["reward"].sum(), state["q"])[0]
    assert torch.isfinite(gradient).all()
    torch.testing.assert_close(gradient[1], torch.zeros_like(gradient[1]))


def test_solver_faults_latch_only_for_the_current_control_interval(monkeypatch) -> None:
    """A healthy fourth substep must not erase a bad second substep."""
    from types import SimpleNamespace
    import warp as wp
    from embodichain.lab.gym.envs import EmbodiedEnv
    from embodichain.lab.sim.physics import _mujoco_validity as validity
    from embodichain.extensions.tasks.locomotion.tracking.motion_tracking import (
        MotionTrackingEnv,
    )

    contact = SimpleNamespace(
        worldid=wp.array([0, 1, 2, 3], dtype=int, device="cpu"),
        dist=wp.zeros(4, dtype=float, device="cpu"),
        pos=wp.zeros(4, dtype=wp.vec3, device="cpu"),
        frame=wp.zeros(4, dtype=wp.mat33, device="cpu"),
    )
    data = SimpleNamespace(
        nworld=5,
        naconmax=4,
        nacon=wp.array([3], dtype=int, device="cpu"),
        contact=contact,
        overflow=wp.zeros(5, dtype=int, device="cpu"),
    )
    ctx = SimpleNamespace(result=SimpleNamespace(world=object()), device="cpu")
    backend = SimpleNamespace(mujoco_solver=SimpleNamespace(mjw_data=data))
    monkeypatch.setattr(validity, "get_newton_backend", lambda world: backend)
    env = object.__new__(MotionTrackingEnv)
    env._diagnostics = validity._MuJoCoValidity()
    env._diagnostics.initialize(ctx)
    inject = True

    def simulate(self):
        for index in range(4):
            if inject and index == 1:
                wp.to_torch(data.overflow)[4] = 4
                wp.to_torch(contact.dist)[0] = float("nan")
                wp.to_torch(contact.pos)[1, 1] = float("inf")
                wp.to_torch(contact.frame)[2, 1, 1] = float("nan")
            else:
                for buf in (data.overflow, contact.dist, contact.pos, contact.frame):
                    buf.zero_()
            wp.to_torch(contact.dist)[3] = float("nan")  # Inactive capacity.
            self._diagnostics(ctx, index, 4, 0.005)

    monkeypatch.setattr(EmbodiedEnv, "_advance_physics", simulate)
    env._advance_physics()
    assert env._diagnostics.invalid.tolist() == [1, 1, 1, 0, 1]
    inject = False
    env._advance_physics()
    assert not env._diagnostics.invalid.any()


def test_physical_episode_metrics_own_storage_across_task_invocations(monkeypatch):
    """Reset metrics remain writable when a compiled producer reuses its output."""
    from types import SimpleNamespace
    from embodichain.lab.gym.envs.embodied_env import EmbodiedEnv
    from embodichain.extensions.tasks.locomotion.tracking.motion_tracking import (
        MotionTrackingEnv,
    )

    model_env, _ = make_env()
    env = object.__new__(MotionTrackingEnv)
    env.motion, env.task = model_env.motion, model_env.task
    env.motion_cfg = SimpleNamespace(gamma=0.99)
    env.motion_frame = torch.tensor([1, 3])
    state = env.motion.frame(env.motion_frame)
    env.read_state = lambda: state
    zero = torch.zeros(2, 1)
    env.position_action = SimpleNamespace(
        history_actions=zero, previous_history_actions=zero, position_bias=zero
    )
    env._episode_steps = torch.zeros(2, dtype=torch.long)
    env._episode_discounted_return = torch.zeros(2)
    env._reward = torch.zeros(2)
    env._failed = torch.zeros(2, dtype=torch.bool)
    env._continuation = torch.ones(2)
    env._refresh = lambda *args, **kwargs: None
    outputs = {}

    def evaluate(*args):
        outputs.update(env._compute_transition(*args))
        return outputs

    env._diagnostics = SimpleNamespace(invalid=torch.zeros(2, dtype=torch.int32))
    env._task_analytics = evaluate
    monkeypatch.setattr(EmbodiedEnv, "_update_sim_state", lambda *args, **kw: None)
    env._update_sim_state()
    expected_reward = env._reward.clone()
    outputs["reward"].zero_()
    outputs["failed"].fill_(True)
    outputs["continuation"].zero_()
    torch.testing.assert_close(env._reward, expected_reward)
    assert not env._failed.any()
    assert (env._continuation > 0).all()
    env._reward.zero_()
    env._continuation.fill_(1)
    assert not outputs["continuation"].any()


@pytest.mark.parametrize("twin", [False, True])
def test_configured_model_policy_update_shares_workflow_resources(twin):
    from embodichain.learning.rl.policies import build_policy
    from embodichain.learning.rl.algo import build_algo
    from embodichain.learning.rl.differentiable_trainer import (
        DifferentiableTrainer,
        DifferentiableTrainerCfg,
    )
    from embodichain.learning.rl.runtime import build_learning_policy_runtime

    torch.manual_seed(22)
    source, model = make_env()
    with pytest.raises(ValueError, match="dimensions differ"):
        build_policy(
            {
                "name": "motion_tracking",
                "cfg": {
                    "history_dim": 18,
                    "goal_dim": 34,
                    "critic_dim": 57,
                    "action_dim": 29,
                },
            },
            source.single_observation_space,
            source.single_action_space,
            torch.device("cpu"),
        )
    task = source.task
    config = {
        "trainer": {
            "learning_env": {
                "name": "MotionTrackingModelRL",
                "cfg": {"horizon": 3, "observation_noise": False},
            },
        },
        "policy": {
            "name": "motion_tracking",
            "cfg": {
                "history_dim": task.observation_dim * task.cfg.history_steps,
                "goal_dim": task.goal_dim,
                "critic_dim": source.single_observation_space["critic"].shape[0],
                "action_dim": 1,
                "latent_dim": 4,
                "encoder_hidden": [8],
                "decoder_hidden": [8],
                "critic_hidden": [8],
                "twin_critic": twin,
            },
        },
        "algorithm": {
            "name": "apg_actor_critic",
            "cfg": {
                "optimizer": {"learning_rate": 0.002},
                "critic_optimizer": {"learning_rate": 0.003},
                "critic_epochs": 1,
                "critic_minibatches": 1,
            },
        },
    }
    starts = source._start

    def provider():
        return starts

    resources = {
        "model": model,
        "motion": source.motion,
        "task": task,
        "start_provider": provider,
    }

    runtime = build_learning_policy_runtime(
        config, device=torch.device("cpu"), num_envs=2, resources=resources
    )
    algorithm = build_algo(
        config["algorithm"]["name"],
        config["algorithm"]["cfg"],
        runtime.policy,
        runtime.device,
    )
    trainer = DifferentiableTrainer(
        DifferentiableTrainerCfg(rollout_mode="complete", deterministic_actions=True),
        runtime.env,
        runtime.policy,
        algorithm,
    )
    assert runtime.env is not source
    assert runtime.env.model is model
    assert runtime.env.motion is source.motion
    assert runtime.env.task is task
    assert runtime.env.start_provider is provider
    assert runtime.env.cfg.horizon == 3
    assert trainer.algorithm.critic_optimizer.param_groups[0]["lr"] == 0.003
    with pytest.raises(ValueError, match="fixed_horizon"):
        DifferentiableTrainer(
            DifferentiableTrainerCfg(), runtime.env, runtime.policy, algorithm
        )
    with pytest.raises(ValueError, match="Episode evaluation"):
        DifferentiableTrainer(
            trainer.cfg, runtime.env, runtime.policy, algorithm, eval_env=runtime.env
        )
    original_actor = [
        parameter.detach().clone() for parameter in runtime.policy.actor.parameters()
    ]
    original_model = [parameter.detach().clone() for parameter in model.parameters()]
    if twin:
        with torch.no_grad():
            for head, bias in zip(runtime.policy.critic, (1.0, 3.0)):
                head[-1].weight.zero_()
                head[-1].bias.fill_(bias)
        x = torch.zeros(2, runtime.policy.critic_obs_dim)
        torch.testing.assert_close(algorithm._value(x), torch.full((2,), 2.0))
        torch.testing.assert_close(algorithm._value(x, "actor_value"), torch.ones(2))
    with frozen_world_model(model):
        trainer.update_once()
    if twin:
        for head, bias in zip(runtime.policy.critic, (1.0, 3.0)):
            assert head[-1].bias.item() != bias
    assert trainer.num_updates == 1
    assert trainer.global_step == 6
    assert not trainer.ret_window
    assert any(
        not torch.equal(old, new)
        for old, new in zip(original_actor, runtime.policy.actor.parameters())
    )
    for old, new in zip(original_model, model.parameters()):
        torch.testing.assert_close(old, new, rtol=0, atol=0)
        assert new.grad is None
    runtime.close()


@pytest.mark.parametrize("failed_draws", [0, 3, 4])
def test_replay_motion_starts_preserves_order_history_and_draw_budget(
    failed_draws: int,
) -> None:
    from types import SimpleNamespace

    from embodichain.extensions.tasks.locomotion.tracking.motion_model import (
        replay_motion_starts,
    )

    env, _ = make_env()
    task = env.task
    batch, candidates, history_length = 2, 8, 2
    row = torch.arange(candidates, dtype=torch.float32)[:, None]
    age = torch.arange(history_length, dtype=torch.float32)[None, :]
    q = row * 10 + age
    bias = (row + 1) / 8 + age / 16
    state = {
        "pos": torch.zeros(candidates, history_length, 3),
        "rot": torch.eye(3).expand(candidates, history_length, 3, 3).clone(),
        "v": torch.zeros(candidates, history_length, 3),
        "w": torch.stack((q + 0.25, q + 0.5, q + 0.75), -1),
        "q": q[..., None],
        "qd": (-q - 1)[..., None],
    }
    context = torch.zeros(candidates, history_length, 5)
    context[..., 0] = 9  # Distinct from the encoder bias at context[..., 1].
    context[..., 1] = bias
    context[..., 2:] = -7
    packed_state = pack_robot_state(state)
    frame = (
        1000
        + torch.arange(candidates, dtype=torch.int64)[:, None]
        + torch.arange(history_length, dtype=torch.int64)[None, :]
        - 1
    )
    template = {
        "state": packed_state,
        "context": context,
        "frame": frame,
        "previous_action": (2 * q + 0.5)[..., None],
        "usable": torch.ones(candidates, history_length, dtype=torch.bool),
    }
    template["usable"][2, -1] = False  # Current transition is unusable.
    template["usable"][4, 0] = False  # Only older history is unusable.
    complete = torch.tensor([False, True, True, True, True, False, True, True])
    requests = []
    supplied = []

    def sample_starts(
        count, length, *, fields=None, generator=None, environment_weights=None
    ):
        assert environment_weights is None
        requests.append((count, length))
        history = {
            name: value.clone()
            for name, value in template.items()
            if fields is None or name in fields
        }
        start = {name: value[:, -1].clone() for name, value in history.items()}
        if len(requests) <= failed_draws:
            # One valid row is insufficient; rows must not accumulate across draws.
            history["usable"].zero_()
            history["usable"][1] = True
            start["usable"].zero_()
            start["usable"][1] = True
        data = {
            "start": start,
            "history": history,
            "history_valid": torch.ones(candidates, history_length, dtype=torch.bool),
            "history_complete": complete.clone(),
        }
        supplied.append(data)
        return data

    replay = SimpleNamespace(sample_starts=sample_starts)
    if failed_draws == 4:
        with pytest.raises(RuntimeError, match="too few usable starts"):
            replay_motion_starts(replay, batch, task)
        assert requests == [(candidates, history_length)] * 4
        return

    actual = replay_motion_starts(replay, batch, task)
    assert requests == [(candidates, history_length)] * (failed_draws + 1)

    # The first valid rows are explicitly 1 and 3; 6 and 7 are surplus.
    selected_rows = [1, 3]
    expected_history = torch.tensor(
        [
            [
                [
                    10 * row_id + t + (row_id + 1) / 8 + t / 16,
                    -(10 * row_id + t) - 1,
                    10 * row_id + t + 0.25,
                    10 * row_id + t + 0.5,
                    10 * row_id + t + 0.75,
                    0.0,
                    0.0,
                    -1.0,
                    2 * (10 * row_id + t) + 0.5,
                ]
                for t in range(history_length)
            ]
            for row_id in selected_rows
        ]
    )
    expected = {
        "state": packed_state[selected_rows, -1],
        "context": context[selected_rows, -1],
        "frame": torch.tensor([1001, 1003]),
        "previous_action": torch.tensor([[22.5], [62.5]]),
        "valid": torch.tensor([True, True]),
        "history": expected_history,
    }
    for name, value in expected.items():
        torch.testing.assert_close(getattr(actual, name), value, rtol=0, atol=0)
        assert not getattr(actual, name).requires_grad

    # A retained draw may be overwritten after return without changing the starts.
    for data in supplied:
        for group in ("start", "history"):
            for value in data[group].values():
                value.zero_()
        data["history_complete"].zero_()
        data["history_valid"].zero_()
    for name, value in expected.items():
        torch.testing.assert_close(getattr(actual, name), value, rtol=0, atol=0)


def test_checkpointed_motion_model_restores_noisy_history_and_policy_gradients(
    tmp_path,
):
    from embodichain.learning.rl import DifferentiableTrainer, DifferentiableTrainerCfg
    from embodichain.learning.rl.algo import APGActorCritic, APGActorCriticCfg

    def update(mode):
        torch.manual_seed(17)
        env, wm = make_env(
            noise=True,
            reference_delta=(-0.005, 0.0),
            actor_cost=dict(progress_weight=0.1, progress_steps=2),
        )
        cfg = MotionTrackingPolicyCfg(
            history_dim=env.task.observation_dim * env.task.cfg.history_steps,
            goal_dim=env.task.goal_dim,
            critic_dim=env.single_observation_space["critic"].shape[0],
            action_dim=1,
            latent_dim=4,
            encoder_hidden=(8,),
            decoder_hidden=(8,),
            critic_hidden=(8,),
        )
        policy = MotionTrackingPolicy(cfg)
        algo = APGActorCritic(
            APGActorCriticCfg(
                device="cpu",
                critic_epochs=1,
                critic_minibatches=1,
                update_critic_normalization=True,
                critic_target_tau=0.05,
            ),
            policy,
        )
        trainer = DifferentiableTrainer(
            DifferentiableTrainerCfg(
                rollout_mode=mode,
                segment_length=2,
                rollout_seed=5,
                deterministic_actions=True,
            ),
            env,
            policy,
            algo,
        )
        with frozen_world_model(wm):
            metrics = trainer.update_once()
        obs = env.detach_state().clone()
        following, _ = env.reset()
        assert metrics["skipped_update"] == 0 and trainer.global_step == 6
        if mode == "complete":
            path = trainer.save_checkpoint(tmp_path / "motion.pt")
            trainer.global_step = 0
            trainer.load_checkpoint(path)
            assert trainer.global_step == 6
            payload = torch.load(path, weights_only=True)
            del payload["metadata"]["trainer_config"]["differentiation"]
            del payload["bptt_state"], payload["num_skipped_updates"]
            torch.save(payload, path)
            trainer.global_step = 0
            with pytest.raises(ValueError, match="differentiation"):
                trainer.load_checkpoint(path)
            assert trainer.global_step == 0
        return metrics, obs, following, tuple(policy.parameters()), policy

    full = update("complete")
    replay = update("checkpointed_bptt")
    for key in ("loss", "grad_norm", "critic_loss"):
        assert full[0][key] == pytest.approx(replay[0][key], rel=1e-4, abs=1e-6)
    for i in (1, 2):
        for field in ("policy", "critic"):
            torch.testing.assert_close(full[i][field], replay[i][field], rtol=0, atol=0)
    for x, y in zip(full[3], replay[3], strict=True):
        torch.testing.assert_close(x, y, rtol=1e-4, atol=1e-6)
    full_norm = full[4].critic_obs_normalizer
    replay_norm = replay[4].critic_obs_normalizer
    assert int(replay_norm.count) > 0
    assert int(replay_norm.count) == int(full_norm.count)
    torch.testing.assert_close(replay_norm.mean, full_norm.mean, rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(
        replay_norm.variance, full_norm.variance, rtol=1e-4, atol=1e-6
    )


@pytest.mark.parametrize("late_batch", [1, 2])
def test_resuming_before_and_after_horizon_switch_counts_imagined_transitions(
    late_batch,
):
    from copy import deepcopy
    from embodichain.learning.rl import DifferentiableTrainer, DifferentiableTrainerCfg
    from embodichain.learning.rl.algo import APGActorCritic, APGActorCriticCfg

    env, wm = make_env(horizon=3, structured=True, actor_geometry="batched")
    env.cfg.horizon_switch = 1
    env.cfg.late_horizon = 6
    env.cfg.late_batch = late_batch
    start = env._start
    env.start_provider = lambda: MotionModelStart(
        **{key: value[: env.num_envs] for key, value in vars(start).items()}
    )
    policy = MotionTrackingPolicy(
        MotionTrackingPolicyCfg(
            history_dim=18,
            goal_dim=34,
            critic_dim=env.single_observation_space["critic"].shape[0],
            action_dim=1,
            latent_dim=4,
            encoder_hidden=(8,),
            decoder_hidden=(8,),
            critic_hidden=(8,),
        )
    )
    algo = APGActorCritic(
        APGActorCriticCfg(device="cpu", critic_epochs=1, critic_minibatches=1), policy
    )
    trainer = DifferentiableTrainer(
        DifferentiableTrainerCfg(rollout_mode="complete", deterministic_actions=True),
        env,
        policy,
        algo,
    )
    with frozen_world_model(wm):
        initial = deepcopy(trainer.state_dict())
        trainer.update_once()
        assert trainer.global_step == 6
        trainer.update_once()
        assert trainer.global_step == 6 + 6 * late_batch
        assert env.state.shape[0] == late_batch
        late = deepcopy(trainer.state_dict())
        trainer.load_state_dict(initial)
        trainer.update_once()
        assert trainer.global_step == 6 and env.state.shape[0] == 2
        trainer.load_state_dict(late)
        trainer.update_once()
        assert trainer.global_step == 6 + 12 * late_batch
        assert env.state.shape[0] == late_batch and env.cfg.horizon == 3


@pytest.mark.gpu
@pytest.mark.parametrize("late_batch", [0, 1, 2])
def test_complete_cuda_graph_replays_fresh_starts_and_actor_critic_updates(late_batch):
    """Compare real warmup, capture and replay across a curriculum switch."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from dataclasses import replace
    from embodichain.learning.rl import DifferentiableTrainer, DifferentiableTrainerCfg
    from embodichain.learning.rl.algo import APGActorCritic, APGActorCriticCfg

    def run(graph):
        torch.manual_seed(17)
        device = torch.device("cuda:0")
        env, wm = make_env(noise=True, device=device)
        env.cfg.action_noise = 0.03
        if late_batch:
            env.cfg.horizon_switch = 4
            env.cfg.late_horizon = 6
            env.cfg.late_batch = late_batch
        start = env._start
        policy = MotionTrackingPolicy(
            MotionTrackingPolicyCfg(
                history_dim=env.task.observation_dim * env.task.cfg.history_steps,
                goal_dim=env.task.goal_dim,
                critic_dim=env.single_observation_space["critic"].shape[0],
                action_dim=1,
                latent_dim=4,
                encoder_hidden=(8,),
                decoder_hidden=(8,),
                critic_hidden=(8,),
                twin_critic=not late_batch,
                critic_bins=32 if late_batch else 0,
                critic_limit=10.0 if late_batch else 0.0,
            ),
            device=device,
        )
        algo = APGActorCritic(
            APGActorCriticCfg(
                device=str(device),
                critic_epochs=1,
                critic_minibatches=2,
                update_critic_normalization=True,
            ),
            policy,
        )
        trainer = DifferentiableTrainer(
            DifferentiableTrainerCfg(
                rollout_mode="complete",
                deterministic_actions=True,
                use_cuda_graph=graph,
                action_adjoint_max_norm=0.01,
                rollout_seed=5,
            ),
            env,
            policy,
            algo,
        )
        history = []
        with frozen_world_model(wm):
            for i in range(9):
                if i == 4:
                    # A hard failure affects soft survival and the cost but
                    # never resets a fixed-horizon motion-model trajectory.
                    start.state[0, 2] += env.task.cfg.height_threshold + 0.02
                valid = start.valid.clone()
                if i in (3, 5, 7):
                    valid[1] = False  # Odd number of rows, unequal minibatches.

                def provide():
                    sample = replace(
                        start,
                        context=start.context + 0.01 * i,
                        valid=valid & (i < 8),
                    )
                    return MotionModelStart(
                        **{
                            key: value[: env.num_envs]
                            for key, value in vars(sample).items()
                        }
                    )

                env.start_provider = provide
                env.actor_cost.failure_weight = (
                    3.0 if i >= 4 and not late_batch else 0.0
                )
                algo.critic_optimizer.param_groups[0]["lr"] *= 0.9
                metrics = trainer.update_once()
                assert metrics["critic_updates"] == (2 if i < 8 else 0)
                if late_batch and i >= 4:
                    assert trainer.global_step == 24 + 6 * late_batch * (i - 3)
                if graph and i in (3, 7):
                    assert trainer.bptt_strategy.actor_graph_status == "cuda_graph"
                    assert algo.critic_graph_status == "cuda_graph"
                history.append(
                    {k: v for k, v in metrics.items() if k != "critic_seconds"}
                )
        assert all(p.grad is None for p in wm.parameters())
        return history, policy.state_dict(), env.detach_state()

    expected, weights, obs = run(False)
    actual, graph_weights, graph_obs = run(True)
    for a, b in zip(actual, expected, strict=True):
        assert a == pytest.approx(b, rel=1e-4, abs=1e-6)
    for name, tensor in weights.items():
        if isinstance(tensor, torch.Tensor):
            torch.testing.assert_close(
                graph_weights[name], tensor, rtol=1e-4, atol=1e-6
            )
    for field in ("policy", "critic"):
        torch.testing.assert_close(graph_obs[field], obs[field], rtol=1e-4, atol=1e-6)


@pytest.mark.gpu
def test_checkpointed_motion_model_compile_reduce_overhead_stays_bounded():
    """Checkpointed BPTT on compiled MotionModelEnv must not leak CUDA graphs or alias _reference_links."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for reduce-overhead CUDA graph regression test")
    from torch._inductor import cudagraph_trees
    from embodichain.learning.rl import DifferentiableTrainer, DifferentiableTrainerCfg
    from embodichain.learning.rl.algo import APGActorCritic, APGActorCriticCfg

    device = torch.device("cuda:0")
    torch._dynamo.reset()
    cudagraph_trees.reset_cudagraph_trees()
    try:

        def build_trainer(compile_mode: str | None):
            torch.manual_seed(17)
            qpos = np.zeros((32, 8), dtype=np.float32)
            qpos[:, 2] = 1
            qpos[:, 6] = 1
            motion = MotionLibrary(
                qpos,
                np.zeros((32, 7), dtype=np.float32),
                [32],
                ["stand"],
                ["joint"],
                50,
                device=device,
            )
            kin = TreeKinematics(URDF, ["joint"], device=device)
            task = MotionTrackingTask(
                kin,
                torch.zeros(1, device=device),
                torch.ones(1, device=device) * 0.5,
                torch.tensor([[-1.0, 1.0]], device=device),
                torch.ones(1, device=device),
                ["base", "tip"],
                MotionTrackingCfg(history_steps=2, future_offsets=(1, 2)),
            )
            wm = KinematicWorldModel(
                URDF,
                KinematicWorldModelCfg(
                    joint_names=("joint",),
                    resting_position=(0.0,),
                    action_dim=1,
                    context_dim=5,
                    hidden_dims=(16, 16),
                ),
            ).to(device)
            env = MotionModelEnv(
                8,
                device,
                model=wm,
                motion=motion,
                task=task,
                cfg=MotionModelCfg(
                    horizon=8,
                    observation_noise=True,
                    goal_position_noise=0.05,
                    compile_mode=compile_mode,
                ),
            )
            frame = torch.zeros(8, dtype=torch.long, device=device)
            state = motion.frame(frame)
            prev = torch.zeros(8, 1, device=device)
            env.set_starts(
                MotionModelStart(
                    pack_robot_state(state),
                    torch.zeros(8, 5, device=device),
                    frame,
                    task.observation(state, prev, torch.zeros_like(prev))[
                        :, None
                    ].expand(-1, 2, -1),
                    prev,
                    torch.ones(8, dtype=torch.bool, device=device),
                )
            )
            policy = MotionTrackingPolicy(
                MotionTrackingPolicyCfg(
                    history_dim=task.observation_dim * task.cfg.history_steps,
                    goal_dim=task.goal_dim,
                    critic_dim=env.single_observation_space["critic"].shape[0],
                    action_dim=1,
                    latent_dim=4,
                    encoder_hidden=(16,),
                    decoder_hidden=(16,),
                    critic_hidden=(16,),
                ),
                device=device,
            )
            # Unused parameters must keep grad=None even when the replay needs
            # persistent buffers for gradients from earlier blocks.
            unused = torch.nn.Parameter(torch.ones(1, device=device))
            policy.actor.register_parameter("unused", unused)
            if compile_mode is not None:
                policy.actor.compile(mode=compile_mode, fullgraph=True)
            algo = APGActorCritic(
                APGActorCriticCfg(
                    device="cuda:0", critic_epochs=1, critic_minibatches=1
                ),
                policy,
            )
            trainer = DifferentiableTrainer(
                DifferentiableTrainerCfg(
                    rollout_mode="checkpointed_bptt",
                    segment_length=4,
                    rollout_seed=5,
                    deterministic_actions=True,
                ),
                env,
                policy,
                algo,
            )
            return trainer, wm, policy, unused

        eager_trainer, eager_wm, eager_policy, _ = build_trainer(None)
        with frozen_world_model(eager_wm):
            eager_metrics = eager_trainer.update_once()
        eager_params = [p.detach().clone() for p in eager_policy.parameters()]

        trainer, wm, policy, unused = build_trainer("reduce-overhead")
        initial_weight = policy.actor.decoder[-1].weight.detach().clone()
        graph_counts: list[int] = []
        for idx in range(5):
            torch.compiler.cudagraph_mark_step_begin()
            with frozen_world_model(wm):
                metrics = trainer.update_once()
            assert metrics["skipped_update"] == 0.0
            assert unused.grad is None
            if idx == 0:
                for key in ("loss", "grad_norm"):
                    assert metrics[key] == pytest.approx(
                        eager_metrics[key], rel=1e-3, abs=1e-4
                    )
                for p_ref, p_comp in zip(
                    eager_params, policy.parameters(), strict=True
                ):
                    torch.testing.assert_close(p_comp, p_ref, rtol=1e-3, atol=1e-4)
            mgr = cudagraph_trees.get_container(0).tree_manager
            assert mgr is not None
            graph_counts.append(int(str(mgr.graph_counter).split("(")[1].rstrip(")")))

        # Graph count must stabilize after warmup rather than growing every iteration.
        assert graph_counts[-1] == graph_counts[-2] == graph_counts[-3]
        assert not torch.equal(policy.actor.decoder[-1].weight, initial_weight)
    finally:
        cudagraph_trees.reset_cudagraph_trees()
        torch._dynamo.reset()


def test_orientation_history_uses_the_corresponding_reference_without_translation() -> (
    None
):
    env, _ = make_env()
    base = env.task
    task = MotionTrackingTask(
        base.kinematics,
        base.resting_position,
        base.action_scale,
        base.soft_limits,
        base.reference_weight,
        ["base", "tip"],
        base.cfg,
        reference_orientation_history=True,
    )
    state = env.motion.frame(torch.tensor([0, 1]))
    reference = env.motion.frame(torch.tensor([0, 1]))
    reference["rot"][0] = torch.tensor([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
    obs = task.observation(state, state["q"], state["q"], reference)
    torch.testing.assert_close(obs[0, -6:], torch.tensor([0.0, 1, 0, -1, 0, 0]))
    assert obs.shape[1] == task.noise_scale.numel() == task.observation_dim
    state["pos"].add_(100)
    state["v"].add_(23)
    torch.testing.assert_close(
        task.observation(state, state["q"], state["q"], reference), obs
    )


def test_partial_reset_keeps_initial_com_and_resamples_other_context() -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock
    import torch
    from embodichain.extensions.tasks.locomotion.managers.events import (
        randomize_motion_context,
    )

    generator = torch.Generator().manual_seed(12)
    env = SimpleNamespace(
        num_envs=3,
        profile=SimpleNamespace(root="pelvis", torso="torso_link"),
        _root_com=torch.zeros(3, 3),
        _context_initialized=False,
        curriculum=None,
        robot=Mock(),
        sim=Mock(),
        device="cpu",
        get_generator=lambda name: generator,
        motion_cfg=SimpleNamespace(
            randomize_com_once=True, randomize_friction_once=False
        ),
        episode_context=SimpleNamespace(_ids=lambda x: x),
        _default_torso_com=torch.zeros(3, 1, 7),
        _com_offset=torch.zeros(3, 3),
        _friction=torch.zeros(3, 1),
        task=SimpleNamespace(dof=29),
        position_action=SimpleNamespace(position_bias=torch.zeros(3, 29)),
    )
    randomize_motion_context(env, torch.tensor([2]))
    initial = env._com_offset.clone()
    assert not torch.equal(initial[0], initial[1])
    torch.testing.assert_close(
        env.robot.set_com_pose.call_args.args[0][:, 0, :3], initial
    )
    randomize_motion_context(env, torch.arange(3))
    biases = env.position_action.position_bias.clone()
    friction = env._friction.clone()
    randomize_motion_context(env, torch.tensor([1]))
    assert env.robot.set_com_pose.call_count == 1
    assert torch.equal(initial, env._com_offset)
    for old, new in (
        (biases, env.position_action.position_bias),
        (friction, env._friction),
    ):
        assert torch.equal(old[[0, 2]], new[[0, 2]]) and not torch.equal(old[1], new[1])
    assert not env._root_com.any()
    env._context_initialized = False
    env.motion_cfg.randomize_friction_once = True
    env.curriculum = SimpleNamespace(exam_mask=torch.tensor([False, True, True]))
    env._friction.zero_()
    randomize_motion_context(env, torch.tensor([2]))
    initial = env._com_offset.clone()
    friction = env._friction.clone()
    assert initial.any(dim=1).all() and (friction >= 0.3).all()
    torch.testing.assert_close(
        env.robot.set_com_pose.call_args.args[0][:, 0, :3], initial
    )
    biases = env.position_action.position_bias.clone()
    env.sim.reset_mock()
    randomize_motion_context(env, torch.tensor([1]))
    assert torch.equal(initial, env._com_offset) and torch.equal(
        friction, env._friction
    )
    assert not torch.equal(biases[1], env.position_action.position_bias[1])
    env.sim.prepare.assert_not_called()
    env.motion_cfg.randomize_com_once = False
    env.profile.root = env.profile.torso
    randomize_motion_context(env, torch.tensor([0]))
    assert not torch.equal(initial[0], env._com_offset[0])
    assert torch.equal(initial[1:], env._com_offset[1:])
    from embodichain.extensions.tasks.locomotion.tracking.motion_tracking import (
        MotionTrackingEnv,
    )

    # A stationary origin rotates about Z. Its COM translates at (-2y, 2x, 0).
    x, y, _ = env.robot.set_com_pose.call_args.args[0][0, 0, :3]
    velocity = torch.zeros(3, 3)
    velocity[0, :2] = torch.stack((-2 * y, 2 * x))
    env.policy_joint_ids = torch.arange(29)
    env.robot.body_data.fetch_state.return_value = dict(
        root_pose=torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]).expand(3, -1),
        root_ang_vel=torch.tensor([[0.0, 0.0, 2.0]]).expand(3, -1),
        root_lin_vel=velocity,
        qpos=torch.zeros(3, 29),
        qvel=torch.zeros(3, 29),
    )
    torch.testing.assert_close(
        MotionTrackingEnv.read_state(env)["v"], torch.zeros(3, 3)
    )
