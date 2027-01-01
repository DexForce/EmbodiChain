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

"""Tracking objectives, action mapping and native G1 reset behavior."""

from __future__ import annotations
import math
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
import torch
from embodichain.compute.kinematics import TreeKinematics
from embodichain.data_pipeline.datasets.motion import MotionLibrary
from embodichain.lab.gym.envs.managers.cfg import ActionTermCfg
from embodichain.extensions.tasks.locomotion.managers.actions import (
    ReferenceJointPositionAction,
)
from embodichain.extensions.tasks.locomotion.tracking._task import (
    MotionTrackingCfg,
    MotionTrackingTask,
)


@pytest.mark.subprocess_sim
@pytest.mark.gpu
@pytest.mark.requires_sim
@pytest.mark.requires_tasks
@pytest.mark.parametrize("update_data_interval", [0, 1])
def test_g1_state_injection_and_selected_reset(update_data_interval: int) -> None:
    """Written starts survive native stepping and preserve other arenas/materials."""
    data_root = os.environ.get("EMBODICHAIN_DATA_ROOT")
    if not data_root or not (Path(data_root) / "LAFAN1G1/motion.npz").is_file():
        pytest.skip("Prepare LAFAN1G1 under EMBODICHAIN_DATA_ROOT to run G1 physics")
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), str(update_data_interval)],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=Path(__file__).resolve().parents[4],
        env=os.environ.copy(),
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _run_g1_state_injection_and_selected_reset(update_data_interval: int) -> None:
    """Create the NoRender world in a process with no preinitialized renderer."""
    import numpy as np
    import yaml

    from embodichain.lab.gym.utils.gym_utils import config_to_cfg
    from embodichain.extensions.tasks.locomotion.tracking.motion_tracking import (
        MotionTrackingEnv,
    )

    data_root = os.environ.get("EMBODICHAIN_DATA_ROOT")
    archive = Path(data_root or "") / "LAFAN1G1/motion.npz"
    if not data_root or not archive.is_file():
        pytest.skip("Prepare LAFAN1G1 under EMBODICHAIN_DATA_ROOT to run G1 physics")
    root = Path(__file__).resolve().parents[4]
    config_path = (
        root
        / "extensions/src/embodichain/extensions/tasks/configs/tasks/locomotion/tracking/motion_tracking/env.g1.mujoco_warp.yaml"
    )
    from embodichain.lab.gym.utils.composition import resolve_gym_components

    gym = resolve_gym_components(
        yaml.safe_load(config_path.read_text()), base_dir=config_path.parent
    ).config
    gym["num_envs"] = 2
    gym["max_episode_steps"] = 2
    gym["physics_config"]["solver_cfg"]["update_data_interval"] = update_data_interval
    options = gym["env"]["extensions"]["motion_tracking"]
    with np.load(archive) as data:
        options["clips"] = data["names"].tolist()[:2]
    options.update(
        observation_noise=False,
        random_start=False,
        fixed_clip_assignment=True,
        masked_reset=bool(update_data_interval),
    )
    cfg = config_to_cfg(gym)
    cfg.init_rollout_buffer = False
    env = MotionTrackingEnv(cfg)
    try:
        assert type(env) is MotionTrackingEnv
        env.reset(seed=10000)
        env.sim.update(step=1, render_final_step=False)
        assert env.sim.physics.cuda_graph_status == "captured"
        ids = torch.tensor([1], device=env.device)
        floor = env.sim.get_rigid_object("floor")
        floor.set_friction(torch.tensor([0.73], device=env.device), env_ids=ids)
        com = env.robot.get_com_pose(["torso_link"])[ids].clone()
        com[:, :, 0] += 0.005
        env.robot.set_com_pose(com, link_names=["torso_link"], env_ids=ids)
        env.sim.update(step=1, render_final_step=False)
        friction_before = floor.get_friction().clone()
        com_before = env.robot.get_com_pose(["torso_link"]).clone()
        before = env.read_state()
        injected = {key: value[ids].clone() for key, value in before.items()}
        injected["pos"][:, 0] += 1.5
        injected["pos"][:, 2] += 0.4
        injected["v"].zero_()
        injected["w"].zero_()
        injected["qd"].zero_()
        env.write_state(ids, injected)
        after = env.read_state()
        for name in before:
            torch.testing.assert_close(
                after[name][[0]], before[name][[0]], rtol=0, atol=0
            )
        torch.testing.assert_close(
            floor.get_friction(), friction_before, rtol=0, atol=0
        )
        torch.testing.assert_close(
            env.robot.get_com_pose(["torso_link"]), com_before, rtol=0, atol=0
        )
        assert env.sim.physics.cuda_graph_status == "captured"
        env.sim.update(step=1, render_final_step=False)
        # A stale native start returns to the old root location, 1.5 m away.
        torch.testing.assert_close(
            env.read_state()["pos"][ids], injected["pos"], rtol=0, atol=0.05
        )
        assert env.sim.physics.cuda_graph_status == "captured"
        before_reset = env.read_state()
        env.reset(options={"reset_ids": ids})
        after_reset = env.read_state()
        torch.testing.assert_close(
            after_reset["pos"][ids],
            env.motion.frame(env.motion.starts[ids])["pos"],
            rtol=0,
            atol=2e-6,
        )
        for name in before_reset:
            torch.testing.assert_close(
                after_reset[name][[0]], before_reset[name][[0]], rtol=0, atol=0
            )
        action = torch.zeros(2, env.task.dof, device=env.device)
        with torch.no_grad():
            measured = env.measured_step(env.capture_transition_start(), action)
            saved = measured.successor.clone()
            obs, _, terminated, truncated, info = env.step(action)
        # A measured step may omit the critic, but a subsequent Gym call
        # still needs both observations and all pre-reset diagnostics.
        assert set(obs.keys()) == {"policy", "critic"}
        assert "critic" in info["final_observation"]
        assert "tracking_errors" in info["transition"]
        torch.testing.assert_close(measured.successor, saved, rtol=0, atol=0)
        assert bool((terminated | truncated).all())
        torch.testing.assert_close(env.motion_frame, env.motion.starts, rtol=0, atol=0)
        torch.testing.assert_close(
            env.read_state()["pos"],
            env.motion.frame(env.motion.starts)["pos"],
            rtol=0,
            atol=2e-6,
        )
        torch.testing.assert_close(
            floor.get_friction(), friction_before, rtol=0, atol=0
        )
        torch.testing.assert_close(
            env.robot.get_com_pose(["torso_link"]), com_before, rtol=0, atol=0
        )
    finally:
        floor = None
        env.close()
        del env


def task_and_state(**kwargs):
    urdf = """<robot name="one"><link name="root"/><link name="tip"/>
    <joint name="joint" type="revolute"><parent link="root"/><child link="tip"/>
    <origin xyz="1 0 0"/><axis xyz="0 0 1"/><limit lower="-2" upper="2"/></joint></robot>"""
    kin = TreeKinematics(urdf, ["joint"], dtype=torch.float64)
    scalar = torch.zeros(1, dtype=torch.float64)
    task = MotionTrackingTask(
        kin,
        scalar,
        torch.ones_like(scalar) * 0.5,
        torch.tensor([[-1.0, 1.0]], dtype=scalar.dtype),
        torch.ones_like(scalar),
        ["root", "tip"],
        **kwargs,
    )
    state = {
        "pos": torch.tensor([[0.0, 0.0, 1.0]], dtype=scalar.dtype),
        "rot": torch.eye(3, dtype=scalar.dtype)[None],
        "q": scalar.reshape(1, 1),
        "qd": scalar.reshape(1, 1),
        "v": torch.zeros(1, 3, dtype=scalar.dtype),
        "w": torch.zeros(1, 3, dtype=scalar.dtype),
    }
    return task, state


def test_g1_robot_relative_goals_and_strided_preview() -> None:
    from embodichain.extensions.tasks.locomotion.tracking._deployment import (
        TrackingOptions,
        resolve_options,
    )

    task, state = task_and_state()
    with pytest.raises(ValueError, match="reference motion archive"):
        resolve_options({"profile": "unitree/g1"})
    _, options = resolve_options(
        {"profile": "unitree/g1", "motion_path": "walk.npz", "observation_noise": False}
    )
    assert options.motion_path == "walk.npz"
    task.reference_displacement = options.reference_displacement
    shifted = dict(state, pos=state["pos"] + 1)
    preview = {key: value[:, None] for key, value in state.items()}
    actor, critic = task.goals(shifted, state, preview)
    torch.testing.assert_close(actor[:, :3], torch.zeros_like(state["pos"]))
    torch.testing.assert_close(critic[:, :3], -torch.ones_like(state["pos"]))
    torch.testing.assert_close(actor[:, 3:], critic[:, 3:])
    task.reference_displacement = TrackingOptions(
        reference_displacement=False
    ).reference_displacement
    explicit, _ = task.goals(shifted, state, preview)
    torch.testing.assert_close(explicit, critic)

    offsets = list(range(0, 50, 5))
    _, cfg = resolve_options(
        dict(
            profile="unitree/g1",
            motion_path="walk.npz",
            task=dict(future_offsets=offsets, align_body_velocity_heading=True),
        )
    )
    assert cfg.task.future_offsets == tuple(offsets)
    assert cfg.task.align_body_velocity_heading
    for invalid in ((-1, 1), (0, 0), (0, 2, 1), (0, 1.5)):
        with pytest.raises(ValueError, match="offsets"):
            MotionTrackingCfg(future_offsets=invalid)


def test_heading_alignment_rotates_only_reference_body_velocities() -> None:
    task, ref = task_and_state()
    ref["v"][0, 0] = 1
    ref["w"][0, 0] = 2
    yaw = ref["rot"].new_tensor([[[0, -1, 0], [1, 0, 0], [0, 0, 1]]])
    state = dict(ref, rot=yaw, v=ref["v"].roll(1, -1), w=ref["w"].roll(1, -1))
    raw = task.tracking_errors(state, ref)
    assert raw["body_lin"].item() > 0 and raw["body_ang"].item() > 0
    task.cfg.align_body_velocity_heading = True
    aligned = task.tracking_errors(state, ref)
    for key in ("body_lin", "body_ang"):
        torch.testing.assert_close(aligned[key], torch.zeros_like(raw[key]))
    for key in ("body_pos", "body_ori", "root_pos", "root_ori"):
        torch.testing.assert_close(aligned[key], raw[key])


def test_reference_reward_and_gradient_point_toward_target():
    task, ref = task_and_state()
    action = torch.zeros(1, 1, dtype=torch.float64)
    reward, _ = task.reward(ref, ref, action, action)
    torch.testing.assert_close(reward, torch.tensor([0.1], dtype=reward.dtype))
    state = {k: v.clone() for k, v in ref.items()}
    state["pos"][:, 2] += 0.1
    state["pos"].requires_grad_()
    state["q"] += 0.2
    state["q"].requires_grad_()
    reward, _ = task.reward(state, ref, action, action)
    gradient = torch.autograd.grad(reward.sum(), (state["pos"], state["q"]))
    assert gradient[0][0, 2] < 0 and gradient[1][0, 0] < 0
    assert all(torch.isfinite(g).all() for g in gradient)
    state["pos"] = state["pos"].detach()
    state["pos"][:, 2] = 1.4
    hard, continuation = task.termination(state, ref)
    assert hard.item() and continuation.item() < 0.001


def test_reference_residual_bias_and_robot_relative_goal():
    task, ref = task_and_state()
    action = torch.tensor([[0.4]], dtype=torch.float64)
    normalized, target = task.control(
        action,
        torch.tensor([[0.3]], dtype=torch.float64),
        torch.tensor([[0.05]], dtype=torch.float64),
    )
    torch.testing.assert_close(normalized, torch.ones_like(action))
    torch.testing.assert_close(target, torch.full_like(action, 0.45))
    future = {
        k: v.unsqueeze(1).expand(-1, 10, *v.shape[1:]).clone() for k, v in ref.items()
    }
    future["pos"][..., 0] += 2.0
    goal = task.goal(ref, future).unflatten(-1, (10, -1))
    torch.testing.assert_close(
        goal[..., :3],
        torch.tensor([[[2.0, 0.0, 0.0]]], dtype=action.dtype).expand(1, 10, 3),
    )


def test_velocity_prior_and_privileged_goal_do_not_leak_root_xy() -> None:
    task, ref = task_and_state(
        cfg=MotionTrackingCfg(
            velocity_feedforward=0.25, setpoint_history=True, critic_root_error=True
        ),
        kd_over_kp=torch.tensor([0.08], dtype=torch.float64),
    )
    ref["q"] = torch.full_like(ref["q"], 0.3)
    ref["qd"] = torch.full_like(ref["q"], 5.0)
    action = torch.full_like(ref["q"], 0.4)
    normalized, target = task.control(
        action, ref["q"], torch.full_like(action, 0.05), ref["qd"]
    )
    # q + 0.25 * (Kd/Kp) * qd + scale * residual - bias
    torch.testing.assert_close(target, torch.full_like(action, 0.55))
    torch.testing.assert_close(normalized, torch.full_like(action, 1.2))
    torch.testing.assert_close(task.history_action(action, ref), normalized)
    future = {k: v[:, None].expand(-1, 10, *v.shape[1:]) for k, v in ref.items()}
    offset = ref["pos"].new_tensor([[1.0, -2.0, 0.0]])
    actor, critic = task.goals({**ref, "pos": ref["pos"] + offset}, ref, future)
    torch.testing.assert_close(actor, task.goals(ref, ref, future)[0])
    assert actor.shape[-1] == task.goal_dim and critic.shape[-1] == task.critic_goal_dim
    torch.testing.assert_close(critic[:, -3:], -offset)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_initial_separation_preserves_clear_rows_and_unrelated_joints(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    from embodichain.extensions.tasks.locomotion.tracking._start_state import (
        LegSeparator,
    )

    parts = ['<robot name="slider"><link name="body"/>']
    for name in ("alpha", "beta", "unrelated"):
        parts.append(
            f'<link name="{name}"/><joint name="{name}" type="prismatic"><parent link="body"/><child link="{name}"/><axis xyz="1 0 0"/><limit lower="-1" upper="1"/></joint>'
        )
    # A tracked branch extends below both capsule endpoints.
    parts.append(
        '<link name="tip"/><joint name="fixed" type="fixed"><parent link="unrelated"/>'
        '<child link="tip"/><origin xyz="0 1 0"/></joint>'
    )
    kin = TreeKinematics(
        "".join(parts) + "</robot>", ["unrelated", "beta", "alpha"], device=device
    )
    profile = SimpleNamespace(
        tracked_links=("tip", "beta", "alpha"),
        clearance={
            "left_leg": [("alpha", "alpha", 0.05)],
            "right_leg": [("beta", "beta", 0.05)],
        },
    )
    separator = LegSeparator(kin, profile, 0.01)
    q = torch.tensor(
        [[0.23, -0.04, 0.04], [0.18, -0.08, 0.08], [0.34, 0.0, 0.0]], device=device
    )
    original = q.clone()
    full = kin.positions(
        torch.zeros_like(q),
        torch.eye(3, device=device).expand(len(q), 3, 3),
        q,
        link_indices=kin.link_indices(profile.tracked_links),
    )
    torch.testing.assert_close(
        separator._distance(q), separator.clearance.leg_gap(full), atol=0, rtol=0
    )
    with torch.inference_mode():
        result = separator.project(q)
    assert torch.equal(q, original) and torch.equal(result[1], q[1])
    assert torch.equal(result[:, 0], q[:, 0])
    assert ((result[:, 1] - result[:, 2]).abs() >= 0.11).all()
    torch.testing.assert_close(
        result[0, 1:], q.new_tensor([-0.056, 0.056]), atol=1e-5, rtol=0.0
    )
    if device == "cuda":
        replay = LegSeparator(kin, profile, 0.01)
        replay.capture()
        # Alternate sparse resets and eager overflow, including an all-clear
        # batch. A later replay must not overwrite earlier returned values.
        batches = (
            q,
            q[1:2],
            q[-1:],
            *(q[:1].repeat(n, 1) for n in (3, 4, 7, 8, 9, 64, 65)),
            q.flip(0),
        )
        with torch.inference_mode():
            expected = [separator.project(batch) for batch in batches]
            actual = [replay.project(batch) for batch in batches]
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_sparse_reset_padding_keeps_other_worlds_and_random_stream(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    from copy import copy
    from embodichain.extensions.tasks.locomotion.tracking.motion_tracking import (
        MotionTrackingEnv,
    )

    class Env(SimpleNamespace):
        _actor_cache = None
        _capture_reset_graph = MotionTrackingEnv._capture_reset_graph
        _padded_reset_rows = MotionTrackingEnv._padded_reset_rows
        policy_observation = MotionTrackingEnv.policy_observation
        _reset_rows = MotionTrackingEnv._reset_rows
        _reset_views = MotionTrackingEnv._reset_views
        _refresh = MotionTrackingEnv._refresh

    fixture = Path(__file__).parents[3] / "fixtures/kinematics/seven_dof.urdf"
    names = [f"j{i}" for i in range(7)]
    kin = TreeKinematics(fixture.read_text(), names, device=device)
    task = MotionTrackingTask(
        kin,
        torch.zeros(7, device=device),
        torch.ones(7, device=device),
        kin.position_limits,
        torch.ones(7, device=device),
        ["link6", "base"],
        MotionTrackingCfg(actor_body_errors=True),
        reference_orientation_history=True,
    )
    pos = torch.zeros(12, 14)
    pos[:, 6] = 1
    pos[:, 7:] = torch.arange(12)[:, None] / 12
    motion = MotionLibrary(
        pos,
        torch.zeros(12, 13),
        [6, 6],
        ["a", "b"],
        names,
        50,
        device=device,
        compact=True,
    )
    ids = torch.arange(6, device=device)
    measured = motion.frame(ids)

    @torch.no_grad()
    def refresh(padded):
        gen = torch.Generator(device=device).manual_seed(43)
        env = Env(
            motion_cfg=SimpleNamespace(observation_noise=True),
            task=task,
            motion=motion,
            motion_frame=ids.clone(),
            position_action=SimpleNamespace(
                history_actions=measured["q"], position_bias=-measured["q"]
            ),
            _history=torch.zeros(6, 2, task.observation_dim, device=device),
            _goal=torch.zeros(6, task.goal_dim, device=device),
            _critic_goal=torch.zeros(6, task.critic_goal_dim, device=device),
            _features=torch.zeros(6, task.feature_dim, device=device),
            _task_features=task.critic_features,
            _reset_slots=ids[:4],
            _reset_graph=None,
            curriculum=None,
            get_generator=lambda _: gen,
            device=motion.device,
        )
        if padded and device == "cuda":
            env._capture_reset_graph(ids[:4], measured)
        elif padded:
            env._reset_task = task
            env._reset_heading = task.cfg.reference_heading_preview
            env._reset_graph = env._reset_views
        policies = []
        for rows in (ids, ids[[5, 2]], ids[:1], ids[[1, 3, 4]], ids[[3, 0]]):
            env.motion_frame.add_(1)
            env._refresh(rows, state=measured, reset_history=True)
            # A restored history can differ from the initial reset view.
            env._history[rows, -1, 0] += 0.25
            policies.append(env.policy_observation())
        # A different task can have the same tensor widths. Refill the
        # actor cache, then patch a row that must use the new rest pose.
        env.task = copy(task)
        env.task.resting_position = task.resting_position + 0.25
        env.policy_observation()
        env._refresh(ids[:1], state=measured, reset_history=True)
        policies.append(env.policy_observation())
        if padded and device == "cuda":
            assert env._reset_graph.is_captured
        return (
            policies,
            env._history,
            env._goal,
            env._critic_goal,
            env._features,
            gen.get_state(),
        )

    torch.testing.assert_close(refresh(True), refresh(False), atol=0, rtol=0)


def test_tracking_diagnostics_distinguish_alignment_and_failure_conditions():
    task, ref = task_and_state()
    state = {k: v.clone() for k, v in ref.items()}
    state["pos"] += torch.tensor([[2.0, 0.0, 0.3]], dtype=state["pos"].dtype)
    state["q"] += math.pi / 2
    errors = task.tracking_errors(state, ref)
    # Horizontal translation is removed only from the body-relative pose error.
    torch.testing.assert_close(
        errors["body_pos"], torch.tensor([0.09], dtype=torch.float64)
    )
    torch.testing.assert_close(
        errors["root_pos"], torch.tensor([4.09], dtype=torch.float64)
    )
    torch.testing.assert_close(
        errors["body_ori"], torch.tensor([math.pi**2 / 8], dtype=torch.float64)
    )
    reasons = task.failure_reasons(state, ref)
    assert reasons["height"].item() and not reasons["tilt"].item()
    state["pos"] = ref["pos"].clone()
    state["rot"] = torch.tensor(
        [[[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]], dtype=torch.float64
    )
    reasons = task.failure_reasons(state, ref)
    assert not reasons["height"].item() and reasons["tilt"].item()
    failed, _ = task.termination(state, ref)
    assert torch.equal(failed, reasons["height"] | reasons["tilt"])

    # Equal headings with different root tilts must not introduce a yaw offset.
    from embodichain.extensions.models.dynamics.rwm.robot_state import rotation_exp

    task, ref = task_and_state()
    state = {k: v.clone() for k, v in ref.items()}
    state["rot"] = rotation_exp(
        torch.tensor([[math.pi / 4, 0.0, 0.0]], dtype=torch.float64)
    )
    ref["rot"] = rotation_exp(
        torch.tensor([[0.0, math.pi / 4, 0.0]], dtype=torch.float64)
    )
    state["pos"].requires_grad_()
    error = task.tracking_errors(state, ref)["body_pos"]
    torch.testing.assert_close(
        error, torch.tensor([1 - math.cos(math.pi / 4)], dtype=torch.float64)
    )
    gradient = torch.autograd.grad(error.sum(), state["pos"])[0]
    torch.testing.assert_close(
        gradient, torch.tensor([[0.0, 0.0, math.sin(math.pi / 4)]], dtype=torch.float64)
    )


@pytest.mark.parametrize("compiled", [False, True])
def test_rotation_error_has_correct_values_and_gradients_near_zero_and_pi(
    compiled: bool,
) -> None:
    """Check rotation values and gradients with a default device active."""
    from embodichain.extensions.models.dynamics.rwm.robot_state import rotation_exp

    task, original = task_and_state()
    angles = torch.tensor(
        [0.0, 1e-9, -1e-6, 0.3, math.pi - 1e-4, -math.pi + 1e-4],
        dtype=torch.float64,
        requires_grad=True,
    )
    reference = {
        name: value.expand(len(angles), *value.shape[1:])
        for name, value in original.items()
    }
    axis = torch.tensor([1.0, -2.0, 3.0], dtype=torch.float64)
    axis = axis / axis.norm()
    rotation = rotation_exp(angles[:, None] * axis)

    def error(rotation):
        state = {**reference, "rot": rotation}
        return task.tracking_errors(state, reference)["root_ori"]

    fn = (
        torch.compile(error, backend="aot_eager", fullgraph=True) if compiled else error
    )
    with torch.device(rotation.device):
        values = fn(rotation)
    torch.testing.assert_close(values, angles.square(), atol=1e-12, rtol=1e-10)
    (gradient,) = torch.autograd.grad(values.sum(), (angles,))
    torch.testing.assert_close(gradient, 2 * angles.detach(), atol=1e-10, rtol=1e-10)
    half_turn = (
        2 * axis[:, None] * axis[None, :] - torch.eye(3, dtype=axis.dtype)
    ).expand(len(angles), -1, -1)
    with torch.device(rotation.device):
        half_turn_values = fn(half_turn)
    torch.testing.assert_close(
        half_turn_values, torch.full_like(angles, math.pi**2), atol=1e-12, rtol=1e-12
    )


@pytest.mark.parametrize("future_offsets", [(1, 2), (5, 10), tuple(range(0, 50, 5))])
def test_control_uses_next_frame_independent_of_goal_offsets(future_offsets):
    task, _ = task_and_state()
    task.future_offsets = torch.tensor(future_offsets)
    qpos = torch.zeros(8, 8)
    qpos[:, 6] = 1
    qpos[:, 7] = torch.arange(8)
    motion = MotionLibrary(qpos, torch.zeros(8, 7), [8], ["move"], ["joint"], 50)
    env = SimpleNamespace(
        task=task,
        motion=motion,
        motion_frame=torch.tensor([0, 7]),
        motion_cfg=SimpleNamespace(
            curriculum=SimpleNamespace(physical_setpoint_clip=0.0)
        ),
        num_envs=2,
        device=torch.device("cpu"),
        robot=SimpleNamespace(
            joint_names=["joint"], cfg=SimpleNamespace(init_qpos=[0.0]), set_qpos=Mock()
        ),
    )
    action = ReferenceJointPositionAction(
        ActionTermCfg(params={"joint_names": ["joint"]}), env
    )
    action.process_actions(torch.zeros(2, 1))
    torch.testing.assert_close(action.processed_actions, torch.tensor([[1.0], [7.0]]))
    torch.testing.assert_close(action.setpoint_actions, torch.tensor([[2.0], [14.0]]))
    action.apply_actions()
    call = env.robot.set_qpos.call_args
    torch.testing.assert_close(call.args[0], torch.tensor([[1.0], [7.0]]))
    assert call.kwargs["joint_ids"] == [0]
    assert call.kwargs["clamp_target_qpos"] is False

    # Clamp the complete normalized command after adding the reference, then
    # apply the encoder correction. The policy residual is still observable.
    env.motion_cfg.curriculum.physical_setpoint_clip = 20.0
    action.position_bias.fill_(0.125)
    residual = torch.tensor([[-25.0], [9.0]])
    action.process_actions(residual)
    torch.testing.assert_close(action.raw_actions, residual)
    torch.testing.assert_close(action.setpoint_actions, torch.tensor([[-20.0], [20.0]]))
    torch.testing.assert_close(
        action.processed_actions, torch.tensor([[-10.125], [9.875]])
    )


if __name__ == "__main__":
    _run_g1_state_injection_and_selected_reset(int(sys.argv[1]))
