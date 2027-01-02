# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0
# ----------------------------------------------------------------------------
"""Test evaluation outcomes, terrain aggregation and gradient probes without a simulator."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.benchmark.rl.diff_locomotion.algorithms.networks import (
    build_loco_actor_critic,
)
from scripts.benchmark.rl.diff_locomotion.envs.isaac import (
    prepare_evaluation,
    stratify_rough_terrain,
)
from scripts.benchmark.rl.diff_locomotion.envs.robots import get_task_spec
from scripts.benchmark.rl.diff_locomotion.evaluation.gradient_checks import (
    contact_evidence,
    observed_regime,
    validate_resume,
)
from scripts.benchmark.rl.diff_locomotion.evaluation.metrics import (
    evaluate_velocity_policy,
)
from scripts.benchmark.rl.diff_locomotion.evaluation.return_metrics import (
    compare_directions,
)
from scripts.benchmark.rl.diff_locomotion.evaluation.return_probe import probe_window
from scripts.benchmark.rl.diff_locomotion.evaluation.trajectory import (
    Trajectory,
    tracking_outcomes,
)
from scripts.benchmark.rl.diff_locomotion.evaluation.transfer import (
    drift_metrics,
    joint_order,
)


class _Episode:
    """One failure and seven completed scenes with boundary error values."""

    def __init__(self) -> None:
        self.spec = replace(get_task_spec("go2_rough_implicit"), max_episode_steps=2)
        self.max_episode_steps = self.spec.max_episode_steps
        self.step_dt = 0.02
        self.device = torch.device("cpu")
        self.num_envs = 8
        self.enable_push = self.enable_obs_noise = True
        self.record_tracking = True
        self._terrain_level = torch.arange(8) % 5

    def reset(self, *, seed: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        self.index = 0
        return torch.ones(8, 3), {}

    def step(
        self, action: torch.Tensor
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]
    ]:
        self.index += 1
        xy = torch.tensor([0.0, 0.5, 0.0, 0.5, 0.25, 0.0, 0.25, 0.0])
        yaw = torch.tensor([0.0, 0.0, 0.41, 0.41, 0.0, 0.25, 0.25, 0.0])
        z = torch.zeros(8)
        terminal = (torch.arange(8) == 0) & (self.index == 1)
        timeout = torch.full((8,), self.index == 2)
        info = dict(
            error_vel_xy=xy,
            error_vel_yaw=yaw,
            mech_power=z,
            foot_slip_speed=z,
            step_dist=z,
            command_and_response=torch.stack((xy, z, yaw, z, z, z), 1),
            timer_reset=z.bool(),
        )
        return torch.zeros(8, 3), z, terminal, timeout, info


def test_round_trip_of_eight_outcomes(tmp_path: Path) -> None:
    """A timeout can pass, a fall cannot pass, and exact thresholds fail."""
    env = _Episode()
    policy = build_loco_actor_critic(3, 2, env.device, hidden=(8,))
    trace = Trajectory()
    scores = evaluate_velocity_policy(env, policy, num_scenes=8, trace=trace)
    assert scores["eval_success"] == 0.5 and scores["eval_strict_success"] == 0.125
    assert scores["eval_survival_rate"] == 0.875
    assert scores["eval_mean_terrain_level"] == 1.625
    assert env.enable_push and env.enable_obs_noise and policy.training
    archive = tmp_path / "trajectory.npz"
    outcomes = trace.save(archive, env.spec, scores)
    assert len(outcomes) == 8 and set(outcomes.values()) == {1}
    with np.load(archive, allow_pickle=False) as data:
        frames = data["trace"]
        assert frames.shape == (11, 8, 2)
        assert tracking_outcomes(frames, env.spec) == outcomes
        assert data["initial"].shape == (8, 3) and data["action"].shape == (8, 2)
    frames[7, 0, 1] = 1
    with pytest.raises(ValueError, match="active-scene"):
        tracking_outcomes(frames, env.spec)
    with pytest.raises(FileExistsError):
        trace.save(archive, env.spec, scores)
    with pytest.raises(ValueError, match="batch"):
        evaluate_velocity_policy(env, policy, num_scenes=16, trace=Trajectory())


def test_first_episode_per_scene_with_a_partial_batch() -> None:
    """A fast-failing row cannot replace a slower row or change the last batch."""

    class RepeatedFalls(_Episode):
        def reset(self, *, seed: int) -> tuple:
            seeds.append(seed)
            return super().reset(seed=seed)

        def step(self, action: torch.Tensor) -> tuple:
            assert not self.enable_obs_noise and not self.enable_push
            obs, _, _, _, info = super().step(action)
            reward = torch.arange(1, 9, dtype=torch.float32)
            failure = torch.arange(8) == 1
            if self.index > 1:
                reward[1] = torch.inf
                info["error_vel_xy"][1] = torch.nan
            return obs, reward, failure, torch.zeros_like(failure), info

    env = RepeatedFalls()
    seeds = []
    policy = build_loco_actor_critic(3, 2, env.device, hidden=(8,))
    scores = evaluate_velocity_policy(
        env, policy, num_scenes=10, eval_seed=7, horizon=3
    )
    assert seeds == [7, 1016]
    # First batch returns 3, 2, 9, 12, 15, 18, 21, 24. Keep 3 and 2 next.
    assert scores["eval_return"] == pytest.approx(10.9)
    assert scores["eval_isaac_raw_return"] == scores["eval_return"]
    assert scores["eval_survival_rate"] == pytest.approx(0.8)
    assert scores["eval_survival_time_s"] == pytest.approx(0.052)
    assert scores["eval_error_vel_xy"] == pytest.approx(0.2)
    assert env.enable_push and env.enable_obs_noise and policy.training


def test_early_end_preserves_the_recording_block() -> None:
    """Archived traces include masked rows up to the next 25-step boundary."""

    class EarlyEnd(_Episode):
        def step(self, action: torch.Tensor) -> tuple:
            obs, _, _, timeout, info = super().step(action)
            return obs, torch.ones(8), torch.ones(8, dtype=torch.bool), timeout, info

    env = EarlyEnd()
    policy = build_loco_actor_critic(3, 2, env.device, hidden=(8,))
    trace = Trajectory()
    scores = evaluate_velocity_policy(
        env, policy, num_scenes=8, horizon=30, trace=trace
    )
    assert len(trace.frames) == 25 and torch.stack(trace.frames)[:, :, 7].sum() == 8
    assert scores["eval_return"] == 1 and scores["eval_survival_rate"] == 0


def test_native_and_dexsim_apply_the_same_task_thresholds() -> None:
    """Compare both evaluators at exact thresholds with one early fall."""
    from scripts.benchmark.rl.diff_locomotion.evaluation.isaac_metrics import (
        evaluate_isaac_policy,
    )

    env = _Episode()
    env.spec = replace(
        get_task_spec("go2_flat_implicit"),
        max_episode_steps=2,
        vel_xy_success_th=0.25,
        vel_yaw_success_th=0.41,
        strict_yaw_success_th=0.3,
    )
    actor = build_loco_actor_critic(3, 2, env.device, hidden=(8,))
    reference = evaluate_velocity_policy(env, actor, num_scenes=8)
    assert reference["eval_success"] == reference["eval_strict_success"] == 2 / 8

    # Native evaluation reads body state after the step and commands before it.
    data = SimpleNamespace(
        body_lin_vel_w=torch.zeros(8, 1, 3),
        root_lin_vel_w=torch.zeros(8, 3),
        joint_vel=torch.zeros(8, 2),
    )
    robot = SimpleNamespace(data=data, find_bodies=lambda name: ([0], ["foot"]))
    state = SimpleNamespace(terminated=torch.zeros(8, dtype=torch.bool))
    scene = type("Scene", (dict,), {"sensors": {}})(robot=robot)
    raw = SimpleNamespace(
        num_envs=8,
        device=env.device,
        step_dt=env.step_dt,
        scene=scene,
        termination_manager=state,
        command_manager=SimpleNamespace(get_command=lambda key: torch.zeros(8, 3)),
        reset=env.reset,
    )

    def step(action: torch.Tensor) -> tuple:
        obs, reward, fall, timeout, info = env.step(action)
        data.root_lin_vel_b = torch.zeros(8, 3)
        data.root_ang_vel_b = torch.zeros(8, 3)
        data.root_lin_vel_b[:, 0] = info["error_vel_xy"]
        data.root_ang_vel_b[:, 2] = info["error_vel_yaw"]
        state.terminated = fall
        return obs, reward, fall | timeout, {}

    vector = SimpleNamespace(
        unwrapped=raw, step=step, get_observations=lambda: torch.ones(8, 3)
    )
    with torch.random.fork_rng(devices=[]):
        native = evaluate_isaac_policy(
            vector,
            lambda x: x,
            num_scenes=8,
            horizon=2,
            eval_seed=9999,
            foot_regex="foot",
            spec=env.spec,
        )
    assert native.keys() == reference.keys() - {"eval_contact_slip_mps"}
    assert native == {k: reference[k] for k in native}


def test_transfer_requires_unique_correspondence() -> None:
    """Accept a suffix-only rename and reject ambiguous permutations."""
    cpu = torch.device("cpu")
    order = joint_order(["a", "b", "c"], ["b_joint", "c_joint", "a_joint"], cpu)
    assert order is not None
    forward, back = order
    assert forward.tolist() == [2, 0, 1] and back.tolist() == [1, 2, 0]
    for target in (["a", "a_joint", "c"], ["a", "b"], ["a", "b", "d"]):
        assert joint_order(["a", "b", "c"], target, cpu) is None
    assert joint_order(["a", "a"], ["a", "a"], cpu) is None


def test_missing_drift_cannot_inherit_a_previous_sample() -> None:
    """Separate a missing frame, no joint survivors and valid zero error."""
    dx = torch.tensor([[1.0, 1.0, 1.0], [float("nan"), 0.0, 0.0]])
    dq = torch.zeros(2, 5)
    alive = torch.tensor([True, False])
    items = [(alive, dx, dq)] * 24 + [(torch.zeros_like(alive), dx, dq)]
    scores = drift_metrics(items, 0.02)
    assert scores["active_0.2s"] == 1
    assert (
        scores["root_pos_rmse_0.2s_m"] == 1.0
        and scores["joint_pos_rmse_0.2s_rad"] == 0.0
    )
    assert scores["active_0.5s"] == 0 and scores["root_pos_rmse_0.5s_m"] is None
    assert scores["active_1.0s"] is None and scores["joint_pos_rmse_1.0s_rad"] is None
    with pytest.raises(ValueError, match="Nonfinite"):
        drift_metrics([(~alive, dx, dq)] * 10, 0.02)


def test_isaac_eval_matches_transfer_settings() -> None:
    """Test common evaluation flags and the level/type rotation on a small grid."""
    cfg = SimpleNamespace(
        events=SimpleNamespace(push_robot=1, physics_material=2),
        curriculum=SimpleNamespace(terrain_levels=1),
        observations=SimpleNamespace(policy=SimpleNamespace(enable_corruption=True)),
    )
    prepare_evaluation(cfg, 20.0)
    assert cfg.episode_length_s > 20.0 and not cfg.observations.policy.enable_corruption
    assert cfg.curriculum.terrain_levels is None
    assert cfg.events.push_robot is cfg.events.physics_material is None
    cells = torch.arange(18).reshape(2, 3, 3)
    terrain = SimpleNamespace(
        terrain_levels=torch.zeros(7, dtype=torch.long),
        terrain_types=torch.zeros(7, dtype=torch.long),
        env_origins=torch.zeros(7, 3, dtype=torch.long),
        terrain_origins=cells,
    )
    env = SimpleNamespace(
        device="cpu", scene=SimpleNamespace(terrain=terrain), num_envs=7
    )
    state = stratify_rough_terrain(env, 7)
    assert state is not None and state[1:] == (2, 3)
    assert terrain.terrain_levels.tolist() == [0, 1, 0, 1, 0, 1, 0]
    assert terrain.terrain_types.tolist() == [0, 0, 1, 1, 2, 2, 0]
    assert torch.equal(terrain.env_origins[3], cells[1, 1])


def test_contact_regimes_follow_recorded_substeps() -> None:
    """A candidate touchdown can begin in contact after the pose perturbation."""
    assert observed_regime([0, 0, 0]) == "no_contact"
    assert observed_regime([0, 0, 2]) == "contact_switching"
    assert observed_regime([2, 2, 0]) == "other"
    assert observed_regime([0, 1, 0]) == "other"
    evidence = contact_evidence(
        "contact_switching",
        [2, 1, 7],
        1.0,
        [0.5],
        [0.4],
        [([2, 1, 7], [2, 1, 7], 1.04, 0.96)],
    )
    assert not evidence["regime_matches"]
    assert evidence["observed_regime"] == "persistent_contact"
    assert evidence["coordinates"][0]["same_counts"]


def test_paired_counts_can_differ_from_nominal() -> None:
    """Matching plus and minus histories alone do not identify a stable coordinate."""
    evidence = contact_evidence(
        "no_contact",
        [0, 0],
        1.0,
        [1.0, 2.0, float("inf")],
        [0.9, 2.0, 3.0],
        [
            ([0, 1], [0, 1], 1.09, 0.91),
            ([0, 0], [0, 0], 1.2, 0.8),
            ([0, 0], [1, 0], 1.3, 0.7),
        ],
    )
    assert evidence["contact_consistent_frac"] == 0.6667
    assert evidence["nominal_consistent_frac"] == 0.3333
    rows = evidence["coordinates"]
    assert [c["same_counts"] for c in rows] == [False, True, False]
    assert rows[0]["central"] == 0.9 and rows[2]["analytic"] is None
    with pytest.raises(ValueError, match="length"):
        contact_evidence("no_contact", [0], 0.0, [1.0], [1.0], [([], [0], 1.0, -1.0)])


def test_gradient_resume_rejects_different_settings_and_incomplete_samples() -> None:
    """An epsilon sweep must not silently reuse a previous finite difference."""
    groups = {
        regime: {"samples": [{"coordinates": [{"central": 1.0}], "ncon_trace": [0, 0]}]}
        for regime in ("no_contact", "persistent_contact", "contact_switching")
    }
    stored = {
        "robot": {
            "task": "robot",
            "eps": 0.0005,
            "substeps_per_step": 2,
            "num_samples": 1,
            "horizon": 1,
            "audit": {"action_dim": 1, "control_substeps": 2},
            "precisions": {"fp32_refined": groups},
        }
    }
    opts = dict(
        horizon=1,
        substeps=None,
        num_samples=1,
        eps=0.0005,
        precisions=["fp32_refined"],
        check_dr=False,
    )
    validate_resume(stored, **opts)
    for change in (
        dict(eps=0.0001),
        dict(substeps=3),
        dict(precisions=["fp64"]),
        dict(num_samples=2),
        dict(horizon=3),
        dict(check_dr=True),
    ):
        with pytest.raises(ValueError, match="--out"):
            validate_resume(stored, **(opts | change))
    groups["persistent_contact"]["samples"].clear()
    with pytest.raises(ValueError, match="incomplete samples"):
        validate_resume(stored, **opts)


class _Feedback:
    """Linear feedback with a different validity and termination mask per scene."""

    num_envs = 3
    action_dim = 2
    device = torch.device("cpu")

    def restore_checkpoint_state(self, tensors, meta):
        (self.state,) = tensors
        self.steps = 0
        return self.state

    def step(self, action):
        self.steps += 1
        self.state = self.state + action
        reward = self.state[:, 0] - self.state[:, 1]
        self._last_con_out = torch.ones(self.num_envs, 1, 17)
        info = {"adjoint_valid": torch.tensor([True, self.steps > 1, True])}
        term = torch.tensor([False, False, self.steps == 1])
        return self.state, reward, term, torch.zeros_like(term), info


def test_frozen_policy_return_probe() -> None:
    """A later feedback action contributes to the derivative of the first action."""
    env = _Feedback()
    actor = SimpleNamespace(actor=lambda x: x * 0.25, critic=lambda x: x[:, :1] * -2)
    state = ((torch.ones(env.num_envs, 2),), {})
    rng = torch.random.get_rng_state()
    with torch.no_grad():
        data = probe_window(
            env,
            state,
            actor,
            lambda x: 2 * x,
            horizon=2,
            seed=7,
            gamma=0.5,
            epsilons=(0.01,),
        )
    assert torch.equal(rng, torch.random.get_rng_state())
    assert torch.all(state[0][0] == 1)
    expected = torch.tensor([[1.75, -1.75], [0.25, -1.75]])
    assert torch.allclose(data["gradient"], expected[:, None, :])
    assert torch.all(data["contacts"] == 1)
    assert torch.all(data["valid"] == torch.tensor([True, False, True]))
    assert torch.all(data["completed"] == torch.tensor([True, True, False]))
    assert torch.allclose(data["directions"].square().mean(-1), torch.ones(3, 3))
    y = data["objective"]
    assert torch.equal(y[0], y[1])
    assert torch.allclose(y[0, :, 0], torch.tensor([0.0, -2.25]))
    for i, direction in enumerate(data["directions"]):
        plus = 2 + 2 * i
        fd = (y[plus] - y[plus + 1]) / 0.02
        predicted = (direction * data["gradient"]).sum(-1)
        assert torch.allclose(fd, predicted, atol=0.00005)
    assert not y.requires_grad
    raw = {k: v.numpy() for k, v in data.items()}
    summary = compare_directions(raw)
    assert len(summary) == 6 and all(x["eligible"] == 1 for x in summary)
    assert summary[0]["above_reverse"] == summary[3]["above_base"] == 1
    raw["objective"][1, 0, 0] += 0.1
    assert all(x["eligible"] == 0 for x in compare_directions(raw))
    raw["trials"][2] = raw["trials"][3]
    with pytest.raises(ValueError, match="offset"):
        compare_directions(raw)


def test_return_probe_handles_zero_direction() -> None:
    """A constant objective on one action path must not perturb the other path."""
    env = _Feedback()
    state = ((torch.zeros(3, 2),), {})
    policy = SimpleNamespace(
        actor=lambda x: x * 0, critic=lambda x: x[:, 1:2] - x[:, :1]
    )
    out = probe_window(env, state, policy, lambda x: x, horizon=1, seed=8, gamma=1.0)
    assert torch.count_nonzero(out["directions"][1]) == 0
    assert torch.isfinite(out["objective"]).all()
    assert torch.count_nonzero(out["gradient"][0]) == 6
    stats = compare_directions({k: v.numpy() for k, v in out.items()})
    assert len(stats) == 18 and not any(x["eligible"] for x in stats)
    with pytest.raises(ValueError):
        probe_window(
            env, state, policy, lambda x: x, horizon=1, seed=8, epsilons=(0.0,)
        )


def test_forward_replay_checks_shapes_and_stops_suffixes() -> None:
    from scripts.benchmark.rl.diff_locomotion.evaluation.step_replay import (
        _check,
        _forward,
    )

    def step(state, target, *, params):
        assert params is None and not torch.is_grad_enabled()
        assert torch.isfinite(state).all() and state[:, -1].abs().max() <= 10000
        result = state.clone()
        result[:, -1] += target[:, 0]
        return result, SimpleNamespace(normal_force=target, adjoint_valid=None)

    env = SimpleNamespace(
        device="cpu",
        num_envs=7,
        nq=8,
        nv=7,
        num_joints=1,
        _diff_actuator=None,
        spec=SimpleNamespace(action_clip=10),
        functional_dynamics=SimpleNamespace(step_mujoco=step),
        _physics_params=None,
    )
    start = np.zeros((4, 15), dtype=np.float32)
    start[:, -1] = [9996, 1, 9999, 3]
    ctrl = np.array([[3], [2], [-1], [4]], dtype=np.float32)
    _check(env, start, ctrl)
    r = _forward(env, start, ctrl)
    np.testing.assert_array_equal(r["state"][:, -1], [9999, 3, 9998, 7])
    np.testing.assert_array_equal(r["length"], [2, 3, 2, 1])
    np.testing.assert_array_equal(r["peak"], [10001, 6, 10002, 7])
    assert not r["nonfinite"].any() and not r["repeat_spread"].any()
    for x, a in (
        (start[:, :-1], ctrl),
        (start, ctrl[:1]),
        (start, ctrl * 10),
        (start, ctrl * np.nan),
    ):
        with pytest.raises(ValueError):
            _check(env, x, a)
    first_bad = ctrl.copy()
    first_bad[-1] = float("nan")
    partial = _forward(env, start, first_bad)
    np.testing.assert_array_equal(partial["nonfinite"], [False, True, True, True])
    env.num_envs = 3
    with pytest.raises(ValueError, match="one environment"):
        _forward(env, start, ctrl)


def test_native_replay_restores_integrator_and_resets_per_row() -> None:
    from scripts.benchmark.rl.diff_locomotion.evaluation.step_replay import _native

    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_string(
        """<mujoco><option gravity="0 0 0" timestep="0.005"/>
        <worldbody><body><freejoint/><geom type="sphere" size="0.1"/>
        <body pos="0 0 1"><joint type="hinge"/><geom type="box" size="0.1 0.1 0.1"/>
        </body></body></worldbody></mujoco>"""
    )
    base = np.r_[model.qpos0, np.zeros(model.nv)]
    base[-1] = 2.0
    states = np.stack([base, base])
    ctrl = np.empty((2, 0))
    before = model.opt.integrator, model.opt.timestep
    options = dict(divisions=2, integrator=mujoco.mjtIntegrator.mjINT_IMPLICIT)
    repeated = _native(model, states, ctrl, **options)
    sequence = _native(model, states, ctrl, sequence=True, **options)
    assert not sequence["warnings"].any() and not sequence["nonfinite"].any()
    np.testing.assert_allclose(repeated["state"][:, 7], [0.01, 0.01])
    np.testing.assert_allclose(sequence["state"][:, 7], [0.01, 0.02])
    assert (model.opt.integrator, model.opt.timestep) == before
    with pytest.raises(ValueError):
        _native(model, states, ctrl[:1], **options)
    assert (model.opt.integrator, model.opt.timestep) == before


def test_joint_target_limit_preserves_velocity_and_unlimited_actuators() -> None:
    from scripts.benchmark.rl.diff_locomotion.evaluation.step_replay import (
        _limit_targets,
    )

    # The two position actuators are out of joint order and interleaved with velocity drives.
    model = SimpleNamespace(
        actuator_trnid=np.array([[2, -1], [2, -1], [1, -1], [1, -1]]),
        jnt_limited=np.array([0, 1, 0]),
        jnt_range=np.array([[0.0, 0.0], [-1, 2], [0, 0]]),
    )
    ctrl = np.array([[-5.0, 6.0, 5.0, 3.0], [1.0, 7.0, -8.0, 0.0]])
    actual = _limit_targets(model, ctrl, np.array([2, 0]))
    np.testing.assert_array_equal(actual, [[-5, 6, 2, 3], [1, 7, -1, 0]])
    assert ctrl[0, 2] == 5.0
