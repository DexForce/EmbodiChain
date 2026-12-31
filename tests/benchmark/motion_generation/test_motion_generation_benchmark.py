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

"""Unit and end-to-end tests for the Motion Generation Benchmark."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from embodichain.extensions.benchmarks.motion_generation import (
    AttachedSphere,
    BUILTIN_ROBOT_IDS,
    MethodSpec,
    MotionCase,
    MotionLimitSpec,
    OfflinePlanOutput,
    PrimitiveObstacle,
    SceneSpec,
    SuiteSpec,
    ToleranceSpec,
    TrackSpec,
    available_builtin_suites,
    compare_reports,
    ensure_suite_corpus,
    evaluate_offline_output,
    evaluate_online_trace,
    load_corpus,
    load_suite,
    resolve_benchmark_robot,
    run_benchmark,
)
from embodichain.extensions.benchmarks.motion_generation.cli import main as cli_main
from embodichain.extensions.benchmarks.motion_generation.collision import (
    evaluate_trajectory_collisions,
    primitive_signed_distance,
)


def test_builtin_robots_resolve_without_simulator() -> None:
    assert BUILTIN_ROBOT_IDS == ("franka", "piper", "ur5", "tianji_left", "w1_left")
    for rid in BUILTIN_ROBOT_IDS:
        robot = resolve_benchmark_robot(rid)
        assert robot.robot_id == rid
        assert robot.dof in (6, 7)
        assert robot.collision_spheres.num_spheres > 0
        assert robot.collision_spheres.num_pairs > 0
        assert robot.reach_radius_bound_m > 0.5
        kin = robot.kinematics(device="cpu", dtype=torch.float32)
        q_mid = 0.5 * (kin.lower + kin.upper)
        fk = kin.forward(q_mid.unsqueeze(0))
        assert fk.tcp_position.shape == (1, 3)
        assert fk.tcp_quaternion.shape == (1, 4)
        assert torch.allclose(fk.tcp_quaternion.norm(dim=-1), torch.ones(1), atol=1e-5)


def test_three_tier_suites_have_expected_uniform_workloads() -> None:
    names = available_builtin_suites()
    for tier, expected_off, expected_on, expected_b in (
        ("smoke", 48, 60, 4),
        ("standard", 480, 576, 16),
        ("full", 2176, 2560, 16),
    ):
        assert f"all_robots_{tier}" in names
        all_s = load_suite(f"all_robots_{tier}")
        assert len(all_s) == 5
        for s in all_s:
            assert s.online_sample_dt_s == 0.01
            defaults = {m.adapter: m.params.get("pretrained") for m in s.methods}
            assert defaults["nmg_offline"] == defaults["nmg_online"] == s.robot_id
            for t in s.tracks:
                assert t.batch_size == expected_b
            off = sum(
                t.batch_size
                * t.batches_per_stratum
                * len(t.goal_counts)
                * len(t.modalities)
                * (
                    len(t.limit_scales) + (1 if t.include_single_joint_tight else 0)
                    if t.kind == "tight_limits"
                    else len(t.strata)
                )
                for t in s.tracks
                if "offline" in t.modes
            )
            on = sum(
                t.batch_size
                * t.batches_per_stratum
                * len(t.goal_counts)
                * len(t.modalities)
                * (
                    len(t.limit_scales) + (1 if t.include_single_joint_tight else 0)
                    if t.kind == "tight_limits"
                    else len(t.strata)
                )
                for t in s.tracks
                if "online" in t.modes
            )
            assert off == expected_off
            assert on == expected_on


def test_static_safetensors_corpus_roundtrip_and_integrity(tmp_path: Path) -> None:
    suite = load_suite("piper_smoke")[0]
    cases, manifest, cdir = ensure_suite_corpus(suite, tmp_path)
    assert len(cases) > 0
    assert manifest["total_rows"] == 60
    reloaded, manifest2 = load_corpus(cdir)
    assert len(reloaded) == len(cases)
    assert manifest["corpus_sha256"] == manifest2["corpus_sha256"]
    for a, b in zip(cases, reloaded, strict=True):
        assert a.case_id == b.case_id
        assert torch.equal(a.start_qpos, b.start_qpos)
        assert torch.equal(a.goal_position, b.goal_position)

    # Tampering with cases.safetensors must fail SHA-256 verification
    st_file = cdir / "cases.safetensors"
    raw = bytearray(st_file.read_bytes())
    raw[-1] ^= 0xFF
    st_file.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_corpus(cdir)


def test_scene_spec_primitive_and_attached_sphere_collision_audit() -> None:
    box = PrimitiveObstacle("table", "box", (0.0, 0.0, 0.0), (1.0, 1.0, 0.2))
    pts = torch.tensor([[0.0, 0.0, 0.25], [0.0, 0.0, 0.0]])
    sdf = primitive_signed_distance(pts, box)
    assert torch.isclose(sdf[0], torch.tensor(0.15), atol=1e-5)
    assert torch.isclose(sdf[1], torch.tensor(-0.10), atol=1e-5)

    robot = resolve_benchmark_robot("ur5")
    kin = robot.kinematics()
    q_mid = 0.5 * (kin.lower + kin.upper)
    fk = kin.forward(q_mid.unsqueeze(0))
    tcp_p = fk.tcp_position[0]
    # Place a sphere right at the TCP -> attached sphere at TCP must collide (< 0)!
    scene_hit = SceneSpec(
        scene_id="obstacle_at_tcp",
        primitives=(
            PrimitiveObstacle(
                "blocker",
                "sphere",
                (float(tcp_p[0]), float(tcp_p[1]), float(tcp_p[2])),
                (0.05,),
            ),
        ),
        attached_spheres=(AttachedSphere(-1, (0.0, 0.0, 0.0), 0.03),),
    )
    traj = q_mid.view(1, 1, -1).expand(1, 3, -1).clone()
    res = evaluate_trajectory_collisions(kin, traj, torch.tensor([3]), scene=scene_hit)
    assert res.min_env_clearance_m is not None
    assert float(res.min_env_clearance_m[0].item()) <= -0.079


def test_evaluator_catches_limit_violations_and_false_positive_unreachable() -> None:
    robot = resolve_benchmark_robot("piper")
    kin = robot.kinematics()
    q0 = (0.5 * (kin.lower + kin.upper)).unsqueeze(0)
    q1 = (q0 + 0.15).clamp(kin.lower.unsqueeze(0), kin.upper.unsqueeze(0))
    fk1 = kin.forward(q1)
    limits = MotionLimitSpec(
        robot.velocity_limit_rad_s, robot.acceleration_limit_rad_s2
    )

    case_reach = MotionCase(
        case_id="speed_test",
        robot_id="piper",
        track="reaching",
        stratum="interior",
        seed=1,
        batch_size=1,
        num_goals=1,
        start_qpos=q0,
        start_qvel=torch.zeros_like(q0),
        goal_modalities=("joint",),
        goal_qpos=q1.unsqueeze(1),
        goal_position=fk1.tcp_position.unsqueeze(1),
        goal_quaternion=fk1.tcp_quaternion.unsqueeze(1),
        goal_stop_required=(True,),
        reachable=torch.tensor([True]),
        limits=limits,
        tolerances=ToleranceSpec(),
    )
    # 0.15 rad jump in 0.001 s = 150 rad/s >> 2.0 rad/s velocity limit!
    bad_out = OfflinePlanOutput(
        positions=torch.stack((q0, q1, q1), dim=1),
        time_deltas=torch.tensor([[0.0, 0.001, 0.05]]),
        valid_steps=torch.tensor([3]),
        reported_success=torch.tensor([True]),
    )
    (outcome,) = evaluate_offline_output(case_reach, bad_out, robot, method_id="bad")
    assert not outcome.success
    assert not outcome.velocity_satisfied
    assert outcome.failure_reason == "velocity_limit"

    # Unreachable case falsely claiming reported_success=True must fail
    case_unreach = MotionCase(
        case_id="unreach_test",
        robot_id="piper",
        track="unreachable",
        stratum="out_of_reach",
        seed=2,
        batch_size=1,
        num_goals=1,
        start_qpos=q0,
        start_qvel=torch.zeros_like(q0),
        goal_modalities=("position",),
        goal_qpos=torch.full((1, 1, robot.dof), float("nan")),
        goal_position=torch.tensor([[[5.0, 0.0, 5.0]]]),
        goal_quaternion=fk1.tcp_quaternion.unsqueeze(1),
        goal_stop_required=(True,),
        reachable=torch.tensor([False]),
        limits=limits,
    )
    false_claim = OfflinePlanOutput(
        positions=q0.unsqueeze(1),
        time_deltas=torch.tensor([[0.0]]),
        valid_steps=torch.tensor([1]),
        reported_success=torch.tensor([True]),
    )
    (u_bad,) = evaluate_offline_output(
        case_unreach, false_claim, robot, method_id="liar"
    )
    assert not u_bad.success
    assert u_bad.failure_reason == "false_positive_unreachable"

    clean_reject = OfflinePlanOutput(
        positions=q0.unsqueeze(1),
        time_deltas=torch.tensor([[0.0]]),
        valid_steps=torch.tensor([1]),
        reported_success=torch.tensor([False]),
    )
    (u_ok,) = evaluate_offline_output(
        case_unreach, clean_reject, robot, method_id="honest"
    )
    assert u_ok.success
    assert u_ok.failure_reason is None


def test_end_to_end_offline_and_online_baselines_and_cli(tmp_path: Path) -> None:
    mini_suite = SuiteSpec(
        name="mini_ur5",
        robot_id="ur5",
        seed=99,
        online_max_steps_per_goal=60,
        warmup_cases=0,
        tracks=(
            TrackSpec(
                id="reaching",
                kind="reaching",
                batch_size=2,
                modalities=("joint", "pose"),
                goal_counts=(1,),
                strata=("interior",),
                modes=("offline", "online"),
            ),
            TrackSpec(
                id="unreachable",
                kind="unreachable",
                batch_size=2,
                modalities=("pose",),
                modes=("offline", "online"),
            ),
        ),
        methods=(
            MethodSpec(id="toppra", adapter="toppra", mode="offline", role="baseline"),
            MethodSpec(
                id="dls_servo", adapter="dls_servo", mode="online", role="baseline"
            ),
        ),
    )
    out_dir = tmp_path / "run1"
    report = run_benchmark(
        [mini_suite],
        device="cpu",
        corpus_root=tmp_path / "corpora",
        output_dir=out_dir,
    )
    assert len(report.summaries) == 2
    by_id = {s.method_id: s for s in report.summaries}
    assert by_id["toppra"].available
    assert by_id["toppra"].limits_satisfied_rate == 1.0
    assert by_id["toppra"].unreachable_rejection_rate == 1.0
    assert by_id["dls_servo"].available
    assert by_id["dls_servo"].limits_satisfied_rate == 1.0
    assert by_id["dls_servo"].unreachable_rejection_rate == 1.0
    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "outcomes.jsonl").is_file()
    assert (out_dir / "report.md").is_file()

    # Self-comparison delta must be identically zero
    summary_json = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    diff = compare_reports(summary_json, summary_json)
    assert diff["matched_methods"] == 2
    assert all(
        d["success_rate_delta"] == 0.0 and d["corpus_match"] for d in diff["deltas"]
    )

    # CLI --list-suites & --prepare-only
    assert cli_main(["--list-suites"]) is None
    prep = cli_main(
        [
            "--suite",
            "w1_left_smoke",
            "--prepare-only",
            "--corpus-root",
            str(tmp_path / "cli_corpora"),
        ]
    )
    assert prep is not None
    assert "w1_left_smoke" in prep.corpus_digests


def test_vectorized_online_runner_multi_waypoint_switch_and_hold() -> None:
    """Verify pure-tensor online runner across multi-waypoint, dynamic switch, and post-arrival hold."""
    from embodichain.extensions.benchmarks.motion_generation.planners import (
        PlannerContext,
        create_online_controller,
    )
    from embodichain.extensions.benchmarks.motion_generation.runner import (
        run_online_case,
    )

    robot = resolve_benchmark_robot("franka")
    kin = robot.kinematics()
    ctx = PlannerContext(
        robot=robot,
        device=torch.device("cpu"),
        control_dt_s=robot.control_dt_s,
        online_sample_dt_s=0.01,
    )
    ctrl = create_online_controller(
        MethodSpec(id="dls_servo", adapter="dls_servo", mode="online"), ctx
    )

    q0 = torch.tensor(
        [
            [0.0, -0.4, 0.0, -1.9, 0.0, 1.5, 0.7],
            [0.1, -0.4, 0.0, -1.9, 0.0, 1.5, 0.7],
        ],
        dtype=torch.float32,
    )
    q1 = q0 + torch.tensor([[0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    q2 = q0 + torch.tensor([[0.10, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    fk1 = kin.forward(q1)
    fk2 = kin.forward(q2)
    limits = MotionLimitSpec(
        velocity_rad_s=robot.velocity_limit_rad_s,
        acceleration_rad_s2=robot.acceleration_limit_rad_s2,
    )

    # 1. Multi-waypoint (K=2) online progression
    wp_case = MotionCase(
        case_id="vec_wp",
        robot_id="franka",
        track="multi_waypoint",
        stratum="interior",
        seed=11,
        batch_size=2,
        num_goals=2,
        start_qpos=q0,
        start_qvel=torch.zeros_like(q0),
        goal_modalities=("joint", "pose"),
        goal_qpos=torch.stack((q1, q2), dim=1),
        goal_position=torch.stack((fk1.tcp_position, fk2.tcp_position), dim=1),
        goal_quaternion=torch.stack((fk1.tcp_quaternion, fk2.tcp_quaternion), dim=1),
        goal_stop_required=(False, True),
        reachable=torch.tensor([True, True]),
        limits=limits,
    )
    wp_trace = run_online_case(ctrl, wp_case, ctx, max_steps_per_goal=60)
    wp_out = evaluate_online_trace(wp_case, wp_trace, robot, method_id="dls_servo")
    assert all(o.success and o.goals_reached and o.limits_satisfied for o in wp_out)

    # Only the interior samples pass the joint waypoint. A stop with the
    # same geometry must not advance. Exercise the real NMG adapter with a
    # deterministic command in place of a downloaded model.
    from dataclasses import replace
    from types import SimpleNamespace

    def sampled_step(obs, targets, state, *, sample_dt, **kwargs):
        assert sample_dt == 0.01
        assert targets["valid"].tolist() == [[True, True]] * 2
        assert targets["joint_required"].tolist() == [[True, False]] * 2
        assert targets["position_required"].tolist() == [[False, True]] * 2
        torch.testing.assert_close(targets["target_position"][:, 1], fk2.tcp_position)
        q = obs["joint_position"]
        samples = torch.stack([q + (q2 - q) * (i / 5) for i in range(1, 6)], dim=1)
        return (
            SimpleNamespace(
                joint_position_samples=samples,
                joint_velocity_samples=torch.zeros_like(samples),
            ),
            state,
        )

    nmg = create_online_controller(
        MethodSpec(id="nmg_online", adapter="nmg_online", mode="online"), ctx
    )
    nmg._model = SimpleNamespace(
        window_capacity=2, init_state=lambda q, v: None, step=sampled_step
    )
    fly = run_online_case(nmg, wp_case, ctx, max_steps_per_goal=1)
    assert fly.reported_success.all() and fly.first_completion_step.tolist() == [5, 5]
    stops = replace(wp_case, goal_stop_required=(True, True))
    assert not run_online_case(
        nmg, stops, ctx, max_steps_per_goal=1
    ).reported_success.any()

    # 2. Active post-arrival hold window (hold_duration_s = 0.25s = 5 control ticks)
    hold_case = MotionCase(
        case_id="vec_hold",
        robot_id="franka",
        track="hold_stability",
        stratum="interior",
        seed=12,
        batch_size=2,
        num_goals=1,
        start_qpos=q0,
        start_qvel=torch.zeros_like(q0),
        goal_modalities=("joint",),
        goal_qpos=q1.unsqueeze(1),
        goal_position=fk1.tcp_position.unsqueeze(1),
        goal_quaternion=fk1.tcp_quaternion.unsqueeze(1),
        goal_stop_required=(True,),
        reachable=torch.tensor([True, True]),
        limits=limits,
        hold_duration_s=0.25,
    )
    hold_trace = run_online_case(ctrl, hold_case, ctx, max_steps_per_goal=60)
    hold_out = evaluate_online_trace(
        hold_case, hold_trace, robot, method_id="dls_servo"
    )
    assert all(o.success and o.hold_checked and o.hold_stable for o in hold_out)

    # 3. Dynamic mid-flight target preemption at switch_step = 3
    sw_case = MotionCase(
        case_id="vec_switch",
        robot_id="franka",
        track="dynamic_switch",
        stratum="interior",
        seed=13,
        batch_size=2,
        num_goals=2,
        start_qpos=q0,
        start_qvel=torch.zeros_like(q0),
        goal_modalities=("joint", "joint"),
        goal_qpos=torch.stack((q0 - 0.15, q1), dim=1),
        goal_position=torch.stack((fk1.tcp_position, fk1.tcp_position), dim=1),
        goal_quaternion=torch.stack((fk1.tcp_quaternion, fk1.tcp_quaternion), dim=1),
        goal_stop_required=(True, True),
        reachable=torch.tensor([True, True]),
        limits=limits,
        switch_step=3,
    )
    sw_trace = run_online_case(ctrl, sw_case, ctx, max_steps_per_goal=60)
    sw_out = evaluate_online_trace(sw_case, sw_trace, robot, method_id="dls_servo")
    assert all(o.success and o.goals_reached for o in sw_out)


def test_batched_evaluator_isolates_nonfinite_rows_and_padding() -> None:
    """Ensure batched (B, T, D) FK evaluation isolates NaN rows and ignores NaN padding past valid_steps."""
    robot = resolve_benchmark_robot("franka")
    kin = robot.kinematics()
    q0 = torch.tensor(
        [
            [0.0, -0.4, 0.0, -1.9, 0.0, 1.5, 0.7],
            [0.05, -0.4, 0.0, -1.9, 0.0, 1.5, 0.7],
        ],
        dtype=torch.float32,
    )
    fk0 = kin.forward(q0)
    case = MotionCase(
        case_id="nan_iso",
        robot_id="franka",
        track="reaching",
        stratum="interior",
        seed=21,
        batch_size=2,
        num_goals=1,
        start_qpos=q0,
        start_qvel=torch.zeros_like(q0),
        goal_modalities=("pose",),
        goal_qpos=q0.unsqueeze(1),
        goal_position=fk0.tcp_position.unsqueeze(1),
        goal_quaternion=fk0.tcp_quaternion.unsqueeze(1),
        goal_stop_required=(True,),
        reachable=torch.tensor([True, True]),
        limits=MotionLimitSpec(
            velocity_rad_s=robot.velocity_limit_rad_s,
            acceleration_rad_s2=robot.acceleration_limit_rad_s2,
        ),
    )

    # Row 0 has NaN inside active steps (:2); Row 1 is valid in (:2) and has NaN padding at step 2
    pos = q0.unsqueeze(1).repeat(1, 3, 1)
    pos[0, 1, 0] = float("nan")
    pos[1, 2, :] = float("nan")
    dt = torch.tensor([[0.0, 0.05, 0.0], [0.0, 0.05, 0.0]], dtype=torch.float32)
    out = OfflinePlanOutput(
        positions=pos,
        time_deltas=dt,
        valid_steps=torch.tensor([2, 2], dtype=torch.int64),
        reported_success=torch.tensor([True, True]),
    )
    o0, o1 = evaluate_offline_output(case, out, robot, method_id="mixed_nan")
    assert not o0.success and o0.failure_reason == "nonfinite"
    assert o1.success and o1.failure_reason is None


def test_curobo_scene_spec_snapshot_builder_covers_box_sphere_and_cylinder() -> None:
    """Verify SceneSpec primitives convert cleanly to CollisionObjectSnapshots for cuRobo world generation."""
    from embodichain.extensions.benchmarks.motion_generation.planners.curobo import (
        _build_curobo_scene_snapshots,
        _scene_cache_digest,
    )
    from embodichain.lab.sim.motion.planners.curobo.curobo_yaml import (
        generate_curobo_world_scene,
    )

    scene = SceneSpec(
        scene_id="tabletop_clutter",
        primitives=(
            PrimitiveObstacle(
                id="table",
                kind="box",
                position_m=(0.45, 0.0, -0.02),
                dimensions_m=(0.6, 0.8, 0.04),
            ),
            PrimitiveObstacle(
                id="ball",
                kind="sphere",
                position_m=(0.4, 0.1, 0.25),
                dimensions_m=(0.05,),
            ),
            PrimitiveObstacle(
                id="pillar",
                kind="cylinder",
                position_m=(0.45, -0.1, 0.20),
                dimensions_m=(0.04, 0.24),
            ),
        ),
    )
    assert _scene_cache_digest(None) == "empty"
    assert _scene_cache_digest(scene) != "empty"

    snapshots = _build_curobo_scene_snapshots(
        scene, ref_to_curobo_base=torch.eye(4, dtype=torch.float32)
    )
    assert snapshots is not None
    assert set(snapshots) == {"table", "ball", "pillar"}
    world_scene = generate_curobo_world_scene(snapshots)
    assert "table" in world_scene["cuboid"]
    assert "ball" in world_scene["sphere"]
    assert "pillar" in world_scene["voxel"]


@pytest.mark.requires_sim
@pytest.mark.gpu
def test_curobo_offline_planner_avoids_scene_spec_box_obstacle_on_gpu(
    tmp_path: Path,
) -> None:
    """Verify CuroboOfflinePlanner consumes SceneSpec obstacles on GPU to plan a collision-free detour."""
    import importlib.util

    if not torch.cuda.is_available() or importlib.util.find_spec("curobo") is None:
        pytest.skip("CUDA + cuRobo required for live GPU obstacle avoidance test")

    from embodichain.extensions.benchmarks.motion_generation.planners import (
        PlannerContext,
        create_offline_planner,
    )

    robot = resolve_benchmark_robot("franka")
    dev = torch.device("cuda")
    kin = robot.kinematics(device=dev)

    q_start = torch.tensor(
        [[0.55, -0.45, 0.0, -2.0, 0.0, 1.55, 0.78]], dtype=torch.float32, device=dev
    )
    q_goal = torch.tensor(
        [[-0.55, -0.45, 0.0, -2.0, 0.0, 1.55, 0.78]], dtype=torch.float32, device=dev
    )
    q_mid = 0.5 * (q_start + q_goal)
    tcp_mid = kin.forward(q_mid).tcp_position[0].detach().cpu().tolist()
    fk_goal = kin.forward(q_goal)

    # Place a compact obstacle directly on the straight-line midpoint TCP position
    scene = SceneSpec(
        scene_id="mid_path_blocker",
        primitives=(
            PrimitiveObstacle(
                id="mid_blocker",
                kind="box",
                position_m=(float(tcp_mid[0]), float(tcp_mid[1]), float(tcp_mid[2])),
                dimensions_m=(0.08, 0.08, 0.12),
            ),
        ),
    )
    case = MotionCase(
        case_id="curobo_detour",
        robot_id="franka",
        track="reaching",
        stratum="interior",
        seed=77,
        batch_size=1,
        num_goals=1,
        start_qpos=q_start,
        start_qvel=torch.zeros_like(q_start),
        goal_modalities=("joint",),
        goal_qpos=q_goal.unsqueeze(1),
        goal_position=fk_goal.tcp_position.unsqueeze(1),
        goal_quaternion=fk_goal.tcp_quaternion.unsqueeze(1),
        goal_stop_required=(True,),
        reachable=torch.tensor([True], device=dev),
        limits=MotionLimitSpec(
            velocity_rad_s=robot.velocity_limit_rad_s,
            acceleration_rad_s2=robot.acceleration_limit_rad_s2,
        ),
        scene=scene,
    )

    ctx = PlannerContext(robot=robot, device=dev, control_dt_s=robot.control_dt_s)

    # 1. Straight-line TOPPRA ignores SceneSpec and collides right through mid_blocker
    toppra = create_offline_planner(
        MethodSpec(id="toppra", adapter="toppra", mode="offline"), ctx
    )
    try:
        t_out = toppra.plan(case)
        (t_res,) = evaluate_offline_output(case, t_out, robot, method_id="toppra")
    finally:
        toppra.close()
    assert not t_res.env_collision_free
    assert t_res.failure_reason == "env_collision"

    # 2. cuRobo consumes SceneSpec via CollisionObjectSnapshot and plans a clean detour
    #    Use an isolated empty cache_dir so cold-cache pre-calibrated YAML seeding is always exercised.
    cold_cache_dir = tmp_path / "cold_curobo_cache"
    curobo = create_offline_planner(
        MethodSpec(
            id="curobo",
            adapter="curobo",
            mode="offline",
            params={"cache_dir": str(cold_cache_dir)},
        ),
        ctx,
    )
    try:
        c_out = curobo.plan(case)
        (c_res,) = evaluate_offline_output(case, c_out, robot, method_id="curobo")
    finally:
        curobo.close()

    assert list(
        cold_cache_dir.glob("precalibrated_*/*.yml")
    ), "expected pre-calibrated cuRobo YAML in isolated precalibrated cache_dir"
    assert curobo.runtime_info.get("curobo_sphere_source", "").startswith(
        "precalibrated:"
    )
    assert (
        c_res.env_collision_free
    ), f"cuRobo collided: min_env={c_res.min_env_clearance_mm} mm"
    assert c_res.self_collision_free
    assert c_res.goals_reached
    assert c_res.success, f"cuRobo detour failed with {c_res.failure_reason}"


def test_analytical_spatial_jacobian_and_compiled_fk_parity() -> None:
    """Verify analytical spatial Jacobian matches float64 central FD (< 1e-7) and compiled FK matches eager."""
    for rid in BUILTIN_ROBOT_IDS:
        robot = resolve_benchmark_robot(rid)
        kin64 = robot.kinematics(device="cpu", dtype=torch.float64)
        gen = torch.Generator().manual_seed(123)
        low = torch.tensor(robot.lower, dtype=torch.float64)
        high = torch.tensor(robot.upper, dtype=torch.float64)
        q = low + (
            0.2 + 0.6 * torch.rand((4, robot.dof), generator=gen, dtype=torch.float64)
        ) * (high - low)
        fk0, j_ana = kin64.spatial_jacobian(q)

        eps = 1e-7
        j_fd = torch.zeros_like(j_ana)
        for col in range(robot.dof):
            dq = torch.zeros_like(q)
            dq[:, col] = eps
            fkp = kin64.forward(q + dq)
            fkm = kin64.forward(q - dq)
            j_fd[:, :3, col] = (fkp.tcp_position - fkm.tcp_position) / (2.0 * eps)
            dr = (fkp.tcp_matrix[:, :3, :3] - fkm.tcp_matrix[:, :3, :3]) / (2.0 * eps)
            w_skew = torch.matmul(dr, fk0.tcp_matrix[:, :3, :3].transpose(-1, -2))
            j_fd[:, 3, col] = 0.5 * (w_skew[:, 2, 1] - w_skew[:, 1, 2])
            j_fd[:, 4, col] = 0.5 * (w_skew[:, 0, 2] - w_skew[:, 2, 0])
            j_fd[:, 5, col] = 0.5 * (w_skew[:, 1, 0] - w_skew[:, 0, 1])

        assert float((j_ana - j_fd).abs().amax().item()) < 1e-7

    # Verify opt-in compiled FK matches eager FK
    franka = resolve_benchmark_robot("franka")
    from embodichain.extensions.benchmarks.motion_generation.robots import (
        BenchmarkRobotKinematics,
    )

    kin_eager = BenchmarkRobotKinematics(franka, device="cpu", dtype=torch.float32)
    kin_comp = BenchmarkRobotKinematics(franka, device="cpu", dtype=torch.float32)
    kin_comp.enable_compile(warmup_batch_size=4)
    q32 = torch.zeros((4, franka.dof), dtype=torch.float32)
    fk_e = kin_eager.forward(q32)
    fk_c = kin_comp.forward(q32)
    torch.testing.assert_close(fk_c.tcp_matrix, fk_e.tcp_matrix, atol=1e-5, rtol=1e-5)


def test_collision_audit_rejects_unsupported_external_esdf_path() -> None:
    """Reject external esdf_path scenes explicitly rather than silently skipping collision checks."""
    robot = resolve_benchmark_robot("franka")
    kin = robot.kinematics()
    q = torch.zeros((2, 3, robot.dof), dtype=torch.float32)
    scene = SceneSpec(scene_id="unsupported_esdf", esdf_path="/tmp/nonexistent.esdf")
    with pytest.raises(ValueError, match="esdf_path"):
        evaluate_trajectory_collisions(
            kin, q, torch.tensor([3, 3], dtype=torch.int64), scene=scene
        )


def test_online_unreachable_requires_explicit_rejection_and_rest() -> None:
    """Verify online unreachable verdicts reject mere timeouts and unbraked rollouts."""
    from embodichain.extensions.benchmarks.motion_generation.contracts import (
        OnlineRolloutTrace,
    )

    robot = resolve_benchmark_robot("piper")
    kin = robot.kinematics()
    q0 = (0.5 * (kin.lower + kin.upper)).unsqueeze(0)
    q1 = (q0 + 0.05).clamp(kin.lower.unsqueeze(0), kin.upper.unsqueeze(0))
    fk1 = kin.forward(q1)
    limits = MotionLimitSpec(
        robot.velocity_limit_rad_s, robot.acceleration_limit_rad_s2
    )
    unreach_case = MotionCase(
        case_id="online_unreach_verdict",
        robot_id="piper",
        track="unreachable",
        stratum="out_of_reach",
        seed=7,
        batch_size=1,
        num_goals=1,
        start_qpos=q0,
        start_qvel=torch.zeros_like(q0),
        goal_modalities=("position",),
        goal_qpos=torch.full((1, 1, robot.dof), float("nan")),
        goal_position=torch.tensor([[[5.0, 0.0, 5.0]]]),
        goal_quaternion=torch.tensor([[[0.0, 0.0, 0.0, 1.0]]]),
        goal_stop_required=(True,),
        reachable=torch.tensor([False]),
        limits=limits,
    )

    # 1. Mere timeout without reported_unreachable must fail
    timeout_trace = OnlineRolloutTrace(
        positions=torch.stack((q0, q0), dim=1),
        velocities=torch.zeros((1, 2, robot.dof)),
        time_deltas=torch.tensor([[0.0, 0.05]]),
        valid_steps=torch.tensor([2]),
        reported_success=torch.tensor([False]),
        reported_unreachable=torch.tensor([False]),
        first_completion_step=torch.tensor([-1]),
        step_latencies_ms=(1.0,),
    )
    (o_timeout,) = evaluate_online_trace(
        unreach_case, timeout_trace, robot, method_id="timeout_ctrl"
    )
    assert not o_timeout.success
    assert o_timeout.failure_reason == "unreachable_timeout"

    # 2. Explicit rejection while still moving (not at rest) must fail
    moving_vel = torch.zeros((1, 2, robot.dof))
    moving_vel[:, -1, 0] = 0.15
    q_step = q0.clone()
    q_step[:, 0] += 0.00375
    unbraked_trace = OnlineRolloutTrace(
        positions=torch.stack((q0, q_step), dim=1),
        velocities=moving_vel,
        time_deltas=torch.tensor([[0.0, 0.05]]),
        valid_steps=torch.tensor([2]),
        reported_success=torch.tensor([False]),
        reported_unreachable=torch.tensor([True]),
        first_completion_step=torch.tensor([-1]),
        step_latencies_ms=(1.0,),
    )
    (o_unbraked,) = evaluate_online_trace(
        unreach_case, unbraked_trace, robot, method_id="unbraked_ctrl"
    )
    assert not o_unbraked.success
    assert o_unbraked.failure_reason == "terminal_drift"

    # 3. Explicit rejection cleanly braked to rest passes
    clean_trace = OnlineRolloutTrace(
        positions=torch.stack((q0, q0), dim=1),
        velocities=torch.zeros((1, 2, robot.dof)),
        time_deltas=torch.tensor([[0.0, 0.05]]),
        valid_steps=torch.tensor([2]),
        reported_success=torch.tensor([False]),
        reported_unreachable=torch.tensor([True]),
        first_completion_step=torch.tensor([-1]),
        step_latencies_ms=(1.0,),
    )
    (o_clean,) = evaluate_online_trace(
        unreach_case, clean_trace, robot, method_id="clean_ctrl"
    )
    assert o_clean.success
    assert o_clean.reported_unreachable

    # 4. False unreachable rejection on a reachable target must fail
    reach_case = MotionCase(
        case_id="false_reject_test",
        robot_id="piper",
        track="reaching",
        stratum="interior",
        seed=8,
        batch_size=1,
        num_goals=1,
        start_qpos=q0,
        start_qvel=torch.zeros_like(q0),
        goal_modalities=("pose",),
        goal_qpos=q1.unsqueeze(1),
        goal_position=fk1.tcp_position.unsqueeze(1),
        goal_quaternion=fk1.tcp_quaternion.unsqueeze(1),
        goal_stop_required=(True,),
        reachable=torch.tensor([True]),
        limits=limits,
    )
    (o_false_rej,) = evaluate_online_trace(
        reach_case, clean_trace, robot, method_id="lazy_ctrl"
    )
    assert not o_false_rej.success
    assert o_false_rej.failure_reason == "false_unreachable_rejection"


def test_hold_stability_requires_full_post_completion_hold_duration() -> None:
    """Last-sample arrival with zero elapsed hold time must fail hold_stability."""
    from embodichain.extensions.benchmarks.motion_generation.contracts import (
        OnlineRolloutTrace,
    )

    robot = resolve_benchmark_robot("piper")
    kin = robot.kinematics()
    q0 = (0.5 * (kin.lower + kin.upper)).unsqueeze(0)
    q1 = (q0 + 0.015).clamp(kin.lower.unsqueeze(0), kin.upper.unsqueeze(0))
    fk1 = kin.forward(q1)
    limits = MotionLimitSpec(
        robot.velocity_limit_rad_s, robot.acceleration_limit_rad_s2
    )
    hold_case = MotionCase(
        case_id="late_arrival_hold",
        robot_id="piper",
        track="hold_stability",
        stratum="motion_then_hold",
        seed=12,
        batch_size=1,
        num_goals=1,
        start_qpos=q0,
        start_qvel=torch.zeros_like(q0),
        goal_modalities=("joint",),
        goal_qpos=q1.unsqueeze(1),
        goal_position=fk1.tcp_position.unsqueeze(1),
        goal_quaternion=fk1.tcp_quaternion.unsqueeze(1),
        goal_stop_required=(True,),
        reachable=torch.tensor([True]),
        limits=limits,
        hold_duration_s=0.25,
    )
    # Kinodynamically consistent trapezoidal move (v = [0, 0.15, 0.15, 0], dv/dt = 3.0 <= 4.0)
    # arriving on the very last sample (index 3) with 0.0 s remaining hold window.
    v_step = torch.full_like(q0, 0.15)
    z_step = torch.zeros_like(q0)
    late_trace = OnlineRolloutTrace(
        positions=torch.stack((q0, q0 + 0.00375, q0 + 0.01125, q1), dim=1),
        velocities=torch.stack((z_step, v_step, v_step, z_step), dim=1),
        time_deltas=torch.tensor([[0.0, 0.05, 0.05, 0.05]]),
        valid_steps=torch.tensor([4]),
        reported_success=torch.tensor([True]),
        reported_unreachable=torch.tensor([False]),
        first_completion_step=torch.tensor([3]),
        step_latencies_ms=(1.0, 1.0, 1.0),
    )
    (o_late,) = evaluate_online_trace(
        hold_case, late_trace, robot, method_id="late_ctrl"
    )
    assert o_late.goals_reached
    assert o_late.hold_checked
    assert o_late.hold_stable is False
    assert not o_late.success
    assert o_late.failure_reason == "hold_unstable"
    assert not o_late.hold_duration_covered


def test_precision_tiers_use_full_hold_errors_and_reject_false_unreachable() -> None:
    from embodichain.extensions.benchmarks.motion_generation.contracts import (
        OnlineRolloutTrace,
    )
    from embodichain.extensions.benchmarks.motion_generation.reporting import (
        summarize_method_outcomes,
    )

    robot = resolve_benchmark_robot("franka")
    kin = robot.kinematics()
    q = torch.tensor([[0.0, -0.4, 0.0, -1.9, 0.0, 1.5, 0.7]]).repeat(3, 1)
    fk = kin.forward(q)
    goals = fk.tcp_position.clone()
    goals[0, 0] += 0.007  # Constant 7 mm error, never declared complete at 5 mm.
    case = MotionCase(
        case_id="hold_tiers",
        robot_id="franka",
        track="hold_stability",
        stratum="start_at_goal",
        seed=12,
        batch_size=3,
        num_goals=1,
        start_qpos=q,
        start_qvel=torch.zeros_like(q),
        goal_modalities=("position",),
        goal_qpos=q.unsqueeze(1),
        goal_position=goals.unsqueeze(1),
        goal_quaternion=fk.tcp_quaternion.unsqueeze(1),
        goal_stop_required=(True,),
        reachable=torch.ones(3, dtype=torch.bool),
        limits=MotionLimitSpec(
            robot.velocity_limit_rad_s, robot.acceleration_limit_rad_s2
        ),
        hold_duration_s=0.5,
    )
    positions = q.unsqueeze(1).repeat(1, 3, 1)
    # Rotate about the base by a 3 mm TCP arc, returning exactly to the goal.
    positions[1, 1, 0] += 0.003 / torch.linalg.vector_norm(goals[1, :2])
    trace = OnlineRolloutTrace(
        positions=positions,
        velocities=torch.zeros_like(positions),
        time_deltas=torch.tensor([[0.0, 0.25, 0.25]]).repeat(3, 1),
        valid_steps=torch.full((3,), 3),
        reported_success=torch.tensor([False, True, False]),
        reported_unreachable=torch.tensor([False, False, True]),
        first_completion_step=torch.tensor([-1, 0, -1]),
        step_latencies_ms=(1.0, 1.0),
    )
    rows = evaluate_online_trace(case, trace, robot, method_id="ctrl")
    assert not rows[0].hold_stable
    assert rows[0].hold_max_pos_err_mm == pytest.approx(7, abs=0.01)
    assert rows[1].hold_stable and rows[1].hold_max_pos_err_mm is not None
    assert 2 < rows[1].hold_max_pos_err_mm < 5
    assert rows[2].hold_stable
    assert rows[2].failure_reason == "false_unreachable_rejection"
    spec = MethodSpec(id="ctrl", adapter="dls_servo", mode="online")
    for row, expected in zip(rows, [(1, 0, 0), (1, 1, 0), (0, 0, 0)], strict=True):
        summary = summarize_method_outcomes("tiers", "franka", spec, [row])
        track = summary.by_track["hold_stability"]
        assert (
            summary.tier_10mm_rate,
            summary.tier_5mm_rate,
            summary.tier_2mm_rate,
        ) == expected
        assert (
            track["tier_10mm_rate"],
            track["tier_5mm_rate"],
            track["tier_2mm_rate"],
        ) == expected


def test_dynamic_switch_with_substeps_uses_actual_switch_sample_index() -> None:
    """Pre-switch substeps touching goal 1 before switch_step must not be credited."""
    from embodichain.extensions.benchmarks.motion_generation.contracts import (
        OnlineStepCommand,
        OnlineTarget,
    )
    from embodichain.extensions.benchmarks.motion_generation.planners import (
        OnlineController,
        PlannerContext,
    )
    from embodichain.extensions.benchmarks.motion_generation.runner import (
        run_online_case,
    )

    robot = resolve_benchmark_robot("piper")
    kin = robot.kinematics()
    q_goal1 = (0.5 * (kin.lower + kin.upper)).unsqueeze(0)
    q_away = (q_goal1 + 0.06).clamp(kin.lower.unsqueeze(0), kin.upper.unsqueeze(0))
    fk_goal1 = kin.forward(q_goal1)
    fk_away = kin.forward(q_away)
    limits = MotionLimitSpec(
        robot.velocity_limit_rad_s, robot.acceleration_limit_rad_s2
    )

    class _SubstepPreSwitchController(OnlineController):
        def reset(self, case: MotionCase) -> int:
            return 0

        def step(
            self,
            q: torch.Tensor,
            dq: torch.Tensor,
            tcp_pos: torch.Tensor,
            tcp_quat: torch.Tensor,
            target: OnlineTarget,
            limits: MotionLimitSpec,
            state: int,
        ) -> tuple[OnlineStepCommand, int]:
            # Tick 0 sits at q_goal1 (before switch_step=2), then moves away to q_away!
            dest = q_goal1 if state == 0 else q_away
            sub_pos = torch.stack(
                [q + ((i + 1) / 5.0) * (dest - q) for i in range(5)], dim=1
            )
            sub_vel = torch.zeros_like(sub_pos)
            return OnlineStepCommand(position=sub_pos, velocity=sub_vel), state + 1

    sw_case = MotionCase(
        case_id="substep_switch",
        robot_id="piper",
        track="dynamic_switch",
        stratum="mid_flight",
        seed=19,
        batch_size=1,
        num_goals=2,
        start_qpos=q_goal1,
        start_qvel=torch.zeros_like(q_goal1),
        goal_modalities=("joint", "joint"),
        goal_qpos=torch.stack((q_away, q_goal1), dim=1),
        goal_position=torch.stack((fk_away.tcp_position, fk_goal1.tcp_position), dim=1),
        goal_quaternion=torch.stack(
            (fk_away.tcp_quaternion, fk_goal1.tcp_quaternion), dim=1
        ),
        goal_stop_required=(True, True),
        reachable=torch.tensor([True]),
        limits=limits,
        switch_step=2,
    )
    ctx = PlannerContext(
        robot=robot,
        device=torch.device("cpu"),
        control_dt_s=0.05,
        online_sample_dt_s=0.01,
    )
    ctrl = _SubstepPreSwitchController(
        MethodSpec(id="sub_ctrl", adapter="dls_servo", mode="online"), ctx
    )
    trace = run_online_case(ctrl, sw_case, ctx, max_steps_per_goal=4)
    assert trace.switch_sample_index == 10  # 2 control ticks * 5 substeps/tick
    (outcome,) = evaluate_online_trace(sw_case, trace, robot, method_id="sub_ctrl")
    assert not outcome.goals_reached
    assert not outcome.success


def test_nmg_nominal_defaults_to_unretimed_and_separates_geometric_verdict() -> None:
    """nmg_nominal defaults to retime='none' and evaluates geometry without fake velocity_limit failures."""
    from types import SimpleNamespace
    from embodichain.extensions.benchmarks.motion_generation.planners import (
        PlannerContext,
        create_offline_planner,
    )

    robot = resolve_benchmark_robot("piper")
    kin = robot.kinematics()
    q0 = (0.5 * (kin.lower + kin.upper)).unsqueeze(0)
    q1 = (q0 + 0.08).clamp(kin.lower.unsqueeze(0), kin.upper.unsqueeze(0))
    fk1 = kin.forward(q1)
    limits = MotionLimitSpec(
        robot.velocity_limit_rad_s, robot.acceleration_limit_rad_s2
    )
    case = MotionCase(
        case_id="nominal_geom",
        robot_id="piper",
        track="reaching",
        stratum="interior",
        seed=23,
        batch_size=1,
        num_goals=1,
        start_qpos=q0,
        start_qvel=torch.zeros_like(q0),
        goal_modalities=("joint",),
        goal_qpos=q1.unsqueeze(1),
        goal_position=fk1.tcp_position.unsqueeze(1),
        goal_quaternion=fk1.tcp_quaternion.unsqueeze(1),
        goal_stop_required=(True,),
        reachable=torch.tensor([True]),
        limits=limits,
    )
    ctx = PlannerContext(
        robot=robot, device=torch.device("cpu"), control_dt_s=robot.control_dt_s
    )
    planner = create_offline_planner(
        MethodSpec(id="nmg_nominal", adapter="nmg_nominal", mode="offline"), ctx
    )
    planner._model = SimpleNamespace(
        rollout=lambda *args, **kwargs: SimpleNamespace(
            positions=torch.stack((q0, 0.5 * (q0 + q1), q1), dim=1),
            lengths=torch.tensor([3]),
            arrival_indices=torch.tensor([[2]]),
            success=torch.tensor([True]),
        )
    )
    out = planner.plan(case)
    assert out.timing_is_solved is False
    (res,) = evaluate_offline_output(case, out, robot, method_id="nmg_nominal")
    from embodichain.extensions.benchmarks.motion_generation.reporting import (
        summarize_method_outcomes,
    )

    assert res.timing_is_solved is False
    assert res.success
    assert res.failure_reason is None
    assert res.joint_bounds_satisfied is True
    assert res.velocity_satisfied is None
    assert res.acceleration_satisfied is None
    assert res.limits_satisfied is None
    assert res.trajectory_duration_s is None

    nom_spec = MethodSpec(id="nmg_nominal", adapter="nmg_nominal", mode="offline")
    nom_summary = summarize_method_outcomes("s", "piper", nom_spec, [res])
    assert nom_summary.limits_satisfied_rate is None

    # Verify nmg_nominal and nmg_offline feed identical limit args to rollout() on 0.25x tight limits
    tight_case = MotionCase(
        case_id="nominal_vs_offline_tight",
        robot_id="piper",
        track="tight_limits",
        stratum="interior",
        seed=24,
        batch_size=1,
        num_goals=1,
        start_qpos=q0,
        start_qvel=torch.zeros_like(q0),
        goal_modalities=("joint",),
        goal_qpos=q1.unsqueeze(1),
        goal_position=fk1.tcp_position.unsqueeze(1),
        goal_quaternion=fk1.tcp_quaternion.unsqueeze(1),
        goal_stop_required=(True,),
        reachable=torch.tensor([True]),
        limits=MotionLimitSpec(
            tuple(0.25 * v for v in robot.velocity_limit_rad_s),
            tuple(0.25 * a for a in robot.acceleration_limit_rad_s2),
            scale_tag="tight_0.25x",
        ),
    )
    seen_rollout_kwargs: list[tuple[object, object]] = []

    def _recording_rollout(*args, **kwargs):
        seen_rollout_kwargs.append(
            (kwargs.get("velocity_limit"), kwargs.get("acceleration_limit"))
        )
        return SimpleNamespace(
            positions=torch.stack((q0, 0.5 * (q0 + q1), q1), dim=1),
            lengths=torch.tensor([3]),
            arrival_indices=torch.tensor([[2]]),
            success=torch.tensor([True]),
        )

    off_planner = create_offline_planner(
        MethodSpec(id="nmg_offline", adapter="nmg_offline", mode="offline"), ctx
    )
    planner._model = SimpleNamespace(rollout=_recording_rollout)
    off_planner._model = SimpleNamespace(rollout=_recording_rollout)
    _ = planner.plan(tight_case)
    _ = off_planner.plan(tight_case)
    assert seen_rollout_kwargs == [(None, None), (None, None)]

    # The nominal path must use the same finer grid for detection and timestamps.
    from dataclasses import replace
    from unittest.mock import Mock

    multi = replace(
        case,
        track="multi_waypoint",
        num_goals=2,
        goal_modalities=("joint", "joint"),
        goal_stop_required=(False, True),
        goal_qpos=torch.stack((0.5 * (q0 + q1), q1), dim=1),
        goal_position=case.goal_position.repeat(1, 2, 1),
        goal_quaternion=case.goal_quaternion.repeat(1, 2, 1),
    )
    recorder = Mock(side_effect=_recording_rollout)
    planner._model = SimpleNamespace(rollout=recorder)
    for research in (False, True):
        planner._is_research = research
        result = planner.plan(multi)
        assert recorder.call_args.kwargs["sample_dt"] == pytest.approx(0.01)
        torch.testing.assert_close(
            result.time_deltas, torch.tensor([[0.0, 0.01, 0.01]])
        )


def test_compare_reports_detects_mismatched_track_subsets_and_configclass_api(
    tmp_path: Path,
) -> None:
    """compare_reports must report corpus_match=False when comparing different --tracks subsets."""
    from dataclasses import MISSING

    suite = SuiteSpec(
        name="subset_cmp",
        robot_id="piper",
        seed=31,
        warmup_cases=0,
        tracks=(
            TrackSpec(
                id="reaching",
                kind="reaching",
                batch_size=2,
                modalities=("joint",),
                modes=("offline",),
            ),
            TrackSpec(
                id="unreachable",
                kind="unreachable",
                batch_size=2,
                modalities=("position",),
                modes=("offline",),
            ),
        ),
        methods=(
            MethodSpec(id="toppra", adapter="toppra", mode="offline", role="baseline"),
        ),
    )
    # Exercise standard @configclass methods
    suite.validate()
    assert suite.to_dict()["name"] == "subset_cmp"
    replaced = suite.replace(warmup_cases=3)
    assert replaced.warmup_cases == 3 and suite.warmup_cases == 0
    incomplete = MethodSpec()
    assert incomplete.id is MISSING
    with pytest.raises(TypeError):
        incomplete.validate()

    full_rep = run_benchmark(
        [suite], device="cpu", corpus_root=tmp_path / "corpora"
    ).to_summary_dict()
    sub_rep = run_benchmark(
        [suite],
        device="cpu",
        tracks=("reaching",),
        corpus_root=tmp_path / "corpora",
    ).to_summary_dict()

    same_cmp = compare_reports(full_rep, full_rep)
    assert same_cmp["deltas"][0]["corpus_match"] is True

    sub_cmp = compare_reports(sub_rep, full_rep)
    assert sub_cmp["deltas"][0]["corpus_match"] is False


@pytest.mark.requires_sim
@pytest.mark.gpu
def test_curobo_multi_env_pure_pose_goal_reaches_all_replicated_arenas() -> None:
    """Verify CuroboOfflinePlanner EEF_MOVE transforms policy-reference poses into each replicated env world."""
    import importlib.util

    if not torch.cuda.is_available() or importlib.util.find_spec("curobo") is None:
        pytest.skip("CUDA + cuRobo required for cuRobo multi-env pose test")
    from dataclasses import replace

    from embodichain.extensions.benchmarks.motion_generation.planners import (
        PlannerContext,
        create_offline_planner,
    )

    dev = torch.device("cuda")
    # Exercise batch_size=2 (arena_space=2.0) AND non-identity policy_reference_offset (45 deg yaw + translation)!
    base_franka = resolve_benchmark_robot("franka")
    robot = replace(
        resolve_benchmark_robot(
            replace(
                base_franka.spec,
                policy_reference_offset=(
                    0.10,
                    -0.05,
                    0.04,
                    0.0,
                    0.0,
                    0.3826834323650898,
                    0.9238795325112867,
                ),
            )
        ),
        robot_id="franka",
    )
    kin = robot.kinematics(device=dev)
    q_ready = torch.tensor(
        [0.0, -0.4, 0.0, -1.9, 0.0, 1.5, 0.7], dtype=torch.float32, device=dev
    )
    q0 = torch.stack((q_ready, q_ready), dim=0)
    q_goal = torch.stack(
        (
            q_ready
            + torch.tensor([0.15, 0.05, -0.10, 0.10, 0.0, -0.10, 0.10], device=dev),
            q_ready
            + torch.tensor([-0.15, -0.05, 0.10, -0.10, 0.0, 0.10, -0.10], device=dev),
        ),
        dim=0,
    )
    fk_goal = kin.forward(q_goal)
    limits = MotionLimitSpec(
        robot.velocity_limit_rad_s, robot.acceleration_limit_rad_s2
    )
    case = MotionCase(
        case_id="curobo_multi_env_pose",
        robot_id="franka",
        track="reaching",
        stratum="interior",
        seed=42,
        batch_size=2,
        num_goals=1,
        start_qpos=q0,
        start_qvel=torch.zeros_like(q0),
        goal_modalities=("pose",),
        goal_qpos=q_goal.unsqueeze(1),
        goal_position=fk_goal.tcp_position.unsqueeze(1),
        goal_quaternion=fk_goal.tcp_quaternion.unsqueeze(1),
        goal_stop_required=(True,),
        reachable=torch.tensor([True, True], device=dev),
        limits=limits,
    )
    ctx = PlannerContext(robot=robot, device=dev, control_dt_s=robot.control_dt_s)
    curobo = create_offline_planner(
        MethodSpec(id="curobo", adapter="curobo", mode="offline"), ctx
    )
    try:
        out = curobo.plan(case)
        res = evaluate_offline_output(case, out, robot, method_id="curobo")
    finally:
        curobo.close()

    assert len(res) == 2
    for idx_r, r in enumerate(res):
        assert r.goals_reached, (
            f"env {idx_r} failed EEF_MOVE pose goal: pos_err={r.final_pos_err_mm} mm, "
            f"rot_err={r.final_rot_err_deg} deg, reason={r.failure_reason}"
        )
        assert r.success, f"env {idx_r} failed verdict: {r.failure_reason}"


def test_swept_collision_is_invariant_to_coarse_vs_dense_segment_sampling() -> None:
    """Regression (#2): 1-segment vs 96-segment vs 250-segment sweeps over a 10 mm sphere agree."""
    robot = resolve_benchmark_robot("franka")
    kin = robot.kinematics()
    q_start = kin.lower + 0.12 * (kin.upper - kin.lower)
    q_end = kin.lower + 0.88 * (kin.upper - kin.lower)
    q_mid = 0.5 * (q_start + q_end)
    fk_mid = kin.forward(q_mid.unsqueeze(0))
    # Place a 10 mm sphere directly on the midpoint TCP position
    mid_tcp = fk_mid.tcp_position[0]
    scene = SceneSpec(
        scene_id="small_sphere_midpoint",
        primitives=(
            PrimitiveObstacle(
                "tiny_ball",
                "sphere",
                (float(mid_tcp[0]), float(mid_tcp[1]), float(mid_tcp[2])),
                (0.010,),
            ),
        ),
        attached_spheres=(AttachedSphere(-1, (0.0, 0.0, 0.0), 0.025),),
    )

    clearances: list[float] = []
    for num_segs in (1, 96, 250):
        alphas = torch.linspace(0.0, 1.0, num_segs + 1).unsqueeze(-1)
        path = (
            q_start.unsqueeze(0) + alphas * (q_end - q_start).unsqueeze(0)
        ).unsqueeze(0)
        res = evaluate_trajectory_collisions(
            kin, path, torch.tensor([num_segs + 1]), scene=scene
        )
        assert res.min_env_clearance_m is not None
        c_mm = float(res.min_env_clearance_m[0].item() * 1e3)
        clearances.append(c_mm)
        assert c_mm <= -30.0, f"num_segs={num_segs} missed collision: {c_mm} mm"

    assert abs(clearances[0] - clearances[2]) < 5.0


def test_evaluator_catches_trapezoidal_velocity_oscillation_start_teleport_and_zero_dt_tail() -> (
    None
):
    """Regressions (#3, #4, #9, #10): velocity-diff acceleration, start-state check, dt=0 hold collapse, and null env rate."""
    from embodichain.extensions.benchmarks.motion_generation import (
        MethodSpec,
        OnlineRolloutTrace,
        evaluate_online_trace,
        summarize_method_outcomes,
    )

    robot = resolve_benchmark_robot("piper")
    kin = robot.kinematics()
    q0 = (0.5 * (kin.lower + kin.upper)).unsqueeze(0)
    q_goal = (q0 + 0.15).clamp(kin.lower.unsqueeze(0), kin.upper.unsqueeze(0))
    fk_goal = kin.forward(q_goal)
    limits = MotionLimitSpec(
        robot.velocity_limit_rad_s, robot.acceleration_limit_rad_s2
    )

    case = MotionCase(
        case_id="auditor_hardening",
        robot_id="piper",
        track="reaching",
        stratum="interior",
        seed=99,
        batch_size=1,
        num_goals=1,
        start_qpos=q0,
        start_qvel=torch.zeros_like(q0),
        goal_modalities=("joint",),
        goal_qpos=q_goal.unsqueeze(1),
        goal_position=fk_goal.tcp_position.unsqueeze(1),
        goal_quaternion=fk_goal.tcp_quaternion.unsqueeze(1),
        goal_stop_required=(True,),
        reachable=torch.tensor([True]),
        limits=limits,
    )

    # (#4) Teleporting 1-frame offline output straight to goal_q must fail with start_state_mismatch
    teleport_out = OfflinePlanOutput(
        positions=q_goal.unsqueeze(1),
        time_deltas=torch.zeros((1, 1)),
        valid_steps=torch.tensor([1]),
        reported_success=torch.tensor([True]),
    )
    (res_tp,) = evaluate_offline_output(case, teleport_out, robot, method_id="tp")
    assert not res_tp.success
    assert res_tp.failure_reason == "start_state_mismatch"

    # (#3) Online trapezoidal oscillation v = [0, 1, 0, 1, 0, 1, 0] at dt=0.05 -> dv/dt = 20 rad/s^2 > 4 rad/s^2
    vels = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0]
    qs = [q0[0]]
    vs = [torch.zeros_like(q0[0])]
    for i in range(1, len(vels)):
        v_prev = vels[i - 1]
        v_cur = vels[i]
        dq_step = 0.5 * 0.05 * (v_prev + v_cur)
        qs.append(qs[-1] + dq_step)
        vs.append(torch.full_like(q0[0], v_cur))
    osc_pos = torch.stack(qs, dim=0).unsqueeze(0)
    osc_vel = torch.stack(vs, dim=0).unsqueeze(0)
    osc_dt = torch.tensor([[0.0, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05]])
    osc_trace = OnlineRolloutTrace(
        positions=osc_pos,
        velocities=osc_vel,
        time_deltas=osc_dt,
        valid_steps=torch.tensor([7]),
        reported_success=torch.tensor([True]),
        reported_unreachable=torch.tensor([False]),
        first_completion_step=torch.tensor([6]),
        step_latencies_ms=(1.0,) * 6,
    )
    (res_osc,) = evaluate_online_trace(case, osc_trace, robot, method_id="osc")
    assert not res_osc.success
    assert res_osc.failure_reason == "acceleration_limit"
    assert res_osc.max_acc_ratio is not None and res_osc.max_acc_ratio >= 4.9

    # (#9) Appending a trailing dt=0 duplicate frame without velocities must NOT fake final_speed=0
    two_pt = torch.stack((q0[0], q_goal[0], q_goal[0]), dim=0).unsqueeze(0)
    two_dt = torch.tensor(
        [[0.0, 1.0, 0.0]]
    )  # true terminal speed is 0.15 rad/s > 0.05 rad/s
    dup_out = OfflinePlanOutput(
        positions=two_pt,
        velocities=None,
        time_deltas=two_dt,
        valid_steps=torch.tensor([3]),
        reported_success=torch.tensor([True]),
    )
    (res_dup,) = evaluate_offline_output(case, dup_out, robot, method_id="dup")
    assert not res_dup.success
    assert res_dup.final_speed_rad_s >= 0.149

    # (#10) Scene-free outcomes report env_collision_free_rate=None rather than 1.0
    summary = summarize_method_outcomes(
        "s",
        "piper",
        MethodSpec(id="dup", adapter="toppra", mode="offline"),
        [res_dup],
    )
    assert summary.env_checked_rows == 0
    assert summary.env_collision_free_rate is None


def test_w1_time_feasibility_non_degenerate_ur5_corpus_tamper_and_protocol_diff(
    tmp_path: Path,
) -> None:
    """Regressions (#5, #6, #7, #8, #13): W1 horizon feasibility, UR5 non-degeneracy, manifest tamper, protocol match, global latency P50."""
    import json
    from dataclasses import replace

    from embodichain.extensions.benchmarks.motion_generation import (
        MethodSpec,
        compare_reports,
        ensure_suite_corpus,
        generate_suite_cases,
        load_corpus,
        load_suite,
        run_benchmark,
        summarize_method_outcomes,
    )

    # (#6) W1 smoke & standard joint tasks must all be kinodynamically achievable within online_max_steps_per_goal
    w1 = resolve_benchmark_robot("w1_left")
    v_w1 = torch.tensor(w1.velocity_limit_rad_s, dtype=torch.float32)
    a_w1 = torch.tensor(w1.acceleration_limit_rad_s2, dtype=torch.float32)
    for w1_suite_name in ("w1_left_smoke", "w1_left_standard"):
        w1_suite = load_suite(w1_suite_name)[0]
        budget_s = w1_suite.online_max_steps_per_goal * w1.control_dt_s
        for case in generate_suite_cases(w1_suite):
            if not bool(case.reachable.all().item()):
                continue
            prev = case.start_qpos
            total_min_s = torch.zeros((case.batch_size,), dtype=torch.float32)
            for k_i in range(case.num_goals):
                dq = (case.goal_qpos[:, k_i] - prev).abs()
                t_seg = ((dq / v_w1) + (v_w1 / a_w1)).amax(dim=-1)
                total_min_s = total_min_s + t_seg
                prev = case.goal_qpos[:, k_i]
            assert bool(
                (total_min_s <= (budget_s * case.num_goals) * 0.90).all().item()
            ), f"{w1_suite_name} {case.case_id} exceeds budget {budget_s}s: {total_min_s.max().item()}s"

    # (#7) UR5 standard near_limit and all non-hold tracks never produce degenerate goal == start rows
    ur5_std = load_suite("ur5_standard")[0]
    for case in generate_suite_cases(ur5_std):
        if not bool(case.reachable.all().item()) or case.stratum == "start_at_goal":
            continue
        disp = (case.goal_qpos[:, 0] - case.start_qpos).abs().amax(dim=-1)
        assert bool(
            (disp >= 0.049).all().item()
        ), f"Degenerate row in {case.case_id}: min disp={disp.min().item()}"

    # (#8) Tampering with manifest.json tolerance metadata must fail load_corpus SHA-256 verification
    p_suite = load_suite("piper_smoke")[0]
    _, _, cdir = ensure_suite_corpus(p_suite, tmp_path / "corpora")
    m_path = cdir / "manifest.json"
    m_data = json.loads(m_path.read_text(encoding="utf-8"))
    m_data["cases"][0]["tolerances"]["joint_rad"] = 0.5
    m_path.write_text(json.dumps(m_data, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_corpus(cdir)

    # (#5) Different online_max_steps_per_goal on identical corpus flags protocol_match=False, comparable=False
    s_base = replace(load_suite("franka_smoke")[0], warmup_cases=0)
    s_short = replace(s_base, online_max_steps_per_goal=1)
    rep_a = run_benchmark(
        [s_base],
        corpus_root=tmp_path / "proto_c",
        modes=("online",),
        methods=("dls_servo",),
        tracks=("reaching",),
    )
    rep_b = run_benchmark(
        [s_short],
        corpus_root=tmp_path / "proto_c",
        modes=("online",),
        methods=("dls_servo",),
        tracks=("reaching",),
    )
    cmp_res = compare_reports(rep_b.to_summary_dict(), rep_a.to_summary_dict())
    assert cmp_res["deltas"][0]["corpus_match"] is True
    assert cmp_res["deltas"][0]["protocol_match"] is False
    assert cmp_res["deltas"][0]["comparable"] is False
    assert cmp_res["all_comparable"] is False

    # (#13) Global step quantile uses all control steps rather than unweighted mean of per-batch medians
    dummy_out = rep_a.outcomes[0]
    sum_lat = summarize_method_outcomes(
        "franka_smoke",
        "franka",
        MethodSpec(id="dls_servo", adapter="dls_servo", mode="online"),
        [dummy_out],
        all_step_latencies_ms=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 9.0],
    )
    assert sum_lat.mean_step_p50_ms == pytest.approx(1.0)


def test_round2_long_tool_off_midpoint_swept_collision_invariance() -> None:
    """Round-2 (#2): 140 mm attached tool sphere sweeping through an off-midpoint 10 mm obstacle agrees across 1..512 segments."""
    from embodichain.extensions.benchmarks.motion_generation.collision import (
        sweep_segments_collision_free,
    )

    robot = resolve_benchmark_robot("franka")
    kin = robot.kinematics()
    q_start = kin.lower + 0.15 * (kin.upper - kin.lower)
    q_end = kin.lower + 0.85 * (kin.upper - kin.lower)
    # Off-midpoint alpha = 0.37 so power-of-two midpoint samples never land directly on it
    q_hit = q_start + 0.37 * (q_end - q_start)
    fk_hit = kin.forward(q_hit.unsqueeze(0))
    tool_offset_local = torch.tensor([0.0, 0.0, 0.140], dtype=torch.float32)
    tool_world = fk_hit.tcp_position[0] + torch.matmul(
        fk_hit.tcp_matrix[0, :3, :3], tool_offset_local
    )
    scene = SceneSpec(
        scene_id="long_tool_off_midpoint",
        primitives=(
            PrimitiveObstacle(
                "tiny_obs",
                "sphere",
                (
                    float(tool_world[0]),
                    float(tool_world[1]),
                    float(tool_world[2]),
                ),
                (0.010,),
            ),
        ),
        attached_spheres=(AttachedSphere(-1, (0.0, 0.0, 0.140), 0.005),),
    )

    assert not bool(
        sweep_segments_collision_free(
            kin,
            q_start.unsqueeze(0),
            q_end.unsqueeze(0),
            scene=scene,
            min_clearance_m=0.0,
        )[0].item()
    )

    clearances_mm: list[float] = []
    for num_segs in (1, 96, 250, 512):
        alphas = torch.linspace(0.0, 1.0, num_segs + 1).unsqueeze(-1)
        interp = q_start.unsqueeze(0) + alphas * (q_end - q_start).unsqueeze(0)
        # Append 1-second stationary tail just like the adversarial probe
        path = torch.cat((interp, q_end.unsqueeze(0)), dim=0).unsqueeze(0)
        res = evaluate_trajectory_collisions(
            kin, path, torch.tensor([path.shape[1]]), scene=scene
        )
        assert res.min_env_clearance_m is not None
        c_mm = float(res.min_env_clearance_m[0].item() * 1e3)
        clearances_mm.append(c_mm)
        assert c_mm <= -12.5, f"num_segs={num_segs} missed tool collision: {c_mm} mm"

    assert max(clearances_mm) - min(clearances_mm) < 2.5


def test_round2_kinodynamic_reachability_batch_shape_and_offline_start_qvel() -> None:
    """Round-2 (#3, #5, #6): 2-frame rest-to-rest jump, truncated batch rows, and offline start_qvel."""
    robot = resolve_benchmark_robot("piper")
    kin = robot.kinematics()
    q0 = (0.5 * (kin.lower + kin.upper)).unsqueeze(0)
    q_goal = (q0 + 0.15).clamp(kin.lower.unsqueeze(0), kin.upper.unsqueeze(0))
    fk_goal = kin.forward(q_goal)
    limits = MotionLimitSpec(
        robot.velocity_limit_rad_s, robot.acceleration_limit_rad_s2
    )
    case = MotionCase(
        case_id="r2_kino",
        robot_id="piper",
        track="reaching",
        stratum="interior",
        seed=101,
        batch_size=1,
        num_goals=1,
        start_qpos=q0,
        start_qvel=torch.zeros_like(q0),
        goal_modalities=("joint",),
        goal_qpos=q_goal.unsqueeze(1),
        goal_position=fk_goal.tcp_position.unsqueeze(1),
        goal_quaternion=fk_goal.tcp_quaternion.unsqueeze(1),
        goal_stop_required=(True,),
        reachable=torch.tensor([True]),
        limits=limits,
    )

    # (#3) 2-frame dt=0.1s, dq=0.15 rad with v0=v1=0 requires a >= 60 rad/s^2 (15x over 4 rad/s^2)
    impossible_2frame = OfflinePlanOutput(
        positions=torch.stack((q0[0], q_goal[0]), dim=0).unsqueeze(0),
        velocities=torch.zeros((1, 2, robot.dof)),
        time_deltas=torch.tensor([[0.0, 0.1]]),
        valid_steps=torch.tensor([2]),
        reported_success=torch.tensor([True]),
    )
    (res_imp,) = evaluate_offline_output(
        case, impossible_2frame, robot, method_id="imp2"
    )
    assert not res_imp.success
    assert res_imp.failure_reason == "acceleration_limit"
    assert res_imp.max_acc_ratio is not None and res_imp.max_acc_ratio >= 14.9

    # Valid bang-bang rest-to-rest displacement dq = 0.0095 <= 4.0 * 0.1^2 / 4 = 0.0100 rad passes
    q_small = q0 + 0.0095
    fk_small = kin.forward(q_small)
    small_case = MotionCase(
        case_id="r2_kino_ok",
        robot_id="piper",
        track="reaching",
        stratum="interior",
        seed=102,
        batch_size=1,
        num_goals=1,
        start_qpos=q0,
        start_qvel=torch.zeros_like(q0),
        goal_modalities=("joint",),
        goal_qpos=q_small.unsqueeze(1),
        goal_position=fk_small.tcp_position.unsqueeze(1),
        goal_quaternion=fk_small.tcp_quaternion.unsqueeze(1),
        goal_stop_required=(True,),
        reachable=torch.tensor([True]),
        limits=limits,
    )
    feasible_2frame = OfflinePlanOutput(
        positions=torch.stack((q0[0], q_small[0]), dim=0).unsqueeze(0),
        velocities=torch.zeros((1, 2, robot.dof)),
        time_deltas=torch.tensor([[0.0, 0.1]]),
        valid_steps=torch.tensor([2]),
        reported_success=torch.tensor([True]),
    )
    (res_feas,) = evaluate_offline_output(
        small_case, feasible_2frame, robot, method_id="feas2"
    )
    assert res_feas.limits_satisfied is True
    assert res_feas.success is True

    # (#6a) Timed offline trajectory borrowing v0=1.0 rad/s when case.start_qvel == 0 fails start_state_mismatch
    v_borrow = torch.zeros((1, 2, robot.dof))
    v_borrow[:, 0, :] = 1.0
    borrowed_vel_out = OfflinePlanOutput(
        positions=torch.stack((q0[0], q_goal[0]), dim=0).unsqueeze(0),
        velocities=v_borrow,
        time_deltas=torch.tensor([[0.0, 0.3]]),
        valid_steps=torch.tensor([2]),
        reported_success=torch.tensor([True]),
    )
    (res_borrow,) = evaluate_offline_output(
        case, borrowed_vel_out, robot, method_id="borrow_v"
    )
    assert not res_borrow.success
    assert res_borrow.failure_reason == "start_state_mismatch"

    # (#6b) Timed offline trajectory omitting velocities cannot exceed 0.5 * a_max * dt0^2 on segment 0 from rest
    no_vel_jump_out = OfflinePlanOutput(
        positions=torch.stack((q0[0], q_goal[0], q_goal[0]), dim=0).unsqueeze(0),
        velocities=None,
        time_deltas=torch.tensor([[0.0, 0.2, 0.5]]),
        valid_steps=torch.tensor([3]),
        reported_success=torch.tensor([True]),
    )
    (res_nov,) = evaluate_offline_output(
        case, no_vel_jump_out, robot, method_id="no_vel_jump"
    )
    assert not res_nov.success
    assert res_nov.failure_reason == "acceleration_limit"

    # (#5) Returning 1 row for a 2-row case must raise ValueError instead of shrinking the denominator
    two_row_case = MotionCase(
        case_id="r2_batch2",
        robot_id="piper",
        track="reaching",
        stratum="interior",
        seed=103,
        batch_size=2,
        num_goals=1,
        start_qpos=q0.repeat(2, 1),
        start_qvel=torch.zeros((2, robot.dof)),
        goal_modalities=("joint",),
        goal_qpos=q_small.unsqueeze(1).repeat(2, 1, 1),
        goal_position=fk_small.tcp_position.unsqueeze(1).repeat(2, 1, 1),
        goal_quaternion=fk_small.tcp_quaternion.unsqueeze(1).repeat(2, 1, 1),
        goal_stop_required=(True,),
        reachable=torch.tensor([True, True]),
        limits=limits,
    )
    with pytest.raises(ValueError, match="positions must have shape"):
        evaluate_offline_output(
            two_row_case, feasible_2frame, robot, method_id="short_batch"
        )


def test_round2_protocol_orthogonality_clearance_tolerances_asset_free_load_and_case_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Round-2 (#1, #4, #10, #11): mode-orthogonal protocol digests, elevated clearances, asset-free load_suite, unique unreachable IDs."""
    from dataclasses import replace

    import embodichain.extensions.benchmarks.motion_generation.robots as robots_mod
    from embodichain.extensions.benchmarks.motion_generation import (
        ToleranceSpec,
        generate_suite_cases,
        load_suite,
        method_execution_protocol_sha256,
    )
    from embodichain.extensions.benchmarks.motion_generation.collision import (
        evaluate_config_clearances,
        sweep_segments_collision_free,
    )

    # (#10) load_suite and default_methods_for_robot must NOT resolve URDF assets
    def _boom_locator(locator: str) -> Path:
        raise FileNotFoundError(f"Simulated offline missing asset: {locator}")

    with monkeypatch.context() as mp:
        mp.setattr(robots_mod, "_resolve_asset_locator", _boom_locator)
        for s_name in ("franka_smoke", "w1_left_standard", "all_robots_smoke"):
            loaded_suites = load_suite(s_name)
            assert len(loaded_suites) >= 1

    # (#1) Offline protocol tracks offline steps_per_goal and ignores online_max_steps_per_goal
    base_suite = load_suite("franka_smoke")[0]
    nmg_off = next(m for m in base_suite.methods if m.id == "nmg_offline")
    nmg_on = next(m for m in base_suite.methods if m.id == "nmg_online")
    nmg_off_1step = replace(nmg_off, params={**nmg_off.params, "steps_per_goal": 1})
    online_1step_suite = replace(base_suite, online_max_steps_per_goal=1)

    assert method_execution_protocol_sha256(
        base_suite, nmg_off
    ) != method_execution_protocol_sha256(base_suite, nmg_off_1step)
    assert method_execution_protocol_sha256(
        base_suite, nmg_off
    ) == method_execution_protocol_sha256(online_1step_suite, nmg_off)
    assert method_execution_protocol_sha256(
        base_suite, nmg_on
    ) != method_execution_protocol_sha256(online_1step_suite, nmg_on)

    # (#4) Elevated min_self_clearance_m=0.020 m is honored across starts, goals, and swept witness paths
    for rid in ("ur5", "franka"):
        strict_tol = ToleranceSpec(min_self_clearance_m=0.020)
        strict_suite = SuiteSpec(
            name=f"{rid}_strict_clr",
            robot_id=rid,
            seed=2026,
            tolerances=strict_tol,
            tracks=(
                TrackSpec(
                    id="reaching",
                    kind="reaching",
                    batch_size=8,
                    modalities=("joint",),
                    strata=("interior", "near_limit"),
                ),
                TrackSpec(
                    id="hold_stability",
                    kind="hold_stability",
                    batch_size=4,
                    modalities=("joint",),
                    strata=("start_at_goal",),
                    modes=("online",),
                ),
                TrackSpec(
                    id="unreachable",
                    kind="unreachable",
                    batch_size=4,
                    modalities=("mixed", "orientation", "pose", "position"),
                ),
            ),
        )
        gen_cases = generate_suite_cases(strict_suite)
        # (#11) Verify unreachable case_ids are all unique across mixed/orientation/pose/position
        cids = [c.case_id for c in gen_cases]
        assert len(cids) == len(set(cids)), f"Duplicate case_ids: {cids}"

        kin = resolve_benchmark_robot(rid).kinematics()
        for c in gen_cases:
            sc_start, _ = evaluate_config_clearances(kin, c.start_qpos)
            assert bool(
                (sc_start >= 0.020).all().item()
            ), f"{rid} {c.case_id} start violated 20mm self clearance: {sc_start.min().item()}"
            if bool(c.reachable.all().item()):
                sc_goal, _ = evaluate_config_clearances(kin, c.goal_qpos[:, 0])
                assert bool((sc_goal >= 0.020).all().item())
                if c.stratum != "start_at_goal":
                    assert bool(
                        sweep_segments_collision_free(
                            kin,
                            c.start_qpos,
                            c.goal_qpos[:, 0],
                            min_clearance_m=0.020,
                        )
                        .all()
                        .item()
                    )


def test_path_params_export_and_nested_tolerance_scene_configclass_methods(
    tmp_path: Path,
) -> None:
    """Verify Path values in MethodSpec.params serialize cleanly to summary.json and nested specs expose @configclass APIs."""
    from dataclasses import MISSING

    from embodichain.extensions.benchmarks.motion_generation import (
        summarize_method_outcomes,
        write_benchmark_artifacts,
    )

    loaded = load_suite("piper_smoke")[0]
    # ToleranceSpec loaded from YAML supports validate(), to_dict(), and replace()
    loaded.tolerances.validate()
    tol_dict = loaded.tolerances.to_dict()
    assert tol_dict["joint_rad"] == pytest.approx(0.01)
    tighter_tol = loaded.tolerances.replace(joint_rad=0.005)
    assert tighter_tol.joint_rad == pytest.approx(0.005)
    assert loaded.tolerances.joint_rad == pytest.approx(0.01)

    # SceneSpec supports MISSING sentinel + validate(), to_dict(), and replace()
    incomplete_scene = SceneSpec()
    assert incomplete_scene.scene_id is MISSING
    with pytest.raises(TypeError):
        incomplete_scene.validate()

    scene = SceneSpec(
        scene_id="cfg_scene",
        primitives=(PrimitiveObstacle("ball", "sphere", (0.3, 0.0, 0.2), (0.04,)),),
    )
    scene.validate()
    assert scene.to_dict()["scene_id"] == "cfg_scene"
    renamed_scene = scene.replace(scene_id="cfg_scene_v2")
    assert renamed_scene.scene_id == "cfg_scene_v2"
    assert scene.scene_id == "cfg_scene"

    # MethodSpec with raw pathlib.Path in params exports summary.json without TypeError
    bundle_dir = tmp_path / "custom_bundle_dir"
    spec_with_path = MethodSpec(
        id="nmg_offline",
        adapter="nmg_offline",
        mode="offline",
        params={"bundle_path": bundle_dir, "steps_per_goal": 40},
    )
    summary = summarize_method_outcomes(
        "piper_smoke",
        "piper",
        spec_with_path,
        (),
        available=False,
        unavailable_reason="synthetic path serialization test",
    )
    assert summary.params["bundle_path"] == str(bundle_dir)

    suite = SuiteSpec(
        name="path_export_suite",
        robot_id="piper",
        seed=7,
        warmup_cases=0,
        tolerances=tighter_tol,
        tracks=(
            TrackSpec(
                id="reaching",
                kind="reaching",
                batch_size=2,
                modalities=("joint",),
                modes=("offline",),
                scene=scene,
            ),
        ),
        methods=(
            MethodSpec(
                id="toppra",
                adapter="toppra",
                mode="offline",
                role="baseline",
                params={"custom_log_path": tmp_path / "toppra_trace"},
            ),
        ),
    )
    suite.validate()
    out_dir = tmp_path / "exported_report"
    rep = run_benchmark(
        [suite],
        device="cpu",
        corpus_root=tmp_path / "corpora",
        output_dir=out_dir,
    )
    write_benchmark_artifacts(rep, out_dir / "copy")
    exported_json = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert exported_json["summaries"][0]["params"]["custom_log_path"] == str(
        tmp_path / "toppra_trace"
    )


def test_curobo_sphere_cache_isolation_and_protocol_comparability(
    tmp_path: Path,
) -> None:
    """Warm legacy/auto-fit caches must never override bundled spheres, and protocol digests must distinguish sphere sources."""
    import importlib.util
    from types import SimpleNamespace
    import yaml

    from embodichain.extensions.benchmarks.motion_generation import (
        BenchmarkReport,
        compare_reports,
        load_suite,
        method_execution_protocol_sha256,
        summarize_method_outcomes,
    )
    from embodichain.extensions.benchmarks.motion_generation.planners.curobo import (
        _get_curobo_sphere_catalog,
        _resolve_curobo_cache_and_spheres,
        _seed_precalibrated_curobo_yaml,
    )

    # 1. Execution protocol digest is invariant to cache_dir, but changes whenever sphere geometry source changes.
    (suite,) = load_suite("franka_smoke")
    spec_default = MethodSpec(id="curobo", adapter="curobo", mode="offline")
    spec_alt_cache = MethodSpec(
        id="curobo",
        adapter="curobo",
        mode="offline",
        params={"cache_dir": str(tmp_path / "alt_cache")},
    )
    spec_autofit = MethodSpec(
        id="curobo",
        adapter="curobo",
        mode="offline",
        params={"use_precalibrated_spheres": False},
    )
    spec_forced = MethodSpec(
        id="curobo",
        adapter="curobo",
        mode="offline",
        params={"auto_gen_force": True},
    )

    sha_default = method_execution_protocol_sha256(suite, spec_default)
    sha_alt_cache = method_execution_protocol_sha256(suite, spec_alt_cache)
    sha_autofit = method_execution_protocol_sha256(suite, spec_autofit)
    sha_forced = method_execution_protocol_sha256(suite, spec_forced)

    assert sha_default == sha_alt_cache
    assert sha_default != sha_autofit
    assert sha_default != sha_forced

    rep_bundled = BenchmarkReport(
        schema_version=1,
        suite_names=(suite.name,),
        device="cpu",
        corpus_digests={suite.name: "c1"},
        summaries=(
            summarize_method_outcomes(
                suite.name,
                suite.robot_id,
                spec_default,
                (),
                corpus_sha256="c1",
                execution_protocol_sha256=sha_default,
            ),
        ),
        outcomes=(),
    )
    rep_autofit = BenchmarkReport(
        schema_version=1,
        suite_names=(suite.name,),
        device="cpu",
        corpus_digests={suite.name: "c1"},
        summaries=(
            summarize_method_outcomes(
                suite.name,
                suite.robot_id,
                spec_autofit,
                (),
                corpus_sha256="c1",
                execution_protocol_sha256=sha_autofit,
            ),
        ),
        outcomes=(),
    )
    cmp_res = compare_reports(
        rep_bundled.to_summary_dict(), rep_autofit.to_summary_dict()
    )
    assert cmp_res["all_comparable"] is False
    assert cmp_res["deltas"][0]["protocol_match"] is False

    # 2. Cache directory routing isolates precalibrated_<tag> from root and auto_fit caches,
    #    and tampered spheres inside precalibrated_<tag> are overwritten rather than accepted.
    catalog = _get_curobo_sphere_catalog()
    ur5_entry = catalog["entries"]["ur5"]
    urdf_file = tmp_path / "dummy_ur5.urdf"
    urdf_file.write_text(
        '<robot name="ur5"><link name="base_link"/><link name="wrist_3_link"/>'
        '<joint name="j1" type="revolute"><parent link="base_link"/><child link="wrist_3_link"/>'
        '<limit lower="-1" upper="1" effort="10" velocity="1.0"/></joint></robot>',
        encoding="utf-8",
    )

    class _FakeSimRobot:
        joint_names = ["j1"]
        active_joint_ids = [0]
        control_parts = {"arm": ["j1"]}
        _solvers = {}
        cfg = SimpleNamespace(
            fpath=str(urdf_file), init_qpos=[0.0], base_link_name="base_link"
        )

        def get_link_names(self):
            return list(ur5_entry["link_mesh_signatures"].keys())

        def get_link_vert_face(self, link_name: str):
            nv, nf, *bounds = ur5_entry["link_mesh_signatures"][link_name]
            bmin = torch.tensor(bounds[:3], dtype=torch.float32) * 1e-6
            bmax = torch.tensor(bounds[3:], dtype=torch.float32) * 1e-6
            verts = bmin.unsqueeze(0).repeat(nv, 1)
            verts[-1] = bmax
            faces = torch.zeros((nf, 3), dtype=torch.int32)
            return verts, faces

        def get_control_part_link_names(self, part: str):
            return ["wrist_3_link"]

        def get_qvel_limits(self, joint_ids=None):
            return torch.tensor([[1.0]], dtype=torch.float32)

    fake_robot = _FakeSimRobot()
    cache_root = tmp_path / "shared_cache"
    precal_dir, spheres, source = _resolve_curobo_cache_and_spheres(
        "ur5", fake_robot, {"cache_dir": str(cache_root)}
    )
    autofit_dir, spheres_af, source_af = _resolve_curobo_cache_and_spheres(
        "ur5",
        fake_robot,
        {"cache_dir": str(cache_root), "auto_gen_force": True},
    )
    assert spheres is not None
    assert source.startswith("precalibrated:")
    assert spheres_af is None and source_af == "auto_fit"
    assert precal_dir != str(cache_root)
    assert precal_dir != autofit_dir

    # Pre-populate both legacy root cache and precal_dir with stale spheres; verify _seed_precalibrated_curobo_yaml overwrites tampered YAML.
    if importlib.util.find_spec("curobo") is not None:
        fake_auto = SimpleNamespace(
            cache_dir=precal_dir,
            force=False,
            collision_sphere_buffer=0.0,
        )
        fake_planner = SimpleNamespace(
            robot=fake_robot,
            cfg=SimpleNamespace(
                auto_gen=fake_auto,
                max_velocity=[1.0],
                max_acceleration=[2.0],
            ),
            _robot_yaml_cache_key=lambda *args: "fixed_key",
        )
        for d in (cache_root, Path(autofit_dir), Path(precal_dir)):
            d.mkdir(parents=True, exist_ok=True)
            (d / "fixed_key.motion.urdf").write_text(
                "<robot name='stale'/>", encoding="utf-8"
            )
            (d / "fixed_key.yml").write_text(
                yaml.dump(
                    {
                        "robot_cfg": {
                            "kinematics": {
                                "collision_spheres": {
                                    "base_link": [
                                        {"center": [9.0, 9.0, 9.0], "radius": 9.0}
                                    ]
                                }
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
        assert _seed_precalibrated_curobo_yaml(fake_planner, spheres) is True
        loaded = yaml.safe_load(
            (Path(precal_dir) / "fixed_key.yml").read_text(encoding="utf-8")
        )
        assert loaded["robot_cfg"]["kinematics"]["collision_spheres"] == spheres
        # Legacy root and auto_fit caches remain untouched and isolated
        autofit_loaded = yaml.safe_load(
            (Path(autofit_dir) / "fixed_key.yml").read_text(encoding="utf-8")
        )
        assert autofit_loaded["robot_cfg"]["kinematics"]["collision_spheres"] != spheres


def test_docking_5mm_vs_passthrough_10mm_and_precision_tiers() -> None:
    tol = ToleranceSpec()
    assert tol.position_m == 0.005
    assert tol.orientation_rad == 0.05
    assert tol.stop_velocity_rad_s == 0.025
    assert tol.pass_through_position_m == 0.010
    assert tol.pass_through_orientation_rad == 0.10

    robot = resolve_benchmark_robot("franka")
    kin = robot.kinematics()
    q0 = torch.tensor([[0.0, -0.4, 0.0, -1.9, 0.0, 1.5, 0.7]], dtype=torch.float32)
    q1 = q0 + torch.tensor([[0.08, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    q2 = q0 + torch.tensor([[0.16, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    fk1 = kin.forward(q1)
    fk2 = kin.forward(q2)
    limits = MotionLimitSpec(
        robot.velocity_limit_rad_s, robot.acceleration_limit_rad_s2
    )

    # Goal 0 is pass-through (stop_required=False): offset waypoint by 7.5 mm (passes 10mm pass-through, would fail 5mm docking)
    # Goal 1 is terminal stop (stop_required=True): exact arrival (0 mm) -> overall case succeeds & hits tier_2mm_rate!
    g0_pos_shifted = fk1.tcp_position + torch.tensor(
        [[0.0075, 0.0, 0.0]], dtype=torch.float32
    )
    case = MotionCase(
        case_id="pt_vs_dock",
        robot_id="franka",
        track="multi_waypoint",
        stratum="interior",
        seed=77,
        batch_size=1,
        num_goals=2,
        start_qpos=q0,
        start_qvel=torch.zeros_like(q0),
        goal_modalities=("position", "pose"),
        goal_qpos=torch.stack((q1, q2), dim=1),
        goal_position=torch.stack((g0_pos_shifted, fk2.tcp_position), dim=1),
        goal_quaternion=torch.stack((fk1.tcp_quaternion, fk2.tcp_quaternion), dim=1),
        goal_stop_required=(False, True),
        reachable=torch.tensor([True]),
        limits=limits,
    )
    # Smooth slow 3-step trajectory through q0 -> q1 -> q2 -> q2
    out = OfflinePlanOutput(
        positions=torch.stack((q0, q1, q2, q2), dim=1),
        velocities=torch.stack(
            (
                torch.zeros_like(q0),
                (q1 - q0) / 1.0,
                torch.zeros_like(q0),
                torch.zeros_like(q0),
            ),
            dim=1,
        ),
        time_deltas=torch.tensor([[0.0, 1.0, 1.0, 0.5]]),
        valid_steps=torch.tensor([4]),
        reported_success=torch.tensor([True]),
    )
    outcomes = evaluate_offline_output(case, out, robot, method_id="cand")
    assert outcomes[0].success
    assert outcomes[0].goals_reached

    from embodichain.extensions.benchmarks.motion_generation.reporting import (
        summarize_method_outcomes,
    )

    summary = summarize_method_outcomes(
        "franka_test",
        "franka",
        MethodSpec(id="cand", adapter="nmg_offline", mode="offline"),
        outcomes,
    )
    assert summary.tier_10mm_rate == 1.0
    assert summary.tier_5mm_rate == 1.0
    assert summary.tier_2mm_rate == 1.0
