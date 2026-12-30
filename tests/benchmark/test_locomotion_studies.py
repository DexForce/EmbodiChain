# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0
# ----------------------------------------------------------------------------
"""Validate comparison membership, reproducible controls and measurement rules."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from scripts.benchmark.rl.diff_locomotion.config import (
    load_algorithm_config,
    load_suite_config,
    load_variant,
    resolve_train_defaults,
)
from scripts.benchmark.rl.diff_locomotion.envs.robots import resolve_asset_path
from scripts.benchmark.rl.diff_locomotion.evaluation.scoring import (
    normalized_auc,
    summarize_learning_curve,
)
from scripts.benchmark.rl.diff_locomotion.experiments import plan
from scripts.benchmark.rl.diff_locomotion.experiments.compare import (
    curve_metrics,
    paired_difference,
    summarize,
)
from scripts.benchmark.rl.diff_locomotion.experiments.fit_stats import (
    FitObservation,
    fit_metrics,
    probe_summary,
)
from scripts.benchmark.rl.diff_locomotion.experiments.records import load_run
from scripts.benchmark.rl.diff_locomotion.experiments.sensitivity import (
    paired_sensitivity,
)
from scripts.benchmark.rl.diff_locomotion.experiments.window_stats import (
    read_windows,
    window_summary,
)
from scripts.benchmark.rl.diff_locomotion.runners import isaac_ppo
from scripts.benchmark.rl.diff_locomotion.runners.options import parse_args


def test_task_manifest_accepts_existing_custom_files_and_rejects_duplicates(
    tmp_path: Path,
) -> None:
    """Keep complete user-supplied maps intact and resolve task names once."""
    from scripts.benchmark.rl.diff_locomotion.config import load_task_configs

    config = tmp_path / "custom.yaml"
    config.write_text("tasks: {demo: {physics_dt: 0.02}}\n")
    assert load_task_configs(config)["tasks"] == {"demo": {"physics_dt": 0.02}}
    config.write_text("tasks: [h1_flat, h1_flat]\n")
    with pytest.raises(ValueError, match="duplicate"):
        load_task_configs(config)
    config.write_text("tasks: [no_such_task]\n")
    with pytest.raises(KeyError, match="no_such_task"):
        load_task_configs(config)
    config.write_text("tasks: [h1_flat]\n")
    first = load_task_configs(config)["tasks"]["h1_flat"]
    first["policy_hidden"].clear()
    assert load_task_configs(config)["tasks"]["h1_flat"]["policy_hidden"] == [128] * 3


def test_shared_runs_keep_logical_task_labels() -> None:
    """Aliases must reuse the physical run while pairing the logical task."""
    main = plan.comparison("main")
    assert len(main) == 7 * 5 * 4
    assert len(set(main.values())) == len(main)
    tuned = plan.comparison("tuned")
    assert tuned["h1_flat", 23, "tuned"] == main["h1_flat", 23, "robust"]
    assert tuned["go2_flat_implicit", 23, "tuned"].arm == "natural40"
    anchor = plan.comparison("explicit", task="go2_flat")["go2_flat", 11, "isaac_lab"]
    assert anchor == plan.comparison("ref")["go2_flat_implicit", 11, "isaac_lab"]
    assert anchor.suite == "spec_v1_0"
    assert (
        plan.comparison("pilot")["h1_rough", 37, "std"]
        == plan.comparison("explore")["h1_rough", 37, "std"]
    )
    with pytest.raises(ValueError):
        plan.comparison("main", arms=["unknown"])


def test_sdk_comparison_preserves_training_settings(tmp_path: Path) -> None:
    """The SDK controls use independent folders and the original training budget."""
    main = plan.comparison("main")
    cells = plan.comparison("shac_sdk")
    assert len(cells) == 7 * 3 * 4
    assert len({r.folder(tmp_path) for r in cells.values()}) == len(cells)
    assert set(cells.values()).isdisjoint(main.values())
    reference = main["g1_37dof_rough", 37, "cg_shac"]
    for arm in ("sdk_reference", "small_heads", "target_critic", "small_heads_target"):
        trial = cells[reference.task, reference.seed, arm]
        before, after = [
            vars(parse_args(r.command(tmp_path)[3:])) for r in (reference, trial)
        ]
        for key in ("algo_config", "run_name", "variant"):
            before.pop(key)
            after.pop(key)
        assert after == before


def test_step_limit_changes_only_backward_clipping(tmp_path: Path) -> None:
    trials = list(plan.comparison("step_limit").values())
    assert len(trials) == 42
    for index in range(0, len(trials), 2):
        a, b = trials[index : index + 2]
        assert a.task == b.task and a.seed == b.seed
        assert {a.arm, b.arm} == {"n6", "fit_shac"}
        args = []
        for trial in (a, b):
            cfg = vars(parse_args(trial.command(tmp_path)[3:]))
            assert cfg.pop("variant") == trial.arm
            cfg.pop("run_name")
            assert cfg["action_adjoint_max_norm"] == 10.0
            assert cfg["nabla_steps"] == 6 and not cfg["nabla_minibatch_size"]
            args.append(cfg)
        assert args[0] == args[1]
    for value in ("0", "-1", "inf", "nan"):
        with pytest.raises(SystemExit):
            parse_args(
                [
                    "--variant",
                    "fit_shac",
                    "--task",
                    "h1_flat",
                    "--action-adjoint-max-norm",
                    value,
                ]
            )


def test_fitting_plan_has_balanced_cells_and_no_training_drift(tmp_path: Path) -> None:
    """The five actor fits have identical physics, rollout and critic settings."""
    controls = {
        "f6": (6, 0),
        "q6": (6, 16384),
        "f8": (8, 0),
        "q8": (8, 16384),
        "e8": (8, 8192),
    }
    trials = list(plan.comparison("minibatch").values())
    assert len(set(trials)) == 105
    for i in range(0, len(trials), 5):
        block = trials[i : i + 5]
        assert len({(r.task, r.seed) for r in block}) == 1
        assert {r.arm for r in block} == set(controls)
    for offset in range(5):
        assert {r.arm for r in trials[offset:25:5]} == set(controls)
    baseline = None
    for r in trials[:5]:
        args = vars(parse_args(r.command(tmp_path)[3:]))
        assert (args.pop("nabla_steps"), args.pop("nabla_minibatch_size")) == controls[
            r.arm
        ]
        assert load_variant(args.pop("variant"))["measure_fit"]
        assert args.pop("run_name") == r.name
        if baseline is None:
            baseline = args
        assert args == baseline


def test_explicit_options_and_historical_controls(tmp_path: Path) -> None:
    """Reject ambiguous choices instead of merging incompatible defaults."""
    case = parse_args(["--case", "a_raw_h1_ppo"])
    assert (case.method, case.task, case.seed) == ("ppo", "h1_flat", 11)
    assert not case.no_early_stop and case.reward_mode == "isaac_raw"
    assert len(load_suite_config("ablations")["cases"]) == 18
    settings = parse_args(
        ["--task", "h1_flat", "--variant", "n1", "--actor-lr", "0.0008"]
    )
    assert settings.nabla_steps == 1 and settings.actor_lr == 0.0008
    assert settings.no_early_stop and settings.reward_mode == "diff_smooth_v2"
    assert settings.nabla_step_rms_final == 0.015
    with pytest.raises(FileNotFoundError):
        load_algorithm_config(tmp_path / "ppo.yaml")
    with pytest.raises(ValueError):
        resolve_train_defaults(method="cg_shac", algo_config="ppo")
    for conflict in (
        ["--variant", "robust", "--algo-config", "ppo"],
        ["--variant", "q8", "--method", "cg_shac"],
        ["--suite-config", "ablations", "--method", "ppo"],
        ["--case", "a_raw_h1_ppo", "--variant", "warmonly"],
    ):
        with pytest.raises(SystemExit):
            parse_args(["--task", "h1_flat", *conflict])


def test_curve_budget_threshold_and_sample_variance() -> None:
    """Check interpolation boundaries, the third hit, and matched denominators."""
    curve = [
        dict(
            env_steps=i * 100,
            wall_sec=23 + i * 40,
            train_wall_sec=i * 40,
            eval_success=rate,
            eval_strict_success=rate / 2,
            eval_survival_rate=1.0,
        )
        for i, rate in enumerate((0.0, 0.8, 0.9, 0.8, 0.5))
    ]
    for seconds in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            curve_metrics(curve, seconds)
    scores = curve_metrics(curve)
    assert scores["auc"] == pytest.approx(68.75)
    assert scores["train_at_budget"] == 80 and scores["wall_at_budget"] == 90
    assert scores["confirmed_steps"] == 300 and scores["wall_confirmed_s"] == 143
    assert scores["early_exit_auc"] + scores["tracking_failure_auc"] == pytest.approx(
        31.25
    )
    candidate = {("h1_flat", 11): scores, ("h1_flat", 23): dict(scores, final=70)}
    summary = summarize(candidate)
    assert summary["final_sd"] == pytest.approx(10 * 2**0.5)
    other = dict(
        scores,
        auc=50,
        confirmed_steps=None,
        wall_confirmed_s=None,
        train_confirmed_s=None,
    )
    diff = paired_difference(
        candidate, {("h1_flat", 11): other, ("h1_flat", 23): scores}
    )
    assert (
        diff["joint_hits"] == 1
        and diff["auc_wins"] == 1
        and diff["auc"] == pytest.approx(9.375)
    )
    with pytest.raises(ValueError):
        paired_difference(candidate, {("h1_flat", 11): scores})


def test_reuse_requires_matching_arguments_and_complete_curves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Never launch into an occupied run or reuse mismatched metadata."""
    trial = next(iter(plan.comparison("startup", arms=["warmonly"]).values()))
    folder = trial.folder(tmp_path)
    folder.mkdir(parents=True)
    args = vars(parse_args(trial.command(tmp_path)[3:]))
    identity = dict(
        task=trial.task, seed=trial.seed, method="cg_shac", variant="warmonly"
    )
    summary = dict(
        identity,
        status="completed",
        reward_mode="diff_smooth_v2",
        num_envs=4096,
        final_env_steps=1966080,
    )
    (folder / "summary.json").write_text(json.dumps(summary))
    config = dict(args=args, controls=load_variant(trial.arm))
    (folder / "effective.json").write_text(json.dumps(config))
    rows = [
        dict(
            identity,
            env_steps=i * 1966080,
            eval_scenes=256,
            wall_sec=1 + i * 30,
            train_wall_sec=10 * i,
            eval_strict_success=0.0,
            eval_success=i / 256.0,
            eval_survival_rate=1.0,
        )
        for i in range(2)
    ]
    path = folder / "curve.jsonl"
    path.write_text("\n".join(map(json.dumps, rows)))
    assert load_run(trial, tmp_path) == (rows, {})
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "plan",
            "startup",
            "--arms",
            "warmonly",
            "--task",
            trial.task,
            "--root",
            str(tmp_path),
            "--execute",
        ],
    )
    monkeypatch.setattr(
        plan.subprocess,
        "run",
        lambda *a, **kw: pytest.fail("Unexpected training invocation."),
    )
    with pytest.raises(SystemExit):
        plan.main()
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--reuse"])
    plan.main()
    args["trace_substeps"] = True
    (folder / "effective.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="timed studies"):
        plan.main()
    del args["trace_substeps"]
    args["actor_lr"] /= 2
    (folder / "effective.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="actor_lr"):
        plan.main()
    args["actor_lr"] *= 2
    (folder / "effective.json").write_text(json.dumps(config))
    path.write_text(json.dumps(rows[-1]))
    with pytest.raises(ValueError, match="off-grid"):
        plan.main()


def test_missing_isaac_checkpoint_preserves_previous_evaluation(tmp_path: Path) -> None:
    """Reject a missing input before importing a simulation backend."""
    args = isaac_ppo.build_parser().parse_args(
        ["--task", "h1_flat", "--out-dir", str(tmp_path)]
    )
    path = tmp_path / args.task / "isaac_lab_seed11"
    path.mkdir(parents=True)
    old = path / "curve.jsonl"
    old.write_text("preserved")
    manifest = dict(
        status="completed",
        task=args.task,
        seed=11,
        num_envs=4096,
        deterministic=False,
        total_iters=2,
        eval_iters=2,
        steps_per_iter=4096,
        checkpoints=[dict(iter=i, env_steps=i * 4096) for i in (0, 2)],
    )
    (path / "train_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(FileNotFoundError, match="checkpoint"):
        isaac_ppo.run_phase_eval(args)
    assert old.read_text() == "preserved"


def test_fit_probe_timing_and_actual_coverage(tmp_path: Path) -> None:
    """Separate clean timing from probes and keep unsampled errors undefined."""
    settings = dict(
        num_envs=4,
        horizon=2,
        nabla_steps=2,
        nabla_minibatch_size=0,
        shac_critic_minibatches=4,
        shac_critic_epochs=8,
    )
    rows = [
        dict(
            step=i,
            steps=2,
            fit_ms=2.0,
            graph_ms=13,
            target_ms=1,
            rest_ms=0,
            probe_ms=0,
            critic_updates=32,
            critic_skipped_updates=0,
            skipped_update=0,
        )
        for i in range(1, 31)
    ]
    for r in (rows[0], rows[-1]):
        r.update(
            costs=[
                dict(
                    index_ms=0,
                    gather_ms=0,
                    backward_ms=2,
                    norm_wait_ms=0.5,
                    adam_ms=0.5,
                )
            ]
            * 2,
            quality=dict(
                unique=8,
                seen_n=8,
                seen_before=8,
                seen_after=6,
                seen_move=2,
                all_move=2,
                unseen_move=0,
                all_n=8,
                all_before=8,
                all_after=6,
                unseen_n=0,
                unseen_before=0,
                unseen_after=0,
            ),
        )
    rows[0].update(fit_ms=10)
    rows[-1].update(fit_ms=6, critic_updates=31, critic_skipped_updates=1)
    path = tmp_path / "fit.jsonl"
    path.write_text("\n".join(map(json.dumps, rows)))
    observed = []
    tagged = dict(settings, task="h1_flat", seed=11)
    stats = fit_metrics(path, tagged, 240, observations=observed)
    assert observed == [
        FitObservation("h1_flat", 11, update, 8, 8, 6, 2) for update in [1, 30]
    ]
    assert probe_summary(observed)["decreased"] == 2
    assert stats["coverage"] == 100 and stats["unseen_drop"] is None
    assert stats["all_drop"] == 25 and stats["fit_sec"] == pytest.approx(0.072)
    assert (stats["fit_clean_ms"], stats["fit_cross_ms"], stats["backward_ms"]) == (
        2,
        6,
        4,
    )
    assert (stats["critic_updates"], stats["critic_skips"]) == (959, 1)
    with pytest.raises(ValueError, match="sampling"):
        fit_metrics(path, dict(settings, nabla_minibatch_size=2), 240)
    rows[-1].update(critic_skipped_updates=0)
    path.write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match="critic count"):
        fit_metrics(path, tagged, 240, observations=observed)
    assert len(observed) == 2
    rows[-1].update(critic_skipped_updates=1)
    rows[-1]["quality"].update(all_n=9, seen_n=9)
    path.write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match="probe weights"):
        fit_metrics(path, tagged, 240, observations=observed)
    assert len(observed) == 2


def test_external_anchor_must_use_the_reference_evaluation(tmp_path: Path) -> None:
    """Changing the clean evaluation seed or horizon changes the protocol."""
    trial = next(iter(plan.comparison("ref", arms=["isaac_lab"]).values()))
    folder = trial.folder(tmp_path)
    folder.mkdir(parents=True)
    identity = dict(task=trial.task, method="isaac_lab", seed=trial.seed)
    summary = dict(
        identity,
        status="completed",
        backend="newton_mjwarp",
        num_envs=4096,
        deterministic=False,
        eval_scenes=256,
        eval_seed=9999,
        eval_horizon=1000,
        final_env_steps=41287680,
        reward_mode="isaac_raw_official",
    )
    path = folder / "summary.json"
    path.write_text(json.dumps(summary))
    rows = [
        dict(
            identity,
            env_steps=i * 1966080,
            eval_scenes=256,
            wall_sec=1 + i * 30,
            train_wall_sec=10 * i,
            eval_strict_success=0.0,
            eval_success=i / 256.0,
            eval_survival_rate=1.0,
        )
        for i in range(22)
    ]
    (folder / "curve.jsonl").write_text("\n".join(map(json.dumps, rows)))
    assert load_run(trial, tmp_path) == (rows, {})
    for key in ("eval_seed", "eval_horizon", "eval_scenes"):
        path.write_text(json.dumps({**summary, key: 5}))
        with pytest.raises(ValueError, match=key):
            load_run(trial, tmp_path)


def test_scaling_reuses_the_spec_baseline_and_keeps_the_budget(tmp_path: Path) -> None:
    """The environment count only changes the number of optimizer windows."""
    cells = plan.comparison("scaling")
    assert len(cells) == 20
    old = plan.comparison("old")
    for (task, seed, label), trial in cells.items():
        options = parse_args(trial.command(tmp_path)[3:])
        assert options.num_envs == int(label.rsplit("_b", 1)[-1])
        assert options.total_steps == 41287680 and options.eval_interval == 1966080
        assert options.eval_interval % (options.num_envs * options.horizon) == 0
        assert options.reward_mode == "diff_smooth" and options.no_early_stop
        if trial.arm == "cg_nablapo":
            assert options.actor_lr == 0.001 and options.nabla_step_rms_final is None
        if options.num_envs == 4096:
            assert trial == old[task, seed, trial.arm]


def test_summary_and_study_share_the_same_integration() -> None:
    """Check the origin anchor, threshold location and distinct loss events."""
    rows = [
        dict(
            env_steps=10 * i,
            wall_sec=1 + 2 * i,
            eval_success=value,
            eval_return=100 * value,
            eval_strict_success=0.0,
            eval_survival_rate=1.0,
            train_wall_sec=i,
        )
        for i, value in enumerate([0.0, 0.8, 0.9, 1.0, 0.6, 0.5, 0.9, 0.1])
    ]
    output = summarize_learning_curve(rows)
    offline = curve_metrics(rows)
    assert output["sample_efficiency_auc"] == pytest.approx(offline["auc"] / 100)
    assert output["learning_efficiency_auc"] == pytest.approx(
        14 / 15 * output["sample_efficiency_auc"]
    )
    assert output["steps_to_80pct_3x"] == offline["confirmed_steps"] == 30
    assert output["post_threshold_drops_below_80"] == 3
    assert output["post_threshold_drop_events_below_80"] == 2
    assert output["post_threshold_drops_below_70"] == 3
    with pytest.raises(ValueError, match="order"):
        normalized_auc(rows[::-1])


def test_options_fail_before_simulator_setup() -> None:
    """Invalid budgets and conflicting perturbation flags must fail on CPU."""
    for invalid in (
        ["--num-envs", "0"],
        ["--max-updates", "631"],
        ["--eval-batch-size", "0"],
        ["--total-steps", "65536"],
        ["--no-physics-dr", "--enable-physics-dr"],
        ["--enable-physics-dr", "--no-dr"],
    ):
        with pytest.raises(SystemExit):
            parse_args(["--variant", "robust", "--task", "h1_rough", *invalid])
    with pytest.raises(SystemExit):
        parse_args(
            ["--variant", "q8", "--num-envs", "64", "--task", "go2_flat_implicit"]
        )
    for invalid in (
        ["--sm-collect-steps", "0"],
        ["--sm-buffer-steps", "3"],
        ["--total-steps", "65536"],
    ):
        with pytest.raises(SystemExit):
            parse_args(["--method", "supermimic", "--task", "h1_flat", *invalid])


def test_asset_lookup_and_isaac_entry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Honor the SDK root and keep Isaac Lab's package name available."""
    key = "RobotArm/test.usda"
    for name in ("DIFF_LOCO_ASSET_DIR", "EMBODICHAIN_DATA_DIR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("EMBODICHAIN_DATA_ROOT", str(tmp_path))
    asset = tmp_path / "extract" / key
    asset.parent.mkdir(parents=True)
    asset.write_text("robot")
    assert resolve_asset_path(key) == str(asset)
    trial = next(iter(plan.comparison("ref", arms=["isaac_lab"]).values()))
    cmd = trial.command(tmp_path, "external-python")
    assert cmd[:3] == ["external-python", "-m", isaac_ppo.__name__]
    assert isaac_ppo.build_parser().parse_args(cmd[3:]).task == trial.task


def test_resampling_keeps_tasks_and_pairing_fixed() -> None:
    """Large per-seed baseline offsets must cancel in paired differences."""
    baseline = {
        (t, s): {"auc": float(s), "final": None}
        for t in ("go2_flat", "go2_rough", "h1_rough")
        for s in (11, 23, 37)
    }
    changed = {
        (t, s): {"auc": float(s) + (1 if t.startswith("go2") else 4)}
        for t, s in baseline
    }
    result = paired_sensitivity(changed, baseline, draws=100)
    assert set(result) == {"auc"}
    score = result["auc"]
    assert score["low"] == score["high"] == score["mean"] == 2
    assert score["omit_robot_min"] == 1 and score["omit_robot_max"] == 4
    del changed["h1_rough", 11]
    with pytest.raises(ValueError, match="matched"):
        paired_sensitivity(changed, baseline)
    del baseline["h1_rough", 11]
    with pytest.raises(ValueError, match="balanced"):
        paired_sensitivity(changed, baseline)


def test_budget_auc_only_uses_available_checkpoints() -> None:
    """The initial setup has zero credit, and future samples cannot leak back."""
    rows = [
        dict(
            eval_success=i / 2,
            eval_strict_success=0,
            eval_survival_rate=1.0,
            env_steps=10 * i,
            train_wall_sec=5 * i,
            wall_sec=5 * i + 1,
        )
        for i in range(3)
    ]
    values = curve_metrics(rows, seconds=10)
    assert values["train_at_budget"] == 100 and values["wall_at_budget"] == 50
    assert values["train_budget_auc"] == 25 and values["wall_budget_auc"] == 20


def test_projection_and_normalizer_change_use_different_inputs(tmp_path: Path) -> None:
    """The bound applies to the fixed inputs even when new statistics move the policy."""
    trial = plan.Trial("spec_v1_1", "h1_flat", 11, "cap", 2)
    folder = trial.folder(tmp_path)
    folder.mkdir(parents=True)
    (folder / "effective.json").write_text(
        json.dumps({"args": {"horizon": 2, "num_envs": 4}})
    )
    first = dict(
        update=1,
        rows=8,
        skipped_update=0,
        shac_limit=0.02,
        shac_actual_rms=0.015,
        shac_scaled=1.0,
        shac_step_norm=0.7,
        shac_approx_rms=0.014,
        joint_rms=0.035,
        shac_raw_cos=0.8,
        shac_adam_cos=0.4,
        shac_filtered_cos=0.5,
        shac_adam_filtered_cos=-0.9,
    )
    second = dict(
        first,
        update=2,
        skipped_update=1,
        target_identity=-1.0,
        target_normalized=18.0,
        target_gap_rms=20.0,
    )
    path = folder / "windows.jsonl"
    path.write_text(json.dumps(first) + "\n" + json.dumps(second) + "\n")
    stats = window_summary([read_windows(trial, tmp_path, 2)], shrink_only=True)
    assert (
        stats["bounded_updates"]
        == stats["over_bound_with_new_normalizer"]
        == stats["shrink_only_binding"]
        == 1
    )
    assert stats["skipped"] == 1 and stats["filtered_adam_best_median"] == 0
    assert stats["raw_projection_median"] == pytest.approx(0.6)
    assert stats["raw_beats_adam"] == 1
    # A reused prefix still requires the underlying complete run.
    assert len(list(read_windows(trial, tmp_path, 1))) == 1
    path.write_text(json.dumps(first) + "\n")
    with pytest.raises(ValueError, match="missing update 2"):
        list(read_windows(trial, tmp_path, 1))


def test_first_fit_recovery_uses_only_live_targets() -> None:
    """A smaller final error need not beat the optimum along the first direction."""
    initial = dict(
        update=1,
        skipped_update=0,
        target_error_initial=1.0,
        target_error_first=1.1,
        target_error_final=0.7,
        first_fit_cos=0.9,
        target_live_fraction=1.0,
    )
    rows = [
        [initial],
        [dict(initial, first_fit_cos=-0.1)],
        [dict(initial, target_live_fraction=0.8)],
    ]
    stats = window_summary(rows)
    assert stats["recovered_after_first"] == stats["fit_windows"] == 2
    assert (
        stats["beats_first_direction"]
        == stats["first_opposed"]
        == stats["first_overshot"]
        == 1
    )
    assert stats["excluded_fit_windows"] == 1


def test_partial_fit_does_not_count_as_six_attempts(tmp_path: Path) -> None:
    """A partially applied update is not evidence about six successful fits."""
    trial = plan.Trial("spec_v1_1", "h1_rough", 11, "n6", 1)
    folder = trial.folder(tmp_path)
    folder.mkdir(parents=True)
    (folder / "effective.json").write_text(
        json.dumps({"args": {"horizon": 2, "num_envs": 4, "nabla_steps": 6}})
    )
    row = dict(
        update=1,
        rows=8,
        skipped_update=0,
        target_live_fraction=1.0,
        actual_fit_steps=5,
        target_error_initial=1.0,
        target_error_first=1.2,
        target_error_final=0.3,
        first_fit_cos=0.1,
    )
    path = folder / "windows.jsonl"
    path.write_text(json.dumps(row) + "\n")
    stats = window_summary([read_windows(trial, tmp_path, 1)])
    assert stats["excluded_fit_windows"] == 1 and "fit_windows" not in stats
    for invalid in (0, 2.5, 7):
        path.write_text(json.dumps(dict(row, actual_fit_steps=invalid)) + "\n")
        with pytest.raises(ValueError, match="invalid fit count"):
            list(read_windows(trial, tmp_path, 1))


def test_step_clipping_requires_bounded_outputs_and_valid_counts(
    tmp_path: Path,
) -> None:
    trial = plan.Trial("spec_v1_1", "h1_rough", 11, "fit_shac", 1)
    folder = trial.folder(tmp_path)
    folder.mkdir(parents=True)
    cfg = dict(horizon=2, num_envs=4, action_adjoint_max_norm=10.0, nabla_steps=6)
    (folder / "effective.json").write_text(json.dumps({"args": cfg}))
    # Skipped training updates still carry adjoint measurements.
    row = dict(
        update=1,
        rows=8,
        skipped_update=1,
        step_invalid_rows=1,
        step_clipped_rows=7,
        step_incoming_max=20,
        step_outgoing_max=10.000001,
    )
    path = folder / "windows.jsonl"
    path.write_text(json.dumps(row) + "\n")
    stats = window_summary([read_windows(trial, tmp_path, 1)])
    assert stats["step_rows"] == 8 and stats["step_clipped_rows"] == 7
    for change in [
        dict(step_outgoing_max=10.1),
        dict(step_clipped_rows=8),
        dict(step_invalid_rows=-1),
        dict(step_clipped_rows=0),
        dict(step_outgoing_max=0.0),
    ]:
        path.write_text(json.dumps(dict(row, **change)) + "\n")
        with pytest.raises(ValueError, match="action gradient clipping"):
            list(read_windows(trial, tmp_path, 1))


def test_replay_counts_cannot_exceed_the_number_of_draws() -> None:
    """A malformed trace must not inflate the frequency of repeated resets."""
    row = dict(
        update=3,
        rows=8,
        reset_velocity_matches=9,
        exploration_close=0,
        skipped_update=0,
    )
    with pytest.raises(ValueError, match="Invalid replay counts"):
        window_summary([[row]])


def test_target_fit_outlier_is_retained_in_mean_and_located_by_trial() -> None:
    """One large step can increase average error while most probes improve."""
    samples = [
        FitObservation("task", 11, 1, 8, 8, 6, 2),
        FitObservation("task", 11, 30, 8, 8, 7, 1),
        FitObservation("task", 23, 1, 8, 8, 40, 32),
        FitObservation("task", 23, 30, 8, 0, 1, 1),
    ]
    stats = probe_summary(samples)
    assert stats["probes"] == 4 and stats["eligible"] == 3
    assert stats["decreased"] == 2 and stats["increased"] == 1
    assert stats["median_drop"] == 12.5
    assert stats["mean_drop"] == pytest.approx((25 + 12.5 - 400) / 3)
    low = stats["lowest_drop"]
    assert (low["task"], low["seed"], low["update"]) == ("task", 23, 1)
    assert low["drop"] == -400 and low["target_rms"] == 1 and low["move_rms"] == 2
    assert low["final_rms"] == pytest.approx(5**0.5)
    assert low["cosine"] == 0


def test_target_fit_distinguishes_no_movement_from_undefined_progress() -> None:
    """Zero displacement has a defined error change but no direction."""
    point = FitObservation("task", 11, 1, 8, 8, 8, 0)
    stats = probe_summary([point])
    assert stats["mean_drop"] == 0 and stats["lowest_drop"]["cosine"] is None
    assert stats["decreased"] == stats["increased"] == 0
    empty = probe_summary([point._replace(before=0, after=0)])
    assert (
        empty["eligible"] == 0
        and empty["median_drop"] is None
        and empty["lowest_drop"] is None
    )
    with pytest.raises(ValueError, match="at least one"):
        probe_summary([])
