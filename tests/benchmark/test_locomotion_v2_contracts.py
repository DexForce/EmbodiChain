# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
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
"""Verify PR #1493/#1492 native locomotion wiring, contracts export, and v2 report."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re
from types import SimpleNamespace

import pytest
import torch

from embodichain.extensions.benchmarks.model_based_rl.contracts import SCHEMA_VERSION
from embodichain.learning.rl.algo import HybridAPGActorCritic
from embodichain.learning.rl.bptt import TruncatedBPTTStrategy
from scripts.benchmark.rl.diff_locomotion.evaluation.contracts_export import (
    classify_method,
    export_study_to_contracts,
    is_exploded_run,
    sample_stats,
)
from scripts.benchmark.rl.diff_locomotion.evaluation.report_v2 import build_v2_report
from scripts.benchmark.rl.diff_locomotion.runners import differentiable as diff_runner
from scripts.benchmark.rl.diff_locomotion.runners.options import parse_args


def test_v2_shac_bng_and_hybrid_apg_wire_pr1493_and_pr1492_natively(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Confirm shac_bng uses native upstream rollout hooks and hybrid_apg wires PR #1493."""
    env = SimpleNamespace(
        device=torch.device("cpu"),
        obs_dim=6,
        action_dim=3,
        num_envs=4,
        spec=SimpleNamespace(policy_hidden=(8, 8)),
    )
    monkeypatch.setattr(diff_runner, "DifferentiableTrainer", SimpleNamespace)

    # 1) shac_bng runs directly on upstream _TruncatedBPTTCUDAGraphRunner via hooks
    args_bng = parse_args(
        [
            "--suite-config",
            "spec_v2_0",
            "--algo-config",
            "shac_bng",
            "--task",
            "h1_flat",
        ]
    )
    rec_bng = SimpleNamespace(env=env, args=args_bng, controls={}, folder=tmp_path)
    tr_bng = diff_runner._trainer(rec_bng, args_bng.total_steps)
    runner_bng = tr_bng.bptt_strategy._cuda_graph_runner
    assert runner_bng.uses_native_rollout is True
    assert tr_bng.algorithm.cfg.target_critic_alpha == pytest.approx(0.2)
    assert "rng_state" in runner_bng._preserve_rng_keys

    # 2) cg_shac on spec_v2_0 wires shared Muon (PR #1500/#1493) + native annealed KL + target critic
    args_shac = parse_args(
        ["--suite-config", "spec_v2_0", "--algo-config", "cg_shac", "--task", "h1_flat"]
    )
    rec_shac = SimpleNamespace(env=env, args=args_shac, controls={}, folder=tmp_path)
    tr_shac = diff_runner._trainer(rec_shac, args_shac.total_steps)
    assert type(tr_shac.bptt_strategy) is TruncatedBPTTStrategy
    assert tr_shac.algorithm.cfg.optimizer.name == "muon"
    assert tr_shac.algorithm.cfg.optimizer.learning_rate == pytest.approx(0.01)
    assert tr_shac.algorithm.cfg.optimizer.kwargs["adam_lr"] == pytest.approx(0.002)
    assert tr_shac.algorithm.cfg.optimizer.kwargs["base_optimizer"] == "adam"
    assert tr_shac.algorithm.cfg.optimizer.kwargs["include_input_layer"] is True
    assert tr_shac.algorithm.cfg.optimizer.kwargs["adjust_lr_fn"] == "match_rms_adamw"
    assert tr_shac.algorithm.cfg.critic_optimizer.name == "adam"
    assert tr_shac.algorithm.cfg.fo_desired_kl == pytest.approx(0.25)
    assert tr_shac.algorithm.cfg.fo_desired_kl_final == pytest.approx(0.025)
    assert tr_shac.algorithm.current_fo_desired_kl() == pytest.approx(0.25)
    assert tr_shac.algorithm.cfg.fo_kl_hard_limit == pytest.approx(0.60)
    assert tr_shac.algorithm.cfg.target_critic_alpha == pytest.approx(0.2)
    assert tr_shac.algorithm.lr_scheduler is None
    assert "rng_state" in tr_shac.bptt_strategy._cuda_graph_runner._preserve_rng_keys
    w_actor = tr_shac.policy.actor[-1].weight.detach()
    torch.testing.assert_close(w_actor @ w_actor.T, torch.eye(3) * (0.01**2))

    # 3) hybrid_apg builds PR #1493 HybridAPGActorCritic with ppo_before_fo=True
    args_hyb = parse_args(
        [
            "--suite-config",
            "spec_v2_0",
            "--algo-config",
            "hybrid_apg",
            "--task",
            "h1_flat",
        ]
    )
    rec_hyb = SimpleNamespace(env=env, args=args_hyb, controls={}, folder=tmp_path)
    tr_hyb = diff_runner._trainer(rec_hyb, args_hyb.total_steps)
    assert isinstance(tr_hyb.algorithm, HybridAPGActorCritic)
    assert tr_hyb.algorithm.uses_ppo_actor is True
    assert tr_hyb.algorithm.runs_ppo_before_fo is True
    assert tr_hyb.algorithm.cfg.target_critic_alpha == pytest.approx(0.2)
    assert tr_hyb.bptt_strategy.capture_critic_update is False


def test_contracts_export_and_v2_report_hygiene(tmp_path: Path) -> None:
    """Verify contracts schema, sample SD, explosion tagging, unique IDs, zero NablaPO*."""
    assert classify_method("ppo") == ("model_free", "eager")
    assert classify_method("cg_shac") == ("analytic", "cuda_graph")
    assert classify_method("cg_shac", graph_chunk_steps=4) == (
        "analytic",
        "split_graph",
    )
    assert classify_method("hybrid_apg") == ("hybrid", "cuda_graph")
    assert (
        is_exploded_run(status="completed", avg_return=-6.5e11, vel_xy_err=4447.0)
        is True
    )
    assert (
        is_exploded_run(status="completed", avg_return=18.5, vel_xy_err=0.22) is False
    )
    st = sample_stats([0.6, 0.8, 1.0])
    assert st["mean"] == pytest.approx(0.8)
    assert st["std"] == pytest.approx(
        0.2
    )  # sample SD (ddof=1), not population SD 0.1633

    root = tmp_path / "runs"
    # Populate synthetic completed runs (including one exploded seed) for h1_rough
    for arm, seed, ret, succ, err in (
        ("ppo", 11, 22.0, 0.72, 0.35),
        ("ppo", 23, 24.0, 0.78, 0.28),
        ("cg_shac", 11, 25.0, 0.82, 0.22),
        ("cg_shac", 23, -6.5999e11, 0.0, 4447.6),
        ("shac_bng", 11, 29.0, 0.91, 0.15),
        ("shac_bng", 23, 30.0, 0.93, 0.14),
        ("hybrid_apg", 11, 27.0, 0.86, 0.19),
    ):
        run_dir = root / "spec_v2_0" / "h1_rough" / f"{arm}_seed{seed}"
        run_dir.mkdir(parents=True)
        (run_dir / "effective.json").write_text(
            json.dumps(
                {
                    "args": {
                        "method": arm,
                        "num_envs": 4096,
                        "horizon": 16,
                        "total_steps": 41_287_680,
                        "eval_seed": 9999,
                        "deterministic": False,
                    },
                    "resolved_seeds": {"model_seed": seed, "rollout_seed": seed},
                    "device": "NVIDIA RTX PRO 5000",
                    "dexsim_version": "0.7.1rc1",
                    "torch_version": "2.11.0+cu128",
                }
            ),
            encoding="utf-8",
        )
        (run_dir / "summary.json").write_text(
            json.dumps(
                {
                    "task": "h1_rough",
                    "method": arm,
                    "seed": seed,
                    "status": "completed",
                    "final_env_steps": 41_287_680,
                    "wall_sec": 300.0,
                    "train_wall_sec": 240.0,
                    "peak_vram_mb": 4200.0,
                    "final_success": succ,
                    "final_strict_success": max(0.0, succ - 0.1),
                    "final_return": ret,
                }
            ),
            encoding="utf-8",
        )
        pts = [
            {
                "env_steps": 0,
                "wall_sec": 5.0,
                "train_wall_sec": 0.0,
                "eval_success": 0.0,
                "eval_strict_success": 0.0,
                "eval_survival_rate": 0.1,
                "eval_return": 0.0,
                "eval_error_vel_xy": 1.0,
            },
            {
                "env_steps": 41_287_680,
                "wall_sec": 300.0,
                "train_wall_sec": 240.0,
                "eval_success": succ,
                "eval_strict_success": max(0.0, succ - 0.1),
                "eval_survival_rate": 0.95 if ret > 0 else 0.0,
                "eval_return": ret,
                "eval_error_vel_xy": err,
            },
        ]
        (run_dir / "curve.jsonl").write_text(
            "\n".join(json.dumps(p) for p in pts) + "\n", encoding="utf-8"
        )

    report_dir = tmp_path / "report"
    res_path, crv_path = export_study_to_contracts(
        study="v2_local6", root=root, out_dir=report_dir, seeds=[11, 23]
    )
    payload = json.loads(res_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == SCHEMA_VERSION
    assert payload["track"] == "dynamics"
    assert payload["selection_protocol"] == "fixed_budget"
    assert crv_path.is_file()

    html_path, md_path = build_v2_report(report_dir)
    html_text = html_path.read_text(encoding="utf-8")
    md_text = md_path.read_text(encoding="utf-8")

    # Zero NablaPO* leakage in v2 native reports
    assert "nablapo" not in html_text.lower()
    assert "nablapo" not in md_text.lower()
    # Exploded run tagged cleanly (never raw -659990000000)
    assert "exploded 1/2" in html_text
    assert "exploded 1/2" in md_text
    assert "-65999" not in html_text
    # Strictly unique DOM IDs
    ids = re.findall(r"""\bid=['"]([^'"]+)['"]""", html_text)
    dups = {k: v for k, v in Counter(ids).items() if v > 1}
    assert dups == {}, f"Duplicate HTML IDs found: {dups}"
    # No internal worktree/legacy path leaks
    for leaked in ("aligned/", "source/v4", "v4d1", ":8089", "train_bench.py"):
        assert leaked not in html_text and leaked not in md_text


def test_v2_local8_includes_g1_29dof_in_batch1(tmp_path: Path) -> None:
    """Verify v2_local8 expands all 8 built-in tasks and maps G1-29DoF to Batch 1."""
    from scripts.benchmark.rl.diff_locomotion.experiments.plan import comparison

    trials = comparison("v2_local8", seed=11, arms=["ppo", "cg_shac"])
    tasks = {t for (t, _, _) in trials}
    assert tasks == {
        "go2_flat_implicit",
        "go2_rough_implicit",
        "h1_flat",
        "h1_rough",
        "g1_29dof_flat",
        "g1_29dof_rough",
        "go2_flat",
        "go2_rough",
    }
    res_path, _ = export_study_to_contracts(
        study="v2_local8",
        root=tmp_path,
        out_dir=tmp_path / "report",
        seeds=[11],
        arms=["ppo", "cg_shac"],
    )
    payload = json.loads(res_path.read_text(encoding="utf-8"))
    assert payload["metadata"]["task_batches"]["g1_29dof_flat"] == "batch1_implicit_pd"
    assert payload["metadata"]["task_batches"]["g1_29dof_rough"] == "batch1_implicit_pd"


def test_contracts_export_rliable_dof_scaling_and_fixed_wall_auc(
    tmp_path: Path,
) -> None:
    """Verify fixed-wall-time AUC, hacking gap, speedup, and rliable DoF summary."""
    root = tmp_path / "runs"
    # Two tasks in different DoF buckets: go2_rough (12 DoF) and g1_29dof_rough (29 DoF)
    entries = [
        ("go2_rough", "ppo", 11, 0.85, 0.85, 200.0, 20_000_000, 100.0),
        ("go2_rough", "cg_shac", 11, 0.88, 0.88, 180.0, 16_000_000, 72.0),
        ("g1_29dof_rough", "ppo", 11, 0.80, 0.10, 300.0, 28_000_000, 200.0),
        ("g1_29dof_rough", "cg_shac", 11, 0.91, 0.91, 260.0, 20_000_000, 130.0),
    ]
    for task, arm, seed, prim, gstrict, train_w, hit_steps, hit_tw in entries:
        run_dir = root / "spec_v2_0" / task / f"{arm}_seed{seed}"
        run_dir.mkdir(parents=True)
        (run_dir / "effective.json").write_text(
            json.dumps(
                {
                    "args": {"method": arm, "num_envs": 4096, "horizon": 16},
                    "resolved_seeds": {"model_seed": seed, "rollout_seed": seed},
                }
            ),
            encoding="utf-8",
        )
        (run_dir / "summary.json").write_text(
            json.dumps(
                {
                    "task": task,
                    "method": arm,
                    "seed": seed,
                    "status": "completed",
                    "final_env_steps": 41_287_680,
                    "final_wall_sec": train_w + 100.0,
                    "train_only_wall_sec": train_w,
                    "peak_vram_mb": 5200.0,
                    "final_success": prim,
                    "final_return": 80.0,
                }
            ),
            encoding="utf-8",
        )
        pts = [
            {
                "env_steps": 0,
                "wall_sec": 10.0,
                "train_wall_sec": 0.0,
                "eval_success": 0.0,
                "eval_strict_success": 0.0,
                "eval_gait_valid_rate": 0.0,
                "eval_gait_strict_success": 0.0,
                "eval_survival_rate": 0.0,
                "eval_return": 0.0,
                "eval_error_vel_xy": 0.8,
                "eval_error_vel_xy_p90": 1.1,
                "eval_mech_work_jpm": 250.0,
            },
            {
                "env_steps": hit_steps,
                "wall_sec": hit_tw + 50.0,
                "train_wall_sec": hit_tw,
                "eval_success": prim,
                "eval_strict_success": gstrict,
                "eval_gait_valid_rate": 0.99,
                "eval_gait_strict_success": gstrict,
                "eval_survival_rate": 0.95,
                "eval_return": 75.0,
                "eval_error_vel_xy": 0.22,
                "eval_error_vel_xy_p90": 0.35,
                "eval_mech_work_jpm": 180.0,
            },
            {
                "env_steps": int(0.75 * 41_287_680),
                "wall_sec": train_w * 0.75 + 80.0,
                "train_wall_sec": train_w * 0.75,
                "eval_success": prim,
                "eval_strict_success": gstrict,
                "eval_gait_valid_rate": 0.99,
                "eval_gait_strict_success": gstrict,
                "eval_survival_rate": 0.95,
                "eval_return": 78.0,
                "eval_error_vel_xy": 0.20,
                "eval_error_vel_xy_p90": 0.31,
                "eval_mech_work_jpm": 175.0,
            },
            {
                "env_steps": 41_287_680,
                "wall_sec": train_w + 100.0,
                "train_wall_sec": train_w,
                "eval_success": prim,
                "eval_strict_success": gstrict,
                "eval_gait_valid_rate": 0.99,
                "eval_gait_strict_success": gstrict,
                "eval_survival_rate": 0.95,
                "eval_return": 80.0,
                "eval_error_vel_xy": 0.18,
                "eval_error_vel_xy_p90": 0.29,
                "eval_mech_work_jpm": 170.0,
            },
        ]
        (run_dir / "curve.jsonl").write_text(
            "\n".join(json.dumps(p) for p in pts) + "\n", encoding="utf-8"
        )

    report_dir = tmp_path / "report"
    res_path, _ = export_study_to_contracts(
        study="v2_local8",
        root=root,
        out_dir=report_dir,
        tasks=["go2_rough", "g1_29dof_rough"],
        arms=["ppo", "cg_shac"],
        seeds=[11],
    )
    payload = json.loads(res_path.read_text(encoding="utf-8"))
    aggs = {(a["task_id"], a["method_id"]): a for a in payload["aggregates"]}
    assert aggs[("g1_29dof_rough", "ppo")]["hacking_gap"]["mean"] == pytest.approx(0.70)
    assert aggs[("g1_29dof_rough", "cg_shac")]["hacking_gap"]["mean"] == pytest.approx(
        0.0
    )
    assert aggs[("g1_29dof_rough", "cg_shac")]["fixed_wall_time_auc"]["mean"] > (
        aggs[("g1_29dof_rough", "ppo")]["fixed_wall_time_auc"]["mean"]
    )
    rl = payload["metadata"]["rliable_summary"]
    assert "dof_10_12" in rl["by_dof_group"]
    assert "dof_29_plus_g1" in rl["by_dof_group"]
    assert rl["metrics"]["gait_strict"]["cg_shac"]["prob_improvement_vs_ppo"][
        "prob"
    ] == pytest.approx(1.0)

    html_path, md_path = build_v2_report(report_dir)
    md_text = md_path.read_text(encoding="utf-8")
    html_text = html_path.read_text(encoding="utf-8")
    assert "Statistical Rigor (rliable" in md_text
    assert "Scaling by Action Dimension (DoF)" in md_text
    assert (
        "Continuous Physical Quality & Train-Only Wall-Clock Speedup vs PPO" in md_text
    )
    assert "section-dof-scaling" in html_text
    ids = re.findall(r"""\bid=['"]([^'"]+)['"]""", html_text)
    assert {k: v for k, v in Counter(ids).items() if v > 1} == {}
