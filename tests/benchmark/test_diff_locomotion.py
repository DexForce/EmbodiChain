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
"""Pure-CPU unit tests for the differentiable locomotion benchmark package.

Covers:
  1. Spec v1.1 ``diff_smooth_v2`` Charbonnier velocity potential autograd & gradcheck.
  2. CG-NablaPO cosine RMS action-step annealing schedule.
  3. Algorithm & suite YAML configs and 1:1 parity with ``runners/train.py`` CLI args.
  4. Task selection, evaluation budgets and expanded task settings.
  5. Static AST import resolution across ``scripts/benchmark/rl/diff_locomotion/``.
"""

from __future__ import annotations

import ast
import dataclasses
import json
import math
import tempfile
from pathlib import Path
from typing import Any

import torch

from scripts.benchmark.rl.diff_locomotion import config as _config
from scripts.benchmark.rl.diff_locomotion.algorithms.targets import (
    annealed_target_step_rms,
)
from scripts.benchmark.rl.diff_locomotion.envs import robots as _robots
from scripts.benchmark.rl.diff_locomotion.envs.actuators import build_diff_actuator
from scripts.benchmark.rl.diff_locomotion.envs.gait import FootHistory
from scripts.benchmark.rl.diff_locomotion.envs.rewards import (
    compute_diff_smooth_v2_terms,
    resolve_quad_diagonal_pairs,
)
from scripts.benchmark.rl.diff_locomotion.evaluation import plot_report as _plot_report

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PKG_ROOT = _REPO_ROOT / "scripts" / "benchmark" / "rl" / "diff_locomotion"


# ---------------------------------------------------------------------------
# 1. Differentiable Reward & Annealing Tests
# ---------------------------------------------------------------------------


def test_charbonnier_potential_no_far_field_decay_and_near_zero_smooth() -> None:
    """Verify v1.1 Charbonnier potential has zero gradient at e=0 and constant far-field slope."""
    errs = torch.tensor([0.0, 0.25, 0.5, 1.0, 2.0, 4.0], dtype=torch.float64)
    errs.requires_grad_(True)
    r = compute_diff_smooth_v2_terms(
        r_cont_base=torch.zeros_like(errs),
        lin_err_sq=errs**2,
        ang_err_sq=torch.zeros_like(errs),
        cmd_xy=torch.zeros((len(errs), 2), dtype=torch.float64),
        foot_z_rel=torch.zeros((len(errs), 4), dtype=torch.float64),
        foot_swing_speed_xy=torch.zeros((len(errs), 4), dtype=torch.float64),
        foot_contact_speed_xy=torch.zeros((len(errs), 4), dtype=torch.float64),
        root_clearance=torch.full_like(errs, 0.5),
        proj_grav_z=torch.full_like(errs, -1.0),
        alive_bonus=2.5,
        w_lin_pot=1.5,
        w_ang_pot=1.0,
        charb_delta=0.25,
        w_clearance=0.0,
        z_tgt=0.08,
        h_gate=0.04,
        w_slide=0.0,
        w_safe_barrier=0.0,
        z_safe=0.25,
        tilt_safe_cos=0.65,
        is_biped=False,
    )
    assert torch.isclose(r[0], torch.tensor(2.5, dtype=torch.float64), atol=1e-12)
    r.sum().backward()
    g = errs.grad
    assert g is not None and torch.isfinite(g).all()
    assert abs(float(g[0])) < 1e-12, f"Expected 0 slope at e=0, got {g[0]}"
    assert abs(float(g[1]) - (-1.5 / math.sqrt(2.0))) < 1e-6
    assert abs(float(g[-1]) - (-1.5 * 4.0 / math.sqrt(16.0 + 0.0625))) < 1e-6
    assert float(g[-1]) < -1.49, f"Far-field slope decayed unexpectedly: {g[-1]}"


def test_finite_diff_gradcheck() -> None:
    """Autograd gradcheck across all 5 terms of compute_diff_smooth_v2_terms."""
    torch.manual_seed(7)
    B, F, U = 3, 2, 2
    r_cont = torch.randn(B, dtype=torch.float64, requires_grad=True)
    lin_sq = torch.rand(B, dtype=torch.float64, requires_grad=True) + 0.05
    ang_sq = torch.rand(B, dtype=torch.float64, requires_grad=True) + 0.05
    fz = torch.rand(B, F, dtype=torch.float64, requires_grad=True) * 0.15
    fsw = torch.rand(B, F, dtype=torch.float64, requires_grad=True) * 1.0
    fcon = torch.rand(B, F, dtype=torch.float64, requires_grad=True) * 0.8
    rc = torch.rand(B, dtype=torch.float64, requires_grad=True) * 0.8 + 0.2
    pgz = -torch.rand(B, dtype=torch.float64, requires_grad=True) * 0.5 - 0.45
    uz = torch.rand(B, U, dtype=torch.float64, requires_grad=True) * 0.25
    cmd_xy = torch.tensor([[0.6, 0.1], [0.0, 0.0], [0.8, -0.3]], dtype=torch.float64)

    def fn(a, b, c, d, e, f, g, h, u):
        return compute_diff_smooth_v2_terms(
            r_cont_base=a,
            lin_err_sq=b,
            ang_err_sq=c,
            cmd_xy=cmd_xy,
            foot_z_rel=d,
            foot_swing_speed_xy=e,
            foot_contact_speed_xy=f,
            root_clearance=g,
            proj_grav_z=h,
            alive_bonus=2.5,
            w_lin_pot=1.5,
            w_ang_pot=1.0,
            charb_delta=0.25,
            w_clearance=0.75,
            z_tgt=0.08,
            h_gate=0.03,
            w_slide=-0.25,
            w_safe_barrier=20.0,
            z_safe=0.75,
            tilt_safe_cos=0.65,
            is_biped=True,
            undesired_z_rel=u,
            w_undesired_raw=-1.0,
            h_undesired=0.12,
        )

    assert torch.autograd.gradcheck(
        fn,
        (r_cont, lin_sq, ang_sq, fz, fsw, fcon, rc, pgz, uz),
        eps=1e-6,
        atol=1e-5,
    )


def test_spot_clearance_enabled_and_biped_single_stance() -> None:
    """Verify Spot clearance is active in diff_smooth_v2 and biped requires opposite stance."""
    cmd_xy = torch.tensor([[1.0, 0.0]])
    r_spot_swing = compute_diff_smooth_v2_terms(
        r_cont_base=torch.zeros(1),
        lin_err_sq=torch.zeros(1),
        ang_err_sq=torch.zeros(1),
        cmd_xy=cmd_xy,
        foot_z_rel=torch.tensor([[0.10, 0.0, 0.0, 0.10]]),
        foot_swing_speed_xy=torch.tensor([[0.8, 0.0, 0.0, 0.8]]),
        foot_contact_speed_xy=torch.zeros((1, 4)),
        root_clearance=torch.tensor([0.50]),
        proj_grav_z=torch.tensor([-1.0]),
        alive_bonus=3.0,
        w_lin_pot=1.5,
        w_ang_pot=1.0,
        charb_delta=0.25,
        w_clearance=0.5,
        z_tgt=0.10,
        h_gate=0.045,
        w_slide=0.0,
        w_safe_barrier=0.0,
        z_safe=0.36,
        tilt_safe_cos=0.65,
        is_biped=False,
    )
    assert float(r_spot_swing) > 3.15, f"Spot clearance not active: {r_spot_swing}"

    r_single = compute_diff_smooth_v2_terms(
        r_cont_base=torch.zeros(1),
        lin_err_sq=torch.zeros(1),
        ang_err_sq=torch.zeros(1),
        cmd_xy=cmd_xy,
        foot_z_rel=torch.tensor([[0.08, 0.0]]),
        foot_swing_speed_xy=torch.tensor([[1.0, 0.0]]),
        foot_contact_speed_xy=torch.zeros((1, 2)),
        root_clearance=torch.tensor([1.0]),
        proj_grav_z=torch.tensor([-1.0]),
        alive_bonus=2.5,
        w_lin_pot=1.5,
        w_ang_pot=1.0,
        charb_delta=0.25,
        w_clearance=0.75,
        z_tgt=0.08,
        h_gate=0.03,
        w_slide=0.0,
        w_safe_barrier=0.0,
        z_safe=0.75,
        tilt_safe_cos=0.65,
        is_biped=True,
    )
    r_hop = compute_diff_smooth_v2_terms(
        r_cont_base=torch.zeros(1),
        lin_err_sq=torch.zeros(1),
        ang_err_sq=torch.zeros(1),
        cmd_xy=cmd_xy,
        foot_z_rel=torch.tensor([[0.08, 0.08]]),
        foot_swing_speed_xy=torch.tensor([[1.0, 1.0]]),
        foot_contact_speed_xy=torch.zeros((1, 2)),
        root_clearance=torch.tensor([1.0]),
        proj_grav_z=torch.tensor([-1.0]),
        alive_bonus=2.5,
        w_lin_pot=1.5,
        w_ang_pot=1.0,
        charb_delta=0.25,
        w_clearance=0.75,
        z_tgt=0.08,
        h_gate=0.03,
        w_slide=0.0,
        w_safe_barrier=0.0,
        z_safe=0.75,
        tilt_safe_cos=0.65,
        is_biped=True,
    )
    assert float(r_single) > float(r_hop) + 0.25


def test_annealing_schedule_monotonic_and_noop_when_none() -> None:
    """Verify cosine annealing plateau, monotonicity, endpoints, and None no-op."""
    for u in (0, 100, 629):
        assert (
            annealed_target_step_rms(
                u, initial_rms=0.08, final_rms=None, total_updates=630
            )
            == 0.08
        )
    vals = [
        annealed_target_step_rms(
            u,
            initial_rms=0.08,
            final_rms=0.015,
            total_updates=630,
            anneal_start_frac=0.30,
        )
        for u in range(630)
    ]
    assert abs(vals[0] - 0.08) < 1e-12
    assert abs(vals[180] - 0.08) < 1e-12
    assert abs(vals[-1] - 0.015) < 1e-12
    assert all(vals[i] >= vals[i + 1] - 1e-12 for i in range(len(vals) - 1))


def test_diagonal_pair_name_resolution() -> None:
    """Verify quadruped diagonal foot-pair resolution across robot naming conventions."""
    assert resolve_quad_diagonal_pairs(
        ["FL_calf", "FR_calf", "RL_calf", "RR_calf"]
    ) == ((0, 3), (1, 2))
    assert resolve_quad_diagonal_pairs(
        ["LF_FOOT", "LH_FOOT", "RF_FOOT", "RH_FOOT"]
    ) == (
        (0, 3),
        (2, 1),
    )
    assert resolve_quad_diagonal_pairs(
        ["fl_foot", "fr_foot", "hl_foot", "hr_foot"]
    ) == (
        (0, 3),
        (1, 2),
    )


# ---------------------------------------------------------------------------
# 2. YAML Config & runners/train.py CLI Parity Tests
# ---------------------------------------------------------------------------


def _extract_train_parser_dests() -> set[str]:
    """Parse runners/options.py build_parser() via AST to extract all argparse dests."""
    tree = ast.parse((_PKG_ROOT / "runners" / "options.py").read_text(encoding="utf-8"))
    dests: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "build_parser":
            for call in ast.walk(node):
                if (
                    isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Attribute)
                    and call.func.attr == "add_argument"
                    and call.args
                    and isinstance(call.args[0], ast.Constant)
                    and isinstance(call.args[0].value, str)
                ):
                    flag = call.args[0].value
                    dest = None
                    for kw in call.keywords:
                        if kw.arg == "dest" and isinstance(kw.value, ast.Constant):
                            dest = str(kw.value.value)
                    if dest is None and flag.startswith("--"):
                        dest = flag[2:].replace("-", "_")
                    if dest is not None:
                        dests.add(dest)
    return dests


def test_train_parser_keys_match_valid_config_keys() -> None:
    """Ensure config.VALID_TRAIN_ARG_KEYS stays 1:1 with runners/options.py build_parser()."""
    parser_dests = _extract_train_parser_dests() - {
        "algo_config",
        "suite_config",
        "case",
    }
    assert parser_dests == set(_config.VALID_TRAIN_ARG_KEYS), (
        f"Mismatch between options.py parser and config.VALID_TRAIN_ARG_KEYS: "
        f"only_in_parser={sorted(parser_dests - _config.VALID_TRAIN_ARG_KEYS)}, "
        f"only_in_config={sorted(_config.VALID_TRAIN_ARG_KEYS - parser_dests)}"
    )


def test_algorithm_and_suite_configs_resolve_faithfully() -> None:
    """Verify all YAML configs load cleanly and reproduce exact Spec v1.0, v1.1 & v2.0 settings."""
    expected_algos = {
        "apg",
        "cg_nablapo",
        "cg_shac",
        "hybrid_apg",
        "isaac_lab",
        "ppo",
        "shac_bng",
        "supermimic",
    }
    assert set(_config.list_algorithm_configs()) == expected_algos
    assert set(_config.list_suite_configs()) == {
        "ablations",
        "b_scaling",
        "spec_v1_0",
        "spec_v1_1",
        "spec_v2_0",
    }

    # Verify Spec v2.0 EmbodiChain-native methods resolve without NablaPO*
    v2 = _config.load_suite_config("spec_v2_0")
    assert v2["methods"]["dexsim_core"] == [
        "ppo",
        "cg_shac",
        "shac_bng",
        "hybrid_apg",
    ]
    assert "cg_nablapo" not in v2["methods"]["dexsim_core"]
    for algo_name in v2["methods"]["dexsim_core"]:
        resolved = _config.resolve_train_defaults(
            algo_config=algo_name, suite_config="spec_v2_0"
        )
        assert resolved["method"] == algo_name
        assert resolved["num_envs"] == 4096
        assert resolved["total_steps"] == 41_287_680
        assert resolved["reward_mode"] == "diff_smooth_v2"
    v2_shac = _config.resolve_train_defaults(
        algo_config="cg_shac", suite_config="spec_v2_0"
    )
    assert v2_shac["horizon"] == 16
    assert v2_shac["optimizer"] == "muon"
    assert v2_shac["critic_optimizer"] == "adam"
    assert v2_shac["muon_lr_mult"] == 5.0
    assert "input_whitening_interval" not in v2_shac
    assert v2_shac["fo_desired_kl"] == 0.25
    assert v2_shac["fo_desired_kl_final"] == 0.025
    assert v2_shac["fo_kl_hard_limit"] == 0.60
    assert v2_shac["target_critic_alpha"] == 0.2
    assert v2_shac["output_gain"] == 0.01
    assert v2_shac["advance_rng"] is True
    assert v2_shac["schedule_critic_lr"] is True
    v2_hybrid = _config.resolve_train_defaults(
        algo_config="hybrid_apg", suite_config="spec_v2_0"
    )
    assert v2_hybrid["target_critic_alpha"] == 0.2
    assert v2_hybrid["hybrid_ppo_before_fo"] is True

    # Verify every DexSim algorithm YAML validates cleanly under spec_v1_0 and spec_v1_1
    for suite_name in ("spec_v1_0", "spec_v1_1"):
        suite = _config.load_suite_config(suite_name)
        all_tasks = (
            suite["tasks"]["batch1_implicit_pd"]
            + suite["tasks"]["batch2_explicit_actuators"]
        )
        assert len(all_tasks) == 12
        for tid in all_tasks:
            assert tid in _robots.TASK_REGISTRY, f"Unknown task in {suite_name}: {tid}"
        for method in ("cg_shac", "cg_nablapo", "ppo", "apg"):
            resolved = _config.resolve_train_defaults(
                algo_config=method, suite_config=suite_name
            )
            assert resolved["method"] == method
            assert resolved["num_envs"] == 4096
            assert resolved["total_steps"] == 41_287_680
            assert resolved["eval_interval"] == 1_966_080
            assert resolved["no_early_stop"] is True
            assert resolved["deterministic"] is False
            assert resolved["enable_physics_dr"] is False
            assert resolved["precision"] == "fp32_refined"

    # Exact recorded Spec v1.0 vs Spec v1.1 CG-NablaPO parity checks
    v10_nabla = _config.resolve_train_defaults(
        algo_config="cg_nablapo", suite_config="spec_v1_0"
    )
    assert v10_nabla["reward_mode"] == "diff_smooth"
    assert v10_nabla["actor_lr"] == 1e-3
    assert v10_nabla["nabla_step_rms"] == 0.08
    assert v10_nabla["nabla_step_rms_final"] is None
    assert v10_nabla["nabla_kappa"] == 3.0
    assert v10_nabla["nabla_steps"] == 6
    assert v10_nabla["nabla_action_bound"] == 6.0

    v11_nabla = _config.resolve_train_defaults(
        algo_config="cg_nablapo", suite_config="spec_v1_1"
    )
    assert v11_nabla["reward_mode"] == "diff_smooth_v2"
    assert v11_nabla["actor_lr"] == 2e-3
    assert v11_nabla["nabla_step_rms"] == 0.08
    assert v11_nabla["nabla_step_rms_final"] == 0.015
    assert v11_nabla["nabla_anneal_start_frac"] == 0.30

    # Auto-resolution via method + suite_config (without explicit algo_config)
    v11_auto = _config.resolve_train_defaults(
        suite_config="spec_v1_1", method="cg_nablapo"
    )
    assert v11_auto == v11_nabla

    # Validate ablations & b_scaling suite references
    ab = _config.load_suite_config("ablations")
    for case in ab["cases"]:
        assert case["task"] in _robots.TASK_REGISTRY
        unknown = set(case["overrides"]) - _config.VALID_TRAIN_ARG_KEYS
        assert (
            not unknown
        ), f"Invalid override keys in ablations[{case['id']}]: {unknown}"

    bs = _config.load_suite_config("b_scaling")
    assert bs["batch_sizes"] == [256, 512, 1024, 2048, 4096]
    for tid in bs["tasks"]:
        assert tid in _robots.TASK_REGISTRY


# ---------------------------------------------------------------------------
# 3. Task batches and their physical control settings
# ---------------------------------------------------------------------------


def _normalize_spec(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj):
        return {k: _normalize_spec(v) for k, v in dataclasses.asdict(obj).items()}
    if isinstance(obj, (tuple, list)):
        return [_normalize_spec(x) for x in obj]
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if (
                k == "joint_parameter_lookup"
                and isinstance(v, (list, tuple))
                and len(v) > 10
            ):
                out[k] = {
                    "table_ref": "envs.robots._SPOT_KNEE_LOOKUP",
                    "num_points": len(v),
                    "first_point": list(v[0]),
                    "last_point": list(v[-1]),
                }
            else:
                out[k] = _normalize_spec(v)
        return out
    return obj


def test_foot_history_at_phase_changes_and_partial_resets() -> None:
    """Touchdown ends the preceding swing. Imagined transitions leave timers intact."""
    state = FootHistory.zeros(2, 1, torch.device("cpu"))
    grounded = torch.tensor([[False], [True]])
    state, _ = state.transition(grounded, 0.02, update=True)
    same, event = state.transition(~grounded, 0.02, update=False)
    assert same is state and not event.updated and not event.first_contact.any()
    state, event = state.transition(~grounded, 0.02, update=True)
    assert torch.equal(event.first_contact, ~grounded)
    torch.testing.assert_close(event.last_air, torch.tensor([[0.02], [0.0]]))
    torch.testing.assert_close(event.last_contact, torch.tensor([[0.0], [0.02]]))
    # Checkpoints store air, stance, last air, last stance and prior contact.
    torch.testing.assert_close(
        torch.cat(state, dim=1),
        torch.tensor([[0.0, 0.02, 0.02, 0.0, 1.0], [0.02, 0.0, 0.0, 0.02, 0.0]]),
    )
    captured = state.reset_masked(grounded)
    state.reset_rows(torch.tensor([1]))
    assert torch.equal(torch.cat(state, dim=1), torch.cat(captured, dim=1))
    assert not torch.cat(state, dim=1)[1].any()


def test_go2_motor_gradient_at_standstill() -> None:
    """The two upper effort limits coincide at rest. Preserve the speed derivative."""
    motor = build_diff_actuator(
        _robots.get_task_spec("go2_flat").actuator_cfg,
        joint_names=["FL_hip_joint"],
        num_envs=1,
        device=torch.device("cpu"),
        q_default=torch.zeros(1),
    )
    speed = torch.zeros(1, 1, requires_grad=True)
    effort = motor.compute(torch.tensor([[4.0]]), torch.zeros_like(speed), speed)
    (derivative,) = torch.autograd.grad(effort.sum(), speed)
    torch.testing.assert_close(effort, torch.tensor([[23.7]]))
    torch.testing.assert_close(derivative, torch.tensor([[-23.7 / 30.1]]))


def test_composite_actuator_matches_prefixed_joints_in_order() -> None:
    """Groups follow joint order and the first matching gain takes precedence."""
    names = ("arena_3_L_hip", "knee", "arena_3_R_hip")
    gains = {"L_hip": 2.0, ".*_hip": 3.0, ".*": 4.0}
    groups = [
        dict(
            type="ideal_pd",
            joint_patterns=p,
            stiffness=gains,
            damping=0,
            effort_limit=10,
        )
        for p in (["knee"], ["L_hip", "arena_3_R_hip"])
    ]
    actuator = build_diff_actuator(
        {"type": "composite", "groups": groups},
        joint_names=names,
        num_envs=1,
        device=torch.device("cpu"),
        q_default=torch.zeros(3),
    )
    state = torch.zeros(1, 3)
    torque = actuator.compute(torch.ones_like(state), state, state)
    torch.testing.assert_close(torque, torch.tensor([[2.0, 4.0, 3.0]]))


def test_task_yamls_match_robots_registry_exactly() -> None:
    """Check the two protocols independently of the registry export."""
    suite = _config.load_suite_config("spec_v1_1")["tasks"]
    controls = ["go2_flat_explicit_pd", "anymal_d_flat_full_bptt"]
    motors = [
        "dc_motor",
        "dc_motor",
        "actuator_net_mlp",
        "actuator_net_lstm",
        "composite",
        "ideal_pd",
        "actuator_net_lstm",
    ]
    for batch_name in ("batch1_implicit_pd", "batch2_explicit_actuators"):
        explicit = batch_name == "batch2_explicit_actuators"
        doc = _config.load_task_configs(batch_name)
        tasks = doc["tasks"]
        assert list(tasks) == suite[batch_name] + (controls if explicit else [])
        assert len(tasks) == 7
        assert [(v["actuator_cfg"] or {}).get("type") for v in tasks.values()] == (
            motors if explicit else [None] * 7
        )
        for tid, yaml_spec in tasks.items():
            assert yaml_spec["task_id"] == tid
            assert yaml_spec["max_episode_steps"] == 1000
            assert yaml_spec["physics_dt"] * yaml_spec["decimation"] == 0.02
            assert yaml_spec["solver_iterations"] == 40
            assert yaml_spec["vel_xy_success_th"] == 0.5
            assert yaml_spec["vel_yaw_success_th"] == (
                0.8 if tid.startswith(("g1_", "h1_", "cassie_")) else 0.4
            )
            assert (
                yaml_spec["strict_xy_success_th"]
                == yaml_spec["strict_yaw_success_th"]
                == 0.25
            )
            py_spec = _normalize_spec(_robots.get_task_spec(tid))
            assert (
                yaml_spec == py_spec
            ), f"Task YAML {batch_name}.yaml[{tid}] drifted from envs/robots.py"


# ---------------------------------------------------------------------------
# 4. Static Package Import & Header Hygiene Check
# ---------------------------------------------------------------------------


def test_package_imports_and_headers_valid() -> None:
    """Verify every .py module under diff_locomotion has valid relative imports and header."""
    py_files = sorted(_PKG_ROOT.rglob("*.py"))
    assert len(py_files) >= 20
    for py_path in py_files:
        src = py_path.read_text(encoding="utf-8")
        assert src.startswith(
            "# ----------------------------------------------------------------------------"
        ), f"Missing Apache 2.0 header in {py_path.relative_to(_REPO_ROOT)}"
        assert (
            "from __future__ import annotations" in src
        ), f"Missing future annotations in {py_path.relative_to(_REPO_ROOT)}"
        tree = ast.parse(src, filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level > 0:
                base = py_path.parent
                for _ in range(node.level - 1):
                    base = base.parent
                if node.module:
                    target = base.joinpath(*node.module.split("."))
                    exists = (
                        target.with_suffix(".py").exists()
                        or (target / "__init__.py").exists()
                    )
                    assert exists, (
                        f"Broken relative import in {py_path.relative_to(_REPO_ROOT)}: "
                        f"level={node.level} module={node.module!r}"
                    )


def test_benchmark_summary_json_and_plot_regeneration() -> None:
    """Render all historical plots from a complete, synthetic suite."""
    suite = _config.load_suite_config("spec_v1_1")
    tasks = suite["tasks"]
    assert suite["protocol"]["num_envs"] == 4096
    assert suite["protocol"]["total_steps"] == 41_287_680
    assert len(tasks["batch1_implicit_pd"]) == 7
    assert len(tasks["batch2_explicit_actuators"]) == 5
    methods = ("cg_nablapo", "cg_shac", "ppo")
    cell = dict(
        train_sps_k=120,
        train_wall_sec=340,
        strict_pct=65,
        curve=dict(
            steps_m=[0, 20, 41.28], strict_mean=[0, 50, 65], strict_std=[0, 4, 2]
        ),
    )
    point = dict(isaac_lab=cell, v1_1=dict.fromkeys(methods, cell))
    labels = [t for batch in tasks.values() for t in batch]
    scaling = {
        str(b): dict(final_primary_pct=62, train_wall_sec=340)
        for b in (256, 512, 1024, 2048, 4096)
    }
    pair = dict.fromkeys(
        methods,
        dict(nominal_pct=70, single_factor_pct=60, dexsim_pct=65, isaaclab_pct=51),
    )
    data = {
        "macro": {
            f"batch{b}_v1_{v}": dict.fromkeys((*methods, "isaac_lab"), cell)
            for b in (1, 2)
            for v in (0, 1)
        },
        "tasks": {group: dict.fromkeys(batch, point) for group, batch in tasks.items()},
        "b_scaling": {
            task: dict.fromkeys(methods[:2], scaling)
            for task in labels
            if task.startswith("go2_")
        },
        "robustness_v1_1": dict.fromkeys(labels, pair),
        "isaac_fidelity_v1_1": dict.fromkeys(
            [t for t in labels if "rough" not in t], pair
        ),
    }
    assert len(data["robustness_v1_1"]) == 12
    assert len(data["isaac_fidelity_v1_1"]) == 8
    with tempfile.TemporaryDirectory() as tmp_dir:
        summary_path = Path(tmp_dir) / "summary.json"
        summary_path.write_text(json.dumps(data), encoding="utf-8")
        generated = _plot_report.generate_all_figures(summary_path, Path(tmp_dir))
        assert len(generated) == 6
        for png in generated:
            assert png.exists() and png.stat().st_size > 10_000


def test_eval_policy_cli_flags_present() -> None:
    """Verify evaluation/eval_policy.py defines all expected standalone CLI flags."""
    tree = ast.parse(
        (_PKG_ROOT / "evaluation" / "eval_policy.py").read_text(encoding="utf-8")
    )
    flags: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_argument"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            flags.add(node.args[0].value)
    assert {
        "--checkpoints",
        "--num-scenes",
        "--batch-size",
        "--eval-seed",
        "--reward-mode",
        "--out",
    }.issubset(flags)


if __name__ == "__main__":
    test_charbonnier_potential_no_far_field_decay_and_near_zero_smooth()
    test_finite_diff_gradcheck()
    test_spot_clearance_enabled_and_biped_single_stance()
    test_annealing_schedule_monotonic_and_noop_when_none()
    test_diagonal_pair_name_resolution()
    test_train_parser_keys_match_valid_config_keys()
    test_algorithm_and_suite_configs_resolve_faithfully()
    test_task_yamls_match_robots_registry_exactly()
    test_package_imports_and_headers_valid()
    test_benchmark_summary_json_and_plot_regeneration()
    test_eval_policy_cli_flags_present()
    print("ALL 11 differentiable locomotion benchmark unit & parity tests PASSED!")


def test_smooth_biped_alternation_penalizes_one_leg_hop_and_has_finite_grad() -> None:
    """Verify differentiable bipedal contact EMA penalizes one-leg hopping cleanly."""
    import torch

    kwargs = dict(
        r_cont_base=torch.zeros(2, dtype=torch.float64),
        lin_err_sq=torch.zeros(2, dtype=torch.float64),
        ang_err_sq=torch.zeros(2, dtype=torch.float64),
        cmd_xy=torch.tensor([[0.8, 0.0], [0.8, 0.0]], dtype=torch.float64),
        foot_z_rel=torch.tensor([[0.01, 0.08], [0.01, 0.08]], dtype=torch.float64),
        foot_swing_speed_xy=torch.tensor([[0.0, 0.8], [0.0, 0.8]], dtype=torch.float64),
        foot_contact_speed_xy=torch.zeros((2, 2), dtype=torch.float64),
        root_clearance=torch.full((2,), 0.98, dtype=torch.float64),
        proj_grav_z=torch.full((2,), -0.995, dtype=torch.float64),
        alive_bonus=1.2,
        w_lin_pot=1.5,
        w_ang_pot=1.0,
        charb_delta=0.25,
        w_clearance=0.75,
        z_tgt=0.08,
        h_gate=0.03,
        w_slide=-0.25,
        w_safe_barrier=20.0,
        z_safe=0.88,
        tilt_safe_cos=0.94,
        is_biped=True,
        w_biped_duty_sym=-1.5,
        w_biped_min_duty=-1.5,
    )
    # Row 0: symmetric alternating gait (ema ~ 0.5/0.5); Row 1: one-leg hop (0.66/0.01)
    ema = torch.tensor(
        [[0.50, 0.50], [0.66, 0.01]], dtype=torch.float64, requires_grad=True
    )
    r = compute_diff_smooth_v2_terms(soft_contact_ema=ema, **kwargs)
    assert (
        float((r[0] - r[1]).detach()) > 1.5
    ), f"Expected strong penalty on one-leg hop, got {r}"
    r.sum().backward()
    assert ema.grad is not None and torch.isfinite(ema.grad).all()
    # Gradient should push suspended right foot contact EMA UP (positive grad on ema[1, 1])
    assert float(ema.grad[1, 1]) > 0.5


def test_gait_validity_gates_reject_known_humanoid_hacks() -> None:
    """Verify _score_scenes rejects flamingo hop, hunch, deep squat, and tiptoe."""
    import torch
    from scripts.benchmark.rl.diff_locomotion.envs.robots import H1_FLAT_SPEC
    from scripts.benchmark.rl.diff_locomotion.evaluation.metrics import _score_scenes

    n = 5
    # 0: upright healthy; 1: flamingo hop; 2: 48 deg hunch; 3: deep squat; 4: ballet tiptoe
    out = _score_scenes(
        H1_FLAT_SPEC,
        horizon=1000,
        step_dt=0.02,
        ret=torch.full((n,), 80.0),
        raw_ret=torch.full((n,), 35.0),
        surv=torch.ones(n, dtype=torch.bool),
        steps=torch.full((n,), 1000.0),
        err_xy=torch.full((n,), 0.08),
        err_yaw=torch.full((n,), 0.08),
        slip=torch.full((n,), 0.05),
        work=torch.full((n,), 800.0),
        dist=torch.full((n,), 10.0),
        tilt_deg=torch.tensor([5.0, 28.0, 48.0, 24.0, 7.0]),
        pelvis_ratio=torch.tensor([0.95, 0.80, 0.84, 0.75, 0.96]),
        ankle_dev=torch.tensor([0.12, 0.20, 0.20, 0.15, 0.82]),
        duty_l=torch.tensor([0.50, 0.66, 0.45, 0.50, 0.50]),
        duty_r=torch.tensor([0.50, 0.01, 0.45, 0.45, 0.42]),
        step_hz=torch.tensor([2.5, 0.12, 2.0, 1.9, 2.2]),
    )
    assert out["eval_strict_success"] == 1.0
    assert abs(out["eval_gait_valid_rate"] - 0.2) < 1e-6
    assert abs(out["eval_gait_strict_success"] - 0.2) < 1e-6


def test_g1_29dof_specs_enable_biped_antihacking_alignment() -> None:
    """Verify G1 29-DoF flat and rough specs retain full biped gait anti-hacking terms."""
    from scripts.benchmark.rl.diff_locomotion.envs.robots import (
        G1_29DOF_FLAT_SPEC,
        G1_29DOF_ROUGH_SPEC,
    )

    for spec in (G1_29DOF_FLAT_SPEC, G1_29DOF_ROUGH_SPEC):
        assert spec.rewards.flat_orientation_l2 == -1.0
        assert spec.rewards.base_height_l2 == -5.0
        assert spec.rewards.base_height_target == 0.74
        assert spec.dr.reset_vel_range == (0.0, 0.0)
        assert spec.smooth_safe_root_z == 0.67
        assert spec.smooth_safe_tilt_cos == 0.94
        assert spec.smooth_v2_alive_bonus == 2.2
        assert spec.smooth_biped_duty_sym_weight == -1.5
        assert spec.smooth_biped_min_duty_weight == -1.5
