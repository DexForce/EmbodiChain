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
"""Inventory deployments or qualify the native Task Program expert in one process.

Static preflight, nominal execution and student-intervention trials are distinct
results. Run each physical deployment/backend in an isolated process. This is a
bounded smoke qualification, not a learned-policy or arbitrary-state oracle test.
"""

from __future__ import annotations

import argparse
import json
import hashlib
from pathlib import Path
import resource
import subprocess
import time
from typing import Any

__all__ = ["inventory", "run_trial", "main"]


def _revision(path: Path) -> str:
    return subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
    ).strip()


def inventory(root: Path) -> list[dict[str, Any]]:
    """Preflight every runnable manipulation config and every declared backend.

    Args:
        root: Repository whose packaged configurations should be inspected.

    Returns:
        Complete rows, including non-Task-Program and invalid deployments.
    """
    from embodichain.utils.utility import load_config
    from embodichain.lab.gym.utils.composition import resolve_gym_components
    from embodichain.lab.gym.utils._component_composition import (
        _resolve_environment_component,
        _validate_scene_binding_targets,
    )
    from embodichain.lab.task_program.integrations.composition import (
        load_configured_task_program_deployment,
    )

    config_root = (
        root / "extensions/src/embodichain/extensions/tasks/configs/tasks/manipulation"
    )
    rows = []
    for path in sorted(config_root.rglob("*")):
        if path.suffix not in (".yaml", ".yml", ".json"):
            continue
        payload = load_config(path)
        if not isinstance(payload, dict) or "id" not in payload:
            continue
        if not any(
            key in payload
            for key in ("environment", "sim", "simulation", "robot", "env")
        ):
            continue
        environment = payload.get("environment", {})
        variants = (
            environment.get("variants", environment)
            if isinstance(environment, dict)
            else {}
        )
        backends = [key for key in ("default", "newton") if key in variants] or [None]
        for backend in backends:
            row = dict(
                config=str(path.relative_to(root)),
                environment_id=payload["id"],
                physics=backend,
                task_program=bool(payload.get("task_program")),
                static="unavailable",
                feedback="not_qualified",
                physical="not_run",
            )
            rows.append(row)
            try:
                expanded = (
                    _resolve_environment_component(
                        payload, base_dir=path.parent, selected_backend=backend
                    )
                    if "environment" in payload
                    else payload
                )
                physical = resolve_gym_components(expanded, base_dir=path.parent)
                row["physics"] = physical.config.get("physics")
                if not row["task_program"]:
                    row.update(static="not_applicable", gap="no_task_program_expert")
                    continue
                selector = physical.config["task_program"]
                row["execution"] = selector.get("execution", "expert")
                if row["execution"] == "policy":
                    row.update(static="not_applicable", gap="policy_owned_program")
                    continue
                deployment = load_configured_task_program_deployment(
                    task_program=selector,
                    skill_profile=physical.embodiment_skill_profile,
                    base_dir=path.parent,
                    evaluation=physical.evaluation,
                )
                _validate_scene_binding_targets(
                    deployment.scene_binding,
                    simulation=physical.scene_config,
                    usd_scene_inventory=physical.usd_scene_inventory,
                )
                registration = deployment.integration.registration
                program = deployment.load_program()
                compiled = registration.catalog.preflight(program)
                preset = registration.catalog.robot_profile.presets[
                    deployment.selection.runtime_preset
                ]
                reasons = []
                if preset.effect_assurance.value != "verified":
                    reasons.append("projected_effects")
                if preset.tracking_policy.in_flight is None:
                    reasons.append("no_in_flight_feedback")
                if deployment.integration.adapter_factory.nominal_motion_sources:
                    reasons.append("fixed_nominal_source")
                calls = [c.call for s in compiled.iter_segments() for c in s.calls]
                from embodichain.lab.task_program.semantics.calls import (
                    RegisteredSemanticCall,
                )

                if any(isinstance(c, RegisteredSemanticCall) for c in calls):
                    reasons.append("registered_call_feedback_unqualified")
                if any(s.parallel_block is not None for s in compiled.iter_segments()):
                    reasons.append("parallel_feedback_unqualified")
                row.update(
                    static="passed",
                    program=program.program_id,
                    program_path=str(deployment.program_path),
                    segments=compiled.segment_count,
                    calls=sorted({c.semantic_id for c in calls}),
                    effect_assurance=preset.effect_assurance.value,
                    feedback="runtime_check_required" if not reasons else "rejected",
                    feedback_rejections=reasons,
                    has_evaluation=bool(physical.evaluation),
                    has_objective=bool(physical.config.get("objective")),
                )
            except Exception as error:
                row["gap"] = f"{type(error).__name__}: {error}"
    return rows


def run_trial(args: argparse.Namespace) -> dict[str, Any]:
    """Run one seeded native expert episode and retain failures without retry.

    Args:
        args: Launcher arguments plus expert mode, step bound and intervention cadence.

    Returns:
        A trial receipt separating program completion and task acceptance.
    """
    import gymnasium
    import torch
    from embodichain.lab.gym.utils.gym_utils import build_env_cfg_from_args
    from embodichain.lab.gym.utils.registration import (
        discover_task_packages,
        execute_init_hooks,
    )
    from embodichain.learning.il.task_program import (
        TaskProgramExpert,
        TaskProgramExpertCfg,
    )

    start = time.monotonic()
    row = dict(
        config=args.gym_config,
        physics=args.physics,
        mode=args.mode,
        seed=args.seed,
        steps=0,
        interventions=0,
        query_invariant=False,
        program_completed=False,
        task_success=None,
        status="initializing",
    )
    env = expert = None
    try:
        discover_task_packages()
        execute_init_hooks()
        cfg, config, _ = build_env_cfg_from_args(args)
        row["physics"] = config.get("physics")
        row["launcher_config_sha256"] = hashlib.sha256(
            json.dumps(config, sort_keys=True, default=str).encode()
        ).hexdigest()
        # Camera movie recording is an output side effect, not a task sensor.
        if cfg.events:
            for name, event in list(
                vars(cfg.events).items()
                if not isinstance(cfg.events, dict)
                else cfg.events.items()
            ):
                func = getattr(event, "func", None)
                if getattr(func, "__module__", "").endswith(".managers.record"):
                    if isinstance(cfg.events, dict):
                        del cfg.events[name]
                    else:
                        setattr(cfg.events, name, None)
        row["movie_recording_disabled"] = True
        env = gymnasium.make(config["id"], cfg=cfg).unwrapped
        expert = TaskProgramExpert(env, TaskProgramExpertCfg(mode=args.mode))
        obs, _ = expert.environment.reset(seed=args.seed)
        row["physical_acceptance_declared"] = bool(
            getattr(env, "_final_acceptance_rules", ())
        )
        ids = torch.tensor([0], device=env.device)
        for step in range(args.max_steps):
            qpos = env.robot.get_qpos().clone()
            before = env.elapsed_steps.clone()
            label = expert.label(obs, ids).actions
            repeated = expert.label(obs, ids).actions
            if (
                not torch.equal(label, repeated)
                or not torch.equal(qpos, env.robot.get_qpos())
                or not torch.equal(before, env.elapsed_steps)
            ):
                raise AssertionError(
                    "Repeated query changed the proposal or physical state"
                )
            row["query_invariant"] = True
            action = label.clone()
            if args.student_hold_every and (step + 1) % args.student_hold_every == 0:
                action[:, : expert.dof] = qpos
                if expert.joint_command_mode == "position_velocity":
                    action[:, expert.dof :] = 0
                row["interventions"] += int(not torch.equal(action, label))
            obs, _, terminated, truncated, info = expert.environment.step(action)
            row["steps"] = step + 1
            if (
                expert.completed
                or bool(torch.as_tensor(terminated).any())
                or bool(torch.as_tensor(truncated).any())
            ):
                row.update(
                    program_completed=expert.completed,
                    task_success=bool(
                        torch.as_tensor(info.get("success", False)).all()
                    ),
                    status=(
                        "completed" if expert.completed else "environment_terminated"
                    ),
                )
                break
        else:
            row["status"] = "step_limit"
    except Exception as error:
        row.update(status="failed", error=f"{type(error).__name__}: {error}")
        import traceback

        row["traceback"] = traceback.format_exc()
    finally:
        if env is not None:
            row["steps"] = int(env.elapsed_steps.item())
        if expert is not None:
            row["expert"] = expert.status()
            try:
                expert.close()
            except Exception as error:
                row["cleanup_error"] = str(error)
        if env is not None:
            try:
                env.close(exit_process=False)
            except Exception as error:
                row["cleanup_error"] = str(error)
        from embodichain.lab.sim import SimulationManager

        SimulationManager.flush_cleanup_queue()
        row["seconds"] = time.monotonic() - start
        row["max_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    return row


def _write_report(path: Path, rows: list[dict[str, Any]]) -> None:
    # Three explicit tables; static qualification is never ranked as success.
    lines = [
        "# Task Program expert qualification",
        "",
        "One bounded trial per row; no retries or learned-policy claim.",
        "",
        "## Time & Memory",
        "",
        "| Deployment | Seconds | Peak process RSS MB |",
        "|---|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['config']} ({row.get('physics')}) | {row.get('seconds', 'not measured')} | {row.get('max_rss_mb', 'not measured')} |"
        )
    lines += [
        "",
        "## Success & Other Metrics",
        "",
        "| Deployment | Static / execution status | Feedback / interventions | Program complete | Task success | Gap |",
        "|---|---|---|---|---|---|",
    ]
    for row in rows:
        gap = (
            str(
                row.get(
                    "gap",
                    row.get("error", ", ".join(row.get("feedback_rejections", []))),
                )
            )
            .replace("|", "/")
            .replace("\n", " ")
        )
        lines.append(
            f"| {row['config']} ({row.get('physics')}) | {row.get('static', row.get('status'))} | {row.get('feedback', row.get('interventions'))} | {row.get('program_completed', 'not run')} | {row.get('task_success', 'not run')} | {gap} |"
        )
    lines += [
        "",
        "## Leaderboard",
        "",
        "| Adapter | Physical success rate | Scope |",
        "|---|---|---|",
        "| TaskProgramExpert | Not ranked | Static inventories and single-seed bounded smoke trials do not establish a success rate |",
        "",
    ]
    path.write_text("\n".join(lines))


def main() -> int:
    """Write JSON receipts and one Markdown qualification report.

    Returns:
        Zero for a completed trial or inventory; one for a failed trial.
    """
    from embodichain.lab.gym.utils.gym_utils import add_env_launcher_args_to_parser

    parser = argparse.ArgumentParser(description=__doc__)
    add_env_launcher_args_to_parser(parser, require_gym_config=False)
    parser.set_defaults(
        num_envs=1, renderer=None, physics=None, viser_image_fps=None, seed=0
    )
    parser.add_argument("--inventory", type=Path)
    parser.add_argument("--mode", choices=("nominal", "feedback"), default="nominal")
    parser.add_argument("--max-steps", type=int, default=3000)
    parser.add_argument("--student-hold-every", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.student_hold_every and args.mode != "feedback":
        parser.error("Student interventions require feedback mode")
    root = Path(__file__).resolve().parents[3]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    config_owner = (
        args.inventory.resolve()
        if args.inventory
        else Path(args.gym_config).resolve().parent
    )
    source_files = [
        Path(__file__).resolve(),
        root / "embodichain/learning/il/task_program.py",
        root / "embodichain/lab/gym/envs/task_program/bridge.py",
        root / "embodichain/learning/il/collector.py",
        root / "embodichain/lab/task_program/integrations/environment.py",
    ]
    data = dict(
        code_revision=_revision(root),
        config_revision=_revision(config_owner),
        code_dirty=bool(
            subprocess.check_output(
                [
                    "git",
                    "-C",
                    str(root),
                    "status",
                    "--porcelain",
                    "--untracked-files=normal",
                ],
                text=True,
            )
        ),
        source_sha256={
            str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in source_files
        },
    )
    if not args.inventory:
        data["config_sha256"] = hashlib.sha256(
            Path(args.gym_config).read_bytes()
        ).hexdigest()
    rows = inventory(args.inventory.resolve()) if args.inventory else [run_trial(args)]
    data["rows"] = rows
    args.output.write_text(json.dumps(data, indent=2, default=str) + "\n")
    _write_report(args.output.with_suffix(".md"), rows)
    print(args.output)
    return 0 if args.inventory or rows[0]["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
