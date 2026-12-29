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

"""Isolated subprocess runner and resumable orchestration for Model-Based RL."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any

import yaml

from .contracts import (
    BenchmarkReport,
    RunProvenance,
    RunRecord,
    SCHEMA_VERSION,
    SuiteSpec,
    TaskSpec,
    json_safe,
)
from .evaluators.fidelity import build_unrun_fidelity_record
from .registry import (
    load_suite,
    load_task_registry,
    resolve_agent_config,
    resolve_method,
    resolve_task_config_dir,
)
from .reporting import aggregate_records, write_report_bundle

__all__ = [
    "collect_environment_metadata",
    "compute_run_fingerprint",
    "run_benchmark_suite",
]

_CG_BPTT_OPTION_KEYS = frozenset(
    {"warmup_steps", "capture_critic_update", "track_episode_stats"}
)


def collect_environment_metadata(
    *,
    device: str = "cuda:0",
    suite: SuiteSpec | None = None,
) -> dict[str, Any]:
    """Collect software, git, and GPU provenance for a benchmark invocation."""
    git_commit: str | None = None
    try:
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        pass

    gpu_name = "cpu"
    torch_version = "unknown"
    try:
        import torch

        torch_version = torch.__version__
        if device.startswith("cuda") and torch.cuda.is_available():
            dev = torch.device(device)
            gpu_name = torch.cuda.get_device_name(dev)
    except Exception:
        pass

    dexsim_version: str | None = None
    try:
        import dexsim

        dexsim_version = getattr(dexsim, "__version__", None)
    except Exception:
        pass

    meta: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": torch_version,
        "dexsim_version": dexsim_version,
        "gpu_name": gpu_name,
        "git_commit": git_commit,
    }
    if suite is not None:
        meta.update(
            {
                "suite_id": suite.suite_id,
                "track": suite.track,
                "selection_protocol": suite.selection_protocol,
                "eval_episodes": suite.eval_episodes,
                "eval_seed": suite.eval_seed,
                "val_seed": suite.val_seed,
                "seeds": list(suite.seeds),
            }
        )
    return meta


def compute_run_fingerprint(spec: dict[str, Any]) -> str:
    """Compute a stable SHA-256 fingerprint for resumable checkpoint matching."""
    canonical = json.dumps(json_safe(spec), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _find_latest_run_dir(work_dir: Path) -> Path:
    outputs_dir = work_dir / "outputs"
    if not outputs_dir.is_dir():
        raise FileNotFoundError(f"Expected training outputs directory at {outputs_dir}")
    candidates = sorted(
        (p for p in outputs_dir.iterdir() if p.is_dir()),
        key=lambda p: p.stat().st_mtime,
    )
    if not candidates:
        raise FileNotFoundError(f"No run directories created under {outputs_dir}")
    return candidates[-1]


def _run_subprocess(worker_flag: str, spec_path: Path) -> None:
    cmd = [
        sys.executable,
        "-m",
        "embodichain.extensions.benchmarks.model_based_rl.cli",
        worker_flag,
        str(spec_path),
    ]
    completed = subprocess.run(cmd, check=False)
    if completed.returncode != 0:
        raise RuntimeError(
            f"Worker {' '.join(cmd)} exited with status {completed.returncode}"
        )


def _train_worker(spec_path: Path) -> None:
    import torch

    from embodichain.lab.gym.utils.registration import (
        discover_task_packages,
        execute_init_hooks,
    )
    from embodichain.learning.rl.train import train_from_config

    from .tasks import register_tasks

    discover_task_packages()
    execute_init_hooks()
    register_tasks()

    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    agent_yaml = Path(spec["agent_yaml"])
    work_dir = Path(spec["work_dir"])
    work_dir.mkdir(parents=True, exist_ok=True)
    result_path = Path(spec["result_path"])

    cfg = yaml.safe_load(agent_yaml.read_text(encoding="utf-8"))
    trainer = cfg["trainer"]
    trainer["seed"] = int(spec["seed"])
    trainer["device"] = spec["device"]
    trainer["exp_name"] = f"{spec['task_id']}_{spec['method_id']}_s{spec['seed']}"
    trainer["use_wandb"] = False
    trainer["enable_eval"] = False
    trainer["save_freq"] = 0
    trainer["save_frequency_updates"] = 0
    # Resolve gym_config to an absolute path before writing the modified YAML to work_dir.
    from embodichain.utils.config_paths import resolve_config_path

    trainer["gym_config"] = str(
        resolve_config_path(trainer["gym_config"], base_dir=agent_yaml.parent).resolve()
    )

    if spec.get("iterations") is not None:
        trainer["iterations"] = int(spec["iterations"])
    if spec.get("num_envs") is not None:
        trainer["num_envs"] = int(spec["num_envs"])

    overrides = dict(spec.get("trainer_overrides") or {})
    strip_cg = bool(overrides.pop("__strip_cg_bptt_options__", False))
    for k, v in overrides.items():
        trainer[k] = v
    if strip_cg and isinstance(trainer.get("bptt_options"), dict):
        for k in _CG_BPTT_OPTION_KEYS:
            trainer["bptt_options"].pop(k, None)

    resolved_yaml = work_dir / "resolved_agent.yaml"
    resolved_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    num_envs = int(trainer.get("num_envs", 64))
    iterations = int(trainer.get("iterations", 1))
    if "update_horizon" in trainer:
        total_steps = iterations * int(trainer["update_horizon"]) * num_envs
    else:
        total_steps = iterations * int(trainer.get("buffer_size", 1)) * num_envs

    dev = torch.device(spec["device"])
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    prev_cwd = Path.cwd()
    os.chdir(work_dir)
    t0 = time.perf_counter()
    try:
        train_from_config(resolved_yaml)
    finally:
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        wall_time_s = time.perf_counter() - t0
        os.chdir(prev_cwd)

    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0)
        if dev.type == "cuda"
        else 0.0
    )
    run_dir = _find_latest_run_dir(work_dir)
    ckpt_dir = run_dir / "checkpoints"
    latest_ckpt = ckpt_dir / "latest.pt"
    if not latest_ckpt.is_file():
        pts = sorted(ckpt_dir.glob("*.pt"), key=lambda p: p.stat().st_mtime)
        if not pts:
            raise FileNotFoundError(f"No checkpoint found in {ckpt_dir}")
        latest_ckpt = pts[-1]

    payload = {
        "run_dir": str(run_dir),
        "checkpoint_path": str(latest_ckpt),
        "resolved_yaml": str(resolved_yaml),
        "total_steps": int(total_steps),
        "num_envs": num_envs,
        "horizon_h": trainer.get("update_horizon"),
        "graph_chunk_size": trainer.get("segment_length"),
        "obs_normalization": trainer.get("normalize_observations"),
        "action_clipping": trainer.get("clip_actions_to_space"),
        "wall_time_s": wall_time_s,
        "training_sps": total_steps / max(wall_time_s, 1.0e-9),
        "peak_vram_mb": peak_vram_mb,
    }
    result_path.write_text(json.dumps(json_safe(payload), indent=2), encoding="utf-8")


def _eval_worker(spec_path: Path) -> None:
    from .evaluators.task_eval import evaluate_policy_checkpoint

    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    task = load_task_registry()[spec["task_id"]]
    config_dir = resolve_task_config_dir(task)
    out = evaluate_policy_checkpoint(
        task=task,
        task_config_dir=config_dir,
        agent_yaml=Path(spec["resolved_yaml"]),
        checkpoint_path=Path(spec["checkpoint_path"]),
        device=spec["device"],
        num_episodes=int(spec["eval_episodes"]),
        num_eval_envs=int(spec["eval_envs"]),
        eval_seed=int(spec["eval_seed"]),
        eval_ood_corners=bool(spec.get("eval_ood_corners", False)),
        eval_mass_friction=bool(spec.get("eval_mass_friction", False)),
        save_traces=bool(spec.get("save_traces", False)),
    )
    Path(spec["result_path"]).write_text(
        json.dumps(json_safe(out), indent=2), encoding="utf-8"
    )


def _grad_worker(spec_path: Path) -> None:
    from .evaluators.gradient import audit_task_gradients

    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    task = load_task_registry()[spec["task_id"]]
    record = audit_task_gradients(
        task=task,
        task_config_dir=resolve_task_config_dir(task),
        device=spec["device"],
        num_envs=int(spec.get("num_envs", 8)),
        horizon_steps=int(spec.get("horizon_steps", 6)),
        rel_err_tol=float(spec.get("rel_err_tol", 1.0e-2)),
    )
    Path(spec["result_path"]).write_text(
        json.dumps(json_safe(asdict(record)), indent=2), encoding="utf-8"
    )


def _throughput_worker(spec_path: Path) -> None:
    from .evaluators.throughput import measure_task_throughput

    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    task = load_task_registry()[spec["task_id"]]
    record = measure_task_throughput(
        task=task,
        task_config_dir=resolve_task_config_dir(task),
        device=spec["device"],
        num_envs=int(spec.get("num_envs", 64)),
        horizon_h=int(spec.get("horizon_h", 16)),
        sweep_envs=spec.get("sweep_envs"),
        sweep_horizons=spec.get("sweep_horizons"),
    )
    Path(spec["result_path"]).write_text(
        json.dumps(json_safe(asdict(record)), indent=2), encoding="utf-8"
    )


def run_benchmark_suite(
    suite: str | Path | SuiteSpec,
    *,
    output_dir: Path,
    device: str = "cuda:0",
    tasks_override: Sequence[str] | None = None,
    methods_override: Sequence[str] | None = None,
    seeds_override: Sequence[int] | None = None,
    iterations_override: int | None = None,
    num_envs_override: int | None = None,
    eval_episodes_override: int | None = None,
    eval_envs: int = 32,
    resume: bool = False,
    save_traces: bool = False,
) -> BenchmarkReport:
    """Execute one Model-Based RL benchmark suite in isolated worker processes."""
    suite_spec = suite if isinstance(suite, SuiteSpec) else load_suite(suite)
    registry = load_task_registry()

    task_ids = tuple(tasks_override) if tasks_override else suite_spec.tasks
    method_ids = tuple(methods_override) if methods_override else suite_spec.methods
    seeds = (
        tuple(int(s) for s in seeds_override) if seeds_override else suite_spec.seeds
    )
    eval_episodes = (
        int(eval_episodes_override)
        if eval_episodes_override is not None
        else suite_spec.eval_episodes
    )
    eff_iters = (
        iterations_override
        if iterations_override is not None
        else suite_spec.iterations_override
    )
    eff_envs = (
        num_envs_override
        if num_envs_override is not None
        else suite_spec.num_envs_override
    )

    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = collect_environment_metadata(device=device, suite=suite_spec)

    gradient_audits: list[dict[str, Any]] = []
    throughput_records: list[dict[str, Any]] = []
    run_records: list[dict[str, Any]] = []

    for task_id in task_ids:
        task: TaskSpec = registry[task_id]
        config_dir = resolve_task_config_dir(task)

        if suite_spec.enable_gradient_audit:
            g_dir = output_dir / "gradient_audits" / task_id
            g_dir.mkdir(parents=True, exist_ok=True)
            g_res = g_dir / "gradient_audit.json"
            if not (resume and g_res.is_file()):
                g_spec = g_dir / "spec.json"
                g_spec.write_text(
                    json.dumps(
                        {
                            "task_id": task_id,
                            "device": device,
                            "result_path": str(g_res),
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                _run_subprocess("--_grad-worker", g_spec)
            gradient_audits.append(json.loads(g_res.read_text(encoding="utf-8")))

        if suite_spec.enable_throughput_bench:
            t_dir = output_dir / "throughput" / task_id
            t_dir.mkdir(parents=True, exist_ok=True)
            t_res = t_dir / "throughput.json"
            if not (resume and t_res.is_file()):
                t_spec = t_dir / "spec.json"
                t_spec.write_text(
                    json.dumps(
                        {
                            "task_id": task_id,
                            "device": device,
                            "num_envs": eff_envs or 64,
                            "horizon_h": 16,
                            "result_path": str(t_res),
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                _run_subprocess("--_throughput-worker", t_spec)
            throughput_records.append(json.loads(t_res.read_text(encoding="utf-8")))

        for method_id in method_ids:
            method = resolve_method(method_id)
            try:
                agent_yaml, overrides = resolve_agent_config(config_dir, method_id)
            except FileNotFoundError:
                # Record missing recipe explicitly as not_run (never 0%).
                for seed in seeds:
                    rec = RunRecord(
                        task_id=task.task_id,
                        env_id=task.env_id,
                        family=task.family,
                        track=task.track,
                        method_id=method.method_id,
                        method_family=method.family,
                        runtime_backend=method.runtime_backend,
                        seed=seed,
                        status="not_run",
                        fidelity=build_unrun_fidelity_record(task),
                        error=f"No agent config for method {method_id!r} on task {task_id!r}.",
                    )
                    run_records.append(rec.to_dict())
                continue

            for seed in seeds:
                fp = compute_run_fingerprint(
                    {
                        "schema": SCHEMA_VERSION,
                        "task_id": task_id,
                        "method_id": method_id,
                        "seed": seed,
                        "iterations": eff_iters,
                        "num_envs": eff_envs,
                        "eval_episodes": eval_episodes,
                        "eval_seed": suite_spec.eval_seed,
                        "dexsim": metadata.get("dexsim_version"),
                    }
                )
                run_root = (
                    output_dir / "runs" / task_id / method_id / f"seed_{seed}_{fp}"
                )
                record_path = run_root / "run_record.json"
                if resume and record_path.is_file():
                    run_records.append(
                        json.loads(record_path.read_text(encoding="utf-8"))
                    )
                    continue

                run_root.mkdir(parents=True, exist_ok=True)
                train_res_path = run_root / "train_result.json"
                train_spec_path = run_root / "train_spec.json"
                train_spec_path.write_text(
                    json.dumps(
                        {
                            "task_id": task_id,
                            "method_id": method_id,
                            "agent_yaml": str(agent_yaml),
                            "trainer_overrides": overrides,
                            "work_dir": str(run_root),
                            "result_path": str(train_res_path),
                            "seed": seed,
                            "device": device,
                            "iterations": eff_iters,
                            "num_envs": eff_envs,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                try:
                    _run_subprocess("--_train-worker", train_spec_path)
                    train_out = json.loads(train_res_path.read_text(encoding="utf-8"))

                    eval_res_path = run_root / "eval_result.json"
                    eval_spec_path = run_root / "eval_spec.json"
                    eval_spec_path.write_text(
                        json.dumps(
                            {
                                "task_id": task_id,
                                "resolved_yaml": train_out["resolved_yaml"],
                                "checkpoint_path": train_out["checkpoint_path"],
                                "device": device,
                                "eval_episodes": eval_episodes,
                                "eval_envs": eval_envs,
                                "eval_seed": suite_spec.eval_seed,
                                "eval_ood_corners": suite_spec.enable_robustness
                                and task.supports_ood_corners,
                                "eval_mass_friction": suite_spec.enable_robustness
                                and not task.supports_ood_corners,
                                "save_traces": save_traces,
                                "result_path": str(eval_res_path),
                            },
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                    _run_subprocess("--_eval-worker", eval_spec_path)
                    eval_out = json.loads(eval_res_path.read_text(encoding="utf-8"))

                    nom = eval_out.get("nominal") or {}
                    suc = nom.get("eval/success_rate")
                    status = (
                        "passed"
                        if suc is not None
                        and float(suc) >= suite_spec.success_threshold
                        else "completed"
                    )
                    provenance = RunProvenance(
                        git_sha=metadata.get("git_commit"),
                        dexsim_version=metadata.get("dexsim_version"),
                        torch_version=metadata.get("torch_version"),
                        gpu_name=metadata.get("gpu_name"),
                        num_envs=train_out.get("num_envs"),
                        horizon_h=train_out.get("horizon_h"),
                        graph_chunk_size=train_out.get("graph_chunk_size"),
                        runtime_backend=method.runtime_backend,
                        model_seed=seed,
                        rollout_seed=seed,
                        eval_seed=suite_spec.eval_seed,
                        val_seed=suite_spec.val_seed,
                        obs_normalization=train_out.get("obs_normalization"),
                        action_clipping=train_out.get("action_clipping"),
                        selection_protocol=suite_spec.selection_protocol,
                    )
                    rec_dict = RunRecord(
                        task_id=task.task_id,
                        env_id=task.env_id,
                        family=task.family,
                        track=task.track,
                        method_id=method.method_id,
                        method_family=method.family,
                        runtime_backend=method.runtime_backend,
                        seed=seed,
                        status=status,  # type: ignore[arg-type]
                        provenance=provenance,
                        total_steps=int(train_out["total_steps"]),
                        wall_time_s=float(train_out["wall_time_s"]),
                        training_sps=float(train_out["training_sps"]),
                        peak_vram_mb=float(train_out["peak_vram_mb"]),
                        primary_success_rate=(float(suc) if suc is not None else None),
                        strict_success_rate=eval_out.get("strict_success_rate"),
                        avg_return=(
                            float(nom["eval/avg_reward"])
                            if "eval/avg_reward" in nom
                            else None
                        ),
                        avg_episode_length=(
                            float(nom["eval/avg_length"])
                            if "eval/avg_length" in nom
                            else None
                        ),
                        specialist_metrics=eval_out.get("specialist_metrics") or {},
                        fidelity=build_unrun_fidelity_record(task),
                        checkpoint_path=train_out["checkpoint_path"],
                    ).to_dict()
                    if eval_out.get("robustness") is not None:
                        rec_dict["robustness"] = eval_out["robustness"]
                    rec_dict["eval"] = eval_out
                except Exception as exc:
                    rec_dict = RunRecord(
                        task_id=task.task_id,
                        env_id=task.env_id,
                        family=task.family,
                        track=task.track,
                        method_id=method.method_id,
                        method_family=method.family,
                        runtime_backend=method.runtime_backend,
                        seed=seed,
                        status="crashed",
                        fidelity=build_unrun_fidelity_record(task),
                        error=str(exc),
                    ).to_dict()

                record_path.write_text(
                    json.dumps(json_safe(rec_dict), indent=2), encoding="utf-8"
                )
                run_records.append(rec_dict)

    aggregates = aggregate_records(run_records)
    report = BenchmarkReport(
        schema_version=SCHEMA_VERSION,
        suite_id=suite_spec.suite_id,
        track=suite_spec.track,
        selection_protocol=suite_spec.selection_protocol,
        created_at=metadata["timestamp_utc"],
        metadata=metadata,
        runs=run_records,
        aggregates=aggregates,
        gradient_audits=gradient_audits,
        throughput_records=throughput_records,
    )
    write_report_bundle(output_dir, report.to_dict())
    return report
