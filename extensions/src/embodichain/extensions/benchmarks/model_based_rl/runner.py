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

from collections.abc import Mapping, Sequence
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any, Literal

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
from .evaluators.efficiency import (
    compute_efficiency_summary,
    compute_stability_summary,
    fixed_horizon_auc,
)
from .evaluators.fidelity import build_unrun_fidelity_record
from .registry import (
    load_suite,
    load_task_registry,
    resolve_agent_config,
    resolve_method,
    resolve_task_config_dir,
)
from .reporting import (
    aggregate_records,
    compute_rliable_summary,
    write_report_bundle,
)

__all__ = [
    "collect_environment_metadata",
    "compute_run_fingerprint",
    "extract_eval_history_from_run",
    "run_benchmark_suite",
]

_CG_BPTT_OPTION_KEYS = frozenset(
    {"warmup_steps", "capture_critic_update", "track_episode_stats"}
)


def collect_environment_metadata(
    *,
    device: str = "cuda:0",
    suite: SuiteSpec | None = None,
    checkpoint_selection: str = "latest",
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
        "checkpoint_selection": checkpoint_selection,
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


def extract_eval_history_from_run(
    run_dir: Path,
    *,
    train_summary: Mapping[str, Any] | None = None,
    start_epoch_s: float | None = None,
) -> tuple[list[dict[str, Any]], int, int]:
    """Extract periodic evaluation curves and stability counters from one training run.

    Combines TensorBoard scalar event logs (written by both ``Trainer`` for PPO
    and ``DifferentiableTrainer`` for SHAC/AHAC/Grad-AdvDR, carrying wall-clock
    timestamps) with any in-memory ``train_summary`` returned by
    ``train_from_config``.

    Returns:
        Tuple ``(eval_history, skipped_updates, nan_count)``.
    """
    by_step: dict[int, dict[str, Any]] = {}
    skipped_updates = 0
    nan_count = 0

    logs_dir = run_dir / "logs"
    if logs_dir.is_dir():
        try:
            from tensorboard.backend.event_processing.event_accumulator import (
                EventAccumulator,
            )

            event_dirs = sorted(
                {p.parent for p in logs_dir.rglob("events.out.tfevents.*")}
            )
            for ev_dir in event_dirs:
                acc = EventAccumulator(str(ev_dir), size_guidance={"scalars": 0})
                acc.Reload()
                tags = set(acc.Tags().get("scalars", ()))
                tag_map = {
                    "eval/success_rate": "success_rate",
                    "eval/avg_reward": "avg_reward",
                    "eval/avg_length": "avg_length",
                }
                for tb_tag, key in tag_map.items():
                    if tb_tag not in tags:
                        continue
                    for event in acc.Scalars(tb_tag):
                        step = int(event.step)
                        point = by_step.setdefault(step, {"step": step})
                        point[key] = float(event.value)
                        if start_epoch_s is not None:
                            point["wall_time_s"] = max(
                                0.0, float(event.wall_time) - float(start_epoch_s)
                            )
                if "train/num_skipped_updates" in tags:
                    scalars = acc.Scalars("train/num_skipped_updates")
                    if scalars:
                        skipped_updates = max(skipped_updates, int(scalars[-1].value))
        except Exception:
            pass

    if isinstance(train_summary, Mapping):
        raw_eval_hist = train_summary.get("eval_history")
        if isinstance(raw_eval_hist, Sequence):
            for entry in raw_eval_hist:
                if not isinstance(entry, Mapping):
                    continue
                raw_step = entry.get("global_step", entry.get("step"))
                if raw_step is None:
                    continue
                step = int(raw_step)
                point = by_step.setdefault(step, {"step": step})
                if "eval/success_rate" in entry:
                    point.setdefault("success_rate", float(entry["eval/success_rate"]))
                elif "success_rate" in entry:
                    point.setdefault("success_rate", float(entry["success_rate"]))
                if "eval/avg_reward" in entry:
                    point.setdefault("avg_reward", float(entry["eval/avg_reward"]))
                elif "avg_reward" in entry:
                    point.setdefault("avg_reward", float(entry["avg_reward"]))
                if "eval/avg_length" in entry:
                    point.setdefault("avg_length", float(entry["eval/avg_length"]))
                if "wall_time_s" in entry and entry["wall_time_s"] is not None:
                    point.setdefault("wall_time_s", float(entry["wall_time_s"]))

        raw_train_hist = train_summary.get("train_history")
        if isinstance(raw_train_hist, Sequence):
            for entry in raw_train_hist:
                if not isinstance(entry, Mapping):
                    continue
                if "num_skipped_updates" in entry:
                    skipped_updates = max(
                        skipped_updates, int(entry["num_skipped_updates"])
                    )
                for key, val in entry.items():
                    if str(key).startswith("train/") and isinstance(val, (int, float)):
                        if not math.isfinite(float(val)):
                            nan_count += 1

    eval_history = [by_step[step] for step in sorted(by_step)]
    return eval_history, skipped_updates, nan_count


def _select_run_checkpoint(
    train_out: Mapping[str, Any],
    checkpoint_selection: Literal["latest", "best"],
) -> tuple[str, Path]:
    """Resolve the requested checkpoint role (``latest`` or ``best``) from one run.

    Supports both v1 ``train_result.json`` (``run_dir``, ``checkpoint_path``,
    ``best_checkpoint_path``) and legacy pre-shim ``differentiable_rl.py``
    outputs (``manifest_dir``, ``latest_checkpoint``, ``best_checkpoint``).
    """
    # Isolated validation ranks checkpoints by success outside the trainer.
    if checkpoint_selection == "best" and train_out.get("curve_every_updates"):
        best = train_out.get("best_checkpoint_path")
        if not best or not Path(best).is_file():
            raise FileNotFoundError("Missing best validation checkpoint.")
        return "best", Path(best)
    for dir_key in ("manifest_dir", "run_dir"):
        raw_dir = train_out.get(dir_key)
        if not raw_dir:
            continue
        candidate_dir = Path(str(raw_dir))
        if (candidate_dir / "run-manifest.json").is_file():
            from embodichain.learning.rl.policy_evaluation.manifest import RunManifest

            manifest = RunManifest.load(candidate_dir)
            selected_role, ckpt_path = manifest.select_checkpoint(checkpoint_selection)
            return selected_role, ckpt_path

    if checkpoint_selection == "best":
        for key in ("best_checkpoint_path", "best_checkpoint"):
            best_raw = train_out.get(key)
            if best_raw and Path(str(best_raw)).is_file():
                return "best", Path(str(best_raw))

    for key in ("checkpoint_path", "latest_checkpoint"):
        latest_raw = train_out.get(key)
        if latest_raw and Path(str(latest_raw)).is_file():
            return "latest", Path(str(latest_raw))
    raise FileNotFoundError(
        f"No valid checkpoint found in train result for selection={checkpoint_selection!r}."
    )


def _resolve_eval_configs(
    train_out: Mapping[str, Any],
    run_root: Path,
    fallback_agent_yaml: Path,
) -> tuple[Path, Path | None]:
    """Resolve ``(agent_yaml, optional_gym_config_override)`` for evaluation.

    Handles both v1 ``resolved_yaml`` and legacy pre-shim runs whose saved
    training/gym snapshots are indexed only through ``manifest_dir``.
    """
    resolved_raw = train_out.get("resolved_yaml")
    if resolved_raw and Path(str(resolved_raw)).is_file():
        return Path(str(resolved_raw)), None

    for dir_key in ("manifest_dir", "run_dir"):
        raw_dir = train_out.get(dir_key)
        if not raw_dir:
            continue
        candidate_dir = Path(str(raw_dir))
        if (candidate_dir / "run-manifest.json").is_file():
            from embodichain.learning.rl.policy_evaluation.manifest import RunManifest

            manifest = RunManifest.load(candidate_dir)
            train_cfg = manifest.configs.get("train")
            if train_cfg is not None and train_cfg.is_file():
                gym_cfg = manifest.configs.get("gym")
                return train_cfg, (
                    gym_cfg if gym_cfg is not None and gym_cfg.is_file() else None
                )

    local_resolved = run_root / "resolved_agent.yaml"
    if local_resolved.is_file():
        return local_resolved, None
    return fallback_agent_yaml, None


def _locate_existing_train_result(
    output_dir: Path,
    task_id: str,
    method_id: str,
    seed: int,
    expected_root: Path,
) -> tuple[Path, Path]:
    """Locate ``train_result.json`` for ``--eval-only`` under ``expected_root`` or exact seed dirs."""
    direct = expected_root / "train_result.json"
    if direct.is_file():
        return expected_root, direct

    method_dir = output_dir / "runs" / task_id / method_id
    if method_dir.is_dir():
        candidates: list[Path] = []
        legacy_exact = method_dir / f"seed_{seed}" / "train_result.json"
        if legacy_exact.is_file():
            candidates.append(legacy_exact)
        for fp_match in method_dir.glob(f"seed_{seed}_*/train_result.json"):
            if fp_match.is_file():
                candidates.append(fp_match)
        if candidates:
            chosen = max(candidates, key=lambda p: p.stat().st_mtime)
            return chosen.parent, chosen
    raise FileNotFoundError(f"Missing {direct}; run without --eval-only first.")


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


class _CheckpointValidation:
    """Block at a checkpoint until a fresh process finishes validation."""

    def __init__(self, spec: Mapping[str, Any], agent: Path, start: float) -> None:
        self.spec = spec
        self.agent = agent
        self.start = start
        self.eval_seconds = 0.0
        self.history: list[dict[str, Any]] = []
        self.best: Path | None = None
        self.best_score = -math.inf
        self.stopped = False
        self.latest: Path | None = None

    def __call__(self, checkpoint: Path, step: int) -> bool:
        started = time.perf_counter()
        folder = checkpoint.parent.parent / "validation"
        folder.mkdir(exist_ok=True)
        spec_path = folder / f"step_{step}_spec.json"
        result_path = folder / f"step_{step}.json"
        request = {
            "task_id": self.spec["task_id"],
            "task_spec": self.spec["task_spec"],
            "resolved_yaml": str(self.agent),
            "checkpoint_path": str(checkpoint),
            "device": self.spec["device"],
            "eval_seed": self.spec["val_seed"],
            "eval_episodes": self.spec["eval_episodes"],
            "eval_envs": self.spec["eval_envs"],
            "gym_config_override": self.spec.get("gym_config_override"),
            "result_path": str(result_path),
        }
        spec_path.write_text(json.dumps(request, indent=2), encoding="utf-8")
        _run_subprocess("--_eval-worker", spec_path)
        nominal = json.loads(result_path.read_text(encoding="utf-8"))["nominal"]
        score = nominal.get("eval/success_rate")
        if score is None or not 0.0 <= float(score) <= 1.0:
            raise ValueError(
                f"Invalid validation success rate at step {step}: {score!r}"
            )
        score = float(score)
        elapsed_train_s = max(0.0, started - self.start - self.eval_seconds)
        point = {
            "step": step,
            "wall_time_s": elapsed_train_s,
            "train_only_wall_time_s": elapsed_train_s,
            "success_rate": score,
        }
        for key in ("avg_reward", "avg_length"):
            if nominal.get(f"eval/{key}") is not None:
                point[key] = nominal[f"eval/{key}"]
        self.history.append(point)
        previous_best = self.best
        if score > self.best_score:
            self.best_score, self.best = score, checkpoint
        # The manifest already points to the new checkpoint. Only retire
        # intermediate files created during this validation run.
        obsolete = {self.latest, previous_best} - {None, checkpoint, self.best}
        for old in obsolete:
            if old is not None and old.parent == checkpoint.parent:
                old.unlink(missing_ok=True)
        self.latest = checkpoint
        self.eval_seconds += time.perf_counter() - started
        self.stopped = (
            self.spec["selection_protocol"] == "val_threshold_stop"
            and score >= self.spec["success_threshold"]
        )
        return self.stopped


def _train_worker(spec_path: Path) -> None:
    import torch

    from embodichain.lab.gym.utils.registration import (
        discover_task_packages,
        execute_init_hooks,
    )
    from embodichain.learning.rl.train import train_from_config
    from embodichain.utils.config_paths import resolve_config_path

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
    # Preserve periodic evaluation settings from the agent YAML so in-training
    # learning curves and best checkpoints are recorded on the validation seed.
    if spec.get("val_seed") is not None:
        trainer["eval_seed"] = int(spec["val_seed"])
    trainer["save_freq"] = 0
    trainer["save_frequency_updates"] = 0
    # Resolve gym_config to an absolute path before writing the modified YAML to work_dir.
    trainer["gym_config"] = str(
        resolve_config_path(trainer["gym_config"], base_dir=agent_yaml.parent).resolve()
    )

    overrides = dict(spec.get("trainer_overrides") or {})
    if spec.get("iterations") is not None:
        trainer["iterations"] = int(spec["iterations"])
    if spec.get("num_envs") is not None:
        trainer["num_envs"] = int(spec["num_envs"])
    if (
        spec.get("iterations") is not None or spec.get("num_envs") is not None
    ) and "total_timesteps" not in overrides:
        num_envs_eff = int(trainer.get("num_envs", 64))
        iters_eff = int(trainer.get("iterations", 1))
        step_mult = int(trainer.get("update_horizon", trainer.get("buffer_size", 1)))
        if "total_timesteps" in trainer:
            trainer["total_timesteps"] = iters_eff * step_mult * num_envs_eff
    strip_cg = bool(overrides.pop("__strip_cg_bptt_options__", False))
    for k, v in overrides.items():
        trainer[k] = v
    if strip_cg and isinstance(trainer.get("bptt_options"), dict):
        for k in _CG_BPTT_OPTION_KEYS:
            trainer["bptt_options"].pop(k, None)
    alg_overrides = spec.get("algorithm_overrides")
    if isinstance(alg_overrides, Mapping):
        alg_cfg = cfg.setdefault("algorithm", {}).setdefault("cfg", {})
        for k, v in alg_overrides.items():
            alg_cfg[k] = v

    curve_every = spec.get("curve_every_updates")
    if curve_every:
        # The trainer still owns periodic and final checkpoint saves.
        trainer.update(
            enable_eval=False, save_freq=0, save_frequency_updates=curve_every
        )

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
        torch.cuda.set_device(dev)
        torch.cuda.reset_peak_memory_stats(dev)

    prev_cwd = Path.cwd()
    os.chdir(work_dir)
    t0_epoch = time.time()
    t0 = time.perf_counter()
    train_summary: Any = None
    validation = _CheckpointValidation(spec, resolved_yaml, t0) if curve_every else None
    try:
        train_summary = train_from_config(resolved_yaml, stop_on_checkpoint=validation)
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

    latest_ckpt: Path | None = None
    best_ckpt: Path | None = None
    manifest_path = run_dir / "run-manifest.json"
    if manifest_path.is_file():
        from embodichain.learning.rl.policy_evaluation.manifest import RunManifest

        manifest = RunManifest.load(run_dir)
        latest_ckpt = manifest.checkpoints.get("latest")
        best_ckpt = manifest.checkpoints.get("best")

    if latest_ckpt is None or not latest_ckpt.is_file():
        ckpt_dir = run_dir / "checkpoints"
        candidate = ckpt_dir / "latest.pt"
        if candidate.is_file():
            latest_ckpt = candidate
        else:
            pts = sorted(ckpt_dir.glob("*.pt"), key=lambda p: p.stat().st_mtime)
            if not pts:
                raise FileNotFoundError(f"No checkpoint found in {ckpt_dir}")
            latest_ckpt = pts[-1]

    eval_history, skipped_updates, nan_count = extract_eval_history_from_run(
        run_dir,
        train_summary=train_summary if isinstance(train_summary, Mapping) else None,
        start_epoch_s=t0_epoch,
    )

    if validation is not None:
        if not validation.history:
            raise RuntimeError("No validation checkpoints were produced.")
        eval_history = validation.history
        total_steps = int(eval_history[-1]["step"])
        wall_time_s -= validation.eval_seconds
        best_ckpt = validation.best

    payload = {
        "selection_protocol": spec.get("selection_protocol", "fixed_budget"),
        "validation_seed": spec.get("val_seed"),
        "curve_every_updates": curve_every,
        "validation_time_s": validation.eval_seconds if validation else None,
        "stop_reason": (
            "validation_threshold" if validation and validation.stopped else "budget"
        ),
        "run_dir": str(run_dir),
        "checkpoint_path": str(latest_ckpt),
        "best_checkpoint_path": str(best_ckpt) if best_ckpt is not None else None,
        "resolved_yaml": str(resolved_yaml),
        "total_steps": int(total_steps),
        "num_envs": num_envs,
        "horizon_h": trainer.get("update_horizon"),
        "graph_chunk_size": trainer.get("segment_length"),
        "obs_normalization": trainer.get("normalize_observations"),
        "action_clipping": trainer.get("clip_actions_to_space"),
        "wall_time_s": wall_time_s,
        "train_only_wall_time_s": wall_time_s if validation is not None else None,
        "training_sps": total_steps / max(wall_time_s, 1.0e-9),
        "peak_vram_mb": peak_vram_mb,
        "eval_history": eval_history,
        "skipped_updates": int(skipped_updates),
        "nan_count": int(nan_count),
    }
    result_path.write_text(json.dumps(json_safe(payload), indent=2), encoding="utf-8")


def _task_from_eval_spec(spec: Mapping[str, Any]) -> tuple[TaskSpec, Path]:
    if "task_spec" in spec and isinstance(spec["task_spec"], Mapping):
        raw = dict(spec["task_spec"])
        from .contracts import CriterionSpec

        primary = CriterionSpec(**raw["primary_criterion"])
        strict_raw = raw.get("strict_criterion")
        strict = (
            CriterionSpec(**strict_raw) if isinstance(strict_raw, Mapping) else None
        )
        task = TaskSpec(
            task_id=str(raw["task_id"]),
            env_id=str(raw["env_id"]),
            family=raw["family"],
            track=raw["track"],
            ownership=raw["ownership"],
            config_dir=str(raw["config_dir"]),
            algorithms=tuple(raw["algorithms"]),
            primary_criterion=primary,
            strict_criterion=strict,
            specialist_metrics=tuple(raw.get("specialist_metrics", ())),
            supports_ood_corners=bool(raw.get("supports_ood_corners", False)),
            robustness_perturbation_scale=float(
                raw.get("robustness_perturbation_scale", 0.20)
            ),
            sim_prerequisites=tuple(raw.get("sim_prerequisites", ("rigid_only",))),
            grad_tags=tuple(raw.get("grad_tags", ())),
            action_dim=raw.get("action_dim"),
            isaac_reference_id=raw.get("isaac_reference_id"),
            notes=str(raw.get("notes", "")),
        )
        task.validate()
        return task, resolve_task_config_dir(task)
    task = load_task_registry()[str(spec["task_id"])]
    return task, resolve_task_config_dir(task)


def _eval_worker(spec_path: Path) -> None:
    from .evaluators.task_eval import evaluate_policy_checkpoint

    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    task, config_dir = _task_from_eval_spec(spec)
    gym_override_raw = spec.get("gym_config_override")
    out = evaluate_policy_checkpoint(
        task=task,
        task_config_dir=config_dir,
        agent_yaml=Path(spec["resolved_yaml"]),
        checkpoint_path=Path(spec["checkpoint_path"]),
        gym_config_override=(
            Path(gym_override_raw) if gym_override_raw is not None else None
        ),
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
    task, config_dir = _task_from_eval_spec(spec)
    record = audit_task_gradients(
        task=task,
        task_config_dir=config_dir,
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
    task, config_dir = _task_from_eval_spec(spec)
    record = measure_task_throughput(
        task=task,
        task_config_dir=config_dir,
        device=spec["device"],
        num_envs=int(spec.get("num_envs", 64)),
        horizon_h=int(spec.get("horizon_h", 16)),
        sweep_envs=spec.get("sweep_envs"),
        sweep_horizons=spec.get("sweep_horizons"),
    )
    Path(spec["result_path"]).write_text(
        json.dumps(json_safe(asdict(record)), indent=2), encoding="utf-8"
    )


def _attach_common_fixed_wall_time_auc(run_records: list[dict[str, Any]]) -> None:
    """Attach per-task shared-horizon ``fixed_wall_time_auc`` across runs."""
    by_task: dict[str, list[tuple[dict[str, Any], list[float], list[float]]]] = {}
    for rec in run_records:
        if rec.get("status") not in ("completed", "passed"):
            continue
        hist = rec.get("eval_history") or []
        xs: list[float] = []
        ys: list[float] = []
        for pt in hist:
            raw_t = pt.get(
                "train_only_wall_time_s",
                pt.get("train_wall_sec", pt.get("wall_time_s")),
            )
            raw_y = pt.get("success_rate")
            if raw_t is None or raw_y is None:
                continue
            tf, yf = float(raw_t), float(raw_y)
            if math.isfinite(tf) and math.isfinite(yf) and tf >= 0.0:
                xs.append(tf)
                ys.append(yf)
        if xs and max(xs) > 0.0:
            by_task.setdefault(str(rec["task_id"]), []).append((rec, xs, ys))

    for entries in by_task.values():
        common_budget = min(max(xs) for _, xs, _ in entries)
        if common_budget <= 0.0:
            continue
        for rec, xs, ys in entries:
            eff = rec.get("efficiency")
            if not isinstance(eff, dict):
                continue
            eff["fixed_wall_time_budget_s"] = float(common_budget)
            eff["fixed_wall_time_auc"] = fixed_horizon_auc(xs, ys, budget=common_budget)


def run_benchmark_suite(
    suite: str | Path | SuiteSpec,
    *,
    output_dir: Path,
    device: str = "cuda:0",
    tasks_override: Sequence[str] | None = None,
    methods_override: Sequence[str] | None = None,
    task_methods_override: Mapping[str, Sequence[str]] | None = None,
    extra_tasks: Mapping[str, TaskSpec] | None = None,
    seeds_override: Sequence[int] | None = None,
    iterations_override: int | None = None,
    num_envs_override: int | None = None,
    eval_episodes_override: int | None = None,
    eval_envs: int = 32,
    checkpoint_selection: Literal["latest", "best"] = "latest",
    curve_every_updates: int | None = None,
    early_stop: bool | None = None,
    eval_only: bool = False,
    resume: bool = False,
    save_traces: bool = False,
) -> BenchmarkReport:
    """Execute a suite with separate validation and held-out evaluation.

    Set ``curve_every_updates`` to validate periodic checkpoints out of process.
    ``early_stop`` overrides the suite selection protocol without mutating it.
    Fixed-budget runs never stop on a validation score.
    """
    if checkpoint_selection not in ("latest", "best"):
        raise ValueError(
            f"checkpoint_selection must be 'latest' or 'best', got {checkpoint_selection!r}."
        )
    suite_spec = suite if isinstance(suite, SuiteSpec) else load_suite(suite)
    if early_stop is not None:
        suite_spec = suite_spec.replace(
            selection_protocol="val_threshold_stop" if early_stop else "fixed_budget"
        )
    suite_spec.validate()
    if curve_every_updates is not None and curve_every_updates <= 0:
        raise ValueError("curve_every_updates must be positive.")
    if (
        suite_spec.selection_protocol == "val_threshold_stop"
        and curve_every_updates is None
    ):
        curve_every_updates = 10
    if curve_every_updates and suite_spec.val_seed == suite_spec.eval_seed:
        raise ValueError(
            "Isolated validation requires separate validation and held-out seeds."
        )
    if not 0 <= suite_spec.success_threshold <= 1:
        raise ValueError("success_threshold must be in [0, 1].")
    registry: dict[str, TaskSpec] = dict(load_task_registry())
    if extra_tasks:
        for tid, tspec in extra_tasks.items():
            tspec.validate()
            registry[tid] = tspec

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
    metadata = collect_environment_metadata(
        device=device,
        suite=suite_spec,
        checkpoint_selection=checkpoint_selection,
    )

    if curve_every_updates and (eval_episodes <= 0 or eval_envs <= 0):
        raise ValueError("Validation requires positive episode and environment counts.")
    metadata["curve_every_updates"] = curve_every_updates
    metadata["eval_episodes"] = eval_episodes
    validation_settings: dict[str, Any] = {}
    if curve_every_updates:
        validation_settings = {
            "curve_every_updates": curve_every_updates,
            "eval_episodes": eval_episodes,
            "eval_envs": eval_envs,
            "success_threshold": suite_spec.success_threshold,
        }

    gradient_audits: list[dict[str, Any]] = []
    throughput_records: list[dict[str, Any]] = []
    run_records: list[dict[str, Any]] = []

    for task_id in task_ids:
        task: TaskSpec = registry[task_id]
        config_dir = resolve_task_config_dir(task)
        task_spec_payload = json_safe(asdict(task))

        if suite_spec.enable_gradient_audit and not eval_only:
            g_dir = output_dir / "gradient_audits" / task_id
            g_dir.mkdir(parents=True, exist_ok=True)
            g_res = g_dir / "gradient_audit.json"
            if not (resume and g_res.is_file()):
                g_spec = g_dir / "spec.json"
                g_spec.write_text(
                    json.dumps(
                        {
                            "task_id": task_id,
                            "task_spec": task_spec_payload,
                            "device": device,
                            "result_path": str(g_res),
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                _run_subprocess("--_grad-worker", g_spec)
            gradient_audits.append(json.loads(g_res.read_text(encoding="utf-8")))

        if suite_spec.enable_throughput_bench and not eval_only:
            t_dir = output_dir / "throughput" / task_id
            t_dir.mkdir(parents=True, exist_ok=True)
            t_res = t_dir / "throughput.json"
            if not (resume and t_res.is_file()):
                t_spec = t_dir / "spec.json"
                t_spec.write_text(
                    json.dumps(
                        {
                            "task_id": task_id,
                            "task_spec": task_spec_payload,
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

        selected_methods = (
            tuple(task_methods_override[task_id])
            if task_methods_override is not None and task_id in task_methods_override
            else method_ids
        )

        for method_id in selected_methods:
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
                train_fp = compute_run_fingerprint(
                    {
                        "schema": SCHEMA_VERSION,
                        "task_id": task_id,
                        "config_dir": str(config_dir),
                        "method_id": method_id,
                        "seed": seed,
                        "iterations": eff_iters,
                        "num_envs": eff_envs,
                        "val_seed": suite_spec.val_seed,
                        "selection_protocol": suite_spec.selection_protocol,
                        "dexsim": metadata.get("dexsim_version"),
                        **validation_settings,
                    }
                )
                eval_ood_corners = (
                    suite_spec.enable_robustness and task.supports_ood_corners
                )
                eval_mass_friction = (
                    suite_spec.enable_robustness and not task.supports_ood_corners
                )
                eval_fp = compute_run_fingerprint(
                    {
                        "train_fp": train_fp,
                        "checkpoint_selection": checkpoint_selection,
                        "eval_episodes": eval_episodes,
                        "eval_envs": int(eval_envs),
                        "eval_seed": suite_spec.eval_seed,
                        "eval_ood_corners": eval_ood_corners,
                        "eval_mass_friction": eval_mass_friction,
                        "save_traces": bool(save_traces),
                        "success_threshold": suite_spec.success_threshold,
                        "sustain_evals": suite_spec.sustain_evals,
                    }
                )
                run_root = (
                    output_dir
                    / "runs"
                    / task_id
                    / method_id
                    / f"seed_{seed}_{train_fp}"
                )
                record_path = run_root / f"run_record_{eval_fp}.json"
                if resume and not eval_only and record_path.is_file():
                    cached = json.loads(record_path.read_text(encoding="utf-8"))
                    if cached.get("status") != "crashed":
                        run_records.append(cached)
                        continue

                try:
                    if eval_only:
                        run_root, train_res_path = _locate_existing_train_result(
                            output_dir, task_id, method_id, seed, run_root
                        )
                        record_path = run_root / f"run_record_{eval_fp}.json"
                    else:
                        run_root.mkdir(parents=True, exist_ok=True)
                        train_res_path = run_root / "train_result.json"
                        if not (resume and train_res_path.is_file()):
                            train_spec_path = run_root / "train_spec.json"
                            train_spec_path.write_text(
                                json.dumps(
                                    {
                                        "task_id": task_id,
                                        "method_id": method_id,
                                        "agent_yaml": str(agent_yaml),
                                        "task_spec": task_spec_payload,
                                        "selection_protocol": suite_spec.selection_protocol,
                                        **validation_settings,
                                        "trainer_overrides": overrides,
                                        "work_dir": str(run_root),
                                        "result_path": str(train_res_path),
                                        "seed": seed,
                                        "val_seed": suite_spec.val_seed,
                                        "device": device,
                                        "iterations": eff_iters,
                                        "num_envs": eff_envs,
                                    },
                                    indent=2,
                                ),
                                encoding="utf-8",
                            )
                            _run_subprocess("--_train-worker", train_spec_path)

                    train_out = json.loads(train_res_path.read_text(encoding="utf-8"))
                    if (
                        train_out.get("curve_every_updates")
                        and train_out.get("validation_seed", suite_spec.val_seed)
                        != suite_spec.val_seed
                    ):
                        raise ValueError("Saved run uses a different validation seed.")
                    if (
                        train_out.get("selection_protocol", "fixed_budget")
                        != suite_spec.selection_protocol
                    ):
                        raise ValueError(
                            "Saved run uses a different selection protocol."
                        )
                    selected_tag, selected_ckpt = _select_run_checkpoint(
                        train_out, checkpoint_selection
                    )
                    eval_agent_yaml, eval_gym_override = _resolve_eval_configs(
                        train_out, run_root, agent_yaml
                    )

                    eval_res_path = run_root / f"eval_result_{eval_fp}.json"
                    eval_spec_path = run_root / f"eval_spec_{eval_fp}.json"
                    eval_spec_path.write_text(
                        json.dumps(
                            {
                                "task_id": task_id,
                                "task_spec": task_spec_payload,
                                "resolved_yaml": str(eval_agent_yaml),
                                "gym_config_override": (
                                    str(eval_gym_override)
                                    if eval_gym_override is not None
                                    else None
                                ),
                                "checkpoint_path": str(selected_ckpt),
                                "device": device,
                                "eval_episodes": eval_episodes,
                                "eval_envs": int(eval_envs),
                                "eval_seed": suite_spec.eval_seed,
                                "eval_ood_corners": eval_ood_corners,
                                "eval_mass_friction": eval_mass_friction,
                                "save_traces": bool(save_traces),
                                "result_path": str(eval_res_path),
                            },
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                    _run_subprocess("--_eval-worker", eval_spec_path)
                    eval_out = json.loads(eval_res_path.read_text(encoding="utf-8"))

                    eval_history = train_out.get("eval_history") or []
                    efficiency = compute_efficiency_summary(
                        eval_history,
                        metric_key="success_rate",
                        threshold=suite_spec.success_threshold,
                        sustain_evals=suite_spec.sustain_evals,
                    )
                    stability = compute_stability_summary(
                        eval_history,
                        metric_key="success_rate",
                        threshold=suite_spec.success_threshold,
                        nan_count=int(train_out.get("nan_count", 0)),
                        skipped_updates=int(train_out.get("skipped_updates", 0)),
                    )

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
                    raw_sps = train_out.get("training_sps", train_out.get("sps"))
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
                        total_steps=int(train_out.get("total_steps", 0)),
                        wall_time_s=float(train_out.get("wall_time_s", 0.0)),
                        train_only_wall_time_s=(
                            float(train_out["train_only_wall_time_s"])
                            if train_out.get("train_only_wall_time_s") is not None
                            else efficiency.train_only_wall_time_s
                        ),
                        training_sps=(float(raw_sps) if raw_sps is not None else None),
                        peak_vram_mb=(
                            float(train_out["peak_vram_mb"])
                            if train_out.get("peak_vram_mb") is not None
                            else None
                        ),
                        primary_success_rate=(float(suc) if suc is not None else None),
                        strict_success_rate=eval_out.get("strict_success_rate"),
                        avg_return=(
                            float(nom["eval/avg_reward"])
                            if nom.get("eval/avg_reward") is not None
                            else None
                        ),
                        avg_episode_length=(
                            float(nom["eval/avg_length"])
                            if nom.get("eval/avg_length") is not None
                            else None
                        ),
                        raw_return=(
                            float(nom["eval/raw_reward"])
                            if nom.get("eval/raw_reward") is not None
                            else None
                        ),
                        action_dim=task.action_dim,
                        physical_quality=eval_out.get("physical_quality") or {},
                        specialist_metrics=eval_out.get("specialist_metrics") or {},
                        efficiency=efficiency,
                        stability=stability,
                        fidelity=build_unrun_fidelity_record(task),
                        checkpoint_tag=selected_tag,
                        checkpoint_path=str(selected_ckpt),
                    ).to_dict()
                    if eval_out.get("robustness") is not None:
                        rec_dict["robustness"] = eval_out["robustness"]
                    rec_dict["eval"] = eval_out
                    rec_dict["eval_history"] = eval_history
                    for key in (
                        "stop_reason",
                        "curve_every_updates",
                        "validation_time_s",
                    ):
                        if key in train_out:
                            rec_dict[key] = train_out[key]
                except Exception as exc:
                    run_root.mkdir(parents=True, exist_ok=True)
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

                serialized = json.dumps(json_safe(rec_dict), indent=2)
                record_path.write_text(serialized, encoding="utf-8")
                (run_root / "run_record.json").write_text(serialized, encoding="utf-8")
                run_records.append(rec_dict)

    _attach_common_fixed_wall_time_auc(run_records)
    aggregates = aggregate_records(run_records)
    metadata["rliable_summary"] = compute_rliable_summary(run_records)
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
