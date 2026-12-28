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
"""Measure EmbodiChain locomotion rollout and PPO optimizer throughput on CUDA."""

from __future__ import annotations

import argparse
from collections.abc import Callable
import gc
import importlib
import importlib.metadata
import json
import math
from pathlib import Path
import statistics
import time
from typing import Any

__all__ = ["main"]

BACKENDS = {
    "default": "Dexsim Default CUDA",
    "newton": "Dexsim Newton CUDA",
    "newton_neural": "Newton Neural CUDA",
}
TASK_DIR = (
    Path(__file__).resolve().parents[3]
    / "extensions/src/embodichain/extensions/tasks/configs/tasks/locomotion/velocity/g1_flat"
)


class _GCMonitor:
    """Count process-wide collections without retaining per-event objects."""

    def __init__(self) -> None:
        self.phase = "outside"
        self.phases = {
            name: {"collections": [0, 0, 0], "wall_s": [0.0, 0.0, 0.0]}
            for name in ("outside", "create_runtime", "rollout", "ppo_update")
        }
        self._starts: list[float | None] = [None, None, None]
        self._owners = [self.phases["outside"]] * 3
        self._callback = self._record

    def start(self) -> None:
        """Capture the existing GC state before installing the callback."""
        self.initial = {
            "enabled": gc.isenabled(),
            "thresholds": gc.get_threshold(),
            "counts": gc.get_count(),
            "stats": gc.get_stats(),
        }
        gc.callbacks.append(self._callback)

    def close(self) -> None:
        """Remove only this monitor, including after a failed benchmark."""
        gc.callbacks.remove(self._callback)

    def _record(self, event: str, info: dict[str, int]) -> None:
        generation = info["generation"]
        if event == "start":
            self._owners[generation] = self.phases[self.phase]
            self._starts[generation] = time.perf_counter()
        else:
            start = self._starts[generation]
            if start is None:
                # The monitor can be installed while another collection is active.
                return
            elapsed = time.perf_counter() - start
            self._starts[generation] = None
            owner = self._owners[generation]
            owner["collections"][generation] += 1
            owner["wall_s"][generation] += elapsed

    def snapshot(self, phase: str) -> dict[str, list]:
        """Copy counters outside the timed operation."""
        return {key: values.copy() for key, values in self.phases[phase].items()}

    def delta(self, phase: str, before: dict[str, list]) -> dict[str, list]:
        """Return collections that started in this measured phase."""
        return {
            key: [value - old for value, old in zip(values, before[key], strict=True)]
            for key, values in self.phases[phase].items()
        }

    def result(self) -> dict:
        """Describe the observation scope separately from latency measurements."""
        return {
            "method": "gc.callbacks; fixed per-generation counters",
            "scope": "Before runtime setup through runtime.close; phase attribution at collection start",
            "outside_scope": "Imports, checks, resource sampling, checkpoint and cleanup outside timed phases",
            "initial": self.initial,
            "final_counts": gc.get_count(),
            "phases": self.phases,
        }


def _load_config(
    task_dir: Path,
    backend: str,
    envs: int | None,
    steps: int,
    *,
    path: Path | None = None,
) -> dict:
    import yaml

    suffix = ".newton" if backend == "newton" else ""
    config_path = path or task_dir / f"agents/ppo{suffix}.yaml"
    config = yaml.safe_load(config_path.read_text())
    if path is None:
        gym_config = (task_dir / f"env{suffix}.yaml").absolute()
    else:
        from embodichain.learning.rl.runtime import _resolve_config_reference

        gym_config = _resolve_config_reference(
            config["trainer"]["gym_config"],
            base_dir=config_path.absolute().parent,
        )
    if envs is None:
        envs = int(config["trainer"]["num_envs"])
    config["trainer"].update(
        gym_config=str(gym_config.absolute()),
        num_envs=envs,
        buffer_size=steps,
    )
    mini_batches = config["algorithm"]["cfg"]["num_mini_batches"]
    if envs * steps < mini_batches or envs * steps % mini_batches:
        raise ValueError("Rollout size must be divisible by num_mini_batches")
    config["algorithm"]["cfg"]["batch_size"] = envs * steps // mini_batches
    return config


def _build_trainer(runtime: Any, config: dict, output: Path) -> Any:
    from embodichain.learning.rl.algo import build_algo
    from embodichain.learning.rl.utils.trainer import Trainer

    algorithm = build_algo(
        "ppo", config["algorithm"]["cfg"], runtime.policy, runtime.device
    )
    return Trainer(
        policy=runtime.policy,
        env=runtime.env,
        algorithm=algorithm,
        buffer_size=config["trainer"]["buffer_size"],
        writer=None,
        eval_freq=0,
        save_freq=0,
        checkpoint_dir=str(output),
        exp_name=config["trainer"].get("exp_name", "g1-ppo-benchmark"),
        use_wandb=False,
    )


def _check_backend(env: Any, name: str) -> Any:
    import torch

    sim = env.unwrapped.sim
    physics = "default" if name == "default" else "newton"
    if sim.physics.name != physics or torch.device(sim.device).type != "cuda":
        raise RuntimeError("Requested CUDA physics backend is not active")
    if physics == "newton":
        from dexsim.engine.newton_physics.backend_registry import get_newton_backend

        backend = get_newton_backend(sim._world)
        if name == "newton_neural":
            from newton_neural.solvers import SolverNeRD

            if sim.physics.solver_type != name or not isinstance(
                backend.solver, SolverNeRD
            ):
                raise RuntimeError("The configured scene is not using SolverNeRD")
            return backend
        solver = backend.mujoco_solver
        if (
            solver is None
            or solver.use_mujoco_cpu
            or not solver.mjw_data.qpos.device.is_cuda
        ):
            raise RuntimeError("Newton MuJoCo solver is not using CUDA")
        return backend
    if not (sim._world_config.enable_gpu_sim and sim._world_config.direct_gpu_api):
        raise RuntimeError("Default backend is not using direct GPU simulation")
    return None


def _measure(
    operation: Callable[[], Any],
    *,
    gc_monitor: _GCMonitor | None = None,
    phase: str = "outside",
) -> tuple[Any, dict[str, Any]]:
    import psutil
    import torch

    torch.cuda.synchronize()
    process = psutil.Process()
    cpu_before = process.memory_info().rss
    gpu_before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    if gc_monitor is not None:
        gc_before = gc_monitor.snapshot(phase)
        previous_phase = gc_monitor.phase
        gc_monitor.phase = phase
    start = time.perf_counter()
    try:
        value = operation()
        torch.cuda.synchronize()
    finally:
        elapsed = time.perf_counter() - start
        if gc_monitor is not None:
            gc_monitor.phase = previous_phase
    metrics: dict[str, Any] = {
        "wall_s": elapsed,
        "cpu_delta_mb": (process.memory_info().rss - cpu_before) / 2**20,
        "gpu_delta_mb": (torch.cuda.memory_allocated() - gpu_before) / 2**20,
        "peak_gpu_mb": torch.cuda.max_memory_allocated() / 2**20,
    }
    if gc_monitor is not None:
        metrics["gc"] = gc_monitor.delta(phase, gc_before)
    return value, metrics


def _latency_ms(rows: list[dict]) -> dict[str, float]:
    """Report inclusive linear percentiles without dropping slow samples."""
    values = sorted(row["wall_s"] * 1000 for row in rows)
    position = 0.95 * (len(values) - 1)
    low = math.floor(position)
    high = math.ceil(position)
    return {
        "p50": statistics.median(values),
        "p95": values[low] + (values[high] - values[low]) * (position - low),
        "max": values[-1],
    }


def _gc_totals(rows: list[dict]) -> dict[str, list] | None:
    """Keep legacy artifacts without GC observations distinct from zero GC."""
    if not rows or any("gc" not in row for row in rows):
        return None
    return {
        key: [
            sum(row["gc"][key][generation] for row in rows) for generation in range(3)
        ]
        for key in ("collections", "wall_s")
    }


def _summarize(result: dict) -> dict:
    measured = [row for row in result["updates"] if not row["warmup"]]
    if not measured or result["status"] != "passed":
        return {}
    rollout = sum(row["rollout"]["wall_s"] for row in measured)
    update = sum(row["ppo_update"]["wall_s"] for row in measured)
    transitions = result["num_envs"] * result["steps"] * len(measured)
    rates = [
        result["num_envs"]
        * result["steps"]
        / (row["rollout"]["wall_s"] + row["ppo_update"]["wall_s"])
        for row in measured
    ]
    samples = result.get("resources", {}).get("samples", [])
    gpu_samples = [row["gpu_process_mib"] for row in samples]
    return {
        "rollout_sps": transitions / rollout,
        "ppo_sps": transitions / (rollout + update),
        "rollout_ms": rollout * 1000 / len(measured),
        "update_ms": update * 1000 / len(measured),
        "latency_ms": {
            phase: _latency_ms([row[phase] for row in measured])
            for phase in ("rollout", "ppo_update")
        },
        "measured_gc": {
            phase: _gc_totals([row[phase] for row in measured])
            for phase in ("rollout", "ppo_update")
        },
        "ppo_sps_cv_pct": statistics.pstdev(rates) / statistics.mean(rates) * 100,
        "cpu_rss_peak_mib": max(
            (
                max(row["cpu_rss_mib"], row["cpu_rss_lifetime_peak_mib"])
                for row in samples
            ),
            default=None,
        ),
        "gpu_process_sampled_peak_mib": (
            max(gpu_samples) if gpu_samples and None not in gpu_samples else None
        ),
    }


def _write_report(output: Path, result: dict) -> None:
    summary = _summarize(result)
    label = BACKENDS[result["backend"]]
    runtime = result.get("runtime", {})

    def fmt(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.3f}"

    lines = [
        f"# {result.get('env_id', 'G1 EmbodiChain')} PPO",
        "",
        f"{label}; {result['num_envs']} environments × {result['steps']} steps; "
        f"{result['warmup']} warmup + {result['measured_updates']} measured updates.",
        "",
        f"GPU: {runtime.get('gpu', 'n/a')}; CUDA: {runtime.get('cuda', 'n/a')}; "
        f"DexSim: {runtime.get('dexsim_commit', 'n/a')}; seed: {result.get('seed', 'n/a')}.",
        "",
        "Memory is in MiB. GPU delta/peak use the PyTorch allocator; "
        "resources in result.json also record process VRAM at phase boundaries.",
        "",
        f"Process RAM (RSS peak): {fmt(summary.get('cpu_rss_peak_mib'))} MiB; "
        f"process VRAM (sampled peak): {fmt(summary.get('gpu_process_sampled_peak_mib'))} MiB.",
        "",
        "## Time & Memory",
        "",
        "| Phase | cost_time_ms | p50_ms | p95_ms | max_ms | cpu_delta_mb | gpu_delta_mb | peak_gpu_mb | GC count g0/g1/g2 | GC ms g0/g1/g2 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for phase in ("create_runtime", "rollout", "ppo_update"):
        if phase == "create_runtime":
            rows = [result[phase]] if phase in result else []
        else:
            rows = [row[phase] for row in result["updates"] if not row["warmup"]]
        if summary and rows:
            values = [
                statistics.mean(row["wall_s"] for row in rows) * 1000,
                *_latency_ms(rows).values(),
                statistics.mean(row["cpu_delta_mb"] for row in rows),
                statistics.mean(row["gpu_delta_mb"] for row in rows),
                max(row["peak_gpu_mb"] for row in rows),
            ]
            totals = _gc_totals(rows)
            gc_columns = (
                " / ".join(str(value) for value in totals["collections"])
                + " | "
                + " / ".join(f"{value * 1000:.3f}" for value in totals["wall_s"])
                if totals is not None
                else "n/a | n/a"
            )
            lines.append(
                f"| {phase} | "
                + " | ".join(f"{v:.3f}" for v in values)
                + f" | {gc_columns} |"
            )
        else:
            lines.append(f"| {phase} | " + " | ".join(["n/a"] * 9) + " |")
    lines += [
        "",
        "## Success & Other Metrics",
        "",
        "| Backend | Status | Success rate | Rollout SPS | PPO SPS | PPO SPS CV (%) |",
        "| --- | --- | --- | --- | --- | --- |",
        f"| {label} | {result['status']} | n/a | "
        + (
            f"{summary['rollout_sps']:.1f} | {summary['ppo_sps']:.1f} | {summary['ppo_sps_cv_pct']:.2f}"
            if summary
            else "n/a | n/a | n/a"
        )
        + " |",
        "",
        "## Leaderboard",
        "",
        "| Algorithm | Backend | Success rank |",
        "| --- | --- | --- |",
        f"| EmbodiChain PPO | {label} | n/a |",
        "",
        "This workload measures short training throughput; episode success is not evaluated.",
        "Percentiles use linear interpolation over all measured updates; warmup is excluded. "
        "GC times are process-wide callback wall durations included in the phase wall time, "
        "not an additional cost to add or subtract. The callback does not disable or force GC, "
        "but adds observation overhead; compare runs with the same instrumentation.",
    ]
    if result["measured_updates"] < 50:
        lines += [
            "",
            "This short window is sensitive to occasional pauses. For performance comparisons "
            "use --updates 50 or more and repeat independent runs in alternating order; "
            "a single run does not establish a stable tail or speedup.",
        ]
    if result.get("profile"):
        lines += [
            "",
            "Diagnostic profiling synchronizes CUDA at every section boundary. "
            "These timings include instrumentation overhead and must not be "
            "compared with normal throughput runs. Hierarchical section times "
            "are saved in profile.json; parent totals include their children.",
        ]
    (output / "report.md").write_text("\n".join(lines) + "\n")


def _run(args: argparse.Namespace, result: dict, gc_monitor: _GCMonitor) -> None:
    import torch
    import yaml
    import dexsim
    from embodichain.lab.gym.utils.registration import (
        discover_task_packages,
        execute_init_hooks,
    )
    from embodichain.learning.rl.runtime import build_gym_policy_runtime
    from embodichain.lab.gym.utils.profiler import EnvProfiler, EnvProfilerCfg
    from scripts.benchmark.rl.resource_usage import ProcessResources
    from scripts.benchmark.rl.runtime import set_random_seed

    device = torch.device("cuda:0")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.cuda.set_device(device)
    torch.set_num_threads(args.cpu_threads)
    set_random_seed(args.seed, device)
    discover_task_packages()
    execute_init_hooks()
    for module_name in args.import_module:
        importlib.import_module(module_name)
    config = (
        _load_config(args.task_dir, args.backend, args.envs, args.steps)
        if args.config is None
        else _load_config(
            args.task_dir, args.backend, args.envs, args.steps, path=args.config
        )
    )
    config["trainer"]["seed"] = args.seed
    from embodichain.lab.gym.utils.composition import resolve_gym_components
    from embodichain.learning.rl.train import _freeze_gym_config

    gym_config_path = Path(config["trainer"]["gym_config"])
    raw_env_config = yaml.safe_load(gym_config_path.read_text())
    resolved_env_config = resolve_gym_components(
        raw_env_config, base_dir=gym_config_path.absolute().parent
    ).config
    env_config = _freeze_gym_config(raw_env_config, gym_config_path)
    env_config["num_envs"] = args.envs
    effective_solver_iterations = (
        20
        if args.backend == "newton"
        and args.config is None
        and args.solver_iterations is None
        else args.solver_iterations
    )
    if args.backend == "newton" and effective_solver_iterations is not None:
        if "environment" in env_config and "physics_config" not in env_config:
            raise ValueError(
                "--solver-iterations cannot override a task_program deployment "
                "whose environment component owns physics_config"
            )
        physics_cfg = env_config.setdefault("physics_config", {})
        solver_cfg = physics_cfg.setdefault("solver_cfg", {})
        if solver_cfg.get("solver_type") == "newton_neural":
            raise ValueError(
                "--solver-iterations is not supported for newton_neural checkpoints"
            )
        solver_options = (
            solver_cfg.setdefault("mujoco_options", {})
            if solver_cfg.get("solver_type") == "dexuni"
            else solver_cfg
        )
        solver_options["iterations"] = effective_solver_iterations
    env_path = args.output / "env.yaml"
    env_path.write_text(yaml.safe_dump(env_config, sort_keys=False))
    config["trainer"]["gym_config"] = str(env_path.absolute())
    (args.output / "ppo.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    if "id" in env_config:
        result["env_id"] = env_config["id"]
    effective_physics = env_config.get(
        "physics_config", resolved_env_config.get("physics_config", {})
    )
    result["configuration"] = {
        "policy": config["policy"],
        "algorithm": config["algorithm"],
        "physics": effective_physics,
    }
    result["runtime"] = {
        "dexsim_commit": getattr(dexsim, "__commit_id__", None),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device),
        "cpu_threads": torch.get_num_threads(),
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("newton", "warp-lang", "mujoco-warp")
        },
    }
    if args.backend == "newton_neural":
        result["runtime"]["packages"]["newton-neural"] = importlib.metadata.version(
            "newton-neural"
        )
    resources = ProcessResources(str(torch.cuda.get_device_properties(device).uuid))
    runtime = None
    try:
        resources.sample("before_create")
        runtime, result["create_runtime"] = _measure(
            lambda: build_gym_policy_runtime(
                config,
                device=device,
                num_envs=args.envs,
                headless=True,
                renderer=config["trainer"].get("renderer"),
                gpu_id=0,
                seed=args.seed,
                config_dir=args.task_dir,
            ),
            gc_monitor=gc_monitor,
            phase="create_runtime",
        )
        backend = _check_backend(runtime.env, args.backend)
        trainer = _build_trainer(runtime, config, args.output)
        trainer.algorithm.bind_schedule(total_updates=args.warmup + args.updates)
        resources.sample("after_create")
        for index in range(args.warmup + args.updates):
            warming = index < args.warmup
            if index == args.warmup:
                if getattr(args, "profile", False):
                    # Start a fresh shared profiler at the measured boundary;
                    # construction resets must not consume rollout warmup steps.
                    env = runtime.env.unwrapped
                    env._profiler = env.sim.profiler = EnvProfiler(
                        EnvProfilerCfg(
                            sync_cuda=True,
                            warmup_steps=0,
                            output_path=str(args.output / "profile.json"),
                        ),
                        device,
                    )
                before = [p.detach().clone() for p in runtime.policy.parameters()]
                resources.sample("after_warmup")
                if (
                    backend is not None
                    and backend.cfg.use_cuda_graph
                    and backend.cuda_graph_status != "captured"
                ):
                    raise RuntimeError(
                        "Newton CUDA graph was not captured during warmup"
                    )
            _, rollout = _measure(
                trainer._collect_rollout, gc_monitor=gc_monitor, phase="rollout"
            )
            batch = trainer.buffer.get(flatten=False)
            if not all(
                bool(torch.isfinite(batch[key]).all())
                for key in ("obs", "critic_obs", "action", "reward")
            ):
                raise RuntimeError("Nonfinite rollout")
            losses, update = _measure(
                lambda: trainer.algorithm.update(batch),
                gc_monitor=gc_monitor,
                phase="ppo_update",
            )
            trainer.num_updates += 1
            if not all(math.isfinite(float(value)) for value in losses.values()):
                raise RuntimeError("Nonfinite PPO loss")
            if args.backend == "newton" and bool(
                backend.mujoco_solver.mjw_data.overflow.numpy().any()
            ):
                raise RuntimeError("MJWarp capacity or solver iteration limit reached")
            update_entry: dict[str, Any] = {
                "warmup": warming,
                "rollout": rollout,
                "ppo_update": update,
                "losses": {k: float(v) for k, v in losses.items()},
            }
            if "done" in batch.keys():
                done = batch["done"][:, : args.steps]
                done_rows, done_frames = torch.stack(
                    (done.sum(), done.any(dim=0).sum())
                ).tolist()
                update_entry["done_rows"] = done_rows
                update_entry["done_frames"] = done_frames
            result["updates"].append(update_entry)
            resources.sample("warmup" if warming else f"measured_{index}")
        delta = max(
            float((old - new.detach()).abs().max())
            for old, new in zip(before, runtime.policy.parameters())
        )
        if (
            not math.isfinite(delta)
            or delta <= 0
            or not all(
                bool(torch.isfinite(p).all()) for p in runtime.policy.parameters()
            )
        ):
            raise RuntimeError("PPO did not produce finite parameter updates")
        result["parameter_max_abs_delta"] = delta
        trainer.save_checkpoint(str(args.output / "model.pt"))
    finally:
        result["resources"] = resources.result()
        if runtime is not None:
            runtime.close()


def main() -> None:
    """Run one backend and save timings, a checkpoint, and a Markdown report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=BACKENDS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task-dir", type=Path, default=TASK_DIR)
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Explicit PPO config for a matched experiment",
    )
    parser.add_argument(
        "--import-module",
        action="append",
        default=[],
        help="Optional Python module to import before building the environment",
    )
    parser.add_argument(
        "--envs",
        type=int,
        default=None,
        help="Parallel environments; defaults to the selected task training config",
    )
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument(
        "--updates",
        type=int,
        default=10,
        help="Measured updates; use 50 or more and independent repeats for performance comparisons",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Save synchronized environment/physics section timings (diagnostic only)",
    )
    parser.add_argument(
        "--solver-iterations",
        type=int,
        default=None,
        help=(
            "Newton solver iteration limit (defaults to 20 without --config; "
            "preserves YAML value when --config is given unless specified)"
        ),
    )
    args = parser.parse_args()
    if args.backend == "newton_neural" and args.config is None:
        parser.error("--backend newton_neural requires --config")
    if args.solver_iterations is not None and args.backend != "newton":
        parser.error("--solver-iterations is only supported with --backend newton")
    if args.envs is None:
        loaded = (
            _load_config(args.task_dir, args.backend, None, args.steps)
            if args.config is None
            else _load_config(
                args.task_dir, args.backend, None, args.steps, path=args.config
            )
        )
        args.envs = loaded["trainer"]["num_envs"]
    positive_checks = [
        args.envs,
        args.steps,
        args.warmup,
        args.updates,
        args.cpu_threads,
    ]
    if args.solver_iterations is not None:
        positive_checks.append(args.solver_iterations)
    if min(positive_checks) < 1:
        parser.error("Workload sizes and CPU thread count must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    result = {
        "protocol": (
            "embodichain-gym-ppo" if args.config is not None else "g1-embodichain-ppo"
        ),
        "backend": args.backend,
        "num_envs": args.envs,
        "steps": args.steps,
        "warmup": args.warmup,
        "measured_updates": args.updates,
        "seed": args.seed,
        "profile": args.profile,
        "status": "failed",
        "updates": [],
    }
    gc_monitor = _GCMonitor()
    gc_monitor.start()
    try:
        _run(args, result, gc_monitor)
        result["status"] = "passed"
    finally:
        gc_monitor.close()
        result["gc"] = gc_monitor.result()
        result["summary"] = _summarize(result)
        (args.output / "result.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
        _write_report(args.output, result)
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
