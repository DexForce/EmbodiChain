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
"""Locomotion workload, throughput aggregation, and memory/report tests."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

from scripts.benchmark.rl import locomotion_ppo as benchmark
from scripts.benchmark.rl import resource_usage
from scripts.benchmark.rl.locomotion_ppo import (
    TASK_DIR,
    _load_config,
    _summarize,
    _write_report,
)
from scripts.benchmark.rl.resource_usage import ProcessResources, _process_gpu_mib


def _result(status: str = "passed") -> dict:
    def row(warming: bool, rollout: float, update: float) -> dict:
        return {
            "warmup": warming,
            **{
                phase: {
                    "wall_s": duration,
                    "cpu_delta_mb": 1,
                    "gpu_delta_mb": 2,
                    "peak_gpu_mb": 3,
                }
                for phase, duration in (("rollout", rollout), ("ppo_update", update))
            },
        }

    return {
        "backend": "default",
        "status": status,
        "num_envs": 32,
        "steps": 24,
        "warmup": 1,
        "measured_updates": 2,
        "create_runtime": row(False, 1000, 0)["rollout"],
        "updates": [row(True, 100, 100), row(False, 1, 1), row(False, 3, 1)],
    }


def test_throughput_uses_total_time_and_excludes_warmup() -> None:
    result = _result()
    for row, count in zip(result["updates"], (100, 1, 2), strict=True):
        for phase in ("rollout", "ppo_update"):
            row[phase]["gc"] = {
                "collections": [count, 0, 0],
                "wall_s": [count / 100, 0.0, 0.0],
            }
    summary = _summarize(result)
    assert summary["ppo_sps"] == pytest.approx(32 * 24 * 2 / 6)
    assert summary["rollout_sps"] == pytest.approx(32 * 24 * 2 / 4)
    assert summary["rollout_ms"] == 2000
    assert summary["update_ms"] == 1000
    assert summary["ppo_sps_cv_pct"] == pytest.approx(100 / 3)
    assert summary["latency_ms"] == {
        "rollout": {"p50": 2000, "p95": 2900, "max": 3000},
        "ppo_update": {"p50": 1000, "p95": 1000, "max": 1000},
    }
    assert summary["measured_gc"] == {
        phase: {"collections": [3, 0, 0], "wall_s": [0.03, 0.0, 0.0]}
        for phase in ("rollout", "ppo_update")
    }


@pytest.mark.parametrize("second_vram", [1200, None])
def test_report_separates_process_memory_from_allocator(tmp_path, second_vram) -> None:
    result = _result()
    result["resources"] = {
        "samples": [
            {
                "cpu_rss_mib": 50,
                "cpu_rss_lifetime_peak_mib": 80,
                "gpu_process_mib": 1000,
            },
            {
                "cpu_rss_mib": 70,
                "cpu_rss_lifetime_peak_mib": 65,
                "gpu_process_mib": second_vram,
            },
        ]
    }
    summary = _summarize(result)
    assert summary["cpu_rss_peak_mib"] == 80
    assert summary["gpu_process_sampled_peak_mib"] == second_vram
    assert summary["measured_gc"] == {"rollout": None, "ppo_update": None}
    _write_report(tmp_path, result)
    report = (tmp_path / "report.md").read_text()
    assert "Process RAM (RSS peak): 80.000 MiB" in report
    assert (
        f"process VRAM (sampled peak): {'n/a' if second_vram is None else '1200.000'} MiB"
        in report
    )
    assert "| create_runtime | 1000000.000 |" in report
    assert "| p50_ms | p95_ms | max_ms |" in report
    assert "--updates 50" in report


def test_gc_measurements_attribute_generations_and_restore_phase(monkeypatch) -> None:
    """Use known GC events to verify timing ownership without invoking GC or CUDA."""
    import psutil

    other_callback = lambda event, info: None
    initial_stats = [{"collections": 11, "collected": 17, "uncollectable": 0}] * 3
    fake_gc = SimpleNamespace(
        callbacks=[other_callback],
        isenabled=lambda: False,
        get_threshold=lambda: (700, 10, 10),
        get_count=lambda: (3, 2, 1),
        get_stats=lambda: initial_stats,
    )
    monkeypatch.setattr(benchmark, "gc", fake_gc)
    for name in ("synchronize", "reset_peak_memory_stats"):
        monkeypatch.setattr(torch.cuda, name, lambda: None)
    for name in ("memory_allocated", "max_memory_allocated"):
        monkeypatch.setattr(torch.cuda, name, lambda: 0)
    monkeypatch.setattr(
        psutil,
        "Process",
        lambda: SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=0)),
    )

    def collect(generation: int) -> None:
        for event in ("start", "stop"):
            for callback in fake_gc.callbacks:
                callback(event, {"generation": generation})

    monitor = benchmark._GCMonitor()
    monitor.start()
    try:
        # Installing during a finalizer can expose the current collection's stop only.
        for callback in fake_gc.callbacks:
            callback("stop", {"generation": 2})
        assert monitor.result()["phases"]["outside"] == {
            "collections": [0, 0, 0],
            "wall_s": [0.0, 0.0, 0.0],
        }
        for phase in ("create_runtime", "rollout", "ppo_update"):
            # One collection per generation: 0.25, 0.5 and 1 second, in a 5s phase.
            clock = iter((0.0, 1.0, 1.25, 2.0, 2.5, 3.0, 4.0, 5.0))
            monkeypatch.setattr(benchmark.time, "perf_counter", lambda: next(clock))
            _, measured = benchmark._measure(
                lambda: [collect(generation) for generation in range(3)],
                gc_monitor=monitor,
                phase=phase,
            )
            assert measured["wall_s"] == 5.0
            assert measured["gc"] == {
                "collections": [1, 1, 1],
                "wall_s": [0.25, 0.5, 1.0],
            }
            assert monitor.phase == "outside"

        clock = iter((0.0, 1.0))
        monkeypatch.setattr(benchmark.time, "perf_counter", lambda: next(clock))

        def fail() -> None:
            raise RuntimeError("operation failed")

        with pytest.raises(RuntimeError, match="operation failed"):
            benchmark._measure(fail, gc_monitor=monitor, phase="rollout")
        assert monitor.phase == "outside"
    finally:
        monitor.close()
    assert fake_gc.callbacks == [other_callback]
    assert monitor.result()["initial"] == {
        "enabled": False,
        "thresholds": (700, 10, 10),
        "counts": (3, 2, 1),
        "stats": initial_stats,
    }


@pytest.mark.parametrize("backend", ["default", "newton"])
def test_config_keeps_official_policy_and_scales_minibatches(backend: str) -> None:
    config = _load_config(TASK_DIR, backend, 32, 24)
    assert config["trainer"]["num_envs"] == 32
    assert config["trainer"]["buffer_size"] == 24
    assert config["algorithm"]["cfg"]["batch_size"] == 192
    assert config["policy"]["obs_groups"] == {"actor": ["policy"], "critic": ["critic"]}
    assert config["policy"]["actor_obs_normalization"]
    assert config["policy"]["critic_obs_normalization"]


@pytest.mark.parametrize("envs,steps", [(1, 1), (3, 5)])
def test_config_rejects_incomplete_minibatches(envs: int, steps: int) -> None:
    with pytest.raises(ValueError, match="divisible"):
        _load_config(TASK_DIR, "default", envs, steps)


@pytest.mark.no_sim
def test_config_from_explicit_official_ppo_yaml_resolves_gym_config() -> None:
    """Explicit --config preserves official-task logical gym_config resolution."""
    anymal_ppo = (TASK_DIR.parent / "anymal_c_flat/agents/ppo.newton.yaml").resolve()
    config = _load_config(TASK_DIR, "newton", 32, 24, path=anymal_ppo)
    assert Path(config["trainer"]["gym_config"]).is_file()
    assert config["trainer"]["num_envs"] == 32
    assert config["algorithm"]["cfg"]["batch_size"] == 192


@pytest.mark.no_sim
@pytest.mark.parametrize("solver_type", ["mujoco_warp", "dexuni"])
@pytest.mark.parametrize(
    "use_cpu,device_is_cuda", [(False, True), (True, False), (False, False)]
)
def test_newton_backend_checks_active_mujoco_solver(
    monkeypatch: pytest.MonkeyPatch,
    solver_type: str,
    use_cpu: bool,
    device_is_cuda: bool,
) -> None:
    """Both solver routes must use GPU integration and GPU state buffers."""
    from dexsim.engine.newton_physics import backend_registry

    mujoco = SimpleNamespace(
        use_mujoco_cpu=use_cpu,
        mjw_data=SimpleNamespace(
            qpos=SimpleNamespace(device=SimpleNamespace(is_cuda=device_is_cuda))
        ),
    )
    backend = SimpleNamespace(
        solver_type=solver_type,
        solver=(
            mujoco
            if solver_type == "mujoco_warp"
            else SimpleNamespace(mujoco_solver=mujoco)
        ),
        mujoco_solver=mujoco,
    )
    monkeypatch.setattr(backend_registry, "get_newton_backend", lambda world: backend)
    env = SimpleNamespace(
        unwrapped=SimpleNamespace(
            sim=SimpleNamespace(
                physics=SimpleNamespace(name="newton"),
                device="cuda:0",
                _world=object(),
            )
        )
    )
    if not use_cpu and device_is_cuda:
        assert benchmark._check_backend(env, "newton") is backend
    else:
        with pytest.raises(RuntimeError, match="not using CUDA"):
            benchmark._check_backend(env, "newton")


@pytest.mark.parametrize("status", ["passed", "failed"])
def test_report_does_not_rank_training_as_task_success(tmp_path, status: str) -> None:
    result = _result(status)
    _write_report(tmp_path, result)
    report = (tmp_path / "report.md").read_text()
    assert sum(line.startswith("| --- |") for line in report.splitlines()) == 3
    assert f"Dexsim Default CUDA | {status} | n/a |" in report
    assert "EmbodiChain PPO | Dexsim Default CUDA | n/a |" in report
    if status == "failed":
        assert _summarize(result) == {}
        assert "| rollout | n/a | n/a | n/a | n/a |" in report


def test_memory_sample_matches_device_and_process() -> None:
    output = "11, 100, GPU-a\n11, 900, GPU-b\n12, 700, GPU-a\n"
    assert _process_gpu_mib(output, 11, "a") == 100
    assert _process_gpu_mib(output, 13, "a") is None
    assert _process_gpu_mib(output, None, "a") is None
    assert _process_gpu_mib("11, N/A, GPU-a", 11, "a") is None


def test_resource_output_omits_process_and_device_identifiers() -> None:
    result = ProcessResources("local-device-id").result()
    assert "gpu_uuid" not in result
    assert "pid_candidates" not in result
    assert "local-device-id" not in str(result)


@pytest.mark.no_sim
@pytest.mark.parametrize(
    "proc_namespace,expected",
    [
        ("native", 1000),
        ("host", 1000),
        ("private", None),
        ("unreadable", None),
        ("malformed", None),
    ],
)
def test_resource_sample_resolves_one_provider_pid(
    monkeypatch: pytest.MonkeyPatch, proc_namespace: str, expected: float | None
) -> None:
    """Exclude a colliding container PID and retain unknown namespace samples."""
    import psutil

    original_stat = Path.stat
    original_read_text = Path.read_text

    def stat(path: Path, *args, **kwargs):
        if str(path) == "/proc/self/ns/pid":
            return SimpleNamespace(
                st_ino=0xEFFFFFFC if proc_namespace == "native" else 0xF0000002
            )
        if str(path) == "/proc/1/ns/pid":
            if proc_namespace == "unreadable":
                raise PermissionError("namespace unavailable")
            return SimpleNamespace(
                st_ino=0xEFFFFFFC if proc_namespace != "private" else 0xF0000001
            )
        return original_stat(path, *args, **kwargs)

    def read_text(path: Path, *args, **kwargs):
        if str(path) == "/proc/self/status":
            return "NSpid:\t4300\t73\n"
        return original_read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", stat)
    monkeypatch.setattr(Path, "read_text", read_text)
    monkeypatch.setattr(
        Path,
        "readlink",
        lambda path: Path("unknown" if proc_namespace == "malformed" else "4300"),
    )
    monkeypatch.setattr(
        os, "getpid", lambda: 4300 if proc_namespace == "native" else 73
    )
    monkeypatch.setattr(
        psutil,
        "Process",
        lambda: SimpleNamespace(
            memory_info=lambda: SimpleNamespace(rss=0),
            memory_full_info=lambda: SimpleNamespace(pss=0),
        ),
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: 0)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: 0)
    monkeypatch.setattr(
        resource_usage.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            stdout="4300, 1000, GPU-a\n73, 7000, GPU-a\n4300, 9000, GPU-b\n"
        ),
    )
    sample = ProcessResources("a").sample("test")
    assert sample["gpu_process_mib"] == expected
    assert (sample["gpu_error"] is None) == (expected is not None)


@pytest.mark.no_sim
@pytest.mark.parametrize(
    "renderer,solver_type",
    [
        (None, "mujoco_warp"),
        ("auto", "dexuni"),
        ("no-render", "mujoco_warp"),
        ("hybrid", "dexuni"),
    ],
)
def test_creation_failure_retains_resource_samples(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    renderer: str | None,
    solver_type: str,
) -> None:
    """Write failure reports with samples taken before runtime construction."""
    from embodichain.lab.gym.utils import registration
    from embodichain.learning.rl import runtime as policy_runtime
    from scripts.benchmark.rl import runtime as benchmark_runtime

    env_config = tmp_path / "input.yaml"
    env_config.write_text(
        f"physics_config:\n  solver_cfg:\n    solver_type: {solver_type}\n"
    )
    output = tmp_path / "result"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "locomotion_ppo",
            "--backend",
            "newton",
            "--output",
            str(output),
            "--envs",
            "32",
            "--solver-iterations",
            "37",
        ],
    )
    trainer_cfg = {"gym_config": str(env_config)}
    if renderer is not None:
        trainer_cfg["renderer"] = renderer
    monkeypatch.setattr(
        benchmark,
        "_load_config",
        lambda *args: {
            "trainer": trainer_cfg,
            "policy": {},
            "algorithm": {},
        },
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "test GPU")
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(uuid="test-device"),
    )
    monkeypatch.setattr(torch, "set_num_threads", lambda count: None)
    monkeypatch.setattr(benchmark_runtime, "set_random_seed", lambda *args: None)
    monkeypatch.setattr(registration, "discover_task_packages", lambda: None)
    monkeypatch.setattr(registration, "execute_init_hooks", lambda: None)
    monkeypatch.setattr(
        benchmark, "_measure", lambda operation, **kwargs: (operation(), {})
    )

    def sample(resources: ProcessResources, label: str) -> dict:
        item = {"label": label, "cpu_rss_mib": 50.0}
        resources.samples.append(item)
        return item

    monkeypatch.setattr(ProcessResources, "sample", sample)
    failure = RuntimeError("runtime construction failed")

    def fail_creation(*args, **kwargs):
        import yaml

        assert kwargs["renderer"] == renderer
        saved = yaml.safe_load((output / "env.yaml").read_text())
        expected_options = (
            {"mujoco_options": {"iterations": 37}}
            if solver_type == "dexuni"
            else {"iterations": 37}
        )
        assert saved["physics_config"]["solver_cfg"] == {
            "solver_type": solver_type,
            **expected_options,
        }
        raise failure

    monkeypatch.setattr(policy_runtime, "build_gym_policy_runtime", fail_creation)
    original_callbacks = list(benchmark.gc.callbacks)
    original_thresholds = benchmark.gc.get_threshold()
    with pytest.raises(RuntimeError) as caught:
        benchmark.main()
    assert caught.value is failure
    assert benchmark.gc.callbacks == original_callbacks
    assert benchmark.gc.get_threshold() == original_thresholds
    result = json.loads((output / "result.json").read_text())
    assert result["status"] == "failed"
    assert result["gc"]["initial"]["thresholds"] == list(original_thresholds)
    assert result["resources"]["samples"] == [
        {"label": "before_create", "cpu_rss_mib": 50.0}
    ]
    assert "| Dexsim Newton CUDA | failed |" in (output / "report.md").read_text()


@pytest.mark.no_sim
@pytest.mark.parametrize("backend,expected_envs", [("default", 2048), ("newton", 4096)])
def test_default_benchmark_workload_uses_the_task_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str, expected_envs: int
) -> None:
    """The default batch fits the packaged task's renderer node budget."""
    output = tmp_path / backend
    monkeypatch.setattr(
        sys, "argv", ["locomotion_ppo", "--backend", backend, "--output", str(output)]
    )

    def run(args, result, gc_monitor):
        assert args.envs == expected_envs
        assert args.updates == 10
        config = _load_config(args.task_dir, args.backend, None, args.steps)
        assert config["trainer"]["num_envs"] == args.envs
        assert config["algorithm"]["cfg"]["batch_size"] == args.envs * args.steps // 4

    monkeypatch.setattr(benchmark, "_run", run)
    benchmark.main()
    assert json.loads((output / "result.json").read_text())["num_envs"] == expected_envs


@pytest.mark.no_sim
def test_profile_flag_attaches_profiler_after_warmup_and_documents_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Attach EnvProfiler at index == warmup and emit diagnostic disclaimer."""
    from tensordict import TensorDict
    from embodichain.lab.gym.utils import registration
    from embodichain.learning.rl import runtime as policy_runtime
    from scripts.benchmark.rl import runtime as benchmark_runtime

    env_config = tmp_path / "input.yaml"
    env_config.write_text("physics: default\nphysics_config: {}\n")
    output = tmp_path / "profiled"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "locomotion_ppo",
            "--backend",
            "default",
            "--output",
            str(output),
            "--envs",
            "4",
            "--steps",
            "4",
            "--warmup",
            "1",
            "--updates",
            "1",
            "--profile",
        ],
    )
    monkeypatch.setattr(
        benchmark,
        "_load_config",
        lambda *args: {
            "trainer": {"gym_config": str(env_config), "buffer_size": 4},
            "policy": {},
            "algorithm": {"cfg": {"batch_size": 4}},
        },
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "test GPU")
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(uuid="test-device"),
    )
    monkeypatch.setattr(torch, "set_num_threads", lambda count: None)
    monkeypatch.setattr(benchmark_runtime, "set_random_seed", lambda *args: None)
    monkeypatch.setattr(registration, "discover_task_packages", lambda: None)
    monkeypatch.setattr(registration, "execute_init_hooks", lambda: None)
    monkeypatch.setattr(
        benchmark,
        "_measure",
        lambda operation, **kwargs: (
            operation(),
            {"wall_s": 0.1, "cpu_delta_mb": 1, "gpu_delta_mb": 2, "peak_gpu_mb": 3},
        ),
    )
    monkeypatch.setattr(
        ProcessResources,
        "sample",
        lambda self, label: {"label": label, "cpu_rss_mib": 10.0},
    )
    monkeypatch.setattr(benchmark, "_check_backend", lambda env, name: None)
    import sys as _sys

    monkeypatch.setitem(_sys.modules, "dexsim", SimpleNamespace())

    unwrapped_env = SimpleNamespace(
        _profiler=None,
        sim=SimpleNamespace(
            profiler=None, physics=SimpleNamespace(name="default"), device="cpu"
        ),
    )
    policy = torch.nn.Linear(2, 2)
    profiler_snapshots: list[tuple[object, object]] = []

    class FakeTrainer:
        def __init__(self) -> None:
            self.num_updates = 0
            self.buffer = SimpleNamespace(
                get=lambda flatten=False: TensorDict(
                    {
                        "obs": torch.ones(4, 5, 2),
                        "critic_obs": torch.ones(4, 5, 2),
                        "action": torch.ones(4, 5, 2),
                        "reward": torch.ones(4, 5),
                    },
                    batch_size=[4, 5],
                )
            )
            self.algorithm = SimpleNamespace(
                update=self._update, bind_schedule=lambda total_updates: None
            )

        def _collect_rollout(self) -> None:
            profiler_snapshots.append(
                (unwrapped_env._profiler, unwrapped_env.sim.profiler)
            )

        def _update(self, batch: TensorDict) -> dict[str, float]:
            with torch.no_grad():
                for param in policy.parameters():
                    param.add_(0.1)
            return {"total": 1.0}

        def save_checkpoint(self, path: str) -> str:
            Path(path).write_bytes(b"ckpt")
            return path

    fake_runtime = SimpleNamespace(
        env=SimpleNamespace(unwrapped=unwrapped_env),
        policy=policy,
        close=lambda: None,
    )
    monkeypatch.setattr(
        policy_runtime, "build_gym_policy_runtime", lambda *args, **kwargs: fake_runtime
    )
    monkeypatch.setattr(
        benchmark, "_build_trainer", lambda *args, **kwargs: FakeTrainer()
    )

    benchmark.main()

    assert len(profiler_snapshots) == 2
    assert profiler_snapshots[0] == (None, None)
    attached_env_prof, attached_sim_prof = profiler_snapshots[1]
    assert attached_env_prof is not None and attached_env_prof is attached_sim_prof
    assert attached_env_prof.cfg.sync_cuda is True
    assert attached_env_prof.cfg.warmup_steps == 0
    assert attached_env_prof.cfg.output_path == str(output / "profile.json")

    saved = json.loads((output / "result.json").read_text())
    assert saved["profile"] is True
    report = (output / "report.md").read_text()
    assert "Diagnostic profiling synchronizes CUDA at every section boundary." in report
    assert "profile.json" in report


@pytest.mark.no_sim
@pytest.mark.parametrize(
    "override,expected_iterations",
    [(None, 100), (37, 37)],
    ids=["preserve_yaml", "explicit_override"],
)
def test_explicit_config_preserves_or_overrides_solver_iterations_and_resolves_components(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    override: int | None,
    expected_iterations: int,
) -> None:
    """Resolve component-backed Gym deployments and honor explicit --solver-iterations."""
    import yaml
    from embodichain.lab.gym.utils import registration
    from embodichain.learning.rl import runtime as policy_runtime
    from scripts.benchmark.rl import runtime as benchmark_runtime

    gear_ppo = (
        TASK_DIR.parents[2]
        / "manipulation/assembly/gear_meshing/agents/ppo.study.nominal.dexuni.yaml"
    )
    output = tmp_path / f"gear_{override}"
    argv = [
        "locomotion_ppo",
        "--backend",
        "newton",
        "--config",
        str(gear_ppo),
        "--envs",
        "32",
        "--output",
        str(output),
    ]
    if override is not None:
        argv += ["--solver-iterations", str(override)]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "test GPU")
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(uuid="test-device"),
    )
    monkeypatch.setattr(torch, "set_num_threads", lambda count: None)
    monkeypatch.setattr(benchmark_runtime, "set_random_seed", lambda *args: None)
    monkeypatch.setattr(registration, "discover_task_packages", lambda: None)
    monkeypatch.setattr(registration, "execute_init_hooks", lambda: None)
    monkeypatch.setattr(
        benchmark, "_measure", lambda operation, **kwargs: (operation(), {})
    )
    monkeypatch.setattr(
        ProcessResources,
        "sample",
        lambda self, label: {"label": label, "cpu_rss_mib": 10.0},
    )
    monkeypatch.setitem(sys.modules, "dexsim", SimpleNamespace())

    stop = RuntimeError("stop before simulator")

    def inspect_runtime_config(cfg, *args, **kwargs):
        runtime_env = yaml.safe_load(Path(cfg["trainer"]["gym_config"]).read_text())
        assert "environment" not in runtime_env
        assert (
            runtime_env["physics_config"]["solver_cfg"]["mujoco_options"]["iterations"]
            == expected_iterations
        )
        raise stop

    monkeypatch.setattr(
        policy_runtime, "build_gym_policy_runtime", inspect_runtime_config
    )
    with pytest.raises(RuntimeError) as caught:
        benchmark.main()
    assert caught.value is stop

    result = json.loads((output / "result.json").read_text())
    assert (
        result["configuration"]["physics"]["solver_cfg"]["mujoco_options"]["iterations"]
        == expected_iterations
    )


@pytest.mark.no_sim
def test_solver_iterations_rejected_for_non_newton_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "locomotion_ppo",
            "--backend",
            "newton_neural",
            "--config",
            str(TASK_DIR / "agents/ppo.newton.yaml"),
            "--output",
            str(tmp_path / "out"),
            "--solver-iterations",
            "10",
        ],
    )
    with pytest.raises(SystemExit) as exc:
        benchmark.main()
    assert exc.value.code == 2


@pytest.mark.no_sim
def test_explicit_config_preserves_symlink_gym_config_filename_and_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep symlinked gym.yaml filename and owner directory for relative components."""
    import yaml
    from embodichain.lab.gym.utils import registration
    from embodichain.learning.rl import runtime as policy_runtime
    from scripts.benchmark.rl import runtime as benchmark_runtime

    local = tmp_path / "local"
    shared = tmp_path / "shared"
    local.mkdir()
    shared.mkdir()
    gym_target = shared / "gym-data"
    gym_target.write_text(
        yaml.safe_dump(
            {
                "id": "SymlinkBench-v0",
                "environment": {"component": "env.yaml"},
                "robot": {"uid": "robot"},
            }
        ),
        encoding="utf-8",
    )
    gym_link = local / "gym.yaml"
    gym_link.symlink_to(gym_target)
    for directory, iterations in ((local, 23), (shared, 127)):
        (directory / "env.yaml").write_text(
            yaml.safe_dump(
                {
                    "environment_id": "symlink_env",
                    "physics": "newton",
                    "physics_config": {
                        "solver_cfg": {
                            "solver_type": "dexuni",
                            "mujoco_options": {"iterations": iterations},
                        }
                    },
                    "max_episode_steps": 100,
                    "simulation": {},
                    "env": {},
                }
            ),
            encoding="utf-8",
        )
    ppo_path = tmp_path / "ppo.yaml"
    ppo_path.write_text(
        yaml.safe_dump(
            {
                "trainer": {"gym_config": "local/gym.yaml", "num_envs": 32},
                "policy": {},
                "algorithm": {"cfg": {"num_mini_batches": 4}},
            }
        ),
        encoding="utf-8",
    )

    loaded = _load_config(TASK_DIR, "newton", 32, 24, path=ppo_path)
    assert Path(loaded["trainer"]["gym_config"]) == gym_link.absolute()

    output = tmp_path / "out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "locomotion_ppo",
            "--backend",
            "newton",
            "--config",
            str(ppo_path),
            "--envs",
            "32",
            "--output",
            str(output),
        ],
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "test GPU")
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(uuid="test-device"),
    )
    monkeypatch.setattr(torch, "set_num_threads", lambda count: None)
    monkeypatch.setattr(benchmark_runtime, "set_random_seed", lambda *args: None)
    monkeypatch.setattr(registration, "discover_task_packages", lambda: None)
    monkeypatch.setattr(registration, "execute_init_hooks", lambda: None)
    monkeypatch.setattr(
        benchmark, "_measure", lambda operation, **kwargs: (operation(), {})
    )
    monkeypatch.setattr(
        ProcessResources,
        "sample",
        lambda self, label: {"label": label, "cpu_rss_mib": 10.0},
    )
    monkeypatch.setitem(sys.modules, "dexsim", SimpleNamespace())

    stop = RuntimeError("stop before simulator")
    monkeypatch.setattr(
        policy_runtime,
        "build_gym_policy_runtime",
        lambda *args, **kwargs: (_ for _ in ()).throw(stop),
    )
    with pytest.raises(RuntimeError) as caught:
        benchmark.main()
    assert caught.value is stop

    result = json.loads((output / "result.json").read_text())
    assert (
        result["configuration"]["physics"]["solver_cfg"]["mujoco_options"]["iterations"]
        == 23
    )
