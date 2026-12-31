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

"""Forward, forward+backward, and VRAM throughput measurement for dynamics tasks."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
import time
from typing import Any

from ..contracts import TaskSpec, ThroughputRecord

__all__ = ["measure_task_throughput"]


def _measure_single_point(
    *,
    task: TaskSpec,
    task_config_dir: Path,
    device: str,
    num_envs: int,
    horizon_h: int,
    warmup_iters: int,
    measure_iters: int,
) -> dict[str, Any]:
    import torch
    import yaml

    from embodichain.lab.gym.utils.gym_utils import config_to_cfg, get_manager_modules
    from embodichain.lab.gym.utils.registration import (
        build_env,
        discover_task_packages,
        execute_init_hooks,
    )

    from ..tasks import register_tasks

    discover_task_packages()
    execute_init_hooks()
    register_tasks()

    env_yaml = task_config_dir / "env.yaml"
    raw_env = yaml.safe_load(env_yaml.read_text(encoding="utf-8"))
    raw_env["num_envs"] = int(num_envs)
    raw_env["device"] = device
    raw_env["headless"] = True
    raw_env["renderer"] = "no-render"

    physics_dt = float(raw_env.get("physics_config", {}).get("physics_dt", 0.005))
    sim_steps = int(raw_env.get("env", {}).get("sim_steps_per_control", 1))
    control_dt = physics_dt * sim_steps

    env_cfg = config_to_cfg(
        raw_env, manager_modules=get_manager_modules(), source_path=env_yaml
    )
    env = build_env(task.env_id, base_env_cfg=env_cfg)
    try:
        dev = torch.device(device)
        is_cuda = dev.type == "cuda"
        act_dim = int(env.single_action_space.shape[0])
        env.reset(seed=0)

        # 1. Forward-only throughput (torch.no_grad).
        zero_act = torch.zeros((num_envs, act_dim), device=dev)
        with torch.no_grad():
            for _ in range(warmup_iters):
                for _ in range(horizon_h):
                    env.step(zero_act)
            if is_cuda:
                torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            for _ in range(measure_iters):
                for _ in range(horizon_h):
                    env.step(zero_act)
            if is_cuda:
                torch.cuda.synchronize(dev)
            fwd_elapsed = max(time.perf_counter() - t0, 1.0e-9)

        total_env_steps = float(num_envs * horizon_h * measure_iters)
        forward_sps = total_env_steps / fwd_elapsed
        forward_rtf = forward_sps * control_dt

        # 2. Forward + backward throughput & peak VRAM.
        if is_cuda:
            torch.cuda.reset_peak_memory_stats(dev)

        def _run_fb_segment() -> None:
            env.detach_state()
            acts = torch.zeros(
                (horizon_h, num_envs, act_dim), device=dev, requires_grad=True
            )
            acc = torch.zeros(num_envs, device=dev)
            for t in range(horizon_h):
                _, rew, _, _, _ = env.step(acts[t])
                acc = acc + rew
            acc.mean().backward()

        for _ in range(warmup_iters):
            _run_fb_segment()
        if is_cuda:
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        for _ in range(measure_iters):
            _run_fb_segment()
        if is_cuda:
            torch.cuda.synchronize(dev)
        fb_elapsed = max(time.perf_counter() - t0, 1.0e-9)

        fb_sps = total_env_steps / fb_elapsed
        backward_overhead_x = fb_elapsed / fwd_elapsed
        peak_vram_mb = (
            float(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0)
            if is_cuda
            else 0.0
        )
        return {
            "num_envs": num_envs,
            "horizon_h": horizon_h,
            "forward_sps": forward_sps,
            "forward_rtf": forward_rtf,
            "forward_backward_sps": fb_sps,
            "backward_overhead_x": backward_overhead_x,
            "peak_vram_mb": peak_vram_mb,
        }
    finally:
        env.close()


def measure_task_throughput(
    *,
    task: TaskSpec,
    task_config_dir: Path,
    device: str = "cuda:0",
    num_envs: int = 64,
    horizon_h: int = 16,
    warmup_iters: int = 2,
    measure_iters: int = 5,
    sweep_envs: Sequence[int] | None = None,
    sweep_horizons: Sequence[int] | None = None,
) -> ThroughputRecord:
    """Measure forward-only and forward+backward physics throughput and VRAM."""
    base = _measure_single_point(
        task=task,
        task_config_dir=task_config_dir,
        device=device,
        num_envs=num_envs,
        horizon_h=horizon_h,
        warmup_iters=warmup_iters,
        measure_iters=measure_iters,
    )
    sweep_results: list[dict[str, Any]] = []
    if sweep_envs or sweep_horizons:
        envs_grid = list(sweep_envs or (num_envs,))
        horizons_grid = list(sweep_horizons or (horizon_h,))
        for b in envs_grid:
            for h in horizons_grid:
                if b == num_envs and h == horizon_h:
                    sweep_results.append(base)
                else:
                    sweep_results.append(
                        _measure_single_point(
                            task=task,
                            task_config_dir=task_config_dir,
                            device=device,
                            num_envs=int(b),
                            horizon_h=int(h),
                            warmup_iters=1,
                            measure_iters=3,
                        )
                    )
    return ThroughputRecord(
        task_id=task.task_id,
        env_id=task.env_id,
        status="completed",
        num_envs=num_envs,
        horizon_h=horizon_h,
        forward_sps=base["forward_sps"],
        forward_rtf=base["forward_rtf"],
        forward_backward_sps=base["forward_backward_sps"],
        backward_overhead_x=base["backward_overhead_x"],
        peak_vram_mb=base["peak_vram_mb"],
        sweep=sweep_results,
    )
