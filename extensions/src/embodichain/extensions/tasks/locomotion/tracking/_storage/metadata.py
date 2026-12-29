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

"""Record the inputs and execution environment of one motion-training invocation."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import time
import resource
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any

import torch

__all__: list[str] = []


def _command(args: list[str]) -> str | None:
    try:
        result = subprocess.run(
            args, capture_output=True, text=True, timeout=3, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def _software() -> dict[str, Any]:
    modules = {}
    for name in (
        "embodichain",
        "dexsim",
        "newton",
        "mujoco",
        "mujoco_warp",
        "warp",
        "torch",
        "numpy",
        "tensordict",
    ):
        module = sys.modules.get(name)
        modules[name] = {
            "loaded": module is not None,
            "version": (
                str(getattr(module, "__version__", "unknown")) if module else None
            ),
            "file": getattr(module, "__file__", None),
        }
    return {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "cuda_runtime": torch.version.cuda,
        "modules": modules,
    }


def _hardware(device: torch.device) -> dict[str, Any]:
    cpu = platform.processor() or platform.machine()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        cpu = next(
            (
                line.split(":", 1)[1].strip()
                for line in cpuinfo.read_text().splitlines()
                if line.startswith("model name")
            ),
            cpu,
        )
    memory_bytes = None
    if hasattr(os, "sysconf"):
        try:
            memory_bytes = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        except (OSError, ValueError):
            pass
    result: dict[str, Any] = {
        "host": platform.node(),
        "cpu": cpu,
        "logical_cpus": os.cpu_count(),
        "ram_bytes": memory_bytes,
        "device": str(device),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        result["selected_gpu"] = {
            "logical_device": str(device),
            "name": properties.name,
            "memory_bytes": properties.total_memory,
            "uuid": str(getattr(properties, "uuid", "unknown")),
        }
        inventory = _command(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,name,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ]
        )
        result["physical_gpus"] = (
            [
                dict(zip(("index", "uuid", "name", "memory_mib", "driver"), row))
                for row in csv.reader(io.StringIO(inventory), skipinitialspace=True)
            ]
            if inventory
            else None
        )
    return result


def _source(root: Path) -> dict[str, Any]:
    result: dict[str, Any] = {
        "path": str(root),
        "git_available": (root / ".git").exists(),
    }
    if result["git_available"]:
        result.update(
            head=_command(["git", "-C", str(root), "rev-parse", "HEAD"]),
            branch=_command(["git", "-C", str(root), "branch", "--show-current"]),
            working_tree_status=_command(["git", "-C", str(root), "status", "--short"]),
        )
    return result


def write_run_metadata(
    output: Path,
    *,
    invocation_started_at: str,
    config: dict[str, Any],
    gym_config: dict[str, Any],
    motion: dict[str, Any],
    motion_path: Path,
    device: torch.device,
    resume_checkpoint: Path | None,
) -> Path:
    """Save one invocation's actual inputs and loaded runtime before training.

    Args:
        output: Existing training output directory.
        invocation_started_at: UTC ISO timestamp shared with metric records.
        config: Resolved training configuration, including budget and seed.
        gym_config: Resolved physical-environment configuration.
        motion: Selected motion names, lengths and sample rate.
        motion_path: Resolved archive used by the physical environment.
        device: Actual training device.
        resume_checkpoint: Successfully restored checkpoint, or None for fresh runs.

    Returns:
        Path to the new metadata file. Resumed invocations retain earlier files.
    """
    timestamp = datetime.fromisoformat(invocation_started_at).strftime(
        "%Y%m%dT%H%M%S.%fZ"
    )
    path = output / f"environment-{timestamp}.json"
    result = {
        "schema": 1,
        "invocation_started_at": invocation_started_at,
        "kind": config["kind"],
        "seed": config["seed"],
        "resume_checkpoint": (
            str(resume_checkpoint.resolve()) if resume_checkpoint else None
        ),
        "config": config,
        "gym_config": gym_config,
        "dataset": {
            **motion,
            "path": str(motion_path.resolve()),
            "total_frames": sum(motion["lengths"]),
        },
        "hardware": _hardware(device),
        "software": _software(),
        "precision": {
            "policy_autocast": "bfloat16" if config["amp"] else "float32",
            "world_model_autocast": (
                (
                    "bfloat16"
                    if config["method"]["world_model"]["amp_bfloat16"]
                    else "float32"
                )
                if "method" in config
                else None
            ),
            "state": "float32",
            "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_tf32": torch.backends.cudnn.allow_tf32,
        },
        "source": _source(
            next(
                (p for p in Path(__file__).resolve().parents if (p / ".git").exists()),
                Path(__file__).resolve().parent,
            )
        ),
        "runtime_environment": {
            name: os.environ.get(name)
            for name in (
                "SOURCE_ROOT",
                "REFERENCE_ROOT",
                "EMBODICHAIN_DATA_ROOT",
                "DEXSIM_NEWTON_ARTIFACT_MODE",
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
            )
        },
    }
    with path.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    return path


def _optimizer_steps(optimizer: torch.optim.Optimizer) -> dict[str, int]:
    """Read actual Adam step ranges, including restored optimizer history."""
    steps = [
        int(state["step"]) for state in optimizer.state.values() if "step" in state
    ]
    return {
        "minimum": min(steps, default=0),
        "maximum": max(steps, default=0),
        "parameters_with_state": len(steps),
    }


class TrainingLog:
    """Report invocation-scoped resource peaks and synchronized collection metrics."""

    def __init__(
        self,
        output: Path,
        device: torch.device,
        schedule: Any,
        trainer: Any,
        phase_times: dict[str, float],
        *,
        kind: str,
        log_every: int,
        started: float,
        started_at: str,
    ) -> None:
        self.output, self.device = output, device
        self.schedule, self.trainer = schedule, trainer
        self.phase_times = phase_times
        self.kind, self.log_every = kind, log_every
        self.invocation_started, self.invocation_started_at = started, started_at
        self.sampled_peak_process_gpu_bytes = 0
        self.sampled_peak_device_used_bytes = 0
        self.environment_metadata: str | None = None
        self.stream: Any | None = None

    def start(self, construction_seconds: float, restore_seconds: float) -> None:
        """Start timing once invocation metadata has been written."""
        self.run_start = time.perf_counter()
        self.record(
            "constructed",
            dict(
                construction_seconds=construction_seconds,
                restore_seconds=restore_seconds,
            ),
        )

    def prefilled(self, metrics: dict[str, torch.Tensor | int]) -> None:
        self.record(
            "prefill",
            {
                **{k: float(v) for k, v in metrics.items()},
                "seconds": time.perf_counter() - self.run_start,
            },
        )
        self.warmup_started = time.perf_counter()

    def warmed(self, values: dict[str, float]) -> None:
        count = self.schedule.warmup_updates
        if count % 25 == 0 or count == self.schedule.cfg.warmup_updates:
            self.record("model_warmup", values)

    def start_online(self) -> None:
        self.online_start = time.perf_counter()

    def online(self, record: dict, stream: Any) -> None:
        self.stream = stream
        record.update(
            elapsed_seconds=time.perf_counter() - self.online_start,
            allocated_bytes=torch.cuda.memory_allocated(self.device),
            reserved_bytes=torch.cuda.memory_reserved(self.device),
        )
        self.record("online", record)

    def resource_usage(self) -> dict[str, int | None]:
        """Sample device-wide usage and this process's Torch/native GPU allocation."""
        free, total = torch.cuda.mem_get_info(self.device)
        process_bytes = None
        try:
            output = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-compute-apps=pid,used_gpu_memory",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
            values = [
                int(memory.strip()) * 1024**2
                for pid, memory in (line.split(",", 1) for line in output.splitlines())
                if int(pid.strip()) == os.getpid() and memory.strip().isdigit()
            ]
            if values:
                process_bytes = sum(values)
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
        self.sampled_peak_process_gpu_bytes = max(
            self.sampled_peak_process_gpu_bytes, process_bytes or 0
        )
        self.sampled_peak_device_used_bytes = max(
            self.sampled_peak_device_used_bytes, total - free
        )
        return {
            "process_gpu_used_bytes": process_bytes,
            "device_used_bytes": total - free,
            "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            * 1024,
        }

    def summary(self, optimizers: dict[str, torch.optim.Optimizer]) -> dict[str, Any]:
        """Report optimizer progress and resource use at the final boundary."""
        resources = self.resource_usage()
        return {
            "kind": self.kind,
            "invocation_started_at": self.invocation_started_at,
            "environment_metadata": self.environment_metadata,
            "counters": self.schedule.state_dict(),
            "imagined_transitions": self.trainer.global_step,
            "phase_seconds": dict(self.phase_times),
            "optimizer_steps": {
                name: _optimizer_steps(optimizer)
                for name, optimizer in optimizers.items()
            },
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(self.device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(self.device),
            "process_peak_rss_bytes": resources["process_peak_rss_bytes"],
            "run_seconds": time.perf_counter() - self.run_start,
            "warmup_seconds": self.online_start - self.warmup_started,
            "resources_at_end": resources,
            "sampled_peak_process_gpu_bytes": self.sampled_peak_process_gpu_bytes
            or None,
            "sampled_peak_device_used_bytes": self.sampled_peak_device_used_bytes,
            "timing_scope": "Current invocation's host elapsed wall time; learner scalar metrics synchronize updates. APG contains policy_rollout_actor and critic. Construction and first calls include lazy runtime/kernel initialization. Group metrics by invocation_started_at to combine resumed runs.",
            "memory_scope": "Torch peaks cover this invocation. Process GPU usage includes native allocations from nvidia-smi; device usage includes other processes. Sampled maxima cover phase/log boundaries, not every allocation.",
        }

    def record(self, phase: str, metrics: dict[str, Any]) -> None:
        log_resources = (
            phase != "online" or self.schedule.iterations % self.log_every == 0
        )
        record = {
            "phase": phase,
            "kind": self.kind,
            "invocation_started_at": self.invocation_started_at,
            "environment_metadata": self.environment_metadata,
            "iteration": self.schedule.iterations,
            "counters": self.schedule.state_dict(),
            "imagined_transitions": self.trainer.global_step,
            "phase_seconds": dict(self.phase_times),
            "recorded_at": datetime.now(timezone.utc).isoformat(),
            "invocation_seconds": time.perf_counter() - self.invocation_started,
            **metrics,
        }
        if log_resources:
            record["resources"] = self.resource_usage()
        if self.stream is None:
            with (self.output / "metrics.jsonl").open("a") as stream:
                print(json.dumps(record, allow_nan=False), file=stream)
        else:
            print(json.dumps(record, allow_nan=False), file=self.stream, flush=True)
        if log_resources:
            print(json.dumps(record), flush=True)
