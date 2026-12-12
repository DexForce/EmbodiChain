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

"""Compare native DexSim and Isaac Lab batched camera rendering.

Run: python -m scripts.benchmark.tech_reports.rendering.experiments.r04_batch_rendering run --help
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from itertools import product
from pathlib import Path

from ...assets.rendering.r04_assets import load_manifest, prepare_assets, sha256_file
from ._r04_results import BACKENDS, compare_pair, summarize, write_report
from ._r04_workload import PHYSICS_DT_S, RENDER_DT_S, VIEW_SEED, save_json

__all__ = ["main", "run_all_benchmarks"]

_REPO_ROOT = Path(__file__).resolve().parents[5]
_WORKER = "scripts.benchmark.tech_reports.rendering.platforms._r04_worker"
_MODES = ("static", "simulation")
_MIB = 1024**2


def _wait_idle(nvml, handle) -> None:
    """Wait for the selected GPU to satisfy the source experiment's idle gate."""
    while True:
        memory = nvml.nvmlDeviceGetMemoryInfo(handle)
        gpu_load = nvml.nvmlDeviceGetUtilizationRates(handle).gpu
        if (
            memory.used * 100 / memory.total < 15
            and gpu_load < 15
            and not nvml.nvmlDeviceGetComputeRunningProcesses(handle)
        ):
            return
        print(
            "Waiting for the selected GPU to be idle (<15% load and memory).",
            file=sys.stderr,
        )
        time.sleep(10)


def _rr_evidence(directory: Path, backend: str, result: dict) -> tuple[str, list[str]]:
    logs = (directory / "process.log").read_text(encoding="utf-8", errors="replace")
    kit_log = directory / "scratch" / "kit.log"
    if kit_log.is_file():
        logs += "\n" + kit_log.read_text(encoding="utf-8", errors="replace")
    warnings = set()
    ready = False
    for line in logs.splitlines():
        lower = line.lower()
        if (
            "dlss" not in lower
            and "dldenoiser" not in lower
            and "ray reconstruction" not in lower
        ):
            continue
        if any(
            word in lower
            for word in (
                "failed",
                "fallback",
                "falling back",
                "unsupported",
                "not supported",
                "initialization incomplete",
            )
        ):
            raise RuntimeError(f"RR fallback or failure: {line.strip()}")
        if "dlss ready:" in lower and "rr=true, sr=false" in lower:
            ready = True
        if "dlss increasing input dimensions:" in lower:
            message = line[lower.index("dlss increasing input dimensions:") :].strip()
            warnings.add(message)
    if backend == "dexsim":
        if not ready:
            raise RuntimeError("DexSim RR-ready evidence missing from process.log")
        return "native DLSS-ready RR=true/SR=false log and completed exposures", sorted(
            warnings
        )
    settings = result["runtime"]["renderer_settings"]
    if not settings.get("/rtx-transient/dldenoiser/enabled"):
        raise RuntimeError("Isaac Lab RTX denoiser readback is disabled")
    return (
        "RTX setting readback and completed exposures; logs checked for fallback",
        sorted(warnings),
    )


def _stop_worker(child: subprocess.Popen) -> None:
    """Stop the worker's owned process group after a cancellation or error."""
    try:
        os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        child.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGKILL)
        child.wait()


def _telemetry_summary(samples: list[dict]) -> dict:
    measured = [sample for sample in samples if sample["phase"] == "measure"]
    rss = [
        sample["rss_bytes"] for sample in measured if sample["rss_bytes"] is not None
    ]
    device = [sample["device_bytes"] for sample in measured]
    return {
        "device_peak_mib": max(device) / _MIB if device else None,
        "device_delta_mib": (
            (device[-1] - device[0]) / _MIB if len(device) > 1 else None
        ),
        "rss_delta_mib": (rss[-1] - rss[0]) / _MIB if len(rss) > 1 else None,
        "gpu_mean_percent": (
            statistics.mean(sample["gpu_percent"] for sample in measured)
            if measured
            else None
        ),
        "measurement_samples": len(measured),
        "gpu_memory_scope": "whole device, including desktop",
    }


def _run_worker(python: Path, config: dict, directory: Path, nvml, handle) -> dict:
    import psutil

    directory.mkdir()
    scratch = directory / "scratch"
    cache = directory.parent / "runtime-cache" / config["backend"]
    scratch.mkdir()
    cache.mkdir(parents=True, exist_ok=True)
    config_path = directory / "config.json"
    config = {**config, "scratch": "evidence"}
    save_json(config_path, config)
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": config["gpu_uuid"],
        "PYTHONPATH": str(_REPO_ROOT),
        "PYTHONUNBUFFERED": "1",
        "PYTHONPYCACHEPREFIX": str(cache / "pycache"),
        "XDG_CACHE_HOME": str(cache),
        "CUDA_CACHE_PATH": str(cache / "cuda"),
        "OPTIX_CACHE_PATH": str(cache / "optix"),
        "SDL_VIDEODRIVER": "dummy",
        "VK_LOADER_LAYERS_DISABLE": "*validation*",
    }
    command = [str(python), "-m", _WORKER, "--config", str(config_path)]
    phase_file = directory / "phase.txt"
    result_file = directory / "result.json"
    result = {"config": config}
    samples: list[dict] = []
    child = None
    started = time.monotonic()
    # NVRTC rejects long temp paths, even when the run directory itself is valid.
    temporary = tempfile.TemporaryDirectory(prefix="r04-", dir="/tmp")
    try:
        work = Path(temporary.name)
        (work / config["scratch"]).symlink_to(scratch, target_is_directory=True)
        env.update(TMPDIR=str(work), TMP=str(work), TEMP=str(work))
        with (directory / "process.log").open("w", encoding="utf-8") as log:
            child = subprocess.Popen(
                command,
                cwd=work,
                env=env,
                start_new_session=True,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            try:
                process = psutil.Process(child.pid)
            except psutil.NoSuchProcess:
                process = None
            while child.poll() is None:
                elapsed = time.monotonic() - started
                phase = (
                    phase_file.read_text(encoding="utf-8")
                    if phase_file.exists()
                    else "startup"
                )
                owned_pids = {child.pid}
                rss = None
                if process is not None:
                    try:
                        owned_pids.update(
                            p.pid for p in process.children(recursive=True)
                        )
                        rss = process.memory_info().rss
                    except psutil.NoSuchProcess:
                        pass
                compute_pids = {
                    p.pid for p in nvml.nvmlDeviceGetComputeRunningProcesses(handle)
                }
                foreign = compute_pids - owned_pids
                if foreign:
                    raise RuntimeError(
                        f"Other GPU processes during sample: {sorted(foreign)}"
                    )
                samples.append(
                    {
                        "elapsed_s": elapsed,
                        "phase": phase,
                        "device_bytes": nvml.nvmlDeviceGetMemoryInfo(handle).used,
                        "gpu_percent": nvml.nvmlDeviceGetUtilizationRates(handle).gpu,
                        "rss_bytes": rss,
                    }
                )
                time.sleep(0.2)
            child.wait()
        if result_file.is_file():
            result.update(json.loads(result_file.read_text(encoding="utf-8")))
        if child.returncode != 0 or result.get("status") != "success":
            cause = result.get("error", f"exit status {child.returncode}")
            raise RuntimeError(
                f'{config["backend"]} failed: {cause}; see {directory / "process.log"}'
            )
        rr_evidence, warnings = _rr_evidence(directory, config["backend"], result)
        result["rr_evidence"] = rr_evidence
        result["renderer_warnings"] = warnings
    except BaseException as error:
        if child is not None:
            _stop_worker(child)
        if result_file.is_file():
            result.update(json.loads(result_file.read_text(encoding="utf-8")))
        result.update(status="failed", driver_error=str(error) or type(error).__name__)
        raise
    finally:
        temporary.cleanup()
        result.update(
            command=command,
            returncode=child.returncode if child is not None else None,
            telemetry_summary=_telemetry_summary(samples),
        )
        save_json(directory / "telemetry.json", samples)
        save_json(result_file, result)
    return result


def _cases(args: argparse.Namespace) -> list[dict]:
    cases = []
    for arenas, quality, repeat, mode in product(
        args.arenas, args.qualities, range(1, args.repeats + 1), _MODES
    ):
        pair_id = f"a{arenas}-q{quality}-r{repeat}-{mode}"
        order = BACKENDS if repeat % 2 else BACKENDS[::-1]
        for backend in order:
            cases.append(
                {
                    "pair_id": pair_id,
                    "arenas": arenas,
                    "quality": quality,
                    "repeat": repeat,
                    "mode": mode,
                    "backend": backend,
                    "directory": f"{pair_id}-{backend}",
                    "status": "not_run",
                }
            )
    return cases


def run_all_benchmarks(args: argparse.Namespace) -> Path:
    """Prepare R-04 inputs, execute the paired matrix, and publish its evidence."""
    import pynvml

    interpreters = {
        "dexsim": args.dexsim_python.expanduser().absolute(),
        "isaaclab": args.isaaclab_python.expanduser().absolute(),
    }
    for backend, path in interpreters.items():
        if not path.is_file() or not os.access(path, os.X_OK):
            raise FileNotFoundError(f"{backend} Python is unavailable: {path}")
    root = (
        (
            args.output_dir
            or Path(
                "outputs/benchmarks",
                f"r04_batch_rendering_{datetime.now():%Y%m%d_%H%M%S_%f}",
            )
        )
        .expanduser()
        .resolve()
    )
    root.mkdir(parents=True, exist_ok=False)
    settings = {
        "arenas": args.arenas,
        "resolution": [args.size, args.size],
        "qualities": args.qualities,
        "scene_profile": args.scene_profile,
        "warmup": args.warmup,
        "frames": args.frames,
        "repeats": args.repeats,
        "view_seed": VIEW_SEED,
        "physics_dt_s": PHYSICS_DT_S,
        "render_dt_s": RENDER_DT_S,
        "dexverse_commit": load_manifest()["dexverse_commit"],
    }
    source_paths = (
        *Path(__file__).parent.glob("*r04*.py"),
        *Path(__file__).parents[1].joinpath("platforms").glob("*r04*.py"),
    )
    report = {
        "schema_version": 1,
        "experiment": "R-04",
        "status": "running",
        "settings": settings,
        "source_sha256": {
            str(path.relative_to(_REPO_ROOT)): sha256_file(path)
            for path in sorted(source_paths)
        },
        "sample_columns": ["physics_s", "render_and_gpu_delivery_s", "total_s"],
        "cases": _cases(args),
        "pairs": [],
    }
    output = root / "comparison.json"
    save_json(output, report)
    try:
        asset_root, report["assets"] = prepare_assets(
            destination=root / "assets" / "preview-v4",
            asset_root=args.asset_root,
            asset_archive=args.asset_archive,
            revision=args.asset_revision,
            cache_dir=args.cache_dir,
            offline=args.offline,
        )
        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(args.gpu_id)
            uuid = pynvml.nvmlDeviceGetUUID(handle)
            report["gpu"] = {
                "nvml_index": args.gpu_id,
                "uuid": uuid,
                "pci_bus_id": pynvml.nvmlDeviceGetPciInfo(handle).busId,
                "name": pynvml.nvmlDeviceGetName(handle),
                "driver": pynvml.nvmlSystemGetDriverVersion(),
            }
            save_json(output, report)
            for offset in range(0, len(report["cases"]), 2):
                pair = report["cases"][offset : offset + 2]
                for case in pair:
                    try:
                        _wait_idle(pynvml, handle)
                        case["status"] = "running"
                        save_json(output, report)
                        print(f'R-04 {case["directory"]}', file=sys.stderr, flush=True)
                        result = _run_worker(
                            interpreters[case["backend"]],
                            {
                                **case,
                                "size": args.size,
                                "warmup": args.warmup,
                                "frames": args.frames,
                                "gpu_uuid": uuid,
                                "scene_profile": args.scene_profile,
                                "asset_root": str(asset_root),
                                "asset_files": report["assets"]["files"],
                            },
                            root / case["directory"],
                            pynvml,
                            handle,
                        )
                        case.update(
                            status="success",
                            rr_evidence=result["rr_evidence"],
                            renderer_warnings=result["renderer_warnings"],
                        )
                    except BaseException as error:
                        case.update(
                            status="failed", error=str(error) or type(error).__name__
                        )
                        raise
                    finally:
                        save_json(output, report)
                report["pairs"].append(compare_pair(root, pair[0]["pair_id"], *pair))
                save_json(output, report)
            _wait_idle(pynvml, handle)
        finally:
            pynvml.nvmlShutdown()
        report["status"] = "success"
    except BaseException as error:
        report.update(status="failed", error=str(error) or type(error).__name__)
        raise
    finally:
        try:
            report["summary"] = summarize(root, report)
        finally:
            save_json(output, report)
        summary_path = write_report(root, report)
        print(f"Markdown report saved: {summary_path}", file=sys.stderr)
    return root


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Run the paired R-04 experiment")
    run.add_argument("--dexsim-python", required=True, type=Path)
    run.add_argument("--isaaclab-python", required=True, type=Path)
    run.add_argument("--arenas", type=int, nargs="+", default=[1024])
    run.add_argument("--qualities", type=int, choices=(2, 3), nargs="+", default=[2, 3])
    run.add_argument("--size", type=int, default=128)
    run.add_argument("--warmup", type=int, default=120)
    run.add_argument("--frames", type=int, default=300)
    run.add_argument("--repeats", type=int, default=3)
    run.add_argument(
        "--gpu-id", type=int, default=0, help="Physical GPU index reported by NVML"
    )
    run.add_argument("--output-dir", type=Path)
    run.add_argument(
        "--scene-profile", choices=("baseline", "enriched"), default="enriched"
    )
    assets = run.add_mutually_exclusive_group()
    assets.add_argument("--asset-root", type=Path)
    assets.add_argument("--asset-archive", type=Path)
    assets.add_argument(
        "--asset-revision", help="Override the pinned full Hugging Face commit SHA"
    )
    run.add_argument("--cache-dir", type=Path)
    run.add_argument(
        "--offline", action="store_true", help="Use only the local Hub cache"
    )
    rebuild = commands.add_parser(
        "report", help="Rebuild the Markdown report from saved runs"
    )
    rebuild.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.command == "run":
        if (
            min(*args.arenas, args.size, args.frames, args.repeats) <= 0
            or args.warmup < 0
            or args.gpu_id < 0
            or len(args.arenas) != len(set(args.arenas))
            or len(args.qualities) != len(set(args.qualities))
        ):
            run.error(
                "Require positive sample counts, unique matrix values, and nonnegative warmup/GPU index"
            )
        if max(args.arenas) > 4096:
            run.error("The Isaac Lab single atlas supports at most 4096 camera views")
    return args


def main(argv: list[str] | None = None) -> None:
    """Dispatch to a new GPU run or simulator-free report rebuilding."""
    args = _parse_args(argv)
    if args.command == "run":
        root = run_all_benchmarks(args)
        print(root)
    else:
        root = args.run_dir.expanduser().resolve()
        report = json.loads((root / "comparison.json").read_text(encoding="utf-8"))
        print(write_report(root, report))


if __name__ == "__main__":
    main()
