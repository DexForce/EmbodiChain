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

"""Complete one R-04 engine sample in its isolated interpreter."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from ...assets.rendering.r04_assets import sha256_file
from ..experiments._r04_workload import capture_metrics, load_workload, save_json

__all__ = ["main"]


def _native_libraries() -> dict[str, str]:
    maps = Path("/proc/self/maps")
    if not maps.exists():
        return {}
    names = {"libDexSim.so", "libengine.so", "librender-optix.so"}
    paths = {
        Path(line.split(maxsplit=5)[-1])
        for line in maps.read_text(encoding="utf-8").splitlines()
    }
    return {
        str(path): sha256_file(path)
        for path in sorted(paths)
        if path.name in names and path.is_file()
    }


def _run(config: dict, directory: Path) -> None:
    """Collect completed-frame samples, then capture and validate the evidence."""
    phase_path = directory / "phase.txt"

    def phase(name: str) -> None:
        pending = phase_path.with_suffix(".pending")
        pending.write_text(name, encoding="utf-8")
        pending.replace(phase_path)

    phase("setup")
    samples: list[list[float]] = []
    result = {
        "config": config,
        "status": "running",
        "python": sys.executable,
        "python_version": sys.version.split()[0],
        "samples_s": samples,
    }
    model = None
    try:
        workload = load_workload(
            Path(config["asset_root"]),
            config["arenas"],
            config["scene_profile"],
            config["asset_files"],
        )
        if config["backend"] == "dexsim":
            from .dexsim_r04 import DexSimScene

            model = DexSimScene(config, workload)
        else:
            from .isaaclab_r04 import IsaacLabScene

            model = IsaacLabScene(config, workload)
        started = time.perf_counter()
        model.setup()
        actual_uuid = str(model.torch.cuda.get_device_properties(0).uuid)
        if f"GPU-{actual_uuid}".casefold() != config["gpu_uuid"].casefold():
            raise RuntimeError(f"CUDA device UUID mismatch: {actual_uuid}")
        model.prime()
        result.update(
            setup_s=time.perf_counter() - started,
            runtime=model.runtime(),
            workload=workload.identity,
            torch_threads=model.torch.get_num_threads(),
        )

        simulation = config["mode"] == "simulation"
        warmup = max(1, config["warmup"])
        phase("warmup")
        for _ in range(warmup):
            if simulation:
                model.step()
            model.render()

        # A pre-window fence and each adapter's completion fence keep delayed
        # Vulkan/Kit work out of the following sample.
        model.synchronize()
        phase("measure")
        for _ in range(config["frames"]):
            started = time.perf_counter()
            if simulation:
                model.step()
            stepped = time.perf_counter() if simulation else started
            model.render()
            ended = time.perf_counter()
            samples.append([stepped - started, ended - stepped, ended - started])
        phase("validation")
        steps = warmup + config["frames"] if simulation else 0
        attachments, validation = model.capture(warmup + config["frames"] + 1, steps)
        quality = capture_metrics(
            attachments["rgb"], attachments["depth"], config["arenas"], config["size"]
        )
        for name, shape in (
            ("camera_poses", (config["arenas"], 4, 4)),
            ("intrinsics", (config["arenas"], 3, 3)),
            ("body_poses", (config["arenas"], 7)),
        ):
            value = attachments[name]
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"Invalid {name} capture: {value.shape}")
        evidence = directory / "frames.npz"
        np.savez_compressed(evidence, **attachments)
        result.update(
            status="success",
            frames_path=evidence.name,
            frames_sha256=sha256_file(evidence),
            validation={
                **validation,
                **quality,
                "physics_steps_after_setup": steps,
                "warmup_frames": warmup,
                "timed_frames": len(samples),
                "quality_capture_frames": 1,
            },
        )
        phase("complete")
    except BaseException as error:
        phase("failed")
        result.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        try:
            result["native_libraries"] = _native_libraries()
        except OSError as error:
            result["native_library_hash_error"] = str(error)
        save_json(directory / "result.json", result)
        if model is not None:
            model.close()


def main() -> None:
    """Read the resolved case from the orchestrator's JSON file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    _run(json.loads(args.config.read_text(encoding="utf-8")), args.config.parent)


if __name__ == "__main__":
    main()
