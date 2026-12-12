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

"""Execute the upstream CLI and publish a validated candidate."""

from __future__ import annotations
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import tempfile

from .provider import digest, read, write_json
from .package import publish


class Cancelled(Exception):
    pass


def execute(root: Path) -> None:
    spec = read(root / "request.json")
    profile = spec["profile"]
    options = spec["options"]
    checkout = Path(profile["checkout"]).resolve()
    runs = checkout / "src/engine/runs"
    runs.mkdir(parents=True, exist_ok=True)
    case = Path(tempfile.mkdtemp(prefix="gensim-" + root.name[:16] + "-", dir=runs))
    write_json(root / "case.json", {"case": str(case)})
    python = profile.get("python", "python3.10")
    blender = profile.get("blender", "blender")
    cli = [python, str(checkout / "scene_workflow.py")]
    env = {k: v for k, v in os.environ.items() if not k.startswith("RHG_")}
    settings = profile.get("runtime_env", {})
    if any(not k.startswith("RHG_") for k in settings):
        raise ValueError("runtime_env accepts RoboHome settings only")
    env.update(settings)
    env.update(
        RHG_BLENDER=blender,
        RHG_RPLAN_SEEDS=str(root / "plans.json"),
        PYTHONPATH=str(checkout / "src/engine/supervisor_site"),
    )

    def run(stage: str, command: list) -> None:
        if (root / "cancel").exists():
            raise Cancelled
        write_json(root / "status.json", {"status": "running", "stage": stage})
        with (root / f"{stage}.log").open("wb") as log:
            proc = subprocess.Popen(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                cwd=checkout,
                env=env,
            )
            while proc.poll() is None:
                if (root / "cancel").exists():
                    os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        proc.wait(5)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()
                    raise Cancelled
                time.sleep(0.15)
            if proc.returncode:
                raise RuntimeError(
                    f"{stage} exited {proc.returncode}: "
                    + (root / f"{stage}.log")
                    .read_bytes()[-600:]
                    .decode(errors="replace")
                )

    mode = options.get("mode", "shell")
    if mode == "furnished":
        for key in (
            "RHG_ROOTFS",
            "RHG_LIBRARY_ROOT",
            "RHG_RUNTIME_TEMPLATE",
            "RHG_PREPARED_ASSET_POOL",
            "RHG_COLLISION_FRAME_MAPPINGS",
        ):
            if not Path(settings.get(key, "/nonexistent")).exists():
                raise ValueError(f"Furnished generation requires {key}")
        lockfile = Path(profile["release_lock"])
        if digest(lockfile) != options.get("release_sha256"):
            raise ValueError("Asset release lock digest mismatch")
        files = {
            (lockfile.parent / file).resolve(): sha
            for file, sha in read(lockfile)["files"].items()
        }
        template = Path(settings["RHG_RUNTIME_TEMPLATE"]).resolve(strict=True)
        pool = Path(settings["RHG_PREPARED_ASSET_POOL"]).resolve(strict=True)
        required = {
            template,
            pool,
            pool.with_suffix(".receipt.json"),
            Path(settings["RHG_COLLISION_FRAME_MAPPINGS"]).resolve(),
            Path(read(template)["annotation_index"]).resolve(),
        }
        if not required.issubset(files):
            raise ValueError(
                "Release lock must cover the runtime, annotation index, pool, receipt, and collision mappings"
            )
        for file, sha in files.items():
            if digest(file) != sha:
                raise ValueError(f"Asset release mismatch: {file}")
    seed = str(options.get("seed", 42))
    if type(options.get("description", "")) is not str:
        raise ValueError("description must be text")
    description = options.get("description", "")
    run(
        "shell",
        cli
        + ["build-shell", "--case", str(case), "--seed", seed]
        + (["--description", description] if description else []),
    )
    shell = read(case / "native_shell_result.json")
    if not shell["passed"]:
        raise ValueError("Shell readback failed")
    blend = Path(shell["blend"])
    if mode == "furnished":
        requirements = read(Path(spec["requirements_path"]))
        labels = requirements.get("configuration", {}).get("descriptions", {})
        prompt = root / "furnishing.txt"
        prompt.write_text(
            description
            + "\nRequired scene objects and supports: "
            + ", ".join(str(v) for v in labels.values())
        )
        run(
            "prepare",
            cli
            + [
                "prepare",
                "--case",
                str(case),
                "--seed",
                seed,
                "--prompt-file",
                str(prompt),
            ],
        )
        run("execute", cli + ["execute", "--case", str(case)])
        run("audit", cli + ["audit", "--case", str(case)])
        summary = read(case / "execution_summary.json")
        if summary.get("exit_code") != 0 or not all(
            summary.get(k) is True
            for k in ("geometry_passed", "output_contract_passed")
        ):
            raise ValueError("Furnished geometry or output contract failed")
        # Use the release's own recovery-aware selection, in its own interpreter.
        run(
            "locate",
            [
                python,
                "-c",
                "import sys;sys.path.insert(0,'src');from render_case import final_scene;print(final_scene(sys.argv[1])[1])",
                str(case),
            ],
        )
        blend = Path((root / "locate.log").read_text().strip().splitlines()[-1])
    scene = read(blend.parent / "composition_manifest.runtime.json")
    living = next(
        r for r in scene["floor_plan"]["rooms"] if r["room_type"] == "living_room"
    )
    x0, y0, x1, y1 = living["bounds_m"]
    origin = [(x0 + x1) / 2, (y0 + y1) / 2, 0]
    task_assets = []
    if "task_assets_sha256" in options:
        assetfile = Path(profile["task_assets"])
        if digest(assetfile) != options["task_assets_sha256"]:
            raise ValueError("Task asset recipe digest mismatch")
        task_assets = read(assetfile)["objects"]
        for index, item in enumerate(task_assets):
            if "mesh" in item:
                source = (assetfile.parent / item["mesh"]).resolve(strict=True)
                if source.suffix.lower() != ".glb" or not source.is_relative_to(
                    assetfile.parent.resolve()
                ):
                    raise ValueError(
                        "Task mesh must be a local GLB inside the recipe directory"
                    )
                frozen = root / f"task-{index}.glb"
                shutil.copyfile(source, frozen)
                if digest(frozen) != item["mesh_sha256"]:
                    raise ValueError(f"Task mesh content mismatch for {item['uid']}")
                item["mesh"] = str(frozen)
    run(
        "pbr",
        [
            blender,
            "--factory-startup",
            "-b",
            str(blend),
            "--python-exit-code",
            "1",
            "-P",
            str(checkout / "src/export_pbr_scene.py"),
            "--",
            "--binary-only",
            str(root / "pbr"),
        ],
    )
    run(
        "physics",
        cli
        + [
            "export-sim",
            "--export",
            str(root / "pbr"),
            "--manifest",
            str(blend.parent / "composition_manifest.runtime.json"),
            "--out",
            str(root / "sim"),
            "--no-usd",
            "--no-mjcf",
        ],
    )
    write_json(
        root / "conversion.json",
        {"origin": origin, "entities": scene["entities"], "task_assets": task_assets},
    )
    dst = root / "candidate"
    dst.mkdir()
    run(
        "visuals",
        [
            blender,
            "--factory-startup",
            "-b",
            str(blend),
            "--python-exit-code",
            "1",
            "-P",
            str(Path(__file__).with_name("visuals.py")),
            "--",
            str(root),
        ],
    )
    shell_slab = read(Path(shell["scene"]) / "composition_manifest.runtime.json")[
        "floor_slab"
    ]
    write_json(
        dst / "home_semantics.json",
        {
            "source_floor_plan": scene["floor_plan"],
            "floor_slab": shell_slab,
            "world_origin_in_source_m": origin,
            "source_connectivity": shell["connectivity"],
            "source_physics": read(root / "sim/sim_manifest.json"),
            "mode": mode,
            "revision": spec["revision"],
            "seed": int(seed),
            "plan_sha256": spec["plan_hash"],
        },
    )
    shutil.copyfile(
        case
        / (
            "execution_summary.json"
            if mode == "furnished"
            else "native_shell_result.json"
        ),
        dst / "source_report.json",
    )
    write_json(root / "status.json", {"status": "running", "stage": "package"})
    publish(root)
    if (root / "cancel").exists():
        raise Cancelled
    write_json(root / "status.json", {"status": "succeeded", "stage": "published"})


if __name__ == "__main__":
    root = Path(sys.argv[1])
    try:
        execute(root)
    except Cancelled:
        write_json(
            root / "status.json",
            {"status": "cancelled", "stage": read(root / "status.json").get("stage")},
        )
    except Exception as exc:
        write_json(
            root / "status.json",
            {
                "status": "failed",
                "stage": read(root / "status.json").get("stage"),
                "reason": f"{type(exc).__name__}: {exc}",
            },
        )
        raise
