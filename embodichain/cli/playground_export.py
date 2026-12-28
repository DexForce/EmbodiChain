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

"""Generate Playground commands from registry metadata without loading providers."""

from __future__ import annotations

import shlex
from pathlib import Path
from typing import Any

from embodichain import __version__
from embodichain.demo_registry import DemoPresetSpec
from embodichain.policy_registry import PolicySpec
from embodichain.scene_registry import SceneSpec

__all__ = ["demo_launch", "playground_launch", "scene_launch"]


def _sdk_version() -> str:
    version = __version__
    if version == "unknown":
        source_version = Path(__file__).resolve().parents[2] / "VERSION"
        if source_version.is_file():
            version = source_version.read_text(encoding="utf-8").strip()
    return version


def playground_launch(
    spec: PolicySpec, *, manifest: Path | None = None
) -> dict[str, Any]:
    """Describe a policy's default launches and first-use requirements.

    Commands are POSIX shell examples. A local checkpoint path is a placeholder.
    Downloads describe a cold policy cache, independent of local readiness.
    Unsupported standalone policies have no launches.
    """
    target = ["--manifest", str(manifest)] if manifest else [spec.policy_id]
    cli = ["embodichain", "playground"]
    cfg = spec.provider_config
    setup = cfg.get("playground_setup", {})
    downloads = list(setup.get("downloads", ()))
    dependencies = list(setup.get("dependencies", ()))
    if spec.artifacts.pretrained_model_id:
        downloads.append("rl_bundle")
    if cfg.get("artifact_source", {}).get("kind") == "git_sparse":
        downloads.append("git_assets")
        dependencies.append("Git")
    checkpoint = cfg.get("requires_checkpoint", False)
    prepare = [*cli, "prepare", *target]
    launches = []
    for scenario in spec.interface.scenarios or (None,):
        command = [*cli, "run", *target]
        if len(spec.interface.scenarios) > 1:
            command.extend(["--scenario", scenario])
        if checkpoint:
            command.extend(["--checkpoint", "/path/to/model.onnx"])
        for mode in ("viewer", "web", "headless"):
            if not getattr(spec.runtime, "supports_" + mode):
                continue
            run = [*command, "--" + mode]
            extra = setup.get(mode, {})
            steps = [shlex.join(prepare)] if spec.artifacts.requires_prepare else []
            if example := extra.get("prepare_example"):
                steps.append(
                    shlex.join(
                        ["embodichain", "run-example", example, "--prepare-assets"]
                    )
                )
            launches.append(
                {
                    "scenario": scenario,
                    "mode": mode,
                    "run": shlex.join(run),
                    "prepare": steps,
                    "offline": shlex.join([*run, "--offline"]),
                    "cache": shlex.join([*run, "--cache-dir", "./policy-cache"]),
                    "downloads": [*downloads, *extra.get("downloads", ())],
                    "dependencies": [*dependencies, *extra.get("dependencies", ())],
                }
            )
    return {
        "schema_version": 1,
        "sdk_version": _sdk_version(),
        "auto_prepare": bool(launches and spec.artifacts.requires_prepare),
        "extras": list(spec.artifacts.optional_extras),
        "requires_checkpoint": bool(checkpoint),
        "launches": launches,
    }


def scene_launch(spec: SceneSpec, *, manifest: Path | None = None) -> dict[str, Any]:
    """Describe a reusable scene's launch, preparation, and validation commands."""
    target = (
        ["--scene", spec.scene_id, "--manifest", str(manifest)]
        if manifest
        else ["--scene", spec.scene_id]
    )
    prepare_target = ["--manifest", str(manifest)] if manifest else [spec.scene_id]
    cli = ["embodichain", "playground"]
    prepare_steps = (
        [shlex.join([*cli, "scene", "prepare", *prepare_target])]
        if spec.artifacts.requires_prepare
        else []
    )
    launches: list[dict[str, Any]] = []
    for mode in ("viewer", "viser", "web", "headless"):
        if not getattr(spec.runtime, f"supports_{mode}"):
            continue
        cmd = [*cli, "run", *target, f"--{mode}"]
        if mode == "headless" and not spec.runtime.visual_only:
            cmd.extend(["--simulate", "--steps", "60"])
        launches.append(
            {
                "mode": mode,
                "run": shlex.join(cmd),
                "prepare": list(prepare_steps),
                "offline": shlex.join([*cmd, "--offline"]),
                "downloads": list(spec.artifacts.data_assets),
            }
        )
    result: dict[str, Any] = {
        "schema_version": 1,
        "sdk_version": _sdk_version(),
        "auto_prepare": bool(launches and spec.artifacts.requires_prepare),
        "validate": shlex.join(
            [*cli, "scene", "validate", *prepare_target, "--runtime"]
        ),
        "fingerprint": spec.fingerprint(),
        "supports_multi_env": spec.supports_multi_env,
        "supports_editable_gensim": spec.supports_editable_gensim,
        "evidence": spec.evidence.to_dict(),
        "launches": launches,
    }
    if spec.supports_editable_gensim:
        result["export_gensim"] = shlex.join(
            [
                *cli,
                "scene",
                "export-gensim",
                *prepare_target,
                "--output",
                "./scene_export",
            ]
        )
    return result


def demo_launch(
    spec: DemoPresetSpec, *, manifest: Path | None = None
) -> dict[str, Any]:
    """Describe a saved demo preset's default launch commands."""
    target = (
        ["--demo", spec.demo_id, "--manifest", str(manifest)]
        if manifest
        else ["--demo", spec.demo_id]
    )
    cli = ["embodichain", "playground", "run", *target]
    return {
        "schema_version": 1,
        "sdk_version": _sdk_version(),
        "run": shlex.join(cli),
        "headless": shlex.join([*cli, "--headless"]),
        "offline": shlex.join([*cli, "--headless", "--offline"]),
        "scene_id": spec.scene_id,
        "robot_id": spec.robot_id,
        "policy_id": spec.policy_id,
        "scenario": spec.scenario,
    }
