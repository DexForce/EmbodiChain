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

"""Compilation context and sealed invocation bindings for fitted deployments."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

from embodichain.data_pipeline.skill_fitting import file_digest

if TYPE_CHECKING:
    from .invocation_policy import InvocationPolicyBinding

__all__ = ["load_invocation_bindings"]

_BINDING_SCHEMA = "fitted-task-program/v1"


def _read_yaml(path: Path) -> dict:
    value = yaml.safe_load(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"Expected a mapping in {path.name}.")
    return value


def _compile_fitted_deployment(root: Path):
    from embodichain.lab.task_program.integrations.composition import (
        load_configured_task_program_deployment,
    )
    from embodichain.lab.task_program.semantics.integration import (
        SemanticIntegrationManifest,
    )

    deployment = _read_yaml(root / "deployment.yaml")
    embodiment = _read_yaml(root / deployment["embodiment"]["component"])
    cfg = load_configured_task_program_deployment(
        task_program=deployment["task_program"],
        skill_profile=embodiment["skill_profile"],
        base_dir=root,
    )
    catalog = cfg.integration.registration.catalog
    program = catalog.preflight(cfg.load_program())
    semantic = SemanticIntegrationManifest(
        scene=catalog.scene,
        robot_profile=catalog.robot_profile,
        call_catalog=catalog.call_catalog,
        runtime_preset=cfg.selection.runtime_preset,
    )
    return program, semantic, cfg.integration.integration_fingerprint


def load_invocation_bindings(deployment: Path) -> tuple[InvocationPolicyBinding, ...]:
    """Verify ownership of all files and validate policies against a fresh compile.

    Args:
        deployment: Path to the Task Program deployment.

    Returns:
        Validated bindings in declaration order, or an empty tuple when the
        deployment has no fitted invocation bindings.
    """
    root = deployment.resolve(strict=True).parent
    path = root / "invocation_bindings.json"
    seal_path = root / "manifest.json"
    if not path.is_file():
        seal = json.loads(seal_path.read_text()) if seal_path.is_file() else None
        if isinstance(seal, dict) and seal.get("schema") == _BINDING_SCHEMA:
            raise ValueError(
                "Missing sealed fitted Task Program artifact: invocation_bindings.json."
            )
        return ()

    from embodichain.lab.task_program.integrations.invocation_policy import (
        BoundInvocationPolicies,
        InvocationPolicyBinding,
    )

    if deployment.resolve(strict=True) != root / "deployment.yaml":
        raise ValueError(
            "Fitted invocation bindings require their sealed deployment.yaml."
        )
    seal = json.loads(seal_path.read_text())
    declaration = json.loads(path.read_text())
    if seal["schema"] != _BINDING_SCHEMA or declaration["schema"] != _BINDING_SCHEMA:
        raise ValueError("Unsupported fitted Task Program binding.")
    for required in (
        "deployment.yaml",
        "invocation_bindings.json",
        "source_map.json",
        "compile_report.json",
    ):
        if required not in seal["files"]:
            raise ValueError(
                f"Missing sealed fitted Task Program artifact: {required}."
            )
    for name, digest in seal["files"].items():
        candidate = (root / name).resolve(strict=True)
        if not candidate.is_relative_to(root) or file_digest(candidate) != digest:
            raise ValueError(f"Fitted Task Program artifact has changed: {name}.")
    program, manifest, integration_hash = _compile_fitted_deployment(root)
    if declaration["integration_fingerprint"] != integration_hash:
        raise ValueError("Fitted Task Program integration has changed.")
    bindings = tuple(
        InvocationPolicyBinding(**item) for item in declaration["bindings"]
    )
    if not bindings:
        raise ValueError("A sealed fitted Task Program requires an invocation policy.")
    BoundInvocationPolicies(program, bindings).validate_manifest(program, manifest)
    return bindings
