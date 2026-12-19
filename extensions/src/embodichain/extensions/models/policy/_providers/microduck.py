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

"""Provider for Pollen Robotics official MicroDuck 50 Hz ONNX policies."""

from __future__ import annotations

import importlib.util
import shutil
from collections.abc import Mapping
from hashlib import file_digest
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Any
from urllib.request import Request, urlopen

from embodichain.lab.policy.controller import (
    MotionPolicyAdapterController,
    RobotPolicyController,
)
from embodichain.lab.policy.playground import (
    PlaygroundSession,
    SimulationPlaygroundSession,
)
from embodichain.lab.policy.provider import (
    ArtifactStatus,
    PlaygroundRunOptions,
    PreparedArtifacts,
    SessionCapabilitySpec,
)
from embodichain.policy_registry import PolicySpec

if TYPE_CHECKING:
    from embodichain.lab.policy.composition import ComposedRobotPolicy

__all__ = ["MicroDuckProvider"]


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def _download_verified(
    url: str, dest: Path, expected_sha: str, *, offline: bool
) -> Path:
    if dest.is_file() and _sha256(dest) == expected_sha:
        return dest
    if offline:
        raise FileNotFoundError(
            f"Missing cached MicroDuck ONNX file {dest} in --offline mode."
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        req = Request(url, headers={"User-Agent": "EmbodiChain Policy Playground"})
        with (
            urlopen(req, timeout=60) as resp,
            NamedTemporaryFile(dir=dest.parent, delete=False) as handle,
        ):
            tmp_path = Path(handle.name)
            shutil.copyfileobj(resp, handle)
        if _sha256(tmp_path) != expected_sha:
            raise ValueError(f"Checksum mismatch for {url}.")
        tmp_path.replace(dest)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
    return dest


class MicroDuckProvider:
    """Serve Pollen Robotics MicroDuck ONNX behaviors across App, Playground, and DexPilot."""

    def check_dependencies(self, spec: PolicySpec) -> tuple[str, ...]:
        del spec
        if importlib.util.find_spec("onnxruntime") is None:
            return (
                "Missing onnxruntime; install with: pip install 'embodichain[policy-deploy]'",
            )
        return ()

    def _model_root(self, cache_dir: Path) -> Path:
        return cache_dir / "microduck" / "models"

    def artifact_status(self, spec: PolicySpec, *, cache_dir: Path) -> ArtifactStatus:
        root = self._model_root(cache_dir)
        cfg = spec.provider_config
        actor_file = root / str(cfg["file"])
        missing: list[str] = []
        paths: dict[str, Path] = {}
        if actor_file.is_file():
            paths["actor"] = actor_file
        else:
            missing.append(str(cfg["file"]))
        if cfg.get("needs_fallback"):
            fb_file = root / str(cfg["fallback_file"])
            if fb_file.is_file():
                paths["fallback"] = fb_file
            else:
                missing.append(str(cfg["fallback_file"]))
        return ArtifactStatus(
            ready=not missing,
            cache_dir=root,
            missing=tuple(missing),
            paths=paths,
        )

    def prepare(
        self,
        spec: PolicySpec,
        *,
        cache_dir: Path,
        revision: str | None = None,
        offline: bool = False,
    ) -> PreparedArtifacts:
        del revision
        root = self._model_root(cache_dir)
        cfg = spec.provider_config
        actor = _download_verified(
            str(cfg["url"]),
            root / str(cfg["file"]),
            str(cfg["sha256"]),
            offline=offline,
        )
        paths: dict[str, Path] = {"actor": actor}
        if cfg.get("needs_fallback"):
            fallback = _download_verified(
                str(cfg["fallback_url"]),
                root / str(cfg["fallback_file"]),
                str(cfg["fallback_sha256"]),
                offline=offline,
            )
            paths["fallback"] = fallback
        return PreparedArtifacts(
            cache_dir=root,
            paths=paths,
            metadata={"motion": str(cfg["motion"]), "file": str(cfg["file"])},
        )

    def build_session_capability(
        self,
        composed: ComposedRobotPolicy,
        *,
        artifacts: PreparedArtifacts,
        device: str = "cpu",
        output_dir: Path | None = None,
    ) -> SessionCapabilitySpec:
        del device, output_dir
        spec = composed.policy_spec
        cfg = spec.provider_config
        models = {"actor": str(artifacts.paths["actor"])}
        if "fallback" in artifacts.paths:
            models["fallback"] = str(artifacts.paths["fallback"])
        capability = {
            "schema_version": 1,
            "id": spec.policy_id,
            "robot_id": spec.robot.robot_id,
            "family": spec.family,
            "execution_mode": spec.interface.execution_mode,
            "default_duration_s": spec.interface.default_duration_s,
            "description": spec.description,
            "entrypoint": (
                "embodichain.extensions.models.policy.microduck:MicroDuckSessionAdapter"
            ),
            "roles": dict(spec.interface.roles),
            "timing": {
                "physics_dt": composed.control_timing.physics_dt,
                "sim_steps_per_control": composed.control_timing.sim_steps_per_control,
            },
            "models": models,
            "resources": {},
            "config": {
                "motion": str(cfg["motion"]),
                "seconds": float(cfg["seconds"]),
                "execution_mode": spec.interface.execution_mode,
            },
            "commands": {k: dict(v) for k, v in spec.interface.commands.items()},
        }
        return SessionCapabilitySpec(capability=capability, files=artifacts.paths)

    def create_controller(
        self,
        composed: ComposedRobotPolicy,
        *,
        artifacts: PreparedArtifacts,
        device: str = "cpu",
        config_overrides: Mapping[str, Any] | None = None,
    ) -> RobotPolicyController:
        del device
        from dexsim.kit.motion_policy import AdapterRequest

        from embodichain.extensions.models.policy.microduck import (
            MicroDuckSessionAdapter,
        )

        spec = composed.policy_spec
        cfg = spec.provider_config
        overrides = dict(config_overrides or {})
        actor = Path(overrides.pop("checkpoint", artifacts.paths["actor"]))
        models = {"actor": actor}
        if "fallback" in artifacts.paths:
            models["fallback"] = artifacts.paths["fallback"]
        request = AdapterRequest(
            asset_path=actor,
            models=models,
            resources={},
            config={
                "motion": str(cfg["motion"]),
                "seconds": float(cfg["seconds"]),
                "execution_mode": spec.interface.execution_mode,
                **overrides,
            },
        )
        adapter = MicroDuckSessionAdapter(request)
        return MotionPolicyAdapterController(
            policy_spec=spec,
            control_timing=composed.control_timing,
            adapter=adapter,
        )

    def create_playground_session(
        self,
        composed: ComposedRobotPolicy,
        *,
        artifacts: PreparedArtifacts,
        options: PlaygroundRunOptions,
    ) -> PlaygroundSession:
        overrides: dict[str, Any] = {}
        if options.checkpoint_override is not None:
            overrides["checkpoint"] = options.checkpoint_override
        controller = self.create_controller(
            composed,
            artifacts=artifacts,
            device=options.device or "cpu",
            config_overrides=overrides,
        )
        return SimulationPlaygroundSession(
            composed=composed,
            controller=controller,
            options=options,
        )
