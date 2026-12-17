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

"""Provider for the public ANYmal-C Newton TorchScript velocity policy."""

from __future__ import annotations

import hashlib
import os
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from embodichain.lab.policy.controller import (
    MotionPolicyAdapterController,
    RobotPolicyController,
)
from embodichain.lab.policy.playground import (
    MotionPolicyPlaygroundSession,
    PlaygroundSession,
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
    from embodichain.learning.rl.policy_evaluation.profile import MotionProfile

__all__ = ["AnymalCProvider"]

_UPSTREAM_URL = "https://github.com/newton-physics/newton-assets.git"
_UPSTREAM_REVISION = "261cd1f429619d8ef4f546bd788ab9dea906b5e1"
_MODEL_REL = Path("anybotics_anymal_c/rl_policies/mjw_anymal.pt")
_CONFIG_REL = Path("anybotics_anymal_c/rl_policies/anymal.yaml")
_ROBOT_REL = Path("anybotics_anymal_c/urdf/anymal.urdf")
_MESH_REL = Path("anybotics_anymal_c/meshes/base.dae")
_SHA256: dict[Path, str] = {
    _MODEL_REL: "00765c1c07e497be3825672b05f9cefff9238f2df72fb0bcb5ac9541155b945f",
    _CONFIG_REL: "b5a463ac418c7f40ebe494c7bcf0d8031f021db70a0625dbcc28a718de8ee817",
    _ROBOT_REL: "d6bd20292cdd4873ffdeeb6f8ca3f96c4a0096565d78d8b6204f6edf0d19fb83",
    _MESH_REL: "785bea9b33831f8c741fc0ca070162e73cbf560ea9b03c53abf8978be877fc48",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git(checkout: Path, *args: str, capture: bool = False) -> str:
    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    res = subprocess.run(
        ["git", "-C", str(checkout), *args],
        check=True,
        text=True,
        capture_output=capture,
        env=env,
        timeout=600,
    )
    return res.stdout.strip() if capture else ""


def _prepare_upstream_checkout(checkout: Path, url: str, revision: str) -> None:
    includes = (
        f"/{_MODEL_REL}",
        f"/{_CONFIG_REL}",
        "/anybotics_anymal_c/rl_policies/LICENSE",
        "/anybotics_anymal_c/LICENSE",
        "/anybotics_anymal_c/urdf/**",
        "/anybotics_anymal_c/meshes/**",
    )
    if checkout.exists():
        if not (checkout / ".git").is_dir():
            raise RuntimeError(
                f"Resource path exists but is not a Git checkout: {checkout}"
            )
        if _git(checkout, "rev-parse", "HEAD", capture=True) == revision:
            if (
                _git(
                    checkout,
                    "status",
                    "--porcelain",
                    "--untracked-files=no",
                    capture=True,
                )
                == ""
            ):
                return
    else:
        checkout.parent.mkdir(parents=True, exist_ok=True)
        checkout.mkdir()
        _git(checkout, "init", "--quiet")
        _git(checkout, "remote", "add", "origin", url)
    _git(checkout, "sparse-checkout", "init", "--no-cone")
    _git(checkout, "sparse-checkout", "set", *includes)
    _git(
        checkout,
        "fetch",
        "--quiet",
        "--filter=blob:none",
        "--depth",
        "1",
        "origin",
        revision,
    )
    _git(
        checkout,
        "-c",
        "advice.detachedHead=false",
        "checkout",
        "--quiet",
        "--force",
        "--detach",
        "FETCH_HEAD",
    )


def _build_policy_spec_dict(
    *,
    profile_id: str,
    checkpoint: Path,
    robot_asset: Path,
    device: str,
    renderer: str,
    physics_backend: str,
) -> dict[str, Any]:
    from embodichain.extensions.models.policy.anymal_c import (
        DEFAULT_POSITION,
        JOINT_NAMES,
    )

    return {
        "schema_version": 1,
        "kind": "policy",
        "id": profile_id,
        "metadata": {
            "title": "Newton ANYmal-C velocity policy",
            "description": "Public 48-D command locomotion TorchScript policy.",
            "status": "verified",
            "tags": ["external", "quadruped", "velocity", "torchscript"],
        },
        "robot": {
            "asset": {"path": str(robot_asset)},
            "use_urdf_material": True,
            "initial": {
                "root_height": 0.76,
                "joint_positions": {
                    "default": 0.0,
                    "overrides": dict(
                        zip(JOINT_NAMES, DEFAULT_POSITION.tolist(), strict=True)
                    ),
                },
            },
            "control": {
                "defaults": {
                    "stiffness": 300.0,
                    "damping": 10.0,
                    "effort_limit": 80.0,
                    "armature": 0.06,
                }
            },
        },
        "policy": {
            "models": {"actor": {"path": str(checkpoint)}},
            "adapter": {
                "type": "python",
                "entrypoint": (
                    "embodichain.extensions.models.policy.anymal_c:AnymalCVelocityAdapter"
                ),
                "config": {
                    "device": device,
                    "joint_names": list(JOINT_NAMES),
                },
            },
        },
        "evaluation": {
            "initial_command": [0.0, 0.0, 0.0],
            "termination": {"behavior": "pause"},
        },
        "runtime": {
            "physics_dt": 0.005,
            "sim_steps_per_control": 4,
            "physics_backend": physics_backend,
            "simulation_device": "cpu",
            "inference_provider": "cuda" if device.startswith("cuda") else "cpu",
            "renderer": renderer,
        },
    }


class AnymalCProvider:
    """Serve the ANYmal-C TorchScript velocity policy across App, Playground, and DexPilot."""

    def check_dependencies(self, spec: PolicySpec) -> tuple[str, ...]:
        del spec
        return ()

    def _checkout_dir(self, spec: PolicySpec, cache_dir: Path) -> Path:
        subdir = spec.artifacts.cache_subdir or spec.policy_id
        return cache_dir / subdir / "upstream"

    def artifact_status(self, spec: PolicySpec, *, cache_dir: Path) -> ArtifactStatus:
        checkout = self._checkout_dir(spec, cache_dir)
        missing = tuple(str(rel) for rel in _SHA256 if not (checkout / rel).is_file())
        paths = (
            {
                "checkpoint": checkout / _MODEL_REL,
                "robot_asset": checkout / _ROBOT_REL,
                "resource_root": checkout,
            }
            if not missing
            else {}
        )
        return ArtifactStatus(
            ready=not missing,
            cache_dir=checkout.parent,
            missing=missing,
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
        checkout = self._checkout_dir(spec, cache_dir)
        url = str(spec.provider_config.get("upstream_url", _UPSTREAM_URL))
        rev = revision or str(
            spec.provider_config.get("upstream_revision", _UPSTREAM_REVISION)
        )
        if not offline:
            _prepare_upstream_checkout(checkout, url, rev)
        for rel, expected in _SHA256.items():
            path = checkout / rel
            if not path.is_file():
                raise FileNotFoundError(
                    f"Missing ANYmal-C asset {path}. Run 'embodichain playground prepare {spec.policy_id}'."
                )
            actual = _sha256(path)
            if actual != expected:
                raise RuntimeError(
                    f"SHA-256 mismatch for {path}: expected {expected}, got {actual}."
                )
        return PreparedArtifacts(
            cache_dir=checkout.parent,
            paths={
                "checkpoint": checkout / _MODEL_REL,
                "robot_asset": checkout / _ROBOT_REL,
                "resource_root": checkout,
            },
            metadata={"upstream_url": url, "revision": rev},
        )

    def build_session_capability(
        self,
        composed: ComposedRobotPolicy,
        *,
        artifacts: PreparedArtifacts,
        device: str = "cpu",
        output_dir: Path | None = None,
    ) -> SessionCapabilitySpec:
        del output_dir
        spec = composed.policy_spec
        policy_spec = _build_policy_spec_dict(
            profile_id=str(
                spec.provider_config.get("profile_id", "newton-anymal-c-velocity")
            ),
            checkpoint=artifacts.paths["checkpoint"],
            robot_asset=artifacts.paths["robot_asset"],
            device=device,
            renderer="hybrid",
            physics_backend=composed.physics_backend,
        )
        capability = {
            "schema_version": 1,
            "id": spec.policy_id,
            "robot_id": spec.robot.robot_id,
            "family": spec.family,
            "execution_mode": spec.interface.execution_mode,
            "default_duration_s": spec.interface.default_duration_s,
            "description": spec.description,
            "roles": dict(spec.interface.roles),
            "apply_drive_control": spec.runtime.apply_drive_control,
            "commands": {k: dict(v) for k, v in spec.interface.commands.items()},
        }
        return SessionCapabilitySpec(
            capability=capability,
            policy_spec=policy_spec,
            files=artifacts.paths,
        )

    def create_controller(
        self,
        composed: ComposedRobotPolicy,
        *,
        artifacts: PreparedArtifacts,
        device: str = "cpu",
        config_overrides: Mapping[str, Any] | None = None,
    ) -> RobotPolicyController:
        from dexsim.kit.motion_policy import AdapterRequest

        from embodichain.extensions.models.policy.anymal_c import (
            JOINT_NAMES,
            AnymalCVelocityAdapter,
        )

        overrides = dict(config_overrides or {})
        checkpoint = Path(overrides.pop("checkpoint", artifacts.paths["checkpoint"]))
        request = AdapterRequest(
            asset_path=artifacts.paths.get("robot_asset", checkpoint),
            models={"actor": checkpoint},
            resources={},
            config={
                "device": str(device),
                "joint_names": list(JOINT_NAMES),
                **overrides,
            },
        )
        adapter = AnymalCVelocityAdapter(request)
        return MotionPolicyAdapterController(
            policy_spec=composed.policy_spec,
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
        def build_profile() -> MotionProfile:
            from embodichain.learning.rl.policy_evaluation.profile import MotionProfile

            profile_id = str(
                composed.policy_spec.provider_config.get(
                    "profile_id", "newton-anymal-c-velocity"
                )
            )
            checkpoint = options.checkpoint_override or artifacts.paths["checkpoint"]
            spec_dict = _build_policy_spec_dict(
                profile_id=profile_id,
                checkpoint=checkpoint,
                robot_asset=artifacts.paths["robot_asset"],
                device=options.device or "cpu",
                renderer=options.renderer or "hybrid",
                physics_backend=composed.physics_backend,
            )
            return MotionProfile(
                profile_id=profile_id,
                policy_spec=spec_dict,
                provenance=dict(composed.policy_spec.artifacts.provenance),
            )

        return MotionPolicyPlaygroundSession(
            composed=composed,
            profile_factory=build_profile,
            options=options,
        )
