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

"""Provider for official pretrained and local EmbodiChain RL bundles."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from embodichain.data.assets.policy_assets import (
    download_pretrained_policy,
    get_pretrained_policy_cache_path,
)
from embodichain.lab.policy.controller import (
    MotionPolicyAdapterController,
    RobotPolicyController,
)
from embodichain.lab.policy.playground import (
    NativeGymPlaygroundSession,
    PlaygroundSession,
    SimulationPlaygroundSession,
)
from embodichain.lab.policy.provider import (
    ArtifactStatus,
    PlaygroundRunOptions,
    PreparedArtifacts,
    SessionCapabilitySpec,
)
from embodichain.learning.rl.policy_evaluation.manifest import RunManifest
from embodichain.policy_registry import PolicySpec

if TYPE_CHECKING:
    from embodichain.lab.policy.composition import ComposedRobotPolicy

__all__ = ["RLBundleProvider"]


def _resolve_bundle_files(run_dir: Path) -> dict[str, Path]:
    manifest = RunManifest.load(run_dir)
    _, checkpoint = manifest.select_checkpoint()
    paths: dict[str, Path] = {
        "run_dir": manifest.root,
        "checkpoint": checkpoint,
    }
    if "train" in manifest.configs:
        paths["train_config"] = manifest.configs["train"]
    if "gym" in manifest.configs:
        paths["env_config"] = manifest.configs["gym"]
    return paths


def _load_bundle_physics_config(
    artifacts: PreparedArtifacts,
) -> Mapping[str, Any] | None:
    """Extract ``physics_config`` from a bundle's packaged Gym env config if present."""
    env_cfg_path = artifacts.paths.get("env_config")
    if env_cfg_path is None or not env_cfg_path.is_file():
        return None
    from embodichain.utils.utility import load_config

    loaded = load_config(env_cfg_path)
    if isinstance(loaded, Mapping):
        physics_cfg = loaded.get("physics_config")
        if isinstance(physics_cfg, Mapping):
            return dict(physics_cfg)
    return None


class RLBundleProvider:
    """Serve official ``DexForceAI/embodichain_model`` and local RL run bundles."""

    def check_dependencies(self, spec: PolicySpec) -> tuple[str, ...]:
        del spec
        return ()

    def _local_run_override(self, spec: PolicySpec) -> Path | None:
        raw = spec.provider_config.get("run_dir")
        if isinstance(raw, str) and raw:
            return Path(raw).expanduser().resolve()
        return None

    def artifact_status(self, spec: PolicySpec, *, cache_dir: Path) -> ArtifactStatus:
        local_run = self._local_run_override(spec)
        if local_run is not None:
            if (local_run / "run-manifest.json").is_file():
                return ArtifactStatus(
                    ready=True,
                    cache_dir=local_run,
                    paths=_resolve_bundle_files(local_run),
                )
            return ArtifactStatus(
                ready=False,
                cache_dir=local_run,
                missing=("run-manifest.json",),
            )
        model_id = spec.artifacts.pretrained_model_id or spec.provider_config.get(
            "pretrained_model_id"
        )
        if not isinstance(model_id, str) or not model_id:
            return ArtifactStatus(
                ready=False,
                cache_dir=cache_dir,
                missing=("pretrained_model_id or run_dir",),
            )
        cached = get_pretrained_policy_cache_path(model_id, cache_dir=cache_dir)
        if cached is not None:
            return ArtifactStatus(
                ready=True,
                cache_dir=cached,
                paths=_resolve_bundle_files(cached),
            )
        return ArtifactStatus(
            ready=False,
            cache_dir=cache_dir,
            missing=(f"policies/{model_id}",),
        )

    def prepare(
        self,
        spec: PolicySpec,
        *,
        cache_dir: Path,
        revision: str | None = None,
        offline: bool = False,
    ) -> PreparedArtifacts:
        local_run = self._local_run_override(spec)
        if local_run is not None:
            paths = _resolve_bundle_files(local_run)
            return PreparedArtifacts(
                cache_dir=local_run,
                paths=paths,
                metadata={"source": "local_run"},
            )
        model_id = spec.artifacts.pretrained_model_id or spec.provider_config.get(
            "pretrained_model_id"
        )
        if not isinstance(model_id, str) or not model_id:
            raise ValueError(
                f"RL bundle policy {spec.policy_id!r} must declare pretrained_model_id or run_dir."
            )
        if offline:
            cached = get_pretrained_policy_cache_path(
                model_id, revision=revision, cache_dir=cache_dir
            )
            if cached is None:
                raise FileNotFoundError(
                    f"Pretrained policy {model_id!r} is not cached in {cache_dir} "
                    "and --offline was requested."
                )
            return PreparedArtifacts(
                cache_dir=cached,
                paths=_resolve_bundle_files(cached),
                metadata={"model_id": model_id, "offline": True},
            )
        run_dir, source = download_pretrained_policy(
            model_id, revision=revision, cache_dir=cache_dir
        )
        return PreparedArtifacts(
            cache_dir=run_dir,
            paths=_resolve_bundle_files(run_dir),
            metadata=dict(source),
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
        checkpoint = artifacts.paths["checkpoint"]
        train_config = artifacts.paths["train_config"]
        env_config = artifacts.paths.get("env_config")
        resources: dict[str, str] = {"train_config": str(train_config)}
        if env_config is not None:
            resources["env_config"] = str(env_config)
        adapter_cfg: dict[str, Any] = {"device": device}
        if "task_key" in spec.provider_config:
            adapter_cfg["task_key"] = spec.provider_config["task_key"]
        if "env_id" in spec.provider_config:
            adapter_cfg["env_id"] = spec.provider_config["env_id"]
        if spec.interface.default_command is not None:
            adapter_cfg["default_command"] = list(spec.interface.default_command)

        capability: dict[str, Any] = {
            "schema_version": 1,
            "id": spec.policy_id,
            "robot_id": spec.robot.robot_id,
            "family": spec.family,
            "execution_mode": spec.interface.execution_mode,
            "default_duration_s": spec.interface.default_duration_s,
            "description": spec.description,
            "entrypoint": (
                "embodichain.extensions.models.policy.flat_velocity_rl:"
                "FlatVelocityRLSessionAdapter"
            ),
            "roles": dict(spec.interface.roles),
            "timing": {
                "physics_dt": composed.control_timing.physics_dt,
                "sim_steps_per_control": composed.control_timing.sim_steps_per_control,
            },
            "models": {"checkpoint": str(checkpoint)},
            "resources": resources,
            "config": adapter_cfg,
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
        from dexsim.kit.motion_policy import AdapterRequest

        from embodichain.extensions.models.policy.flat_velocity_rl import (
            FlatVelocityRLSessionAdapter,
        )

        spec = composed.policy_spec
        overrides = dict(config_overrides or {})
        checkpoint = overrides.pop("checkpoint", artifacts.paths["checkpoint"])
        resources = {"train_config": Path(artifacts.paths["train_config"])}
        if "env_config" in artifacts.paths:
            resources["env_config"] = Path(artifacts.paths["env_config"])
        adapter_cfg: dict[str, Any] = {
            "device": str(device),
            **{
                k: spec.provider_config[k]
                for k in ("task_key", "env_id")
                if k in spec.provider_config
            },
            **overrides,
        }
        if spec.interface.default_command is not None:
            adapter_cfg.setdefault(
                "default_command", list(spec.interface.default_command)
            )
        request = AdapterRequest(
            asset_path=Path(checkpoint),
            models={"checkpoint": Path(checkpoint)},
            resources=resources,
            config=adapter_cfg,
        )
        adapter = FlatVelocityRLSessionAdapter(request)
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
        if (
            options.headless
            and options.episodes is None
            and options.num_envs in (None, 1)
            and any(
                value is not None
                for value in (options.command, options.control_steps, options.duration)
            )
        ):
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
                physics_config=_load_bundle_physics_config(artifacts),
            )
        return NativeGymPlaygroundSession(
            policy_id=composed.policy_spec.policy_id,
            robot_id=composed.robot_id,
            variant=composed.variant,
            physics_backend=composed.physics_backend,
            run_dir=artifacts.paths["run_dir"],
            options=options,
            checkpoint=options.checkpoint_override,
            pretrained_source={
                k: str(v) for k, v in artifacts.metadata.items() if isinstance(v, str)
            }
            or None,
        )
