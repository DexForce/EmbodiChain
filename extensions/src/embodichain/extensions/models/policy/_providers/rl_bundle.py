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
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Any

from embodichain.data.assets.policy_assets import (
    download_pretrained_policy,
    get_pretrained_policy_cache_path,
)
from embodichain.lab.policy.composition import compose_robot_policy
from embodichain.lab.policy.controller import (
    MotionPolicyAdapterController,
    RobotPolicyController,
)
from embodichain.lab.policy.playground import (
    NativeGymPlaygroundSession,
    PlaygroundSession,
    SimulationPlaygroundSession,
    _resolve_relative_bundle_paths,
    _upgrade_legacy_newton_physics_config,
)
from embodichain.lab.policy.provider import (
    ArtifactStatus,
    PlaygroundRunOptions,
    PreparedArtifacts,
    SessionCapabilitySpec,
)
from embodichain.learning.rl.policy_evaluation.manifest import RunManifest
from embodichain.policy_registry import (
    PolicyInterfaceSpec,
    PolicyRuntimeSpec,
    PolicySpec,
    RobotBindingSpec,
)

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
    *,
    physics_backend: str = "newton",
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
            if physics_backend == "newton":
                upgraded = _upgrade_legacy_newton_physics_config(physics_cfg)
                if upgraded is not None:
                    return upgraded
            return dict(physics_cfg)
    return None


def _extract_saved_robot_overrides(robot_block: Mapping[str, Any]) -> dict[str, Any]:
    """Preserve saved Gym robot settings (init_pos, init_qpos, drives, etc.)."""
    return {
        str(k): deepcopy(v)
        for k, v in robot_block.items()
        if k not in ("class_type", "variant")
    }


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

    def compose_local_run(
        self,
        run_dir: Path,
        *,
        robot: str | None,
        variant: str | None,
        robot_overrides: Mapping[str, Any] | None,
        policy_overrides: Mapping[str, Any] | None,
        options: PlaygroundRunOptions,
    ) -> ComposedRobotPolicy | None:
        """Compose a local flat-velocity RL run for single-env headless command rollouts."""
        if not (
            options.headless
            and options.episodes is None
            and options.num_envs in (None, 1)
            and any(
                value is not None
                for value in (options.command, options.control_steps, options.duration)
            )
        ):
            return None

        from embodichain.extensions.models.policy.flat_velocity_rl import (
            ENV_ID_TO_TASK_KEY,
        )
        from embodichain.utils.utility import load_config

        manifest = RunManifest.load(run_dir)
        gym_path = manifest.configs.get("gym")
        train_path = manifest.configs.get("train")
        if gym_path is None or train_path is None or not gym_path.is_file():
            return None
        gym_cfg = load_config(gym_path)
        if not isinstance(gym_cfg, Mapping):
            return None
        env_id = gym_cfg.get("id")
        if not isinstance(env_id, str) or env_id not in ENV_ID_TO_TASK_KEY:
            return None

        saved_physics = str(gym_cfg.get("physics", "default"))
        if (
            options.physics_backend is not None
            and options.physics_backend != saved_physics
        ):
            raise ValueError(
                f"Local run {run_dir} declares physics backend {saved_physics!r}; "
                f"--physics may confirm the file-owned backend but cannot switch it "
                f"to {options.physics_backend!r}."
            )

        physics_block = gym_cfg.get("physics_config")
        physics_dt = (
            float(physics_block.get("physics_dt", 0.005))
            if isinstance(physics_block, Mapping)
            else 0.005
        )
        env_block = gym_cfg.get("env")
        sim_steps_per_control = (
            int(env_block.get("sim_steps_per_control", 4))
            if isinstance(env_block, Mapping)
            else 4
        )
        robot_block = gym_cfg.get("robot")
        inferred_robot = (
            str(robot_block["class_type"])
            if isinstance(robot_block, Mapping) and robot_block.get("class_type")
            else None
        )
        saved_variant = (
            str(robot_block["variant"])
            if isinstance(robot_block, Mapping) and robot_block.get("variant")
            else None
        )
        saved_robot_overrides = (
            _resolve_relative_bundle_paths(
                _extract_saved_robot_overrides(robot_block), gym_path.parent
            )
            if isinstance(robot_block, Mapping)
            else {}
        )
        effective_robot = robot or inferred_robot
        if not effective_robot:
            return None

        merged_robot_overrides = {
            **saved_robot_overrides,
            **deepcopy(dict(robot_overrides or {})),
        }

        provider_config: dict[str, Any] = {
            "run_dir": str(run_dir),
            "task_key": ENV_ID_TO_TASK_KEY[env_id],
            "env_id": env_id,
        }
        if isinstance(physics_block, Mapping):
            upgraded = (
                _upgrade_legacy_newton_physics_config(physics_block)
                if saved_physics == "newton"
                else None
            )
            provider_config["physics_config"] = (
                upgraded if upgraded is not None else deepcopy(dict(physics_block))
            )

        spec = PolicySpec(
            policy_id=run_dir.name,
            title=f"Local RL Run ({run_dir.name})",
            description=f"Local flat-velocity RL run for {env_id}.",
            family="rl_bundle",
            provider_path=f"{type(self).__module__}:{type(self).__qualname__}",
            robot=RobotBindingSpec(robot_id=effective_robot),
            runtime=PolicyRuntimeSpec(
                physics_backends=(saved_physics,),
                default_physics_backend=saved_physics,
                physics_dt=physics_dt,
                sim_steps_per_control=sim_steps_per_control,
                supports_viewer=True,
                supports_web=True,
                supports_headless=True,
                supports_session_attach=True,
                scene_mode="task_env",
                default_task_id=env_id,
            ),
            interface=PolicyInterfaceSpec(
                kind="velocity_command",
                execution_mode="continuous",
                command_fields=("vx_mps", "vy_mps", "yaw_rate_radps"),
                default_duration_s=10.0,
            ),
            source="local",
            status="experimental",
            provider_config=provider_config,
        )
        return compose_robot_policy(
            effective_robot,
            spec,
            variant=variant if variant is not None else saved_variant,
            physics_backend=saved_physics,
            robot_overrides=merged_robot_overrides or None,
            policy_overrides=policy_overrides,
            cache_dir=options.cache_dir,
        )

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
        adapter_cfg.update(deepcopy(dict(composed.policy_overrides)))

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
        if composed.policy_spec.interface.kind == "reference_clip":
            raise ValueError(
                "Reference clips require a headless Playground evaluation."
            )
        from dexsim.kit.motion_policy import AdapterRequest

        from embodichain.extensions.models.policy.flat_velocity_rl import (
            FlatVelocityRLSessionAdapter,
        )

        spec = composed.policy_spec
        overrides: dict[str, Any] = {
            **deepcopy(dict(composed.policy_overrides)),
            **deepcopy(dict(config_overrides or {})),
        }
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
        explicit_physics = composed.policy_overrides.get("physics_config")
        reference_clip = composed.policy_spec.interface.kind == "reference_clip"
        if reference_clip and not options.headless:
            raise ValueError("Motion tracking requires --headless.")
        if (
            not reference_clip
            and options.headless
            and options.episodes is None
            and options.num_envs in (None, 1)
            and any(
                value is not None
                for value in (options.command, options.control_steps, options.duration)
            )
        ):
            overrides = deepcopy(dict(composed.policy_overrides))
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
                physics_config=(
                    explicit_physics
                    if explicit_physics is not None
                    else _load_bundle_physics_config(
                        artifacts, physics_backend=composed.physics_backend
                    )
                ),
            )
        checkpoint = options.checkpoint_override
        if checkpoint is None and "checkpoint" in composed.policy_overrides:
            checkpoint = Path(str(composed.policy_overrides["checkpoint"]))
        native_physics = (
            explicit_physics
            if isinstance(explicit_physics, Mapping)
            else composed.policy_spec.provider_config.get("physics_config")
        )
        spec = composed.policy_spec
        source = None
        if checkpoint is None:
            source = {k: v for k, v in artifacts.metadata.items() if isinstance(v, str)}
            if reference_clip and self._local_run_override(spec) is None:
                # A cached bundle may only carry its resolved paths.
                source["model_id"] = (
                    spec.artifacts.pretrained_model_id
                    or spec.provider_config["pretrained_model_id"]
                )
        return NativeGymPlaygroundSession(
            policy_id=spec.policy_id,
            reference_clip=reference_clip,
            robot_id=composed.robot_id,
            variant=composed.variant,
            physics_backend=composed.physics_backend,
            run_dir=artifacts.paths["run_dir"],
            options=options,
            checkpoint=checkpoint,
            pretrained_source=source,
            robot_overrides=composed.robot_overrides,
            has_custom_robot_cfg=composed.has_custom_robot_cfg,
            physics_config=(
                native_physics if isinstance(native_physics, Mapping) else None
            ),
        )
