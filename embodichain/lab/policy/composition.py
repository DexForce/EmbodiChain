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

"""Robot-Policy composition pattern for applications, Playground, and DexPilot."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from embodichain.lab.gym.utils.control_timing import (
    ControlTiming,
    resolve_control_timing,
)
from embodichain.policy_registry import (
    CompatibilityResult,
    PolicySpec,
    check_robot_policy_compatibility,
    find_policies_for_robot,
    get_policy_spec,
)
from embodichain.robot_registry import _robot_specs, resolve_robot_cfg

from .provider import (
    ArtifactStatus,
    PlaygroundArtifactProvider,
    PlaygroundRunOptions,
    PolicyProvider,
    PreparedArtifacts,
    SessionCapabilitySpec,
    default_policy_cache_dir,
    resolve_policy_provider,
)

if TYPE_CHECKING:
    from embodichain.lab.sim.cfg import RobotCfg
    from embodichain.lab.sim.objects.robot import Robot
    from embodichain.lab.sim.sim_manager import SimulationManager, SimulationManagerCfg

    from .controller import RobotPolicyController
    from .playground import PlaygroundSession

__all__ = [
    "ComposedRobotPolicy",
    "attach_policy_to_robot",
    "compose_robot_policy",
]


def _infer_robot_id_from_cfg(robot_cfg: RobotCfg) -> str:
    """Identify the registered robot catalog ID matching an assembled RobotCfg."""
    cfg_cls = type(robot_cfg)
    target_path = f"{cfg_cls.__module__}:{cfg_cls.__qualname__}"
    specs = _robot_specs()
    for robot_id, spec in specs.items():
        if spec.get("variant_of"):
            continue
        if spec.get("class_path") == target_path:
            return robot_id
    # Match by class name fallback if a module re-exports the RobotCfg subclass.
    for robot_id, spec in specs.items():
        if spec.get("variant_of"):
            continue
        _, _, class_name = str(spec.get("class_path", "")).partition(":")
        if class_name == cfg_cls.__name__:
            return robot_id
    raise ValueError(
        f"Could not infer a registered robot_id from {target_path!r}. "
        "Pass robot_id explicitly or register the robot in embodichain.robots."
    )


def _select_policy_for_robot(
    robot_id: str,
    *,
    variant: str | None,
    physics_backend: str | None,
    scenario: str | None,
) -> PolicySpec:
    candidates = find_policies_for_robot(
        robot_id,
        variant=variant,
        physics_backend=physics_backend,
    )
    if not candidates:
        raise ValueError(
            f"No registered policies found for robot {robot_id!r}"
            + (f" (variant={variant!r})" if variant else "")
            + (f" (physics={physics_backend!r})" if physics_backend else "")
            + ". Use 'embodichain playground list' to inspect available policies."
        )
    if scenario is not None:
        matches = [spec for spec in candidates if scenario in spec.interface.scenarios]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise ValueError(
                f"Several policies support scenario {scenario!r}. Specify a policy ID."
            )
        # Providers can also support dynamic scenario names.
    if len(candidates) == 1:
        return candidates[0]
    defaults = [spec for spec in candidates if spec.default_for_robot]
    if len(defaults) == 1:
        return defaults[0]
    candidate_ids = [spec.policy_id for spec in candidates]
    raise ValueError(
        f"Multiple policies match robot {robot_id!r}: {candidate_ids}. "
        "Specify a policy ID explicitly."
    )


@dataclass(frozen=True)
class ComposedRobotPolicy:
    """Validated, ready-to-use composition of one Robot configuration and one Policy."""

    robot_id: str
    variant: str | None
    robot_cfg: RobotCfg
    policy_spec: PolicySpec
    physics_backend: str
    control_timing: ControlTiming
    compatibility: CompatibilityResult
    robot_overrides: Mapping[str, Any] = field(default_factory=dict)
    policy_overrides: Mapping[str, Any] = field(default_factory=dict)
    has_custom_robot_cfg: bool = False
    cache_dir: Path = field(default_factory=default_policy_cache_dir)

    @property
    def provider(self) -> PolicyProvider:
        """Lazily resolve the provider backing :attr:`policy_spec`."""
        return resolve_policy_provider(self.policy_spec)

    def check_dependencies(self) -> tuple[str, ...]:
        """Return any missing optional dependency hints before launching."""
        return self.provider.check_dependencies(self.policy_spec)

    def artifact_status(self, *, cache_dir: str | Path | None = None) -> ArtifactStatus:
        """Check local artifact cache readiness without network I/O."""
        root = default_policy_cache_dir(
            cache_dir if cache_dir is not None else self.cache_dir
        )
        return self.provider.artifact_status(self.policy_spec, cache_dir=root)

    def _require_runtime_dependencies(self) -> None:
        missing_deps = self.check_dependencies()
        if missing_deps:
            raise ImportError(
                f"Policy {self.policy_spec.policy_id!r} has missing dependencies: "
                + "; ".join(missing_deps)
            )

    def prepare(
        self,
        *,
        cache_dir: str | Path | None = None,
        revision: str | None = None,
        offline: bool = False,
    ) -> PreparedArtifacts:
        """Download or verify local artifacts required by this policy."""
        root = default_policy_cache_dir(
            cache_dir if cache_dir is not None else self.cache_dir
        )
        return self.provider.prepare(
            self.policy_spec,
            cache_dir=root,
            revision=revision,
            offline=offline,
        )

    def build_sim_cfg(
        self,
        *,
        headless: bool = True,
        renderer: str = "hybrid",
        sim_device: str = "cpu",
        gpu_id: int = 0,
        enable_ground_plane: bool = True,
        visualization: Any | None = None,
        physics_config: Mapping[str, Any] | Any | None = None,
    ) -> SimulationManagerCfg:
        """Build a :class:`SimulationManagerCfg` aligned with this policy's physics."""
        from embodichain.lab.gym.utils.gym_utils import _physics_cfg_from_dict
        from embodichain.lab.sim import SimulationManagerCfg
        from embodichain.lab.sim.cfg import (
            DefaultPhysicsCfg,
            NewtonPhysicsCfg,
            PhysicsBackendCfg,
            RenderCfg,
        )

        resolved_physics = physics_config
        if resolved_physics is None:
            resolved_physics = self.policy_overrides.get("physics_config")
        if resolved_physics is None:
            resolved_physics = self.policy_spec.provider_config.get("physics_config")

        if isinstance(resolved_physics, PhysicsBackendCfg):
            physics_cfg: PhysicsBackendCfg = deepcopy(resolved_physics)
            physics_cfg.physics_dt = self.control_timing.physics_dt
        elif isinstance(resolved_physics, Mapping):
            raw_physics = deepcopy(dict(resolved_physics))
            raw_physics["physics_dt"] = self.control_timing.physics_dt
            physics_cfg = _physics_cfg_from_dict(self.physics_backend, raw_physics)
        else:
            physics_cfg = (
                NewtonPhysicsCfg(physics_dt=self.control_timing.physics_dt)
                if self.physics_backend == "newton"
                else DefaultPhysicsCfg(physics_dt=self.control_timing.physics_dt)
            )
        kwargs: dict[str, Any] = {
            "headless": headless,
            "sim_device": sim_device,
            "gpu_id": gpu_id,
            "physics_dt": self.control_timing.physics_dt,
            "physics_config": physics_cfg,
            "render_cfg": RenderCfg(renderer=renderer),
            "enable_ground_plane": enable_ground_plane,
        }
        if visualization is not None:
            kwargs["visualization"] = visualization
        return SimulationManagerCfg(**kwargs)

    def build_session_capability(
        self,
        *,
        device: str = "cpu",
        cache_dir: str | Path | None = None,
        output_dir: str | Path | None = None,
        auto_prepare: bool = True,
        offline: bool = False,
        revision: str | None = None,
    ) -> SessionCapabilitySpec:
        """Produce a DexSim Session Capability spec for ControlHub / DexPilot."""
        if not self.policy_spec.runtime.supports_session_attach:
            raise ValueError(
                f"Policy {self.policy_spec.policy_id!r} does not support "
                "DexSim Session ControlHub attachment."
            )
        artifacts = self._ensure_artifacts(
            cache_dir=cache_dir,
            auto_prepare=auto_prepare,
            offline=offline,
            revision=revision,
        )
        return self.provider.build_session_capability(
            self,
            artifacts=artifacts,
            device=device,
            output_dir=None if output_dir is None else Path(output_dir).expanduser(),
        )

    def attach(
        self,
        robot: Robot,
        *,
        sim: SimulationManager | None = None,
        env: Any | None = None,
        device: str = "cpu",
        cache_dir: str | Path | None = None,
        auto_prepare: bool = True,
        offline: bool = False,
        revision: str | None = None,
        checkpoint: str | Path | None = None,
        command: Any | None = None,
        config_overrides: Mapping[str, Any] | None = None,
    ) -> RobotPolicyController:
        """Prepare artifacts, instantiate controller, bind to ``robot``, and reset."""
        self._require_runtime_dependencies()
        artifacts = self._ensure_artifacts(
            cache_dir=cache_dir,
            auto_prepare=auto_prepare,
            offline=offline,
            revision=revision,
            checkpoint=checkpoint,
        )
        merged_overrides = {
            **dict(self.policy_overrides),
            **dict(config_overrides or {}),
        }
        if checkpoint is not None:
            merged_overrides["checkpoint"] = Path(checkpoint).expanduser().resolve()
        controller = self.provider.create_controller(
            self,
            artifacts=artifacts,
            device=device,
            config_overrides=merged_overrides,
        )
        controller.bind(robot, sim=sim, env=env)
        effective_command = (
            command
            if command is not None
            else self.policy_spec.interface.default_command
        )
        controller.reset(command=effective_command)
        return controller

    def prepare_playground(self, options: PlaygroundRunOptions) -> PreparedArtifacts:
        """Resolve the files for a specific Playground run without opening a World."""
        provider = self.provider
        if isinstance(provider, PlaygroundArtifactProvider):
            return provider.prepare_playground(
                self.policy_spec,
                cache_dir=default_policy_cache_dir(options.cache_dir or self.cache_dir),
                options=options,
            )
        return self._ensure_artifacts(
            cache_dir=options.cache_dir,
            auto_prepare=options.auto_prepare,
            offline=options.offline,
            revision=options.revision,
            checkpoint=options.checkpoint_override,
        )

    def create_playground(
        self,
        options: PlaygroundRunOptions | None = None,
        **kwargs: Any,
    ) -> PlaygroundSession:
        """Create a turnkey :class:`PlaygroundSession` for this composed robot+policy."""
        if options is not None and kwargs:
            raise ValueError("Pass either options or keyword overrides, not both.")
        spec = self.policy_spec
        if not (
            spec.runtime.supports_viewer
            or spec.runtime.supports_web
            or spec.runtime.supports_headless
        ):
            hint = spec.provider_config.get("standalone_playground_hint")
            raise ValueError(
                str(hint)
                if hint
                else (
                    f"Policy {spec.policy_id!r} does not support standalone "
                    f"Playground launch (scene_mode={spec.runtime.scene_mode!r})."
                )
            )
        resolved_options = (
            options if options is not None else PlaygroundRunOptions(**kwargs)
        )
        # Controller configurations can also supply these launch selections.
        # Give explicit run options precedence and keep scene parameters separate.
        composed = self
        if isinstance(self.provider, PlaygroundArtifactProvider) and (
            "scenario" in self.policy_overrides or "checkpoint" in self.policy_overrides
        ):
            overrides = dict(self.policy_overrides)
            scenario = overrides.pop("scenario", None)
            checkpoint = overrides.pop("checkpoint", None)
            resolved_options = replace(
                resolved_options,
                scenario=resolved_options.scenario or scenario,
                checkpoint_override=resolved_options.checkpoint_override or checkpoint,
            )
            composed = replace(self, policy_overrides=overrides)
        mode = (
            "web"
            if resolved_options.web
            else ("viewer" if resolved_options.viewer else "headless")
        )
        if not getattr(spec.runtime, f"supports_{mode}"):
            raise ValueError(f"Policy {spec.policy_id!r} does not support --{mode}.")
        if (
            resolved_options.scenario is not None
            and spec.interface.scenarios
            and resolved_options.scenario not in spec.interface.scenarios
        ):
            raise ValueError(
                f"Choose --scenario from {spec.interface.scenarios} for {spec.policy_id}."
            )
        if (
            spec.provider_config.get("requires_checkpoint")
            and not resolved_options.checkpoint_override
        ):
            raise ValueError(
                f"{spec.policy_id} requires --checkpoint pointing to its local ONNX file."
            )
        self._require_runtime_dependencies()
        artifacts = composed.prepare_playground(resolved_options)
        return composed.provider.create_playground_session(
            composed,
            artifacts=artifacts,
            options=resolved_options,
        )

    def _ensure_artifacts(
        self,
        *,
        cache_dir: str | Path | None = None,
        auto_prepare: bool = True,
        offline: bool = False,
        revision: str | None = None,
        checkpoint: str | Path | None = None,
    ) -> PreparedArtifacts:
        root = default_policy_cache_dir(
            cache_dir if cache_dir is not None else self.cache_dir
        )
        if checkpoint is not None:
            ckpt = Path(checkpoint).expanduser().resolve()
            if not ckpt.exists():
                raise FileNotFoundError(f"Policy checkpoint does not exist: {ckpt}")
            status = self.provider.artifact_status(self.policy_spec, cache_dir=root)
            paths = dict(status.paths)
            paths["checkpoint"] = ckpt
            if status.ready or not self.policy_spec.artifacts.requires_prepare:
                return PreparedArtifacts(cache_dir=status.cache_dir, paths=paths)
        if auto_prepare:
            return self.prepare(cache_dir=root, revision=revision, offline=offline)
        status = self.provider.artifact_status(self.policy_spec, cache_dir=root)
        if not status.ready:
            raise FileNotFoundError(
                f"Artifacts for policy {self.policy_spec.policy_id!r} are not prepared "
                f"in {status.cache_dir} (missing: {status.missing}). "
                f"Run 'embodichain playground prepare {self.policy_spec.policy_id}' first."
            )
        return PreparedArtifacts(cache_dir=status.cache_dir, paths=status.paths)


def compose_robot_policy(
    robot: str | RobotCfg,
    policy: str | PolicySpec | None = None,
    *,
    variant: str | None = None,
    physics_backend: str | None = None,
    scenario: str | None = None,
    robot_overrides: Mapping[str, Any] | None = None,
    policy_overrides: Mapping[str, Any] | None = None,
    cache_dir: str | Path | None = None,
) -> ComposedRobotPolicy:
    """Compose and validate an integrated Robot with an applicable Policy.

    Precedence for robot configuration fields when ``robot`` is a catalog ID:
    ``robot catalog defaults < variant defaults < policy.robot.robot_overrides < robot_overrides``.
    When ``robot`` is an existing :class:`RobotCfg`, it is deep-copied without
    mutating the caller's object and validated against the policy contract.

    Args:
        robot: Registered robot ID (e.g. ``"UnitreeG1"``) or assembled :class:`RobotCfg`.
        policy: Registered policy ID, :class:`PolicySpec`, or ``None`` to auto-select
            the robot's unique/default policy.
        variant: Optional robot variant ID.
        physics_backend: Optional explicit physics backend (validated against policy).
        scenario: Named scenario to run. With no policy ID, prefer a unique matching actor.
        robot_overrides: Optional robot configuration overrides (highest precedence).
        policy_overrides: Optional policy runtime overrides (checkpoint, command, etc.).
        cache_dir: Optional artifact cache directory override.

    Returns:
        A validated :class:`ComposedRobotPolicy` ready for app attachment,
        DexPilot capability export, or Playground launch.
    """
    from embodichain.lab.sim.cfg import RobotCfg

    if isinstance(robot, str):
        robot_id = robot
        provided_cfg: RobotCfg | None = None
    elif isinstance(robot, RobotCfg):
        provided_cfg = deepcopy(robot)
        robot_id = _infer_robot_id_from_cfg(provided_cfg)
    else:
        raise TypeError("robot must be a registered robot ID string or a RobotCfg.")

    if scenario is not None:
        policy_overrides = {**(policy_overrides or {}), "scenario": scenario}
    if policy is None:
        spec = _select_policy_for_robot(
            robot_id,
            variant=variant,
            physics_backend=physics_backend,
            scenario=(policy_overrides or {}).get("scenario"),
        )
    elif isinstance(policy, str):
        spec = get_policy_spec(policy)
    elif isinstance(policy, PolicySpec):
        spec = policy
    else:
        raise TypeError("policy must be a policy ID string, PolicySpec, or None.")

    compat = check_robot_policy_compatibility(
        robot_id,
        spec,
        variant=variant,
        physics_backend=physics_backend,
        robot_cfg=provided_cfg,
    )
    if not compat.compatible:
        raise ValueError(
            f"Incompatible robot/policy combination ({robot_id!r}, {spec.policy_id!r}): "
            + " ".join(compat.reasons)
        )

    if provided_cfg is not None:
        if robot_overrides:
            raise ValueError(
                "robot_overrides cannot be combined with an already-constructed RobotCfg."
            )
        robot_cfg = provided_cfg
    else:
        merged_robot_overrides = {
            **deepcopy(dict(spec.robot.robot_overrides)),
            **deepcopy(dict(robot_overrides or {})),
        }
        # Only pass variant to resolve_robot_cfg when the robot catalog declares variants.
        catalog_entry = _robot_specs().get(compat.robot_id, {})
        effective_variant = (
            compat.resolved_variant if catalog_entry.get("variants") else None
        )
        robot_cfg = resolve_robot_cfg(
            compat.robot_id,
            merged_robot_overrides or None,
            variant=effective_variant,
        )
        robot_cfg.validate()

    timing = resolve_control_timing(
        physics_dt=spec.runtime.physics_dt,
        sim_steps_per_control=spec.runtime.sim_steps_per_control,
    )
    return ComposedRobotPolicy(
        robot_id=compat.robot_id,
        variant=compat.resolved_variant,
        robot_cfg=robot_cfg,
        policy_spec=spec,
        physics_backend=compat.resolved_physics_backend
        or spec.runtime.default_physics_backend,
        control_timing=timing,
        compatibility=compat,
        robot_overrides=deepcopy(dict(robot_overrides or {})),
        policy_overrides=deepcopy(dict(policy_overrides or {})),
        has_custom_robot_cfg=provided_cfg is not None,
        cache_dir=default_policy_cache_dir(cache_dir),
    )


def attach_policy_to_robot(
    sim: SimulationManager,
    robot: Robot,
    policy: str | PolicySpec | None = None,
    *,
    robot_id: str | None = None,
    variant: str | None = None,
    device: str = "cpu",
    command: Any | None = None,
    auto_prepare: bool = True,
    offline: bool = False,
    cache_dir: str | Path | None = None,
) -> RobotPolicyController:
    """Convenience helper to compose and attach a policy onto an existing ``Robot``."""
    target_robot: str | Any = (
        robot_id if robot_id is not None else getattr(robot, "cfg")
    )
    composed = compose_robot_policy(
        target_robot,
        policy,
        variant=variant,
        cache_dir=cache_dir,
    )
    return composed.attach(
        robot,
        sim=sim,
        device=device,
        command=command,
        auto_prepare=auto_prepare,
        offline=offline,
        cache_dir=cache_dir,
    )
