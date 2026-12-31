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

"""Provider protocol and lazy provider resolution for EmbodiChain policies."""

from __future__ import annotations

import os
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from embodichain.policy_registry import PolicySpec, list_policy_specs
from embodichain.utils import configclass

if TYPE_CHECKING:
    from .composition import ComposedRobotPolicy
    from .controller import RobotPolicyController
    from .playground import PlaygroundSession

__all__ = [
    "ArtifactStatus",
    "LocalRunResolver",
    "PlaygroundArtifactProvider",
    "PlaygroundRunOptions",
    "PolicyProvider",
    "PreparedArtifacts",
    "SessionCapabilitySpec",
    "default_policy_cache_dir",
    "iter_registered_providers",
    "resolve_policy_provider",
]


def default_policy_cache_dir(cache_dir: str | Path | None = None) -> Path:
    """Resolve the shared policy artifact cache directory.

    Precedence: explicit ``cache_dir`` > ``EMBODICHAIN_POLICY_CACHE`` env var >
    ``~/.cache/embodichain/policies``.
    """
    if cache_dir is not None:
        return Path(cache_dir).expanduser().resolve()
    env_dir = os.environ.get("EMBODICHAIN_POLICY_CACHE")
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return (Path.home() / ".cache" / "embodichain" / "policies").resolve()


@dataclass(frozen=True, slots=True)
class ArtifactStatus:
    """Offline cache readiness report for one policy specification."""

    ready: bool
    cache_dir: Path
    missing: tuple[str, ...] = ()
    paths: Mapping[str, Path] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize into JSON-compatible primitives."""
        return {
            "ready": self.ready,
            "cache_dir": str(self.cache_dir),
            "missing": list(self.missing),
            "paths": {k: str(v) for k, v in self.paths.items()},
        }


@dataclass(frozen=True, slots=True)
class PreparedArtifacts:
    """Verified local files materialized by a policy provider."""

    cache_dir: Path
    paths: Mapping[str, Path] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize into JSON-compatible primitives."""
        return {
            "cache_dir": str(self.cache_dir),
            "paths": {k: str(v) for k, v in self.paths.items()},
            "metadata": deepcopy(dict(self.metadata)),
        }


@dataclass(frozen=True, slots=True)
class SessionCapabilitySpec:
    """Materialized DexSim Session capability declaration for ControlHub / DexPilot."""

    capability: Mapping[str, Any]
    policy_spec: Mapping[str, Any] | None = None
    files: Mapping[str, Path] = field(default_factory=dict)

    def write(self, output_dir: str | Path, *, filename: str | None = None) -> Path:
        """Write capability YAML (and optional Policy Spec YAML) into ``output_dir``."""
        import yaml

        out = Path(output_dir).expanduser().resolve()
        out.mkdir(parents=True, exist_ok=True)
        cap_data = deepcopy(dict(self.capability))
        cap_id = str(cap_data["id"])
        if self.policy_spec is not None:
            spec_filename = f"{cap_id}.policy.yaml"
            spec_path = out / spec_filename
            spec_path.write_text(
                yaml.safe_dump(dict(self.policy_spec), sort_keys=False),
                encoding="utf-8",
            )
            cap_data["spec"] = f"./{spec_filename}"
            cap_data.pop("entrypoint", None)
        cap_path = out / (filename or f"{cap_id}.yaml")
        cap_path.write_text(yaml.safe_dump(cap_data, sort_keys=False), encoding="utf-8")
        return cap_path


@configclass
class PlaygroundRunOptions:
    """Normalized execution options shared by Python callers and Playground CLI."""

    viewer: bool = True
    web: bool = False
    headless: bool = False
    renderer: str | None = None
    device: str | None = None
    sim_device: str | None = None
    gpu_id: int = 0
    physics_backend: str | None = None
    seed: int | None = None
    episodes: int | None = None
    num_envs: int | None = None
    control_steps: int | None = None
    duration: float | None = None
    command: tuple[float, ...] | None = None
    scenario: str | None = None
    keymap: str = "wasd"
    termination_behavior: str | None = None
    output_dir: Path | None = None
    record_video: Path | None = None
    checkpoint_override: Path | None = None
    cache_dir: Path | None = None
    revision: str | None = None
    offline: bool = False
    auto_prepare: bool = True
    web_host: str | None = None
    web_port: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    explicit_fields: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.web:
            self.viewer = True
            self.headless = False
        elif self.headless:
            self.viewer = False
        if self.command is not None and not isinstance(self.command, tuple):
            self.command = tuple(float(v) for v in self.command)
        for attr in ("output_dir", "record_video", "checkpoint_override", "cache_dir"):
            value = getattr(self, attr)
            if value is not None and not isinstance(value, Path):
                setattr(self, attr, Path(value).expanduser())
        if not isinstance(self.extra, dict):
            self.extra = dict(self.extra)
        if not isinstance(self.explicit_fields, tuple):
            self.explicit_fields = tuple(str(name) for name in self.explicit_fields)


@runtime_checkable
class PolicyProvider(Protocol):
    """Plugin interface implemented by each policy family."""

    def check_dependencies(self, spec: PolicySpec) -> tuple[str, ...]:
        """Return actionable installation hints for any missing optional packages."""

    def artifact_status(self, spec: PolicySpec, *, cache_dir: Path) -> ArtifactStatus:
        """Inspect whether policy artifacts are cached locally without network I/O."""

    def prepare(
        self,
        spec: PolicySpec,
        *,
        cache_dir: Path,
        revision: str | None = None,
        offline: bool = False,
    ) -> PreparedArtifacts:
        """Download or verify local policy artifacts and return resolved paths."""

    def build_session_capability(
        self,
        composed: ComposedRobotPolicy,
        *,
        artifacts: PreparedArtifacts,
        device: str = "cpu",
        output_dir: Path | None = None,
    ) -> SessionCapabilitySpec:
        """Build a DexSim Session capability spec attachable via ControlHub."""

    def create_controller(
        self,
        composed: ComposedRobotPolicy,
        *,
        artifacts: PreparedArtifacts,
        device: str = "cpu",
        config_overrides: Mapping[str, Any] | None = None,
    ) -> RobotPolicyController:
        """Instantiate a controller attachable to an EmbodiChain Robot or Env."""

    def create_playground_session(
        self,
        composed: ComposedRobotPolicy,
        *,
        artifacts: PreparedArtifacts,
        options: PlaygroundRunOptions,
    ) -> PlaygroundSession:
        """Construct a runnable Playground session for this composed robot+policy."""


@runtime_checkable
class PlaygroundArtifactProvider(Protocol):
    """Optional resource contract for providers with standalone scenes.

    Ordinary controller attachment continues to use :class:`PolicyProvider`.
    A Playground launch can additionally require scene assets, a specific
    reset seed or a local checkpoint in place of a downloaded actor.
    """

    def playground_artifact_status(
        self, spec: PolicySpec, *, cache_dir: Path
    ) -> ArtifactStatus:
        """Report offline readiness for the default headless scenario."""

    def prepare_playground(
        self, spec: PolicySpec, *, cache_dir: Path, options: PlaygroundRunOptions
    ) -> PreparedArtifacts:
        """Resolve the selected run's inputs, respecting offline and auto-prepare."""


@runtime_checkable
class LocalRunResolver(Protocol):
    """Optional extension hook implemented by providers that can compose local runs."""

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
        """Compose a local training run directory when supported, or return ``None``."""


_PROVIDER_LOCK = RLock()
_PROVIDER_CACHE: dict[str, PolicyProvider] = {}


def _resolve_provider_path(
    target: str, *, context_label: str | None = None
) -> PolicyProvider:
    with _PROVIDER_LOCK:
        cached = _PROVIDER_CACHE.get(target)
        if cached is not None:
            return cached
    module_name, _, symbol = target.partition(":")
    module = import_module(module_name)
    obj: Any = module
    for attr in symbol.split("."):
        obj = getattr(obj, attr)
    provider = obj() if isinstance(obj, type) else obj
    if not isinstance(provider, PolicyProvider):
        label = f" for {context_label!r}" if context_label else ""
        raise TypeError(
            f"Policy provider {target!r}{label} does not implement "
            "the PolicyProvider protocol."
        )
    with _PROVIDER_LOCK:
        _PROVIDER_CACHE[target] = provider
    return provider


def resolve_policy_provider(spec: PolicySpec) -> PolicyProvider:
    """Lazily import and cache the :class:`PolicyProvider` for ``spec``."""
    return _resolve_provider_path(spec.provider_path, context_label=spec.policy_id)


def iter_registered_providers() -> tuple[PolicyProvider, ...]:
    """Resolve unique provider instances referenced by registered policy specs."""
    seen: set[str] = set()
    providers: list[PolicyProvider] = []
    for spec in list_policy_specs():
        if spec.provider_path in seen:
            continue
        seen.add(spec.provider_path)
        try:
            providers.append(resolve_policy_provider(spec))
        except ImportError:
            continue
    return tuple(providers)
