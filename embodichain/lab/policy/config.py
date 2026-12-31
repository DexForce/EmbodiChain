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

"""Declarative YAML/JSON configuration for Robot-Policy composition."""

from __future__ import annotations

import json
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import field
from pathlib import Path
from typing import Any

from embodichain.data._asset_registry import _asset_access
from embodichain.policy_registry import PolicySpec, load_policy_manifest
from embodichain.utils import configclass

from .composition import ComposedRobotPolicy, compose_robot_policy
from .provider import PlaygroundRunOptions

__all__ = [
    "PlaygroundRuntimeCfg",
    "PolicySelectionCfg",
    "RobotPolicyCfg",
    "RobotSelectionCfg",
    "compose_from_yaml",
    "load_robot_policy_config",
]

_ALLOWED_ROOT_KEYS = frozenset({"schema_version", "robot", "policy", "runtime"})
_ALLOWED_ROBOT_KEYS = frozenset({"class_type", "variant", "overrides"})
_ALLOWED_POLICY_KEYS = frozenset(
    {
        "id",
        "manifest",
        "checkpoint",
        "device",
        "command",
        "scenario",
        "revision",
        "cache_dir",
        "overrides",
    }
)
_ALLOWED_RUNTIME_KEYS = frozenset(
    {
        "physics",
        "renderer",
        "sim_device",
        "gpu_id",
        "viewer",
        "web",
        "headless",
        "seed",
        "episodes",
        "num_envs",
        "control_steps",
        "duration",
        "keymap",
        "termination_behavior",
        "output_dir",
        "record_video",
        "offline",
        "auto_prepare",
    }
)


@configclass
class RobotSelectionCfg:
    """Select one registered robot preset and optional overrides."""

    class_type: str | None = None
    variant: str | None = None
    overrides: dict[str, Any] = field(default_factory=dict)


@configclass
class PolicySelectionCfg:
    """Select one registered policy ID or local YAML policy manifest."""

    id: str | None = None
    manifest: str | None = None
    checkpoint: str | None = None
    device: str | None = None
    command: list[float] | None = None
    scenario: str | None = None
    revision: str | None = None
    cache_dir: str | None = None
    overrides: dict[str, Any] = field(default_factory=dict)


@configclass
class PlaygroundRuntimeCfg:
    """Runtime execution preferences for Playground or app launch."""

    physics: str | None = None
    renderer: str | None = None
    sim_device: str | None = None
    gpu_id: int = 0
    viewer: bool = True
    web: bool = False
    headless: bool = False
    seed: int | None = None
    episodes: int | None = None
    num_envs: int | None = None
    control_steps: int | None = None
    duration: float | None = None
    keymap: str = "wasd"
    termination_behavior: str | None = None
    output_dir: str | None = None
    record_video: str | None = None
    offline: bool = False
    auto_prepare: bool = True


@configclass
class RobotPolicyCfg:
    """Top-level declarative Robot-Policy composition schema (``schema_version: 1``)."""

    schema_version: int = 1
    robot: RobotSelectionCfg = field(default_factory=RobotSelectionCfg)
    policy: PolicySelectionCfg = field(default_factory=PolicySelectionCfg)
    runtime: PlaygroundRuntimeCfg = field(default_factory=PlaygroundRuntimeCfg)

    def to_run_options(self) -> PlaygroundRunOptions:
        """Convert runtime and policy selections into :class:`PlaygroundRunOptions`."""
        rt = self.runtime
        pol = self.policy
        return PlaygroundRunOptions(
            viewer=rt.viewer,
            web=rt.web,
            headless=rt.headless,
            renderer=rt.renderer,
            device=pol.device,
            sim_device=rt.sim_device,
            gpu_id=rt.gpu_id,
            physics_backend=rt.physics,
            seed=rt.seed,
            episodes=rt.episodes,
            num_envs=rt.num_envs,
            control_steps=rt.control_steps,
            duration=rt.duration,
            command=(
                None if pol.command is None else tuple(float(v) for v in pol.command)
            ),
            scenario=pol.scenario,
            keymap=rt.keymap,
            termination_behavior=rt.termination_behavior,
            output_dir=None if rt.output_dir is None else Path(rt.output_dir),
            record_video=None if rt.record_video is None else Path(rt.record_video),
            checkpoint_override=(
                None if pol.checkpoint is None else Path(pol.checkpoint)
            ),
            cache_dir=None if pol.cache_dir is None else Path(pol.cache_dir),
            revision=pol.revision,
            offline=rt.offline,
            auto_prepare=rt.auto_prepare,
        )


def _check_keys(
    mapping: Mapping[str, Any], allowed: frozenset[str], section: str
) -> None:
    if not isinstance(mapping, Mapping):
        raise TypeError(f"{section} must be a mapping.")
    unexpected = sorted(set(mapping) - allowed)
    if unexpected:
        raise ValueError(f"{section} contains unsupported fields: {unexpected}.")


def _resolve_optional_path(value: Any, base_dir: Path) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Path value must be a non-empty string.")
    candidate = Path(value).expanduser()
    if candidate.is_absolute():
        return str(candidate)
    return str((base_dir / candidate).resolve())


def load_robot_policy_config(path: str | Path) -> RobotPolicyCfg:
    """Read and validate a declarative Robot-Policy YAML or JSON config file."""
    resolved = Path(path).expanduser().resolve()
    text = resolved.read_text(encoding="utf-8")
    if resolved.suffix.lower() == ".json":
        payload = json.loads(text)
    else:
        import yaml

        payload = yaml.safe_load(text)
    if not isinstance(payload, Mapping):
        raise TypeError(f"Robot-policy config must be a mapping: {resolved}")
    _check_keys(payload, _ALLOWED_ROOT_KEYS, "root")
    schema_version = payload.get("schema_version")
    if schema_version != 1:
        raise ValueError(
            f"Unsupported robot-policy config schema_version {schema_version!r}; expected 1."
        )

    robot_raw = dict(payload.get("robot") or {})
    policy_raw = dict(payload.get("policy") or {})
    runtime_raw = dict(payload.get("runtime") or {})
    _check_keys(robot_raw, _ALLOWED_ROBOT_KEYS, "robot")
    _check_keys(policy_raw, _ALLOWED_POLICY_KEYS, "policy")
    _check_keys(runtime_raw, _ALLOWED_RUNTIME_KEYS, "runtime")

    if policy_raw.get("id") is not None and policy_raw.get("manifest") is not None:
        raise ValueError("policy.id and policy.manifest are mutually exclusive.")
    if (
        robot_raw.get("class_type") is None
        and policy_raw.get("id") is None
        and policy_raw.get("manifest") is None
    ):
        raise ValueError(
            "Config must declare at least robot.class_type, policy.id, or policy.manifest."
        )

    base_dir = resolved.parent
    for key in ("manifest", "checkpoint", "cache_dir"):
        if key in policy_raw:
            policy_raw[key] = _resolve_optional_path(policy_raw[key], base_dir)
    for key in ("output_dir", "record_video"):
        if key in runtime_raw:
            runtime_raw[key] = _resolve_optional_path(runtime_raw[key], base_dir)

    return RobotPolicyCfg(
        schema_version=1,
        robot=RobotSelectionCfg(
            class_type=robot_raw.get("class_type"),
            variant=robot_raw.get("variant"),
            overrides=deepcopy(dict(robot_raw.get("overrides") or {})),
        ),
        policy=PolicySelectionCfg(
            id=policy_raw.get("id"),
            manifest=policy_raw.get("manifest"),
            checkpoint=policy_raw.get("checkpoint"),
            device=policy_raw.get("device"),
            command=(
                None
                if policy_raw.get("command") is None
                else [float(v) for v in policy_raw["command"]]
            ),
            scenario=policy_raw.get("scenario"),
            revision=policy_raw.get("revision"),
            cache_dir=policy_raw.get("cache_dir"),
            overrides=deepcopy(dict(policy_raw.get("overrides") or {})),
        ),
        runtime=PlaygroundRuntimeCfg(**runtime_raw),
    )


def compose_from_yaml(
    path: str | Path,
    *,
    robot_overrides: Mapping[str, Any] | None = None,
    policy_overrides: Mapping[str, Any] | None = None,
    physics_backend: str | None = None,
    scenario: str | None = None,
    cache_dir: str | Path | None = None,
) -> tuple[ComposedRobotPolicy, RobotPolicyCfg]:
    """Load a declarative Robot-Policy YAML and build its :class:`ComposedRobotPolicy`."""
    cfg = load_robot_policy_config(path)
    with _asset_access(offline=cfg.runtime.offline or not cfg.runtime.auto_prepare):
        composed = _compose_config(
            cfg,
            robot_overrides=robot_overrides,
            policy_overrides=policy_overrides,
            physics_backend=physics_backend,
            scenario=scenario,
            cache_dir=cache_dir,
        )
    return composed, cfg


def _compose_config(
    cfg: RobotPolicyCfg,
    *,
    robot_overrides: Mapping[str, Any] | None,
    policy_overrides: Mapping[str, Any] | None,
    physics_backend: str | None,
    scenario: str | None,
    cache_dir: str | Path | None,
) -> ComposedRobotPolicy:
    """Compose a validated config inside its caller's asset access scope."""
    selected_policy: str | PolicySpec | None
    if cfg.policy.manifest is not None:
        selected_policy = load_policy_manifest(cfg.policy.manifest)
    else:
        selected_policy = cfg.policy.id

    robot_id = cfg.robot.class_type
    if robot_id is None:
        if isinstance(selected_policy, PolicySpec):
            robot_id = selected_policy.robot.robot_id
        elif isinstance(selected_policy, str):
            from embodichain.policy_registry import get_policy_spec

            robot_id = get_policy_spec(selected_policy).robot.robot_id
        else:
            raise ValueError("Unable to resolve robot.class_type from config.")

    merged_robot_overrides = {
        **deepcopy(cfg.robot.overrides),
        **deepcopy(dict(robot_overrides or {})),
    }
    merged_policy_overrides = {
        **deepcopy(cfg.policy.overrides),
        **deepcopy(dict(policy_overrides or {})),
    }
    if cfg.policy.checkpoint is not None:
        merged_policy_overrides.setdefault("checkpoint", cfg.policy.checkpoint)
    if cfg.policy.scenario is not None:
        merged_policy_overrides.setdefault("scenario", cfg.policy.scenario)
    if cfg.policy.command is not None:
        merged_policy_overrides.setdefault("command", tuple(cfg.policy.command))

    return compose_robot_policy(
        robot_id,
        selected_policy,
        variant=cfg.robot.variant,
        scenario=scenario,
        physics_backend=(
            physics_backend if physics_backend is not None else cfg.runtime.physics
        ),
        robot_overrides=merged_robot_overrides or None,
        policy_overrides=merged_policy_overrides or None,
        cache_dir=cache_dir if cache_dir is not None else cfg.policy.cache_dir,
    )
