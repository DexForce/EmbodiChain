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

"""Generic data-driven provider for Motion Policy, TorchScript, and ONNX adapters."""

from __future__ import annotations

import importlib
import importlib.util
import os
import subprocess
from collections.abc import Mapping
from copy import deepcopy
from hashlib import file_digest
from pathlib import Path
from typing import TYPE_CHECKING, Any

from embodichain.lab.policy.controller import (
    MotionPolicyAdapterController,
    RobotPolicyController,
)
from embodichain.lab.policy.playground import (
    MotionPolicyPlaygroundSession,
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
from embodichain.policy_registry import PolicySpec

if TYPE_CHECKING:
    from embodichain.lab.policy.composition import ComposedRobotPolicy
    from embodichain.learning.rl.policy_evaluation.profile import MotionProfile

__all__ = ["MotionPolicyProvider"]

_EXTRA_DEPENDENCY_MAP: dict[str, tuple[str, str]] = {
    "policy-deploy": (
        "onnxruntime",
        "Missing onnxruntime. From the repository root, run "
        "python -m pip install -e '.[policy-deploy]' -e ./extensions",
    ),
    "onnxruntime": (
        "onnxruntime",
        "Missing onnxruntime. From the repository root, run "
        "python -m pip install -e '.[policy-deploy]' -e ./extensions",
    ),
    "huggingface-hub": (
        "huggingface_hub",
        "Missing huggingface_hub; install with: pip install huggingface-hub",
    ),
}


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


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


def _prepare_git_sparse_checkout(
    checkout: Path, url: str, revision: str, includes: tuple[str, ...]
) -> None:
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


def _import_symbol(target: str) -> Any:
    module_name, sep, symbol = target.partition(":")
    if not sep or not module_name or not symbol:
        raise ValueError(f"Invalid symbol target {target!r}; expected 'module:Symbol'.")
    obj: Any = importlib.import_module(module_name)
    for attr in symbol.split("."):
        obj = getattr(obj, attr)
    return obj


def _render_template(value: Any, variables: Mapping[str, Any]) -> Any:
    """Recursively substitute ``${var}`` placeholders inside declarative specs."""
    if isinstance(value, str):
        if value.startswith("${") and value.endswith("}"):
            key = value[2:-1]
            if key in variables:
                return variables[key]
        rendered = value
        for key, replacement in variables.items():
            token = f"${{{key}}}"
            if token in rendered:
                rendered = rendered.replace(token, str(replacement))
        return rendered
    if isinstance(value, Mapping):
        return {k: _render_template(v, variables) for k, v in value.items()}
    if isinstance(value, list):
        return [_render_template(item, variables) for item in value]
    if isinstance(value, tuple):
        return [_render_template(item, variables) for item in value]
    return deepcopy(value)


class MotionPolicyProvider:
    """Data-driven provider for motion adapters and standalone inference exports.

    All robot- and policy-specific details (download sources, checksums, adapter
    entrypoint, session backend, capability metadata, and optional Motion Profile
    template) come declaratively from :attr:`PolicySpec.provider_config`.
    """

    def check_dependencies(self, spec: PolicySpec) -> tuple[str, ...]:
        hints: list[str] = []
        for extra in spec.artifacts.optional_extras:
            mapped = _EXTRA_DEPENDENCY_MAP.get(extra.lower())
            if mapped is None:
                continue
            module_name, hint = mapped
            if importlib.util.find_spec(module_name) is None and hint not in hints:
                hints.append(hint)
        return tuple(hints)

    def _artifact_root(self, spec: PolicySpec, cache_dir: Path) -> Path:
        source = spec.provider_config.get("artifact_source") or {}
        cache_rel = (
            source.get("cache_root") or spec.artifacts.cache_subdir or spec.policy_id
        )
        return cache_dir / str(cache_rel)

    def artifact_status(self, spec: PolicySpec, *, cache_dir: Path) -> ArtifactStatus:
        source = spec.provider_config.get("artifact_source") or {}
        kind = str(source.get("kind", "none"))
        root = self._artifact_root(spec, cache_dir)
        if kind == "none":
            return ArtifactStatus(ready=True, cache_dir=root, paths={})

        if kind == "hf_hub":
            files_cfg = source.get("files") or {}
            missing = []
            paths = {}
            for key, entry in files_cfg.items():
                name = str(entry["file"])
                path = root / name
                if path.is_file():
                    paths[str(key)] = path
                else:
                    missing.append(name)
            return ArtifactStatus(
                ready=not missing,
                cache_dir=root,
                missing=tuple(missing),
                paths=paths if not missing else {},
            )

        if kind == "git_sparse":
            checkout = root / str(source.get("checkout_subdir", "upstream"))
            verify_map = source.get("verify") or {}
            missing = [
                str(rel) for rel in verify_map if not (checkout / str(rel)).is_file()
            ]
            paths = {}
            if not missing:
                for key, rel in (source.get("paths") or {}).items():
                    paths[str(key)] = (
                        checkout if str(rel) == "." else checkout / str(rel)
                    )
            return ArtifactStatus(
                ready=not missing,
                cache_dir=root,
                missing=tuple(missing),
                paths=paths,
            )

        raise ValueError(
            f"Unsupported artifact_source.kind {kind!r} for policy {spec.policy_id!r}."
        )

    def prepare(
        self,
        spec: PolicySpec,
        *,
        cache_dir: Path,
        revision: str | None = None,
        offline: bool = False,
    ) -> PreparedArtifacts:
        source = spec.provider_config.get("artifact_source") or {}
        kind = str(source.get("kind", "none"))
        root = self._artifact_root(spec, cache_dir)
        if kind == "none":
            return PreparedArtifacts(cache_dir=root, paths={})

        if kind == "hf_hub":
            from huggingface_hub import hf_hub_download

            root.mkdir(parents=True, exist_ok=True)
            repo = str(source["repo_id"])
            rev = revision or str(source["revision"])
            subpath = str(source.get("subpath", "")).strip("/")
            paths = {}
            for key, entry in (source.get("files") or {}).items():
                name = str(entry["file"])
                expected_sha = str(entry["sha256"])
                dest = root / name
                if not (dest.is_file() and _sha256(dest) == expected_sha):
                    if offline:
                        raise FileNotFoundError(
                            f"Missing cached file {dest} for {spec.policy_id!r} in --offline mode."
                        )
                    remote_name = f"{subpath}/{name}" if subpath else name
                    downloaded = Path(
                        hf_hub_download(
                            repo_id=repo,
                            filename=remote_name,
                            revision=rev,
                            endpoint="https://huggingface.co",
                        )
                    )
                    tmp = root / f".{name}.tmp"
                    tmp.write_bytes(downloaded.read_bytes())
                    if _sha256(tmp) != expected_sha:
                        tmp.unlink(missing_ok=True)
                        raise RuntimeError(f"SHA-256 mismatch for {name}.")
                    tmp.replace(dest)
                paths[str(key)] = dest
            return PreparedArtifacts(
                cache_dir=root,
                paths=paths,
                metadata={"repo_id": repo, "revision": rev},
            )

        if kind == "git_sparse":
            checkout = root / str(source.get("checkout_subdir", "upstream"))
            url = str(source["url"])
            rev = revision or str(source["revision"])
            includes = tuple(str(p) for p in (source.get("includes") or ()))
            if not offline:
                _prepare_git_sparse_checkout(checkout, url, rev, includes)
            for rel, expected_sha in (source.get("verify") or {}).items():
                path = checkout / str(rel)
                if not path.is_file():
                    raise FileNotFoundError(
                        f"Missing cached asset {path}. Run 'embodichain playground prepare {spec.policy_id}'."
                    )
                actual = _sha256(path)
                if actual != str(expected_sha):
                    raise RuntimeError(
                        f"SHA-256 mismatch for {path}: expected {expected_sha}, got {actual}."
                    )
            paths = {
                str(key): (checkout if str(rel) == "." else checkout / str(rel))
                for key, rel in (source.get("paths") or {}).items()
            }
            return PreparedArtifacts(
                cache_dir=root,
                paths=paths,
                metadata={"upstream_url": url, "revision": rev},
            )

        raise ValueError(
            f"Unsupported artifact_source.kind {kind!r} for policy {spec.policy_id!r}."
        )

    def _render_policy_spec_dict(
        self,
        spec: PolicySpec,
        *,
        artifacts: PreparedArtifacts,
        device: str,
        renderer: str,
        physics_backend: str,
        checkpoint_override: Path | None = None,
        extra_config: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        template = spec.provider_config["policy_spec_template"]
        variables: dict[str, Any] = {
            **{k: str(v) for k, v in artifacts.paths.items()},
            "device": device,
            "renderer": renderer,
            "physics_backend": physics_backend,
            "inference_provider": "cuda" if device.startswith("cuda") else "cpu",
        }
        if checkpoint_override is not None:
            variables["checkpoint"] = str(checkpoint_override)
            variables["actor"] = str(checkpoint_override)
        rendered = _render_template(template, variables)
        if extra_config:
            adapter_cfg = (
                rendered.setdefault("policy", {})
                .setdefault("adapter", {})
                .setdefault("config", {})
            )
            adapter_cfg.update(deepcopy(dict(extra_config)))
        return rendered

    def _resolve_required_resources(
        self,
        spec: PolicySpec,
        *,
        composed: ComposedRobotPolicy,
        artifacts: PreparedArtifacts,
        extra_overrides: Mapping[str, Any] | None = None,
        section_cfg: Mapping[str, Any] | None = None,
    ) -> dict[str, Path]:
        cfg = spec.provider_config
        section = section_cfg or {}
        required_resources = tuple(
            section.get("required_resources") or cfg.get("required_resources") or ()
        )
        resolved: dict[str, Path] = {}
        missing_names: list[str] = []
        overrides = dict(composed.policy_overrides)
        if extra_overrides:
            overrides.update(extra_overrides)
        for name in required_resources:
            raw = overrides.get(name) or artifacts.paths.get(name)
            if raw is None:
                missing_names.append(str(name))
                continue
            path = Path(raw).expanduser().resolve()
            if not path.is_file():
                raise FileNotFoundError(
                    f"Policy {spec.policy_id!r} {name} file does not exist: {path}"
                )
            resolved[str(name)] = path
        if missing_names:
            hint = str(
                section.get("missing_resource_hint")
                or cfg.get("missing_resource_hint")
                or ""
            )
            raise ValueError(
                f"Policy {spec.policy_id!r} requires {', '.join(required_resources)} "
                f"(missing: {', '.join(missing_names)})." + (f" {hint}" if hint else "")
            )
        return resolved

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
        cfg = spec.provider_config
        cap_cfg = cfg.get("session_capability") or {}

        capability: dict[str, Any] = {
            "schema_version": 1,
            "id": spec.policy_id,
            "robot_id": spec.robot.robot_id,
            "family": spec.family,
            "execution_mode": spec.interface.execution_mode,
            "default_duration_s": spec.interface.default_duration_s,
            "description": spec.description,
            "roles": dict(spec.interface.roles),
            "commands": {k: dict(v) for k, v in spec.interface.commands.items()},
        }
        if spec.robot.variants:
            capability["variants"] = list(spec.robot.variants)

        if "policy_spec_template" in cfg:
            capability["apply_drive_control"] = spec.runtime.apply_drive_control
            policy_spec = self._render_policy_spec_dict(
                spec,
                artifacts=artifacts,
                device=device,
                renderer="hybrid",
                physics_backend=composed.physics_backend,
                extra_config=composed.policy_overrides,
            )
            return SessionCapabilitySpec(
                capability=capability,
                policy_spec=policy_spec,
                files=artifacts.paths,
            )

        resolved_paths = self._resolve_required_resources(
            spec,
            composed=composed,
            artifacts=artifacts,
            section_cfg=cap_cfg,
        )
        resolved_resources = {key: str(path) for key, path in resolved_paths.items()}

        model_keys = tuple(cap_cfg.get("model_keys") or ("actor", "fallback"))
        models = {
            key: str(artifacts.paths[key])
            for key in model_keys
            if key in artifacts.paths
        }
        entrypoint = str(cap_cfg.get("entrypoint") or cfg["adapter_entrypoint"])
        adapter_config = {
            **deepcopy(dict(cfg.get("adapter_config") or {})),
            **deepcopy(dict(cap_cfg.get("config") or {})),
        }
        if "execution_mode" not in adapter_config and cap_cfg.get(
            "include_execution_mode", False
        ):
            adapter_config["execution_mode"] = spec.interface.execution_mode

        capability.update(
            {
                "entrypoint": entrypoint,
                "timing": {
                    "physics_dt": composed.control_timing.physics_dt,
                    "sim_steps_per_control": composed.control_timing.sim_steps_per_control,
                },
                "models": models,
                "resources": resolved_resources,
                "config": adapter_config,
            }
        )
        return SessionCapabilitySpec(capability=capability, files=artifacts.paths)

    def create_controller(
        self,
        composed: ComposedRobotPolicy,
        *,
        artifacts: PreparedArtifacts,
        device: str = "cpu",
        config_overrides: Mapping[str, Any] | None = None,
    ) -> RobotPolicyController:
        if composed.policy_spec.provider_config.get("session_backend") == "native_gym":
            raise ValueError(
                "Reference clips require a headless Playground evaluation."
            )
        from dexsim.kit.motion_policy import AdapterRequest

        spec = composed.policy_spec
        cfg = spec.provider_config
        adapter_cls = _import_symbol(str(cfg["adapter_entrypoint"]))

        resolved_required = self._resolve_required_resources(
            spec,
            composed=composed,
            artifacts=artifacts,
            extra_overrides=config_overrides,
        )

        merged_overrides: dict[str, Any] = {
            **deepcopy(dict(cfg.get("adapter_config") or {})),
            **deepcopy(dict(composed.policy_overrides)),
            **deepcopy(dict(config_overrides or {})),
        }
        for key in resolved_required:
            merged_overrides.pop(key, None)
        if cfg.get("inject_device", False):
            merged_overrides.setdefault("device", str(device))
        if cfg.get("include_execution_mode", False):
            merged_overrides.setdefault("execution_mode", spec.interface.execution_mode)
        if spec.interface.default_scenario is not None:
            merged_overrides.setdefault("scenario", spec.interface.default_scenario)

        primary_model_key = str(cfg.get("primary_model_key", "actor"))
        checkpoint_override = merged_overrides.pop("checkpoint", None)
        primary_path = (
            Path(checkpoint_override).expanduser().resolve()
            if checkpoint_override is not None
            else Path(artifacts.paths[primary_model_key])
        )
        models: dict[str, Path] = {"actor": primary_path}
        for key in tuple(cfg.get("extra_model_keys") or ("fallback",)):
            if key in artifacts.paths:
                models[str(key)] = Path(artifacts.paths[key])
        asset_key = str(cfg.get("asset_path_key", "robot_asset"))
        asset_path = Path(artifacts.paths.get(asset_key, primary_path))

        resources: dict[str, Path] = dict(resolved_required)
        for key in tuple(cfg.get("resource_keys") or ()):
            if key in artifacts.paths:
                resources[str(key)] = Path(artifacts.paths[key])

        request = AdapterRequest(
            asset_path=asset_path,
            models=models,
            resources=resources,
            config=merged_overrides,
        )
        adapter = adapter_cls(request)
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
        spec = composed.policy_spec
        cfg = spec.provider_config
        session_backend = str(cfg.get("session_backend", "simulation"))

        if session_backend == "custom_scene" or not (
            spec.runtime.supports_viewer
            or spec.runtime.supports_web
            or spec.runtime.supports_headless
        ):
            hint = str(
                cfg.get("standalone_playground_hint")
                or (
                    f"Policy {spec.policy_id!r} requires a custom scene "
                    f"(scene_mode={spec.runtime.scene_mode!r}) and cannot "
                    "launch in standalone Playground."
                )
            )
            raise ValueError(hint)

        if session_backend == "native_gym":
            if not options.headless:
                raise ValueError("Motion tracking requires --headless.")
            override = options.checkpoint_override or composed.policy_overrides.get(
                "checkpoint"
            )
            return NativeGymPlaygroundSession(
                policy_id=spec.policy_id,
                robot_id=composed.robot_id,
                variant=composed.variant,
                physics_backend=composed.physics_backend,
                options=options,
                reference_clip=spec.interface.kind == "reference_clip",
                train_config=cfg["train_config"],
                checkpoint=override or artifacts.paths["checkpoint"],
                pretrained_source=(
                    {"model_id": spec.policy_id} if override is None else None
                ),
                robot_overrides=composed.robot_overrides,
                has_custom_robot_cfg=composed.has_custom_robot_cfg,
                physics_config=composed.policy_overrides.get("physics_config"),
            )

        if session_backend == "motion_policy":
            if composed.robot_overrides or composed.has_custom_robot_cfg:
                raise ValueError(
                    f"Policy {spec.policy_id!r} runs through MotionPolicyPlaygroundSession "
                    "using its packaged Policy Spec asset and does not support "
                    "robot_overrides / custom RobotCfg."
                )

            def build_profile() -> MotionProfile:
                from embodichain.learning.rl.policy_evaluation.profile import (
                    MotionProfile,
                )

                profile_id = str(cfg.get("profile_id", spec.policy_id))
                overrides = deepcopy(dict(composed.policy_overrides))
                ckpt_override = options.checkpoint_override
                if ckpt_override is None and "checkpoint" in overrides:
                    ckpt_override = Path(str(overrides.pop("checkpoint")))
                spec_dict = self._render_policy_spec_dict(
                    spec,
                    artifacts=artifacts,
                    device=options.device or "cpu",
                    renderer=options.renderer or "hybrid",
                    physics_backend=composed.physics_backend,
                    checkpoint_override=ckpt_override,
                    extra_config=overrides,
                )
                return MotionProfile(
                    profile_id=profile_id,
                    policy_spec=spec_dict,
                    provenance=dict(spec.artifacts.provenance),
                )

            return MotionPolicyPlaygroundSession(
                composed=composed,
                profile_factory=build_profile,
                options=options,
            )

        overrides = deepcopy(dict(composed.policy_overrides))
        if options.checkpoint_override is not None:
            overrides["checkpoint"] = options.checkpoint_override
        if options.scenario is not None:
            overrides["scenario"] = options.scenario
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
