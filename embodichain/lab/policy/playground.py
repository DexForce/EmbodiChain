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

"""Unified Playground execution engine for EmbodiChain robot-policy bundles."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from copy import deepcopy
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from embodichain.data._asset_registry import _asset_access
from embodichain.policy_registry import (
    PolicySpec,
    get_policy_spec,
    load_policy_manifest,
)

from .composition import ComposedRobotPolicy, compose_robot_policy
from .config import _compose_config, load_robot_policy_config
from .provider import (
    LocalRunResolver,
    PlaygroundRunOptions,
    iter_registered_providers,
)

if TYPE_CHECKING:
    from embodichain.learning.rl.policy_evaluation.profile import MotionProfile

    from .controller import PolicyStepResult, RobotPolicyController

__all__ = [
    "MotionPolicyPlaygroundSession",
    "NativeGymPlaygroundSession",
    "PlaygroundResult",
    "PlaygroundSession",
    "ScenePlaygroundSession",
    "SimulationPlaygroundSession",
    "run_playground",
]


@dataclass(frozen=True)
class PlaygroundResult:
    """Normalized execution summary returned by any Playground session."""

    policy_id: str
    robot_id: str
    variant: str | None
    mode: str
    reason: str
    physics_backend: str
    simulation_time: float | None = 0.0
    simulation_steps: int | None = 0
    control_steps: int | None = 0
    episodes: tuple[Mapping[str, Any], ...] = ()
    metrics: Mapping[str, float] = field(default_factory=dict)
    report_path: Path | None = None
    video_path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize into JSON-compatible primitives."""
        return {
            "policy_id": self.policy_id,
            "robot_id": self.robot_id,
            "variant": self.variant,
            "mode": self.mode,
            "reason": self.reason,
            "physics_backend": self.physics_backend,
            "simulation_time": self.simulation_time,
            "simulation_steps": self.simulation_steps,
            "control_steps": self.control_steps,
            "episodes": [dict(ep) for ep in self.episodes],
            "metrics": {k: float(v) for k, v in self.metrics.items()},
            "report_path": None if self.report_path is None else str(self.report_path),
            "video_path": None if self.video_path is None else str(self.video_path),
        }


@runtime_checkable
class PlaygroundSession(Protocol):
    """Unified context-managed session interface across all policy backends."""

    def __enter__(self) -> PlaygroundSession: ...

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None: ...

    def reset(self, *, command: Any | None = None) -> None: ...

    def set_command(self, command: Any) -> None: ...

    def step(self) -> Any: ...

    def run(
        self,
        *,
        duration: float | None = None,
        control_steps: int | None = None,
        episodes: int | None = None,
        command: Sequence[float] | None = None,
    ) -> PlaygroundResult: ...

    def close(self) -> None: ...


def _mode_label(options: PlaygroundRunOptions) -> str:
    if options.web:
        return "web"
    if options.viewer and not options.headless:
        return "viewer"
    return "headless"


def _write_playground_report(
    output_dir: Path | None, result: PlaygroundResult
) -> PlaygroundResult:
    if output_dir is None:
        return result
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    report_path = out / f"{result.policy_id}_playground_report.json"
    written = replace(result, report_path=report_path)
    report_path.write_text(
        json.dumps(written.to_dict(), indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    return written


def _reject_unsupported_video_recording(
    options: PlaygroundRunOptions, *, backend_name: str
) -> None:
    if options.record_video is not None:
        raise ValueError(
            f"Video recording (--record-video={options.record_video}) is not "
            f"supported by {backend_name}. Omit --record-video to run this session."
        )


def _deep_merge_mapping(
    base: Mapping[str, Any], overrides: Mapping[str, Any]
) -> dict[str, Any]:
    merged = deepcopy(dict(base))
    for key, value in overrides.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = _deep_merge_mapping(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


_BUNDLE_PATH_KEYS: frozenset[str] = frozenset(
    {
        "fpath",
        "file_path",
        "urdf_path",
        "usd_path",
        "mesh_path",
        "scene_path",
        "config_path",
        "texture_path",
        "asset_path",
        "xml_path",
        "mjcf_path",
        "model_path",
        "path",
        "environment",
        "embodiment",
        "task_program",
        "program",
        "integration",
        "material_path",
        "albedo_path",
        "normal_path",
        "roughness_path",
        "metallic_path",
    }
)


def _is_known_robot_id(robot_id: str | None) -> bool:
    """Return whether ``robot_id`` matches a registered robot catalog entry."""
    if not robot_id or robot_id == "unknown":
        return False
    from embodichain.robot_registry import _robot_specs

    return robot_id in _robot_specs()


def _resolve_relative_bundle_paths(node: Any, base_dir: Path) -> Any:
    """Resolve existing relative file paths against ``base_dir`` before relocating a config."""
    if isinstance(node, dict):
        resolved: dict[str, Any] = {}
        for key, value in node.items():
            if (
                key in _BUNDLE_PATH_KEYS
                and isinstance(value, str)
                and value
                and "://" not in value
            ):
                raw_path = Path(value).expanduser()
                if not raw_path.is_absolute():
                    candidate = (base_dir / raw_path).resolve()
                    if candidate.exists():
                        resolved[key] = str(candidate)
                        continue
            resolved[key] = _resolve_relative_bundle_paths(value, base_dir)
        return resolved
    if isinstance(node, list):
        return [_resolve_relative_bundle_paths(item, base_dir) for item in node]
    return node


def _rewrite_robot_uid_references(node: Any, old_uid: str, new_uid: str) -> Any:
    """Keep sensor and environment robot-UID references aligned with a robot UID override."""
    if old_uid == new_uid:
        return node
    if isinstance(node, dict):
        rewritten: dict[str, Any] = {}
        for key, value in node.items():
            if (
                key in ("articulation_uid", "robot_uid", "parent_uid")
                and value == old_uid
            ):
                rewritten[key] = new_uid
            elif key == "parent" and isinstance(value, str):
                if value == old_uid:
                    rewritten[key] = new_uid
                elif value.startswith(f"{old_uid}/"):
                    rewritten[key] = f"{new_uid}/{value[len(old_uid) + 1:]}"
                else:
                    rewritten[key] = value
            elif key in ("entity_cfg", "robot_cfg") and isinstance(value, dict):
                updated_cfg = _rewrite_robot_uid_references(value, old_uid, new_uid)
                if updated_cfg.get("uid") == old_uid:
                    updated_cfg["uid"] = new_uid
                rewritten[key] = updated_cfg
            else:
                rewritten[key] = _rewrite_robot_uid_references(value, old_uid, new_uid)
        return rewritten
    if isinstance(node, list):
        return [_rewrite_robot_uid_references(item, old_uid, new_uid) for item in node]
    return node


def _upgrade_legacy_newton_physics_config(
    physics_cfg: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Convert legacy ``mujoco_warp`` Newton solver dicts to ``dexuni``.

    Preserves ``mujoco_warp`` when joint wrenches or RNE diagnostics are active,
    because ``dexuni`` does not support ``enable_joint_wrenches=True``.
    """
    if bool(physics_cfg.get("enable_joint_wrenches")):
        return None
    solver_cfg = physics_cfg.get("solver_cfg")
    if not isinstance(solver_cfg, Mapping):
        return None
    rne_mode = solver_cfg.get("rne_mode")
    if rne_mode is not None and str(rne_mode).lower() != "disabled":
        return None
    solver_type = solver_cfg.get("solver_type") or solver_cfg.get("class_type")
    if str(solver_type).lower() != "mujoco_warp":
        return None
    mujoco_options: dict[str, Any] = {
        str(k): deepcopy(v)
        for k, v in solver_cfg.items()
        if k not in ("solver_type", "class_type")
    }
    iterations = mujoco_options.get("iterations")
    if isinstance(iterations, int) and iterations < 20:
        mujoco_options["iterations"] = 20
    mujoco_options.setdefault("cone", "pyramidal")
    mujoco_options.setdefault("impratio", 1.0)
    mujoco_options.setdefault("ls_parallel", False)
    mujoco_options.setdefault("use_mujoco_cpu", False)
    updated = deepcopy(dict(physics_cfg))
    updated["solver_cfg"] = {
        "solver_type": "dexuni",
        "joint_mode": "dynamic",
        "contact_mode": "auto",
        "mujoco_options": mujoco_options,
    }
    return updated


def _apply_physics_config_override(
    base_physics: Mapping[str, Any] | None,
    override_physics: Mapping[str, Any],
) -> dict[str, Any]:
    """Merge ``override_physics`` onto ``base_physics``, replacing ``solver_cfg`` cleanly."""
    merged = deepcopy(dict(base_physics or {}))
    for key, value in override_physics.items():
        if key == "solver_cfg":
            merged["solver_cfg"] = deepcopy(value)
        elif isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = _deep_merge_mapping(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


class NativeGymPlaygroundSession:
    """Playground session wrapping EmbodiChain's native RL Gym evaluation runtime.

    With ``reference_clip=True``, the control step cap applies to each reference
    clip. The result exposes per-clip records in ``episodes`` and leaves aggregate
    step and time counters unset. The report retains the full tracking metrics.

    Supply either a training run directory or an explicit checkpoint and
    training configuration for a standalone inference export.
    """

    def __init__(
        self,
        *,
        policy_id: str,
        robot_id: str,
        variant: str | None,
        physics_backend: str,
        run_dir: Path | None = None,
        train_config: str | None = None,
        options: PlaygroundRunOptions,
        reference_clip: bool = False,
        checkpoint: str | Path | None = None,
        pretrained_source: Mapping[str, str] | None = None,
        robot_overrides: Mapping[str, Any] | None = None,
        has_custom_robot_cfg: bool = False,
        physics_config: Mapping[str, Any] | None = None,
    ) -> None:
        self._policy_id = policy_id
        self._robot_id = robot_id
        self._variant = variant
        self._physics_backend = physics_backend
        if (run_dir is None) == (train_config is None):
            raise ValueError("Specify exactly one of run_dir and train_config.")
        if train_config is not None and checkpoint is None:
            raise ValueError("An explicit train_config requires a checkpoint.")
        self._run_dir = (
            Path(run_dir).expanduser().resolve() if run_dir is not None else None
        )
        self._train_config = train_config
        self._reference_clip = reference_clip
        self._options = options
        self._checkpoint = checkpoint
        self._pretrained_source = pretrained_source
        self._robot_overrides = deepcopy(dict(robot_overrides or {}))
        self._has_custom_robot_cfg = has_custom_robot_cfg
        self._physics_config = (
            deepcopy(dict(physics_config))
            if isinstance(physics_config, Mapping)
            else None
        )
        self._command = options.command
        self._closed = False

    def __enter__(self) -> NativeGymPlaygroundSession:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def reset(self, *, command: Any | None = None) -> None:
        if command is not None:
            self.set_command(command)

    def set_command(self, command: Any) -> None:
        self._command = tuple(float(v) for v in command)

    def step(self) -> Any:
        raise NotImplementedError(
            "NativeGymPlaygroundSession executes through run(); use bundle.attach() "
            "for manual per-step loops."
        )

    def _prepare_gym_config_override(self, temp_dir: Path) -> str | None:
        if self._run_dir is None:
            if (
                self._has_custom_robot_cfg
                or self._robot_overrides
                or self._physics_config
            ):
                raise ValueError(
                    "Standalone inference uses the checkpoint's robot and physics."
                )
            return None
        if self._has_custom_robot_cfg:
            raise ValueError(
                "NativeGymPlaygroundSession cannot accept an already-constructed "
                "custom RobotCfg; pass robot_overrides or run a standalone session."
            )
        from embodichain.learning.rl.policy_evaluation.manifest import RunManifest
        from embodichain.utils.utility import load_config

        try:
            manifest = RunManifest.load(self._run_dir)
        except Exception:
            if self._robot_overrides:
                raise
            return None
        gym_path = manifest.configs.get("gym")
        if gym_path is None or not gym_path.is_file():
            if self._robot_overrides:
                raise ValueError(
                    f"Cannot apply robot_overrides for {self._policy_id!r}: run "
                    f"{self._run_dir} has no packaged Gym config."
                )
            return None
        gym_cfg = load_config(gym_path)
        if not isinstance(gym_cfg, Mapping):
            if self._robot_overrides:
                raise ValueError(
                    f"Cannot apply robot_overrides for {self._policy_id!r}: packaged "
                    "Gym config is not a mapping."
                )
            return None

        robot_cfg = gym_cfg.get("robot")
        if self._robot_overrides and not isinstance(robot_cfg, Mapping):
            raise ValueError(
                f"Cannot apply robot_overrides for {self._policy_id!r}: packaged "
                "Gym config does not declare an inline robot mapping."
            )

        # Legacy RL bundles exported raw RobotCfg dicts without ``class_type``
        # or ``joint_drive_props``, which otherwise fall back to generic
        # stiffness=10000 / damping=1000 defaults instead of the robot preset's
        # calibrated locomotion drives.
        needs_preset_backfill = (
            isinstance(robot_cfg, Mapping)
            and _is_known_robot_id(self._robot_id)
            and "class_type" not in robot_cfg
            and "joint_drive_props" not in robot_cfg
        )

        raw_physics = gym_cfg.get("physics_config")
        updated_physics: dict[str, Any] | None = None
        if self._physics_config is not None:
            updated_physics = _apply_physics_config_override(
                raw_physics if isinstance(raw_physics, Mapping) else None,
                self._physics_config,
            )
        elif self._physics_backend == "newton" and isinstance(raw_physics, Mapping):
            updated_physics = _upgrade_legacy_newton_physics_config(raw_physics)

        if (
            not self._robot_overrides
            and not needs_preset_backfill
            and updated_physics is None
        ):
            return None

        updated = _resolve_relative_bundle_paths(
            deepcopy(dict(gym_cfg)), gym_path.parent
        )
        if isinstance(robot_cfg, Mapping) and (
            self._robot_overrides or needs_preset_backfill
        ):
            old_uid = str(robot_cfg.get("uid") or "robot")
            merged_robot = deepcopy(dict(updated.get("robot") or robot_cfg))
            if needs_preset_backfill:
                merged_robot["class_type"] = self._robot_id
                if self._variant is not None and "variant" not in merged_robot:
                    merged_robot["variant"] = self._variant
            if self._robot_overrides:
                merged_robot = _deep_merge_mapping(merged_robot, self._robot_overrides)
            updated["robot"] = merged_robot
            new_uid = str(merged_robot.get("uid") or old_uid)
            if new_uid != old_uid:
                for section in ("sensor", "env"):
                    if section in updated:
                        updated[section] = _rewrite_robot_uid_references(
                            updated[section], old_uid, new_uid
                        )
        if updated_physics is not None:
            updated["physics_config"] = updated_physics
        override_path = temp_dir / "gym_override.json"
        override_path.write_text(
            json.dumps(updated, indent=2, sort_keys=False) + "\n",
            encoding="utf-8",
        )
        return str(override_path)

    def run(
        self,
        *,
        duration: float | None = None,
        control_steps: int | None = None,
        episodes: int | None = None,
        command: Sequence[float] | None = None,
    ) -> PlaygroundResult:
        from embodichain.learning.rl.policy_evaluation import cli as eval_cli

        opts = self._options
        _reject_unsupported_video_recording(
            opts, backend_name="NativeGymPlaygroundSession"
        )
        effective_command = (
            tuple(float(v) for v in command) if command is not None else self._command
        )
        effective_duration = duration if duration is not None else opts.duration
        effective_steps = (
            control_steps if control_steps is not None else opts.control_steps
        )
        effective_episodes = episodes if episodes is not None else opts.episodes
        if (
            opts.web
            and effective_duration is None
            and effective_steps is None
            and effective_episodes is None
        ):
            effective_duration = 20.0

        is_viewer = (opts.viewer and not opts.headless) or opts.web
        # Reference workflows use a step cap per clip and validate their own options.
        if not is_viewer and not self._reference_clip:
            unsupported = [
                flag
                for flag, val in (
                    ("--control-steps", effective_steps),
                    ("--duration", effective_duration),
                    ("--command", effective_command),
                    ("--termination-behavior", opts.termination_behavior),
                )
                if val is not None
            ]
            if unsupported:
                raise ValueError(
                    f"{', '.join(unsupported)} are not supported by headless native "
                    "Gym evaluation (which runs episode-based rollouts via --episodes). "
                    "Use --viewer / --web, or omit --episodes with --num-envs 1 on a "
                    "supported flat-velocity RL run."
                )

        term_behavior: str | None = None
        if is_viewer and opts.termination_behavior is not None:
            term_behavior = (
                "pause"
                if opts.termination_behavior == "stop"
                else opts.termination_behavior
            )

        with tempfile.TemporaryDirectory(prefix="embodichain_playground_") as tmp_dir:
            gym_config_override = self._prepare_gym_config_override(Path(tmp_dir))
            eval_args = argparse.Namespace(
                run=str(self._run_dir) if self._run_dir is not None else None,
                profile=None,
                pretrained=None,
                revision=None,
                checkpoint=(
                    str(self._checkpoint)
                    if self._checkpoint is not None
                    else (
                        str(opts.checkpoint_override)
                        if opts.checkpoint_override is not None
                        else "latest"
                    )
                ),
                config=self._train_config,
                expected_robot=self._robot_id if self._reference_clip else None,
                reference_policy=(
                    self._pretrained_source.get("model_id")
                    if self._reference_clip and self._pretrained_source
                    else None
                ),
                gym_config=gym_config_override,
                resource_root=None,
                episodes=effective_episodes,
                num_envs=opts.num_envs,
                episode_allocation="first_completed",
                control_steps=effective_steps,
                duration=effective_duration,
                command=(
                    list(effective_command) if effective_command is not None else None
                ),
                keymap=opts.keymap if is_viewer else None,
                device=opts.device,
                sim_device=opts.sim_device,
                seed=opts.seed,
                physics_backend=None,
                renderer=opts.renderer,
                gpu_id=opts.gpu_id,
                scene_config=None,
                termination_behavior=term_behavior,
                viewer=is_viewer,
                web=opts.web,
                web_host=opts.web_host,
                web_port=opts.web_port,
                web_fps=opts.extra.get("web_fps"),
                cache_dir=None,
                offline=False,
                output=str(opts.output_dir) if opts.output_dir is not None else None,
            )
            with _asset_access(offline=opts.offline or not opts.auto_prepare):
                report_path = eval_cli.run(eval_args)
            payload = json.loads(report_path.read_text(encoding="utf-8"))
        res = payload if self._reference_clip else payload.get("result", {})
        report_mode = payload.get("mode")
        metrics = {
            k: float(v)
            for k, v in (res.get("metrics") or {}).items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        }
        if self._reference_clip:
            clips = tuple(res["clips"])
            return PlaygroundResult(
                policy_id=self._policy_id,
                robot_id=self._robot_id,
                variant=self._variant,
                mode=_mode_label(opts),
                reason=f"{len(clips)} reference clips evaluated",
                physics_backend=self._physics_backend,
                simulation_time=None,
                simulation_steps=None,
                control_steps=None,
                episodes=clips,
                metrics=metrics,
                report_path=report_path,
            )
        if report_mode == "headless" or "episode_outcomes" in res:
            raw_outcomes = res.get("episode_outcomes")
            ep_tuple: tuple[Mapping[str, Any], ...] = (
                tuple(raw_outcomes) if isinstance(raw_outcomes, list) else ()
            )
            ep_count = res.get("episodes")
            default_reason = (
                f"{ep_count} episodes completed"
                if isinstance(ep_count, int)
                else "completed"
            )
            sim_time = (
                float(res["simulation_time"]) if "simulation_time" in res else None
            )
            sim_steps = (
                int(res["simulation_steps"]) if "simulation_steps" in res else None
            )
            ctrl_steps = int(res["control_steps"]) if "control_steps" in res else None
            return PlaygroundResult(
                policy_id=self._policy_id,
                robot_id=self._robot_id,
                variant=self._variant,
                mode=_mode_label(opts),
                reason=str(res.get("reason", default_reason)),
                physics_backend=self._physics_backend,
                simulation_time=sim_time,
                simulation_steps=sim_steps,
                control_steps=ctrl_steps,
                episodes=ep_tuple,
                metrics=metrics,
                report_path=report_path,
            )

        raw_episodes = res.get("episodes")
        ep_tuple = tuple(raw_episodes) if isinstance(raw_episodes, list) else ()
        return PlaygroundResult(
            policy_id=self._policy_id,
            robot_id=self._robot_id,
            variant=self._variant,
            mode=_mode_label(opts),
            reason=str(res.get("reason", "completed")),
            physics_backend=self._physics_backend,
            simulation_time=(
                float(res["simulation_time"]) if "simulation_time" in res else None
            ),
            simulation_steps=(
                int(res["simulation_steps"]) if "simulation_steps" in res else None
            ),
            control_steps=(
                int(res["control_steps"]) if "control_steps" in res else None
            ),
            episodes=ep_tuple,
            metrics=metrics,
            report_path=report_path,
        )

    def close(self) -> None:
        self._closed = True


class MotionPolicyPlaygroundSession:
    """Playground session delegating to DexSim Motion Policy Kit."""

    def __init__(
        self,
        *,
        composed: ComposedRobotPolicy,
        profile_factory: Callable[[], MotionProfile],
        options: PlaygroundRunOptions,
    ) -> None:
        self._composed = composed
        self._profile_factory = profile_factory
        self._options = options
        self._command = (
            options.command
            if options.command is not None
            else composed.policy_spec.interface.default_command
        )
        self._closed = False

    def __enter__(self) -> MotionPolicyPlaygroundSession:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def reset(self, *, command: Any | None = None) -> None:
        if command is not None:
            self.set_command(command)

    def set_command(self, command: Any) -> None:
        self._command = tuple(float(v) for v in command)

    def step(self) -> Any:
        raise NotImplementedError(
            "MotionPolicyPlaygroundSession executes through run(); use bundle.attach() "
            "for manual per-step loops."
        )

    def run(
        self,
        *,
        duration: float | None = None,
        control_steps: int | None = None,
        episodes: int | None = None,
        command: Sequence[float] | None = None,
    ) -> PlaygroundResult:
        from embodichain.learning.rl.policy_evaluation.bridge import (
            evaluate_motion_profile,
        )

        opts = self._options
        _reject_unsupported_video_recording(
            opts, backend_name="MotionPolicyPlaygroundSession"
        )
        if opts.web:
            raise ValueError(
                f"Policy {self._composed.policy_spec.policy_id!r} uses Motion Policy Kit, "
                "which does not expose --web WebRTC streaming yet. Use native viewer or --headless."
            )
        profile = self._profile_factory()
        effective_command = (
            tuple(float(v) for v in command) if command is not None else self._command
        )
        effective_duration = duration if duration is not None else opts.duration
        effective_steps = (
            control_steps if control_steps is not None else opts.control_steps
        )
        effective_episodes = episodes if episodes is not None else (opts.episodes or 1)
        result = evaluate_motion_profile(
            profile,
            episodes=effective_episodes,
            viewer=opts.viewer and not opts.headless,
            control_steps=effective_steps,
            duration=effective_duration,
            command=effective_command,
            keymap=opts.keymap,
            physics_backend=self._composed.physics_backend,
            simulation_device=opts.sim_device or "cpu",
            renderer=opts.renderer or "hybrid",
            gpu_id=opts.gpu_id,
            termination_behavior=opts.termination_behavior,
            cache_dir=opts.cache_dir,
            offline=opts.offline,
        )
        first = result.episodes[0] if result.episodes else {}
        summary = PlaygroundResult(
            policy_id=self._composed.policy_spec.policy_id,
            robot_id=self._composed.robot_id,
            variant=self._composed.variant,
            mode=_mode_label(opts),
            reason=str(first.get("reason", "completed")),
            physics_backend=str(
                first.get("physics_backend", self._composed.physics_backend)
            ),
            simulation_time=float(result.summary.get("avg_simulation_time", 0.0)),
            simulation_steps=int(first.get("simulation_steps", 0)),
            control_steps=int(first.get("control_steps", 0)),
            episodes=result.episodes,
            metrics={
                k: float(v)
                for k, v in (result.summary.get("metrics") or {}).items()
                if isinstance(v, (int, float))
            },
        )
        return _write_playground_report(opts.output_dir, summary)

    def close(self) -> None:
        self._closed = True


class ScenePlaygroundSession(AbstractContextManager):
    """Run one bounded episode using a provider's own physics loop.

    The rollout receives a control-step limit and owns its World for one call.
    It returns ``control_steps``, ``seconds``, ``reason``, ``metrics`` and any
    scenario-specific measurements to include in the episode report.
    """

    def __init__(
        self,
        composed: ComposedRobotPolicy,
        options: PlaygroundRunOptions,
        rollout: Callable[[int], dict[str, Any]],
    ) -> None:
        _reject_unsupported_video_recording(options, backend_name=type(self).__name__)
        self._composed = composed
        self._options = options
        self._rollout = rollout
        self._closed = False
        if composed.robot_overrides or composed.has_custom_robot_cfg:
            raise ValueError(
                "This policy uses its own scene robot and cannot apply robot overrides."
            )
        if options.web or options.renderer or options.termination_behavior:
            raise ValueError(
                "Use --viewer or --headless with the scene's own renderer and horizon."
            )
        if options.num_envs not in (None, 1):
            raise ValueError("Scene policies require --num-envs 1.")

    def __exit__(self, *args: Any) -> None:
        self.close()

    def close(self) -> None:
        """Prevent further launches from this session."""
        self._closed = True

    def set_command(self, command: Any) -> None:
        """Autonomous scenes take no velocity commands."""
        if command is not None:
            raise ValueError(
                "This policy follows its scene and takes no velocity command."
            )

    def reset(self, *, command: Any | None = None) -> None:
        """Each subsequent run builds a fresh scene."""
        self.set_command(command)

    def step(self) -> None:
        """Single-step access is unavailable for a provider-owned loop."""
        raise NotImplementedError(
            "This scene owns the physics loop. Use run(control_steps=...)."
        )

    def run(
        self,
        *,
        duration: float | None = None,
        control_steps: int | None = None,
        episodes: int | None = None,
        command: Sequence[float] | None = None,
    ) -> PlaygroundResult:
        """Run up to the selected limit or the scenario horizon."""
        if self._closed:
            raise RuntimeError("Playground session closed")
        opts = self._options
        self.set_command(command if command is not None else opts.command)
        if (episodes if episodes is not None else opts.episodes) not in (None, 1):
            raise ValueError("Scene policies run one episode at a time.")
        spec = self._composed.policy_spec
        hz = spec.runtime.control_frequency_hz
        if not spec.interface.default_duration_s:
            raise ValueError("Scene policies require a finite default duration.")
        horizon = round(spec.interface.default_duration_s * hz)
        seconds = duration if duration is not None else opts.duration
        steps = control_steps if control_steps is not None else opts.control_steps
        if seconds is not None:
            if not math.isfinite(seconds) or seconds < 1 / hz or steps is not None:
                raise ValueError(
                    "Use a finite --duration of at least one control step or --control-steps, not both."
                )
            steps = round(seconds * hz)
        if steps is not None and steps < 1:
            raise ValueError("--control-steps must be positive.")
        if (
            opts.viewer
            and sys.platform.startswith("linux")
            and not os.getenv("DISPLAY")
        ):
            raise ValueError(
                "The desktop viewer needs an X display. Use --headless on this host."
            )
        episode = self._rollout(min(steps or horizon, horizon))
        count = episode["control_steps"]
        result = PlaygroundResult(
            policy_id=spec.policy_id,
            robot_id=self._composed.robot_id,
            variant=self._composed.variant,
            mode=_mode_label(opts),
            reason=episode["reason"],
            physics_backend=self._composed.physics_backend,
            simulation_time=episode["seconds"],
            simulation_steps=count * spec.runtime.sim_steps_per_control,
            control_steps=count,
            episodes=(episode,),
            metrics=episode["metrics"],
        )
        return _write_playground_report(opts.output_dir, result)


class SimulationPlaygroundSession:
    """Generic EmbodiChain SimulationManager playground loop for any controller."""

    def __init__(
        self,
        *,
        composed: ComposedRobotPolicy,
        controller: RobotPolicyController,
        options: PlaygroundRunOptions,
        scene_setup: Callable[[Any, Any], None] | None = None,
        physics_config: Mapping[str, Any] | Any | None = None,
    ) -> None:
        self._composed = composed
        self._controller = controller
        self._options = options
        self._scene_setup = scene_setup
        self._physics_config = physics_config
        self._sim: Any | None = None
        self._robot: Any | None = None
        self._command = (
            options.command
            if options.command is not None
            else composed.policy_spec.interface.default_command
        )
        self._closed = False
        self._control_steps = 0

    def __enter__(self) -> SimulationPlaygroundSession:
        self._start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def _start(self) -> None:
        if self._sim is not None:
            return
        from embodichain.lab.sim.sim_manager import SimulationManager

        opts = self._options
        visualization = None
        if opts.web:
            from embodichain.lab.visualization.cli import visualization_cfg_from_args

            if opts.web_host is not None:
                raise ValueError(
                    "WebRTC (--web) does not support overriding web_host; "
                    "configure --web-port and --web-fps instead."
                )
            vis_args = argparse.Namespace(
                web=True,
                viser=False,
                web_port=opts.web_port,
                web_fps=opts.extra.get("web_fps"),
            )
            visualization = visualization_cfg_from_args(vis_args)
        sim_device = (
            "cuda:0" if opts.sim_device == "gpu" else (opts.sim_device or "cpu")
        )
        if opts.sim_device == "gpu":
            sim_device = f"cuda:{opts.gpu_id}"
        sim_cfg = self._composed.build_sim_cfg(
            headless=opts.headless or not opts.viewer,
            renderer=opts.renderer or "hybrid",
            sim_device=sim_device,
            gpu_id=opts.gpu_id,
            visualization=visualization,
            physics_config=self._physics_config,
        )
        sim = SimulationManager(sim_cfg)
        try:
            robot = sim.add_robot(cfg=self._composed.robot_cfg)
            if robot is None:
                raise RuntimeError("Failed to add robot to SimulationManager.")
            if self._scene_setup is not None:
                self._scene_setup(sim, robot)
            sim.prepare()
            if (opts.viewer and not opts.headless) or opts.web:
                sim.open_viewer()
            self._controller.bind(robot, sim=sim)
            self._controller.reset(command=self._command)
        except BaseException as error:
            sim._close_after_failure(error)
            raise
        self._sim = sim
        self._robot = robot

    def reset(self, *, command: Any | None = None) -> None:
        if self._sim is None:
            self._start()
        if command is not None:
            self.set_command(command)
        if self._robot is not None and hasattr(self._robot, "reset"):
            self._robot.reset()
        self._controller.reset(command=self._command)

    def set_command(self, command: Any) -> None:
        self._command = command
        self._controller.set_command(command)

    def step(self) -> PolicyStepResult:
        if self._sim is None:
            self._start()
        result = self._controller.step()
        self._sim.update(step=self._composed.control_timing.sim_steps_per_control)
        self._control_steps += 1
        return result

    def run(
        self,
        *,
        duration: float | None = None,
        control_steps: int | None = None,
        episodes: int | None = None,
        command: Sequence[float] | None = None,
    ) -> PlaygroundResult:
        del episodes
        _reject_unsupported_video_recording(
            self._options, backend_name="SimulationPlaygroundSession"
        )
        if self._sim is None:
            self._start()
        if command is not None:
            self.set_command(tuple(float(v) for v in command))
        opts = self._options
        timing = self._composed.control_timing
        effective_steps = (
            control_steps if control_steps is not None else opts.control_steps
        )
        effective_duration = duration if duration is not None else opts.duration
        if effective_steps is None:
            if effective_duration is not None:
                effective_steps = max(1, math.ceil(effective_duration / timing.step_dt))
            elif opts.headless or not opts.viewer or opts.web:
                default_s = (
                    self._composed.policy_spec.interface.default_duration_s or 5.0
                )
                effective_steps = max(1, math.ceil(default_s / timing.step_dt))

        interactive = opts.viewer and not opts.headless
        reason = "control steps reached"
        steps_run = 0
        while True:
            if effective_steps is not None and steps_run >= effective_steps:
                reason = "control steps reached"
                break
            if interactive and self._sim is not None and not self._sim.is_viewer_open:
                reason = "viewer closed"
                break
            t0 = time.perf_counter()
            step_result = self.step()
            steps_run += 1
            if (
                interactive
                and self._sim is not None
                and hasattr(self._sim, "poll_viewer")
            ):
                self._sim.poll_viewer()
            if step_result.terminated:
                reason = step_result.termination_reason or "terminated"
                if opts.termination_behavior == "auto_reset":
                    self.reset()
                    continue
                break
            if interactive:
                remaining = timing.step_dt - (time.perf_counter() - t0)
                if remaining > 0.0:
                    time.sleep(remaining)

        sim_steps = steps_run * timing.sim_steps_per_control
        summary = PlaygroundResult(
            policy_id=self._composed.policy_spec.policy_id,
            robot_id=self._composed.robot_id,
            variant=self._composed.variant,
            mode=_mode_label(opts),
            reason=reason,
            physics_backend=self._composed.physics_backend,
            simulation_time=sim_steps * timing.physics_dt,
            simulation_steps=sim_steps,
            control_steps=steps_run,
            metrics=self._controller.metrics(),
        )
        return _write_playground_report(opts.output_dir, summary)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._controller.close()
        finally:
            if self._sim is not None:
                sim, self._sim = self._sim, None
                self._robot = None
                sim.close()


def _infer_local_run_metadata(run_dir: Path) -> tuple[str, str, str]:
    """Read robot ID and physics backend from a local train-rl run directory."""
    from embodichain.learning.rl.policy_evaluation.manifest import RunManifest
    from embodichain.utils.utility import load_config

    manifest = RunManifest.load(run_dir)
    gym_path = manifest.configs.get("gym")
    robot_id = "unknown"
    physics = "default"
    if gym_path is not None and gym_path.is_file():
        gym_cfg = load_config(gym_path)
        if isinstance(gym_cfg, Mapping):
            physics = str(gym_cfg.get("physics", "default"))
            robot_block = gym_cfg.get("robot")
            if isinstance(robot_block, Mapping) and robot_block.get("class_type"):
                robot_id = str(robot_block["class_type"])
    return run_dir.name, robot_id, physics


def _validate_local_run_physics(
    run_dir: Path, requested_physics: str | None
) -> tuple[str, str, str]:
    """Read local run metadata and verify ``--physics`` does not switch backends."""
    policy_id, inferred_robot, saved_physics = _infer_local_run_metadata(run_dir)
    if requested_physics is not None and requested_physics != saved_physics:
        raise ValueError(
            f"Local run {run_dir} declares physics backend {saved_physics!r}; "
            f"--physics may confirm the file-owned backend but cannot switch it "
            f"to {requested_physics!r}."
        )
    return policy_id, inferred_robot, saved_physics


def _try_compose_local_run(
    run_dir: Path,
    *,
    robot: str | None,
    variant: str | None,
    robot_overrides: Mapping[str, Any] | None,
    policy_overrides: Mapping[str, Any] | None,
    options: PlaygroundRunOptions,
) -> ComposedRobotPolicy | None:
    """Delegate local-run composition to any registered provider implementing LocalRunResolver."""
    for provider in iter_registered_providers():
        if isinstance(provider, LocalRunResolver):
            composed = provider.compose_local_run(
                run_dir,
                robot=robot,
                variant=variant,
                robot_overrides=robot_overrides,
                policy_overrides=policy_overrides,
                options=options,
            )
            if composed is not None:
                return composed
    return None


def _merge_options(
    base: PlaygroundRunOptions, override: PlaygroundRunOptions | None
) -> PlaygroundRunOptions:
    if override is None:
        return base
    defaults = PlaygroundRunOptions()
    explicit = set(override.explicit_fields)
    updates: dict[str, Any] = {}
    for field_info in fields(base):
        field_name = field_info.name
        if field_name == "explicit_fields":
            continue
        val = getattr(override, field_name)
        if field_name in explicit or val != getattr(defaults, field_name):
            updates[field_name] = deepcopy(val)
    if "extra" in updates and base.extra:
        updates["extra"] = {**dict(base.extra), **dict(updates["extra"])}
    merged_kwargs = {
        field_info.name: deepcopy(getattr(base, field_info.name))
        for field_info in fields(base)
        if field_info.name != "explicit_fields"
    }
    merged_kwargs.update(updates)
    if explicit & {"viewer", "web", "headless"}:
        if override.web:
            merged_kwargs.update(web=True, viewer=True, headless=False)
        elif override.headless:
            merged_kwargs.update(web=False, viewer=False, headless=True)
        elif override.viewer:
            merged_kwargs.update(web=False, viewer=True, headless=False)
    merged_kwargs["explicit_fields"] = tuple(
        sorted(set(base.explicit_fields) | explicit)
    )
    return PlaygroundRunOptions(**merged_kwargs)


def run_playground(
    *,
    robot: str | None = None,
    policy: str | PolicySpec | None = None,
    variant: str | None = None,
    manifest: str | Path | None = None,
    config: str | Path | None = None,
    run_dir: str | Path | None = None,
    robot_overrides: Mapping[str, Any] | None = None,
    policy_overrides: Mapping[str, Any] | None = None,
    options: PlaygroundRunOptions | None = None,
) -> PlaygroundResult:
    """Unified orchestration entry for running any policy in the Playground.

    Supports selection by:
    - ``policy`` ID / :class:`PolicySpec` (auto-resolving its bound robot),
    - ``robot`` ID (auto-selecting the robot's unique/default policy),
    - ``robot`` + ``policy`` (validating compatibility before launch),
    - ``manifest`` (local YAML policy manifest),
    - ``config`` (declarative ``RobotPolicyCfg`` YAML file), or
    - ``run_dir`` (local ``train-rl`` run directory with ``run-manifest.json``).
    """
    if run_dir is not None and any(x is not None for x in (config, manifest, policy)):
        raise ValueError("run_dir cannot be combined with config, manifest, or policy.")
    if config is not None and (manifest is not None or policy is not None):
        raise ValueError("config cannot be combined with manifest or policy.")

    cfg = load_robot_policy_config(config) if config is not None else None
    opts = (
        _merge_options(cfg.to_run_options(), options)
        if cfg is not None
        else options or PlaygroundRunOptions()
    )
    _reject_unsupported_video_recording(opts, backend_name="run_playground")

    # Robot composition may resolve assets even before a session is constructed.
    with _asset_access(offline=opts.offline or not opts.auto_prepare):
        if run_dir is not None:
            resolved_run = Path(run_dir).expanduser().resolve()
            policy_id, inferred_robot, physics = _validate_local_run_physics(
                resolved_run, opts.physics_backend
            )
            composed_local = _try_compose_local_run(
                resolved_run,
                robot=robot,
                variant=variant,
                robot_overrides=robot_overrides,
                policy_overrides=policy_overrides,
                options=opts,
            )
            if composed_local is not None:
                with composed_local.create_playground(opts) as session:
                    return session.run()
            with NativeGymPlaygroundSession(
                policy_id=policy_id,
                robot_id=robot or inferred_robot,
                variant=variant,
                physics_backend=physics,
                run_dir=resolved_run,
                options=opts,
                robot_overrides=robot_overrides,
            ) as session:
                return session.run()

        if cfg is not None:
            composed = _compose_config(
                cfg,
                robot_overrides=robot_overrides,
                policy_overrides=policy_overrides,
                physics_backend=opts.physics_backend,
                # The YAML scenario is a default for policy_overrides.
                scenario=options.scenario if options is not None else None,
                cache_dir=opts.cache_dir,
            )
        else:
            selected_policy: str | PolicySpec | None = policy
            if manifest is not None:
                if policy is not None:
                    raise ValueError("manifest and policy are mutually exclusive.")
                selected_policy = load_policy_manifest(manifest)

            effective_robot = robot
            if effective_robot is None:
                if isinstance(selected_policy, PolicySpec):
                    effective_robot = selected_policy.robot.robot_id
                elif isinstance(selected_policy, str):
                    effective_robot = get_policy_spec(selected_policy).robot.robot_id
                else:
                    raise ValueError(
                        "Specify a policy ID, --robot, --config, --manifest, or --run."
                    )

            composed = compose_robot_policy(
                effective_robot,
                selected_policy,
                variant=variant,
                scenario=opts.scenario,
                physics_backend=opts.physics_backend,
                robot_overrides=robot_overrides,
                policy_overrides=policy_overrides,
                cache_dir=opts.cache_dir,
            )

        with composed.create_playground(opts) as session:
            return session.run()
