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

"""Playground providers for finite policies with authored, task-specific scenes."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, ExitStack
import math
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

from embodichain.lab.policy.playground import PlaygroundResult, _write_playground_report
from embodichain.lab.policy.provider import (
    ArtifactStatus,
    PlaygroundRunOptions,
    PreparedArtifacts,
)
from embodichain.policy_registry import PolicySpec
from .motion_policy import MotionPolicyProvider

if TYPE_CHECKING:
    from embodichain.lab.policy.composition import ComposedRobotPolicy

__all__: list[str] = []


class _SceneSession(AbstractContextManager):
    """Run one release episode per call. Each rollout owns and closes its World."""

    def __init__(
        self,
        composed: ComposedRobotPolicy,
        options: PlaygroundRunOptions,
        rollout: Callable[[int], dict[str, Any]],
    ) -> None:
        self.composed = composed
        self.options = options
        self.rollout = rollout
        self.closed = False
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
        if options.device not in (None, "cpu"):
            raise ValueError(
                "These ONNX policies use CPU inference. Select physics with --sim-device."
            )

    def __exit__(self, *args: Any) -> None:
        self.close()

    def close(self) -> None:
        self.closed = True

    def set_command(self, command: Any) -> None:
        if command is not None:
            raise ValueError(
                "This policy follows its scene and takes no velocity command."
            )

    def reset(self, *, command: Any | None = None) -> None:
        self.set_command(command)

    def step(self) -> None:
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
        if self.closed:
            raise RuntimeError("Playground session closed")
        opts = self.options
        self.set_command(command if command is not None else opts.command)
        if (episodes if episodes is not None else opts.episodes) not in (None, 1):
            raise ValueError("Scene policies run one episode at a time.")
        spec = self.composed.policy_spec
        hz = spec.runtime.control_frequency_hz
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
        episode = self.rollout(min(steps or horizon, horizon))
        count = episode["control_steps"]
        result = PlaygroundResult(
            policy_id=spec.policy_id,
            robot_id=self.composed.robot_id,
            variant=self.composed.variant,
            mode="viewer" if opts.viewer else "headless",
            reason=episode["reason"],
            physics_backend=self.composed.physics_backend,
            simulation_time=episode["seconds"],
            simulation_steps=count * spec.runtime.sim_steps_per_control,
            control_steps=count,
            episodes=(episode,),
            metrics=episode["metrics"],
        )
        return _write_playground_report(opts.output_dir, result)


class MicroDuckProvider(MotionPolicyProvider):
    """Use the original reset, props, motors, fallback policy and simulator for each actor."""

    def _root(self, cache_dir: Path) -> Path:
        from .._microduck._runtime import DEFAULT_CACHE

        if (
            cache_dir == Path.home() / ".cache/embodichain/policies"
            and (DEFAULT_CACHE / "models").is_dir()
        ):
            return DEFAULT_CACHE
        return cache_dir / "microduck"

    def artifact_status(self, spec: PolicySpec, *, cache_dir: Path) -> ArtifactStatus:
        from .._microduck._runtime import REPLAYS, resolve_inputs

        root = self._root(cache_dir)
        name = spec.provider_config["replay_id"]
        try:
            paths = resolve_inputs(name, root, seed=REPLAYS[name].seed, prepare=False)
        except (OSError, ValueError) as error:
            return ArtifactStatus(False, root, missing=(str(error),))
        return ArtifactStatus(True, root, paths=paths)

    def prepare(
        self,
        spec: PolicySpec,
        *,
        cache_dir: Path,
        revision: str | None = None,
        offline: bool = False,
    ) -> PreparedArtifacts:
        from .._microduck._runtime import REPLAYS, resolve_inputs

        if revision is not None:
            raise ValueError(
                "MicroDuck models and scene sources use separate pinned revisions."
            )
        name = spec.provider_config["replay_id"]
        root = self._root(cache_dir)
        paths = resolve_inputs(name, root, seed=REPLAYS[name].seed, prepare=not offline)
        return PreparedArtifacts(root, paths)

    def build_session_capability(self, *args: Any, **kwargs: Any) -> None:
        raise ValueError("MicroDuck requires its complete Playground scene.")

    def create_controller(self, *args: Any, **kwargs: Any) -> None:
        raise ValueError("MicroDuck requires its complete Playground scene.")

    def create_playground_session(
        self,
        composed: ComposedRobotPolicy,
        *,
        artifacts: PreparedArtifacts,
        options: PlaygroundRunOptions,
    ) -> _SceneSession:
        from .._microduck._catalog import REPLAYS, fixture_path, require_download
        from .._microduck._runtime import run_scene

        name = composed.policy_spec.provider_config["replay_id"]
        replay = REPLAYS[name]
        if composed.policy_overrides:
            raise ValueError(
                "MicroDuck uses the scene parameters of its selected release."
            )
        if options.sim_device not in (None, "cpu"):
            raise ValueError("MicroDuck scenes use DexUni CPU physics.")
        seed = options.seed if options.seed is not None else replay.seed
        paths = dict(artifacts.paths)
        if options.checkpoint_override:
            paths["actor"] = require_download(
                options.checkpoint_override.expanduser(), replay.sha256
            )
        if "actor" not in paths:
            raise ValueError(f"microduck-{name} requires --checkpoint.")
        if replay.group == "community" and seed != replay.seed:
            paths["fixture"] = fixture_path(
                name,
                paths["source"],
                artifacts.cache_dir,
                replay.seconds,
                seed,
                prepare=options.auto_prepare and not options.offline,
            )
        if options.viewer:
            from .._microduck._assets import DEFAULT_CACHE, resources

            root = options.cache_dir or composed.cache_dir
            venue_cache = (
                DEFAULT_CACHE
                if root == Path.home() / ".cache/embodichain/policies"
                else artifacts.cache_dir / "motion-lab-v1"
            )
            paths["venue"] = resources(
                venue_cache, prepare=options.auto_prepare and not options.offline
            )
        return _SceneSession(
            composed,
            options,
            lambda steps: run_scene(
                name, paths, seed=seed, steps=steps, viewer=options.viewer
            ),
        )


class PartyMimicProvider(MotionPolicyProvider):
    """Reuse the sparse5 actor and provide the loaded carrying scenes for Playground."""

    def _scene_root(self, cache_dir: Path) -> Path:
        from .._partymimic import _assets as assets

        return (
            assets._CACHE
            if cache_dir == Path.home() / ".cache/embodichain/policies"
            else cache_dir / "partymimic"
        )

    def _scene_paths(self, cache_dir: Path) -> dict[str, Path]:
        from .._partymimic import _assets as assets

        root = self._scene_root(cache_dir)
        robot = root / "upstream" / assets._ROBOT_DIR
        return {
            "robot_xml": robot / assets._XML,
            "torso": robot / assets._TORSO_MESH,
            "converter": root / "converter/bin/python",
        }

    def artifact_status(self, spec: PolicySpec, *, cache_dir: Path) -> ArtifactStatus:
        status = super().artifact_status(spec, cache_dir=cache_dir)
        paths = self._scene_paths(cache_dir)
        missing = status.missing + tuple(
            key for key, path in paths.items() if not path.is_file()
        )
        return ArtifactStatus(
            not missing, status.cache_dir, missing, {**status.paths, **paths}
        )

    def prepare(
        self,
        spec: PolicySpec,
        *,
        cache_dir: Path,
        revision: str | None = None,
        offline: bool = False,
    ) -> PreparedArtifacts:
        from .._partymimic import _assets as assets
        from embodichain.data.dataset import _dataset_download_lock

        prepared = super().prepare(
            spec, cache_dir=cache_dir, revision=revision, offline=offline
        )
        paths = self._scene_paths(cache_dir)
        root = self._scene_root(cache_dir)
        with _dataset_download_lock(str(root), "partymimic"):
            if not offline:
                if not paths["robot_xml"].is_file():
                    upstream = root / "upstream"
                    assets._upstream(upstream)
                    assets._robot(upstream)
                assets._repair_torso(paths["robot_xml"].parent)
                if not paths["converter"].is_file():
                    assets._converter(root)
            for key, path in paths.items():
                if not path.is_file():
                    raise FileNotFoundError(f"Missing RP1 scene resource {key}: {path}")
            if assets._sha256(paths["torso"]) != assets._TORSO_SHA256:
                raise ValueError("The cached RP1 torso does not match the pinned mesh.")
        return PreparedArtifacts(
            prepared.cache_dir, {**prepared.paths, **paths}, prepared.metadata
        )

    def create_playground_session(
        self,
        composed: ComposedRobotPolicy,
        *,
        artifacts: PreparedArtifacts,
        options: PlaygroundRunOptions,
    ) -> _SceneSession:
        spec = composed.policy_spec
        scenario = options.scenario or spec.interface.default_scenario
        if options.checkpoint_override is not None:
            raise ValueError(
                "PartyMimic needs a matched ONNX/YAML pair. Use the pinned deployment."
            )
        if options.seed is not None:
            raise ValueError(
                "PartyMimic carrying scenes have deterministic initial conditions."
            )
        overrides = composed.policy_overrides
        unloaded = overrides.get("unloaded", False)
        if set(overrides) - {"unloaded"} or not isinstance(unloaded, bool):
            raise ValueError(
                "The RP1 Playground accepts only a boolean 'unloaded' policy parameter."
            )

        def rollout(steps: int) -> dict[str, Any]:
            import torch
            from embodichain.lab.sim import SimulationManager
            from ..partymimic import PartyMimicPolicy
            from .._partymimic._rollout import run_scene

            device = options.sim_device or (
                f"cuda:{options.gpu_id}" if torch.cuda.is_available() else "cpu"
            )
            if torch.device(device).type not in {"cpu", "cuda"}:
                raise ValueError("Choose cpu or cuda for RP1 --sim-device.")
            with ExitStack() as stack:
                directory = options.output_dir or Path(
                    stack.enter_context(TemporaryDirectory(prefix="rp1-"))
                )
                policy = PartyMimicPolicy.from_onnx(artifacts.paths["actor"])
                stack.callback(policy.close)
                stack.callback(SimulationManager.flush_cleanup_queue)
                episode = run_scene(
                    scenario,
                    policy,
                    output_dir=directory.resolve(),
                    robot_xml=artifacts.paths["robot_xml"],
                    converter_python=artifacts.paths["converter"],
                    device=device,
                    solver="mujoco_warp" if device == "cpu" else "dexuni",
                    unloaded=unloaded,
                    viewer=options.viewer,
                    control_steps=steps,
                )
                if options.output_dir is None:
                    episode.pop("scene")
            episode["seconds"] = episode["duration_s"]
            episode["reason"] = (
                "viewer closed"
                if episode["control_steps"] < steps
                else (
                    "control steps reached"
                    if not episode["complete_reference"]
                    else "reference completed" if episode["passed"] else "task failed"
                )
            )
            episode["metrics"] = {
                key: value
                for key, value in episode.items()
                if isinstance(value, (int, float))
            }
            return episode

        return _SceneSession(composed, options, rollout)
