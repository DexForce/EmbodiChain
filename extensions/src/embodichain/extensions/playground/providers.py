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

from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

from embodichain.extensions.models.policy._providers.motion_policy import (
    MotionPolicyProvider,
)

from embodichain.lab.policy.playground import ScenePlaygroundSession
from embodichain.lab.policy.provider import (
    ArtifactStatus,
    PlaygroundRunOptions,
    PreparedArtifacts,
)
from embodichain.policy_registry import PolicySpec

if TYPE_CHECKING:
    from embodichain.lab.policy.composition import ComposedRobotPolicy

__all__: list[str] = []


_DEFAULT_ROOT = Path.home() / ".cache/embodichain/policies"


def _check_inference_device(options: PlaygroundRunOptions) -> None:
    if options.device not in (None, "cpu"):
        raise ValueError(
            "These ONNX policies use CPU inference. Select physics with --sim-device."
        )


class MicroDuckProvider(MotionPolicyProvider):
    """Bind each release to its own scene, motors, reset and fallback actor."""

    def _root(self, cache_dir: Path) -> Path:
        from .scenarios.microduck._runtime import DEFAULT_CACHE

        if cache_dir == _DEFAULT_ROOT and (DEFAULT_CACHE / "models").is_dir():
            return DEFAULT_CACHE
        return cache_dir / "microduck"

    def artifact_status(self, spec: PolicySpec, *, cache_dir: Path) -> ArtifactStatus:
        root = self._root(cache_dir)
        try:
            prepared = self.prepare(spec, cache_dir=cache_dir, offline=True)
        except (OSError, ValueError) as error:
            return ArtifactStatus(False, root, missing=(str(error),))
        if "actor" not in prepared.paths:
            return ArtifactStatus(
                False, root, missing=("--checkpoint",), paths=prepared.paths
            )
        return ArtifactStatus(True, root, paths=prepared.paths)

    playground_artifact_status = artifact_status

    def prepare(
        self,
        spec: PolicySpec,
        *,
        cache_dir: Path,
        revision: str | None = None,
        offline: bool = False,
    ) -> PreparedArtifacts:
        return self.prepare_playground(
            spec,
            cache_dir=cache_dir,
            options=PlaygroundRunOptions(
                headless=True, revision=revision, offline=offline
            ),
        )

    def prepare_playground(
        self, spec: PolicySpec, *, cache_dir: Path, options: PlaygroundRunOptions
    ) -> PreparedArtifacts:
        from .scenarios.microduck._runtime import REPLAYS, resolve_inputs

        _check_inference_device(options)
        if options.revision is not None:
            raise ValueError(
                "MicroDuck models and scene sources use separate pinned revisions."
            )
        if options.sim_device not in (None, "cpu"):
            raise ValueError("MicroDuck scenes use DexUni CPU physics.")
        name = spec.provider_config["replay_id"]
        root = self._root(cache_dir)
        seed = options.seed if options.seed is not None else REPLAYS[name].seed
        prepare = options.auto_prepare and not options.offline
        paths = resolve_inputs(
            name,
            root,
            seed=seed,
            prepare=prepare,
            checkpoint=options.checkpoint_override,
        )
        if options.viewer:
            from .presentations.motion_lab._assets import DEFAULT_CACHE, resources

            venue = (
                DEFAULT_CACHE if cache_dir == _DEFAULT_ROOT else root / "motion-lab-v1"
            )
            paths["venue"] = resources(venue, prepare=prepare)
        return PreparedArtifacts(root, paths, metadata={"seed": seed})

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
    ) -> ScenePlaygroundSession:
        from .scenarios.microduck._runtime import run_scene

        name = composed.policy_spec.provider_config["replay_id"]
        if composed.policy_overrides:
            raise ValueError(
                "MicroDuck uses the scene parameters of its selected release."
            )
        if "actor" not in artifacts.paths:
            raise ValueError(f"microduck-{name} requires --checkpoint.")
        return ScenePlaygroundSession(
            composed,
            options,
            lambda steps: run_scene(
                name,
                artifacts.paths,
                seed=artifacts.metadata["seed"],
                steps=steps,
                viewer=options.viewer,
            ),
        )


class PartyMimicProvider(MotionPolicyProvider):
    """Reuse the sparse5 actor and provide the loaded carrying scenes for Playground."""

    def _scene_root(self, cache_dir: Path) -> Path:
        from .scenarios.partymimic._assets import _CACHE

        return _CACHE if cache_dir == _DEFAULT_ROOT else cache_dir / "partymimic"

    def playground_artifact_status(
        self, spec: PolicySpec, *, cache_dir: Path
    ) -> ArtifactStatus:
        from .scenarios.partymimic._assets import scene_paths

        status = self.artifact_status(spec, cache_dir=cache_dir)
        paths = scene_paths(self._scene_root(cache_dir))
        missing = status.missing + tuple(
            key for key, path in paths.items() if not path.is_file()
        )
        return ArtifactStatus(
            not missing, status.cache_dir, missing, {**status.paths, **paths}
        )

    def prepare_playground(
        self, spec: PolicySpec, *, cache_dir: Path, options: PlaygroundRunOptions
    ) -> PreparedArtifacts:
        from .scenarios.partymimic._assets import prepare_scene

        _check_inference_device(options)
        if options.checkpoint_override is not None:
            raise ValueError(
                "PartyMimic needs a matched ONNX/YAML pair. Use the pinned deployment."
            )
        if options.seed is not None:
            raise ValueError(
                "PartyMimic carrying scenes have deterministic initial conditions."
            )
        offline = options.offline or not options.auto_prepare
        prepared = self.prepare(
            spec, cache_dir=cache_dir, revision=options.revision, offline=offline
        )
        paths = prepare_scene(self._scene_root(cache_dir), offline=offline)
        return PreparedArtifacts(
            prepared.cache_dir, {**prepared.paths, **paths}, prepared.metadata
        )

    def create_playground_session(
        self,
        composed: ComposedRobotPolicy,
        *,
        artifacts: PreparedArtifacts,
        options: PlaygroundRunOptions,
    ) -> ScenePlaygroundSession:
        spec = composed.policy_spec
        scenario = options.scenario or spec.interface.default_scenario
        overrides = composed.policy_overrides
        unloaded = overrides.get("unloaded", False)
        if set(overrides) - {"unloaded"} or not isinstance(unloaded, bool):
            raise ValueError(
                "The RP1 Playground accepts only a boolean 'unloaded' policy parameter."
            )

        def rollout(steps: int) -> dict[str, Any]:
            import torch
            from embodichain.extensions.models.policy.partymimic import PartyMimicPolicy

            from .scenarios.partymimic._rollout import run_scene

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

        return ScenePlaygroundSession(composed, options, rollout)
