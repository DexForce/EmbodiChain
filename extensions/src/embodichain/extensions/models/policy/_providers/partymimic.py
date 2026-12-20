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

"""Provider for RoboParty RP1 PartyMimic sparse5 ONNX policy."""

from __future__ import annotations

import importlib.util
from collections.abc import Mapping
from hashlib import file_digest
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.spatial.transform import Rotation

from embodichain.lab.policy.controller import (
    MotionPolicyAdapterController,
    RobotPolicyController,
)
from embodichain.lab.policy.playground import (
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

__all__ = ["PartyMimicProvider"]

_HUB_REPO = "DexForceAI/embodichain_model"
_HUB_REVISION = "0a5bf9a5ad1e89061bf68d25d769407f79ca5492"
_HUB_SUBPATH = "policies/rp1-partymimic-sparse5"
_FILES: dict[str, str] = {
    "rp1_sparse5.onnx": "aa30fd54a1a2601aa9e4c9b6e81fb4700cac2810a00f5e133c1710c8f2213688",
    "rp1_sparse5.yaml": "5ac442ce2ec67ad323d91afbdc4f0fc2b684c432b962669ed31173a1da21cc26",
}


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


class _StandalonePartyMimicAdapter:
    """Drive RP1 with PartyMimicPolicy using an optional clip or nominal standing reference."""

    def __init__(
        self,
        actor_path: Path,
        *,
        clip_path: Path | None = None,
        scenario: str = "walk",
    ) -> None:
        from embodichain.extensions.models.policy.partymimic import PartyMimicPolicy

        self.actor = PartyMimicPolicy.from_onnx(actor_path)
        self.scenario = scenario
        self.clip_poses: np.ndarray | None = None
        try:
            if clip_path is not None and clip_path.is_file():
                with np.load(clip_path) as data:
                    self.clip_poses = np.asarray(data["poses"], dtype=np.float32)
        except Exception:
            self.actor.close()
            raise
        self.order: np.ndarray | None = None
        self.index = 0
        self._default_reference: np.ndarray | None = None

    def setup(self, context: Any) -> None:
        if context.robot is None:
            raise ValueError("PartyMimic requires a bound robot in PolicyContext.")
        self.order = self.actor.joint_indices(context.robot.joint_names)

    def _build_default_reference(self, root_pose: np.ndarray) -> np.ndarray:
        """Synthesize a nominal forward-walk or standing 6-keypoint reference window."""
        frames = 400
        poses = np.zeros((frames, 6, 7), dtype=np.float32)
        root_pos = np.asarray(root_pose[:3, 3], dtype=np.float32)
        root_quat = (
            Rotation.from_matrix(np.asarray(root_pose[:3, :3], dtype=np.float64))
            .as_quat()
            .astype(np.float32)
        )
        offsets = np.asarray(
            (
                (0.0, 0.0, 0.0),
                (0.0, 0.0, 0.52),
                (0.18, 0.22, 0.12),
                (0.18, -0.22, 0.12),
                (0.0, 0.10, -root_pos[2] + 0.05),
                (0.0, -0.10, -root_pos[2] + 0.05),
            ),
            dtype=np.float32,
        )
        vx = 0.45 if self.scenario == "walk" else 0.25
        for idx in range(frames):
            shift = np.asarray((vx * idx * 0.02, 0.0, 0.0), dtype=np.float32)
            poses[idx, :, :3] = root_pos[None] + offsets + shift[None]
            poses[idx, :, 3:] = root_quat[None]
        return poses

    def _state(self, frame: Any) -> Any:
        from embodichain.extensions.models.policy.partymimic import PartyMimicState

        robot = frame.robot_state
        quat = Rotation.from_matrix(
            np.asarray(robot.root_pose[:3, :3], dtype=np.float64)
        ).as_quat()
        return PartyMimicState(
            joint_position=robot.qpos[self.order],
            joint_velocity=robot.qvel[self.order],
            root_quaternion=quat,
            root_angular_velocity=robot.root_velocity[3:],
        )

    def reset(self, frame: Any) -> None:
        from embodichain.extensions.models.policy.partymimic import sparse5_window

        self.index = 0
        if self.clip_poses is None:
            self._default_reference = self._build_default_reference(
                frame.robot_state.root_pose
            )
        ref = (
            self.clip_poses if self.clip_poses is not None else self._default_reference
        )
        assert ref is not None
        self.actor.reset(self._state(frame), sparse5_window(ref, 0))

    def infer(self, frame: Any) -> Any:
        from dexsim.kit.motion_policy import JointCommand, PolicyOutput

        from embodichain.extensions.models.policy.partymimic import sparse5_window

        ref = (
            self.clip_poses if self.clip_poses is not None else self._default_reference
        )
        assert ref is not None
        if self.index >= len(ref) - 1:
            return PolicyOutput(None, termination_reason="reference complete")
        target = self.actor.step(self._state(frame), sparse5_window(ref, self.index))
        self.index += 1
        return PolicyOutput(JointCommand(self.actor.joint_names, position=target))

    def metrics(self) -> dict[str, float]:
        return {"commands": float(self.index)}

    def close(self) -> None:
        """Release the owned PartyMimic actor executor."""
        self.actor.close()


class PartyMimicProvider:
    """Serve RoboParty RP1 PartyMimic sparse5 ONNX across App, Playground, and DexPilot."""

    def check_dependencies(self, spec: PolicySpec) -> tuple[str, ...]:
        del spec
        if importlib.util.find_spec("onnxruntime") is None:
            return (
                "Missing onnxruntime; install with: pip install 'embodichain[policy-deploy]'",
            )
        return ()

    def _target_dir(self, spec: PolicySpec, cache_dir: Path) -> Path:
        subdir = spec.artifacts.cache_subdir or spec.policy_id
        return cache_dir / subdir

    def artifact_status(self, spec: PolicySpec, *, cache_dir: Path) -> ArtifactStatus:
        target = self._target_dir(spec, cache_dir)
        missing = tuple(name for name in _FILES if not (target / name).is_file())
        paths = (
            {
                "actor": target / "rp1_sparse5.onnx",
                "deployment_yaml": target / "rp1_sparse5.yaml",
            }
            if not missing
            else {}
        )
        return ArtifactStatus(
            ready=not missing,
            cache_dir=target,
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
        from huggingface_hub import hf_hub_download

        target = self._target_dir(spec, cache_dir)
        target.mkdir(parents=True, exist_ok=True)
        repo = str(spec.provider_config.get("hub_repo", _HUB_REPO))
        rev = revision or str(spec.provider_config.get("hub_revision", _HUB_REVISION))
        subpath = str(spec.provider_config.get("subpath", _HUB_SUBPATH))

        for name, expected_sha in _FILES.items():
            dest = target / name
            if not (dest.is_file() and _sha256(dest) == expected_sha):
                if offline:
                    raise FileNotFoundError(
                        f"Missing cached RP1 PartyMimic file {dest} in --offline mode."
                    )
                downloaded = Path(
                    hf_hub_download(
                        repo_id=repo,
                        filename=f"{subpath}/{name}",
                        revision=rev,
                        endpoint="https://huggingface.co",
                    )
                )
                tmp = target / f".{name}.tmp"
                tmp.write_bytes(downloaded.read_bytes())
                if _sha256(tmp) != expected_sha:
                    tmp.unlink(missing_ok=True)
                    raise RuntimeError(f"SHA-256 mismatch for {name}.")
                tmp.replace(dest)

        return PreparedArtifacts(
            cache_dir=target,
            paths={
                "actor": target / "rp1_sparse5.onnx",
                "deployment_yaml": target / "rp1_sparse5.yaml",
            },
            metadata={"repo_id": repo, "revision": rev},
        )

    def build_session_capability(
        self,
        composed: ComposedRobotPolicy,
        *,
        artifacts: PreparedArtifacts,
        device: str = "cpu",
        output_dir: Path | None = None,
    ) -> SessionCapabilitySpec:
        del device, output_dir
        spec = composed.policy_spec
        clip_raw = composed.policy_overrides.get(
            "reference_clip"
        ) or artifacts.paths.get("reference_clip")
        mjcf_raw = composed.policy_overrides.get(
            "reference_mjcf"
        ) or artifacts.paths.get("reference_mjcf")
        missing_names = [
            name
            for name, value in (
                ("reference_clip", clip_raw),
                ("reference_mjcf", mjcf_raw),
            )
            if value is None
        ]
        if missing_names:
            raise ValueError(
                "RP1ClipAdapter requires both reference_clip and reference_mjcf "
                f"(missing: {', '.join(missing_names)}). Supply them via "
                "policy_overrides or prepare the 'rp1_loaded_step_up' capability."
            )
        clip_path = Path(clip_raw).expanduser().resolve()
        mjcf_path = Path(mjcf_raw).expanduser().resolve()
        for name, path in (
            ("reference_clip", clip_path),
            ("reference_mjcf", mjcf_path),
        ):
            if not path.is_file():
                raise FileNotFoundError(
                    f"RP1ClipAdapter {name} file does not exist: {path}"
                )
        resources = {
            "reference_clip": str(clip_path),
            "reference_mjcf": str(mjcf_path),
        }
        capability = {
            "schema_version": 1,
            "id": spec.policy_id,
            "robot_id": spec.robot.robot_id,
            "variants": list(spec.robot.variants or ()),
            "family": spec.family,
            "execution_mode": spec.interface.execution_mode,
            "default_duration_s": spec.interface.default_duration_s,
            "description": spec.description,
            "entrypoint": "embodichain.lab.sim.dexsim_session.rp1:RP1ClipAdapter",
            "roles": dict(spec.interface.roles),
            "timing": {
                "physics_dt": composed.control_timing.physics_dt,
                "sim_steps_per_control": composed.control_timing.sim_steps_per_control,
            },
            "models": {"actor": str(artifacts.paths["actor"])},
            "resources": resources,
            "config": {"crate": "$crate", "platform": "$platform"},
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
        del device
        overrides = dict(config_overrides or {})
        actor_path = Path(overrides.get("checkpoint", artifacts.paths["actor"]))
        clip_raw = overrides.get("reference_clip")
        clip_path = None if clip_raw is None else Path(clip_raw)
        scenario = str(
            overrides.get(
                "scenario",
                composed.policy_spec.interface.default_scenario or "walk",
            )
        )
        adapter = _StandalonePartyMimicAdapter(
            actor_path, clip_path=clip_path, scenario=scenario
        )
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
        overrides: dict[str, Any] = {}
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
