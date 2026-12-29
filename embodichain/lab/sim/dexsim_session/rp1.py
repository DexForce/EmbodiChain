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

"""PartyMimic carrying on an existing DexUni articulation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from dexsim.kit.motion_policy.types import (
    AdapterRequest,
    EvaluationFrame,
    JointCommand,
    PolicyContext,
    PolicyOutput,
)

if TYPE_CHECKING:
    from embodichain.extensions.models.policy.partymimic import PartyMimicState

__all__ = ["RP1ClipAdapter"]


class RP1ClipAdapter:
    """Carry a payload welded to both wrists along an RP1 sparse5 reference clip.

    Supply models.actor (ONNX with adjacent deployment YAML),
    resources.reference_clip (as written by
    ``examples/learning/partymimic/export_clip.py``) and resources.reference_mjcf.
    Set config.crate and config.platform to the existing rigid body paths. Start
    in the clip's initial stance with both wrist welds enabled, at 5 ms per
    physics step and four steps per policy update, and advance four physics
    steps per clip frame.
    """

    def __init__(self, request: AdapterRequest) -> None:
        from embodichain.extensions.models.policy.partymimic import PartyMimicPolicy
        from embodichain.extensions.models.policy._partymimic_mirror import (
            CONTROL_DT,
            SagittalMirror,
        )

        self.actor = PartyMimicPolicy.from_onnx(request.models["actor"])
        with np.load(request.resources["reference_clip"]) as data:
            self.clip = {name: data[name] for name in data.files}
        if int(self.clip["version"]) != 1 or str(self.clip["frame"]) != "mirrored":
            raise ValueError("Expected a version 1 clip in the mirrored policy frame")
        if (
            tuple(self.clip["keypoint_names"]) != tuple(self.actor.keypoint_names)
            or tuple(self.clip["joint_names"]) != tuple(self.actor.joint_names)
            or not np.isclose(self.clip["control_dt"], CONTROL_DT)
        ):
            raise ValueError(
                "Reference clip does not match the actor's order or period"
            )
        self.poses = self.clip["poses"]
        model = mujoco.MjModel.from_xml_path(str(request.resources["reference_mjcf"]))
        self.mirror = SagittalMirror(model, self.actor.joint_names)
        self.crate = str(request.config["crate"])
        self.platform = str(request.config["platform"])
        self.index = 0
        self._terminated = False

    def setup(self, context: PolicyContext) -> None:
        """Resolve measured joint order and require the trained control period."""
        from embodichain.extensions.models.policy._partymimic_mirror import PHYSICS_DT

        if (
            context.robot is None
            or not np.isclose(context.physics_dt, PHYSICS_DT)
            or context.sim_steps_per_control != 4
        ):
            raise ValueError(
                "RP1 step-up requires a bound robot on the 5 ms / 20 ms grid"
            )
        self.order = self.actor.joint_indices(context.robot.joint_names)

    def _state(self, frame: EvaluationFrame) -> PartyMimicState:
        from embodichain.extensions.models.policy.partymimic import PartyMimicState

        robot = frame.robot_state
        if robot is None:
            raise ValueError("RP1 requires measured articulation state")
        return self.mirror.state(
            PartyMimicState(
                robot.qpos[self.order],
                robot.qvel[self.order],
                Rotation.from_matrix(robot.root_pose[:3, :3].copy()).as_quat(),
                robot.root_velocity[3:],
            )
        )

    def bind(self, scene: Any) -> None:
        """Require the populated carrying scene: payload, step and wrist welds."""
        if (
            scene is None
            or (scene.get_solver_diagnostics() or {}).get("solver_type") != "dexuni"
        ):
            raise ValueError("Expected a finalized DexUni Scene")
        crate, platform = (
            scene.get_object(path) for path in (self.crate, self.platform)
        )
        if not np.isclose(crate.object_desc.physics.mass, self.clip["payload_kg"]):
            raise ValueError("Unexpected payload mass")
        colliders = platform.object_desc.collisions
        if (
            len(colliders) != 1
            or colliders[0].geometry_type.value != "cube"
            or platform.get_actor_type().name.lower() != "static"
        ):
            raise ValueError("Expected a static box platform")
        pose = platform.get_world_pose() @ colliders[0].local_transform
        height = np.abs(pose[2, :3]) @ np.asarray(colliders[0].size)
        step = float(self.clip["platform_size"][2])
        if not np.isclose(height, step, atol=0.002) or not np.isclose(
            pose[2, 3] + height / 2, step, atol=0.002
        ):
            raise ValueError(f"Expected the {step:.2f} m step")
        pairs = [
            (weld["body1"], weld["body2"])
            for weld in scene.get_weld_constraints()
            if weld["enabled"]
        ]
        crate_name = crate.object_desc.name
        for wrist in self.actor.keypoint_names[2:4]:
            if not any(
                (a.endswith(wrist) and b.endswith(crate_name))
                or (b.endswith(wrist) and a.endswith(crate_name))
                for a, b in pairs
            ):
                raise ValueError(f"Missing wrist-to-payload weld for {wrist}")

    def reset(self, frame: EvaluationFrame) -> None:
        """Start the reference from the carrying stance."""
        robot = frame.robot_state
        if (
            robot is None
            or np.linalg.norm(robot.root_pose[:3, 3] - self.clip["initial_root"]) > 0.05
            or np.max(np.abs(robot.qpos[self.order] - self.clip["initial_joints"]))
            > 0.15
        ):
            raise ValueError("RP1 must start in its carrying stance")
        self.index = 0
        self._terminated = False
        from embodichain.extensions.models.policy.partymimic import sparse5_window

        self.actor.reset(self._state(frame), sparse5_window(self.poses, 0))

    def infer(self, frame: EvaluationFrame) -> PolicyOutput:
        """Produce the next named position target on the shared World clock."""
        if self.index >= len(self.poses) - 1:
            self._terminated = True
            return PolicyOutput(None, termination_reason="reference complete")
        from embodichain.extensions.models.policy.partymimic import sparse5_window

        target = self.actor.step(
            self._state(frame), sparse5_window(self.poses, self.index)
        )
        self.index += 1
        return PolicyOutput(
            JointCommand(self.actor.joint_names, position=self.mirror.joints(target))
        )

    def busy(self) -> bool:
        """Return True until the reference clip has emitted its completion signal."""
        return not getattr(self, "_terminated", False)

    def report(self) -> dict[str, Any]:
        """Report clip playback state and emitted command progress."""
        completed = bool(getattr(self, "_terminated", False))
        total = max(0, len(self.poses) - 1) if hasattr(self, "poses") else 0
        return {
            "state": "completed" if completed else "running",
            "commands": int(self.index),
            "total_commands": int(total),
            "outcome": self.metrics(),
        }

    def metrics(self) -> dict[str, float]:
        """Report how many reference commands have been emitted."""
        return {"commands": float(self.index)}

    def close(self) -> None:
        """Release the owned actor while the host retains the scene."""
        self.actor.close()
