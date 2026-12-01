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
from embodichain.extensions.models.policy.partymimic import (
    PartyMimicPolicy,
    PartyMimicState,
    sparse5_window,
)
from embodichain.extensions.models.policy._partymimic_reference import (
    CONTROL_DT,
    PHYSICS_DT,
    SagittalMirror,
    make_reference,
    mirror_sparse_poses,
)

__all__ = ["RP1StepUpAdapter"]


class RP1StepUpAdapter:
    """Carry the welded 1.5 kg box onto the 0.48 m step with the RP1 sparse5 policy.

    Supply models.actor (ONNX with adjacent deployment YAML), resources.robot_xml
    and resources.reference_mjcf. Set config.crate and config.platform to the
    existing rigid body paths. Start in the reference stance with both wrist
    welds enabled, at 5 ms per physics step and four steps per policy update.
    Advance 1600 physics steps after attaching for the full eight-second clip.
    """

    def __init__(self, request: AdapterRequest) -> None:
        self.actor = PartyMimicPolicy.from_onnx(request.models["actor"])
        self.reference = make_reference(
            "step-up",
            request.resources["robot_xml"],
            self.actor,
            video_step=True,
            rp_hands=True,
        )
        model = mujoco.MjModel.from_xml_path(str(request.resources["reference_mjcf"]))
        self.mirror = SagittalMirror(model, self.actor.joint_names)
        poses = self.reference.poses.copy()
        phase = np.clip((np.arange(len(poses)) * CONTROL_DT - 0.72) / 0.90, 0, 1)
        # The qualified DexUni two-wrist carry requires extra swing clearance.
        poses[:, self.actor.keypoint_names.index("right_ankle_roll_link"), 2] += (
            0.06 * np.sin(np.pi * phase) ** 2
        )
        self.poses = mirror_sparse_poses(poses)
        self.crate = str(request.config["crate"])
        self.platform = str(request.config["platform"])
        self.index = 0

    def setup(self, context: PolicyContext) -> None:
        """Resolve measured joint order and require the trained control period."""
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

    def reset(self, frame: EvaluationFrame) -> None:
        """Start the reference from a validated, already populated carrying scene."""
        from dexsim.engine.newton_physics.backend_registry import get_newton_backend

        scene = frame.observation
        if (
            scene is None
            or (scene.get_solver_diagnostics() or {}).get("solver_type") != "dexuni"
        ):
            raise ValueError("Expected a finalized DexUni Scene")
        crate, platform = (
            scene.get_object(path) for path in (self.crate, self.platform)
        )
        if not np.isclose(crate.object_desc.physics.mass, self.reference.payload_kg):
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
        if not np.isclose(height, 0.48, atol=0.002) or not np.isclose(
            pose[2, 3] + height / 2, 0.48, atol=0.002
        ):
            raise ValueError("Expected the 0.48 m step")
        solver = get_newton_backend(scene.world).mujoco_solver
        if solver is None:
            raise ValueError("Missing MuJoCo partition")
        model = solver.mj_model
        pairs = [
            (
                model.body(int(model.eq_obj1id[i])).name,
                model.body(int(model.eq_obj2id[i])).name,
            )
            for i in range(model.neq)
            if model.eq_active0[i] and model.eq_type[i] == mujoco.mjtEq.mjEQ_WELD
        ]
        crate_name = crate.object_desc.name
        for wrist in self.actor.keypoint_names[2:4]:
            if not any(
                (a.endswith(wrist) and b.endswith(crate_name))
                or (b.endswith(wrist) and a.endswith(crate_name))
                for a, b in pairs
            ):
                raise ValueError(f"Missing wrist-to-payload weld for {wrist}")
        robot = frame.robot_state
        if (
            robot is None
            or np.linalg.norm(robot.root_pose[:3, 3] - self.reference.poses[0, 0, :3])
            > 0.05
            or np.max(np.abs(robot.qpos[self.order] - self.reference.initial_joints))
            > 0.15
        ):
            raise ValueError("RP1 must start in its carrying stance")
        self.index = 0
        self.actor.reset(self._state(frame), sparse5_window(self.poses, 0))

    def infer(self, frame: EvaluationFrame) -> PolicyOutput:
        """Produce the next named position target on the shared World clock."""
        if self.index >= self.reference.control_steps:
            return PolicyOutput(None, termination_reason="reference complete")
        target = self.actor.step(
            self._state(frame), sparse5_window(self.poses, self.index)
        )
        self.index += 1
        return PolicyOutput(
            JointCommand(self.actor.joint_names, position=self.mirror.joints(target))
        )

    def metrics(self) -> dict[str, float]:
        """Report how many reference commands have been emitted."""
        return {"commands": float(self.index)}

    def close(self) -> None:
        """The host retains the articulation and its scene."""
