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

"""ANYmal-C velocity Profile for a public TorchScript policy."""

from __future__ import annotations

from pathlib import Path

from embodichain.extensions.models.policy.anymal_c import (
    DEFAULT_POSITION,
    JOINT_NAMES,
)
from embodichain.learning.rl.policy_evaluation import (
    MotionProfile,
    MotionProfileRequest,
)

__all__ = ["PROFILE_ID", "build_profile"]

PROFILE_ID = "newton-anymal-c-velocity"

_SOURCE_REVISION = "7249270ab41be1c2d4c809aa87536bab3a1a26f4"
_ASSET_REVISION = "261cd1f429619d8ef4f546bd788ab9dea906b5e1"
_ROBOT_PATH = Path("anybotics_anymal_c/urdf/anymal.urdf")


def build_profile(request: MotionProfileRequest) -> MotionProfile:
    """Build the Policy Spec for the public ANYmal-C checkpoint.

    Args:
        request: Checkpoint, resource checkout, device, and renderer.

    Returns:
        A Motion Profile ready for DexSim Motion Policy Kit.
    """
    if request.resource_root is None:
        raise ValueError(
            "The ANYmal-C example requires --resource-root from prepare_resources.py"
        )
    robot_asset = request.resource_root / _ROBOT_PATH
    if not robot_asset.is_file():
        raise FileNotFoundError(
            f"ANYmal-C robot asset does not exist: {robot_asset}. "
            "Run prepare_resources.py first."
        )

    return MotionProfile(
        profile_id=PROFILE_ID,
        policy_spec={
            "schema_version": 1,
            "kind": "policy",
            "id": PROFILE_ID,
            "metadata": {
                "title": "Newton ANYmal-C velocity policy",
                "description": "Public 48-D command locomotion TorchScript policy.",
                "status": "example",
                "tags": ["external", "quadruped", "velocity", "torchscript"],
            },
            "robot": {
                "asset": {"path": str(robot_asset)},
                "use_urdf_material": True,
                "initial": {
                    "root_height": 0.76,
                    "joint_positions": {
                        "default": 0.0,
                        "overrides": dict(
                            zip(
                                JOINT_NAMES,
                                DEFAULT_POSITION.tolist(),
                                strict=True,
                            )
                        ),
                    },
                },
                "control": {
                    "defaults": {
                        "stiffness": 300.0,
                        "damping": 10.0,
                        "effort_limit": 80.0,
                        "armature": 0.06,
                    },
                },
            },
            "policy": {
                "models": {"actor": {"path": str(request.checkpoint)}},
                "adapter": {
                    "type": "python",
                    "entrypoint": (
                        "embodichain.extensions.models.policy.anymal_c:"
                        "AnymalCVelocityAdapter"
                    ),
                    "config": {
                        "device": str(request.device),
                        "joint_names": list(JOINT_NAMES),
                    },
                },
            },
            "evaluation": {
                "initial_command": [0.0, 0.0, 0.0],
                "termination": {"behavior": "pause"},
            },
            "runtime": {
                "physics_dt": 0.005,
                "sim_steps_per_control": 4,
                "physics_backend": "default",
                "simulation_device": "cpu",
                "inference_provider": (
                    "cuda" if request.device.type == "cuda" else "cpu"
                ),
                "renderer": request.renderer,
            },
        },
        provenance={
            "source": "Newton ANYmal-C keyboard policy example",
            "source_revision": _SOURCE_REVISION,
            "source_example": "newton/examples/robot/example_robot_policy.py",
            "asset_revision": _ASSET_REVISION,
            "model_format": "torchscript",
            "observation_size": 48,
            "action_size": 12,
        },
    )
