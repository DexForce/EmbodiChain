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

"""Official pure-metadata policy catalog; no runtime imports."""

from __future__ import annotations

import json
from importlib.resources import files
from typing import Any

_MOTION_POLICY_PROVIDER = (
    "embodichain.extensions.models.policy._providers.motion_policy:MotionPolicyProvider"
)
_RL_BUNDLE_PROVIDER = (
    "embodichain.extensions.models.policy._providers.rl_bundle:RLBundleProvider"
)
_SCENE_PROVIDERS = "embodichain.extensions.playground.providers"

_ANYMAL_C_JOINTS = (
    "LF_HAA",
    "LF_HFE",
    "LF_KFE",
    "LH_HAA",
    "LH_HFE",
    "LH_KFE",
    "RF_HAA",
    "RF_HFE",
    "RF_KFE",
    "RH_HAA",
    "RH_HFE",
    "RH_KFE",
)

_ANYMAL_C_DEFAULT_POSITIONS: dict[str, float] = {
    "LF_HAA": 0.0,
    "LF_HFE": 0.4,
    "LF_KFE": -0.8,
    "LH_HAA": 0.0,
    "LH_HFE": -0.4,
    "LH_KFE": 0.8,
    "RF_HAA": 0.0,
    "RF_HFE": 0.4,
    "RF_KFE": -0.8,
    "RH_HAA": 0.0,
    "RH_HFE": -0.4,
    "RH_KFE": 0.8,
}

POLICY_SPECS: dict[str, dict[str, Any]] = {
    "g1-flat-ppo-newton": {
        "policy_id": "g1-flat-ppo-newton",
        "title": "Unitree G1 Flat Velocity (PPO / Newton)",
        "description": (
            "Official EmbodiChain PPO locomotion policy tracking planar velocity and "
            "yaw-rate commands on Unitree G1 (29 DOF) using Newton physics."
        ),
        "family": "rl_bundle",
        "provider_path": _RL_BUNDLE_PROVIDER,
        "robot": {
            "robot_id": "UnitreeG1",
            "control_parts": ("locomotion",),
            "required_dof": 29,
        },
        "runtime": {
            "physics_backends": ("newton",),
            "default_physics_backend": "newton",
            "physics_dt": 0.005,
            "sim_steps_per_control": 4,
            "supports_viewer": True,
            "supports_web": True,
            "supports_headless": True,
            "supports_session_attach": True,
            "apply_drive_control": False,
            "scene_mode": "task_env",
            "default_task_id": "UnitreeG1FlatRL-v1",
        },
        "interface": {
            "kind": "velocity_command",
            "execution_mode": "continuous",
            "roles": {"robot": "articulation"},
            "commands": {
                "velocity": {
                    "fields": ["vx_mps", "vy_mps", "yaw_rate_radps"],
                    "control_key": "command",
                }
            },
            "command_fields": ("vx_mps", "vy_mps", "yaw_rate_radps"),
            "default_command": (0.3, 0.0, 0.0),
            "command_bounds": ((-1.0, -1.0, -1.0), (2.0, 1.0, 1.0)),
            "keymap_support": True,
            "default_duration_s": 10.0,
            "supports_dry_run": False,
            "supports_outcome": True,
        },
        "artifacts": {
            "requires_prepare": True,
            "cache_subdir": "DexForceAI--embodichain_model",
            "pretrained_model_id": "g1-flat-ppo-newton",
            "optional_extras": (),
            "license": "Apache-2.0",
            "provenance": {
                "repo_id": "DexForceAI/embodichain_model",
                "model_id": "g1-flat-ppo-newton",
                "format": "embodichain-rl-run-v1",
            },
        },
        "tags": ("locomotion", "humanoid", "velocity", "ppo", "rl"),
        "source": "official",
        "status": "verified",
        "default_for_robot": True,
        "provider_config": {
            "pretrained_model_id": "g1-flat-ppo-newton",
            "task_key": "g1_flat",
            "env_id": "UnitreeG1FlatRL-v1",
            "physics_config": {
                "num_substeps": 1,
                "solver_cfg": {
                    "solver_type": "dexuni",
                    "joint_mode": "dynamic",
                    "contact_mode": "auto",
                    "mujoco_options": {
                        "njmax": 1024,
                        "nconmax": 256,
                        "iterations": 20,
                        "ls_iterations": 50,
                        "integrator": "implicitfast",
                        "separate_worlds": True,
                        "tolerance": 1.0e-8,
                        "cone": "pyramidal",
                        "impratio": 1.0,
                        "ls_parallel": False,
                        "use_mujoco_cpu": False,
                    },
                },
            },
        },
    },
    "anymal-c-newton-velocity": {
        "policy_id": "anymal-c-newton-velocity",
        "title": "ANYmal-C Command Velocity (TorchScript)",
        "description": (
            "Public 48-D command locomotion TorchScript policy for ANYmal-C quadruped "
            "walking at commanded body velocity."
        ),
        "family": "motion_profile",
        "provider_path": _MOTION_POLICY_PROVIDER,
        "robot": {
            "robot_id": "ANYmalC",
            "control_parts": ("locomotion",),
            "required_dof": 12,
            "required_joints": _ANYMAL_C_JOINTS,
        },
        "runtime": {
            "physics_backends": ("default",),
            "default_physics_backend": "default",
            "physics_dt": 0.005,
            "sim_steps_per_control": 4,
            "supports_viewer": True,
            "supports_web": False,
            "supports_headless": True,
            "supports_session_attach": True,
            "apply_drive_control": True,
            "scene_mode": "playground",
        },
        "interface": {
            "kind": "velocity_command",
            "execution_mode": "continuous",
            "roles": {"robot": "articulation"},
            "commands": {
                "velocity": {
                    "fields": ["vx_mps", "vy_mps", "yaw_rate_radps"],
                    "control_key": "command",
                }
            },
            "command_fields": ("vx_mps", "vy_mps", "yaw_rate_radps"),
            "default_command": (0.4, 0.0, 0.0),
            "command_bounds": ((-1.0, -0.5, -1.0), (1.0, 0.5, 1.0)),
            "keymap_support": True,
            "default_duration_s": 10.0,
            "supports_dry_run": False,
            "supports_outcome": True,
        },
        "artifacts": {
            "requires_prepare": True,
            "cache_subdir": "anymal-c-newton-velocity",
            "optional_extras": (),
            "license": "Apache-2.0",
            "provenance": {
                "source": "newton-physics/newton-assets",
                "revision": "261cd1f429619d8ef4f546bd788ab9dea906b5e1",
                "model_format": "torchscript",
            },
        },
        "tags": ("locomotion", "quadruped", "velocity", "torchscript"),
        "source": "official",
        "status": "verified",
        "default_for_robot": True,
        "provider_config": {
            "profile_id": "newton-anymal-c-velocity",
            "session_backend": "motion_policy",
            "primary_model_key": "checkpoint",
            "asset_path_key": "robot_asset",
            "inject_device": True,
            "adapter_entrypoint": (
                "embodichain.extensions.models.policy.anymal_c:AnymalCVelocityAdapter"
            ),
            "adapter_config": {"joint_names": list(_ANYMAL_C_JOINTS)},
            "artifact_source": {
                "kind": "git_sparse",
                "url": "https://github.com/newton-physics/newton-assets.git",
                "revision": "261cd1f429619d8ef4f546bd788ab9dea906b5e1",
                "checkout_subdir": "upstream",
                "includes": (
                    "/anybotics_anymal_c/rl_policies/mjw_anymal.pt",
                    "/anybotics_anymal_c/rl_policies/anymal.yaml",
                    "/anybotics_anymal_c/rl_policies/LICENSE",
                    "/anybotics_anymal_c/LICENSE",
                    "/anybotics_anymal_c/urdf/**",
                    "/anybotics_anymal_c/meshes/**",
                ),
                "verify": {
                    "anybotics_anymal_c/rl_policies/mjw_anymal.pt": "00765c1c07e497be3825672b05f9cefff9238f2df72fb0bcb5ac9541155b945f",
                    "anybotics_anymal_c/rl_policies/anymal.yaml": "b5a463ac418c7f40ebe494c7bcf0d8031f021db70a0625dbcc28a718de8ee817",
                    "anybotics_anymal_c/urdf/anymal.urdf": "d6bd20292cdd4873ffdeeb6f8ca3f96c4a0096565d78d8b6204f6edf0d19fb83",
                    "anybotics_anymal_c/meshes/base.dae": "785bea9b33831f8c741fc0ca070162e73cbf560ea9b03c53abf8978be877fc48",
                },
                "paths": {
                    "checkpoint": "anybotics_anymal_c/rl_policies/mjw_anymal.pt",
                    "robot_asset": "anybotics_anymal_c/urdf/anymal.urdf",
                    "resource_root": ".",
                },
            },
            "policy_spec_template": {
                "schema_version": 1,
                "kind": "policy",
                "id": "newton-anymal-c-velocity",
                "metadata": {
                    "title": "Newton ANYmal-C velocity policy",
                    "description": "Public 48-D command locomotion TorchScript policy.",
                    "status": "verified",
                    "tags": ["external", "quadruped", "velocity", "torchscript"],
                },
                "robot": {
                    "asset": {"path": "${robot_asset}"},
                    "use_urdf_material": True,
                    "initial": {
                        "root_height": 0.76,
                        "joint_positions": {
                            "default": 0.0,
                            "overrides": _ANYMAL_C_DEFAULT_POSITIONS,
                        },
                    },
                    "control": {
                        "defaults": {
                            "stiffness": 300.0,
                            "damping": 10.0,
                            "effort_limit": 80.0,
                            "armature": 0.06,
                        }
                    },
                },
                "policy": {
                    "models": {"actor": {"path": "${checkpoint}"}},
                    "adapter": {
                        "type": "python",
                        "entrypoint": (
                            "embodichain.extensions.models.policy.anymal_c:"
                            "AnymalCVelocityAdapter"
                        ),
                        "config": {
                            "device": "${device}",
                            "joint_names": list(_ANYMAL_C_JOINTS),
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
                    "physics_backend": "${physics_backend}",
                    "simulation_device": "cpu",
                    "inference_provider": "${inference_provider}",
                    "renderer": "${renderer}",
                },
            },
        },
    },
    "rp1-partymimic-sparse5": {
        "policy_id": "rp1-partymimic-sparse5",
        "title": "RoboParty RP1 PartyMimic Sparse5 (ONNX)",
        "description": (
            "Whole-body 28-DOF sparse5 reference-tracking ONNX policy for RoboParty RP1 "
            "(walking and carrying a crate onto a step)."
        ),
        "family": "onnx_controller",
        "provider_path": f"{_SCENE_PROVIDERS}:PartyMimicProvider",
        "robot": {
            "robot_id": "RoboPartyRP1",
            "variants": ("28dof", "hand", "hand_fixed"),
            "default_variant": "28dof",
            "control_parts": ("locomotion",),
            "required_dof": 28,
        },
        "runtime": {
            "physics_backends": ("newton",),
            "default_physics_backend": "newton",
            "physics_dt": 0.005,
            "sim_steps_per_control": 4,
            "supports_viewer": True,
            "supports_web": False,
            "supports_headless": True,
            "supports_session_attach": False,
            "apply_drive_control": False,
            "scene_mode": "custom_scene",
        },
        "interface": {
            "kind": "reference_clip",
            "execution_mode": "episodic",
            "roles": {
                "robot": "articulation",
                "crate": "dynamic_body",
                "platform": "static_box",
            },
            "commands": {},
            "scenarios": ("walk", "step-up"),
            "default_scenario": "walk",
            "default_duration_s": 8.0,
            "supports_dry_run": False,
            "supports_outcome": True,
        },
        "artifacts": {
            "requires_prepare": True,
            "cache_subdir": "rp1-partymimic-sparse5",
            "optional_extras": ("policy-deploy",),
            "license": "MIT",
            "provenance": {
                "repo_id": "DexForceAI/embodichain_model",
                "revision": "0a5bf9a5ad1e89061bf68d25d769407f79ca5492",
                "subpath": "policies/rp1-partymimic-sparse5",
                "model_format": "onnx",
            },
        },
        "tags": ("locomotion", "humanoid", "tracking", "carry", "onnx"),
        "source": "official",
        "status": "verified",
        "default_for_robot": True,
        "provider_config": {
            "playground_setup": {
                "downloads": ("onnx_yaml", "rp1_assets", "usd_converter"),
                "dependencies": ("Git", "uv"),
                "viewer": {"dependencies": ("NVIDIA GPU", "display")},
            },
            "session_backend": "custom_scene",
            "adapter_entrypoint": (
                "embodichain.lab.sim.dexsim_session.rp1:RP1ClipAdapter"
            ),
            "required_resources": ("reference_clip", "reference_mjcf"),
            "missing_resource_hint": (
                "Supply them via policy_overrides or prepare the "
                "'rp1_loaded_step_up' capability."
            ),
            "session_capability": {
                "model_keys": ("actor",),
                "config": {"crate": "$crate", "platform": "$platform"},
            },
            "artifact_source": {
                "kind": "hf_hub",
                "repo_id": "DexForceAI/embodichain_model",
                "revision": "0a5bf9a5ad1e89061bf68d25d769407f79ca5492",
                "subpath": "policies/rp1-partymimic-sparse5",
                "files": {
                    "actor": {
                        "file": "rp1_sparse5.onnx",
                        "sha256": "aa30fd54a1a2601aa9e4c9b6e81fb4700cac2810a00f5e133c1710c8f2213688",
                    },
                    "deployment_yaml": {
                        "file": "rp1_sparse5.yaml",
                        "sha256": "5ac442ce2ec67ad323d91afbdc4f0fc2b684c432b962669ed31173a1da21cc26",
                    },
                },
            },
        },
    },
}


def _microduck_spec(name: str, replay: dict[str, Any]) -> dict[str, Any]:
    """Bind each actor to the scene, clock and reset used by the release."""
    downloads = ["scene_source", "bam"]
    dependencies = ["Git"]
    if replay["group"] != "318":
        downloads.append("onnx")
    if replay.get("fallback"):
        downloads.append("fallback_onnx")
    if replay["group"] == "community":
        dependencies.append("mjlab")
    return {
        "policy_id": f"microduck-{name}",
        "title": f"MicroDuck · {name}",
        "description": f"Replay {name} in its matching MicroDuck scene with DexUni.",
        "family": "onnx_controller",
        "provider_path": f"{_SCENE_PROVIDERS}:MicroDuckProvider",
        "robot": {
            "robot_id": "MicroDuck",
            "control_parts": ("locomotion",),
            "required_dof": 14,
        },
        "runtime": {
            "physics_backends": ("newton",),
            "default_physics_backend": "newton",
            "physics_dt": 0.005 / replay["substeps"],
            "sim_steps_per_control": 4 * replay["substeps"],
            "supports_viewer": True,
            "supports_headless": True,
            "supports_web": False,
            "supports_session_attach": False,
            "apply_drive_control": False,
            "scene_mode": "custom_scene",
        },
        "interface": {
            "kind": "autonomous_skill",
            "execution_mode": "episodic",
            "default_duration_s": replay["seconds"],
            "scenarios": (name,),
            "default_scenario": name,
        },
        "artifacts": {
            "requires_prepare": True,
            "cache_subdir": "microduck",
            "optional_extras": ("policy-deploy",),
            "license": "Apache-2.0" if replay["group"] == "official" else None,
            "provenance": {
                "url": replay["url"],
                "sha256": replay["sha256"],
                "group": replay["group"],
            },
        },
        "tags": ("locomotion", "microduck", "onnx", replay["motion"]),
        "source": "official" if replay["group"] == "official" else "community",
        "status": "experimental" if replay["group"] == "community" else "example",
        "default_for_robot": name == "walking",
        "provider_config": {
            "playground_setup": {
                "downloads": downloads,
                "dependencies": dependencies,
                "viewer": {
                    "downloads": ("motion_lab",),
                    "dependencies": ("NVIDIA GPU", "display"),
                    "prepare_example": "learning/microduck_policies/motion_lab",
                },
            },
            "replay_id": name,
            "requires_checkpoint": replay["group"] == "318",
        },
    }


# Read the same release manifest as the scene runtime without importing it.
_MICRODUCK_RELEASES = files("embodichain.extensions").joinpath(
    "playground", "scenarios", "microduck", "replays.json"
)
for _name, _replay in json.loads(
    _MICRODUCK_RELEASES.read_text(encoding="utf-8")
).items():
    POLICY_SPECS[f"microduck-{_name}"] = _microduck_spec(_name, _replay)

__all__ = ["POLICY_SPECS"]
