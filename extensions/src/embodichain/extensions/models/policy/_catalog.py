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

from typing import Any

_MOTION_POLICY_PROVIDER = (
    "embodichain.extensions.models.policy._providers.motion_policy:MotionPolicyProvider"
)
_RL_BUNDLE_PROVIDER = (
    "embodichain.extensions.models.policy._providers.rl_bundle:RLBundleProvider"
)

_POLLEN_MODELS_REV = "236d1835b03ac7b45d962efbf2fe3a6940206112"
_POLLEN_POLICY_URL = (
    "https://huggingface.co/pollen-robotics/microduck-policies/resolve/"
    f"{_POLLEN_MODELS_REV}"
)
_MICRODUCK_FALLBACK_SHA256 = (
    "ce894d30b3343036d499bfac1102bdaa58d59a21c1b58401ecb70fb6a2f63e0a"
)

_MICRODUCK_JOINTS = (
    "left_hip_yaw",
    "left_hip_roll",
    "left_hip_pitch",
    "left_knee",
    "left_ankle",
    "neck_pitch",
    "head_pitch",
    "head_yaw",
    "head_roll",
    "right_hip_yaw",
    "right_hip_roll",
    "right_hip_pitch",
    "right_knee",
    "right_ankle",
)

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

_MICRODUCK_OFFICIAL: tuple[dict[str, Any], ...] = (
    {
        "policy_id": "microduck-walking",
        "title": "MicroDuck Walking (Pollen ONNX)",
        "description": "Pollen Robotics 50 Hz walking ONNX locomotion policy for MicroDuck.",
        "file": "alpha_walking.onnx",
        "motion": "walk",
        "seconds": 4.0,
        "sha256": "e36332d383997d51401897734cd3e79cf5038406feddb18b4d57ecfb141daa6c",
        "execution_mode": "continuous",
        "interface_kind": "velocity_command",
        "default_for_robot": True,
        "tags": ("locomotion", "biped", "walking", "onnx"),
    },
    {
        "policy_id": "microduck-velstand",
        "title": "MicroDuck Velocity Stand (Pollen ONNX)",
        "description": "Pollen Robotics 50 Hz velocity-commanded standing and walking policy for MicroDuck.",
        "file": "velstand.onnx",
        "motion": "velstand",
        "seconds": 7.0,
        "sha256": _MICRODUCK_FALLBACK_SHA256,
        "execution_mode": "continuous",
        "interface_kind": "velocity_command",
        "default_for_robot": False,
        "tags": ("locomotion", "biped", "velocity", "onnx"),
    },
    {
        "policy_id": "microduck-standup",
        "title": "MicroDuck Stand-Up Recovery (Pollen ONNX)",
        "description": "Pollen Robotics supine stand-up recovery ONNX policy for MicroDuck.",
        "file": "alpha_stand.onnx",
        "motion": "getup",
        "seconds": 4.0,
        "sha256": "1569268713e40deea795dd2922dba50d3621e15a872855408b6b1b125b1c094b",
        "execution_mode": "episodic",
        "interface_kind": "autonomous_skill",
        "default_for_robot": False,
        "tags": ("locomotion", "biped", "recovery", "onnx"),
    },
    {
        "policy_id": "microduck-sitstand",
        "title": "MicroDuck Sit & Rise (Pollen ONNX)",
        "description": "Pollen Robotics commanded sit-and-rise ONNX policy for MicroDuck.",
        "file": "alpha_sitstand.onnx",
        "motion": "sit",
        "seconds": 7.0,
        "sha256": "a6f102d9fd655782ba85bfffe18175c34621da719cffcdd673be7982a06fc254",
        "execution_mode": "episodic",
        "interface_kind": "autonomous_skill",
        "default_for_robot": False,
        "tags": ("locomotion", "biped", "posture", "onnx"),
    },
    {
        "policy_id": "microduck-roulade",
        "title": "MicroDuck Front Roll (Pollen ONNX)",
        "description": "Pollen Robotics front-roll (roulade) acrobatic ONNX policy for MicroDuck.",
        "file": "roulade.onnx",
        "motion": "roll",
        "seconds": 4.5,
        "sha256": "3d60da08fc13f29c1b57f41977aa898132c0d60042100149d8e775affcbca32b",
        "execution_mode": "episodic",
        "interface_kind": "autonomous_skill",
        "default_for_robot": False,
        "tags": ("locomotion", "biped", "acrobatic", "onnx"),
    },
    {
        "policy_id": "microduck-kick-left",
        "title": "MicroDuck Left Kick (Pollen ONNX)",
        "description": "Pollen Robotics left-foot kick ONNX policy for MicroDuck.",
        "file": "ball_kick_left.onnx",
        "motion": "kick-left",
        "seconds": 2.5,
        "sha256": "d6928284dccd3dd61e08bf2f760effa74309fbefd97b2b31afb2a60f526d196a",
        "execution_mode": "episodic",
        "interface_kind": "autonomous_skill",
        "default_for_robot": False,
        "tags": ("locomotion", "biped", "kick", "onnx"),
    },
    {
        "policy_id": "microduck-kick-right",
        "title": "MicroDuck Right Kick (Pollen ONNX)",
        "description": "Pollen Robotics right-foot kick ONNX policy for MicroDuck.",
        "file": "ball_kick_right.onnx",
        "motion": "kick-right",
        "seconds": 2.5,
        "sha256": "147a32c388c6b19111b3ac3b550a9a6dc8b8bf267118af4d8c3712522eedb5af",
        "execution_mode": "episodic",
        "interface_kind": "autonomous_skill",
        "default_for_robot": False,
        "tags": ("locomotion", "biped", "kick", "onnx"),
    },
    {
        "policy_id": "microduck-ground-pick",
        "title": "MicroDuck Ground Pick (Pollen ONNX)",
        "description": "Pollen Robotics ground-pick crouch-and-rise ONNX policy for MicroDuck.",
        "file": "alpha_ground_pick.onnx",
        "motion": "pick",
        "seconds": 4.0,
        "sha256": "ffbf5109982ff999b0ba53afe86b9ae731bbec679d67fb7f8ab4c52152c88872",
        "execution_mode": "episodic",
        "interface_kind": "autonomous_skill",
        "default_for_robot": False,
        "tags": ("locomotion", "biped", "pick", "onnx"),
    },
)


def _microduck_entry(item: dict[str, Any]) -> dict[str, Any]:
    is_velocity = item["interface_kind"] == "velocity_command"
    commands: dict[str, Any] = (
        {
            "velocity": {
                "fields": ["vx_mps", "vy_mps", "yaw_rate_radps"],
                "control_key": "command",
            }
        }
        if is_velocity
        else {
            "play": {
                "fields": ["vx_mps", "vy_mps", "yaw_rate_radps"],
                "control_key": "command",
            }
        }
    )
    files: dict[str, dict[str, str]] = {
        "actor": {
            "file": item["file"],
            "url": f"{_POLLEN_POLICY_URL}/{item['file']}",
            "sha256": item["sha256"],
        }
    }
    if item["motion"] in ("pick", "roll", "kick-left", "kick-right"):
        files["fallback"] = {
            "file": "velstand.onnx",
            "url": f"{_POLLEN_POLICY_URL}/velstand.onnx",
            "sha256": _MICRODUCK_FALLBACK_SHA256,
        }
    return {
        "policy_id": item["policy_id"],
        "title": item["title"],
        "description": item["description"],
        "family": "onnx_controller",
        "provider_path": _MOTION_POLICY_PROVIDER,
        "robot": {
            "robot_id": "MicroDuck",
            "control_parts": ("locomotion",),
            "required_dof": 14,
            "required_joints": _MICRODUCK_JOINTS,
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
            "scene_mode": "playground",
        },
        "interface": {
            "kind": item["interface_kind"],
            "execution_mode": item["execution_mode"],
            "roles": {"robot": "articulation"},
            "commands": commands,
            "command_fields": (
                ("vx_mps", "vy_mps", "yaw_rate_radps") if is_velocity else ()
            ),
            "default_command": (0.2, 0.0, 0.0) if is_velocity else None,
            "command_bounds": (
                ((-0.25, -0.15, -0.5), (0.35, 0.15, 0.5)) if is_velocity else None
            ),
            "keymap_support": False,
            "default_duration_s": float(item["seconds"]),
            "supports_dry_run": False,
            "supports_outcome": True,
        },
        "artifacts": {
            "requires_prepare": True,
            "cache_subdir": f"microduck/{item['policy_id']}",
            "optional_extras": ("policy-deploy",),
            "license": "Apache-2.0",
            "provenance": {
                "repo": "pollen-robotics/microduck-policies",
                "revision": _POLLEN_MODELS_REV,
                "url": f"{_POLLEN_POLICY_URL}/{item['file']}",
                "sha256": item["sha256"],
            },
        },
        "tags": item["tags"],
        "source": "official",
        "status": "verified",
        "default_for_robot": item["default_for_robot"],
        "provider_config": {
            "session_backend": "simulation",
            "adapter_entrypoint": (
                "embodichain.extensions.models.policy.microduck_actor:"
                "MicroDuckSessionAdapter"
            ),
            "include_execution_mode": True,
            "adapter_config": {
                "motion": item["motion"],
                "seconds": float(item["seconds"]),
            },
            "session_capability": {
                "include_execution_mode": True,
                "model_keys": ("actor", "fallback"),
            },
            "artifact_source": {
                "kind": "http",
                "cache_root": "microduck/models",
                "files": files,
                "metadata": {"motion": item["motion"], "file": item["file"]},
            },
        },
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
        "provider_path": _MOTION_POLICY_PROVIDER,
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
            "supports_web": True,
            "supports_headless": True,
            "supports_session_attach": False,
            "apply_drive_control": False,
            "scene_mode": "playground",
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
            "session_backend": "simulation",
            "adapter_entrypoint": (
                "embodichain.extensions.models.policy.partymimic:"
                "PartyMimicSessionAdapter"
            ),
            "session_capability": {
                "entrypoint": "embodichain.lab.sim.dexsim_session.rp1:RP1ClipAdapter",
                "model_keys": ("actor",),
                "required_resources": ("reference_clip", "reference_mjcf"),
                "missing_resource_hint": (
                    "Supply them via policy_overrides or prepare the "
                    "'rp1_loaded_step_up' capability."
                ),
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
    **{item["policy_id"]: _microduck_entry(item) for item in _MICRODUCK_OFFICIAL},
}

__all__ = ["POLICY_SPECS"]
