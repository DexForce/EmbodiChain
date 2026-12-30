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


def _bundle_artifacts(model_id: str) -> dict[str, Any]:
    return {
        "requires_prepare": True,
        "cache_subdir": "DexForceAI--embodichain_model",
        "pretrained_model_id": model_id,
        "optional_extras": (),
        "license": "Apache-2.0",
        "provenance": {
            "repo_id": "DexForceAI/embodichain_model",
            "model_id": model_id,
            "format": "embodichain-rl-run-v1",
        },
    }


def _flat_velocity_spec(
    task_key: str,
    task: dict[str, Any],
    name: str,
    dof: int,
    morphology: str,
    backend: str,
) -> dict[str, Any]:
    robot_id = task["robot"]["class_type"]
    env_id = f"{robot_id}FlatRL-v1"
    model_id = f"{task_key.replace('_', '-')}-ppo-{backend}"
    ranges = task["commands"]["twist"]["ranges"]
    bounds = tuple(
        zip(ranges["lin_vel_x"], ranges["lin_vel_y"], ranges["ang_vel_z"], strict=True)
    )
    provider: dict[str, Any] = {
        "pretrained_model_id": model_id,
        "task_key": task_key,
        "env_id": env_id,
    }
    if backend == "newton":
        # Standalone sessions need the trained constraint budget before preparation.
        provider["physics_config"] = {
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
        }
    return {
        "policy_id": model_id,
        "title": f"{name} Flat Velocity (PPO / {backend.title()})",
        "description": (
            "Official EmbodiChain PPO locomotion policy tracking planar velocity and "
            f"yaw-rate commands on {name} ({dof} DOF) using {backend.title()} physics."
        ),
        "family": "rl_bundle",
        "provider_path": _RL_BUNDLE_PROVIDER,
        "robot": {
            "robot_id": robot_id,
            "control_parts": ("locomotion",),
            "required_dof": dof,
        },
        "runtime": {
            "physics_backends": (backend,),
            "default_physics_backend": backend,
            "physics_dt": task["physics"]["physics_dt"],
            "sim_steps_per_control": task["physics"]["decimation"],
            "supports_viewer": True,
            "supports_web": True,
            "supports_headless": True,
            "supports_session_attach": True,
            "apply_drive_control": False,
            "scene_mode": "task_env",
            "default_task_id": env_id,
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
            "command_bounds": bounds,
            "keymap_support": True,
            "default_duration_s": 10.0,
            "supports_dry_run": False,
            "supports_outcome": True,
        },
        "artifacts": _bundle_artifacts(model_id),
        "tags": ("locomotion", morphology, "velocity", "ppo", "rl"),
        "source": "official",
        "status": (
            "experimental"
            if robot_id == "MicroDuck" or model_id == "anymal-c-flat-ppo-default"
            else "verified"
        ),
        "default_for_robot": backend == "newton"
        and robot_id not in ("ANYmalC", "MicroDuck"),
        "provider_config": provider,
    }


_H1_MOTION = "dexforce-h1-motion-rwm-dexuni"


def _motion_inference(
    policy_id: str,
    *,
    title: str,
    description: str,
    robot: dict[str, Any],
    agent: str,
    gym: str,
    reference_displacement: bool,
    dependencies: tuple[str, ...],
    revision: str,
    subpath: str,
    files: dict[str, dict[str, str]],
    physics: str | None = None,
) -> dict[str, Any]:
    """Bind a published motion policy to its training recipe and robot deployment."""
    configs = (
        "embodichain/extensions/tasks/configs/tasks/locomotion/tracking/motion_tracking"
    )
    source = {
        "repo_id": "DexForceAI/embodichain_model",
        "revision": revision,
        "subpath": subpath,
    }
    return {
        "policy_id": policy_id,
        "title": title,
        "description": description,
        "family": "motion_tracking",
        "provider_path": _MOTION_POLICY_PROVIDER,
        "robot": robot,
        "runtime": {
            "physics_backends": ("newton",),
            "default_physics_backend": "newton",
            "physics_dt": 0.02,
            "sim_steps_per_control": 1,
            "supports_viewer": False,
            "supports_headless": True,
            "scene_mode": "task_env",
            "default_task_id": "MotionTrackingRL-v1",
        },
        "interface": {
            "kind": "reference_clip",
            "execution_mode": "episodic",
            "supports_outcome": True,
        },
        "artifacts": {
            "requires_prepare": True,
            "cache_subdir": f"{policy_id}/v1",
            "provenance": {**source, "format": "embodichain-motion-inference-v1"},
        },
        "tags": ("locomotion", "humanoid", "motion_tracking", agent, "rwm"),
        "source": "official",
        "provider_config": {
            "session_backend": "native_gym",
            "train_config": f"{configs}/agents/{agent}.yaml",
            "motion_inference": {
                "reference_displacement": reference_displacement,
                "gym_config": f"{configs}/{gym}",
                **({"physics": physics} if physics is not None else {}),
            },
            "playground_setup": {
                "downloads": ("motion_inference",),
                "dependencies": ("NVIDIA GPU", *dependencies),
            },
            "artifact_source": {"kind": "hf_hub", **source, "files": files},
        },
    }


POLICY_SPECS: dict[str, dict[str, Any]] = {
    "g1-supermimic": _motion_inference(
        "g1-supermimic",
        title="Unitree G1 SuperMimic",
        description="Track 40 LAFAN1 whole-body motions with the 29-joint G1 SuperMimic policy.",
        robot={"robot_id": "UnitreeG1", "required_dof": 29},
        agent="supermimic",
        gym="env.g1.mujoco_warp.yaml",
        reference_displacement=False,
        dependencies=("LAFAN1G1/motion.npz", "UnitreeG1Motion/g1_29dof_rev_1_0.urdf"),
        revision="91fc38ab46030238eeb8762d38b3f3aac618ae18",
        subpath="neural_dynamics/motion_tracking/g1/v1",
        files={
            "checkpoint": {
                "file": "weights.pt",
                "sha256": "75a9cb9dc4f909f92dddfe8294a0dd6acf3af833d88c1f3ab5f8e840ececb92b",
            },
            "manifest": {
                "file": "manifest.json",
                "sha256": "6ff67ec0b9590f58b55a75f9af32fece58a62215a134867df0d0daf85f37a175",
            },
            "notice": {
                "file": "NOTICE",
                "sha256": "09a51343e68f378fafdfc33fe6c2559711796f169b5ba217cf7892672d02d608",
            },
            "robot_license": {
                "file": "robot-LICENSE.txt",
                "sha256": "b7301c8023df98434b61ae4c6730ffc0a13c9b7764ed166dbcfad0131177ba71",
            },
        },
    ),
    "rp1-xmimic-v2": _motion_inference(
        "rp1-xmimic-v2",
        title="RoboParty RP1 XMimic v2",
        description="Track 40 retargeted LAFAN1 motions with the 28-joint RP1 XMimic v2 policy.",
        robot={
            "robot_id": "RoboPartyRP1",
            "variants": ("28dof",),
            "default_variant": "28dof",
            "required_dof": 28,
        },
        agent="xmimic_v2",
        gym="env.rp1.mujoco_warp.yaml",
        reference_displacement=True,
        physics="9b2a475f763249a683c306b5ca0625b527882531c13d892c81bbce3533e9d689",
        dependencies=("LAFAN1RP1/motion.npz", "RoboPartyRP1/rp1.urdf"),
        revision="4d2113c569a113b414886daf49f36aec2189331f",
        subpath="neural_dynamics/motion_tracking/rp1/xmimic_v2/v1",
        files={
            "checkpoint": {
                "file": "weights.pt",
                "sha256": "ce2179850bb4d0c33f13d503dae7f61285cd5b68b98a4d185a852aa24781d3d5",
            },
            "manifest": {
                "file": "manifest.json",
                "sha256": "5a8baf70b58dbd949d0c06a26aa1ee5110a9fb63a04857895db121996cfc01c1",
            },
            "notice": {
                "file": "NOTICE",
                "sha256": "71a279cfb06d9f491a9d5737601de0c7d51e2fc9e03f6565b84bbef09f3d2708",
            },
            "license": {
                "file": "xmimic-v2.LICENSE",
                "sha256": "de875619656006894a9f062d41a0f06ec7ef51c03f6f43eb1f93c3cf97de4648",
            },
        },
    ),
    _H1_MOTION: {
        "policy_id": _H1_MOTION,
        "title": "DexForce H1 Motion Tracking (RWM / DexUni)",
        "description": "Track retargeted LAFAN1 reference clips with the DexForce H1 motion policy.",
        "family": "rl_bundle",
        "provider_path": _RL_BUNDLE_PROVIDER,
        "robot": {"robot_id": "DexforceH1", "required_dof": 31},
        "runtime": {
            "physics_backends": ("newton",),
            "default_physics_backend": "newton",
            "physics_dt": 0.005,
            "sim_steps_per_control": 4,
            "supports_viewer": False,
            "supports_headless": True,
            "scene_mode": "task_env",
            "default_task_id": "MotionTrackingRL-v1",
        },
        "interface": {
            "kind": "reference_clip",
            "execution_mode": "episodic",
            "supports_outcome": True,
        },
        "artifacts": _bundle_artifacts(_H1_MOTION),
        "tags": ("locomotion", "humanoid", "motion_tracking", "rwm", "rl"),
        "source": "official",
        "status": "experimental",
        "default_for_robot": True,
        "provider_config": {
            "pretrained_model_id": _H1_MOTION,
            "train_config": "embodichain/extensions/tasks/configs/tasks/locomotion/tracking/motion_tracking/agents/supermimic.yaml",
            "motion_inference": {
                "gym_config": "embodichain/extensions/tasks/configs/tasks/locomotion/tracking/motion_tracking/env.h1.dexuni.yaml",
                "reference_displacement": False,
                "physics": "01067aff2c01d40cefbeaceec7b8ca96ba00e67fcf495a7a39460287dbe9b3bf",
            },
            "playground_setup": {"dependencies": ("NVIDIA GPU", "LAFAN1H1/motion.npz")},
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


# Read only packaged metadata. Importing task modules here would initialize Torch.
_VELOCITY_TASKS = files("embodichain.extensions").joinpath(
    "tasks", "configs", "tasks", "locomotion", "velocity"
)
for _task_key, _name, _dof, _morphology in (
    ("g1_flat", "Unitree G1", 29, "humanoid"),
    ("go1_flat", "Unitree Go1", 12, "quadruped"),
    ("go2_flat", "Unitree Go2", 12, "quadruped"),
    ("h1_2_flat", "Unitree H1-2", 27, "humanoid"),
    ("anymal_c_flat", "ANYmal-C", 12, "quadruped"),
    ("microduck_flat", "MicroDuck", 14, "biped"),
):
    _task = json.loads(
        _VELOCITY_TASKS.joinpath(_task_key, "task.json").read_text(encoding="utf-8")
    )
    for _backend in ("default", "newton"):
        _spec = _flat_velocity_spec(
            _task_key, _task, _name, _dof, _morphology, _backend
        )
        POLICY_SPECS[_spec["policy_id"]] = _spec


# Read the same release manifest as the scene runtime without importing it.
_MICRODUCK_RELEASES = files("embodichain.extensions").joinpath(
    "playground", "scenarios", "microduck", "replays.json"
)
for _name, _replay in json.loads(
    _MICRODUCK_RELEASES.read_text(encoding="utf-8")
).items():
    POLICY_SPECS[f"microduck-{_name}"] = _microduck_spec(_name, _replay)

__all__ = ["POLICY_SPECS"]
