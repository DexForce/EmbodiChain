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

"""Standard and differentiable reinforcement-learning pipelines.

PPO/GRPO use TensorDict buffers; APG variants use graph-connected rollouts.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

# Keep lightweight APG imports independent of the simulator-backed Trainer.
_LAZY_EXPORTS = {
    "algo": ("algo", None),
    "policies": ("policies", None),
    "buffer": ("buffer", None),
    "utils": ("utils", None),
    "AdversarialDRCfg": ("adversarial_dr", "AdversarialDRCfg"),
    "GradAdvDRController": ("adversarial_dr", "GradAdvDRController"),
    "DIFF_MUJOCO_PARAM_KEYS": ("diff_mujoco", "DIFF_MUJOCO_PARAM_KEYS"),
    "DIFF_MUJOCO_PRECISIONS": ("diff_mujoco", "DIFF_MUJOCO_PRECISIONS"),
    "DiffMuJoCoCfg": ("diff_mujoco", "DiffMuJoCoCfg"),
    "DiffMuJoCoEnvMixin": ("diff_mujoco", "DiffMuJoCoEnvMixin"),
    "DiffMuJoCoParamBinding": ("diff_mujoco", "DiffMuJoCoParamBinding"),
    "DiffPhysicsParamSpec": ("diff_mujoco", "DiffPhysicsParamSpec"),
    "adjoint_contacts_valid": ("diff_mujoco", "adjoint_contacts_valid"),
    "DifferentiablePhysicsParamsProtocol": (
        "env",
        "DifferentiablePhysicsParamsProtocol",
    ),
    "AdaptiveTruncatedBPTTStrategy": ("bptt", "AdaptiveTruncatedBPTTStrategy"),
    "BPTTStrategy": ("bptt", "BPTTStrategy"),
    "CheckpointedBPTTStrategy": ("bptt", "CheckpointedBPTTStrategy"),
    "CheckpointedDifferentiableEnvProtocol": (
        "env",
        "CheckpointedDifferentiableEnvProtocol",
    ),
    "BPTTStrategyFactory": ("bptt", "BPTTStrategyFactory"),
    "DifferentiableRolloutChunk": ("bptt", "DifferentiableRolloutChunk"),
    "EpisodeBoundaryMode": ("bptt", "EpisodeBoundaryMode"),
    "FullBPTTStrategy": ("bptt", "FullBPTTStrategy"),
    "TruncatedBPTTStrategy": ("bptt", "TruncatedBPTTStrategy"),
    "build_bptt_strategy": ("bptt", "build_bptt_strategy"),
    "get_registered_bptt_strategy_names": (
        "bptt",
        "get_registered_bptt_strategy_names",
    ),
    "normalize_rollout_mode": ("bptt", "normalize_rollout_mode"),
    "register_bptt_strategy": ("bptt", "register_bptt_strategy"),
    "DifferentiableTrainer": ("differentiable_trainer", "DifferentiableTrainer"),
    "DifferentiableTrainerCfg": ("differentiable_trainer", "DifferentiableTrainerCfg"),
    "DifferentiableObservation": ("env", "DifferentiableObservation"),
    "DifferentiableRolloutSpec": ("env", "DifferentiableRolloutSpec"),
    "DifferentiableVecEnv": ("env", "DifferentiableVecEnv"),
    "DifferentiableEnvProtocol": ("env", "DifferentiableEnvProtocol"),
    "LearningVecEnv": ("env", "LearningVecEnv"),
    "LearningEnvProtocol": ("env", "LearningEnvProtocol"),
    "build_learning_env": ("env", "build_learning_env"),
    "check_learning_env": ("env_checker", "check_learning_env"),
    "get_registered_learning_env_names": ("env", "get_registered_learning_env_names"),
    "register_learning_env": ("env", "register_learning_env"),
    "ScheduledDifferentiableVecEnv": ("env", "ScheduledDifferentiableVecEnv"),
    "ScheduledDifferentiableEnvProtocol": ("env", "ScheduledDifferentiableEnvProtocol"),
    "stratified_rollout_value": ("env", "stratified_rollout_value"),
    "evaluate_episodes": ("evaluation", "evaluate_episodes"),
    "BatchedGradientNormStats": ("gradients", "BatchedGradientNormStats"),
    "clip_batched_gradient_norm": ("gradients", "clip_batched_gradient_norm"),
    "RunningObservationNormalizer": ("normalization", "RunningObservationNormalizer"),
    "get_trainer_class": ("routing", "get_trainer_class"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        path, symbol = _LAZY_EXPORTS[name]
        module = import_module(f"{__name__}.{path}")
        value = module if symbol is None else getattr(module, symbol)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AdversarialDRCfg",
    "GradAdvDRController",
    "DIFF_MUJOCO_PARAM_KEYS",
    "DIFF_MUJOCO_PRECISIONS",
    "DiffMuJoCoCfg",
    "DiffMuJoCoEnvMixin",
    "DiffMuJoCoParamBinding",
    "DiffPhysicsParamSpec",
    "adjoint_contacts_valid",
    "DifferentiablePhysicsParamsProtocol",
    "AdaptiveTruncatedBPTTStrategy",
    "BPTTStrategy",
    "CheckpointedBPTTStrategy",
    "CheckpointedDifferentiableEnvProtocol",
    "BPTTStrategyFactory",
    "DifferentiableRolloutChunk",
    "EpisodeBoundaryMode",
    "FullBPTTStrategy",
    "TruncatedBPTTStrategy",
    "build_bptt_strategy",
    "get_registered_bptt_strategy_names",
    "normalize_rollout_mode",
    "register_bptt_strategy",
    "DifferentiableObservation",
    "DifferentiableTrainer",
    "DifferentiableTrainerCfg",
    "DifferentiableRolloutSpec",
    "DifferentiableVecEnv",
    "DifferentiableEnvProtocol",
    "BatchedGradientNormStats",
    "LearningVecEnv",
    "LearningEnvProtocol",
    "RunningObservationNormalizer",
    "ScheduledDifferentiableVecEnv",
    "ScheduledDifferentiableEnvProtocol",
    "build_learning_env",
    "check_learning_env",
    "clip_batched_gradient_norm",
    "evaluate_episodes",
    "get_registered_learning_env_names",
    "get_trainer_class",
    "register_learning_env",
    "stratified_rollout_value",
    "algo",
    "policies",
    "buffer",
    "utils",
]
