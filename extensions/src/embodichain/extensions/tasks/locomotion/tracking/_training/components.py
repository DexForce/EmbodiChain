# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Schemas for independent learning components of the motion workflow."""

from __future__ import annotations

from embodichain.learning.rl.utils.config import OptimizerCfg
from embodichain.utils import configclass

__all__: list[str] = []


@configclass
class WorldModelCfg:
    kind: str = "kinematic"
    hidden_dims: list[int] = [2048, 2048, 2048]
    hidden_norm: str | None = None
    amp_bfloat16: bool = True
    normalization_epsilon: float = 1e-3
    norm_update_every: int = 5
    optimizer: OptimizerCfg = OptimizerCfg(
        learning_rate=0.0002,
        kwargs=dict(betas=[0.9, 0.999], eps=1e-8, weight_decay=0.0, fused=True),
    )


@configclass
class MuonCfg:
    actor_encoder: bool = False
    actor_decoder: bool = False
    world_model: bool = False


@configclass
class SamplingCfg:
    kind: str = "uniform"


@configclass
class TiltedReferenceCfg(SamplingCfg):
    kind: str = "tilted_reference"
    priority_fraction: float = 0.25
    lookahead: int = 50
    tilt_threshold: float = 0.3


@configclass
class AugmentationCfg:
    mirror_fraction: float = 0.0


@configclass
class SymmetryCfg:
    tie_actor: bool = False


@configclass
class EMACfg:
    enabled: bool = False
    decay: float = 0.995
    use_buffers: bool = True
    evaluation: str = "live"


@configclass
class ActorMultiplierCfg:
    start: int = 0
    length: int = 1
    final_fraction: float = 1.0


@configclass
class LRScheduleCfg:
    counter: str = "collections"
    final_fraction: float = 0.03
    decay_steps: int = 250000
    actor_multiplier: ActorMultiplierCfg = ActorMultiplierCfg()


@configclass
class MethodCfg:
    world_model: WorldModelCfg = WorldModelCfg()
    muon: MuonCfg = MuonCfg()
    sampling: SamplingCfg = SamplingCfg()
    augmentation: AugmentationCfg = AugmentationCfg()
    symmetry: SymmetryCfg = SymmetryCfg()
    ema: EMACfg = EMACfg()
    lr_schedule: LRScheduleCfg = LRScheduleCfg()


@configclass
class ExecutionCfg:
    compile_mode: str | None = "reduce-overhead"
    fit_cuda_graph: bool = False
    replay_cuda_graph: bool = False
    optimizer_cuda_graph: bool = False
