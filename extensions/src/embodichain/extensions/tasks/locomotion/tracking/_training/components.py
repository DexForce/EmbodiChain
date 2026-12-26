# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Schemas for independent learning components of the motion workflow."""

from __future__ import annotations

from dataclasses import fields, is_dataclass
from typing import TypeVar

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

    def __post_init__(self) -> None:
        path = "workflow.method.world_model"
        if self.kind not in ("structured", "kinematic"):
            raise ValueError(f"{path}.kind must be structured or kinematic")
        norms = ("layer", "rms") if self.kind == "structured" else (None,)
        if self.hidden_norm not in norms:
            raise ValueError(
                f"{path}.hidden_norm must be one of {norms} for {self.kind}"
            )
        if self.normalization_epsilon <= 0 or self.norm_update_every < 1:
            raise ValueError(
                f"{path} normalization_epsilon and norm_update_every must be positive"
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

    def __post_init__(self) -> None:
        if (
            not 0 < self.priority_fraction <= 1
            or self.lookahead < 0
            or not -1 <= self.tilt_threshold <= 1
        ):
            raise ValueError(
                "workflow.method.sampling requires priority_fraction in (0, 1], lookahead >= 0 and tilt_threshold in [-1, 1]"
            )


def sampling_defaults(kind: str) -> SamplingCfg:
    """Select the schema used for both merging and validation."""
    if kind == "uniform":
        return SamplingCfg()
    if kind == "tilted_reference":
        return TiltedReferenceCfg()
    raise ValueError(
        "workflow.method.sampling.kind must be uniform or tilted_reference"
    )


def window_counts(method: dict, batch: int) -> tuple[int, int]:
    """Return the fixed priority and mirror quotas, rejecting silent no-ops."""

    def count(fraction: float, path: str) -> int:
        slots = round(batch * fraction)
        if fraction and not slots:
            raise ValueError(
                f"workflow.method.{path} rounds to zero windows at workflow.wm_batch={batch}"
            )
        return slots

    return (
        count(
            method["sampling"].get("priority_fraction", 0.0),
            "sampling.priority_fraction",
        ),
        count(
            method["augmentation"]["mirror_fraction"], "augmentation.mirror_fraction"
        ),
    )


@configclass
class AugmentationCfg:
    mirror_fraction: float = 0.0

    def __post_init__(self) -> None:
        if not 0 <= self.mirror_fraction <= 1:
            raise ValueError(
                "workflow.method.augmentation.mirror_fraction must be in [0, 1]"
            )


@configclass
class SymmetryCfg:
    tie_actor: bool = False


@configclass
class EMACfg:
    enabled: bool = False
    decay: float = 0.995
    use_buffers: bool = True
    evaluation: str = "live"

    def __post_init__(self) -> None:
        if not 0 <= self.decay < 1:
            raise ValueError("workflow.method.ema.decay must be in [0, 1)")
        if self.evaluation not in ("live", "ema") or (
            self.evaluation == "ema" and not self.enabled
        ):
            raise ValueError(
                "workflow.method.ema.evaluation must be live or ema (requires enabled)"
            )


@configclass
class ActorMultiplierCfg:
    start: int = 0
    length: int = 1
    final_fraction: float = 1.0

    def __post_init__(self) -> None:
        if self.start < 0 or self.length <= 0 or not 0 < self.final_fraction <= 1:
            raise ValueError(
                "workflow.method.lr_schedule.actor_multiplier requires start >= 0, length > 0 and final_fraction in (0, 1]"
            )


@configclass
class LRScheduleCfg:
    counter: str = "collections"
    final_fraction: float = 0.03
    decay_steps: int = 250000
    actor_multiplier: ActorMultiplierCfg = ActorMultiplierCfg()

    def __post_init__(self) -> None:
        if self.counter not in ("collections", "policy_updates"):
            raise ValueError(
                "workflow.method.lr_schedule.counter must be collections or policy_updates"
            )
        if self.decay_steps < 1 or not 0 < self.final_fraction <= 1:
            raise ValueError(
                "workflow.method.lr_schedule requires positive decay_steps and final_fraction in (0, 1]"
            )


@configclass
class MethodCfg:
    world_model: WorldModelCfg = WorldModelCfg()
    muon: MuonCfg = MuonCfg()
    sampling: SamplingCfg = SamplingCfg()
    augmentation: AugmentationCfg = AugmentationCfg()
    symmetry: SymmetryCfg = SymmetryCfg()
    ema: EMACfg = EMACfg()
    lr_schedule: LRScheduleCfg = LRScheduleCfg()

    @classmethod
    def resolve(cls, values: dict) -> MethodCfg:
        """Validate each fully merged component, after variant selection."""
        defaults = cls(sampling=sampling_defaults(values["sampling"]["kind"]))
        return _build_component(defaults, values)


_Config = TypeVar("_Config")


def _build_component(schema: _Config, values: dict) -> _Config:
    """Construct nested configclasses bottom up so each runs its own validation."""
    kwargs = values.copy()
    for field in fields(schema):
        child = getattr(schema, field.name)
        if is_dataclass(child):
            kwargs[field.name] = _build_component(child, values[field.name])
    return type(schema)(**kwargs)


@configclass
class ExecutionCfg:
    compile_mode: str | None = "reduce-overhead"
    fit_cuda_graph: bool = False
    replay_cuda_graph: bool = False
    optimizer_cuda_graph: bool = False

    def __post_init__(self) -> None:
        if self.compile_mode not in (
            None,
            "default",
            "reduce-overhead",
            "max-autotune",
            "max-autotune-no-cudagraphs",
        ):
            raise ValueError(
                "workflow.execution.compile_mode must be a torch.compile mode or null"
            )
