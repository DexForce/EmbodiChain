# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Schemas for independent learning components of the motion workflow."""

from __future__ import annotations

from dataclasses import fields, is_dataclass
from typing import TypeVar

from embodichain.learning.rl.utils.config import OptimizerCfg
from embodichain.utils import configclass
from ._clearance import ActorCostCfg

__all__: list[str] = []


@configclass
class WorldModelCfg:
    semi_implicit: float | None = None
    body_loss: float = 0.0
    body_frame: bool = False
    contact_features: bool = False
    huber_delta: float = 0.0
    loss_decay: float = 1.0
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
        if not 0 <= self.body_loss < float("inf") or (
            self.semi_implicit is not None
            and (
                type(self.semi_implicit) not in (float, int)
                or not 0 < self.semi_implicit <= 1
            )
        ):
            raise ValueError("Invalid world model integration or body loss")
        if not (0 <= self.huber_delta < float("inf") and 0 < self.loss_decay <= 1):
            raise ValueError(
                f"{path} requires nonnegative huber_delta and loss_decay in (0, 1]"
            )
        if (self.body_frame or self.contact_features) and self.kind != "structured":
            raise ValueError(
                f"{path} body-frame and contact features require structured dynamics"
            )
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
    actor_momentum: float = 0.95
    world_momentum: float = 0.95
    actor_matrix_decay: float = 0.0
    normuon: bool = False
    critic: bool = False
    precondition: float = 0.0
    actor_encoder: bool = False
    actor_decoder: bool = False
    world_model: bool = False

    def __post_init__(self) -> None:
        if not (
            0 <= self.actor_momentum < 1
            and 0 <= self.world_momentum < 1
            and 0 <= self.actor_matrix_decay < float("inf")
        ):
            raise ValueError(
                "Muon requires momentum in [0,1) and nonnegative matrix decay"
            )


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

    priority = count(
        method["sampling"].get("priority_fraction", 0.0),
        "sampling.priority_fraction",
    )
    if priority + archive_count(batch, method["archive"]["share"]) > batch:
        raise ValueError("Priority and archive quotas exceed workflow.wm_batch")
    return priority, count(
        method["augmentation"]["mirror_fraction"], "augmentation.mirror_fraction"
    )


def archive_count(batch: int, share: float) -> int:
    """Reserve at least one historical row when the archive is enabled."""
    return max(1, int(batch * share)) if share else 0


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
    tie_world_model: bool = False
    tie_actor: bool = False
    tie_critic: bool = False
    average_actor: bool = False


@configclass
class EMACfg:
    enabled: bool = False
    decay: float = 0.995
    use_buffers: bool = True
    evaluation: str = "live"
    start_seconds: float = 0.0
    half_life_seconds: float = 0.0
    ramp_updates: int = 0
    final_decay: float = 0.0
    warmup: float = 0.0

    def __post_init__(self) -> None:
        if (
            self.ramp_updates < 0
            or not 0 <= self.final_decay < 1
            or bool(self.ramp_updates) != bool(self.final_decay)
            or self.warmup < 0
            or 0 < self.warmup < 1
            or (
                (self.warmup or self.ramp_updates)
                and (self.start_seconds or self.half_life_seconds)
            )
        ):
            raise ValueError("Invalid update-based EMA schedule")
        if not 0 <= self.decay < 1:
            raise ValueError("workflow.method.ema.decay must be in [0, 1)")
        if any(
            type(value) not in (float, int) or not 0 <= value < float("inf")
            for value in (self.start_seconds, self.half_life_seconds)
        ):
            raise ValueError("workflow.method.ema times must be finite and nonnegative")
        if self.evaluation not in ("live", "ema") or (
            self.evaluation == "ema" and not self.enabled
        ):
            raise ValueError(
                "workflow.method.ema.evaluation must be live or ema (requires enabled)"
            )


@configclass
class ActorMultiplierCfg:
    cosine: bool = False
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
    adaptive: bool = False
    phases: list[dict] = []
    counter: str = "collections"
    final_fraction: float = 0.03
    decay_steps: int = 250000
    actor_multiplier: ActorMultiplierCfg = ActorMultiplierCfg()

    def __post_init__(self) -> None:
        previous = -1
        for phase in self.phases:
            if (
                not isinstance(phase, dict)
                or not {"start", "decay_steps", "final_fraction"} <= phase.keys()
                or phase.keys()
                - {"start", "decay_steps", "final_fraction", "critic_epochs"}
                or any(type(phase[key]) is not int for key in ("start", "decay_steps"))
                or phase["start"] <= previous
                or phase["decay_steps"] < 1
                or type(phase["final_fraction"]) not in (int, float)
                or not 0 < phase["final_fraction"] <= 1
                or type(phase.get("critic_epochs", 1)) is not int
                or phase.get("critic_epochs", 1) < 1
                or self.adaptive
                or self.counter != "policy_updates"
            ):
                raise ValueError("Invalid ordered policy learning-rate phases")
            previous = phase["start"]
        if self.counter not in ("collections", "policy_updates"):
            raise ValueError(
                "workflow.method.lr_schedule.counter must be collections or policy_updates"
            )
        if self.decay_steps < 1 or not 0 < self.final_fraction <= 1:
            raise ValueError(
                "workflow.method.lr_schedule requires positive decay_steps and final_fraction in (0, 1]"
            )


@configclass
class ArchiveCfg:
    share: float = 0.0
    capacity: int = 16384

    def __post_init__(self) -> None:
        if not 0 <= self.share < 1 or self.capacity < 1:
            raise ValueError("Invalid historical replay budget")


@configclass
class StartCfg:
    """Actor sampling budgets relative to the measured portion of each batch.

    Deployment reserves a share of the whole batch. Exam share controls the
    distribution of measured replay draws. Memory and direction replacements
    occupy disjoint slots within the measured portion.
    """

    balance_sources: bool = False
    memory_share: float = 0.0
    priority_share: float = 0.0
    backward_share: float = 0.0
    lateral_share: float = 0.0
    direction_min_speed: float = 0.4
    exam_share: float = 0.0
    exam_start: int = 2000
    deployment_share: float = 0.0
    deployment_start: int = 3000
    deployment_worlds: int = 8192
    deployment_steps: int = 2
    deployment_burn: int = 300
    capacity: int = 131072

    def __post_init__(self) -> None:
        shares = (
            self.memory_share,
            self.priority_share,
            self.exam_share,
            self.backward_share,
            self.lateral_share,
            self.deployment_share,
        )
        if (
            not all(0 <= value <= 1 for value in shares)
            or self.memory_share
            + self.priority_share
            + self.backward_share
            + self.lateral_share
            > 1
            or any(
                type(n) is not int or n < 1
                for n in (self.deployment_worlds, self.deployment_steps)
            )
            or type(self.deployment_burn) is not int
            or self.deployment_burn < 0
            or not 0 < self.direction_min_speed < float("inf")
            or any(
                type(n) is not int or n < 0
                for n in (self.exam_start, self.deployment_start)
            )
            or self.capacity < 1
        ):
            raise ValueError("Invalid actor start shares, capacity or activation step")


@configclass
class ScreenCfg:
    actor: str = "live"
    trigger: str = "periodic"
    every: int = 0
    first: int = 500
    batch: int = 2048
    segment: int = 500
    pre_roll: int = 100
    graph: bool = True
    prefix_steps: int = 0
    near_threshold: float = 0.0
    rotation: int = 8

    def __post_init__(self) -> None:
        if (
            self.trigger not in ("periodic", "physical")
            or min(self.first, self.every, self.segment, self.pre_roll) < 0
            or self.batch < 1
            or type(self.prefix_steps) is not int
            or self.prefix_steps < 0
            or type(self.rotation) is not int
            or self.rotation < 1
            or not 0 <= self.near_threshold < float("inf")
            or (self.segment and (self.prefix_steps or self.near_threshold))
        ):
            raise ValueError("Invalid world-model screening schedule")


@configclass
class SnapshotCfg:
    source: str = "live"
    count: int = 0
    interval: int = 100

    def __post_init__(self) -> None:
        if self.count < 0 or self.interval <= 0:
            raise ValueError("Invalid policy snapshot window")


@configclass
class SOAPCfg:
    enabled: bool = False
    precondition_every: int = 50
    encoder_lr_multiplier: float = 0.1

    def __post_init__(self) -> None:
        if self.precondition_every <= 0 or not 0 < self.encoder_lr_multiplier < float(
            "inf"
        ):
            raise ValueError("Invalid SOAP refresh or encoder rate")


def validate_adjoint_clipping(factor: float, mode: str, action_rms: float) -> None:
    """Check the same clipping options for recipes and direct model rollouts."""
    if mode not in ("median", "rms"):
        raise ValueError("adjoint_clip_mode must be median or rms")
    for key, value in (
        ("adjoint_clip", factor),
        ("action_adjoint_rms_clip", action_rms),
    ):
        if type(value) not in (float, int) or not 0 <= value < float("inf"):
            raise ValueError(f"{key} must be finite and nonnegative")


@configclass
class MethodCfg:
    bound_critic: bool = False
    adjoint_clip: float = 0.0
    adjoint_clip_mode: str = "median"
    action_adjoint_rms_clip: float = 0.0
    soap: SOAPCfg = SOAPCfg()
    archive: ArchiveCfg = ArchiveCfg()
    starts: StartCfg = StartCfg()
    screen: ScreenCfg = ScreenCfg()
    snapshots: SnapshotCfg = SnapshotCfg()
    actor_cost: ActorCostCfg = ActorCostCfg()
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
    compile_fit: bool = False
    device_fit_gate: bool = False
    overlap_collection: bool = False
    actor_geometry: str = "step"
    replay_cuda_graph: bool = False
    optimizer_cuda_graph: bool = False
    policy_cuda_graph: bool = False

    def __post_init__(self) -> None:
        if self.device_fit_gate and not self.fit_cuda_graph:
            raise ValueError("device_fit_gate requires fit_cuda_graph")
        if self.compile_fit and not self.fit_cuda_graph:
            raise ValueError("compile_fit requires fit_cuda_graph")
        if self.actor_geometry not in ("step", "batched", "compiled", "fused"):
            raise ValueError("Expected step, batched, compiled or fused actor_geometry")
        if self.actor_geometry != "step" and self.compile_mode is not None:
            raise ValueError("Batched actor_geometry requires compile_mode: null")
        if self.policy_cuda_graph and self.compile_mode is not None:
            raise ValueError("policy_cuda_graph requires compile_mode: null")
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
