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

"""ACT adapters for explicitly typed DAgger supervision and per-lane control."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any
from typing import Literal
import torch
from torch import nn

from embodichain.learning.sl import SupervisedBatch, LossResult
from embodichain.learning.il.dagger import expert_window_mask
from embodichain.data_pipeline.datasets.tensor_shards import _map

__all__ = [
    "ACTDaggerEncoder",
    "ACTDaggerObjective",
    "ACTDaggerPolicy",
    "act_expert_segment_batch",
]


class ACTDaggerEncoder:
    """Encode step or directly proposed chunk labels without inventing future targets.

    Args:
        horizon: Native ACT prediction horizon.
        observation_encoder: Frozen observation preprocessing matching deployment.
        action_encoder: Optional physical-to-normalized action transform.
    """

    def __init__(
        self,
        horizon: int,
        observation_encoder: Callable[[Any], Mapping[str, torch.Tensor]],
        action_encoder: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        if type(horizon) is not int or horizon < 1:
            raise ValueError("ACT horizon must be positive")
        self.horizon, self.observation_encoder = horizon, observation_encoder
        self.action_encoder = action_encoder

    def __call__(self, record: Mapping[str, Any]) -> SupervisedBatch:
        """Convert one batch of labelled anchors to masked ACT targets.

        Args:
            record: DAgger records with target_kind=0 (step) or 1 (direct chunk).

        Returns:
            Preprocessed inputs, padded targets and explicit future validity.
        """
        source, valid, kind = (
            record["targets"],
            record["label_valid"],
            record["target_kind"],
        )
        if (
            source.ndim != 3
            or valid.shape != source.shape[:2]
            or valid.dtype != torch.bool
        ):
            raise ValueError("ACT requires [B,H,A] targets and Boolean [B,H] labels")
        if not ((kind == 0) | (kind == 1)).all():
            raise ValueError(
                "Use the explicit segment encoder for executed expert traces"
            )
        if ((kind == 0) & valid[:, 1:].any(1)).any():
            raise ValueError(
                "Single-step oracle labels cannot become future ACT targets"
            )
        if not valid[:, 0].all() or not torch.equal(valid, valid.cumprod(1).bool()):
            raise ValueError("ACT supervision must be a nonempty contiguous prefix")
        count = min(source.shape[1], self.horizon)
        targets = source.new_zeros((len(source), self.horizon, source.shape[-1]))
        mask = torch.zeros(
            (len(source), self.horizon), dtype=torch.bool, device=source.device
        )
        mask[:, :count] = valid[:, :count]
        targets[:, :count] = torch.where(valid[:, :count, None], source[:, :count], 0)
        if self.action_encoder:
            targets = self.action_encoder(targets)
        targets = torch.where(mask[..., None], targets, 0)
        return SupervisedBatch(
            self.observation_encoder(record["obs"]),
            targets,
            {"valid": mask},
            {k: v for k, v in record.items() if k not in ("obs", "targets")},
        )


def act_expert_segment_batch(
    inputs: Any,
    actions: torch.Tensor,
    label_valid: torch.Tensor,
    expert_executed: torch.Tensor,
    episode_ids: torch.Tensor,
    controller_ids: torch.Tensor,
) -> SupervisedBatch:
    """Build chunk supervision only from a continuous executed expert prefix.

    Args:
        inputs: Already encoded observations at each window's first state.
        actions: Expert actions [B,H,A].
        label_valid: Real labelled frames [B,H], excluding padding.
        expert_executed: Whether the expert actually controlled each frame.
        episode_ids: Episode identity at every frame.
        controller_ids: Control segment identity at every frame.

    Returns:
        A masked batch; first missing label, handoff or reset terminates supervision.
    """
    if actions.ndim != 3 or label_valid.shape != actions.shape[:2]:
        raise ValueError("Expected ACT action windows")
    if any(
        x.shape != label_valid.shape
        for x in (expert_executed, episode_ids, controller_ids)
    ):
        raise ValueError("Action-window provenance dimensions disagree")
    valid = label_valid & expert_executed & (episode_ids == episode_ids[:, :1])
    valid = expert_window_mask(valid, controller_ids)
    if not valid[:, 0].all():
        raise ValueError(
            "An executed expert segment must start with a valid expert action"
        )
    return SupervisedBatch(
        inputs, torch.where(valid[..., None], actions, 0), {"valid": valid}
    )


class ACTDaggerObjective:
    """Native ACT reconstruction and optional VAE loss over real labelled targets.

    Model configuration and network architecture stay with LeRobot ACT. Padding
    contributes neither a reconstruction error nor a reconstruction denominator.

    Args:
        stage_weights: Optional mapping from integer ``stage_id`` metadata to
            positive loss weights. When omitted (default), uses the exact native
            LeRobot uniform masked L1 loss. When provided, averages masked L1
            per anchor within each present stage and combines stages by weight,
            renormalizing over stages present in the batch.
    """

    def __init__(self, stage_weights: Mapping[int, float] | None = None) -> None:
        if stage_weights is None:
            self.stage_weights: dict[int, float] | None = None
            return
        if not isinstance(stage_weights, Mapping) or not stage_weights:
            raise ValueError("stage_weights must be a nonempty mapping when provided")
        parsed: dict[int, float] = {}
        for key, value in stage_weights.items():
            if (
                type(key) is not int
                or key < 0
                or not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not torch.isfinite(torch.tensor(float(value)))
                or float(value) <= 0.0
            ):
                raise ValueError(
                    "stage_weights requires nonnegative integer stages and positive finite weights"
                )
            parsed[key] = float(value)
        self.stage_weights = parsed

    def compute_loss(self, model: nn.Module, batch: SupervisedBatch) -> LossResult:
        """Run the native ACT model and normalize over valid action elements.

        Args:
            model: LeRobot ACTPolicy, including its native config and model.
            batch: Preprocessed ACT inputs, normalized targets and validity.

        Returns:
            Masked reconstruction plus the configured native KL loss.
        """
        from .training import _require_sdk

        _require_sdk()
        valid, target = batch.masks["valid"], batch.targets
        if (
            target.ndim != 3
            or target.shape[1] != model.config.chunk_size
            or valid.dtype != torch.bool
            or valid.shape != target.shape[:2]
            or not valid.any()
        ):
            raise ValueError("ACT training requires nonempty Boolean supervision")
        target = torch.where(valid[..., None], target, 0)
        inputs = dict(batch.inputs)
        inputs.update(action=target, action_is_pad=~valid)
        if self.stage_weights is None:
            loss, metrics = model(inputs)
            return LossResult(loss, metrics, weight=int(valid.sum()))

        stages = batch.metadata.get("stage_id")
        if (
            not isinstance(stages, torch.Tensor)
            or stages.ndim != 1
            or stages.shape[0] != target.shape[0]
            or stages.is_floating_point()
            or stages.dtype == torch.bool
        ):
            raise ValueError(
                "Stage-weighted ACT loss requires 1D integer stage_id metadata"
            )
        stages = stages.to(device=target.device, dtype=torch.long)
        if getattr(model.config, "image_features", None):
            from lerobot.utils.constants import OBS_IMAGES

            inputs[OBS_IMAGES] = [inputs[key] for key in model.config.image_features]
        actions_hat, (mu_hat, log_sigma_x2_hat) = model.model(inputs)
        abs_err = (actions_hat - target).abs()
        row_valid = valid.sum(1)
        per_anchor = (abs_err * valid[..., None]).sum((1, 2)) / (
            row_valid * target.shape[-1]
        ).clamp_min(1)
        parts: list[torch.Tensor] = []
        weights: list[float] = []
        for stage, weight in self.stage_weights.items():
            mask = (stages == stage) & (row_valid > 0)
            if mask.any():
                parts.append(per_anchor[mask].mean() * weight)
                weights.append(weight)
        if weights:
            l1_loss = sum(parts) / sum(weights)
        else:
            l1_loss = (abs_err * valid[..., None]).sum() / (
                valid.sum() * target.shape[-1]
            ).clamp_min(1)
        metrics = {"l1_loss": float(l1_loss.detach().item())}
        if getattr(model.config, "use_vae", False) and log_sigma_x2_hat is not None:
            mean_kld = (
                (-0.5 * (1 + log_sigma_x2_hat - mu_hat.pow(2) - log_sigma_x2_hat.exp()))
                .sum(-1)
                .mean()
            )
            metrics["kld_loss"] = float(mean_kld.detach().item())
            loss = l1_loss + mean_kld * model.config.kl_weight
        else:
            loss = l1_loss
        return LossResult(loss, metrics, weight=int(valid.sum()))


class ACTDaggerPolicy:
    """Use native ACT chunks with independently reset lane caches.

    Args:
        model: Frozen LeRobot ACTPolicy.
        observation_encoder: Deployment preprocessing of selected observations.
        action_decoder: Converts normalized predictions to physical actions.
        query_period: Controls executed before re-querying; one is the standard baseline.
        supervision: Step mode executes only fresh first actions; chunk mode permits
            longer execution and temporal ensembling of trained future outputs.

    Optional temporal ensembling combines predictions for the same control time.
    The collector resets only lanes whose episode or control source changes.
    """

    def __init__(
        self,
        model: nn.Module,
        observation_encoder: Callable[[Any], Mapping[str, torch.Tensor]],
        action_decoder: Callable[[torch.Tensor], torch.Tensor] | None = None,
        query_period: int = 1,
        supervision: Literal["step", "chunk"] = "step",
    ) -> None:
        if (
            type(query_period) is not int
            or not 1 <= query_period <= model.config.chunk_size
        ):
            raise ValueError("ACT query period must fit the predicted chunk")
        self.model = model.eval()
        self.observation_encoder, self.action_decoder = (
            observation_encoder,
            action_decoder,
        )
        self.query_period = query_period
        if supervision not in ("step", "chunk") or (
            supervision == "step" and query_period != 1
        ):
            raise ValueError(
                "Step supervision requires first-action execution at every control"
            )
        self.supervision = supervision
        self._lanes: dict[int, dict[str, Any]] = {}

    def begin_collection(self, request: Any) -> None:
        """Reset per-lane inference state for the deterministic native ACT prior.

        Args:
            request: New immutable collection request.
        """
        self._lanes.clear()

    def reset(self, env_ids: torch.Tensor) -> None:
        """Discard selected lane plans and ensemble history.

        Args:
            env_ids: Environment lanes reset or handed between controllers.
        """
        for lane in env_ids.tolist():
            self._lanes.pop(lane, None)

    @torch.no_grad()
    def act(self, observation: Any, env_ids: torch.Tensor) -> torch.Tensor:
        """Return one physical action per selected lane.

        Args:
            observation: Current selected observations.
            env_ids: Canonical lane identities for independent caches.

        Returns:
            Finite physical actions [B,A].
        """
        lanes = [
            self._lanes.setdefault(lane, dict(tick=0, chunks=[]))
            for lane in env_ids.tolist()
        ]
        query = [
            i for i, lane in enumerate(lanes) if lane["tick"] % self.query_period == 0
        ]
        if query:
            selected = _map(observation, lambda t: t[query])
            chunk = self.model.predict_action_chunk(
                dict(self.observation_encoder(selected))
            )
            if self.action_decoder:
                chunk = self.action_decoder(chunk)
            if (
                chunk.ndim != 3
                or chunk.shape[1] != self.model.config.chunk_size
                or not torch.isfinite(chunk).all()
            ):
                raise ValueError("Invalid ACT action chunk")
            for j, i in enumerate(query):
                lanes[i]["chunks"].append((lanes[i]["tick"], chunk[j].clone()))
        result = []
        coefficient = (
            self.model.config.temporal_ensemble_coeff
            if self.supervision == "chunk"
            else None
        )
        for lane in lanes:
            tick = lane["tick"]
            lane["chunks"] = [
                (start, chunk)
                for start, chunk in lane["chunks"]
                if tick - start < len(chunk)
            ]
            if coefficient is None:
                start, chunk = lane["chunks"][-1]
                result.append(chunk[tick - start])
                lane["chunks"] = [(start, chunk)]
            else:
                values = torch.stack(
                    [chunk[tick - start] for start, chunk in lane["chunks"]]
                )
                starts = values.new_tensor([start for start, _ in lane["chunks"]])
                weights = (-coefficient * (starts - starts.min())).softmax(0)
                result.append((values * weights[:, None]).sum(0))
            lane["tick"] += 1
        return torch.stack(result)
