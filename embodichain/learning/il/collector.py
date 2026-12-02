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

"""Vectorized collection with independent acting and labelling decisions."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from typing import Any
import time
import torch

from embodichain.data_pipeline.datasets.tensor_shards import _map
from .types import CollectionRequest, ExpertPolicy, PolicyAdapter
from .dagger import dagger_actions

__all__ = ["DaggerCollector"]


class DaggerCollector:
    """Collect complete episodes with an expert queried before every action.

    Args:
        env: Vector Gym-style environment with num_envs and reset/step methods.
        max_episode_steps: Finite per-lane bound; reaching it forces truncation.
        auto_reset: Whether natural done lanes are reset by env.step.
        observation_views: Maps raw observations to (student view, expert view).
        stage: Optional pre-action stage IDs, used only as training metadata.
        request_stages: Optional task-owned acquisition-distribution callback.
        outcome: Optional post-step (info, done) to (success, known) Boolean flags.
            Without it, a Boolean per-lane info["success"] is used when present.
        on_labels: Optional CPU-ready label timing observer. It receives identities
            and a host monotonic timestamp, never privileged observations.

    Partial resets use reset(options={"reset_ids": ids}) and must return a full
    batch. Returned observations may alias the simulator; stored pre-action
    inputs are copied before stepping. Only CPU tensor records leave the collector.
    """

    def __init__(
        self,
        env: Any,
        *,
        max_episode_steps: int,
        auto_reset: bool = True,
        observation_views: Callable[[Any], tuple[Any, Any]] | None = None,
        stage: Callable[[Any], torch.Tensor] | None = None,
        request_stages: Callable[[Mapping[int, float]], None] | None = None,
        outcome: (
            Callable[[Any, torch.Tensor], tuple[torch.Tensor, torch.Tensor]] | None
        ) = None,
        on_labels: Callable[[Mapping[str, Any]], None] | None = None,
    ) -> None:
        if type(max_episode_steps) is not int or max_episode_steps < 1:
            raise ValueError("A finite positive episode bound is required")
        self.env, self.max_episode_steps = env, max_episode_steps
        self.auto_reset = auto_reset
        self.observation_views = observation_views or (lambda obs: (obs, obs))
        self.stage = stage
        self.request_stages = request_stages
        self.outcome = outcome
        self.on_labels = on_labels

    @torch.no_grad()
    def collect(
        self, policy: PolicyAdapter, expert: ExpertPolicy, request: CollectionRequest
    ) -> Iterator[Mapping[str, Any]]:
        """Yield owned records in deterministic control-step and lane order.

        Args:
            policy: Frozen collecting student.
            expert: Oracle covering all visited states.
            request: Explicit round, policy, episode budget and random seed.

        Yields:
            CPU tensor trees with pre-action inputs, labels and execution provenance.
        """
        request.validate()
        validate_collection = getattr(expert, "validate_collection", None)
        if validate_collection is not None:
            validate_collection(self.env, auto_reset=self.auto_reset)
        policy.begin_collection(request)
        expert.begin_collection(request)
        if request.stage_probabilities:
            if self.request_stages is None:
                raise ValueError(
                    "Task collector does not support stage acquisition requests"
                )
            self.request_stages(dict(request.stage_probabilities))
        n = self.env.num_envs
        if type(n) is not int or n < 1:
            raise ValueError("Expected a positive vector environment count")
        obs, _ = self.env.reset(seed=request.seed)
        device = torch.device(
            getattr(self.env, "device", next(iter(_flatten(obs))).device)
        )
        ids = torch.arange(n, device=device)
        quota = request.episodes // n + (ids < request.episodes % n).long()
        completed, frames = torch.zeros_like(ids), torch.zeros_like(ids)
        # IDs are deterministic across process placement and independent of done order.
        offsets = quota.cumsum(0) - quota
        previous = torch.full((n,), -1, device=device, dtype=torch.int8)
        segments = torch.zeros_like(ids)
        learner_prefix = torch.zeros_like(ids, dtype=torch.bool)
        rng = torch.Generator(device="cpu").manual_seed(request.seed + 1)
        policy.reset(ids)
        expert.reset(ids)
        collection_index = 0
        while (completed < quota).any():
            active = completed < quota
            selected = ids[active]
            choose = (
                torch.rand(n, generator=rng, device="cpu").to(device) < request.beta
            )
            changed = active & (previous >= 0) & (previous != choose.to(torch.int8))
            policy.reset(ids[changed])
            segments[changed] += 1
            student_obs, expert_obs = self.observation_views(obs)
            inputs = _map(
                student_obs, lambda t: t[selected.to(t.device)].detach().cpu().clone()
            )
            labels = expert.label(
                _map(expert_obs, lambda t: t[selected.to(t.device)]), selected
            )
            labels.validate(len(selected))
            target = labels.actions if labels.kind == "step" else labels.actions[:, 0]
            proposed = policy.act(
                _map(student_obs, lambda t: t[selected.to(t.device)]), selected
            )
            if (
                proposed.shape != target.shape
                or proposed.dtype != target.dtype
                or proposed.device != target.device
                or target.device != device
                or not torch.isfinite(proposed).all()
            ):
                raise ValueError(
                    "Student and expert action contracts differ or are nonfinite"
                )
            executed = dagger_actions(
                proposed,
                target,
                takeover=choose[selected],
                expert_available=torch.ones(
                    len(selected), dtype=torch.bool, device=device
                ),
                relabel_all=True,
            ).executed
            commands = torch.zeros(
                (n, *executed.shape[1:]), dtype=executed.dtype, device=device
            )
            commands[selected] = executed
            targets = labels.actions
            valid = labels.valid
            if labels.kind == "step":
                targets, valid = targets.unsqueeze(1), valid.unsqueeze(1)
            targets = targets.detach().cpu().clone()
            valid = valid.detach().cpu().clone()
            if self.on_labels:
                self.on_labels(
                    dict(
                        event="labels",
                        monotonic_ns=time.monotonic_ns(),
                        policy_version=request.policy_version,
                        episode_ids=(
                            (request.round_index << 32)
                            + offsets[selected]
                            + completed[selected]
                        )
                        .cpu()
                        .tolist(),
                        frame_indices=frames[selected].cpu().tolist(),
                    )
                )
            stage = self.stage(obs) if self.stage else torch.zeros_like(ids)
            stage = stage[selected.to(stage.device)].detach().cpu().clone()
            next_obs, _, terminated, truncated, info = self.env.step(commands)
            terminated = torch.as_tensor(
                terminated, device=device, dtype=torch.bool
            ).reshape(n)
            truncated = torch.as_tensor(
                truncated, device=device, dtype=torch.bool
            ).reshape(n)
            forced = (
                active
                & (frames + 1 >= self.max_episode_steps)
                & ~(terminated | truncated)
            )
            done = terminated | truncated | forced
            if self.outcome:
                success, known = self.outcome(info, done)
                success, known = torch.as_tensor(
                    success, device=device
                ), torch.as_tensor(known, device=device)
            elif isinstance(info, Mapping) and "success" in info:
                success = torch.as_tensor(info["success"], device=device)
                known = done.clone()
            else:
                success, known = torch.zeros_like(done), torch.zeros_like(done)
            if (
                success.shape != done.shape
                or known.shape != done.shape
                or success.dtype != torch.bool
                or known.dtype != torch.bool
            ):
                raise ValueError(
                    "Task outcomes must be per-lane Boolean success/known flags"
                )
            known &= done
            success = success & known
            # Future supervision cannot cross a known terminal or time-limit boundary.
            remaining = (self.max_episode_steps - frames[selected]).cpu()
            valid &= (
                torch.arange(valid.shape[1], device="cpu")[None, :] < remaining[:, None]
            )
            valid[done[selected].cpu(), 1:] = False
            targets[~valid] = 0
            cpu = lambda t: t[selected].detach().cpu().clone()
            record = dict(
                obs=inputs,
                targets=targets,
                label_valid=valid,
                executed=executed.detach().cpu().clone(),
                control_source=choose[selected].cpu().clone(),
                episode_id=cpu((request.round_index << 32) + offsets + completed),
                frame_index=cpu(frames),
                segment_id=cpu(segments),
                terminated=cpu(terminated),
                truncated=cpu(truncated | forced),
                task_success=cpu(success),
                outcome_known=cpu(known),
                round_index=torch.full(
                    (len(selected),),
                    request.round_index,
                    dtype=torch.long,
                    device="cpu",
                ),
                policy_version=torch.full(
                    (len(selected),),
                    request.policy_version,
                    dtype=torch.long,
                    device="cpu",
                ),
                target_kind=torch.full(
                    (len(selected),),
                    int(labels.kind == "chunk"),
                    dtype=torch.long,
                    device="cpu",
                ),
                source_kind=cpu(learner_prefix.long()),
                stage_id=stage,
                collection_index=torch.arange(
                    collection_index, collection_index + len(selected), device="cpu"
                ),
            )
            collection_index += len(selected)
            previous[active] = choose[active].to(torch.int8)
            learner_prefix[active] |= ~choose[active]
            frames[active] += 1
            completed[active & done] += 1
            resets = ids[done]
            if len(resets):
                frames[done] = 0
                previous[done] = -1
                segments[done] += 1
                learner_prefix[done] = False
                manual = done if not self.auto_reset else forced
                if manual.any():
                    next_obs, _ = self.env.reset(options={"reset_ids": ids[manual]})
                policy.reset(resets)
                expert.reset(resets)
            obs = next_obs
            yield record

    def collect_into(
        self,
        policy: PolicyAdapter,
        expert: ExpertPolicy,
        request: CollectionRequest,
        dataset: Any,
    ) -> None:
        """Append a request to the caller's cumulative dataset.

        Args:
            policy: Frozen student.
            expert: Queryable oracle.
            request: Complete collection budget.
            dataset: DaggerDataset receiving owned records.
        """
        for record in self.collect(policy, expert, request):
            dataset.append(record)


def _flatten(tree: Any) -> Iterator[torch.Tensor]:
    if isinstance(tree, torch.Tensor):
        yield tree
    else:
        for value in tree.values():
            yield from _flatten(value)
