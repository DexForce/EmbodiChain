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

"""Value tails and empirical policy change limits for differentiable manipulation."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch

__all__ = ["window_return", "limit_policy_change", "choose_step"]


def window_return(
    rewards: torch.Tensor,
    terminated: torch.Tensor,
    truncated: torch.Tensor,
    values: torch.Tensor,
    gamma: float,
    *,
    score: torch.Tensor | None = None,
    baseline: torch.Tensor | None = None,
) -> torch.Tensor:
    """Average discounted return across environments, restarting at each reset.

    Values are predicted from the *pre-reset*, post-action observation of
    each step. A genuine terminal dominates a coincident timeout. Stop model
    parameter gradients on the critic, retaining derivatives of its inputs.
    The optional score handles a detached, sampled gripper exactly once.
    Its baseline may only depend on observations before the action.
    """
    if rewards.ndim != 2 or not rewards.shape[0] or not 0 <= gamma <= 1:
        raise ValueError("Expected a nonempty time-by-world tensor and gamma in [0,1]")
    if any(item.shape != rewards.shape for item in (values, terminated, truncated)):
        raise ValueError("Value and boundary tensors must match rewards")
    if terminated.dtype != torch.bool or truncated.dtype != torch.bool:
        raise TypeError("Episode boundary masks must be boolean")
    if (score is None) != (baseline is None) or (
        score is not None
        and (score.shape != rewards.shape or baseline.shape != rewards.shape)
    ):
        raise ValueError("Supply matching log probabilities and pre-action values")
    done = terminated | truncated
    boundary = truncated.clone()
    boundary[-1] = True
    adjusted = rewards + gamma * torch.where(boundary & ~terminated, values, 0.0)
    with torch.no_grad():
        weight = torch.ones_like(rewards)
        for t in range(1, len(weight)):
            weight[t] = torch.where(done[t - 1], 1.0, gamma * weight[t - 1])
        if score is not None:
            ret = torch.empty_like(rewards)
            tail = torch.zeros_like(rewards[0])
            for t in reversed(range(len(weight))):
                tail = adjusted[t] + gamma * torch.where(done[t], 0.0, tail)
                ret[t] = tail
            advantage = ret - baseline
    if score is not None:
        adjusted = adjusted + (score - score.detach()) * advantage
    return (adjusted * weight).sum(0).mean()


@torch.no_grad()
def limit_policy_change(
    params: Sequence[torch.Tensor],
    before: Sequence[torch.Tensor],
    evaluate_kl: Callable[[], torch.Tensor],
    limits: torch.Tensor,
    attempts: int = 10,
) -> tuple[float, torch.Tensor]:
    """Backtrack the actual Adam proposal until every measured KL is in range.

    The callback must use the same state samples on each attempt. Return
    zero and restore parameters on rejection. The caller then restores
    optimizer moments. Never accept a nonfinite proposal.
    """
    if len(params) != len(before) or not params or attempts < 1:
        raise ValueError("Missing previous parameters or invalid attempt count")

    def restore() -> None:
        for p, old in zip(params, before, strict=True):
            p.copy_(old)

    try:
        for i in range(attempts):
            kl = evaluate_kl()
            if kl.shape != limits.shape:
                raise ValueError("KL and limit shapes must match")
            if bool((torch.isfinite(kl) & (kl <= limits) & (kl >= 0)).all()):
                return 2.0 ** (-i), kl
            for p, old in zip(params, before, strict=True):
                p.lerp_(old, 0.5)
    except BaseException:
        restore()
        raise
    restore()
    return 0.0, evaluate_kl()


def choose_step(returns: torch.Tensor, feasible: torch.Tensor) -> int:
    """Compare unchanged, proposed and reflected updates on paired training episodes.

    For a displacement to win, its mean improvement must exceed one
    standard error of paired differences. Prefer the baseline on ties.
    This is a conservative training heuristic, not a hypothesis test.
    """
    if returns.ndim != 2 or returns.shape[0] != 3 or returns.shape[1] < 2:
        raise ValueError("Expected three policies and paired episodes")
    if feasible.shape != (3,) or feasible.dtype != torch.bool or not feasible[0]:
        raise ValueError("The unchanged policy must be feasible")
    if not torch.isfinite(returns).all():
        raise ValueError("Nonfinite training episode")
    delta = returns - returns[:1]
    benefit = delta.mean(1) - delta.std(1) / (returns.shape[1] ** 0.5)
    return int(benefit.masked_fill(~feasible, -torch.inf).argmax())
