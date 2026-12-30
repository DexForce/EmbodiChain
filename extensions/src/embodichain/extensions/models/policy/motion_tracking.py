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

"""Goal-conditioned motion policy and privileged value model."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import MISSING
from typing import Any

from gymnasium import spaces
import torch
from torch import nn
from tensordict import TensorDict

from embodichain.learning.models.mlp import MLP
from embodichain.learning.models.normalizer import EmpiricalNormalizer
from embodichain.learning.rl.policies import Policy, register_policy
from embodichain.utils import configclass

__all__ = ["MotionTrackingPolicyCfg", "MotionTrackingPolicy"]


@configclass
class MotionTrackingPolicyCfg:
    """Dimensions, normalization and MLPs of a deterministic tracking policy.

    Optional ``reflection`` contains one-based signed observation and action
    permutations used both during training and for deterministic inference.
    With ``twin_critic``, two independent heads share the input statistics.
    Alternatively, ``critic_bins`` selects a histogram of values between
    ±``critic_limit``. The decoder may receive the first ``near_frames``
    normalized targets and fixed-scale ``body_dim`` local tracking features.
    """

    history_dim: int = MISSING
    goal_dim: int = MISSING
    critic_dim: int = MISSING
    action_dim: int = MISSING
    latent_dim: int = 128
    encoder_hidden: tuple[int, ...] = (2048, 1024, 512, 256)
    decoder_hidden: tuple[int, ...] = (2048, 1024, 512, 256)
    critic_hidden: tuple[int, ...] = (256, 128)
    normalization_epsilon: float = 1e-2
    amp_bfloat16: bool = False
    twin_critic: bool = False
    near_frames: int = 0
    body_dim: int = 0
    critic_bins: int = 0
    critic_limit: float = 0.0
    reflection: dict[str, list[int]] | None = None


class _HistogramLoss(nn.Module):
    """HL-Gauss with a 0.75-bin standard deviation and truncated tails."""

    def __init__(self, bins: int, limit: float) -> None:
        super().__init__()
        self.limit = limit
        self.scale = bins / (1.5 * limit * 2**0.5)
        edges = torch.linspace(-limit, limit, bins + 1)
        self.register_buffer("edges", edges, persistent=False)
        self.register_buffer(
            "centers", (edges[1:] + edges[:-1]) * 0.5, persistent=False
        )

    def labels(self, target: torch.Tensor) -> torch.Tensor:
        bounded = target.clamp(-self.limit, self.limit).unsqueeze(-1)
        cdf = ((self.edges - bounded) * self.scale).erf()
        mass = cdf.diff(dim=-1).clamp_min_(0)
        return mass / mass.sum(-1, keepdim=True).clamp_min_(1e-12)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return -(self.labels(target) * logits.log_softmax(-1)).sum(-1)


class _GoalActor(nn.Module):
    def __init__(self, cfg: MotionTrackingPolicyCfg) -> None:
        super().__init__()
        self.cfg = cfg
        # One preview frame contains translation, rotation-6D, joints and root twist.
        self.near_dim = cfg.near_frames * (15 + 2 * cfg.action_dim)
        if self.near_dim > cfg.goal_dim:
            raise ValueError("near_frames exceeds the available motion preview")
        if cfg.reflection is not None:
            for key, size in (
                ("observation", cfg.history_dim + cfg.goal_dim + cfg.body_dim),
                ("action", cfg.action_dim),
            ):
                # Signed one-based indices preserve sign even at column zero.
                mapping = torch.as_tensor(cfg.reflection[key], dtype=torch.long)
                index, sign = mapping.abs() - 1, mapping.sign()
                if (
                    mapping.shape != (size,)
                    or not torch.equal(index.sort().values, torch.arange(size))
                    or not torch.equal(index[index], torch.arange(size))
                    or not torch.equal(sign[index], sign)
                ):
                    raise ValueError("Actor reflection must be a signed involution")
                self.register_buffer(key + "_index", index, persistent=False)
                self.register_buffer(key + "_sign", sign.float(), persistent=False)
        self.obs_norm = EmpiricalNormalizer(
            cfg.history_dim, cfg.normalization_epsilon, variance_epsilon=True, clip=10.0
        )
        self.goal_norm = EmpiricalNormalizer(
            cfg.goal_dim, cfg.normalization_epsilon, variance_epsilon=True, clip=10.0
        )
        self.encoder = MLP(cfg.goal_dim, cfg.latent_dim, cfg.encoder_hidden)
        self.decoder = MLP(
            cfg.latent_dim + cfg.history_dim + self.near_dim + cfg.body_dim,
            cfg.action_dim,
            cfg.decoder_hidden,
        )
        nn.init.orthogonal_(self.decoder[-1].weight, gain=0.01)
        nn.init.zeros_(self.decoder[-1].bias)

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        if self.cfg.reflection is None:
            return self._predict(observation)
        # Average both orientations after the shared network. Reflection
        # precedes normalization, so learned statistics need no symmetry.
        reflected = (
            observation.index_select(-1, self.observation_index) * self.observation_sign
        )
        direct, twin = self._predict(torch.stack((observation, reflected))).unbind(0)
        return 0.5 * (
            direct + twin.index_select(-1, self.action_index) * self.action_sign
        )

    def _predict(self, observation: torch.Tensor) -> torch.Tensor:
        history, goal, body = observation.split(
            (self.cfg.history_dim, self.cfg.goal_dim, self.cfg.body_dim), -1
        )
        history, goal = self.obs_norm(history), self.goal_norm(goal)
        with (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if self.cfg.amp_bfloat16 and observation.is_cuda
            else nullcontext()
        ):
            latent = self.encoder(goal).float().tanh()
            fields = (latent, history)
            if self.near_dim:
                fields += (goal[..., : self.near_dim],)
            if self.cfg.body_dim:
                fields += (body,)
            return self.decoder(torch.cat(fields, -1)).float()


class MotionTrackingPolicy(Policy):
    """Deterministic goal encoder/decoder with a separately optimized critic.

    Actor observations concatenate oldest-first proprioceptive history, future
    goals and optional body errors derived from those inputs. The task supplies
    separate privileged critic observations. Exploration noise
    belongs to environment collection; the policy has no learned action variance.
    Normalization updates are explicit and are checkpointed with network weights.
    """

    actor_obs_groups = ("policy",)
    critic_obs_groups = ("critic",)
    uses_separate_critic_obs = True
    # Sampling needs only the actor observation, even under full BPTT.
    defer_critic_observation = True
    # Each head is a per-row MLP with externally updated observation statistics.
    critic_is_rowwise = True

    def __init__(
        self, cfg: MotionTrackingPolicyCfg, device: torch.device | str = "cpu"
    ) -> None:
        super().__init__()
        cfg.validate()
        if (
            min(
                cfg.history_dim,
                cfg.goal_dim,
                cfg.critic_dim,
                cfg.action_dim,
                cfg.latent_dim,
            )
            < 1
        ):
            raise ValueError("Tracking model dimensions must be positive.")
        if any(
            type(v) is not int or v < 0
            for v in (cfg.critic_bins, cfg.near_frames, cfg.body_dim)
        ):
            raise ValueError(
                "critic_bins, near_frames and body_dim must be nonnegative integers"
            )
        if cfg.critic_bins and (
            cfg.twin_critic
            or cfg.critic_bins < 3
            or not 0 < cfg.critic_limit < float("inf")
        ):
            raise ValueError(
                "A histogram critic requires one head, at least three bins and a finite positive critic_limit"
            )
        self.cfg = cfg
        self.device = torch.device(device)
        self.obs_dim = self.actor_obs_dim = (
            cfg.history_dim + cfg.goal_dim + cfg.body_dim
        )
        self.critic_obs_dim, self.action_dim = cfg.critic_dim, cfg.action_dim
        self.actor = _GoalActor(cfg)
        self.critic_obs_normalizer = EmpiricalNormalizer(
            cfg.critic_dim, cfg.normalization_epsilon, variance_epsilon=True, clip=10.0
        )
        self.critic = MLP(cfg.critic_dim, cfg.critic_bins or 1, cfg.critic_hidden)
        self.critic_normalization_hook = None
        self.critic_criterion = None
        if cfg.critic_bins:
            self.critic_criterion = _HistogramLoss(cfg.critic_bins, cfg.critic_limit)
            # Start with a zero-value Gaussian prior. Fixed RMS normalization
            # preserves signed mirror symmetry without extra learned parameters.
            for i in reversed(range(len(self.critic) - 1)):
                layer = self.critic[i]
                if isinstance(layer, nn.Linear):
                    self.critic.insert(
                        i + 1,
                        nn.RMSNorm(
                            layer.out_features, eps=1e-6, elementwise_affine=False
                        ),
                    )
            with torch.no_grad():
                bias = (self.critic_criterion.labels(torch.tensor(0.0)) + 1e-6).log()
                self.critic[-1].weight.zero_()
                self.critic[-1].bias.copy_(bias - bias.mean())
        if cfg.twin_critic:
            self.critic = nn.ModuleList(
                [self.critic, MLP(cfg.critic_dim, 1, cfg.critic_hidden)]
            )
        self.to(self.device)

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        obs_space: spaces.Space,
        action_space: spaces.Space,
        device: torch.device,
    ) -> MotionTrackingPolicy:
        """Build from task dimensions and validate observation spaces.

        Args:
            config: Policy block with model dimensions and architecture in ``cfg``.
            obs_space: Named actor and critic observation spaces.
            action_space: Flat continuous action space.
            device: Device for model parameters and normalization buffers.

        Returns:
            Policy compatible with the supplied observation and action spaces.
        """
        if not isinstance(obs_space, spaces.Dict) or not isinstance(
            action_space, spaces.Box
        ):
            raise TypeError(
                "Motion tracking requires Dict observations and Box actions."
            )
        values = dict(config.get("cfg", {}))
        for name in ("encoder_hidden", "decoder_hidden", "critic_hidden"):
            if name in values:
                values[name] = tuple(values[name])
        cfg = MotionTrackingPolicyCfg(**values)
        cfg.validate()
        expected = {
            "policy": cfg.history_dim + cfg.goal_dim + cfg.body_dim,
            "critic": cfg.critic_dim,
        }
        if any(
            key not in obs_space.spaces or obs_space[key].shape != (size,)
            for key, size in expected.items()
        ) or action_space.shape != (cfg.action_dim,):
            raise ValueError(
                "Tracking policy dimensions differ from environment spaces."
            )
        return cls(cfg, device)

    def optimization_parameter_groups(
        self,
    ) -> tuple[tuple[nn.Parameter, ...], tuple[nn.Parameter, ...]]:
        """Return disjoint actor and critic weights."""
        return tuple(self.actor.parameters()), tuple(self.critic.parameters())

    def forward(
        self, tensordict: TensorDict, deterministic: bool = False
    ) -> TensorDict:
        """Write deterministic actions; noise is supplied by the environment."""
        tensordict["action"] = self.actor(tensordict["obs"])
        return tensordict

    def get_differentiable_action(
        self, tensordict: TensorDict, deterministic: bool = False
    ) -> TensorDict:
        """Evaluate the actor with its state and parameter graph intact."""
        return self.forward(tensordict, deterministic)

    def get_value(self, tensordict: TensorDict) -> TensorDict:
        """Decode a scalar, a histogram mean or twin values with a pessimistic bootstrap."""
        value = self.critic_obs_normalizer(tensordict["critic_obs"])
        with (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if self.cfg.amp_bfloat16 and value.is_cuda
            else nullcontext()
        ):
            if self.cfg.twin_critic:
                heads = torch.cat([net(value) for net in self.critic], -1).float()
                tensordict["value_heads"] = heads
                tensordict["value"] = heads.mean(-1)
                tensordict["actor_value"] = heads.amin(-1)
            else:
                logits = self.critic(value).float()
                if self.critic_criterion is None:
                    tensordict["value"] = logits.squeeze(-1)
                else:
                    tensordict["value_logits"] = logits
                    tensordict["value"] = (
                        logits.softmax(-1) * self.critic_criterion.centers
                    ).sum(-1)
        return tensordict

    def evaluate_actions(self, tensordict: TensorDict) -> TensorDict:
        """Reject likelihood-based updates for this deterministic policy."""
        raise NotImplementedError("MotionTrackingPolicy uses pathwise APG updates.")

    @torch.no_grad()
    def update_actor_normalization(self, observation: torch.Tensor) -> None:
        """Merge measured history and clean goals before collecting actions."""
        history, goal, _ = observation.reshape(-1, self.obs_dim).split(
            (self.cfg.history_dim, self.cfg.goal_dim, self.cfg.body_dim), -1
        )
        self.actor.obs_norm.update(history)
        self.actor.goal_norm.update(goal)

    @torch.no_grad()
    def update_critic_normalization(self, observation: torch.Tensor) -> None:
        """Merge detached imagined critic inputs after actor backpropagation."""
        self.critic_obs_normalizer.update(observation.reshape(-1, self.critic_obs_dim))
        if self.critic_normalization_hook is not None:
            self.critic_normalization_hook(self.critic_obs_normalizer)

    def get_extra_state(self) -> dict[str, Any]:
        """Save the model configuration used to interpret network weights."""
        config = self.cfg.to_dict()
        for key in (
            "twin_critic",
            "near_frames",
            "body_dim",
            "critic_bins",
            "critic_limit",
        ):
            if not config[key]:
                config.pop(key)
        if self.cfg.reflection is None:
            config.pop("reflection")
        return config

    def set_extra_state(self, state: dict[str, Any]) -> None:
        """Reject checkpoints with a different model/normalization identity."""
        identity = dict(state)
        current = self.get_extra_state()
        identity.pop("amp_bfloat16", None)
        current.pop("amp_bfloat16", None)
        if identity != current:
            raise ValueError("Tracking policy checkpoint configuration differs.")


register_policy("motion_tracking", MotionTrackingPolicy)
