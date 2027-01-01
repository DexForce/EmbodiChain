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
"""Policy architectures shared by training and checkpoint replay."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from torch import nn

if TYPE_CHECKING:
    from embodichain.learning.rl.policies import ActorCritic, ActorOnly

__all__ = ["build_loco_mlp", "build_loco_actor_critic", "build_loco_actor_only"]


def build_loco_mlp(
    in_dim: int,
    out_dim: int,
    hidden: tuple[int, ...],
    *,
    last_scale: float = 0.05,
    activation: type[nn.Module] = nn.ELU,
    layer_norm: bool = False,
) -> nn.Sequential:
    """Build the mean or value network with orthogonal initialization.

    Args:
        in_dim: Input width.
        out_dim: Number of output coordinates.
        hidden: Width of each hidden layer.
        last_scale: Gain of the linear output layer.
        activation: Activation after each hidden layer.
        layer_norm: Normalize hidden preactivations in the residual world model.

    Returns:
        A network with a linear output.
    """
    # The original runs initialized each layer before allocating the next.
    # Initializing a complete MLP afterwards assigns different weights per seed.
    layers: list[nn.Module] = []
    d = in_dim
    for h in hidden:
        lin = nn.Linear(d, h)
        nn.init.orthogonal_(lin.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(lin.bias)
        layers.append(lin)
        if layer_norm:
            layers.append(nn.LayerNorm(h))
        layers.append(activation())
        d = h
    head = nn.Linear(d, out_dim)
    if last_scale == 0.0:
        nn.init.zeros_(head.weight)
    else:
        nn.init.orthogonal_(head.weight, gain=last_scale)
    nn.init.zeros_(head.bias)
    layers.append(head)
    return nn.Sequential(*layers)


def build_loco_actor_critic(
    obs_dim: int,
    act_dim: int,
    device: torch.device,
    *,
    hidden: tuple[int, ...],
    initial_std: float = 1.0,
    actor_obs_norm: bool = True,
    critic_obs_norm: bool = True,
    output_gain: float | None = None,
    distributional_critic: bool = False,
    critic_num_ensembles: int = 2,
    critic_num_bins: int = 32,
    critic_v_min: float = -4.0,
    critic_v_max: float = 20.0,
    critic_use_symlog: bool = False,
    critic_layer_norm: bool = True,
    z2_symmetry: tuple[list[int], list[float], list[int], list[float]] | None = None,
) -> ActorCritic:
    """Build independent Gaussian actor and scalar or distributional twin critic.

    Args:
        obs_dim: Number of observation features.
        act_dim: Action dimension.
        device: Model destination.
        hidden: Hidden widths used in each network.
        initial_std: Initial standard deviation of action sampling.
        actor_obs_norm: Normalize observations inside the actor.
        critic_obs_norm: Normalize observations inside the critic.
        output_gain: Optional common gain for the actor and critic output layers.
            The historical gains are 0.05 for the actor and 1.0 for the critic.
        distributional_critic: Use :class:`DistributionalTwinCritic` (HL-Gauss).
        critic_num_ensembles: Number of independent critic heads when distributional.
        critic_num_bins: Number of categorical HL-Gauss value bins.
        critic_v_min: Lower bound of value support.
        critic_v_max: Upper bound of value support.
        critic_use_symlog: Use symlog/symexp value transform in HL-Gauss.
        critic_layer_norm: Use LayerNorm inside distributional critic trunks.
        z2_symmetry: Optional ``(obs_perm, obs_sign, act_perm, act_sign)`` for
            exact left-right equivariant actor wrapping via :class:`Z2SymmetricWrapper`.

    Returns:
        An EmbodiChain actor-critic policy.
    """
    from embodichain.learning.rl.policies import ActorCritic

    actor_gain, critic_gain = (
        (0.05, 1.0) if output_gain is None else (output_gain, output_gain)
    )
    actor: nn.Module = build_loco_mlp(obs_dim, act_dim, hidden, last_scale=actor_gain)
    if z2_symmetry is not None:
        from embodichain.learning.models.symmetric_mlp import Z2SymmetricWrapper

        obs_perm, obs_sign, act_perm, act_sign = z2_symmetry
        actor = Z2SymmetricWrapper(actor, obs_perm, obs_sign, act_perm, act_sign)

    if distributional_critic:
        from embodichain.learning.models.distributional_critic import (
            DistributionalTwinCritic,
        )

        critic: nn.Module = DistributionalTwinCritic(
            obs_dim,
            hidden,
            num_critics=critic_num_ensembles,
            num_bins=critic_num_bins,
            v_min=critic_v_min,
            v_max=critic_v_max,
            use_symlog=critic_use_symlog,
            activation="elu",
            use_layer_norm=critic_layer_norm,
            orthogonal_init=True,
        )
    else:
        critic = build_loco_mlp(obs_dim, 1, hidden, last_scale=critic_gain)

    return ActorCritic(
        obs_dim=obs_dim,
        action_dim=act_dim,
        device=device,
        actor=actor,
        critic=critic,
        actor_obs_normalization=actor_obs_norm,
        critic_obs_normalization=critic_obs_norm,
        initial_action_std=initial_std,
        action_std_range=(0.05, 2.0),
    ).to(device)


def build_loco_actor_only(
    obs_dim: int,
    act_dim: int,
    device: torch.device,
    *,
    hidden: tuple[int, ...],
    initial_std: float = 0.2,
) -> ActorOnly:
    """Build the actor-only policy used by analytic policy gradients.

    Args:
        obs_dim: Number of observation features.
        act_dim: Action dimension.
        device: Model destination.
        hidden: Hidden widths of the mean network.
        initial_std: Initial standard deviation if the policy learns exploration.

    Returns:
        An EmbodiChain policy without a value function.
    """
    from embodichain.learning.rl.policies import ActorOnly

    actor = build_loco_mlp(obs_dim, act_dim, hidden, last_scale=0.05)
    pol = ActorOnly(
        obs_dim=obs_dim,
        action_dim=act_dim,
        device=device,
        actor=actor,
    ).to(device)
    if hasattr(pol, "log_std") and isinstance(pol.log_std, nn.Parameter):
        with torch.no_grad():
            pol.log_std.fill_(math.log(initial_std))
    return pol
