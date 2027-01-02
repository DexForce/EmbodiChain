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
"""Collect one episode per held-out scene with EmbodiChain's balanced evaluator."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from embodichain.learning.rl.evaluation import evaluate_episodes, infer_policy_action

if TYPE_CHECKING:
    from ..envs.env import IsaacVelocityDiffEnv
    from .trajectory import Trajectory

__all__ = ["collect_scenes"]


class _SceneBatch:
    """Keep velocity statistics through the first ending in each vector row."""

    def __init__(
        self, env: IsaacVelocityDiffEnv, horizon: int, trace: Trajectory | None
    ) -> None:
        self.env, self.horizon, self.trace = env, horizon, trace
        self.num_envs, self.device = env.num_envs, env.device
        self.rough = env.spec.terrain_mode == "rough_hfield"
        self.action_clip = float(env.spec.action_clip)
        self.zero = torch.zeros(self.num_envs, device=self.device)
        self.totals = torch.zeros(
            15, self.num_envs, device=self.device, dtype=torch.float32
        )
        self.has_gait_telemetry = False
        self.alive = torch.ones(self.num_envs, device=self.device, dtype=torch.bool)
        self.index = 0

    def reset(self, *, seed: int) -> tuple[torch.Tensor, dict]:
        self.obs, info = self.env.reset(seed=seed)
        if self.rough:
            terrain = getattr(self.env, "_terrain_level", None)
            self.levels = (
                terrain.detach().clone()
                if terrain is not None
                else torch.zeros_like(self.alive, dtype=torch.long)
            )
        return self.obs, info

    def step(self, action: torch.Tensor) -> tuple:
        action = action.clamp(-self.action_clip, self.action_clip)
        if self.trace is not None and self.index == 0:
            self.trace.begin(self.obs, action)
        self.obs, reward, failed, timeout, info = self.env.step(action)
        self.index += 1
        if self.trace is not None:
            self.trace.append(info, self.alive, failed, timeout)

        # Apply the mask before retiring rows. The terminal step counts, while
        # NaN or infinite readings from an unstable scene contribute zero.
        slip = info["foot_slip_speed"]
        if "tilt_deg" in info:
            self.has_gait_telemetry = True
        readings = torch.stack(
            (
                info.get("isaac_raw_reward", reward),
                info["error_vel_xy"],
                info["error_vel_yaw"],
                slip,
                info.get("contact_slip_speed", slip),
                info["mech_power"] * self.env.step_dt,
                info["step_dist"],
                info.get("stumbling", self.zero),
                failed,
                info.get("tilt_deg", self.zero),
                info.get("pelvis_height_ratio", self.zero),
                info.get("ankle_dev_rad", self.zero),
                info.get("foot_contact_l", self.zero),
                info.get("foot_contact_r", self.zero),
                info.get("foot_touchdown_l", self.zero),
            )
        )
        readings.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
        self.totals.add_(readings.masked_fill_(~self.alive, 0))
        self.alive = self.alive & ~(failed | timeout)
        if self.index == self.horizon:
            timeout = torch.ones_like(timeout)
        return (
            self.obs,
            torch.nan_to_num(reward, nan=0.0, posinf=0.0, neginf=0.0),
            failed,
            timeout,
            {},
        )

    def evaluate(
        self, policy: torch.nn.Module, normalizer: Any, seed: int
    ) -> dict[str, torch.Tensor]:
        transform = normalizer.normalize if normalizer is not None else None
        records = [(0.0, 0)] * self.num_envs

        def record(episode: dict[str, Any]) -> None:
            # Restore reset order before slicing the last batch or grouping by level.
            records[episode["env_id"]] = (episode["return"], episode["length"])
            if (
                self.trace is not None
                and episode["global_episode_index"] + 1 == self.num_envs
            ):
                # Historical recordings check for completion every 25 steps.
                # Preserve their masked tail while the policy is still in eval mode.
                while self.index < self.horizon and self.index % 25:
                    action = infer_policy_action(
                        policy,
                        self.obs,
                        device=self.device,
                        num_envs=self.num_envs,
                        observation_transform=transform,
                    )
                    self.step(action)

        evaluate_episodes(
            policy=policy,
            env=self,
            device=self.device,
            num_episodes=self.num_envs,
            episode_allocation="balanced",
            observation_transform=transform,
            seed=seed,
            on_scored_episode=record,
        )
        ret, steps = torch.tensor(records, dtype=torch.float32).unbind(dim=1)
        (
            raw,
            xy,
            yaw,
            slip,
            contact,
            work,
            dist,
            stumble,
            failed,
            tilt_deg,
            pelvis_ratio,
            ankle_dev,
            foot_c_l,
            foot_c_r,
            foot_td_l,
        ) = self.totals
        denom = steps.to(self.device).clamp_min(1.0)
        result = dict(
            ret=ret,
            raw_ret=raw,
            surv=failed == 0,
            steps=steps,
            err_xy=xy / denom,
            err_yaw=yaw / denom,
            slip=slip / denom,
            contact_slip=contact / denom,
            work=work,
            dist=dist,
        )
        if self.has_gait_telemetry:
            result.update(
                tilt_deg=tilt_deg / denom,
                pelvis_ratio=pelvis_ratio / denom,
                ankle_dev=ankle_dev / denom,
                duty_l=foot_c_l / denom,
                duty_r=foot_c_r / denom,
                step_hz=foot_td_l / (denom * float(self.env.step_dt)),
            )
        if self.rough:
            result.update(stumble=stumble / denom, tlevel=self.levels)
        return {name: value.cpu() for name, value in result.items()}


def collect_scenes(
    env: IsaacVelocityDiffEnv,
    policy: torch.nn.Module,
    *,
    normalizer: Any,
    count: int,
    seed: int,
    horizon: int,
    trace: Trajectory | None,
) -> dict[str, torch.Tensor]:
    """Evaluate fresh scene batches with the benchmark's reset and noise settings.

    Args:
        env: DexSim environment with same-step resets.
        policy: Actor used for deterministic inference.
        normalizer: Optional frozen observation statistics.
        count: Number of scenes to retain in reset order.
        seed: Initial evaluation seed.
        horizon: Maximum number of control steps per scene.
        trace: Optional recorder for a single full batch.

    Returns:
        Per-scene CPU tensors in reset order.
    """
    previous = env.enable_obs_noise, env.enable_push
    batches = []
    env.enable_obs_noise = env.enable_push = False
    try:
        for index in range((count + env.num_envs - 1) // env.num_envs):
            batch = _SceneBatch(env, horizon, trace)
            batches.append(batch.evaluate(policy, normalizer, seed + 1009 * index))
    finally:
        env.enable_obs_noise, env.enable_push = previous
    return {
        name: torch.cat([batch[name] for batch in batches])[:count]
        for name in batches[0]
    }
