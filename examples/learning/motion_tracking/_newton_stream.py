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

"""G1 physics interface for policies which already predict the full setpoint."""

from __future__ import annotations

from typing import Any, Sequence

import torch

__all__ = ["NewtonStream", "horizontal_error", "policy_context", "state_tuple"]


def state_tuple(state: dict[str, torch.Tensor]) -> tuple[torch.Tensor, ...]:
    """Root position, rotation and world velocities followed by joints."""
    return tuple(state[k] for k in ("pos", "rot", "v", "w", "q", "qd"))


def policy_context(context: torch.Tensor) -> torch.Tensor:
    """Convert EC encoder bias into the additive joint target offset."""
    if context.shape[-1] != 33:
        raise ValueError("Expected friction, 29 encoder biases and xyz COM.")
    return torch.cat((context[..., :1], -context[..., 1:30], context[..., 30:]), -1)


def horizontal_error(
    position: torch.Tensor, rotation: torch.Tensor, target: torch.Tensor
) -> torch.Tensor:
    """Return reference minus actual XY in the robot heading frame, in metres."""
    dx = target[..., 0] - position[..., 0]
    dy = target[..., 1] - position[..., 1]
    x, y = rotation[..., 0, 0], rotation[..., 1, 0]
    scale = torch.rsqrt(x * x + y * y + 1e-9)
    return torch.stack(((x * dx + y * dy) * scale, (x * dy - y * dx) * scale), -1)


class NewtonStream:
    """Own the simulator and preserve the pre-reset terminal state in replay."""

    def __init__(self, config: dict[str, Any]) -> None:
        from embodichain.lab.gym.utils.gym_utils import config_to_cfg
        from embodichain.lab.gym.utils.registration import build_env
        from embodichain.utils.utility import load_config

        gym = load_config(config["collection_env"])
        if (
            gym.get("physics") != "newton"
            or gym["id"] != "UnitreeG1MotionRL-v1"
            or gym["device"] != "cuda:0"
        ):
            raise ValueError("Expected UnitreeG1MotionRL-v1 on Newton cuda:0.")
        torch.manual_seed(config["seed"])
        torch.set_num_threads(4)
        gym["num_envs"] = config["num_envs"]
        options = gym["env"]["extensions"]["motion_tracking"]
        options.update(config.get("task_options", {}))
        options["clips"] = None
        options["randomize_com_once"] = True
        options.setdefault("compile_mode", config.get("compile_mode"))
        cfg = config_to_cfg(gym)
        cfg.init_rollout_buffer = False
        cfg.episode_context_in_info = False
        self.env = build_env(gym["id"], base_env_cfg=cfg)
        self.env.task.reference_weight.zero_()
        self.env.reset(seed=config["seed"])
        if (
            self.env.motion_cfg.domain_randomization
            and not self.env._torso_com_initialized
        ):
            raise RuntimeError("Initial G1 reset did not set the torso offsets.")
        self._initial_com = self.env._com_offset.clone()
        self._first = True
        self.invalid = torch.zeros((), dtype=torch.long, device=self.env.device)

    def validate(
        self,
        joints: Sequence[str],
        names: Sequence[str],
        lengths: Sequence[int],
        rest: Sequence[float],
        scale: Sequence[float],
        q: torch.Tensor,
    ) -> None:
        """Check frame addressing, reference samples and the joint control map."""
        m = self.env.motion
        if (
            tuple(joints) != tuple(self.env.motion_joint_names)
            or tuple(names) != tuple(m.names)
            or list(lengths) != m.lengths.tolist()
            or abs(m.dt - 0.02) > 1e-8
        ):
            raise ValueError(
                "The learner and collector must use identical G1 joints and clips at 50 Hz."
            )
        task = self.env.task
        for actual, expected in (
            (task.resting_position, rest),
            (task.action_scale, scale),
        ):
            torch.testing.assert_close(
                actual, actual.new_tensor(expected), rtol=1e-5, atol=1e-6
            )
        for first in range(0, m.num_frames, 65536):
            idx = torch.arange(
                first, min(first + 65536, m.num_frames), device=self.env.device
            )
            torch.testing.assert_close(m.frame(idx)["q"], q[idx], rtol=1e-5, atol=2e-5)

    def start(self) -> tuple[tuple[torch.Tensor, ...], torch.Tensor, torch.Tensor]:
        """Snapshot the post-reset state, current frame and context before acting."""
        torch.compiler.cudagraph_mark_step_begin()
        pre = self.env.capture_transition_start()
        xi = policy_context(pre["context"])
        if self._first:
            self._offset = xi[:, 1:30]
        return state_tuple(pre["state"]), pre["frame"].long(), xi

    def step(
        self, action: torch.Tensor
    ) -> tuple[
        tuple[torch.Tensor, ...], torch.Tensor, torch.Tensor, torch.Tensor | None
    ]:
        """Return the successor before reset, episode cut, reward and completed returns."""
        _, reward, terminated, truncated, info = self.env.step(action)
        after = info["transition"]
        if self._first:
            task = self.env.task
            expected = task.resting_position + task.action_scale * action + self._offset
            torch.testing.assert_close(
                after["target_qpos"], expected, rtol=1e-5, atol=1e-6
            )
            self._first = False
        self.invalid.add_((~after["usable"]).sum())
        done = (terminated | truncated).reshape(-1)
        return (
            state_tuple(after["state"]),
            done,
            reward.reshape(-1),
            info.get("completed_normalized_return"),
        )

    def close(self) -> None:
        """Release the owned Newton environment."""
        try:
            torch.testing.assert_close(
                self.env._com_offset, self._initial_com, rtol=0, atol=0
            )
        finally:
            self.env.close(exit_process=False)
