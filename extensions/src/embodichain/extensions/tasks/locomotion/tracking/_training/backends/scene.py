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

"""Manager-driven physical collection and tensor learning environment."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from typing import TYPE_CHECKING, Any

import torch
from embodichain.data import get_data_path
from embodichain.lab.gym.utils.gym_utils import config_to_cfg
from embodichain.lab.gym.utils.registration import build_env
from embodichain.learning.rl.differentiable_trainer import DifferentiableTrainerCfg
from embodichain.learning.rl.runtime import build_learning_policy_runtime
from ...motion_model import replay_motion_starts
from ..learning.world import build_algorithm

if TYPE_CHECKING:
    from ..session import MotionTraining

__all__: list[str] = []


class SceneBackend:
    """Keep managed world state in Gym and refill replay on restart."""

    policy_boundary = False

    def __init__(self, gym: dict, flow: dict) -> None:
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = flow.get("tf32", False)
        torch.backends.cudnn.allow_tf32 = flow.get("tf32", False)
        options = gym["env"]["extensions"]["motion_tracking"]
        options.setdefault("compile_mode", flow.get("compile_mode"))
        cfg = config_to_cfg(gym)
        cfg.episode_context_in_info = flow.get("episode_context_in_info", False)
        cfg.init_rollout_buffer = False
        self.runtime = None
        self.env = build_env(gym["id"], base_env_cfg=cfg)
        try:
            self.env.reset(seed=flow["seed"])
        except BaseException:
            self.env.close()
            raise
        self.sampler = self.env.start_sampler
        self.motion_path = Path(get_data_path(self.env.motion_cfg.motion_path))

    def setup(self, run: MotionTraining, policy: dict) -> None:
        """Construct the dynamics model before seeding the scene policy."""
        e, flow = self.env, run.workflow
        run.build_world(
            policy_action=(e.task.dof, torch.float32), usable=(None, torch.bool)
        )
        batch = flow["learning_batch"]
        learning_env = dict(
            name="MotionTrackingModelRL",
            cfg=dict(horizon=flow["horizon"], compile_mode=flow.get("compile_mode")),
        )
        self.runtime = build_learning_policy_runtime(
            {
                "trainer": dict(learning_env=learning_env, num_envs=batch),
                "policy": policy,
            },
            num_envs=batch,
            device=e.device,
            resources=dict(
                model=run.model,
                motion=e.motion,
                task=e.task,
                start_provider=lambda: replay_motion_starts(
                    run.replay, batch, e.task, e.motion
                ),
            ),
        )
        run.policy = self.runtime.policy
        run.algorithm = build_algorithm(run.config["algorithm"], run.policy, e.device)
        run.bind(
            self.runtime.env,
            DifferentiableTrainerCfg(
                rollout_mode="complete", deterministic_actions=True
            ),
        )

    def identity(self) -> dict:
        task = self.env.motion_cfg.to_dict()
        task.pop("compile_mode", None)
        return dict(position_target_limits="unclamped_pd", task=task)

    def capture(self, run: MotionTraining) -> dict:
        return dict(
            replay_rng=run.replay.generator.get_state(),
            imagination_rng=run.imagined._generator.get_state(),
            environment_rng={
                name: gen.get_state()
                for name, gen in self.env._component_generators.items()
            },
        )

    def restore(self, run: MotionTraining, state: dict) -> None:
        run.replay.generator.set_state(state["replay_rng"].cpu())
        run.imagined._generator.set_state(state["imagination_rng"].cpu())
        for name, rng in state["environment_rng"].items():
            self.env.get_generator(name).set_state(rng.cpu())
        self.env.reset()

    def evaluate(self, run: MotionTraining, label: str, cap: int | None) -> dict:
        """Isolate the evaluation scene from the active simulator process."""
        checkpoint = run.output / f"policy-{run.index:06d}.pt"
        if run.index == 0 or not checkpoint.is_file():
            run.save_policy(checkpoint)
        path = run.output / f"evaluation-{label}.json"
        subprocess.run(
            [
                sys.executable,
                "-m",
                __package__.rsplit(".", 1)[0] + ".evaluation.runner",
                str(checkpoint),
                "--output",
                str(path),
                *(["--max-steps", str(cap - 1)] if cap is not None else []),
            ],
            check=True,
        )
        return json.loads(path.read_text())

    @staticmethod
    def evaluate_checkpoint(*, num_envs: int | None, **kwargs: Any) -> dict:
        from ..evaluation.scene import evaluate

        if num_envs is not None:
            raise ValueError(
                "Scene evaluation allocates one environment per reference clip"
            )
        return evaluate(**kwargs)

    def close(self) -> None:
        if self.runtime is not None:
            self.runtime.close()
        self.env.close()
