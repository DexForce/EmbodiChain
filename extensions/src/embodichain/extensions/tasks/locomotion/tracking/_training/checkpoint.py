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

"""Shared update-boundary state for motion training."""

from __future__ import annotations

from typing import Any

from embodichain.learning.rl.differentiable_trainer import DifferentiableTrainer
from embodichain.learning.rl.checkpoint import _capture_rng, _restore_rng

__all__: list[str] = []


def capture_training(session: Any, config: dict) -> dict:
    """Capture common trainer state once. Robot adapters add replay or physical rows."""
    t: DifferentiableTrainer = session.trainer
    return dict(
        schema=1,
        purpose="training",
        method=session.method,
        identity=session.identity,
        config=config,
        num_updates=t.num_updates,
        policy=t.policy.state_dict(),
        algorithm=t.algorithm.state_dict(),
        best=session.best,
        training_s=session.training_s,
        rng=_capture_rng(t.env.device),
        trainer=dict(
            global_step=t.global_step,
            num_updates=t.num_updates,
            rollout_index=t._rollout_index,
            num_skipped_updates=t.num_skipped_updates,
            bptt_state=t.bptt_strategy.state_dict(),
            episode_return=t._episode_return,
            episode_length=t._episode_length,
            returns=list(t.ret_window),
            lengths=list(t.len_window),
        ),
    )


def validate_training(session: Any, state: dict) -> None:
    """Validate before mutating policy, optimizer or environment state."""
    t = session.trainer
    saved = state["trainer"]
    count = saved["num_updates"]
    if state["method"] != session.method or count != state["num_updates"]:
        raise ValueError("Incompatible tracking checkpoint or update count")
    if state["schedule"]["policy_updates"] != count:
        raise ValueError("Checkpoint policy and world-model counters differ")
    t.bptt_strategy.validate_state_dict(saved["bptt_state"], t.cfg)
    t.algorithm.validate_state_dict(state["algorithm"])


def restore_training(session: Any, state: dict) -> None:
    """Restore the validated trainer state."""
    t = session.trainer
    t.policy.load_state_dict(state["policy"])
    t.algorithm.load_state_dict(state["algorithm"])
    session.training_s = state["training_s"]
    session.best = state["best"]
    saved = state["trainer"]
    t.global_step = saved["global_step"]
    t.num_updates = saved["num_updates"]
    t._rollout_index = saved["rollout_index"]
    t.num_skipped_updates = saved["num_skipped_updates"]
    t.bptt_strategy.load_state_dict(saved["bptt_state"], t.cfg)
    t._episode_return.copy_(saved["episode_return"])
    t._episode_length.copy_(saved["episode_length"])
    for window, key in ((t.ret_window, "returns"), (t.len_window, "lengths")):
        window.clear()
        window.extend(saved[key])
    _restore_rng(state["rng"], t.env.device)
