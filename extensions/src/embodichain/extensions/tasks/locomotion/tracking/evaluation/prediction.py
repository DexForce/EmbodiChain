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

"""Measure frozen WM prediction on newly collected, episode-local physical windows."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import torch

from embodichain.data import get_data_path
from .._storage.checkpoint import (
    load_evaluation_state,
)
from .._storage.identity import (
    identity,
    motion_identity,
    verify_deployment,
)
from embodichain.extensions.models.dynamics.rwm.robot_state import unpack_robot_state
from .._storage.metadata import (
    write_run_metadata,
)
from .rollout import (
    load_prediction,
)
from .._world import (
    build_measured_env,
    measure,
    exploration_generator,
)

__all__ = ["evaluate_world_model"]


@torch.no_grad()
def evaluate_world_model(
    checkpoint: Path,
    *,
    output: Path,
    control: str,
    num_envs: int,
    collect_steps: int,
    batch_size: int,
    horizons: list[int],
    seed: int,
    motion_path: Path | None = None,
    quaternion_order: str | None = None,
) -> dict:
    """Score frozen predictions on fresh physical windows without updating the model."""
    if not horizons or control not in ("reference", "policy"):
        raise ValueError("Expected prediction horizons and reference or policy control")
    horizons = sorted(set(horizons))
    if min(horizons) < 1 or collect_steps < max(64, horizons[-1]):
        raise ValueError(
            "Collect at least 64 steps and cover the longest prediction horizon."
        )
    if min(num_envs, batch_size) < 1:
        raise ValueError("Environment and batch sizes must be positive.")
    saved = load_evaluation_state(checkpoint)
    if saved["purpose"] != "training":
        raise ValueError("World-model evaluation requires a full training checkpoint")
    config = deepcopy(saved["config"]["workflow"])
    gym = deepcopy(saved["gym_config"])
    options = gym["env"]["extensions"]["motion_tracking"]
    output.mkdir(parents=True, exist_ok=False)
    if motion_path:
        options["motion_path"] = str(motion_path.resolve())
    if quaternion_order:
        options["quaternion_order"] = quaternion_order
    options.update(compile_mode=None, compact_motion=False, curriculum={})
    config.update(
        kind="test",
        seed=seed,
        buffer_steps=collect_steps,
    )
    config["execution"]["compile_mode"] = None
    gym["num_envs"] = num_envs
    env = build_measured_env(gym, config)
    try:
        env.reset(seed=seed)
        verify_deployment(saved, identity(env))
        model, policy, replay = load_prediction(
            env, saved, collect_steps=collect_steps, seed=seed
        )
        generator = (
            exploration_generator(env.device, seed)
            if config["paired_ablation"]
            else None
        )
        metadata = write_run_metadata(
            output,
            invocation_started_at=datetime.now(timezone.utc).isoformat(),
            config=dict(config, amp=policy.cfg.amp_bfloat16),
            gym_config=gym,
            motion=motion_identity(env.motion),
            motion_path=Path(get_data_path(env.motion_cfg.motion_path)),
            device=env.device,
            resume_checkpoint=checkpoint.resolve(),
        )
        start = time.perf_counter()
        invalid = torch.zeros((), device=env.device, dtype=torch.int64)
        for _ in range(collect_steps):
            before = env.capture_transition_start()
            obs = env.policy_observation()
            action = (
                env.reference_action(before["frame"])
                if control == "reference"
                else policy.actor(obs)
            )
            step = measure(env, replay, before, action, config, generator)
            invalid += (~step.extras["usable"]).sum()
        invalid = int(invalid)
        collection_seconds = time.perf_counter() - start
        for _ in range(8):
            windows = replay.sample_windows(batch_size * 4, horizons[-1])
            valid = windows["valid"].all(1) & windows["usable"].all(1)
            if int(valid.sum()) >= batch_size:
                windows = {k: v[valid][:batch_size] for k, v in windows.items()}
                break
        else:
            raise RuntimeError(
                "Insufficient complete physical windows; increase collection steps."
            )
        # Preserve the actual measured controls and contexts for every horizon.
        predicted = windows["state"][:, 0]
        state_hold = predicted.clone()
        metrics = {}
        prediction_started = time.perf_counter()
        for step in range(horizons[-1]):
            predicted = model(
                predicted, windows["action"][:, step], windows["context"][:, step]
            )
            if not bool(torch.isfinite(predicted).all()):
                raise RuntimeError(f"Non-finite WM prediction at horizon {step + 1}")
            if step + 1 not in horizons:
                continue
            target = windows["next_state"][:, step]
            reference = env.motion.frame(windows["frame"][:, step] + 1)
            actual_state = unpack_robot_state(target)
            actual_reward, _ = env.task.reward(
                actual_state,
                reference,
                windows["policy_action"][:, step],
                windows["previous_action"][:, step],
            )
            actual_done, actual_continuation = env.task.termination(
                actual_state, reference
            )
            row = {}
            for label, state in (("model", predicted), ("state_hold", state_hold)):
                error = model.state_error(state, target)
                joints = env.task.dof
                measured = unpack_robot_state(state)
                reward, _ = env.task.reward(
                    measured,
                    reference,
                    windows["policy_action"][:, step],
                    windows["previous_action"][:, step],
                )
                done, continuation = env.task.termination(measured, reference)
                row[label] = {
                    "normalized_mse": float(
                        (error / model.error_scale()).square().mean()
                    ),
                    "root_position_m": float(error[:, :3].norm(dim=-1).mean()),
                    "root_rotation_rad": float(error[:, 3:6].norm(dim=-1).mean()),
                    "joint_position_rmse_rad": float(
                        error[:, 12 : 12 + joints].square().mean().sqrt()
                    ),
                    "joint_velocity_rmse_rad_s": float(
                        error[:, 12 + joints :].square().mean().sqrt()
                    ),
                    "normalized_reward_mae": float(
                        (reward - actual_reward).abs().mean() / env.task.max_step_reward
                    ),
                    "hard_termination_disagreement": float(
                        (done != actual_done).float().mean()
                    ),
                    "continuation_mae": float(
                        (continuation - actual_continuation).abs().mean()
                    ),
                }
            row["physical_terminal_count"] = int(actual_done.sum())
            metrics[str(step + 1)] = row
        unchanged = all(
            torch.equal(value.cpu(), saved["model"]["model"][key])
            for key, value in model.state_dict().items()
            if isinstance(value, torch.Tensor)
        )
        policy_unchanged = all(
            torch.equal(value.cpu(), saved["policy"][key])
            for key, value in policy.state_dict().items()
            if isinstance(value, torch.Tensor)
        )
        assert (
            unchanged and policy_unchanged
        ), "Validation changed weights or normalization statistics."
        report = {
            "kind": "validation",
            "checkpoint": str(checkpoint.resolve()),
            "environment_metadata": metadata.name,
            "control": control,
            "seed": seed,
            "collection_steps": collect_steps,
            "num_envs": num_envs,
            "windows": batch_size,
            "sampled_clip_counts": {
                env.motion.names[i]: int(n)
                for i, n in enumerate(
                    torch.bincount(
                        env.motion.clip_ids(windows["frame"][:, 0]),
                        minlength=len(env.motion.names),
                    )
                    .cpu()
                    .tolist()
                )
            },
            "horizons": horizons,
            "prediction_precision": "Checkpoint network precision with FP32 state integration and errors",
            "normalization_floor": None,
            "split": "Frozen networks predict fresh physical episodes. Complete windows respect episode boundaries.",
            "model_and_statistics_unchanged": unchanged,
            "policy_and_statistics_unchanged": policy_unchanged,
            "invalid_transitions": invalid,
            "collection_seconds": collection_seconds,
            "prediction_seconds": time.perf_counter() - prediction_started,
            "metrics": metrics,
        }
        (output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
        return report
    finally:
        env.close()
