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

"""Evaluate an online-training checkpoint from every clip's first frame."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import torch
import warp as wp
from datetime import datetime, timezone
from embodichain.lab.gym.utils.gym_utils import config_to_cfg
from embodichain.extensions.models.dynamics.rwm.robot_state import pack_robot_state
from embodichain.lab.gym.utils.registration import build_env
from ..._scene import SceneOptions
from ...motion_tracking import _resolve_options
from .rollout import load_policy, record_trajectory, rollout, summary
from .drift import root_drift
from ..storage.metadata import write_run_metadata

__all__: list[str] = []


def evaluate_isolated(checkpoint: Path, output: Path, cap: int | None) -> dict:
    """Start an independent simulator without disturbing the active scene."""
    subprocess.run(
        [
            sys.executable,
            "-m",
            __package__ + ".runner",
            str(checkpoint),
            "--output",
            str(output),
            *(["--max-steps", str(cap - 1)] if cap is not None else []),
        ],
        check=True,
    )
    return json.loads(output.read_text())


@torch.no_grad()
def evaluate(
    checkpoint: Path,
    output: Path,
    *,
    state: dict,
    trajectories: Path | None = None,
    quaternion_order: str | None = None,
    seed: int = 10000,
    mode: str = "quality",
    max_steps: int | None = None,
) -> dict:
    """Evaluate a managed scene from the checkpoint's physical scene, optionally bounding the horizon."""
    trajectory_path = trajectories
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    wp.config.deterministic = (
        wp.DeterministicMode.RUN_TO_RUN
        if mode == "physics-regression"
        else wp.DeterministicMode.NOT_GUARANTEED
    )
    gym = state["gym_config"]
    options = gym["env"]["extensions"]["motion_tracking"]
    if quaternion_order is not None:
        options["quaternion_order"] = quaternion_order
    options["observation_noise"] = False
    options["random_start"] = False
    options["adaptive_sampling"] = False
    options["fixed_clip_assignment"] = True
    options["reset_noise"] = False
    options["domain_randomization"] = False
    # Read clip count before constructing the single physical scene.
    from embodichain.data import get_data_path
    from embodichain.data_pipeline.datasets.motion import MotionLibrary

    profile, resolved = _resolve_options(options)
    source = SceneOptions._from_options(resolved)
    options.update(
        motion_path=source.motion_path, quaternion_order=source.quaternion_order
    )
    joints = profile.joint_names
    if "reference_policy" not in state and tuple(
        state["identity"]["wm"]["joint_names"]
    ) != tuple(joints):
        raise ValueError("Checkpoint and deployment joint orders differ")
    motion = MotionLibrary.from_npz(
        get_data_path(options["motion_path"]),
        joints,
        quaternion_order=options["quaternion_order"],
        clips=options.get("clips"),
    )
    gym["num_envs"] = motion.num_clips
    gym["max_episode_steps"] = 2**31 - 1
    cfg = config_to_cfg(gym)
    cfg.init_rollout_buffer = False
    env = build_env(gym["id"], base_env_cfg=cfg)
    try:
        metadata = write_run_metadata(
            output.parent,
            invocation_started_at=datetime.now(timezone.utc).isoformat(),
            config={
                "kind": "evaluation",
                "mode": mode,
                "seed": seed,
                "amp": False,
            },
            gym_config=gym,
            motion={
                "names": env.motion.names,
                "lengths": env.motion.lengths.cpu().tolist(),
                "fps": env.motion.fps,
            },
            motion_path=Path(get_data_path(options["motion_path"])),
            device=env.device,
            resume_checkpoint=checkpoint.resolve(),
        )
        policy = load_policy(env, state["policy"])
        tracking_errors = env.task.tracking_errors
        if env.motion_cfg.compile_mode is not None:
            # Fuse metric FK without adding a CUDA graph output lifetime to evaluation.
            tracking_errors = torch.compile(
                tracking_errors,
                fullgraph=True,
                options={"triton.cudagraphs": False},
            )
        obs, _ = env.reset(seed=seed, options={"motion_frames": env.motion.starts})
        active = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        total = torch.zeros(env.num_envs, device=env.device)
        steps = torch.zeros_like(total, dtype=torch.int64)
        failed = torch.zeros_like(active)
        measured_steps = torch.zeros_like(steps)
        error_sums = {
            name: torch.zeros_like(total) for name in env.task.reward_names[:6]
        }
        failure_reasons = {
            name: torch.zeros_like(active) for name in ("height", "tilt", "non_finite")
        }
        trajectories = []
        references = []
        alive = []
        start = time.perf_counter()
        full_steps = int(env.motion.lengths.max()) - 1
        horizon = min(full_steps, max_steps) if max_steps else full_steps
        # Only store the signed XYZ error for drift. Transfer once after the rollout.
        position_error = total.new_empty((horizon + 1, env.num_envs, 3))
        position_error[0] = (
            env.read_state()["pos"] - env.motion.frame(env.motion.starts)["pos"]
        )

        def advance(
            step: int, action: torch.Tensor, active: torch.Tensor
        ) -> torch.Tensor:
            nonlocal obs, total, steps, measured_steps, failed
            obs, reward, terminated, truncated, info = env.step(action)
            total += torch.where(active, reward, 0)
            steps += active
            transition = info["transition"]
            reference = env.motion.frame(transition["frame"])
            measured = active & transition["usable"]
            measured_steps += measured
            position_error[step] = transition["state"]["pos"] - reference["pos"]
            for name, error in tracking_errors(transition["state"], reference).items():
                error_sums[name] += torch.where(measured, error, 0)
            for name, mask in env.task.failure_reasons(
                transition["state"], reference
            ).items():
                failure_reasons[name] |= (
                    active & transition["usable"] & terminated & mask
                )
            failure_reasons["non_finite"] |= active & ~transition["usable"]
            if trajectory_path:
                trajectories.append(
                    pack_robot_state(info["transition"]["state"]).cpu().numpy()
                )
                references.append(pack_robot_state(reference).cpu().numpy())
                alive.append(active.cpu().numpy())
            failed |= terminated & active
            return ~(terminated | truncated)

        active = rollout(policy.actor, lambda: obs["policy"], advance, active, horizon)
        errors = position_error.cpu().numpy()
        counts = measured_steps.tolist()
        result = {
            "identity": {"motion": env.motion.content_digest},
            "iteration": (
                None if "reference_policy" in state else state["schedule"]["iterations"]
            ),
            "kind": "evaluation",
            "mode": mode,
            "environment_metadata": metadata.name,
            "full_horizon": horizon == full_steps,
            "max_steps": max_steps,
            "training_kind": (
                "inference"
                if "reference_policy" in state
                else state["config"]["workflow"]["kind"]
            ),
            "evaluation": "full-clip physical rollout; fixed reference starts; no observation/action noise",
            "seed": seed,
            "evaluation_dataset": {
                "path": str(get_data_path(options["motion_path"])),
                "quaternion_order": options["quaternion_order"],
                "clips": env.motion.names,
                "frames": env.motion.lengths.cpu().tolist(),
                "fps": env.motion.fps,
            },
            "reset": {
                "fixed_clip_assignment": True,
                "assigned_start_frames": env.motion.starts.cpu().tolist(),
                "final_episode_start_frames": env._episode_start.cpu().tolist(),
            },
            "precision": {
                "policy": "float32",
                "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
                "cudnn_tf32": torch.backends.cudnn.allow_tf32,
            },
            "tracking_error_definition": "RMSE over usable physical successor frames, including the terminal frame; body pose errors average tracked links after heading/horizontal-root alignment; root pose uses world coordinates; the velocity alignment option is recorded separately; position in m, angle in rad, linear velocity in m/s, angular velocity in rad/s",
            "future_offsets": env.task.cfg.future_offsets,
            "align_body_velocity_heading": env.task.cfg.align_body_velocity_heading,
            "seconds": time.perf_counter() - start,
            "clips": [
                {
                    "clip": name,
                    "steps": int(steps[i]),
                    "reference_steps": int(env.motion.lengths[i]) - 1,
                    "failed": bool(failed[i]),
                    "end_reasons": (
                        [
                            name
                            for name, mask in failure_reasons.items()
                            if bool(mask[i])
                        ]
                        if bool(failed[i])
                        else [
                            "evaluation_limit" if bool(active[i]) else "reference_end"
                        ]
                    ),
                    "measured_steps": counts[i],
                    **root_drift(
                        errors[: counts[i] + 1, i], env.step_dt, include_start=False
                    ),
                    "tracking_rmse": {
                        name: (
                            float((value[i] / counts[i]).sqrt()) if counts[i] else None
                        )
                        for name, value in error_sums.items()
                    },
                    "return": float(total[i]),
                    "normalized_return": float(
                        total[i]
                        / ((env.motion.lengths[i] - 1) * env.task.max_step_reward)
                    ),
                }
                for i, name in enumerate(env.motion.names)
            ],
        }
        result["failures"] = sum(x["failed"] for x in result["clips"])
        rows = result["clips"]
        result["metrics"] = summary(
            rows,
            complete=[
                not x["failed"] and x["steps"] >= x["reference_steps"] for x in rows
            ],
            roots=[x["tracking_rmse"]["root_pos"] for x in rows],
            coverage=[
                min(1.0, x["steps"] / max(1, x["reference_steps"])) for x in rows
            ],
            invalid=sum("non_finite" in x["end_reasons"] for x in rows),
        )
        result["macro_normalized_return"] = result["metrics"]["reward"]
        if trajectory_path:
            record_trajectory(
                trajectory_path,
                env,
                np.asarray(trajectories),
                np.asarray(references),
                np.asarray(alive),
                first_frame=1,
            )
        return result
    finally:
        env.close()
