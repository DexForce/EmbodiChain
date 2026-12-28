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

from functools import partial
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
from embodichain.learning.rl.evaluation import infer_policy_action
from embodichain.extensions.models.dynamics.rwm.robot_state import (
    pack_robot_state,
    unpack_robot_state,
)
from embodichain.lab.gym.utils.registration import build_env
from .._deployment import deployment_options, resolve_options
from .rollout import load_policy, record_trajectory, rollout
from embodichain.data_pipeline.datasets.motion import MotionLibrary
from .metrics import clip_metrics
from .._storage.identity import identity, motion_identity, verify_deployment
from .protocol import (
    contact_protocol,
    contact_reference_task,
    challenge_windows,
    TRIALS,
    summarize_tracking,
    contact_scores,
)
from ..motion_tracking import MotionTrackingEnv
from .._storage.metadata import write_run_metadata

__all__ = ["prepare_evaluation", "score"]


def prepare_evaluation(gym: dict) -> dict:
    """Disable all training perturbations before creating managers or drawing resets."""
    options = deployment_options(gym)
    options.update(
        compile_mode=None,
        observation_noise=False,
        random_start=False,
        adaptive_sampling=False,
        reset_noise=False,
        domain_randomization=False,
        fixed_clip_assignment=False,
        sampler={},
    )
    gym["max_episode_steps"] = 2**31 - 1
    return options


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
    expected_motion: tuple[str, tuple[str, ...]] | None = None,
    num_envs: int | None = None,
    trajectories: Path | None = None,
    quaternion_order: str | None = None,
    seed: int = 10000,
    mode: str = "quality",
    max_steps: int | None = None,
) -> dict:
    """Reconstruct the physical deployment and score the exported actor."""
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
    options = prepare_evaluation(gym)
    if quaternion_order is not None:
        options["quaternion_order"] = quaternion_order
    # Bound parallelism for large catalogs. The scorer visits all batches.
    from embodichain.data import get_data_path

    _, source = resolve_options(options)
    options.update(
        motion_path=source.motion_path, quaternion_order=source.quaternion_order
    )
    if num_envs is None:
        if source.clips is None:
            count = MotionLibrary.clip_count(get_data_path(source.motion_path))
        else:
            count = len(source.clips)
        num_envs = min(count, 512)
    if num_envs < 1:
        raise ValueError("Evaluation requires a positive environment count")
    gym["num_envs"] = num_envs
    cfg = config_to_cfg(gym)
    cfg.init_rollout_buffer = False
    env = build_env(gym["id"], base_env_cfg=cfg)
    try:
        current = identity(env)
        verify_deployment(state, current)
        if expected_motion is not None and expected_motion != (
            env.motion.content_digest,
            env.motion.names,
        ):
            raise ValueError(
                "Motion corpus split differs from the expected states or clip order"
            )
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
            motion=motion_identity(env.motion),
            motion_path=Path(get_data_path(options["motion_path"])),
            device=env.device,
            resume_checkpoint=checkpoint.resolve(),
        )
        policy = load_policy(env, state["policy"])
        # Physical scoring uses FP32 regardless of the checkpoint precision.
        policy.cfg.amp_bfloat16 = False
        result = score(env, policy, max_steps=max_steps, record=trajectories, seed=seed)
        return {
            **result,
            "identity": current,
            "kind": "evaluation",
            "mode": mode,
            "environment_metadata": metadata.name,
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
            "precision": {
                "policy": "float32",
                "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
                "cudnn_tf32": torch.backends.cudnn.allow_tf32,
            },
            "tracking_error_definition": "RMSE over usable physical successor frames, including the terminal frame; body pose errors average tracked links after heading/horizontal-root alignment; root pose uses world coordinates; the velocity alignment option is recorded separately; position in m, angle in rad, linear velocity in m/s, angular velocity in rad/s",
            "future_offsets": env.task.cfg.future_offsets,
            "align_body_velocity_heading": env.task.cfg.align_body_velocity_heading,
        }
    finally:
        env.close()


def _rollout(
    env: MotionTrackingEnv,
    policy: torch.nn.Module,
    jobs: list[tuple[int, int]],
    *,
    challenge: bool = False,
    seed: int | None = None,
) -> tuple:
    """Measure each reference prefix once, including the last usable pre-reset state."""
    count = len(jobs)
    starts, lengths = zip(*jobs)
    pad = env.num_envs - count
    frames = torch.tensor((*starts, *([starts[0]] * pad)), device=env.device)
    limits = torch.tensor((*lengths, *([1] * pad)), device=env.device) - 1
    obs, _ = env.reset(
        seed=seed, options={"motion_frames": frames, "reference_history": challenge}
    )
    active = limits > 0
    measured = torch.zeros_like(frames)
    failed = torch.zeros_like(active)
    invalid = torch.zeros_like(active)
    total = env.rest.new_zeros(env.num_envs)
    horizon = max(lengths) - 1
    states = actions = None
    if not challenge:
        states = env.rest.new_empty(horizon + 1, count, 18 + 2 * env.task.dof)
        states[0] = pack_robot_state(env.read_state())[:count]
        actions = env.rest.new_empty(horizon, count, env.task.dof)

    def advance(step: int, action: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
        nonlocal obs
        obs, reward, terminated, truncated, info = env.step(action)
        tr = info["transition"]
        invalid.logical_or_(active & ~tr["usable"])
        failed.logical_or_(active & terminated)
        measured.add_(active & tr["usable"])
        total.add_(torch.where(active, reward, 0))
        if not challenge:
            states[step] = pack_robot_state(tr["state"])[:count]
            actions[step - 1] = tr["action"][:count]
        return ~(terminated | truncated) & (step < limits)

    act = partial(infer_policy_action, policy, device=env.device, num_envs=env.num_envs)
    rollout(act, lambda: obs, advance, active, horizon, check_every=8)
    return (
        measured[:count].tolist(),
        failed[:count].tolist(),
        invalid[:count].tolist(),
        total[:count].tolist(),
        states,
        actions,
    )


@torch.no_grad()
def score(
    env: MotionTrackingEnv,
    policy: torch.nn.Module,
    *,
    max_steps: int | None = None,
    record: Path | None = None,
    seed: int = 10000,
) -> dict:
    """Roll out fixed starts and optionally score contact geometry and approach windows."""
    if max_steps is not None and max_steps < 1:
        raise ValueError("Evaluation requires a positive step limit")
    protocol = contact_protocol(env.cfg.extensions)
    original = contact_reference_task(env) if protocol else None
    starts = env.motion.starts.tolist()
    lengths = env.motion.lengths.tolist()
    full = max_steps is None or max_steps >= max(lengths) - 1
    jobs = [
        (start, min(length, max_steps + 1) if max_steps is not None else length)
        for start, length in zip(starts, lengths, strict=True)
    ]
    if record:
        shape = (max(n for _, n in jobs), len(jobs))
        actual = np.zeros((*shape, 18 + 2 * env.task.dof), np.float32)
        target = np.zeros_like(actual)
        alive = np.zeros(shape, bool)
    rows = []
    start_time = time.perf_counter()
    for off in range(0, len(jobs), env.num_envs):
        block = jobs[off : off + env.num_envs]
        counts, failed, invalid, returns, states, actions = _rollout(
            env, policy, block, seed=seed if off == 0 else None
        )
        for j, n in enumerate(counts):
            i = off + j
            state = states[: n + 1, j]
            reference = env.motion.frame(
                torch.arange(starts[i], starts[i] + lengths[i], device=env.device)
            )
            expected = {key: v[1 : n + 1] for key, v in reference.items()}
            post = unpack_robot_state(state[1:])
            reasons = []
            if invalid[j]:
                reasons.append("invalid_transition")
            elif failed[j]:
                reasons = [
                    key
                    for key, v in env.task.failure_reasons(post, expected).items()
                    if v[-1]
                ]
            else:
                reasons.append(
                    "reference_end" if n == lengths[i] - 1 else "evaluation_limit"
                )
            errors = (
                env.task.tracking_errors(post, expected)
                if n
                else {key: state.new_zeros(()) for key in env.task.reward_names[:6]}
            )
            metrics = clip_metrics(
                {k: v.sum() for k, v in errors.items()},
                (state[:, :3] - reference["pos"][: n + 1]).cpu().numpy(),
                env.step_dt,
                lengths[i] - 1,
                failed[j],
            )
            normalized = returns[j] / ((lengths[i] - 1) * env.task.max_step_reward)
            row = {
                "clip": env.motion.names[i],
                "steps": n + int(invalid[j]),
                "end_reasons": reasons,
                **metrics,
                "return": returns[j],
                "normalized_return": normalized,
            }
            if protocol:
                if invalid[j]:
                    raise FloatingPointError(
                        "Invalid physical transition in contact evaluation"
                    )
                row.update(
                    contact_scores(
                        env,
                        original,
                        unpack_robot_state(state),
                        reference,
                        actions[:n, j],
                    )
                )
            rows.append(row)
            if record:
                actual[: n + 1, i] = state.cpu().numpy()
                target[: n + 1, i] = (
                    pack_robot_state({k: v[: n + 1] for k, v in reference.items()})
                    .cpu()
                    .numpy()
                )
                alive[: n + 1, i] = True
    if record:
        record_trajectory(record, env, actual, target, alive)
    anchors = protocol.starts(env.motion) if protocol and full else []
    trials = challenge_windows(starts, anchors)
    successes = []
    for off in range(0, len(trials), env.num_envs):
        _, failed, invalid, *_ = _rollout(
            env, policy, trials[off : off + env.num_envs], challenge=True
        )
        if any(invalid):
            raise FloatingPointError(
                "Invalid physical transition in challenge evaluation"
            )
        successes.extend(not f for f in failed)
    hits = np.asarray(successes, dtype=int).reshape(-1, TRIALS).sum(1).tolist()
    metrics = summarize_tracking(rows, hits, full=full, protocol=protocol)
    return dict(
        protocol=dict(
            protocol="task",
            settings=env.task.cfg.to_dict(),
            contact=protocol.to_dict() if protocol else None,
        ),
        metrics=metrics,
        clips=rows,
        macro_normalized_return=metrics["reward"],
        full_horizon=full,
        failures=sum(row["failed"] for row in rows),
        seconds=time.perf_counter() - start_time,
        reset=dict(assigned_start_frames=starts),
        anchor_passes=hits,
        anchors=[
            dict(clip=env.motion.names[i], frame=f, passes=n, trials=TRIALS)
            for (i, f), n in zip(anchors, hits, strict=True)
        ],
    )
