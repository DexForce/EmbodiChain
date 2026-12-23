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

"""Shared physical rollout, reporting and checkpoint evaluation for motion tracking."""

from __future__ import annotations

import argparse
from collections.abc import Callable
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .drift import summarize_drift

__all__: list[str] = []


@torch.no_grad()
def rollout(
    actor: Callable,
    observe: Callable,
    advance: Callable,
    active: torch.Tensor,
    horizon: int,
    *,
    check_every: int = 1,
) -> torch.Tensor:
    """Run from the supplied clip starts. A stopped row can never rejoin a clip.

    Managed scenes measure the last usable successor before auto-reset. Packed
    scenes freeze each row on failure. Each driver owns just that transition
    and its statistics. Polling packed rows by group avoids a host sync per tick.
    """
    for step in range(1, horizon + 1):
        if (step - 1) % check_every == 0 and not bool(active.any()):
            break
        action = actor(observe())
        active = active & advance(step, action, active)
    return active


def summary(
    rows: list[dict],
    *,
    complete: list[bool],
    roots: list[float | None],
    coverage: list[float],
    invalid: int,
) -> dict:
    """Reduce clip metrics using each recording format's original frame convention."""
    return dict(
        clips=len(rows),
        complete=sum(complete),
        complete_under_50cm=sum(
            done and root is not None and root <= 0.5
            for done, root in zip(complete, roots, strict=True)
        ),
        coverage=float(np.mean(coverage)),
        reward=sum(r["normalized_return"] for r in rows) / len(rows),
        invalid=invalid,
        **summarize_drift(rows),
    )


def record_trajectory(
    path: Path,
    env: Any,
    state: np.ndarray,
    reference: np.ndarray,
    active: np.ndarray,
    *,
    first_frame: int,
) -> None:
    """Record a contiguous prefix per clip with its explicit reference frame origin."""
    np.savez_compressed(
        path,
        profile=env.profile_key,
        first_frame=first_frame,
        state=state,
        reference=reference,
        active=active,
        dt=env.step_dt,
        names=env.motion.names,
        joint_names=env.names,
        tracked_link_names=env.profile.tracked_links,
    )


def load_policy(env: Any, weights: dict) -> torch.nn.Module:
    """Build against the actual observation spaces and strictly load the actor and critic."""
    from embodichain.extensions.models.policy.motion_tracking import (
        MotionTrackingPolicy,
    )

    net = MotionTrackingPolicy.from_config(
        {"cfg": weights["_extra_state"]},
        obs_space=env.single_observation_space,
        action_space=env.single_action_space,
        device=env.device,
    )
    net.load_state_dict(weights, strict=True)
    net.actor.cfg.amp_bfloat16 = False
    return net.eval()


def evaluate(
    checkpoint: Path,
    output: Path,
    *,
    max_steps: int | None = None,
    trajectories: Path | None = None,
    motion_path: Path | None = None,
    clips: str | list[str] | None = None,
    quaternion_order: str | None = None,
    seed: int = 10000,
    mode: str = "quality",
    num_envs: int | None = None,
) -> dict[str, Any]:
    """Replay a policy or full checkpoint, with the horizon expressed in control steps."""
    if max_steps is not None and max_steps < 1:
        raise ValueError("--max-steps must be positive")
    # A full checkpoint can contain several GiB of replay data. Inference
    # needs only the policy and its physical deployment.
    state = torch.load(checkpoint, weights_only=True, map_location="cpu", mmap=True)
    if (
        state.get("schema") != 1
        or state.get("purpose") not in ("evaluation", "training")
        or not {"config", "identity", "policy"} <= state.keys()
    ):
        raise ValueError(
            "Expected a self-contained motion checkpoint with config, identity and policy"
        )
    deployment = state["identity"]
    trainer = state["config"]["trainer"]
    selected = clips.split(",") if isinstance(clips, str) else clips
    output.parent.mkdir(parents=True, exist_ok=True)
    if trajectories:
        trajectories.parent.mkdir(parents=True, exist_ok=True)
    if "gym_config" in trainer:
        if quaternion_order not in (None, "xyzw") or mode != "quality":
            raise ValueError(
                "Packed evaluation expects XYZW references and quality mode"
            )
        from .packed_runtime import make_env, identity
        from .packed_evaluation import evaluate as evaluate_packed

        env = make_env(
            64 if num_envs is None else num_envs,
            motion=motion_path
            or (Path(trainer["motion"]) if trainer.get("motion") else None),
            clips=selected or trainer.get("clips"),
            gym_config=trainer["gym_config"],
            observation=deployment["observation"],
            evaluation=True,
            seed=seed,
        )
        try:
            if any(
                deployment[k] != value
                for k, value in identity(env).items()
                if k != "motion"
            ):
                raise ValueError("Checkpoint and deployment physics or controls differ")
            report = evaluate_packed(
                env,
                load_policy(env, state["policy"]).actor,
                cap=max_steps + 1 if max_steps is not None else None,
                record=trajectories,
            )
        finally:
            env.close()
        report["full_horizon"] = max_steps is None
    else:
        if num_envs is not None:
            raise ValueError(
                "Scene evaluation allocates one environment per reference clip"
            )
        from .scene_evaluation import evaluate as evaluate_scene

        report = evaluate_scene(
            checkpoint,
            output,
            state=state,
            trajectories=trajectories,
            motion_path=motion_path,
            clips=selected,
            quaternion_order=quaternion_order,
            seed=seed,
            mode=mode,
            max_steps=max_steps,
        )
    report["checkpoint"] = str(checkpoint)
    with checkpoint.open("rb") as stream:
        report["checkpoint_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trajectories", type=Path)
    parser.add_argument("--motion-path", type=Path)
    parser.add_argument(
        "--clips",
        help="Comma-separated evaluation clips; defaults to the checkpoint selection.",
    )
    parser.add_argument("--quaternion-order", choices=("xyzw", "wxyz"))
    parser.add_argument("--seed", type=int, default=10000)
    parser.add_argument(
        "--mode", choices=("quality", "physics-regression"), default="quality"
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        help="Bound a functional evaluation; results record the shortened horizon.",
    )
    evaluate(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
