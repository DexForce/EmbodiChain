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
import hashlib
import json
from pathlib import Path
from typing import Any

import torch

from ..._deployment import deployment_options
from ..storage.checkpoint import SCHEMA

__all__: list[str] = []


def _load_evaluation_state(checkpoint: Path) -> dict:
    """Use the exported actor for either a policy snapshot or a resumable run."""
    # A full checkpoint can contain several GiB of replay data. Inference
    # needs only the policy and its physical deployment.
    state = torch.load(checkpoint, weights_only=True, map_location="cpu", mmap=True)
    if (
        state.get("schema") != SCHEMA
        or state.get("purpose") not in ("evaluation", "training")
        or not {"config", "identity", "policy", "gym_config", "method"} <= state.keys()
        or not state.get("run_id")
        or type(state.get("schedule", {}).get("iterations")) is not int
    ):
        raise ValueError(
            "Expected a self-contained motion checkpoint with config, identity and policy"
        )
    if state["purpose"] == "training" and state["num_updates"]:
        if bool(state["config"]["workflow"].get("mimic")) != ("ema" in state):
            raise ValueError("Averaged actor state differs from the training recipe")
        if "ema" not in state:
            return state
        # AveragedModel owns the actor and its normalization buffers. Keep the live critic.
        ema = state["ema"]
        expected = {
            "module." + k.removeprefix("actor."): k
            for k in state["policy"]
            if k.startswith("actor.")
        }
        if (
            not expected
            or ema.keys() != expected.keys() | {"n_averaged"}
            or ema["n_averaged"].item() < 1
        ):
            raise ValueError("Averaged actor parameters or buffers are incomplete")
        for key, live in expected.items():
            if (
                ema[key].shape != state["policy"][live].shape
                or ema[key].dtype != state["policy"][live].dtype
            ):
                raise ValueError(f"Averaged actor tensor mismatch for {live}")
            state["policy"][live] = ema[key]
    return state


def _registered_actor(checkpoint: Path, policy_id: str) -> dict:
    """Pair published actor weights with the deployment declared by their provider."""
    from embodichain.policy_registry import get_policy_spec
    from embodichain.utils.utility import load_config
    from ..config import compose, deployment

    provider = get_policy_spec(policy_id).provider_config
    inference = provider["motion_inference"]
    recipe = load_config(provider["train_config"])
    recipe["trainer"]["gym_config"] = inference["gym_config"]
    gym = deployment(compose(recipe, Path.cwd()))
    deployment_options(gym)["reference_displacement"] = inference[
        "reference_displacement"
    ]
    weights = torch.load(checkpoint, weights_only=True, map_location="cpu", mmap=True)
    return dict(
        policy=weights["policy"],
        gym_config=gym,
        reference_policy=policy_id,
        physics=inference.get("physics"),
    )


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
    reference_policy: str | None = None,
    expected_robot: str | None = None,
) -> dict[str, Any]:
    """Replay a policy or full checkpoint, with the horizon expressed in control steps."""
    if max_steps is not None and max_steps < 1:
        raise ValueError("--max-steps must be positive")
    state = (
        _registered_actor(checkpoint, reference_policy)
        if reference_policy is not None
        else _load_evaluation_state(checkpoint)
    )
    gym = state["gym_config"]
    options = deployment_options(gym)
    if expected_robot is not None:
        from embodichain.extensions.robots._motion import load_tracking_profile

        robot = load_tracking_profile(options["profile"]).robot
        if robot != expected_robot:
            raise ValueError(
                f"Checkpoint robot {robot} differs from selected robot {expected_robot}"
            )
    if motion_path is not None:
        options["motion_path"] = str(motion_path.expanduser().resolve())
    if clips is not None:
        options["clips"] = clips.split(",") if isinstance(clips, str) else clips
    output.parent.mkdir(parents=True, exist_ok=True)
    if trajectories:
        trajectories.parent.mkdir(parents=True, exist_ok=True)
    args = dict(
        state=state,
        trajectories=trajectories,
        quaternion_order=quaternion_order,
        seed=seed,
        mode=mode,
        max_steps=max_steps,
    )
    from .physical import evaluate as evaluate_physical

    report = evaluate_physical(checkpoint, output, num_envs=num_envs, **args)
    if reference_policy is not None:
        report["reference_policy"] = reference_policy
    else:
        identity = state["identity"]
        recipe = {k: identity[k] for k in ("training", "policy", "wm")}
        report["training"] = dict(
            method=state["method"],
            run_id=state["run_id"],
            seed=state["config"]["workflow"]["seed"],
            recipe_sha256=hashlib.sha256(
                json.dumps(recipe, sort_keys=True).encode()
            ).hexdigest(),
        )
    report["iteration"] = (
        None if reference_policy is not None else state["schedule"]["iterations"]
    )
    report["identity"]["simulation"] = gym["physics_config"]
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
        "--num-envs",
        type=int,
        help="Parallel clip slots, defaulting to one per selected clip.",
    )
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
