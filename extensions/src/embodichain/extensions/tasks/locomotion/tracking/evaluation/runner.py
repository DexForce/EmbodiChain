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
from functools import partial
import json
from pathlib import Path
from typing import Any

import torch

from .._deployment import deployment_options
from .._storage.checkpoint import load_evaluation_state
from .rollout import load_scored_checkpoint
from .._storage.identity import training_digest, training_motion, wm_source_digests

__all__ = ["evaluate", "main"]


def _registered_actor(checkpoint: Path, policy_id: str) -> dict:
    """Pair published actor weights with the deployment declared by their provider."""
    from embodichain.policy_registry import get_policy_spec
    from embodichain.utils.utility import load_config
    from .._config import compose, deployment

    provider = get_policy_spec(policy_id).provider_config
    inference = provider["motion_inference"]
    recipe = load_config(provider["train_config"])
    recipe["trainer"]["gym_config"] = inference["gym_config"]
    gym = deployment(compose(recipe, Path.cwd())).gym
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
    generalization: Path | None = None,
    clips: str | list[str] | None = None,
    quaternion_order: str | None = None,
    seed: int = 10000,
    start_gap: float | None = None,
    mode: str = "quality",
    num_envs: int | None = None,
    reference_policy: str | None = None,
    expected_robot: str | None = None,
    actor: str | None = None,
) -> dict[str, Any]:
    """Replay the exported policy or select a live/EMA actor from a full checkpoint."""
    if max_steps is not None and max_steps < 1:
        raise ValueError("--max-steps must be positive")
    loader = load_evaluation_state
    if reference_policy is not None:
        if actor is not None:
            raise ValueError("--actor requires a full training checkpoint (latest.pt)")
        loader = partial(_registered_actor, policy_id=reference_policy)
    elif actor is not None:
        loader = partial(load_evaluation_state, actor=actor)
    state, digest = load_scored_checkpoint(checkpoint, loader)
    gym = state["gym_config"]
    options = deployment_options(gym)
    if expected_robot is not None:
        from embodichain.extensions.robots.motion import load_tracking_profile

        robot = load_tracking_profile(options["profile"]).robot
        if robot != expected_robot:
            raise ValueError(
                f"Checkpoint robot {robot} differs from selected robot {expected_robot}"
            )
    heldout = None
    expected_motion = None
    if generalization is not None:
        from embodichain.data_pipeline.datasets.motion import MotionCorpus

        if any(
            x is not None
            for x in (reference_policy, clips, motion_path, quaternion_order, max_steps)
        ):
            raise ValueError(
                "Generalization requires a training checkpoint and the complete held-out split"
            )
        corpus = MotionCorpus(generalization)
        if corpus.heldout is None:
            raise ValueError(
                "This dataset has no held-out split. Omit --generalization for in-library evaluation."
            )
        training = state["identity"]["motion"]
        corpus.verify_pair(state["identity"].get("corpus_digest"))
        corpus.train.verify(training["content_digest"], training["names"])
        sources = wm_source_digests(state)
        if corpus.heldout.content_digest in sources:
            raise ValueError(
                "The imported world model was trained on the held-out motion archive"
            )
        for _, split in corpus.splits():
            split.verify_archive(tuple(state["identity"]["joints"]))
        heldout = corpus.heldout
        options.update(clips=None, quaternion_order="xyzw")
        gym["env"]["extensions"].pop("motion_evaluation", None)
        motion_path = heldout.path
        expected_motion = heldout.content_digest, heldout.names
    elif motion_path is None and clips is None:
        expected_motion = training_motion(state)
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
        start_gap=start_gap,
        mode=mode,
        max_steps=max_steps,
    )
    from .physical import evaluate as evaluate_physical

    report = evaluate_physical(
        checkpoint, output, num_envs=num_envs, expected_motion=expected_motion, **args
    )
    # A cap limits the horizon of an in-training validation, not its split.
    # Only paired, full-archive reports qualify as final generalization.
    if heldout is not None:
        report["evaluation_role"] = "generalization"
        from .metrics import by_source

        report["generalization"] = dict(
            train_digest=training["content_digest"],
            heldout_digest=heldout.content_digest,
            corpus_digest=corpus.digest,
            wm_source_digests=list(sources),
            wm_provenance_complete=None not in sources,
            by_source=by_source(
                report["clips"], dict(zip(heldout.names, heldout.sources, strict=True))
            ),
        )
    elif reference_policy is not None:
        report["evaluation_role"] = "reference"
    elif motion_path is not None or clips is not None or quaternion_order is not None:
        report["evaluation_role"] = "diagnostic"
    else:
        report["evaluation_role"] = "validation"
    if reference_policy is not None:
        report["reference_policy"] = reference_policy
    else:
        report["training"] = dict(
            method=state["method"],
            run_id=state["run_id"],
            seed=state["config"]["workflow"]["seed"],
            recipe_sha256=training_digest(state["identity"]),
        )
    report["iteration"] = (
        None if reference_policy is not None else state["schedule"]["iterations"]
    )
    report["identity"]["simulation"] = gym["physics_config"]
    report["checkpoint"] = str(checkpoint)
    report["checkpoint_sha256"] = digest
    report["actor_source"] = (
        "reference" if reference_policy is not None else state["actor_source"]
    )
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main() -> None:
    """Run one standalone evaluation from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument(
        "--actor",
        choices=("live", "ema"),
        help="Override the evaluation actor in a full training checkpoint",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trajectories", type=Path)
    parser.add_argument("--motion-path", type=Path)
    parser.add_argument(
        "--generalization",
        type=Path,
        help="Score the paired held-out corpus from frame zero",
    )
    parser.add_argument(
        "--num-envs",
        type=int,
        help="Parallel clip slots, defaulting to the smaller of 512 and the clip count.",
    )
    parser.add_argument(
        "--clips",
        help="Comma-separated evaluation clips; defaults to the checkpoint selection.",
    )
    parser.add_argument("--quaternion-order", choices=("xyzw", "wxyz"))
    parser.add_argument(
        "--start-gap",
        type=float,
        help="Minimum leg clearance at reset in metres, 0 for raw starts",
    )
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
