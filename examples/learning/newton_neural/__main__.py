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

"""Record, train, audit and deploy Newton Neural example checkpoints."""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    record = commands.add_parser("record")
    record.add_argument(
        "--robot", choices=("cartpole", "ant", "anymal_c"), required=True
    )
    record.add_argument("--worlds", type=int, default=256)
    record.add_argument("--frames", type=int, default=2048)
    record.add_argument("--seed", type=int, default=100)
    record.add_argument("--teacher-config", type=Path)
    record.add_argument("--teacher-policy", type=Path)
    restart = record.add_mutually_exclusive_group()
    restart.add_argument(
        "--restart-perturbed-every",
        type=int,
        default=0,
        help="Frames between restarts of the perturbed ANYmal-C rows",
    )
    restart.add_argument(
        "--restart-every",
        type=int,
        default=0,
        help="Frames between restarts of all ANYmal-C rows, including the clean teacher",
    )
    ppo_data = commands.add_parser("record-ppo-dynamics")
    ppo_data.add_argument("--reference-config", type=Path, required=True)
    ppo_data.add_argument("--source-config", type=Path, required=True)
    ppo_data.add_argument("--policy", type=Path, nargs="+", required=True)
    ppo_data.add_argument("--checkpoint", type=Path, required=True)
    ppo_data.add_argument("--worlds", type=int, default=512)
    ppo_data.add_argument("--rounds", type=int, default=8)
    ppo_data.add_argument("--seed", type=int, default=820)
    train = commands.add_parser("train")
    train.add_argument("--updates", type=int, default=2000)
    train.add_argument("--batch-size", type=int, default=256)
    train.add_argument("--seed", type=int, default=100)
    train.add_argument(
        "--episode-start-fraction",
        type=float,
        default=0.0,
        help="Sampling fraction for episode-start windows; zero uses uniform sampling",
    )
    finetune = commands.add_parser("finetune-anymal")
    finetune.add_argument("--recording", type=Path, required=True)
    finetune.add_argument("--checkpoint", type=Path, required=True)
    finetune.add_argument("--updates", type=int, default=1500)
    finetune.add_argument("--batch-size", type=int, default=64)
    finetune.add_argument("--rollout-steps", type=int, default=8)
    finetune.add_argument("--validation-steps", type=int)
    finetune.add_argument("--ppo-recording", type=Path)
    finetune.add_argument("--ppo-rollout-steps", type=int, default=12)
    finetune.add_argument("--ppo-update-fraction", type=float, default=0.5)
    finetune.add_argument("--ppo-base-pose-weight", type=float, default=0.0)
    finetune.add_argument("--joint-updates", action="store_true")
    finetune.add_argument("--one-step-updates", type=int, default=0)
    finetune.add_argument("--expand-state-normalization", action="store_true")
    finetune.add_argument("--preserve-checkpoint", type=Path)
    finetune.add_argument("--preserve-weight", type=float, default=1.0)
    finetune.add_argument("--episode-start-fraction", type=float, default=0.25)
    finetune.add_argument("--yaw-loss-weight", type=float, default=1.0)
    finetune.add_argument(
        "--yaw-response-weight",
        type=float,
        default=0.0,
        help="Fit the next-step yaw response to a disturbance measured in DexUni",
    )
    finetune.add_argument(
        "--yaw-label-weight",
        type=float,
        default=0.0,
        help="Fit the next yaw rate from the model's visited states using DexUni labels",
    )
    finetune.add_argument(
        "--state-label-weight",
        type=float,
        default=0.0,
        help="Fit the full next state from the same DexUni steps used for yaw labels",
    )
    finetune.add_argument("--learning-rate", type=float, default=0.00002)
    finetune.add_argument("--seed", type=int, default=100)
    audit = commands.add_parser("audit")
    audit.add_argument("--worlds", type=int, default=16)
    audit.add_argument("--legacy-checkpoint", type=Path)
    audit.add_argument("--optimized", action="store_true")
    for command in (record, ppo_data, train, finetune, audit):
        command.add_argument("--device", default="cuda:0")
        command.add_argument("--output", type=Path, required=True)
    ppo = commands.add_parser("ppo-config")
    ppo.add_argument("--output", type=Path, required=True)
    ppo.add_argument("--checkpoint", type=Path)
    ppo.add_argument("--seed", type=int, default=42)
    ppo.add_argument("--optimized", action="store_true")
    ppo.add_argument(
        "--action-bounds",
        type=Path,
        help="ANYmal-C coverage JSON with calibrated bounds",
    )
    coverage = commands.add_parser("coverage")
    coverage.add_argument(
        "--lower-quantile",
        type=float,
        default=0.01,
        help="Tail probability used on each side of the action range",
    )
    coverage.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Directory of a recorded ANYmal-C dataset",
    )
    qualify = commands.add_parser("qualify-anymal")
    qualify.add_argument("--reference-config", type=Path, required=True)
    qualify.add_argument("--neural-config", type=Path, required=True)
    qualify.add_argument("--teacher-policy", type=Path, required=True)
    qualify.add_argument(
        "--ppo-replay",
        type=Path,
        action="append",
        default=[],
        help="Also qualify on a frozen PPO action tape; may be supplied repeatedly",
    )
    qualify.add_argument(
        "--output", type=Path, required=True, help="Qualification JSON file"
    )
    qualify.add_argument("--device", default="cuda:0")
    qualify.add_argument("--worlds", type=int, default=64)
    qualify.add_argument("--episodes", type=int, default=128)
    qualify.add_argument("--seed", type=int, default=142)
    capture = commands.add_parser("capture-ppo-replay")
    capture.add_argument("--neural-config", type=Path, required=True)
    capture.add_argument("--policy", type=Path, required=True)
    capture.add_argument("--output", type=Path, required=True)
    capture.add_argument("--device", default="cuda:0")
    capture.add_argument("--worlds", type=int, default=64)
    capture.add_argument("--seed", type=int, default=142)
    evaluate = commands.add_parser("eval-ppo")
    evaluate.add_argument(
        "--output", type=Path, required=True, help="PPO run directory"
    )
    evaluate.add_argument("--device", default="cuda:0")
    evaluate.add_argument("--episodes", type=int, default=256)
    evaluate.add_argument("--worlds", type=int, default=64)
    evaluate.add_argument("--seed", type=int, default=142)
    comparison = commands.add_parser("compare")
    comparison.add_argument(
        "--output", type=Path, required=True, help="Comparison JSON file"
    )
    comparison.add_argument("--dexuni", type=Path, nargs="+", required=True)
    comparison.add_argument("--neural", type=Path, nargs="+", required=True)
    args = parser.parse_args()

    output = args.output.expanduser().resolve()
    if args.command == "qualify-anymal":
        from ._qualification import qualify

        if min(args.worlds, args.episodes) < 1:
            parser.error("qualification worlds and episodes must be positive")
        output.parent.mkdir(parents=True, exist_ok=True)
        qualify(
            output,
            reference_config=args.reference_config.resolve(),
            neural_config=args.neural_config.resolve(),
            teacher=args.teacher_policy.resolve(),
            device=args.device,
            worlds=args.worlds,
            episodes=args.episodes,
            seed=args.seed,
            ppo_replays=tuple(path.expanduser().resolve() for path in args.ppo_replay),
        )
    elif args.command == "capture-ppo-replay":
        from ._qualification import capture_ppo_replay

        if args.worlds < 1:
            parser.error("replay worlds must be positive")
        output.parent.mkdir(parents=True, exist_ok=True)
        capture_ppo_replay(
            output,
            config_path=args.neural_config.expanduser().resolve(),
            policy=args.policy.expanduser().resolve(),
            device=args.device,
            worlds=args.worlds,
            seed=args.seed,
        )
    elif args.command == "coverage":
        from ._coverage import write_coverage

        write_coverage(output, lower_quantile=args.lower_quantile)
    elif args.command == "eval-ppo":
        from ._evaluate import evaluate_ppo

        evaluate_ppo(
            output,
            device=args.device,
            episodes=args.episodes,
            worlds=args.worlds,
            seed=args.seed,
        )
    elif args.command == "compare":
        from ._evaluate import compare

        output.parent.mkdir(parents=True, exist_ok=True)
        compare(args.dexuni, args.neural, output)
    elif args.command == "ppo-config":
        from ._anymal import prepare_ppo

        output.mkdir(parents=True, exist_ok=True)
        print(
            prepare_ppo(
                output,
                args.checkpoint,
                seed=args.seed,
                optimized=args.optimized,
                action_bounds=args.action_bounds,
            )
        )
    elif args.command == "record-ppo-dynamics":
        from ._ppo_data import record_ppo_dynamics

        if args.worlds < 3 or args.rounds < 1:
            parser.error(
                "PPO dynamics recording needs at least three worlds and one round"
            )
        output.mkdir(parents=True, exist_ok=True)
        record_ppo_dynamics(
            output,
            reference_config=args.reference_config.expanduser().resolve(strict=True),
            source_config=args.source_config.expanduser().resolve(strict=True),
            policies=[path.expanduser().resolve(strict=True) for path in args.policy],
            checkpoint=args.checkpoint.expanduser().resolve(strict=True),
            device=args.device,
            worlds=args.worlds,
            rounds=args.rounds,
            seed=args.seed,
        )
    elif args.command == "record":
        if min(args.restart_every, args.restart_perturbed_every) < 0 or (
            (args.restart_every or args.restart_perturbed_every)
            and args.robot != "anymal_c"
        ):
            parser.error(
                "Restarts require an ANYmal-C recording and a nonnegative interval"
            )
        if args.worlds < 3 or args.frames < 80:
            parser.error(
                "record requires at least three worlds and 80 frames per world"
            )
        if args.robot == "anymal_c" and (
            args.teacher_config is None or args.teacher_policy is None
        ):
            parser.error(
                "ANYmal-C recording requires --teacher-config and --teacher-policy"
            )
        output.mkdir(parents=True, exist_ok=True)
        if args.robot == "anymal_c":
            from ._anymal import record_anymal

            record_anymal(
                output,
                config_path=args.teacher_config.resolve(),
                teacher=args.teacher_policy.resolve(),
                worlds=args.worlds,
                frames=args.frames,
                seed=args.seed,
                device=args.device,
                restart_every=args.restart_every,
                restart_perturbed_every=args.restart_perturbed_every,
            )
        else:
            from ._reference import record_reference

            record_reference(
                args.robot,
                output,
                worlds=args.worlds,
                frames=args.frames,
                seed=args.seed,
                device=args.device,
            )
    elif args.command == "finetune-anymal":
        from ._finetune import finetune_anymal

        output.mkdir(parents=True, exist_ok=True)
        finetune_anymal(
            output,
            recording=args.recording.expanduser().resolve(strict=True),
            checkpoint=args.checkpoint.expanduser().resolve(strict=True),
            device=args.device,
            seed=args.seed,
            updates=args.updates,
            batch_size=args.batch_size,
            steps=args.rollout_steps,
            validation_steps=args.validation_steps,
            learning_rate=args.learning_rate,
            episode_start_fraction=args.episode_start_fraction,
            yaw_loss_weight=args.yaw_loss_weight,
            yaw_response_weight=args.yaw_response_weight,
            yaw_label_weight=args.yaw_label_weight,
            state_label_weight=args.state_label_weight,
            ppo_recording=(
                args.ppo_recording.expanduser().resolve(strict=True)
                if args.ppo_recording is not None
                else None
            ),
            ppo_steps=args.ppo_rollout_steps,
            ppo_fraction=args.ppo_update_fraction,
            ppo_base_pose_weight=args.ppo_base_pose_weight,
            joint_updates=args.joint_updates,
            one_step_updates=args.one_step_updates,
            expand_state_normalization=args.expand_state_normalization,
            preserve_checkpoint=(
                args.preserve_checkpoint.expanduser().resolve(strict=True)
                if args.preserve_checkpoint is not None
                else None
            ),
            preserve_weight=args.preserve_weight,
        )
    elif args.command == "train":
        from ._train import train

        if args.updates < 1 or args.batch_size < 1:
            parser.error("training updates and batch size must be positive")
        train(
            output,
            device=args.device,
            updates=args.updates,
            batch_size=args.batch_size,
            seed=args.seed,
            episode_start_fraction=args.episode_start_fraction,
        )
    else:
        from ._reference import audit

        if args.worlds < 1:
            parser.error("audit worlds must be positive")
        audit(
            output,
            device=args.device,
            worlds=args.worlds,
            legacy=args.legacy_checkpoint,
            optimized=args.optimized,
        )


if __name__ == "__main__":
    main()
