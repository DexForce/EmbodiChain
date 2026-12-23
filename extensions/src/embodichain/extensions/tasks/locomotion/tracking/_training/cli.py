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

"""Collection-count CLI for the shared motion training session."""

from __future__ import annotations

import argparse
from pathlib import Path
from embodichain.utils.config_paths import resolve_config_path
from embodichain.utils.utility import load_config
from .config import normalize_recipe
from .presets import compose
from .workflow import train

__all__: list[str] = []


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--config", type=Path)
    inputs.add_argument(
        "--env", type=Path, help="Tracking deployment paired with --agent"
    )
    parser.add_argument("--agent", choices=("xmimic_v2", "blinkmimic"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--eval-cap", type=int)
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--motion-path", type=Path)
    parser.add_argument("--quaternion-order", choices=("xyzw", "wxyz"))
    parser.add_argument(
        "--wm-checkpoint",
        type=Path,
        help="Initialize WM weights from a fitted or online-training checkpoint.",
    )
    parser.add_argument(
        "--evaluate-final", action=argparse.BooleanOptionalAction, default=None
    )
    args = parser.parse_args()

    if bool(args.agent) != bool(args.env):
        parser.error("Pass --env and --agent together")
    config_path = resolve_config_path(args.config or args.env).resolve()
    raw = (
        load_config(config_path)
        if args.config
        else dict(
            trainer={"gym_config": str(config_path)},
            policy={"name": "motion_tracking"},
            algorithm={"name": "apg_actor_critic"},
            workflow={"preset": args.agent},
        )
    )
    recipe = compose(raw, config_path.parent)
    updates = None
    if "gym_config" in recipe.get("trainer", {}):
        trainer = recipe["trainer"]
        if (
            args.quaternion_order not in (None, "xyzw")
            or args.wm_checkpoint
            or args.evaluate_final is not None
        ):
            parser.error(
                "Packed motion tracking uses XYZW reference archives and separate evaluation"
            )
        if args.motion_path:
            trainer["motion"] = str(args.motion_path.resolve())
        if args.seed is not None:
            trainer["seed"] = args.seed
        if args.iterations is not None:
            bound = args.iterations * trainer["workflow"]["updates_per_collect"]
            if args.iterations <= 0 or abs(bound - round(bound)) > 1e-9:
                parser.error("Use a collection count ending on a policy update")
            updates = round(bound)
    else:
        recipe = normalize_recipe(recipe)
        config = recipe["workflow"]
        if args.evaluate_final is not None:
            config["evaluate_final"] = args.evaluate_final
        if args.iterations is not None:
            config["iterations"] = args.iterations
        if args.seed is not None:
            config["seed"] = args.seed
        if args.motion_path is not None:
            config.setdefault("task_options", {})["motion_path"] = str(
                args.motion_path.resolve()
            )
        if args.quaternion_order is not None:
            config.setdefault("task_options", {})[
                "quaternion_order"
            ] = args.quaternion_order
    try:
        train(
            recipe,
            config_path=config_path,
            output=args.output,
            resume=args.resume,
            updates=updates,
            wm_checkpoint=args.wm_checkpoint,
            eval_cap=args.eval_cap,
            num_envs=args.num_envs,
        )
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
