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
from .presets import PRESETS
from .workflow import train

__all__: list[str] = []


def main(*, legacy: bool = False) -> None:
    """Train by collection count, or accept the historical packed update CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=not legacy)
    inputs.add_argument("--config", type=Path)
    if legacy:
        inputs.add_argument(
            "--recipe",
            choices=("model_based_full", *PRESETS),
            default="model_based_full",
        )
        parser.add_argument("--updates", type=int)
        parser.add_argument("--resume", action="store_true")
    else:
        inputs.add_argument("--env", type=Path)
        parser.add_argument("--agent", choices=PRESETS)
        parser.add_argument("--resume", type=Path)
        parser.add_argument(
            "--iterations", type=int, help="Absolute physical collection target"
        )
        parser.add_argument("--quaternion-order", choices=("xyzw", "wxyz"))
        parser.add_argument("--wm-checkpoint", type=Path)
        parser.add_argument(
            "--evaluate-final", action=argparse.BooleanOptionalAction, default=None
        )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--eval-cap", type=int)
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--motion" if legacy else "--motion-path", type=Path, dest="motion"
    )
    parser.add_argument("--clips", nargs="+")
    args = vars(parser.parse_args())
    path = args.pop("config")
    env = args.pop("env", None)
    agent = args.pop("agent", None)
    if bool(agent) != bool(env):
        parser.error("Pass --env and --agent together")
    if legacy:
        from .packed_runtime import CONFIG

        name = args.pop("recipe")
        path = path or f"{CONFIG}/agents/{name}.yaml"
        args["resume"] = args["output"] / "latest.pt" if args["resume"] else None
    else:
        args["collections"] = args.pop("iterations")
    try:
        config_path = resolve_config_path(path or env).resolve()
        recipe = (
            load_config(config_path)
            if path
            else dict(
                trainer={"gym_config": str(config_path)},
                workflow={"preset": agent},
            )
        )
        train(recipe, config_path=config_path, **args)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
