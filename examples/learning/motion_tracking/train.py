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

import time

_STARTED = time.perf_counter()

import argparse
from pathlib import Path
from embodichain.utils.config_paths import resolve_config_path
from embodichain.utils.utility import load_config
from embodichain.extensions.tasks.locomotion.tracking.workflow import (
    preset_names,
    train,
)

__all__: list[str] = []


def main() -> None:
    """Train a policy by physical collection count."""
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--config", type=Path)
    inputs.add_argument("--env", type=Path)
    parser.add_argument("--agent", choices=preset_names())
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--iterations", type=int, help="Absolute physical collection target"
    )
    parser.add_argument("--quaternion-order", choices=("xyzw", "wxyz"))
    parser.add_argument("--wm-checkpoint", type=Path)
    parser.add_argument(
        "--evaluate-final", action=argparse.BooleanOptionalAction, default=None
    )
    parser.add_argument(
        "--max-wall-seconds",
        type=float,
        help="Stop at a collection boundary and export the policy, including startup time",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--eval-cap", type=int)
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--seed", type=int)
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--motion-path", type=Path, dest="motion")
    sources.add_argument(
        "--corpus",
        type=Path,
        help="Use the training split of a prepared dataset directory",
    )
    parser.add_argument("--clips", nargs="+")
    args = vars(parser.parse_args())
    path = args.pop("config")
    env = args.pop("env", None)
    agent = args.pop("agent", None)
    if bool(agent) != bool(env):
        parser.error("Pass --env and --agent together")
    args["collections"] = args.pop("iterations")
    try:
        config_path = resolve_config_path(path or env).absolute()
        recipe = (
            load_config(config_path)
            if path
            else dict(
                trainer={"gym_config": str(config_path)},
                workflow={"preset": agent},
            )
        )
        train(recipe, config_path=config_path, started_at=_STARTED, **args)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
