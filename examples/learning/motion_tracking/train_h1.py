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

"""Legacy policy-update CLI for the shared motion training session."""

from __future__ import annotations

import argparse
from pathlib import Path
from embodichain.extensions.tasks.locomotion.tracking._training.config import (
    validate_packed as _validate,
)
from embodichain.extensions.tasks.locomotion.tracking._training.packed_runtime import (
    CONFIG,
)
from embodichain.utils.config_paths import resolve_config_path
from embodichain.utils.utility import load_config

__all__: list[str] = []

_RECIPES = ("model_based_full", "blinkmimic", "xmimic_v2")


def main() -> None:
    """Run one named recipe. Short validation runs change only explicit overrides."""
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--recipe", choices=_RECIPES, default="model_based_full")
    selection.add_argument(
        "--config", type=Path, help="Use a local copy of a packaged H1 recipe."
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--updates", type=int, help="Absolute update target, including a resumed prefix"
    )
    parser.add_argument("--motion", type=Path)
    parser.add_argument("--clips", nargs="+")
    parser.add_argument("--num-envs", type=int)
    parser.add_argument(
        "--eval-cap",
        type=int,
        help="Diagnostic frame limit. Capped results cannot qualify.",
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    from embodichain.extensions.tasks.locomotion.tracking._training.workflow import (
        train as launch,
    )

    path = resolve_config_path(args.config or f"{CONFIG}/agents/{args.recipe}.yaml")
    from embodichain.extensions.tasks.locomotion.tracking._training.presets import (
        compose,
    )

    cfg = compose(load_config(path), path.parent)
    if args.motion:
        cfg["trainer"]["motion"] = str(args.motion.expanduser().resolve())
    if args.clips:
        cfg["trainer"]["clips"] = args.clips
    try:
        launch(
            cfg,
            config_path=path,
            output=args.output,
            resume=args.output / "latest.pt" if args.resume else None,
            updates=args.updates,
            num_envs=args.num_envs,
            eval_cap=args.eval_cap,
        )
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
