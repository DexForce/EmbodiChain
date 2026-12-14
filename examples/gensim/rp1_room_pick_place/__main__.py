# ----------------------------------------------------------------------------
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------
"""Run or render the four RP1 PartyMimic room pick-and-place tasks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

from ._scene_inputs import CASES

EXAMPLE = "gensim/rp1_room_pick_place"


def _layout(assets: Path, case: str) -> dict:
    root = assets / "configs"
    room = json.loads((root / "room.json").read_text())
    settings = json.loads((root / f"{case}.json").read_text())
    return {**room, **settings, "layout": {**room["layout"], **settings["layout"]}}


def main() -> int:
    """Dispatch simulation or offline rendering for a selected set of cases."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("run", "render"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", choices=CASES)
    args = parser.parse_args()
    output = args.output.resolve()
    cases = (args.case,) if args.case else CASES
    if args.operation == "run":
        from ._carry import run
        from ._resources import control_assets, scene_assets
        from ._task import JawTask, Settings

        actor, robot = control_assets()
        assets = scene_assets("physics")
        results = []
        for case in cases:
            layout = _layout(assets, case)
            settings = Settings(**layout["pickup"])
            settings.validate()
            task = JawTask(case, settings, layout, actor, robot, assets)
            options = argparse.Namespace(
                **layout["transport"], out=output / "runs" / case
            )
            results.append(run(task, options))
        return int(not all(results))

    if args.case:
        from ._render import render
        from ._resources import scene_assets

        render(
            output / "runs" / args.case,
            _layout(scene_assets("physics"), args.case),
            scene_assets("visuals"),
            output / "clips" / f"{args.case}.mp4",
            960,
            540,
        )
    else:
        from ._compose import compose

        # Each view owns a separate native renderer lifetime.
        for case in cases:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "embodichain",
                    "run-example",
                    EXAMPLE,
                    "render",
                    "--output",
                    str(output),
                    "--case",
                    case,
                ],
                check=True,
            )
        compose(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
