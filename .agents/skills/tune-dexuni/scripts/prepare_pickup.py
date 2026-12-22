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

"""Record a nominal Atomic PickUp with optional DexUni validator alignment."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sys
from unittest.mock import patch


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gripper", choices=["so101", "default"], default="so101")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--variants",
        type=int,
        default=1,
        help="Distinct built-in affordance branches including the nominal grasp",
    )
    parser.add_argument(
        "--match-validator",
        action="store_true",
        help="Use the replay solver options and 256 constraint rows for independent grasp validation",
    )
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    from run_trials import _preflight

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    _preflight(
        output,
        [f"pickup:{args.gripper}"],
        Path(__file__).resolve().with_name("pickup_trial.py"),
    )

    from examples.sim.atomic_skill import __main__ as launcher, support
    from embodichain.lab.sim.affordance.grasp.cache import ValidatedGraspCache

    cfg = support._tutorial_physics_cfg("newton")
    if cfg.solver_cfg["solver_type"] != "dexuni":
        raise ValueError("The example must select DexUni")
    context = nullcontext()
    if args.match_validator:
        # The SO101 scene sets its own validation config after constructing the
        # generator. Supply physics before the cache key and job are built.
        job = ValidatedGraspCache._label_job
        cfg.solver_cfg["mujoco_options"]["njmax"] = 256

        def aligned(cache, *values, **kwargs):
            if cache.physics != "newton":
                raise ValueError("Expected Newton grasp validation")
            cache.validation_physics_config = {
                "num_substeps": (cache.validation_physics_config or {}).get(
                    "num_substeps", cfg.num_substeps
                ),
                "solver_cfg": cfg.solver_cfg,
            }
            (output / "validator.json").write_text(
                json.dumps(cache.validation_physics_config, indent=2) + "\n"
            )
            return job(cache, *values, **kwargs)

        context = patch.object(ValidatedGraspCache, "_label_job", aligned)
    with context:
        launcher.cli(
            [
                "--skill",
                "pickup",
                "--physics",
                "newton",
                "--robot",
                "ur5",
                "--variants",
                str(args.variants),
                "--expansion",
                "affordance",
                "--gripper",
                args.gripper,
                "--seed",
                str(args.seed),
                "--headless",
                "--renderer",
                "no-render",
                "--output-dir",
                str(output),
            ]
        )


if __name__ == "__main__":
    _main()
