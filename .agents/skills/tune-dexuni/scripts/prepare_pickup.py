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
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from unittest.mock import patch


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--robot", choices=("ur5", "ur10"), default="ur5")
    parser.add_argument("--gripper", choices=("so101", "default"))
    parser.add_argument(
        "--top-only",
        action="store_true",
        help="Limit the independent validator to the example's top approach, as a separate diagnostic recording",
    )
    parser.add_argument("--recheck", type=Path, help=argparse.SUPPRESS)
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

    args.gripper = args.gripper or ("default" if args.robot == "ur10" else "so101")
    changes = {}
    options = []
    if args.recheck:
        request = json.loads(args.recheck.read_text())
        changes = request["overrides"]
        source = Path(request["recording"])
        origin = json.loads((source / "expansion_manifest.json").read_text())["config"]
        args.robot, args.gripper = origin["robot"], origin["gripper"]
        args.match_validator = (source / "validator.json").is_file()
        args.top_only = (source / "top_only.json").is_file()
        args.seed = (origin["seed"] + 1) % 2**32
        args.variants = len(request["used"]) + 2
        for name in ("planner", "tcp_symmetry", "closing_mode", "preload_ratio"):
            options.extend(["--" + name.replace("_", "-"), str(origin[name])])
    if args.robot != "ur5" and args.gripper != "default":
        parser.error("Only UR5 supports the SO101 fixture")
    fixture = "ur10" if args.robot == "ur10" else args.gripper
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    _preflight(
        output,
        [f"pickup:{fixture}"],
        Path(__file__).resolve().with_name("pickup_trial.py"),
    )

    from examples.sim.atomic_skill import __main__ as launcher, support
    from embodichain.lab.sim.affordance.grasp import cache as labels

    from pickup_trial import _apply_physics, _apply_drives

    cfg = support._tutorial_physics_cfg("newton")
    _apply_physics(cfg, args.gripper == "so101", changes)
    stack = ExitStack()
    if args.match_validator or args.top_only:
        # The SO101 scene sets its own validation config after constructing the
        # generator. Supply physics before the cache key and job are built.
        job = labels.ValidatedGraspCache._label_job
        cfg.solver_cfg["mujoco_options"]["njmax"] = 256

        def aligned(cache, *values, **kwargs):
            if cache.physics != "newton":
                raise ValueError("Expected Newton grasp validation")
            if args.top_only:
                cache.validation_approach_directions = ((0.0, 0.0, -1.0),)
                cache.validation_support_up_axis = (0.0, 0.0, 1.0)
                cache.algorithm.update(
                    ray_deviation_angle=0.0, approach_deviation_angle=0.035
                )
                (output / "top_only.json").write_text(
                    json.dumps(cache.algorithm, indent=2) + "\n"
                )
            if args.match_validator:
                cache.validation_physics_config = {
                    "num_substeps": cfg.num_substeps,
                    "solver_cfg": cfg.solver_cfg,
                }
                (output / "validator.json").write_text(
                    json.dumps(cache.validation_physics_config, indent=2) + "\n"
                )
            return job(cache, *values, **kwargs)

    with stack:
        if args.match_validator or args.top_only:
            stack.enter_context(
                patch.object(labels, "_LABEL_CACHE_DIR", output / "validated")
            )
            stack.enter_context(
                patch.object(labels.ValidatedGraspCache, "_label_job", aligned)
            )
        if args.recheck:
            # Use the selected settings for the new scene and mounted-hand labels.
            create = support.SimulationManager
            spawn = create.add_robot

            def simulation(sim_cfg):
                _apply_physics(sim_cfg.physics_cfg, args.gripper == "so101", changes)
                return create(sim_cfg)

            def add_robot(sim, *, cfg):
                _apply_drives(cfg, fixture, changes)
                return spawn(sim, cfg=cfg)

            stack.enter_context(patch.object(support, "SimulationManager", simulation))
            stack.enter_context(patch.object(create, "add_robot", add_robot))

        launcher.cli(
            [
                "--skill",
                "pickup",
                "--physics",
                "newton",
                "--robot",
                args.robot,
                *options,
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

    if args.recheck:
        _select_fresh(output, request["used"])


def _select_fresh(output: Path, used: list[dict]) -> None:
    """Select by validated identity and local geometry, before scoring any row."""
    from pickup_trial import _grasp
    from run_trials import _same_poses, _write

    manifest = json.loads((output / "expansion_manifest.json").read_text())
    (record,) = manifest["replays"]
    if manifest["status"] != "executed" or record.get("measured_task_success") is False:
        raise ValueError("Fresh PickUp planning or host verification failed")

    fresh = {}
    for i in range(manifest["config"]["variants"]):
        item = _grasp(record, i)
        if any(
            item["label"] == other["label"] or _same_poses([item], [other])
            for other in used
        ):
            continue
        fresh[str(i)] = item
        used.append(item)
    if len(fresh) < 2:
        raise ValueError("Need at least two unseen valid object-relative grasps")
    _write(output / "fresh_grasps.json", fresh)


if __name__ == "__main__":
    _main()
