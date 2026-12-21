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

"""Internal sample defaults for the atomic-skill launcher."""

from __future__ import annotations

import argparse
from copy import deepcopy
import math
from typing import Any

from embodichain.cli.sim import add_sim_args_to_parser
from embodichain.utils import configclass

SCENES = (
    "pickup",
    "place",
    "pour",
    "press",
    "slide",
    "twist",
    "handover",
    "move_joint",
    "axis_align",
    "open_door",
    "move_held_object",
    "push_object",
)
ROBOTS = ("ur5", "franka", "ur10")
PLANNERS = ("trapezoidal", "toppra", "curobo")
MULTI_ROBOT_SCENES = frozenset({"pickup", "place", "move_joint", "handover"})

OPTIONS: dict[str, dict[str, Any]] = {
    "pickup": {"approach": "top", "custom_approach_direction": None},
    "place": {},
    "pour": {"rotate_angle": math.pi / 4},
    "press": {"press_distance": 0.03, "press_position": None, "rigid_object": False},
    "slide": {"translation_distance": 0.18, "approach_distance": 0.10},
    "twist": {"twist_angle": -0.7853981634, "rigid_object": False},
    "handover": {"is_horizontal": False},
    "move_joint": {},
    "move_held_object": {},
    "push_object": {},
    "axis_align": {"alignment": "upright"},
    "open_door": {
        "open_angle": math.radians(60),
        "approach_distance": 0.10,
        "retract_distance": 0.10,
        "door_waypoint_count": 50,
    },
}


@configclass
class AtomicSkillRunCfg:
    """Resolved sample selectors, fixed-scene factors and output settings."""

    skill: str = "pickup"
    physics: str = "default"
    robot: str = "ur5"
    gripper: str = "default"
    grasps: str | None = None
    mesh: str | None = None
    grasp_object: str | None = None
    grasp_count: int | None = None
    candidate_id: int | None = None
    planner: str = "trapezoidal"
    variants: int = 1
    expansion: str = "both"
    seed: int = 0
    device: str | None = None
    renderer: str = "auto"
    headless: bool = False
    arena_space: float | None = None
    gpu_id: int = 0
    real_time: bool = False
    output_dir: str = "/tmp/atomic-skill/pickup"
    save_video: bool = False
    save_trajectories: bool = True
    tcp_symmetry: str = "z_roll_180"
    grasp_approach_samples: int = 1
    n_sample: int = 10000
    force_reannotate: bool = False
    closing_mode: str = "open_length"
    preload_ratio: float = 0.1
    grasp_export_dir: str | None = None
    hold_steps: int | None = None

    @property
    def affordance_enabled(self) -> bool:
        return (
            self.variants > 1
            and self.expansion in ("affordance", "both")
            and self.skill not in {"move_joint", "push_object"}
        )

    @property
    def trajectory_enabled(self) -> bool:
        return self.variants > 1 and self.expansion in ("trajectory", "both")


def _sample_defaults(
    skill: str,
    *,
    physics: str = "default",
    robot: str = "ur5",
    planner: str = "trapezoidal",
) -> AtomicSkillRunCfg:
    """Validate sample compatibility before loading scene or simulator modules."""
    for value, choices, name in (
        (skill, SCENES, "skill"),
        (physics, ("default", "newton"), "physics"),
        (robot, ROBOTS, "robot"),
        (planner, PLANNERS, "planner"),
    ):
        if value not in choices:
            raise ValueError(f"{name} must be one of {choices}")
    if skill not in MULTI_ROBOT_SCENES and robot != "ur5":
        raise ValueError(
            f"Skill {skill!r} requires robot 'ur5'; the 'franka' and 'ur10' "
            "presets are supported by pickup, place, move_joint and handover"
        )
    return AtomicSkillRunCfg(
        skill=skill,
        physics=physics,
        robot=robot,
        planner=planner,
        output_dir=f"/tmp/atomic-skill/{skill}",
    )


def _add_gripper_args(
    parser: argparse.ArgumentParser, *, allow_so101: bool = True
) -> None:
    parser.add_argument(
        "--gripper",
        choices=("default", "so101", "revo1") if allow_so101 else ("default", "revo1"),
        default="default",
        help="UR5 hand preset. Revo1 validates grasp candidates before pickup or place.",
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--mesh", help="Revo1 target mesh in metres, Z up.")
    source.add_argument(
        "--object",
        dest="grasp_object",
        choices=("cube", "box", "cylinder"),
        help="Revo1 primitive mesh (default: cylinder).",
    )
    source.add_argument(
        "--grasps", help="Reuse a Revo1 validated.npz with its validation records."
    )
    parser.add_argument(
        "--grasp-count", type=int, help="Revo1 proposal budget (default: 96)."
    )
    parser.add_argument(
        "--candidate-id", type=int, help="Revo1 candidate ID in the validation archive."
    )


def _validate_gripper(args: argparse.Namespace | AtomicSkillRunCfg) -> None:
    """Keep validated Revo1 grasps separate from parallel-jaw sampling."""
    if args.gripper != "revo1":
        if any(
            v is not None
            for v in (
                args.grasps,
                args.candidate_id,
                args.mesh,
                args.grasp_object,
                args.grasp_count,
            )
        ):
            raise ValueError("Revo1 mesh and grasp options require --gripper revo1")
        return
    if args.grasp_count is not None:
        if args.grasp_count < 1:
            raise ValueError("--grasp-count must be positive")
        if args.grasps is not None:
            raise ValueError("--grasp-count cannot be used with --grasps")
    if args.robot != "ur5" or args.skill not in ("pickup", "place"):
        raise ValueError(
            "--gripper revo1 requires --robot ur5 and --skill pickup or place"
        )
    count = args.variants if isinstance(args, AtomicSkillRunCfg) else args.num_envs
    if args.physics != "default" or count != 1:
        raise ValueError(
            "Revo1 runs one validated grasp. Use --physics default and --variants 1."
        )
    if args.device is None:
        args.device = f"cuda:{args.gpu_id}"


def _add_closing_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--force_reannotate", "--force-reannotate", action="store_true")
    parser.add_argument(
        "--closing-mode", choices=("open_length", "fixed"), default="open_length"
    )
    parser.add_argument(
        "--preload-ratio",
        type=float,
        default=0.1,
        help="Subtract this fraction of the open pad separation from each sampled width.",
    )
    parser.add_argument(
        "--grasp-export-dir",
        help="Export hand.json and target.obj per cache key for Viser replay.",
    )


def _scene_args(cfg: AtomicSkillRunCfg) -> argparse.Namespace:
    """Build the compatibility arguments consumed by shared example scenes."""
    parser = argparse.ArgumentParser()
    add_sim_args_to_parser(parser)
    args = parser.parse_args([])
    vars(args).update(cfg.to_dict())
    vars(args).update(deepcopy(OPTIONS[cfg.skill]))
    args.num_envs = cfg.variants
    args.auto_play = True
    args.auto_play_video_path = None
    args.no_vis_eef_axis = False
    args.diagnose_plan = False
    args.headless_play = cfg.headless
    args.sampling_seed = cfg.seed
    args.sampling_attempt = 0
    args.affordance_branches = cfg.variants if cfg.affordance_enabled else 1
    return args


__all__: list[str] = []
