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
REVO1_ARMS = ("ur10", "ur5")
# Critical damping at twice the 0.5 ms Newton solver interval. Keep the
# passive followers on their URDF relation under load on both hand mounts.
REVO1_NEWTON_MIMIC_SOLREF = (0.001, 1.0)
DEFAULT_RECORD_SIZE = (640, 480)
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
    approach_direction: list[list[float]] | None = None
    approach_samples: int | None = None
    approach_angle_deg: float | None = None
    max_candidates: int | None = None
    pregrasp_clearance: float | None = None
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
    record_size: tuple[int, int] = DEFAULT_RECORD_SIZE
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


def _default_robot(gripper: str) -> str:
    return "ur10" if gripper == "revo1" else "ur5"


def _default_physics(skill: str, gripper: str) -> str:
    return "newton" if skill == "move_joint" or gripper == "revo1" else "default"


def _add_gripper_args(
    parser: argparse.ArgumentParser, *, allow_so101: bool = True
) -> None:
    parser.set_defaults(physics=None)
    parser.add_argument(
        "--gripper",
        choices=("default", "so101", "revo1") if allow_so101 else ("default", "revo1"),
        default="default",
        help="Hand preset. Revo1 defaults to UR10 and accepts UR5 for pickup or place.",
    )
    _add_revo1_args(parser)


def _add_revo1_args(parser: argparse.ArgumentParser) -> None:
    """Share the sampling and archive options with the standalone arm tutorial."""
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
        "--grasp-count", type=int, help="Revo1 pair and preshape draws (default: 96)."
    )
    parser.add_argument(
        "--approach-direction",
        nargs=3,
        type=float,
        action="append",
        metavar=("X", "Y", "Z"),
        help="Repeat to request multiple world directions per Revo1 contact pair.",
    )
    parser.add_argument(
        "--approach-samples", type=int, help="Revo1 rolls per direction (default: 3)."
    )
    parser.add_argument(
        "--approach-angle-deg",
        type=float,
        help="Revo1 roll half-width (default: 30 degrees).",
    )
    parser.add_argument(
        "--pregrasp-clearance",
        type=float,
        help="Revo1 open-hand approach clearance from the object in metres (default: 0.002).",
    )
    parser.add_argument(
        "--max-candidates",
        type=int,
        help="Max Revo1 hand trials after geometric filtering (default: 32).",
    )
    parser.add_argument(
        "--candidate-id", type=int, help="Revo1 candidate ID in the validation archive."
    )


def _revo1_sampling_args(args: argparse.Namespace) -> list[str]:
    """Serialize the same direction set and budgets for both launchers."""
    options = []
    for name in (
        "approach_samples",
        "approach_angle_deg",
        "max_candidates",
        "pregrasp_clearance",
    ):
        value = getattr(args, name, None)
        if value is not None:
            options.extend(["--" + name.replace("_", "-"), str(value)])
    for direction in getattr(args, "approach_direction", None) or ():
        options.extend(["--approach-direction", *map(str, direction)])
    return options


def _validate_gripper(args: argparse.Namespace | AtomicSkillRunCfg) -> None:
    """Keep validated Revo1 grasps separate from parallel-jaw sampling."""
    if args.physics is None:
        args.physics = _default_physics(args.skill, args.gripper)
    if args.robot is None:
        args.robot = _default_robot(args.gripper)
    sampling = (
        args.grasp_count,
        args.approach_direction,
        args.approach_samples,
        args.approach_angle_deg,
        args.max_candidates,
        args.pregrasp_clearance,
    )
    if args.gripper != "revo1":
        if any(
            v is not None
            for v in (
                args.grasps,
                args.candidate_id,
                args.mesh,
                args.grasp_object,
                *sampling,
            )
        ):
            raise ValueError("Revo1 mesh and grasp options require --gripper revo1")
        return
    if args.grasps is not None and any(v is not None for v in sampling):
        raise ValueError("Sampling options cannot be used with --grasps")
    for name in ("grasp_count", "approach_samples", "max_candidates"):
        value = getattr(args, name)
        if value is not None and value < 1:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.approach_angle_deg is not None and not 0 <= args.approach_angle_deg <= 180:
        raise ValueError("--approach-angle-deg must be in [0, 180]")
    if (
        args.pregrasp_clearance is not None
        and not 0 <= args.pregrasp_clearance < math.inf
    ):
        raise ValueError("--pregrasp-clearance must be finite and nonnegative")
    for direction in args.approach_direction or ():
        length = math.hypot(*direction)
        if not math.isfinite(length) or length < 1e-9:
            raise ValueError("--approach-direction must be finite and nonzero")
    if args.robot not in REVO1_ARMS or args.skill not in ("pickup", "place"):
        raise ValueError(
            "--gripper revo1 requires --robot ur10 or ur5 and --skill pickup or place"
        )
    count = args.variants if isinstance(args, AtomicSkillRunCfg) else args.num_envs
    if count != 1:
        raise ValueError("Revo1 runs one validated grasp. Use --variants 1.")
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
