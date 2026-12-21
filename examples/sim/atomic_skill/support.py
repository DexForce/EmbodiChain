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

"""Compose skill scenes and retain the original example imports."""

from __future__ import annotations

import argparse
import pathlib
import re
import time as time  # Kept for callers that patch playback timing.
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Literal

import torch

from embodichain.cli.sim import _demo_device_kwargs
from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.atomic_skills import (
    CompiledTrajectory,
)
from embodichain.lab.sim.cfg import (
    DefaultPhysicsCfg,
    LightCfg,
    MimicComplianceCfg,
    NewtonPhysicsCfg,
    PhysicsBackendCfg,
    RenderCfg,
    physics_cfg_for_backend,
)
from embodichain.lab.sim.motion.motion_generator import MotionGenCfg, MotionGenerator
from embodichain.lab.sim.motion.planners import (
    CuroboPlannerCfg,
    ToppraPlannerCfg,
    TrapezoidalPlannerCfg,
)
from embodichain.lab.sim.objects import RigidObject, Robot
from embodichain.lab.visualization import visualization_cfg_from_args
from embodichain.utils import logger

from .tcp_presets import (
    UR10_ROBOTIQ_2F_140_TCP as ROBOTIQ_2F_140_TCP,
)
from .tcp_presets import (
    ToolPoint,
)

from ._arguments import (
    TUTORIAL_PLANNERS,
    TutorialPlanner,
    TutorialRobot,
    TUTORIAL_ROBOTS,
    TutorialCliFeature,
    create_affordance_sampling_context,
    create_tutorial_argument_parser,
    log_affordance_branch_diagnostics,
    parse_affordance_sampling_arguments,
)
from ._defaults import (
    _FRANKA_TUTORIAL_BASE_ROTATION as _FRANKA_TUTORIAL_BASE_ROTATION,
    _GRIPPER_CONTACT_LINK_PATTERN as _GRIPPER_CONTACT_LINK_PATTERN,
    _UR_TUTORIAL_QPOS_LIMITS as _UR_TUTORIAL_QPOS_LIMITS,
    AUTO_PLAY_RECORD_FPS as AUTO_PLAY_RECORD_FPS,
    AUTO_PLAY_RECORD_MAX_MEMORY as AUTO_PLAY_RECORD_MAX_MEMORY,
    DEFAULT_AUTO_PLAY_LOOK_AT,
    DEFAULT_AXIS_LEN,
    DEFAULT_AXIS_SIZE,
    DEFAULT_GRIPPER_CLOSE_QPOS,
    DEFAULT_TUTORIAL_SUN_DIRECTION,
    DEFAULT_TUTORIAL_SUN_INTENSITY,
    GRIPPER_HAND_JOINT_PATTERN,
    ROBOTIQ_HAND_JOINT_PATTERN,
    TOP_DOWN_EEF_ROTATION,
    VIEWER_HEIGHT,
    VIEWER_WIDTH,
    DEFAULT_TUTORIAL_LIGHT_POS as DEFAULT_TUTORIAL_LIGHT_POS,
    DEXUNI_CUBE_CLOSE_QPOS,
    GRIPPER_URDF_PATH,
    NEWTON_GRASP_CONTACT_DAMPING,
    NEWTON_GRASP_CONTACT_STIFFNESS,
    NEWTON_GRASP_ROLLING_FRICTION,
    NEWTON_GRASP_TORSIONAL_FRICTION,
    NEWTON_NATIVE_CONTACT_DIMENSION,
    NEWTON_NATIVE_CONTACT_SETTLE_DURATION,
    RECORD_HEIGHT as RECORD_HEIGHT,
    RECORD_WIDTH as RECORD_WIDTH,
    ROBOTIQ_2F_140_URDF_PATH,
)
from ._plots import (
    OPERATOR_COLOURS as OPERATOR_COLOURS,
    TIMING_DASHES as TIMING_DASHES,
    VARIANT_CROWD_THRESHOLD as VARIANT_CROWD_THRESHOLD,
    VARIANT_PLOT_DPI as VARIANT_PLOT_DPI,
    _contact_phase_drift as _contact_phase_drift,
    _draw_ground_box as _draw_ground_box,
    _free_phase_deviation as _free_phase_deviation,
    _robot_link_points as _robot_link_points,
    _timing_key as _timing_key,
    _timing_linestyles as _timing_linestyles,
    _variant_legend_handles as _variant_legend_handles,
    _variant_styles as _variant_styles,
    _variant_tool_paths as _variant_tool_paths,
    _waypoint_tool_positions as _waypoint_tool_positions,
    save_tool_path_view,
    save_variant_joint_plot,
)
from ._replay import (
    _NONINTERACTIVE_DISPLAY_FLAGS as _NONINTERACTIVE_DISPLAY_FLAGS,
    _newton_native_contact_settle_steps as _newton_native_contact_settle_steps,
    _recording_fps as _recording_fps,
    _uses_noninteractive_display as _uses_noninteractive_display,
    draw_axis_marker,
    replay_trajectory,
    should_open_tutorial_window,
    should_wait_for_tutorial_input,
    start_auto_play_recording,
    stop_auto_play_recording,
)
from ._robots import (
    _FRANKA_ARM_JOINTS as _FRANKA_ARM_JOINTS,
    _FRANKA_DEFAULT_INIT_QPOS as _FRANKA_DEFAULT_INIT_QPOS,
    _FRANKA_URDF_DIR as _FRANKA_URDF_DIR,
    _PGI_FINGER_LINKS as _PGI_FINGER_LINKS,
    _PGI_JOINT as _PGI_JOINT,
    _PGI_TCP as _PGI_TCP,
    _PGI_URDF_PATH as _PGI_URDF_PATH,
    _FrankaPgiCfg as _FrankaPgiCfg,
    _newton_gripper_contacts as _newton_gripper_contacts,
    _resolve_robot_type as _resolve_robot_type,
    create_franka_panda_robot_cfg,
    create_tutorial_robot_cfg,
    create_ur5_gripper_robot_cfg,
    create_ur10_robotiq_robot_cfg,
)
from ._scene import (
    broadcast_pose_batch,
    broadcast_waypoint_pose_batch,
    clone_local_pose_from_first_env,
    configure_newton_gripper_contacts,
    configure_newton_link_contacts,
    create_antipodal_semantics,
    create_parallel_jaw_grasp_pose_generator,
    create_tutorial_rigid_body_physics as create_tutorial_rigid_body_physics,
    handle_validation_attrs,
)
from ._variants import (
    _JUNCTION_DUPLICATE_TOLERANCE as _JUNCTION_DUPLICATE_TOLERANCE,
    _drop_skill_junctions as _drop_skill_junctions,
    _tutorial_trajectory_template as _tutorial_trajectory_template,
    _variant_arm_columns as _variant_arm_columns,
    _variant_operator_name as _variant_operator_name,
    create_trajectory_variant_cfg,
    expand_tutorial_task_space_variants,
    expand_tutorial_trajectory_variants,
    log_trajectory_variant_diagnostics,
    parse_trajectory_variant_arguments,
    trajectory_variant_rows,
)

if TYPE_CHECKING:
    from embodichain.lab.sim.atomic_skills import (
        AtomicSkillEngine,
        PlanningContext,
        ResolvedSkillRequest,
        SkillInvocation,
    )


def _tutorial_physics_cfg(
    backend: Literal["default", "newton"],
) -> PhysicsBackendCfg:
    """Build the shared physics configuration for atomic-skill tutorials.

    DexUni owns collision detection. Rigid-only scenes let the solver resolve
    ownership from the scene unless a sample provides an explicit selector.
    """
    physics_cfg = physics_cfg_for_backend(backend)
    if isinstance(physics_cfg, NewtonPhysicsCfg):
        # Keep 0.5 ms internal solver steps for stable robot contacts. Newton's
        # tuning guide recommends reducing the solver interval for stiff
        # contacts and fast-changing manipulator loads. DexSim sizes
        # contact/constraint buffers from the finalized scene, including the
        # contact dimensions authored on gripper and object surfaces.
        physics_cfg.num_substeps = 20
        physics_cfg.collision_cfg = None
        physics_cfg.solver_cfg = {
            "solver_type": "dexuni",
            "mujoco_options": {
                "solver": "newton",
                "integrator": "implicitfast",
                "iterations": 20,
                "ls_iterations": 100,
                "cone": "elliptic",
                "impratio": 1_000.0,
                "enable_multiccd": True,
            },
        }
    return physics_cfg


def create_tutorial_simulation(
    args: argparse.Namespace,
    *,
    arena_space: float = 2.5,
    sun_direction: Sequence[float] = DEFAULT_TUTORIAL_SUN_DIRECTION,
    default_num_substeps: int | None = None,
    newton_solver_options: Mapping[str, object] | None = None,
) -> SimulationManager:
    """Create the shared simulation setup used by atomic-skill tutorials.

    Args:
        args: Parsed launcher arguments containing environment count, device,
            and renderer selections.
        arena_space: Spacing between parallel simulation arenas in meters.
        sun_direction: Direction of the single global sun light. The vector
            points from the light toward the scene.
        default_num_substeps: Native contact steps per manager step on the
            Default backend. Omit to retain the backend's configuration.
        newton_solver_options: Scene-specific Newton solver options, applied
            before model construction.

    Returns:
        A simulation manager with the tutorial key light configured.
    """
    if (
        getattr(args, "run", None) is None
        and getattr(args, "auto_play", False)
        and args.renderer == "no-render"
    ):
        raise ValueError(
            "--auto_play records video and requires a renderer. "
            "Use --headless without --auto_play for playback with --renderer no-render."
        )
    physics_cfg = _tutorial_physics_cfg(getattr(args, "physics", "newton"))
    if isinstance(physics_cfg, DefaultPhysicsCfg) and default_num_substeps is not None:
        physics_cfg.num_substeps = default_num_substeps
    elif getattr(args, "gripper", None) == "so101":
        # Keep replay and grasp validation on the same integration interval.
        physics_cfg.num_substeps = (
            16 if isinstance(physics_cfg, NewtonPhysicsCfg) else 4
        )
    if newton_solver_options is not None:
        if not isinstance(physics_cfg, NewtonPhysicsCfg):
            raise ValueError("Newton solver options require the Newton backend.")
        physics_cfg.solver_cfg = {**physics_cfg.solver_cfg, **newton_solver_options}
    if (
        getattr(args, "arena_space", None) is not None
        and getattr(args, "run", None) is not None
    ):
        arena_space = args.arena_space
    sim = SimulationManager(
        SimulationManagerCfg(
            width=VIEWER_WIDTH,
            height=VIEWER_HEIGHT,
            headless=True,
            num_envs=args.num_envs,
            **_demo_device_kwargs(args),
            physics_cfg=physics_cfg,
            render_cfg=RenderCfg(renderer=args.renderer),
            physics_dt=1.0 / 100.0,
            arena_space=arena_space,
            visualization=visualization_cfg_from_args(args),
        )
    )
    if sim.has_native_renderer:
        sim.add_light(
            cfg=LightCfg(
                uid="main_light",
                light_type="sun",
                color=(0.6, 0.6, 0.6),
                intensity=DEFAULT_TUTORIAL_SUN_INTENSITY,
                direction=tuple(sun_direction),
            )
        )
    return sim


def run_tutorial(main: Callable[[], None]) -> None:
    """Run a tutorial entry point and release its simulation at top level.

    ``SimulationManager.destroy`` defers native cleanup because action and
    planner locals may still retain wrapped C++ objects. Calling it only after
    ``main`` has unwound makes the cleanup deterministic and avoids native
    teardown during Python interpreter finalization.

    Args:
        main: Zero-argument tutorial entry point.
    """
    interrupted = False
    try:
        try:
            main()
        except KeyboardInterrupt:
            # Handle Ctrl+C before native cleanup.  An active traceback keeps
            # main() locals (including borrowed C++ material wrappers) alive;
            # destroying World first would make their later destructors unsafe.
            interrupted = True
            logger.log_info("Tutorial interrupted; shutting down cleanly.")
    finally:
        if SimulationManager.is_instantiated():
            sim = SimulationManager.get_instance()
            if not getattr(sim, "_is_constructed", False):
                SimulationManager.reset(getattr(sim, "instance_id", 0))
            else:
                if sim.is_window_recording():
                    sim.stop_window_record()
                sim.wait_window_record_saves()
                sim.destroy(exit_process=False)
                SimulationManager.flush_cleanup_queue()

    if interrupted:
        raise SystemExit(130)


def add_ur5_gripper_robot(
    sim: SimulationManager,
    init_pos: Sequence[float] = (0.0, 0.0, 0.0),
    init_qpos: Sequence[float] | None = None,
    tcp_z: float | None = None,
    *,
    tcp_point: ToolPoint = "default",
    newton_mimic_stabilizer: bool = False,
) -> Robot:
    """Add the standard UR5 plus PGI gripper tutorial robot.

    Args:
        sim: Simulation manager that owns the robot.
        init_pos: Root position of the robot in its arena.
        init_qpos: Initial arm and finger positions.
        newton_mimic_stabilizer: Stabilize the follower finger during a loaded turn.
        tcp_z: Explicit Python calibration override; omission uses the fixture preset.
        tcp_point: Named tool point in the UR5/PGI fixture preset.

    Returns:
        The added robot instance.
    """
    robot_cfg = create_ur5_gripper_robot_cfg(
        init_pos=init_pos,
        init_qpos=init_qpos,
        tcp_z=tcp_z,
        tcp_point=tcp_point,
    )
    if newton_mimic_stabilizer and sim.is_newton_backend:
        robot_cfg.root_props.newton_mimic_stabilizer = True
    configure_newton_gripper_contacts(sim, robot_cfg)
    return sim.add_robot(cfg=robot_cfg)


def add_ur5_handle_robot(
    sim: SimulationManager,
    *,
    arm_stiffness: float | None = None,
    arm_damping: float | None = None,
) -> Robot:
    """Add the UR5/PGI fixture for pulling an articulated handle under load.

    Args:
        sim: Simulation that owns the handle scene.
        arm_stiffness: Optional arm drive stiffness for tracking a constrained handle.
        arm_damping: Optional arm drive damping for the same trajectory.

    Returns:
        The mounted robot shared by Slide and OpenDoor.
    """
    robot_cfg = create_ur5_gripper_robot_cfg(
        init_qpos=[0.0, -1.57, 1.57, -3.14, -1.57, 0.0, 0.0, 0.0],
        tcp_point="grasp",
    )
    if arm_stiffness is not None:
        robot_cfg.joint_drive_props.stiffness["arm"] = arm_stiffness
    if arm_damping is not None:
        robot_cfg.joint_drive_props.damping["arm"] = arm_damping
    # Retain pad pressure under load at the width-specific closing target.
    robot_cfg.joint_drive_props.stiffness[GRIPPER_HAND_JOINT_PATTERN] = 5e3
    robot_cfg.joint_drive_props.damping[GRIPPER_HAND_JOINT_PATTERN] = 5e2
    if not sim.is_newton_backend:
        # Match the rigid finger coupling used by the default validation rig.
        robot_cfg.mimic_compliance = {
            GRIPPER_HAND_JOINT_PATTERN: MimicComplianceCfg(
                natural_frequency=0.0, damping_ratio=0.0
            )
        }
    configure_newton_gripper_contacts(sim, robot_cfg)
    return sim.add_robot(cfg=robot_cfg)


def add_tutorial_robot(
    sim: SimulationManager,
    robot_type: TutorialRobot,
    init_pos: Sequence[float] = (0.0, 0.0, 0.0),
    init_qpos: Sequence[float] | None = None,
    *,
    newton_gripper_friction: float | None = None,
    arm_damping: float | None = None,
    **kwargs: object,
) -> Robot:
    """Add a selected tutorial robot with the shared PGI gripper.

    Args:
        sim: Simulation manager that owns the robot.
        robot_type: Tutorial robot family to construct.
        init_pos: Root position of the robot in its arena.
        init_qpos: Optional full robot joint configuration.
        newton_gripper_friction: Optional sliding friction for gripper links.
        arm_damping: Optional arm drive damping applied before spawning.

    Returns:
        The added robot instance.

    Raises:
        ValueError: If ``robot_type`` is not supported.
    """
    robot_cfg = create_tutorial_robot_cfg(
        robot_type,
        init_pos=init_pos,
        init_qpos=init_qpos,
        **kwargs,
    )
    if arm_damping is not None:
        robot_cfg.joint_drive_props.damping["arm"] = arm_damping
    configure_newton_gripper_contacts(sim, robot_cfg, friction=newton_gripper_friction)
    return sim.add_robot(cfg=robot_cfg)


def create_tutorial_motion_generator(
    robot: Robot,
    planner: TutorialPlanner = "trapezoidal",
) -> MotionGenerator:
    """Create a selected non-neural motion generator for a tutorial robot.

    The selector intentionally mirrors the planner types that are usable from
    the atomic-skill tutorials. ``NeuralPlanner`` is omitted because it needs
    a model-specific ONNX configuration and is not a drop-in backend for these
    examples.

    Args:
        robot: Robot whose trajectories will be planned.
        planner: Planner backend to construct.

    Returns:
        The configured motion generator for ``planner``.

    Raises:
        ValueError: If ``planner`` is not one of the supported tutorial
            backends.
    """
    planner_cfg_types = {
        "toppra": ToppraPlannerCfg,
        "trapezoidal": TrapezoidalPlannerCfg,
        "curobo": CuroboPlannerCfg,
    }
    if planner not in TUTORIAL_PLANNERS:
        raise ValueError(
            f"Unsupported tutorial planner {planner!r}; "
            f"choose one of {TUTORIAL_PLANNERS}."
        )
    planner_cfg = planner_cfg_types[planner](robot_uid=robot.uid)
    return MotionGenerator(cfg=MotionGenCfg(planner_cfg=planner_cfg))


def create_toppra_motion_generator(
    robot: Robot,
    planner: TutorialPlanner = "toppra",
) -> MotionGenerator:
    """Create a tutorial motion generator, defaulting to TOPPRA.

    ``planner`` keeps this historical helper compatible while allowing a
    tutorial to opt into the shared command-line selector.

    Args:
        robot: Robot whose trajectories will be planned.
        planner: Planner backend to construct.

    Returns:
        The configured motion generator.
    """
    return create_tutorial_motion_generator(robot, planner)


def create_trapezoidal_motion_generator(
    robot: Robot,
    planner: TutorialPlanner = "trapezoidal",
) -> MotionGenerator:
    """Create a tutorial motion generator, defaulting to trapezoidal timing.

    Args:
        robot: Robot whose trajectories will be planned.
        planner: Planner backend to construct.

    Returns:
        The configured motion generator.
    """
    return create_tutorial_motion_generator(robot, planner)


def create_curobo_motion_generator(
    robot: Robot,
    planner: TutorialPlanner = "curobo",
    *,
    use_cuda_graph: bool = True,
) -> MotionGenerator:
    """Create a cuRobo-backed motion generator for a tutorial robot.

    Args:
        robot: Robot whose trajectories will be planned.
        planner: Planner backend to construct. The default preserves the
            historical cuRobo helper behavior.
        use_cuda_graph: Whether cuRobo may capture CUDA graphs. Disable this
            when the tutorial uses Newton physics, which owns CUDA graph
            capture on the same device.

    Returns:
        The configured motion generator.
    """
    if planner != "curobo":
        return create_tutorial_motion_generator(robot, planner)
    return MotionGenerator(
        cfg=MotionGenCfg(
            planner_cfg=CuroboPlannerCfg(
                robot_uid=robot.uid,
                use_cuda_graph=use_cuda_graph,
            )
        )
    )


def get_hand_open_close_qpos(
    robot: Robot,
    *,
    hand_control_part: str = "eef",
    close_qpos: float | Sequence[float] = DEFAULT_GRIPPER_CLOSE_QPOS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return open and closed positions for a tutorial parallel gripper.

    PGI and PGC hands use their lower position limit as the open command. A Robotiq
    2F-140 hand is recognized from its six expanded finger/knuckle joint names;
    its open command is zero and a scalar close magnitude is negated for the
    three knuckle joints according to the URDF mimic directions. Supplying a
    sequence always uses those explicit signed per-joint positions.

    Args:
        robot: Robot containing the gripper control part.
        hand_control_part: Name of the gripper control part.
        close_qpos: Desired scalar close magnitude or explicit per-joint closed
            positions, clamped to joint limits.

    Returns:
        Open and closed joint-position tensors on the robot device.
    """
    hand_limits = robot.get_qpos_limits(name=hand_control_part)[0].to(
        device=robot.device, dtype=torch.float32
    )
    hand_joint_names = tuple(robot.cfg.control_parts.get(hand_control_part, ()))
    is_robotiq_2f_140 = len(hand_joint_names) == 6 and all(
        re.fullmatch(ROBOTIQ_HAND_JOINT_PATTERN, joint_name)
        for joint_name in hand_joint_names
    )
    if isinstance(close_qpos, Sequence) and not isinstance(close_qpos, (str, bytes)):
        hand_close = torch.as_tensor(
            close_qpos,
            device=robot.device,
            dtype=torch.float32,
        )
        if hand_close.shape != (hand_limits.shape[0],):
            raise ValueError(
                "close_qpos must contain one value per hand joint; expected "
                f"{hand_limits.shape[0]}, got {tuple(hand_close.shape)}."
            )
    else:
        hand_close = torch.full_like(hand_limits[:, 1], float(close_qpos))
        if is_robotiq_2f_140:
            directions = torch.tensor(
                [
                    -1.0 if "knuckle_joint" in joint_name else 1.0
                    for joint_name in hand_joint_names
                ],
                device=robot.device,
                dtype=torch.float32,
            )
            hand_close = hand_close * directions
    hand_open = (
        torch.zeros_like(hand_limits[:, 0]) if is_robotiq_2f_140 else hand_limits[:, 0]
    )
    return hand_open, torch.clamp(
        hand_close,
        min=hand_limits[:, 0],
        max=hand_limits[:, 1],
    )


def make_top_down_eef_pose(position: torch.Tensor) -> torch.Tensor:
    """Build the standard downward-facing TCP pose at ``position``.

    Args:
        position: Three-dimensional position for the tool center point.

    Returns:
        A homogeneous end-effector pose.
    """
    pose = torch.eye(4, dtype=torch.float32, device=position.device)
    pose[:3, :3] = torch.tensor(
        TOP_DOWN_EEF_ROTATION,
        dtype=torch.float32,
        device=position.device,
    )
    pose[:3, 3] = position
    # Restore orthonormality lost by the authored four-decimal rotation.
    u, _, vh = torch.linalg.svd(pose[:3, :3])
    pose[:3, :3] = u @ vh
    return pose


def format_tensor(tensor: torch.Tensor) -> str:
    """Format a tensor compactly for tutorial log messages.

    Args:
        tensor: Tensor to render for a human-readable log message.

    Returns:
        A rounded Python-list representation.
    """
    rounded = (tensor.detach().cpu() * 10000.0).round() / 10000.0
    return str(rounded.tolist())


def make_eef_pose_at(robot: Robot, position: torch.Tensor) -> torch.Tensor:
    """Reuse the current TCP orientation at a requested position.

    Args:
        robot: Robot whose current arm pose supplies the orientation.
        position: Position tensor with shape ``(3,)`` or ``(num_envs, 3)``.

    Returns:
        A single or batched homogeneous pose matching ``position``.
    """
    pose = robot.compute_fk(
        qpos=robot.get_qpos(name="arm"), name="arm", to_matrix=True
    ).clone()
    if position.dim() == 1:
        pose = pose[0]
    pose[..., :3, 3] = position
    return pose


def initialize_pre_pick_robot_pose(
    robot: Robot,
    obj: RigidObject,
    hand_open: torch.Tensor,
    *,
    height: float = 0.36,
    clear_dynamics: bool = True,
) -> None:
    """Set a tutorial robot at a deterministic open-gripper pose above an object.

    Args:
        robot: Robot to initialize.
        obj: Object below the pre-pick TCP pose.
        hand_open: Open gripper joint positions.
        height: World-Z coordinate for the pre-pick TCP pose.
        clear_dynamics: Clear robot dynamics after initialization. Disable only
            after the host has cleared the complete Newton articulation world.

    Raises:
        RuntimeError: If the pre-pick pose is unreachable.
    """
    position = obj.get_local_pose(to_matrix=True)[:, :3, 3].clone()
    position[:, 2] = height
    ik_success, arm_qpos = robot.compute_ik(
        pose=make_eef_pose_at(robot, position),
        joint_seed=robot.get_qpos(name="arm"),
        name="arm",
    )
    if not torch.all(ik_success):
        raise RuntimeError("Failed to initialize the robot at the pre-pick pose.")

    hand_qpos = hand_open.unsqueeze(0).repeat(robot.get_qpos().shape[0], 1)
    for target in (False, True):
        robot.set_qpos(arm_qpos, name="arm", target=target)
        robot.set_qpos(hand_qpos, name="eef", target=target)
    if clear_dynamics:
        robot.clear_dynamics()


def prepare_tutorial_scene(
    sim: SimulationManager,
    args: argparse.Namespace,
    prompt: str,
) -> bool:
    """Open an interactive scene and optionally wait before planning.

    Args:
        sim: Simulation manager used by the tutorial.
        args: Parsed tutorial arguments.
        prompt: Prompt displayed for interactive runs.

    Returns:
        Whether the caller should retain later interactive pauses.
    """
    wait_for_user = should_wait_for_tutorial_input(args)
    if should_open_tutorial_window(args):
        sim.open_viewer()
    if wait_for_user:
        sim.wait_for_input(prompt)
    return wait_for_user


def publish_tutorial_scene(sim: SimulationManager, args: argparse.Namespace) -> None:
    """Immediately push the current scene to the Viser browser.

    Tutorials build their scene and then run slow grasp annotation and motion
    planning before the next :meth:`SimulationManager.update`. Without this call
    the browser stays empty during that gap. It is a no-op unless ``--viser`` is
    set, so callers can always invoke it right after assembling the scene.

    Args:
        sim: Simulation manager whose scene should be published.
        args: Parsed tutorial arguments.
    """
    if getattr(args, "viser", False) or getattr(args, "web", False):
        sim.capture_visualization_safely(force=True)


def serve_tutorial_scene(
    sim: SimulationManager,
    args: argparse.Namespace,
    *,
    message: str = "Viser browser preview open. Press Ctrl+C to exit.",
) -> bool:
    """Keep stepping the simulation so the Viser browser stays live.

    After a tutorial replays its trajectory the process would otherwise exit and
    tear the browser scene down. When ``--viser`` is set this blocks with a
    physics-stepping loop until the user interrupts (``Ctrl+C``); otherwise it is
    a no-op, so callers can always invoke it just before cleanup.

    Args:
        sim: Simulation manager to keep stepping.
        args: Parsed tutorial arguments.
        message: Informational message logged before the keep-alive loop.

    Returns:
        Whether a keep-alive loop was run.
    """
    if getattr(args, "run", None) is not None:
        return False
    if not (getattr(args, "viser", False) or getattr(args, "web", False)):
        return False
    logger.log_info(message, color="green")
    try:
        while True:
            sim.update(step=1)
    except KeyboardInterrupt:
        pass
    return True


def _compile_demo(
    engine: AtomicSkillEngine,
    args: argparse.Namespace,
    invocations: Iterable[SkillInvocation],
    context: PlanningContext,
) -> CompiledTrajectory:
    """Compile a sample through its explicit host, or the standalone engine."""
    from embodichain.lab.sim.affordance.grasp.cache import ValidatedGraspCache
    from embodichain.lab.sim.atomic_skills import prepare_grasp_request

    generators = engine.grasp_pose_generators
    caches = [
        g.validated_labels
        for g in generators.values()
        if isinstance(getattr(g, "validated_labels", None), ValidatedGraspCache)
    ]
    if caches:
        for cache in caches:
            cache.closing_mode = getattr(args, "closing_mode", cache.closing_mode)
            cache.preload_ratio = getattr(args, "preload_ratio", cache.preload_ratio)
            if directory := getattr(args, "grasp_export_dir", None):
                cache.export_dir = pathlib.Path(directory)

        def prepare(invocation: SkillInvocation) -> ResolvedSkillRequest:
            request = engine.resolve(invocation)
            prepare_grasp_request(request, generators, context)
            return request

        invocations = map(prepare, invocations)
    run = getattr(args, "run", None)
    return (
        engine.compile(invocations, context)
        if run is None
        else run.compile(engine, invocations, context)
    )


__all__ = [
    "save_tool_path_view",
    "save_variant_joint_plot",
    "trajectory_variant_rows",
    "log_trajectory_variant_diagnostics",
    "expand_tutorial_task_space_variants",
    "expand_tutorial_trajectory_variants",
    "create_trajectory_variant_cfg",
    "parse_trajectory_variant_arguments",
    "DEFAULT_AUTO_PLAY_LOOK_AT",
    "DEFAULT_AXIS_LEN",
    "DEFAULT_AXIS_SIZE",
    "DEFAULT_GRIPPER_CLOSE_QPOS",
    "DEXUNI_CUBE_CLOSE_QPOS",
    "DEFAULT_TUTORIAL_SUN_DIRECTION",
    "DEFAULT_TUTORIAL_SUN_INTENSITY",
    "GRIPPER_HAND_JOINT_PATTERN",
    "GRIPPER_URDF_PATH",
    "ROBOTIQ_2F_140_TCP",
    "ROBOTIQ_2F_140_URDF_PATH",
    "ROBOTIQ_HAND_JOINT_PATTERN",
    "NEWTON_GRASP_CONTACT_DAMPING",
    "NEWTON_GRASP_CONTACT_STIFFNESS",
    "NEWTON_GRASP_ROLLING_FRICTION",
    "NEWTON_GRASP_TORSIONAL_FRICTION",
    "NEWTON_NATIVE_CONTACT_DIMENSION",
    "NEWTON_NATIVE_CONTACT_SETTLE_DURATION",
    "TOP_DOWN_EEF_ROTATION",
    "TutorialCliFeature",
    "TutorialPlanner",
    "TutorialRobot",
    "TUTORIAL_PLANNERS",
    "TUTORIAL_ROBOTS",
    "add_tutorial_robot",
    "add_ur5_gripper_robot",
    "add_ur5_handle_robot",
    "broadcast_pose_batch",
    "broadcast_waypoint_pose_batch",
    "clone_local_pose_from_first_env",
    "configure_newton_gripper_contacts",
    "configure_newton_link_contacts",
    "create_antipodal_semantics",
    "handle_validation_attrs",
    "create_affordance_sampling_context",
    "create_parallel_jaw_grasp_pose_generator",
    "create_curobo_motion_generator",
    "create_franka_panda_robot_cfg",
    "create_trapezoidal_motion_generator",
    "create_toppra_motion_generator",
    "create_tutorial_argument_parser",
    "create_tutorial_motion_generator",
    "create_tutorial_robot_cfg",
    "create_tutorial_simulation",
    "create_ur10_robotiq_robot_cfg",
    "create_ur5_gripper_robot_cfg",
    "format_tensor",
    "get_hand_open_close_qpos",
    "initialize_pre_pick_robot_pose",
    "log_affordance_branch_diagnostics",
    "make_eef_pose_at",
    "make_top_down_eef_pose",
    "prepare_tutorial_scene",
    "parse_affordance_sampling_arguments",
    "publish_tutorial_scene",
    "replay_trajectory",
    "run_tutorial",
    "serve_tutorial_scene",
    "should_open_tutorial_window",
    "should_wait_for_tutorial_input",
    "start_auto_play_recording",
    "stop_auto_play_recording",
    "draw_axis_marker",
]


def initialize_benchmark_simulation(args) -> "SimulationManager":
    """Create the tutorial simulation from a benchmark-style namespace.

    Benchmark argument namespaces carry only ``device``/``renderer``; fill the
    remaining launcher fields with tutorial defaults so
    :func:`create_tutorial_simulation` accepts them unchanged.

    Args:
        args: Namespace with optional ``num_envs``/``device``/``renderer``.

    Returns:
        The shared tutorial simulation.
    """
    namespace = argparse.Namespace(
        num_envs=getattr(args, "num_envs", 1),
        device=getattr(args, "device", "cpu"),
        renderer=getattr(args, "renderer", "auto"),
        headless=True,
    )
    return create_tutorial_simulation(namespace)


def compute_pick_close_end_step(compiled=None, invocation_index: int = 0) -> int:
    """Trajectory step where PickUp's hand-close segment ends (lift start).

    Args:
        compiled: Optional compiled engine result; when given, the exact
            ``lift`` segment start of the selected invocation is returned.
        invocation_index: Invocation to inspect within ``compiled``.

    Returns:
        Step index separating the grasp phase from the lift phase. Without a
        compiled result this uses the tutorial defaults
        (``sample_count=120`` + ``hand_interp_steps=12`` + ``settle=0``).
    """
    if compiled is not None:
        return int(compiled.segment(invocation_index, "lift").start)
    return 120 + 12
