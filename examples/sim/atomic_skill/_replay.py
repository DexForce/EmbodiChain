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

"""Play, record and inspect a compiled trajectory."""

from __future__ import annotations

import argparse
import math
from collections.abc import Callable, Mapping, Sequence

import torch

from embodichain.lab.sim import SimulationManager
from embodichain.lab.sim.atomic_skills import (
    CompiledTrajectory,
    TimedTrajectory,
)
from embodichain.lab.sim.cfg import (
    MarkerCfg,
)
from embodichain.lab.sim.objects import Robot

from ._defaults import (
    AUTO_PLAY_RECORD_FPS,
    AUTO_PLAY_RECORD_MAX_MEMORY,
    DEFAULT_AUTO_PLAY_LOOK_AT,
    DEFAULT_AXIS_LEN,
    DEFAULT_AXIS_SIZE,
    DEFAULT_RECORD_SIZE,
    NEWTON_NATIVE_CONTACT_SETTLE_DURATION,
)


def replay_trajectory(
    sim: SimulationManager,
    robot: Robot,
    trajectory: TimedTrajectory | torch.Tensor,
    args: argparse.Namespace,
    *,
    video_prefix: str,
    hold_steps: int,
    trajectory_sim_steps: int | None = None,
    hold_sim_steps: int = 2,
    joint_ids: list[int] | None = None,
    on_trajectory_step: Callable[[int, int], None] | None = None,
    look_at: tuple[Sequence[float], Sequence[float], Sequence[float]] | None = None,
    record: bool = True,
    record_fps: int = AUTO_PLAY_RECORD_FPS,
    compiled: CompiledTrajectory | None = None,
) -> None:
    """Replay a trajectory, optionally record it, and hold its final pose.

    Args:
        sim: Simulation manager to step and record.
        robot: Robot receiving full-DOF trajectory positions.
        trajectory: Timed full-robot trajectory, or a legacy position tensor
            with shape ``(num_envs, n_steps, dof)``.
        args: Parsed tutorial arguments controlling auto-play recording.
        video_prefix: Output video filename prefix.
        hold_steps: Number of final-pose simulation updates after the trajectory.
        trajectory_sim_steps: Physics steps per legacy position-tensor sample,
            defaulting to four. Timed trajectories always use their own arrival
            intervals. Native Newton contact settling is recorded explicitly.
        hold_sim_steps: Physics steps for each final-pose update.
        joint_ids: Optional joint IDs when controlling a robot subset.
        on_trajectory_step: Optional callback run after each trajectory update.
        look_at: Optional recorder camera pose for auto-play videos.
        record: Whether to start auto-play recording for this replay.
        record_fps: Requested video cadence, capped by the recorder memory budget.
        compiled: Already transformed Atomic compilation owned by the sample
            host. Standalone example calls may omit it.
    """
    from embodichain.lab.sim.motion.execution import (
        JointTrajectoryPlaybackCfg,
        play_joint_trajectory,
    )

    run = getattr(args, "run", None)
    replay_record = None
    if run is not None:
        if compiled is None:
            raise ValueError("Atomic sample replay requires its compiled plan")
        trajectory = compiled.trajectory
        replay_record = run.begin_replay(compiled, video_prefix)
        record = run.cfg.save_video
        args.auto_play_video_path = replay_record["video_path"]
        if run.cfg.hold_steps is not None:
            hold_steps = run.cfg.hold_steps
    physics_dt = float(sim.sim_config.physics_dt)
    timed = trajectory if isinstance(trajectory, TimedTrajectory) else None
    positions = timed.positions if timed is not None else trajectory
    if (
        not isinstance(positions, torch.Tensor)
        or positions.dim() != 3
        or positions.shape[1] == 0
    ):
        raise ValueError("trajectory positions must have shape (B, N, D) with N > 0")
    if trajectory_sim_steps is not None and trajectory_sim_steps <= 0:
        raise ValueError("trajectory_sim_steps must be positive")
    # Timed plans own their arrival intervals. The legacy fixed-step option
    # only applies to position tensors, never to a TimedTrajectory.
    if timed is None:
        dt = positions.new_full(
            positions.shape[:2], physics_dt * (trajectory_sim_steps or 4)
        )
        dt[:, 0] = 0
    else:
        dt = timed.dt
        if run is None:
            # Preserve arbitrary standalone source samples and their callback
            # indices while rounding each interval up to executable substeps.
            ratios = dt / physics_dt
            counts = torch.where(
                torch.isclose(ratios, ratios.round(), rtol=1e-6, atol=1e-8),
                ratios.round(),
                ratios.ceil(),
            )
            dt = counts * physics_dt
    holds = {
        index: math.ceil(NEWTON_NATIVE_CONTACT_SETTLE_DURATION / physics_dt)
        * physics_dt
        for index in _newton_native_contact_settle_steps(
            sim,
            robot,
            positions,
            joint_ids=(
                None if replay_record is None else replay_record["grasp_joint_indices"]
            ),
        )
    }
    if hold_steps:
        last = positions.shape[1] - 1
        holds[last] = holds.get(last, 0.0) + hold_steps * hold_sim_steps * physics_dt
    duration = float(dt.max(dim=0).values.sum()) + sum(holds.values())
    record_size = getattr(args, "record_size", DEFAULT_RECORD_SIZE)
    video_fps = (
        _recording_fps(duration, record_fps, record_size)
        if record and getattr(args, "auto_play", False)
        else AUTO_PLAY_RECORD_FPS
    )
    if replay_record is not None and record:
        replay_record["video_fps"] = video_fps
        run.write_replay(replay_record)
    recording_started = False

    def on_step(index: int, count: int) -> None:
        if on_trajectory_step is not None:
            on_trajectory_step(index, count)
        if getattr(args, "real_time", False):
            following = float(dt[:, index + 1].max()) if index + 1 < count else 0.0
            sim.sleep(following + holds.get(index, 0.0))

    try:
        if record:
            recording_started = start_auto_play_recording(
                sim,
                args,
                video_prefix=video_prefix,
                fps=video_fps,
                size=record_size,
                look_at=DEFAULT_AUTO_PLAY_LOOK_AT if look_at is None else look_at,
            )
        executed = play_joint_trajectory(
            sim,
            robot,
            positions=positions,
            dt=dt,
            joint_ids=(
                list(range(positions.shape[-1])) if joint_ids is None else joint_ids
            ),
            cfg=JointTrajectoryPlaybackCfg(
                control_dt=physics_dt, preserve_source_grid=True
            ),
            on_step=on_step,
            hold_durations=holds,
        )
        if replay_record is not None:
            run.finish_replay(replay_record, executed, holds)
    except BaseException as exc:
        if replay_record is not None:
            replay_record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            run.write_replay(replay_record)
        raise
    finally:
        stop_auto_play_recording(sim, recording_started)


def _newton_native_contact_settle_steps(
    sim: SimulationManager,
    robot: Robot,
    positions: torch.Tensor,
    *,
    joint_ids: Sequence[int] | None = None,
) -> frozenset[int]:
    """Return endpoints for contiguous native-MuJoCo hand-motion intervals.

    MuJoCo-Warp creates contacts internally, rather than retaining the
    external Newton pipeline's contact set. Each hand transition needs a brief
    integration hold before subsequent object motion. This also covers the
    receiving-hand close in the HandOver tutorial. Detect every contiguous
    hand-motion interval generically from tutorial control parts so arm-only
    trajectories retain their authored timing.
    """
    if getattr(sim, "is_newton_backend", False) is not True:
        return frozenset()
    hand_joint_ids = set() if joint_ids is None else set(joint_ids)
    if joint_ids is None:
        control_parts = getattr(robot, "control_parts", None)
        if not isinstance(control_parts, Mapping):
            return frozenset()

        for part_name in control_parts:
            if not any(
                marker in part_name.lower() for marker in ("eef", "hand", "gripper")
            ):
                continue
            joint_ids = robot.get_joint_ids(name=part_name)
            hand_joint_ids.update(
                joint_id
                for joint_id in joint_ids
                if isinstance(joint_id, int) and 0 <= joint_id < positions.shape[2]
            )
    if not hand_joint_ids:
        return frozenset()

    hand_positions = positions[:, :, sorted(hand_joint_ids)]
    changed_from_previous = ~torch.isclose(
        hand_positions[:, 1:, :],
        hand_positions[:, :-1, :],
        rtol=0.0,
        atol=1.0e-6,
    )
    changed_intervals = torch.nonzero(
        changed_from_previous.any(dim=2).any(dim=0),
        as_tuple=False,
    ).flatten()
    if changed_intervals.numel() == 0:
        return frozenset()

    # A changed interval i is the command transition from waypoint i to i + 1.
    # Hold at each contiguous interval's endpoint, where its hand has reached
    # the requested qpos. Separate hand phases arise in multi-arm handovers.
    settle_steps: set[int] = set()
    previous_interval: int | None = None
    for interval_value in changed_intervals.tolist():
        interval = int(interval_value)
        if previous_interval is not None and interval != previous_interval + 1:
            settle_step = previous_interval + 1
            if settle_step < positions.shape[1]:
                settle_steps.add(settle_step)
        previous_interval = interval
    if previous_interval is not None:
        settle_step = previous_interval + 1
        if settle_step < positions.shape[1]:
            settle_steps.add(settle_step)
    return frozenset(settle_steps)


_NONINTERACTIVE_DISPLAY_FLAGS = (
    "headless",
    "viser",
    "diagnose_plan",
    "headless_play",
)


def _uses_noninteractive_display(args: argparse.Namespace) -> bool:
    return any(getattr(args, flag, False) for flag in _NONINTERACTIVE_DISPLAY_FLAGS)


def should_open_tutorial_window(args: argparse.Namespace) -> bool:
    """Return whether an interactive viewer window should be opened."""
    return not _uses_noninteractive_display(args)


def should_wait_for_tutorial_input(args: argparse.Namespace) -> bool:
    """Return whether the tutorial should pause for terminal input."""
    return not (getattr(args, "auto_play", False) or _uses_noninteractive_display(args))


def _recording_fps(
    duration: float,
    requested: int = AUTO_PLAY_RECORD_FPS,
    size: tuple[int, int] = DEFAULT_RECORD_SIZE,
) -> int:
    """Fit the complete known-duration replay in the existing RGB frame budget."""
    if type(requested) is not int or requested < 1:
        raise ValueError("record_fps must be a positive integer")
    if not math.isfinite(duration) or duration < 0:
        raise ValueError("recording duration must be finite and nonnegative")
    width, height = size
    frame_capacity = (
        AUTO_PLAY_RECORD_MAX_MEMORY * 1024 * 1024 // (width * height * 3) - 2
    )
    fps = min(requested, int(frame_capacity / max(duration, 1.0)))
    if fps < 1:
        raise ValueError(
            "replay exceeds the recording memory budget even at one frame per second"
        )
    return fps


def start_auto_play_recording(
    sim: SimulationManager,
    args: argparse.Namespace,
    video_prefix: str,
    look_at: tuple[
        Sequence[float],
        Sequence[float],
        Sequence[float],
    ] = DEFAULT_AUTO_PLAY_LOOK_AT,
    *,
    fps: int = AUTO_PLAY_RECORD_FPS,
    size: tuple[int, int] = DEFAULT_RECORD_SIZE,
) -> bool:
    """Start recording for ``--auto_play`` tutorial runs.

    Args:
        sim: Simulation whose viewer camera supplies RGB frames.
        args: Sample viewer and output options.
        video_prefix: Default output filename prefix.
        look_at: Eye, target and up vectors for the recording camera.
        fps: Positive output cadence chosen to fit the complete replay.
        size: Recording camera width and height in pixels.

    Returns:
        Whether a recorder was started.
    """
    if not getattr(args, "auto_play", False):
        return False

    # Frame all requested variants rather than recording only reference row 0.
    if args.num_envs > 1:
        offsets = sim.arena_offsets.detach().cpu()
        center = (offsets.max(dim=0).values + offsets.min(dim=0).values) * 0.5
        eye, target, up = (
            torch.as_tensor(value, dtype=torch.float32) for value in look_at
        )
        extent = float(
            torch.linalg.vector_norm(
                offsets.max(dim=0).values - offsets.min(dim=0).values
            )
        )
        distance = float(torch.linalg.vector_norm(eye - target))
        scale = 1.0 + extent / max(0.9 * distance, 1e-6)
        look_at = (
            (target + center + (eye - target) * scale).tolist(),
            (target + center).tolist(),
            up.tolist(),
        )
    original_width = sim.sim_config.width
    original_height = sim.sim_config.height
    try:
        sim.sim_config.width, sim.sim_config.height = size
        if not sim.start_window_record(
            save_path=getattr(args, "auto_play_video_path", None),
            fps=fps,
            max_memory=AUTO_PLAY_RECORD_MAX_MEMORY,
            video_prefix=video_prefix,
            look_at=look_at,
            use_sim_time=True,
        ):
            raise RuntimeError("Failed to start auto_play recording.")
    finally:
        sim.sim_config.width = original_width
        sim.sim_config.height = original_height
    return True


def stop_auto_play_recording(
    sim: SimulationManager,
    recording_started: bool,
) -> None:
    """Stop recording and wait until the mp4 has been written."""
    if not recording_started:
        return

    if sim.is_window_recording():
        sim.stop_window_record()
    sim.wait_window_record_saves()


def draw_axis_marker(
    sim: SimulationManager,
    name: str,
    xpos: torch.Tensor,
    axis_len: float = DEFAULT_AXIS_LEN,
    axis_size: float = DEFAULT_AXIS_SIZE,
    arena_index: int = -1,
) -> None:
    """Draw a named coordinate-frame marker for a semantic tutorial target."""
    arena_offsets = sim.arena_offsets
    num_envs = arena_offsets.shape[0]

    # Normalize a single (4, 4) pose to (1, 4, 4) so it is not mistaken for a
    # per-environment batch when num_envs happens to equal 4.
    if xpos.dim() == 2:
        xpos = xpos.unsqueeze(0)

    if num_envs == xpos.shape[0]:
        # add arena offsets to xpos
        draw_xpos = xpos.clone()
        draw_xpos[:, :3, 3] += arena_offsets
    else:
        draw_xpos = xpos
    sim.draw_marker(
        cfg=MarkerCfg(
            name=name,
            marker_type="axis",
            axis_xpos=draw_xpos,
            axis_size=axis_size,
            axis_len=axis_len,
            arena_index=arena_index,
        )
    )
