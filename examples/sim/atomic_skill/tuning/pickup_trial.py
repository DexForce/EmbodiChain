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

"""Replay one immutable PickUp command stream with measured cube retention."""

from __future__ import annotations

import argparse
from functools import partial
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from _grasp_evidence import _validated_grasp
from run_trials import _solver_path, _write
from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import RenderCfg, RobotCfg
from embodichain.lab.sim.objects import Robot, RigidObject
from embodichain.lab.sim.motion.execution import (
    JointTrajectoryPlaybackCfg,
    play_joint_trajectory,
)
from embodichain.lab.visualization import VisualizationCfg
from embodichain.utils import set_seed
from examples.sim.atomic_skill import pickup, support

_DRIVES = ("stiffness", "damping", "max_effort", "armature")
_OPTIONS = ("iterations", "ls_iterations", "impratio")


def _apply_physics(physics, so101: bool, overrides: dict) -> None:
    if physics.solver_cfg["solver_type"] != "dexuni":
        raise ValueError("The example must select DexUni")
    physics.num_substeps = overrides.get(
        "num_substeps", 16 if so101 else physics.num_substeps
    )
    for key in _OPTIONS:
        if f"mujoco_options.{key}" in overrides:
            physics.solver_cfg["mujoco_options"][key] = overrides[
                f"mujoco_options.{key}"
            ]


def _simulation(so101: bool, overrides: dict) -> SimulationManager:
    physics = support._tutorial_physics_cfg("newton")
    _apply_physics(physics, so101, overrides)
    return SimulationManager(
        SimulationManagerCfg(
            headless=True,
            num_envs=1,
            physics_cfg=physics,
            physics_dt=0.01,
            render_cfg=RenderCfg(renderer="no-render"),
            visualization=VisualizationCfg(backend="none"),
            arena_space=2.5,
        )
    )


def _apply_drives(cfg: RobotCfg, fixture: str, overrides: dict) -> None:
    for part in ("arm", "eef"):
        for key in _DRIVES:
            if f"{part}.{key}" not in overrides:
                continue
            drives = cfg.joint_drive_props
            values = dict(getattr(drives, key) or {})
            selector = part
            if part == "eef" and fixture != "so101":
                selector = cfg.control_parts[part][0]
            values[selector] = overrides[f"{part}.{key}"]
            setattr(drives, key, values)


def _scene(
    sim: SimulationManager, fixture: str, overrides: dict, *, inspect_only=False
):
    if not sim.is_newton_backend or sim.physics.solver_type != "dexuni":
        raise ValueError("Requires composed DexUni")
    so101 = fixture == "so101"
    arm = "ur10" if fixture == "ur10" else "ur5"
    spawn = sim.add_robot

    def add_robot(*, cfg: RobotCfg) -> Robot:
        _apply_drives(cfg, fixture, overrides)
        return spawn(cfg=cfg)

    with patch.object(sim, "add_robot", add_robot):
        if so101:
            robot, opened, _, _ = pickup._so101_fixture(sim)
        else:
            robot = pickup.add_tutorial_robot(sim, arm, tcp_point="grasp")
    cube = pickup.create_pick_object(sim, so101=so101)
    if inspect_only:
        sim.prepare()
        return robot, cube
    if not so101:
        opened, _ = pickup.get_hand_open_close_qpos(
            robot,
            close_qpos=(
                pickup.DEXUNI_CUBE_CLOSE_QPOS
                if arm == "ur5"
                else pickup.DEFAULT_GRIPPER_CLOSE_QPOS
            ),
        )
    pickup.initialize_pre_pick_robot_pose(robot, cube, opened)
    return robot, cube


def _parameters(
    sim: SimulationManager, robot: Robot, cube: RigidObject, directory: Path
) -> dict:
    scene = sim.spawn_result
    diagnostics = scene.get_solver_diagnostics(include_options=True)
    path, _ = _solver_path(diagnostics)
    params = {"num_substeps": diagnostics["num_substeps"]}
    if path == "pure_mujoco":
        params.update(
            {f"mujoco_options.{k}": diagnostics["mujoco_options"][k] for k in _OPTIONS}
        )
    drives = dict(
        zip(
            (
                "stiffness",
                "damping",
                "max_effort",
                "max_velocity",
                "friction",
                "armature",
            ),
            robot.get_joint_drive(),
            strict=True,
        )
    )
    arm = robot.get_joint_ids("arm")
    hand = robot.get_joint_ids("eef")
    for name, ids in (("arm", arm), ("eef", hand)):
        for key in _DRIVES:
            values = drives[key][0, ids].unique()
            if values.numel() == 1:
                params[f"{name}.{key}"] = values.item()
    links = robot.get_newton_link_properties()
    _write(
        directory / "physical.json",
        {
            "joints": list(robot.joint_names),
            "target_modes": robot.get_joint_target_mode(),
            "drives": {k: v[0].tolist() for k, v in drives.items()},
            "links": {
                name: {
                    "mass": body.mass,
                    "inertia": np.asarray(body.inertia).tolist(),
                    "com_position": np.asarray(body.com_position).tolist(),
                }
                for name, body in zip(robot.link_names, links, strict=True)
            },
            "cube_size_m": list(cube.cfg.shape.size),
            "cube_mass_kg": cube.get_mass().item(),
            "cube_inertia_diagonal": cube.get_inertia()[0].tolist(),
            "cube_dynamic_friction": cube.get_friction().item(),
            "initial_cube_pose": cube.get_local_pose()[0].tolist(),
            "initial_qpos": robot.get_qpos()[0].tolist(),
        },
    )
    return params


def _capture(
    sim: SimulationManager,
    robot: Robot,
    cube: RigidObject,
    directory: Path,
    payload: dict,
) -> dict:
    params = _parameters(sim, robot, cube, directory)
    scene = sim.spawn_result
    dt = float(sim.sim_config.physics_dt)
    cube_path = f"arena_0/{cube.cfg.uid}"
    robot_path = f"arena_0/{robot.cfg.uid}"
    query = scene.create_contact_query(
        [cube_path, robot_path], match="all", device=sim.device, capacity=256
    )
    cube_id = next(a.actor_id for a in query.actors if a.path == cube_path)
    wrist = robot.get_link_names("arm")[-1]
    initial_z = float(cube.get_local_pose()[0, 2])
    frames = []

    slots = torch.arange(256, device=sim.device)

    def observe(dt: float) -> None:
        # Query buffers are reused. Reduce valid rows on the simulation stream
        # and retain only the new scalar summaries until playback finishes.
        report = query.fetch_solver_report_async()
        pair = (slots < report.count_device) & (report.actor_ids == cube_id).any(dim=1)
        depth = torch.where(pair, -report.distance, 0.0).amax().clamp_min(0)
        impulse = torch.where(pair, report.impulse, 0.0).sum()
        valid = pair.any() & (~pair | report.impulse_valid).all()
        contacts = torch.stack(
            (pair.sum(), depth, impulse, valid, report.dropped_count_device[0])
        )
        frames.append(
            (
                cube.get_local_pose(to_matrix=True)[0].clone(),
                robot.get_link_pose(wrist, to_matrix=True)[0].clone(),
                robot.get_qpos()[0].clone(),
                robot.get_qpos(target=True)[0].clone(),
                robot.get_qvel()[0].clone(),
                contacts,
            )
        )

    holds = {int(i): value for i, value in payload["hold_durations"].items()}
    positions = payload["planned_positions"].to(sim.device)
    if len(holds) < 2 or max(holds) != positions.shape[1] - 1:
        raise ValueError("Expected the example's grasp and terminal holds")
    start = perf_counter()
    with patch.object(sim, "update", partial(sim.update, after_substep=observe)):
        played = play_joint_trajectory(
            sim,
            robot,
            positions=positions,
            dt=payload["planned_dt"].to(sim.device),
            joint_ids=list(range(robot.dof)),
            cfg=JointTrajectoryPlaybackCfg(control_dt=dt, preserve_source_grid=True),
            hold_durations=holds,
        )
    torch.cuda.synchronize(sim.device)
    elapsed = perf_counter() - start
    for key in ("positions", "velocities", "dt"):
        torch.testing.assert_close(
            getattr(played, key).cpu(), payload[key], atol=0, rtol=0
        )
    times = played.dt[0].double().cumsum(0)
    if round(float(times[-1]) / dt) != len(frames):
        raise RuntimeError("Incomplete replay")
    close = round(float(times[sorted(holds)[-2] + 1]) / dt) - 1
    columns = (torch.stack(column).cpu().double().numpy() for column in zip(*frames))
    metrics = _measure(
        directory,
        dt,
        close,
        initial_z,
        robot,
        np.asarray(cube.cfg.shape.size),
        *columns,
    )
    metrics.update(replay_s=elapsed, ms_per_step=1000 * elapsed / len(frames))
    return {
        "parameters": params,
        "solver_diagnostics": scene.get_solver_diagnostics(include_options=True),
        "metrics": metrics,
        "resample": True,
        "report": {
            "description": (
                "Loss is peak wrist-relative displacement after closure. Success "
                "requires final lift above 100 mm and robot contact. Ground overlap "
                "greater than a quarter of the cube edge disqualifies a run even "
                "when lift succeeds."
            ),
            "columns": {
                "Slip (mm)": f"{1000 * metrics['loss']:.3f}",
                "Final lift (mm)": f"{1000 * metrics['final_lift_m']:.2f}",
                "Rotation (rad)": f"{metrics['max_rotation_rad']:.4f}",
                "Ground overlap (mm)": f"{1000 * metrics['peak_ground_overlap_m']:.2f}",
                "Replay (s)": f"{metrics['replay_s']:.2f}",
            },
        },
    }


def _ground_overlap(obj: np.ndarray, size: np.ndarray) -> np.ndarray:
    """Depth of the lowest oriented box corner below the example's z=0 plane."""
    height = np.abs(obj[:, 2, :3]) @ (0.5 * size)
    return np.maximum(height - obj[:, 2, 3], 0.0)


def _measure(
    directory: Path,
    dt: float,
    close: int,
    initial_z: float,
    robot: Robot,
    size: np.ndarray,
    obj: np.ndarray,
    tool: np.ndarray,
    q: np.ndarray,
    target: np.ndarray,
    qvel: np.ndarray,
    reports: np.ndarray,
) -> dict:
    arm = robot.get_joint_ids("arm")
    hand = robot.get_joint_ids("eef")
    if not all(np.isfinite(x).all() for x in (obj, tool, q, target, qvel)):
        raise ValueError("Nonfinite replay state")
    relative = np.linalg.inv(tool) @ obj
    slip = np.linalg.norm(relative[:, :3, 3] - relative[close, :3, 3], axis=1)
    rotation = relative[:, :3, :3] @ relative[close, :3, :3].T
    angle = np.arccos(np.clip((np.trace(rotation, axis1=1, axis2=2) - 1) / 2, -1, 1))
    lift = obj[:, 2, 3] - initial_z
    overlap = _ground_overlap(obj, size)
    contacts, penetration, impulse, valid, dropped = reports.T
    if (
        dropped.any()
        or not np.isfinite(penetration).all()
        or not np.isfinite(impulse[valid > 0]).all()
    ):
        raise RuntimeError("Truncated or invalid contact observations")
    impulse[valid == 0] = np.nan
    penetration[contacts == 0] = np.nan
    np.savez_compressed(
        directory / "trace.npz",
        dt=dt,
        close=close,
        qpos=q,
        target=target,
        qvel=qvel,
        cube=obj,
        tool=tool,
        lift_m=lift,
        ground_overlap_m=overlap,
        slip_m=slip,
        rotation_rad=angle,
        contacts=contacts,
        penetration_m=penetration,
        impulse_ns=impulse,
    )
    err = target - q
    # Use the same strict height check as the SO101 scene. Also require
    # physical retention to prevent an airborne object from ranking.
    retained = bool(lift[-1] > 0.1)
    severe_overlap = bool(overlap.max() > 0.25 * size.min())
    return {
        "success": bool(retained and contacts[-1] > 0 and not severe_overlap),
        "failure": "Severe ground overlap" if severe_overlap else None,
        "loss": float(slip[close:].max()),
        "height_pass": retained,
        "peak_ground_overlap_m": float(overlap.max()),
        "severe_overlap": severe_overlap,
        "max_slip_m": float(slip[close:].max()),
        "peak_lift_m": float(lift.max()),
        "final_lift_m": float(lift[-1]),
        "max_rotation_rad": float(angle[close:].max()),
        "contact_fraction": float(np.mean(contacts[close:] > 0)),
        "final_contacts": int(contacts[-1]),
        "max_penetration_m": (
            float(np.nanmax(penetration)) if contacts.any() else None
        ),
        "peak_impulse_ns": (
            float(np.nanmax(impulse)) if np.isfinite(impulse).any() else None
        ),
        "arm_rmse_rad": float(np.sqrt(np.mean(err[:, arm] ** 2))),
        "eef_peak_error": float(np.abs(err[:, hand]).max()),
        "mimic_peak_error_m": (
            float(np.abs(q[:, -2] - q[:, -1]).max()) if robot.dof == 8 else None
        ),
        "sim_steps": len(obj),
        "peak_speed_m_s": float(
            np.linalg.norm(np.diff(obj[:, :3, 3], axis=0), axis=1).max() / dt
        ),
        "arm_peak_speed_rad_s": float(np.abs(qvel[:, arm]).max()),
    }


def _recording(root: Path, row: int) -> tuple[dict, Path, dict]:
    """Check both copies of the executed batch before selecting a replay row."""
    manifest = json.loads((root / "expansion_manifest.json").read_text())
    cfg = manifest["config"]
    if (cfg["skill"], cfg["physics"]) != ("pickup", "newton") or (
        cfg["robot"],
        cfg["gripper"],
    ) not in {("ur5", "default"), ("ur5", "so101"), ("ur10", "default")}:
        raise ValueError("Supply a supported PickUp --physics newton recording")
    if not 0 <= row < cfg["variants"] or (
        cfg["variants"] > 1 and cfg["expansion"] != "affordance"
    ):
        raise ValueError("Select an existing nominal or affordance-only row")
    (record,) = manifest["replays"]
    (stage,) = record["stages"]
    if (
        record["status"] != "executed"
        or stage["skill_id"] != "pick_up"
        or not record.get("trajectory_path")
    ):
        raise ValueError("Expected a saved, executed PickUp trajectory")
    source = root / Path(record["trajectory_path"]).name
    payload = torch.load(source, map_location="cpu", weights_only=True)
    # The host writes the same stage tuple to the PT and as a JSON array.
    # Different runs commonly have the same trajectory filename.
    if (
        list(payload.get("stages", ())) != record["stages"]
        or payload["hold_durations"] != record["hold_durations"]
    ):
        raise ValueError(f"PickUp manifest and trajectory metadata disagree: {source}")
    rows = stage["rows"]
    timelines = ("planned_positions", "planned_dt", "positions", "velocities", "dt")
    if (
        len(rows) != cfg["variants"]
        or any(item["row_index"] != i for i, item in enumerate(rows))
        or payload["env_ids"].tolist() != [item["env_id"] for item in rows]
        or any(len(payload[key]) != len(rows) for key in timelines)
    ):
        raise ValueError(f"PickUp trajectory rows do not match the manifest: {source}")
    return manifest, source, payload


def _grasps(record: dict) -> list[dict]:
    """Recover every grasp the host executed, including unscored rows."""
    (stage,) = record["stages"]
    return [
        _validated_grasp(row["affordance_samples"]["grasp"]) for row in stage["rows"]
    ]


def _pickup_history(results: list[dict]) -> list[dict]:
    """Count each executed row once when several cases use the same batch."""
    used = []
    for result in results:
        for grasp in result.get("recording_grasps") or [result["affordance"]]:
            if grasp not in used:
                used.append(grasp)
    return used


def _resample(directory: Path, request: dict) -> None:
    """Record fresh grasps after selection using the search recording's policy."""
    from prepare_pickup import _prepare, _select_fresh

    history = {
        path: json.loads((Path(path) / "result.json").read_text())
        for path in request["history"]
    }
    used = _pickup_history(list(history.values()))
    source = Path(history[request["reference"]]["source"]).parent
    origin = json.loads((source / "expansion_manifest.json").read_text())["config"]
    options = []
    for name in ("planner", "tcp_symmetry", "closing_mode", "preload_ratio"):
        options.extend(["--" + name.replace("_", "-"), str(origin[name])])
    output = directory.resolve() / "recording"
    _prepare(
        output,
        robot=origin["robot"],
        gripper=origin["gripper"],
        seed=(origin["seed"] + 1) % 2**32,
        variants=len(used) + 2,
        match_validator=(source / "validator.json").is_file(),
        top_only=(source / "top_only.json").is_file(),
        overrides=request["overrides"],
        options=tuple(options),
    )
    fresh = _select_fresh(output, used)
    _write(
        directory / "holdouts.json",
        [
            {"case": f"{output}#{row}", "expected": {"affordance": grasp}}
            for row, grasp in fresh.items()
        ],
    )


def _trial(directory: Path) -> None:
    request = json.loads((directory / "request.json").read_text())
    if request.get("resample"):
        _resample(directory, request)
        return
    case, _, index = request["case"].partition("#")
    row = int(index or 0)
    root = Path(case).resolve()
    if request.get("preflight"):
        from collision_check import _inspect_scene

        if case in ("pickup:so101", "pickup:default", "pickup:ur10"):
            fixture = case.partition(":")[2]
        else:
            manifest, _, _ = _recording(root, row)
            cfg = manifest["config"]
            fixture = "ur10" if cfg["robot"] == "ur10" else cfg["gripper"]
            set_seed(cfg["seed"])
        with _simulation(fixture == "so101", {}) as sim:
            _scene(sim, fixture, {}, inspect_only=True)
            _inspect_scene(sim, directory, [str(Path(pickup.__file__).resolve())])
        return
    manifest, source, payload = _recording(root, row)
    cfg = manifest["config"]
    (record,) = manifest["replays"]
    grasps = _grasps(record)
    grasp = grasps[row]
    # Source intervals share one clock, even if an individual row was padded.
    payload["planned_dt"] = payload["planned_dt"].amax(dim=0, keepdim=True)
    for key in ("planned_positions", "positions", "velocities", "dt"):
        payload[key] = payload[key][row : row + 1]
    changes = request["overrides"]
    for key, v in changes.items():
        if v <= 0 or (
            key.endswith(("iterations", "num_substeps")) and type(v) is not int
        ):
            raise ValueError(f"Invalid override {key}={v}")
    set_seed(cfg["seed"])
    fixture = "ur10" if cfg["robot"] == "ur10" else cfg["gripper"]
    with _simulation(fixture == "so101", changes) as sim:
        robot, cube = _scene(sim, fixture, changes)
        result = _capture(sim, robot, cube, directory, payload)
    digest = hashlib.sha256()
    for key in ("positions", "velocities", "dt"):
        digest.update(payload[key].contiguous().numpy().tobytes())
    result.update(
        row=row,
        grasp=grasp["label"],
        grasp_pose=record["stages"][0]["rows"][row]["affordance_samples"]["grasp"][
            "selected_poses"
        ],
        affordance=grasp,
        recording_grasps=grasps,
        robot=cfg["robot"],
        gripper=cfg["gripper"],
        fingerprint=digest.hexdigest(),
        dexsim=version("dexsim-engine"),
        source=str(source),
    )
    _write(directory / "result.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    _trial(directory)
