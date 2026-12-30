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

"""Run one coupled DexUni UR10 + Revo1 transport without changing the commands."""

from __future__ import annotations

import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import sys

import numpy as np
from dexsim.engine.newton_physics.backend_registry import get_newton_backend

from examples.sim.atomic_skill.revo1_qpos import (
    _configs,
    _DEFAULT,
    _load_overrides,
    _play,
    _scene,
    _SOLVER,
    _DRIVES,
)
from run_trials import _solver_path, _write


def _trial(directory: Path) -> None:
    request = json.loads((directory / "request.json").read_text())
    path = Path(request["case"])
    with np.load(path) as archive:
        data = dict(archive)
    physics, cfg = _configs(data, _load_overrides(path) | request["overrides"])
    with _scene(data, physics, cfg) as (sim, robot, obj):
        if request.get("preflight"):
            from collision_check import _inspect_scene

            _inspect_scene(sim, directory, [str(path.resolve())])
            return
        metrics, trace = _play(data, cfg, sim, robot, obj)
        _record(directory, path, data, cfg, sim, robot, metrics, trace)


def _recording_identity(path: Path, data: dict, carry: int) -> dict[str, object]:
    """Identify the physical replay independently of NPZ storage and labels."""
    # Newton projects the four passive PIPs from the named active joints.
    ids = data["driven_joint_ids"]
    order = np.argsort(data["joint_names"][ids])
    active = ids[order]
    names = data["joint_names"][active].tolist()
    initial = data["q0"][active].astype("<f4")
    targets = data["targets"][:, order].astype("<f4")
    # A held command and repeated copies of it have the same final tick.
    ticks = np.cumsum(data["steps"], dtype="<i8")
    ends = np.r_[np.any(targets[1:] != targets[:-1], axis=1), True]
    digest = hashlib.sha256(json.dumps(names).encode())

    # Preserve winding while ignoring the vertex and face numbering.
    vertices, remap = np.unique(
        data["vertices"].astype("<f4"), axis=0, return_inverse=True
    )
    faces = remap.ravel()[data["triangles"]]
    corners = (faces.argmin(axis=1)[:, None] + np.arange(3)) % 3
    faces = np.take_along_axis(faces, corners, axis=1)
    faces = faces[np.lexsort(faces.T[::-1])].astype("<i4")
    for array in (initial, targets[ends], ticks[ends], vertices, faces):
        if array.dtype.kind == "f":
            array[array == 0] = 0  # Canonicalize negative zero.
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    fingerprint = digest.hexdigest()
    label = data.get("candidate_id", 155 if path.resolve() == _DEFAULT else fingerprint)
    # Moving the scoring boundary changes the measurement, not the commands.
    return {
        "fingerprint": fingerprint,
        "grasp": str(label),
        "frozen_inputs": {"carry_tick": int(ticks[carry - 1])},
    }


def _record(directory, path, data, cfg, sim, robot, metrics, trace):
    diag = sim.spawn_result.get_solver_diagnostics(include_options=True)
    if _solver_path(diag) != ("coupled", True) or diag["step_index"] != 40 + int(
        data["steps"].sum()
    ):
        raise ValueError("Expected a complete two-way DexUni replay")
    params = {
        "num_substeps": diag["num_substeps"],
        "vbd_options.iterations": diag["vbd"]["iterations"],
    }
    for key in _SOLVER["coupling_options"]:
        params[f"coupling_options.{key}"] = diag["coupling_options"][key]
    # These settings are absent from the generic diagnostics on DexSim 0.7.
    vbd = getattr(get_newton_backend(sim.get_world()).solver, "vbd_solver", None)
    for key in _SOLVER["vbd_options"]:
        if f"vbd_options.{key}" in params:
            continue
        attr = "rigid_contact_alpha" if key == "rigid_avbd_contact_alpha" else key
        if getattr(vbd, attr, None) is not None:
            params[f"vbd_options.{key}"] = float(getattr(vbd, attr))
    kp, kd, effort, _, _, armature = robot.get_joint_drive()
    hand = robot.get_joint_ids("eef")
    pip = [i for i, name in enumerate(robot.joint_names) if name.endswith("_PIP")]
    if len(pip) != 4 or kp[0, pip].any() or kd[0, pip].any():
        raise ValueError("Expected four passive PIP joints")
    params["pip.armature"] = armature[0, pip].unique().item()
    for key, drive in zip(_DRIVES, (kp, kd, armature), strict=True):
        params[f"eef.{key}"] = drive[0, hand].unique().item()
    # Keep the fixed finger effort limit out of the override allowlist.
    if not np.isclose(effort[0, hand].unique().item(), 0.4):
        raise ValueError("Finger effort limit changed")
    carry = int(data.get("carry", 288))
    # A low final height can also mean that a lifted cylinder slipped back.
    metrics["peak_lift_m"] = float(trace["lift_m"][:carry].max())
    metrics["peak_lift_index"] = int(trace["lift_m"][:carry].argmax())
    _write(
        directory / "links.json",
        {
            name: {
                "mass_kg": float(body.mass),
                "com_m": np.asarray(body.com_position).tolist(),
                "inertia_kg_m2": np.asarray(body.inertia).tolist(),
            }
            for name, body in zip(
                robot.link_names, robot.get_newton_link_properties(), strict=True
            )
        },
    )
    names = data["joint_names"][data["driven_joint_ids"]].tolist()
    fingers = [names.index(name) for name in cfg.control_parts["eef"]]
    if not (
        trace["targets"][carry - 1 :, fingers] == trace["targets"][-1, fingers]
    ).all():
        raise ValueError("Hand commands must stay fixed through transport")
    np.savez_compressed(
        directory / "trace.npz", **trace, joint_names=robot.joint_names, carry=carry
    )
    _write(
        directory / "result.json",
        dict(
            parameters=params,
            solver_diagnostics=diag,
            metrics=metrics,
            report={
                "description": (
                    "The supplied qpos recording fixes the grasp. Success requires "
                    "lift above 50 mm, a robot–object signed distance at or below "
                    "zero at the lift boundary and every carry sample, and peak "
                    "palm-relative drift below 50 mm until release. Loss is peak "
                    "drift in metres."
                ),
                "columns": {
                    "Lift (mm)": f"{1000 * metrics['lift_m']:.2f}",
                    "Drift at 0.60 s (mm)": f"{1000 * metrics['drift_060_m']:.2f}",
                    "Peak drift (mm)": f"{1000 * metrics['loss']:.2f}",
                    "Rotation (deg)": f"{math.degrees(metrics['peak_rotation_rad']):.1f}",
                    "Contact frames": f"{metrics['contact_frames']}/{metrics['carry_frames']}",
                },
            },
            dexsim=version("dexsim-engine"),
            **_recording_identity(path, data, carry),
            source=str(path.resolve()),
        ),
    )


if __name__ == "__main__":
    _trial(Path(sys.argv[1]))
