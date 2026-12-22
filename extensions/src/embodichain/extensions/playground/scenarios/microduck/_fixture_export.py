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

"""Export an initialized community scene without starting a DexSim World."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from ._catalog import JOINTS, REPLAYS

DELAYED_SENSORS = ("base_ang_vel", "projected_gravity", "joint_vel")


def _prepare(task: str, source: Path, output: Path, seconds: float, seed: int) -> None:
    """Export an initialized release scene in its pinned mjlab environment."""
    import torch

    from ._community import ReleaseReset

    sys.path.insert(0, str(source / "src"))
    sys.path.insert(0, str(source.parent / "bam-repo"))
    scene = ReleaseReset(REPLAYS[task], source, seconds, seed=seed)
    try:
        from mjlab.utils.spec import export_spec

        frame = scene.reset()
        env = scene.env
        model = env.sim.mj_model
        data = env.sim.data
        spec = env.scene.spec.copy()
        spec.option.timestep = scene.physics_dt
        for name in (
            "integrator",
            "solver",
            "iterations",
            "ls_iterations",
            "cone",
            "jacobian",
            "impratio",
            "tolerance",
        ):
            setattr(spec.option, name, getattr(model.opt, name))
        # Stage pieces are positioned by the source reset. Preserve those
        # transforms as fixed geometry in the replay World.
        if model.nmocap:
            positions = data.mocap_pos[0].cpu().numpy()
            rotations = data.mocap_quat[0].cpu().numpy()
            for i, mocap in enumerate(model.body_mocapid):
                if mocap < 0:
                    continue
                if model.body_parentid[i] != 0:
                    raise ValueError(
                        f"Expected a world-mounted mocap body: {model.body(i).name}"
                    )
                body = spec.body(model.body(i).name)
                body.pos = positions[mocap]
                body.quat = rotations[mocap]
                body.mocap = False
        for i, joint in enumerate(spec.joints):
            if not joint.name:
                joint.name = f"fixture_joint_{i}"
        # Task-manager contact and other privileged sensors are used by the
        # training scene only. The native actor builds its own 61-value input.
        for sensor in list(spec.sensors):
            spec.delete(sensor)

        term = env.action_manager.get_term("joint_pos")
        if tuple(term.target_names) != JOINTS:
            raise ValueError(
                f"Unexpected community joint ordering: {term.target_names}"
            )

        def vector(value: torch.Tensor | float) -> list[float]:
            if isinstance(value, torch.Tensor):
                return value.reshape(-1).cpu().tolist()
            return [float(value)] * len(JOINTS)

        (actuator,) = scene.robot.actuators
        calibration = {
            "kp": actuator.cfg.kp_fw,
            "vin": float(actuator.vin_tensor.reshape(-1)[0]),
            "voltage_drop": (
                float(actuator.vin_drop_gain.reshape(-1)[0])
                if actuator.vin_drop_gain is not None
                else 0.0
            ),
            "min_voltage": actuator.cfg.vin_min or 0.0,
            "kp_scale": actuator.kp_scale.cpu().reshape(-1).tolist(),
            "velocity_scale": actuator.kd_scale.cpu().reshape(-1).tolist(),
            "friction_scale": actuator.friction_scale.cpu().reshape(-1).tolist(),
            "delay_min": actuator.cfg.delay_min_lag,
            "delay_max": actuator.cfg.delay_max_lag,
        }
        delay_buffers = env.observation_manager._group_obs_term_delay_buffer["actor"]
        observation_lag = [
            int(delay_buffers[name].current_lags[0]) if name in delay_buffers else 0
            for name in DELAYED_SENSORS
        ]

        initial_q = data.qpos[0].cpu().numpy()
        initial_v = data.qvel[0].cpu().numpy()
        # Preserve the reset's domain samples when the compiled model exposes
        # matching arrays. Contact geometry and inertials stay attached to links.
        model_options = {}
        for field in (
            "geom_friction",
            "body_mass",
            "body_inertia",
            "body_ipos",
            "dof_armature",
            "dof_damping",
            "dof_frictionloss",
        ):
            value = getattr(env.sim.model, field)[0].cpu().numpy()
            if value.shape == getattr(model, field).shape:
                model_options[field] = value
        export_spec(spec, output)
        source_root = (
            source / "experiments/desk-climb/source"
            if task.startswith("desk-")
            else source
        )
        _copy_model_assets(output, source_root / "src/mjlab_microduck/robot")
        np.savez(
            output / "initial.npz",
            qpos=initial_q,
            qvel=initial_v,
            command=np.asarray(frame[48:], dtype=np.float32),
            **model_options,
        )
        (output / "profile.json").write_text(
            json.dumps(
                {
                    "physics_dt": scene.physics_dt,
                    "decimation": scene.decimation,
                    "joint_position_offset": vector(term.offset),
                    "action_scale": vector(term.scale),
                    "action_clip": scene.clip,
                    "seed": seed,
                    "actuator": calibration,
                    "observation_lag": observation_lag,
                    "azimuth": float(env.cfg.viewer.azimuth),
                    "distance": float(env.cfg.viewer.distance),
                },
                indent=2,
            )
            + "\n"
        )
    finally:
        scene.close()


def _copy_model_assets(fixture: Path, source_assets: Path) -> None:
    # mjlab copies embedded asset buffers. Some released specs reference
    # meshes by filename on disk instead.
    files: dict[str, list[Path]] = {}
    for candidate in source_assets.rglob("*"):
        if candidate.is_file():
            files.setdefault(candidate.name, []).append(candidate)
    root = ET.parse(fixture / "scene.xml").getroot()
    for node in root.iter():
        reference = node.get("file")
        if reference is None:
            continue
        path = Path(reference)
        if path.is_absolute():
            original = path.resolve()
            if not original.is_relative_to(source_assets.resolve()):
                raise ValueError(
                    f"Exported asset is outside the model source: {reference}"
                )
            path = Path(original.name)
            node.set("file", path.as_posix())
            files[path.name] = [original]
        elif ".." in path.parts:
            raise ValueError(f"Unexpected exported asset path: {reference}")
        destination = fixture / "assets" / path
        if destination.is_file():
            continue
        choices = files.get(path.name, [])
        if not choices:
            raise ValueError(f"Missing source file for {reference}")
        contents = choices[0].read_bytes()
        if any(choice.read_bytes() != contents for choice in choices[1:]):
            raise ValueError(f"Ambiguous source file for {reference}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(choices[0], destination)
    (fixture / "scene.xml").write_text(ET.tostring(root, encoding="unicode"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task")
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("duration", type=float)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    _prepare(args.task, args.source, args.output, args.duration, args.seed)
