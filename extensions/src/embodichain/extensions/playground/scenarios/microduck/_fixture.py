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

"""Replay a prepared community scene in the native DexUni World."""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import numpy as np
from dexsim.kit.motion_policy.types import (
    EnvironmentStep,
    EvaluationFrame,
    PolicyContext,
    RobotDescription,
)

if TYPE_CHECKING:
    from ...presentations.motion_lab._motion_lab import LiveMotionLab

from ._catalog import JOINTS, Replay
from ._replay import CONTROL_HZ, FPS, HEIGHT, WIDTH, Recorder


def _world_planes(spec, model, data) -> str:
    """Express fixed terrain planes in world coordinates for Newton import."""
    import mujoco

    root = ET.fromstring(spec.to_xml())
    world = root.find("worldbody")
    mujoco.mj_forward(model, data)
    for body in world.iter("body"):
        for geom in body.findall("geom[@type='plane']"):
            index = model.geom(geom.attrib["name"]).id
            quat = np.empty(4)
            mujoco.mju_mat2Quat(quat, data.geom_xmat[index])
            for rotation in ("axisangle", "euler", "xyaxes", "zaxis"):
                geom.attrib.pop(rotation, None)
            geom.set("pos", " ".join(map(str, data.geom_xpos[index])))
            geom.set("quat", " ".join(map(str, quat)))
            body.remove(geom)
            world.append(geom)
    return ET.tostring(root, encoding="unicode")


class NativeFixtureReplay:
    """Run an ONNX actor and its props on EmbodiChain's native World."""

    physics_backend = "embodichain-dexuni"

    @property
    def viewer_is_open(self) -> bool:
        return self.display is not None and self.display.is_running()

    def __init__(
        self,
        task: str,
        replay: Replay,
        fixture: Path,
        video: Path | None,
        *,
        seed: int,
        display: LiveMotionLab | None = None,
    ) -> None:
        import mujoco
        from bam.model import load_model

        from ._native_scene import NativeScene

        self.display = display
        self.replay = replay
        profile = json.loads((fixture / "profile.json").read_text())
        self.seed = seed
        scene_path = fixture / "scene.xml"
        self.mj = mujoco
        spec = mujoco.MjSpec.from_file(str(scene_path))
        spec.meshdir = str(scene_path.parent / spec.meshdir)
        spec.texturedir = str(scene_path.parent / "assets")
        self.model = spec.compile()
        with np.load(fixture / "initial.npz", allow_pickle=False) as initial:
            for field in (
                "geom_friction",
                "body_mass",
                "body_inertia",
                "body_ipos",
                "dof_armature",
                "dof_damping",
                "dof_frictionloss",
            ):
                if field in initial:
                    getattr(self.model, field)[:] = initial[field]
            spec.copy_back(self.model)
            self.model = spec.compile()
            self.data = mujoco.MjData(self.model)
            self.data.qpos[:] = initial["qpos"]
            self.data.qvel[:] = initial["qvel"]
            self.command = initial["command"]
        motor = load_model(motor_name="xl330", model="m6")
        calibration = profile["actuator"]
        motor.actuator.kp = calibration["kp"] * np.asarray(calibration["kp_scale"])
        motor.actuator.vin = calibration["vin"]
        actuator_joints = [
            self.model.joint(i).name.rsplit("/", 1)[-1]
            for i in self.model.actuator_trnid[:, 0]
        ]
        self.control_indices = [actuator_joints.index(joint) for joint in JOINTS]
        if len(actuator_joints) != len(JOINTS):
            raise ValueError("Unexpected community non-policy actuator")
        joints = self.model.actuator_trnid[self.control_indices, 0]
        self.qpos = self.model.jnt_qposadr[joints]
        self.qvel = self.model.jnt_dofadr[joints]
        self.root = self.model.body("robot/trunk_base").id
        root_joint = self.model.body_jntadr[self.root]
        self.root_dof = self.model.jnt_dofadr[root_joint]
        self.offset = np.asarray(profile["joint_position_offset"])
        self.scale = np.asarray(profile["action_scale"])
        self.clip = profile["action_clip"]
        # Resolve rolling contact and the ladder's edge contacts with half steps,
        # retaining the exported actuator delay and 50 Hz policy cadence.
        self.physics_substeps = replay.substeps
        self.dt = float(profile["physics_dt"]) / self.physics_substeps
        self.decimation = int(profile["decimation"])
        self.policy_context = PolicyContext(
            RobotDescription(JOINTS, ("trunk_base",), "trunk_base"),
            self.dt,
            self.decimation * self.physics_substeps,
            1 / CONTROL_HZ,
        )
        with TemporaryDirectory() as directory:
            xml = Path(directory) / "scene.xml"
            xml.write_text(_world_planes(spec, self.model, self.data))
            self.native = NativeScene(
                xml, self.model, self.data, self.dt, display=display
            )
        self.native.install_bam(
            motor,
            calibration["voltage_drop"],
            calibration["min_voltage"],
            velocity_scale=np.asarray(calibration["velocity_scale"]),
            friction_scale=np.asarray(calibration["friction_scale"]),
        )
        self.delay_min = calibration["delay_min"]
        self.delay_max = calibration["delay_max"]
        self.history = deque(maxlen=self.delay_max + 1)
        self.sensor_lags = profile["observation_lag"]
        self.sensor_history = deque(maxlen=max(self.sensor_lags) + 1)
        self.rng = np.random.default_rng(seed)
        self.steps = 0
        self.action = np.zeros(len(JOINTS), dtype=np.float32)
        self.target = self.offset.copy()
        self.samples: list[tuple[float, ...]] = []
        self.ball = self.model.body("ball/ball").id if task == "basketball" else None
        self.ball_samples: list[np.ndarray] = []
        self.renderer = (
            mujoco.Renderer(self.model, height=HEIGHT, width=WIDTH) if video else None
        )
        self.recorder = Recorder(video)
        self.camera = mujoco.MjvCamera()
        self.camera.azimuth = profile["azimuth"]
        self.camera.elevation = -15
        self.camera.distance = profile["distance"]
        self.vopt = mujoco.MjvOption()
        self.vopt.sitegroup[:] = 0

    def open_viewer(self, title: str) -> None:
        """The first poll opens the window after the native scene has been reset."""

    def poll(self) -> str | None:
        return self.display.poll(self.steps) if self.display is not None else None

    def reset(self) -> EvaluationFrame:
        if self.samples:
            self.native.reset()
        self.steps = 0
        self.samples.clear()
        self.ball_samples.clear()
        self.action.fill(0)
        self.rng = np.random.default_rng(self.seed)
        self.history.clear()
        initial = self.data.qpos[self.qpos]
        self.target[self.control_indices] = initial
        self.history.extend(self.target.copy() for _ in range(self.delay_max + 1))
        self.sensor_history.clear()
        self._sample_sensors()
        self._sample()
        self._capture()
        return self.current_frame

    @property
    def current_frame(self) -> EvaluationFrame:
        available = len(self.sensor_history) - 1
        ang_vel, gravity, joint_vel = (
            self.sensor_history[-1 - min(lag, available)][index]
            for index, lag in enumerate(self.sensor_lags)
        )
        obs = np.concatenate(
            (
                ang_vel,
                gravity,
                self.data.qpos[self.qpos] - self.offset,
                joint_vel,
                self.action,
                self.command,
            ),
            dtype=np.float32,
        )
        return EvaluationFrame(
            self.steps,
            self.steps / CONTROL_HZ,
            self.native.sim.simulation_time,
            self.steps * self.policy_context.sim_steps_per_control,
            observation=obs,
        )

    def step(self, action: object) -> EnvironmentStep:
        """Run a control interval on the native World, then sample its state."""
        self.action[:] = action
        if self.clip is not None:
            np.clip(self.action, -self.clip, self.clip, out=self.action)
        self.target[self.control_indices] = self.offset + self.scale * self.action
        for _ in range(self.decimation):
            self.history.append(self.target.copy())
            delay = int(self.rng.integers(self.delay_min, self.delay_max + 1))
            self.native.advance(self.history[-1 - delay], self.physics_substeps)
        self.native.refresh()
        self.steps += 1
        self._sample_sensors()
        self._sample()
        if self.steps % (CONTROL_HZ // FPS) == 0:
            self._capture()
        return EnvironmentStep(self.current_frame)

    def _sample_sensors(self) -> None:
        rotation = self.data.xmat[self.root].reshape(3, 3)
        self.sensor_history.append(
            (
                self.data.qvel[self.root_dof + 3 : self.root_dof + 6].copy(),
                -rotation[2],
                self.data.qvel[self.qvel],
            )
        )

    def _sample(self) -> None:
        if self.ball is not None:
            self.ball_samples.append(self.data.xpos[self.ball, :2].copy())
        position = self.data.xpos[self.root]
        rotation = self.data.xmat[self.root].reshape(3, 3)
        self.samples.append(
            (
                *position,
                rotation[2, 2],
                math.atan2(rotation[0, 2], rotation[2, 2]),
            )
        )

    def _capture(self) -> None:
        if self.renderer is not None:
            self.camera.lookat[:] = self.data.xpos[self.root]
            self.renderer.update_scene(self.data, self.camera, self.vopt)
            self.recorder.write(self.renderer.render())

    def metrics(self) -> dict[str, float]:
        """Include terminal posture and the physical excursion in the report."""
        data = np.asarray(self.samples)
        measurements = {
            "planar_displacement_m": float(np.linalg.norm(data[-1, :2] - data[0, :2])),
            "forward_displacement_m": float(data[-1, 0] - data[0, 0]),
            "height_initial_m": float(data[0, 2]),
            "height_min_m": float(data[:, 2].min()),
            "height_max_m": float(data[:, 2].max()),
            "height_final_m": float(data[-1, 2]),
            "up_final": float(data[-1, 3]),
            "pitch_excursion_deg": float(np.rad2deg(np.ptp(np.unwrap(data[:, 4])))),
        }
        if self.ball_samples:
            ball = np.asarray(self.ball_samples)
            measurements["ball_planar_displacement_m"] = float(
                np.linalg.norm(ball[-1] - ball[0])
            )
            measurements["ball_robot_max_planar_offset_m"] = float(
                np.linalg.norm(ball - data[:, :2], axis=1).max()
            )
        return measurements

    def wait_for_reset_or_close(self) -> str:
        return "viewer closed"

    def close(self) -> None:
        try:
            if self.renderer is not None:
                self.renderer.close()
            self.recorder.close()
        finally:
            self.native.close()
