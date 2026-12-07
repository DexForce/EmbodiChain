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

"""Closed-loop ONNX playback through the EmbodiChain motion policy evaluator."""

from __future__ import annotations

import importlib.util
import math
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType

import numpy as np
from dexsim.kit.motion_policy.types import (
    EnvironmentStep,
    EvaluationFrame,
    PolicyContext,
    PolicyOutput,
    RobotDescription,
)

from ._catalog import Replay

JOINTS = (
    "left_hip_yaw",
    "left_hip_roll",
    "left_hip_pitch",
    "left_knee",
    "left_ankle",
    "neck_pitch",
    "head_pitch",
    "head_yaw",
    "head_roll",
    "right_hip_yaw",
    "right_hip_roll",
    "right_hip_pitch",
    "right_knee",
    "right_ankle",
)
HOME = np.array(
    [
        0,
        -0.0873,
        -0.4579,
        -0.0049,
        0.453,
        0.3491,
        0.3491,
        0,
        0,
        0,
        0.0873,
        0.4579,
        0.0049,
        -0.453,
    ],
    dtype=np.float32,
)
CONTROL_HZ = 50
FPS = 25
WIDTH = 640
HEIGHT = 480


class OnnxActor:
    """Run the published actor with its embedded normalizer and optional LSTM."""

    def __init__(self, checkpoint: Path, fallback: Path | None = None) -> None:
        import onnxruntime

        opts = onnxruntime.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        providers = ["CPUExecutionProvider"]
        self.session = onnxruntime.InferenceSession(
            str(checkpoint), opts, providers=providers
        )
        self.fallback = (
            onnxruntime.InferenceSession(str(fallback), opts, providers=providers)
            if fallback
            else None
        )
        self.state = self._validate(self.session)
        if self.fallback and self._validate(self.fallback):
            raise ValueError("MicroDuck fallback actor must be feed-forward")

    @staticmethod
    def _validate(session) -> dict[str, np.ndarray]:
        inputs = {item.name: tuple(item.shape) for item in session.get_inputs()}
        outputs = {item.name: tuple(item.shape) for item in session.get_outputs()}
        if inputs.pop("obs", None) != (1, 61) or outputs.pop("actions", None) != (
            1,
            14,
        ):
            raise ValueError("MicroDuck ONNX requires obs [1,61] and actions [1,14]")
        if not inputs and not outputs:
            return {}
        if inputs.keys() != {"h_in", "c_in"} or outputs.keys() != {"h_out", "c_out"}:
            raise ValueError("Unrecognized recurrent MicroDuck ONNX signature")
        for name, shape in inputs.items():
            if (
                len(shape) != 3
                or shape[:2] != (1, 1)
                or outputs[name.replace("_in", "_out")] != shape
            ):
                raise ValueError(f"Invalid recurrent state shape for {name}: {shape}")
        return {
            name: np.zeros(shape, dtype=np.float32) for name, shape in inputs.items()
        }

    def setup(self, context: PolicyContext) -> None:
        """Check that the simulator exposes the actor's joint and timing contract."""
        if context.robot is None or context.robot.joint_names != JOINTS:
            raise ValueError(
                "The host must expose the 14 policy joints in source order"
            )
        if not math.isclose(context.policy_dt, 1 / CONTROL_HZ):
            raise ValueError("MicroDuck policy requires 50 Hz control")

    def reset(self, frame: EvaluationFrame) -> None:
        """Clear recurrent memory at episode boundaries."""
        for buffer in self.state.values():
            buffer.fill(0)

    def infer(self, frame: EvaluationFrame) -> PolicyOutput:
        """Compute one action from live state."""
        obs = np.asarray(frame.observation, dtype=np.float32).reshape(1, 61)
        if not np.isfinite(obs).all():
            raise ValueError("Non-finite MicroDuck observation")
        if frame.task_state.get("fallback") and self.fallback is not None:
            action = self.fallback.run(["actions"], {"obs": obs})[0]
        else:
            outputs = ["actions", *(name.replace("_in", "_out") for name in self.state)]
            action, *state = self.session.run(outputs, {"obs": obs, **self.state})
            self.state.update(zip(self.state, state, strict=True))
        if not np.isfinite(action).all():
            raise ValueError("Non-finite MicroDuck action")
        return PolicyOutput(action[0])

    def metrics(self) -> dict[str, float]:
        """The host supplies physical measurements."""
        return {}

    def close(self) -> None:
        """The ONNX Runtime sessions own no persistent output."""


class Recorder:
    """Write headless frames to a browser-playable H.264 MP4."""

    def __init__(self, output: Path | None) -> None:
        self.process = None
        if output is not None:
            self.process = subprocess.Popen(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-f",
                    "rawvideo",
                    "-pixel_format",
                    "rgb24",
                    "-video_size",
                    f"{WIDTH}x{HEIGHT}",
                    "-framerate",
                    str(FPS),
                    "-i",
                    "-",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-threads",
                    "2",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(output),
                ],
                stdin=subprocess.PIPE,
            )

    def write(self, rgb: np.ndarray) -> None:
        if self.process is not None:
            if rgb.shape != (HEIGHT, WIDTH, 3):
                raise ValueError(
                    f"Expected a {WIDTH}×{HEIGHT} RGB frame, got {rgb.shape}"
                )
            self.process.stdin.write(
                np.ascontiguousarray(rgb, dtype=np.uint8).tobytes()
            )

    def close(self) -> None:
        if self.process is not None:
            process, self.process = self.process, None
            process.stdin.close()
            if process.wait():
                raise RuntimeError("ffmpeg failed to encode the MicroDuck replay")


def load_script(path: Path) -> ModuleType:
    """Load one pinned upstream rehearsal helper by its file path."""
    spec = importlib.util.spec_from_file_location("_microduck_upstream_rehearsal", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def command_at(motion: str, seconds: float) -> tuple[np.ndarray, bool]:
    """Return the 13 command values and whether to use the gait handoff."""
    command = np.zeros(13, dtype=np.float32)
    fallback = False
    if motion == "walk":
        command[0] = 0.15 if seconds >= 0.4 else 0
    elif motion == "velstand":
        command[0] = 0.18 if 2.2 <= seconds < 5.4 else 0
    elif motion == "sit":
        command[0] = float(0.8 <= seconds < 4.3)
    elif motion == "pick":
        phase = (seconds - 0.45) / 4
        fallback = not 0 <= phase < 0.7
        if not fallback:
            command[:2] = math.cos(math.tau * phase), math.sin(math.tau * phase)
    elif motion == "roller-crouch":
        phase = (seconds - 1) / 5
        fallback = not 0 <= phase < 0.7
        if fallback:
            command[0] = 0.35 if phase < 0 else 0.08
        else:
            command[:2] = math.cos(math.tau * phase), math.sin(math.tau * phase)
    elif motion in {"roller", "swizzle"}:
        command[0] = 0.35 if seconds >= 0.35 else 0
    elif motion in {"roll", "kick-left", "kick-right", "jump"}:
        # The one-shot policies can retrigger at the next standing pose.
        active = {"roll": 1.0, "kick-left": 0.5, "kick-right": 0.5, "jump": 1.3}
        fallback = not 0.45 <= seconds < 0.45 + active[motion]
    elif motion == "flamingo":
        command[0:2] = float(0.7 <= seconds < 3.7), -1
    elif motion == "crouch":
        command[9] = -1.0 if 0.8 <= seconds < 3.5 else 0
    return command, fallback


class Rehearsal:
    """Replay on the source MJCF through the Motion Policy environment protocol."""

    physics_backend = "embodichain-dexuni"
    viewer_is_open = False

    def __init__(
        self,
        replay: Replay,
        source: Path,
        video: Path | None,
        seed: int,
        *,
        position_drives: bool = False,
    ) -> None:
        import mujoco

        self.mj = mujoco
        self.replay = replay
        self.seed = seed
        self.native = None
        self.physics_dt = 0.005
        self.decimation = round(1 / CONTROL_HZ / self.physics_dt)
        self.policy_context = PolicyContext(
            RobotDescription(JOINTS, ("trunk_base",), "trunk_base"),
            self.physics_dt,
            self.decimation,
            1 / CONTROL_HZ,
        )
        self.scale = (
            0.8 if replay.motion in {"roller", "roller-crouch", "swizzle"} else 1.0
        )
        self.is_roller = replay.motion in {"roller", "roller-crouch", "swizzle"}
        hd = replay.group == "hd"
        robot = (
            source / "src/mjlab_microduck/robot" / ("replica" if hd else "microduck")
        )
        scene = robot / ("scene_rollers.xml" if self.is_roller else "scene.xml")
        if replay.motion == "velstand" and (robot / "scene_backlash.xml").is_file():
            scene = robot / "scene_backlash.xml"
        helper = load_script(source / "scripts/infer_policy.py")
        kwargs = {}
        if not hd and replay.motion != "velstand":
            kwargs["per_joint_motors"] = ()
        with TemporaryDirectory() as temp:
            if replay.motion.startswith("kick") or replay.mass is not None:
                scene = self._prepare_scene(scene, Path(temp))
            if position_drives:
                self.model = mujoco.MjModel.from_xml_path(str(scene))
                self.model.opt.timestep = self.physics_dt
                self.data = mujoco.MjData(self.model)
                self.motor = None
                actuator_names = [
                    self.model.actuator(i).name for i in range(self.model.nu)
                ]
            else:
                motor = helper.load_bam_model(
                    helper.BAM_KP_FW, 7.6 if hd else 7.4, None
                )
                self.model, self.data, self.motor, actuator_names = (
                    helper.load_mujoco_with_bam(
                        str(scene),
                        motor,
                        self.physics_dt,
                        0.1,
                        helper.BAM_VIN_MIN,
                        **kwargs,
                    )
                )
            self.native_spec = mujoco.MjSpec.from_file(str(scene))
            self.native_spec.meshdir = str(scene.parent / self.native_spec.meshdir)
        self.indices = np.array([actuator_names.index(joint) for joint in JOINTS])
        joint_ids = self.model.actuator_trnid[self.indices, 0]
        self.qpos = self.model.jnt_qposadr[joint_ids]
        self.qvel = self.model.jnt_dofadr[joint_ids]
        self.root = self.model.joint("trunk_base_freejoint").qposadr[0]
        self.trunk = self.model.body("trunk_base").id
        self.gyro = self.model.sensor("imu_ang_vel").adr[0]
        self.tip = self.mj.mj_name2id(
            self.model, self.mj.mjtObj.mjOBJ_SITE, "mouth_tip"
        )
        self.ball = self.mj.mj_name2id(
            self.model, self.mj.mjtObj.mjOBJ_JOINT, "ball_freejoint"
        )
        self.feet = [
            self.mj.mj_name2id(self.model, self.mj.mjtObj.mjOBJ_SITE, name)
            for name in ("left_foot", "right_foot")
        ]
        if self.is_roller:
            for j in range(self.model.njnt):
                name = self.model.joint(j).name
                if name.startswith("passive_") and name.endswith("_wheel"):
                    self.model.dof_frictionloss[self.model.jnt_dofadr[j]] = 0.003
        self._configure_native_actuators(actuator_names)
        self.delay = (
            helper.BamCommandDelay(3, 6, seed)
            if self.motor
            and replay.motion in {"velstand", "walk", "roller", "roller-crouch"}
            and not hd
            else None
        )
        self.roll_tipped = False
        self.roll_done = False
        self.step_count = 0
        self.action = np.zeros(14, dtype=np.float32)
        self.renderer = (
            mujoco.Renderer(self.model, height=HEIGHT, width=WIDTH) if video else None
        )
        self.recorder = Recorder(video)
        self.camera = mujoco.MjvCamera()
        self.camera.azimuth = 125
        self.camera.elevation = -15
        self.camera.distance = 0.85
        self.options = mujoco.MjvOption()
        self.options.geomgroup[3] = 0
        self.samples = []
        self.floor = self.model.geom("floor").id
        self.jump_airborne_frames = 0

    def _prepare_scene(self, scene: Path, temporary: Path) -> Path:
        spec = self.mj.MjSpec.from_file(str(scene))
        if self.replay.motion.startswith("kick"):
            ball = spec.worldbody.add_body(name="replay_ball", pos=(0.14, 0, 0.035))
            ball.add_freejoint(name="ball_freejoint")
            ball.add_geom(
                type=self.mj.mjtGeom.mjGEOM_SPHERE,
                size=(0.035, 0, 0),
                mass=0.015,
                friction=(0.65, 0.01, 0.001),
                rgba=(0.93, 0.47, 0.09, 1),
            )
        if self.replay.mass is not None:
            # The HD source distributes explicit mass/inertia edits for this build.
            mass_source = scene.parents[2] / "tasks/walk_mass_823g.py"
            mass = load_script(mass_source)
            if self.is_roller:
                # The swizzle release adds the same servo/body ballast and keeps
                # the wheel masses, whose baseline sum differs from the leg rig.
                baseline = spec.compile()
                for name, count in mass.SERVO_COUNTS.items():
                    body = spec.body(name)
                    link = baseline.body(name)
                    body.mass = (
                        link.mass[0] + 0.005 * count + mass.EXTRA_KG.get(name, 0.0)
                    )
                    body.fullinertia = [float("nan"), 0, 0, 0, 0, 0]
                    body.iquat = link.iquat
                    body.ipos = link.ipos
                    body.inertia = link.inertia * (body.mass / link.mass[0])
            else:
                mass.apply_mass_823g(spec)
        compiled = temporary / "scene.xml"
        spec.meshdir = str(scene.parent / spec.meshdir)
        compiled.write_text(spec.to_xml())
        return compiled

    def _configure_native_actuators(self, actuator_names: list[str]) -> None:
        spec = self.native_spec
        if self.motor is not None:
            for name in actuator_names:
                actuator = spec.actuator(name)
                calibration = self.model.actuator(name)
                actuator.set_to_motor()
                actuator.forcelimited = True
                actuator.forcerange = calibration.forcerange
                actuator.ctrllimited = False
                actuator.gear = calibration.gear
                joint = spec.joint(self.model.joint(calibration.trnid[0]).name)
                joint.solref_friction = (-5.0e4, -2.0e2)
                joint.solimp_friction = (0.99, 0.9999, 0.001, 0.5, 2.0)
        for i in range(self.model.njnt):
            source = self.model.joint(i)
            if source.type[0] == self.mj.mjtJoint.mjJNT_FREE:
                continue
            joint = spec.joint(source.name)
            dof = source.dofadr[0]
            joint.armature = self.model.dof_armature[dof]
            joint.damping = [[self.model.dof_damping[dof]], [0], [0]]
            joint.frictionloss = self.model.dof_frictionloss[dof]

    def _reset_native(self) -> None:
        if self.native is not None:
            self.native.reset()
            return
        from ._native_scene import NativeScene

        with TemporaryDirectory() as folder:
            xml = Path(folder) / "scene.xml"
            xml.write_text(self.native_spec.to_xml())
            self.native = NativeScene(xml, self.model, self.data, self.physics_dt)
        if self.motor is not None:
            self.native.install_bam(
                self.motor.model, self.motor.vin_drop_gain, self.motor.vin_min
            )

    def open_viewer(self, title: str) -> None:
        """Use offscreen recording for headless replays."""

    def poll(self) -> None:
        """There are no interactive events in recordings."""

    def reset(self) -> EvaluationFrame:
        """Reset pose, BAM state, history and scenario measurements."""
        self.mj.mj_resetData(self.model, self.data)
        self.step_count = 0
        self.samples.clear()
        self.action.fill(0)
        self.roll_tipped = False
        self.roll_done = False
        self.jump_airborne_frames = 0
        self.data.qpos[self.qpos] = HOME
        self.data.qpos[self.root + 2] = 0.1385 if self.is_roller else 0.125
        if self.replay.motion in {"getup", "velstand"}:
            self.data.qpos[self.root + 2 : self.root + 7] = [
                0.073,
                math.sqrt(0.5),
                0,
                -math.sqrt(0.5),
                0,
            ]
        if self.ball >= 0:
            address = self.model.jnt_qposadr[self.ball]
            side = 1 if self.replay.motion == "kick-left" else -1
            self.data.qpos[address : address + 3] = [0.09, 0.042 * side, 0.035]
        self.mj.mj_forward(self.model, self.data)
        if self.motor:
            self.motor.reset(self.data.qpos)
            self.motor.last_ts = -self.physics_dt
        else:
            self.data.ctrl[self.indices] = HOME
        if self.delay:
            self.delay.reset(self.motor.q_target)
        self._reset_native()
        self._sample()
        self._capture()
        return self.current_frame

    @property
    def current_frame(self) -> EvaluationFrame:
        command, fallback = command_at(self.replay.motion, self.step_count / CONTROL_HZ)
        rotation = self.data.xmat[self.trunk].reshape(3, 3)
        if self.replay.motion == "roll":
            fallback = self.step_count / CONTROL_HZ < 0.45 or self.roll_done
        obs = np.concatenate(
            (
                self.data.sensordata[self.gyro : self.gyro + 3],
                -rotation[2],
                self.data.qpos[self.qpos] - HOME,
                self.data.qvel[self.qvel],
                self.action,
                command,
            ),
            dtype=np.float32,
        )
        return EvaluationFrame(
            self.step_count,
            self.step_count / CONTROL_HZ,
            float(self.data.time),
            self.step_count * self.decimation,
            observation=obs,
            task_state={"fallback": fallback},
        )

    def step(self, action: object) -> EnvironmentStep:
        """Apply one actor action over the BAM-controlled physics substeps."""
        self.action[:] = action
        position = HOME + self.scale * self.action
        if self.motor is None:
            self.data.ctrl[self.indices] = position
            self.native.advance(self.data.ctrl, self.decimation)
        else:
            target = self.motor.q_target.copy()
            target[self.indices] = position
            self.motor.q_target[:] = target
            for _ in range(self.decimation):
                if self.delay:
                    self.delay.command = target
                    self.delay.apply(self.motor)
                self.native.advance(self.motor.q_target)
        self.native.refresh()
        self.step_count += 1
        elapsed = self.step_count / CONTROL_HZ - 0.45
        if self.replay.motion == "roll" and elapsed >= 0:
            up = self.data.xmat[self.trunk, 8]
            self.roll_tipped |= up < 0.3
            self.roll_done |= elapsed >= 3 or (
                elapsed >= 0.8 and self.roll_tipped and up > 0.85
            )
        if self.replay.motion == "jump" and 0 <= elapsed < 1.3:
            if not np.any(self.data.contact.geom == self.floor):
                self.jump_airborne_frames += 1
        self._sample()
        if self.step_count % (CONTROL_HZ // FPS) == 0:
            self._capture()
        return EnvironmentStep(self.current_frame)

    def _capture(self) -> None:
        if self.renderer is not None:
            self.camera.lookat[:] = self.data.xpos[self.trunk]
            self.camera.lookat[2] = max(0.10, self.camera.lookat[2])
            self.renderer.update_scene(self.data, self.camera, self.options)
            self.recorder.write(self.renderer.render())

    def _sample(self) -> None:
        x, y, z = self.data.xpos[self.trunk]
        rotation = self.data.xmat[self.trunk].reshape(3, 3)
        pitch = math.atan2(rotation[0, 2], rotation[2, 2])
        ball_x = (
            self.data.qpos[self.model.jnt_qposadr[self.ball]] if self.ball >= 0 else 0.0
        )
        tip_z = self.data.site_xpos[self.tip][2] if self.tip >= 0 else z
        left, right = self.feet
        foot_delta = (
            self.data.site_xpos[right, 2] - self.data.site_xpos[left, 2]
            if min(self.feet) >= 0
            else 0.0
        )
        self.samples.append((x, y, z, rotation[2, 2], pitch, ball_x, tip_z, foot_delta))

    def metrics(self) -> dict[str, float]:
        """Report actual motion, without counting finite inference as success."""
        sample = np.asarray(self.samples)
        height = sample[:, 2]
        pitch = np.unwrap(sample[:, 4])
        return {
            "planar_displacement_m": float(
                np.linalg.norm(sample[-1, :2] - sample[0, :2])
            ),
            "height_min_m": float(height.min()),
            "height_max_m": float(height.max()),
            "height_final_m": float(height[-1]),
            "up_final": float(sample[-1, 3]),
            "pitch_excursion_deg": float(np.rad2deg(np.ptp(pitch))),
            "ball_forward_m": float(sample[:, 5].max() - sample[0, 5]),
            "beak_min_height_m": float(sample[:, 6].min()),
            "right_foot_raise_m": float(sample[:, 7].max()),
            "airborne_seconds": self.jump_airborne_frames / CONTROL_HZ,
        }

    def wait_for_reset_or_close(self) -> str:
        return "viewer closed"

    def close(self) -> None:
        """Release EGL resources and finalize the video."""
        try:
            if self.renderer is not None:
                self.renderer.close()
            self.recorder.close()
        finally:
            if self.native is not None:
                self.native.close()
