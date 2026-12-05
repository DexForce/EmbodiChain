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

"""Catch the same spinning ball with interchangeable free-flight prediction models."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from importlib import import_module
from multiprocessing.connection import Client, Connection
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import numpy as np
import torch

from embodichain.lab.gs_world import (
    FieldDecoder,
    Motion,
    Physics,
    StateDecoder,
    StateFrame,
)

from ._state import ArmState, cup_local, feedback

if TYPE_CHECKING:
    from embodichain.lab.gs_world import JointFeedback
from ._flight import DT, AnalyticalFlight, FlightFactory, FlightSeed, estimate, predict


@contextmanager
def camera(args: argparse.Namespace) -> Iterator[tuple[Connection, dict[str, str]]]:
    """Start the optional render-SDK process and retain its binding receipt."""
    with (
        tempfile.TemporaryDirectory() as tmp,
        (args.output / "camera.log").open("w") as log,
    ):
        address = str(Path(tmp) / "camera")
        env = os.environ.copy()
        # The installed wheel keeps examples in share/embodichain. A renderer
        # using another interpreter must load its own native packages.
        search_path = [str(Path(__file__).resolve().parents[4])]
        extra_path = (
            args.render_path if args.render_path is not None else env.get("PYTHONPATH")
        )
        if extra_path:
            search_path.append(extra_path)
        env["PYTHONPATH"] = os.pathsep.join(search_path)
        if args.render_gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = args.render_gpu
        env["SDL_VIDEODRIVER"] = "dummy"
        module = __package__ + "._camera"
        proc = subprocess.Popen(
            [
                args.render_python,
                "-u",
                "-m",
                module,
                address,
                str(args.output / "frames"),
                str(args.office_ply),
                str(args.robot_urdf),
            ],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + 120
            while not os.path.exists(address):
                if proc.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f"Camera worker did not start; see {log.name}")
                time.sleep(0.1)
            with Client(address, family="AF_UNIX") as conn:
                if not conn.poll(30):
                    raise TimeoutError("Camera worker did not report its binding")
                yield conn, conn.recv()
                conn.send(None)
        finally:
            if proc.poll() is None:
                try:
                    proc.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    try:
                        proc.wait(timeout=4)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()


class CatchRuntime(Protocol):
    """Bindings supplied by a deployment for this FR3 fixture."""

    initial: StateFrame[ArmState]
    execution: Physics[np.ndarray, None, ArmState]
    prediction: FlightFactory
    identity: str

    def joints_for(self, target: np.ndarray) -> np.ndarray: ...


def run(args: argparse.Namespace) -> None:
    """Open a deployment runtime and bind the requested prediction factory."""
    module, sep, name = args.runtime.partition(":")
    if not sep or not module or not name:
        raise ValueError("--runtime expects module:factory")
    factory = getattr(import_module(module), name)
    launch = FlightSeed(
        np.array([0.055, -0.180, 0.665]),
        np.array([-0.035, -0.55, 3.34]),
        np.array([0.0, 15.0, 0.0]) * 2 * np.pi,
    )
    with factory(launch, args.robot_urdf) as runtime:
        _run_bound(args, runtime, launch)


def _run_bound(
    args: argparse.Namespace, runtime: CatchRuntime, launch: FlightSeed
) -> None:
    from embodichain.extensions.models.policy.nmg import NeuralMotionGenerator
    from embodichain.extensions.models.policy.nmg_motion import NMGJointMotion

    actor = NeuralMotionGenerator.from_onnx(
        args.policy,
        providers=["CPUExecutionProvider"],
        sha256="59efcf225381d04ca511519207c634370fd75564e07ae6b332b4f54a66e2b90a",
    )
    motion = NMGJointMotion(actor, action_scale=0.2, max_delta=0.025)
    decoder = FieldDecoder({"cup_local": cup_local})
    plant = runtime.execution
    prediction = (
        runtime.prediction if args.predictor == "external" else AnalyticalFlight
    )

    with camera(args) as (sensor, render_info):
        report = run_episode(
            args.output,
            runtime.initial,
            plant,
            motion,
            decoder,
            runtime.joints_for,
            prediction,
            sensor,
        )

    def implementation(obj: object) -> str:
        return type(obj).__module__ + "." + type(obj).__qualname__

    report.update(
        predictor=args.predictor,
        execution=implementation(plant),
        motion=implementation(motion),
        decoder=implementation(decoder),
        **render_info,
        policy_sha256=file_digest(args.policy),
        runtime_identity=runtime.identity,
        office_sha256=file_digest(args.office_ply),
        urdf_sha256=file_digest(args.robot_urdf),
        initial_xyz=launch.position.tolist(),
        initial_velocity=launch.velocity.tolist(),
        spin_rps=(launch.omega / (2 * np.pi)).tolist(),
    )
    (args.output / "result.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


def run_episode(
    output: Path,
    state: StateFrame[ArmState],
    plant: Physics[np.ndarray, None, ArmState],
    motion: Motion[torch.Tensor, JointFeedback, torch.Tensor],
    decoder: StateDecoder[ArmState, np.ndarray],
    joints_for: Callable[[np.ndarray], np.ndarray],
    prediction: FlightFactory,
    sensor: Connection,
) -> dict:
    """Execute the common causal observation, prediction, command and scoring loop."""
    observations = {}
    forecasts = {}
    bodies = []
    local = []
    commands = []
    seeds = {}
    aim = np.array([0.04, -0.5])
    in_flight = True
    for tick in range(88):
        arm_state = state.value
        decoded = decoder.decode(state, ("cup_local",))
        bodies.append(arm_state.bodies)
        local.append(decoded.value["cup_local"])
        see = in_flight and tick <= 53
        sensor.send(dict(frame=tick, poses=arm_state.bodies, track=see))
        if not sensor.poll(120):
            raise TimeoutError("Camera observation timed out")
        ok, sample = sensor.recv()
        if not ok:
            raise RuntimeError(sample)
        if see:
            observations[tick] = sample
        if see and sample is not None and tick >= 7:
            if forecasts and tick >= forecasts[max(forecasts)]["cross_at"]:
                in_flight = False
            if in_flight:
                seed = estimate(observations, tick)
                if seed is not None:
                    seeds[tick] = [
                        seed.position.tolist(),
                        seed.velocity.tolist(),
                        seed.omega.tolist(),
                    ]
                    result = predict(prediction, seed, tick, 0.498)
                    if result is None:
                        in_flight = False
                    else:
                        forecasts[tick] = result
                        aim = np.array(result["aim"][:2])
                        print(
                            f"t={tick}: prediction steps={result['steps']}, target={aim}",
                            flush=True,
                        )
        if tick == 87:
            break
        desired = joints_for(np.array([aim[0] - 0.16, aim[1], 0.32]))
        arm = motion.act(torch.tensor(desired)[None], feedback(arm_state), tick)
        u = np.r_[arm[0].detach().cpu().numpy(), 0.03, 0.03].astype(np.float32)
        commands.append(u)
        state = plant.advance(u, DT, None)
    if not forecasts:
        raise RuntimeError("No intercept generated from stereo observations")
    np.savez_compressed(
        output / "trajectory.npz",
        bodies=bodies,
        cup_local=local,
        commands=commands,
    )
    for name, values in [
        ("observations", observations),
        ("forecasts", forecasts),
        ("seeds", seeds),
    ]:
        (output / (name + ".json")).write_text(json.dumps(values))
    local = np.array(local)
    crossings = np.flatnonzero((local[:-1, 2] > 0.108) & (local[1:, 2] <= 0.108))
    miss = None
    if len(crossings):
        i = int(crossings[0])
        fraction = (0.108 - local[i, 2]) / (local[i + 1, 2] - local[i, 2])
        miss = float(
            1000
            * np.linalg.norm(
                local[i, :2] + fraction * (local[i + 1, :2] - local[i, :2])
            )
        )
    inside = (
        (np.abs(local[:, :2]).max(axis=1) <= 0.047)
        & (local[:, 2] > 0.011)
        & (local[:, 2] < 0.088)
    )
    kept = next((i for i, v in enumerate(inside[::-1]) if not v), len(inside))
    report = dict(
        physics_dt=1 / 180,
        control_dt=DT,
        execution_steps=state.step,
        forecasts=len(forecasts),
        prediction_steps=sum(x["steps"] for x in forecasts.values()),
        rim_error_mm=miss,
        retained_seconds=kept / 60,
        caught=bool(kept >= 36),
    )
    return report


def file_digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictor", choices=("external", "analytical"), required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--runtime",
        required=True,
        help="Installed module:factory supplying the execution and prediction bindings",
    )
    p.add_argument("--policy", type=Path, required=True)
    p.add_argument("--office-ply", type=Path, required=True)
    p.add_argument(
        "--robot-urdf",
        type=Path,
        required=True,
        help="FR3 URDF shared by execution and rendering",
    )
    p.add_argument("--render-python", default=sys.executable)
    p.add_argument(
        "--render-path", help="Python search path of the differentiable DexSim build"
    )
    p.add_argument(
        "--render-gpu", help="Optional CUDA_VISIBLE_DEVICES for the renderer process"
    )
    args = p.parse_args()
    for k in ("policy", "office_ply", "robot_urdf"):
        if getattr(args, k) is not None and not getattr(args, k).is_file():
            p.error(f"Missing file: {getattr(args,k)}")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    run(args)


if __name__ == "__main__":
    main()
