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

"""Record and audit the native Cartpole and Ant reference domains."""

from __future__ import annotations

from dataclasses import asdict
from functools import partial
import json
from pathlib import Path
from typing import Any

import torch
from dexsim.engine.newton_physics.backend_registry import get_newton_backend
from newton_neural.contacts import ContactInputSet
from newton_neural.data import (
    CommandHeld,
    SimulationNewton,
    SamplerFloatingBase,
    TrajectoryRecorder,
    TrajectoryWindows,
)
from newton_neural.evaluation import rollout_error
from newton_neural.models import FlashNeRD, NeRDBase
from newton_neural.systems import SystemArticulation

from embodichain.extensions.solvers.physics.newton_neural import _physics_fingerprint
from examples.learning.nerd._resources import prepare_reference_assets
from examples.learning.nerd._support._scene import DynamicsSimulation

from ._artifacts import runtime_info, write_report


def _teacher(robot: str, worlds: int, device: str) -> DynamicsSimulation:
    substeps = 5 if robot == "cartpole" else 16
    return DynamicsSimulation(
        robot,
        device=device,
        num_envs=worlds,
        physics_profile="warp_reference",
        num_substeps=substeps,
        use_cuda_graph=False,
        solver={"solver_type": "featherstone", "update_mass_matrix_interval": substeps},
    )


def record_reference(
    robot: str, output: Path, *, worlds: int, frames: int, device: str, seed: int
) -> None:
    prepare_reference_assets()
    torch.manual_seed(seed)
    with _teacher(robot, worlds, device) as reference:
        backend = get_newton_backend(reference.world)
        system = SystemArticulation.from_model(backend.model, control=("joint_f",))
        inputs = ContactInputSet.from_system(system) if robot == "ant" else None
        simulation = SimulationNewton(
            backend.model,
            backend.solver,
            system,
            frame_dt=reference.dt,
            substep_count=reference.manifest["teacher"]["num_substeps"],
            collision_pipeline=(
                backend.collision_pipeline if inputs is not None else None
            ),
        )
        model = FlashNeRD(system, contact_input=inputs, frame_dt=reference.dt)
        model.metadata = {
            "robot": robot,
            "embodichain_physics_sha256": _physics_fingerprint(
                backend.model, simulation.binding
            ),
            "asset_sha256": reference.manifest["asset_sha256"],
            "reference_friction_mapping": reference.manifest.get(
                "reference_friction_mapping"
            ),
        }
        states = None
        if robot == "ant":
            states = SamplerFloatingBase(
                torch.tensor(reference.profile["default_q"], device=device),
                position=((-0.3, -0.3, -0.25), (0.3, 0.3, 0.15)),
                tilt=0.35,
                linear_speed=1.0,
                angular_speed=2.0,
                joint_reach=0.3,
                joint_speed=3.0,
                generator=torch.Generator(device=device).manual_seed(seed),
            )
        limits = torch.tensor(reference.profile["effort_limits"], device=device)
        commands = CommandHeld(hold_frames=(1, 1), low=-limits, high=limits)
        recorder = TrajectoryRecorder(
            simulation,
            model,
            states=states,
            commands=commands,
            episode_frames=(100, 200),
            seed=seed,
        )
        recorder.record(output / "data", frames)
        model.save(output / "untrained.pt")
        write_report(
            output / "record.json",
            {
                **model.metadata,
                "teacher": reference.manifest["teacher"],
                "worlds": worlds,
                "frames_per_world": frames,
                "seed": seed,
                "frame_dt": reference.dt,
                "runtime": runtime_info(device),
            },
        )
        # These objects borrow SDK model/solver resources.
        del recorder, simulation, backend


def _native_trajectory(
    scene: DynamicsSimulation, initial: dict[str, torch.Tensor], efforts: torch.Tensor
) -> dict[int, dict[str, torch.Tensor]]:
    scene.reset(q=initial["joint_q"], qd=initial["joint_qd"])
    result = {}
    for frame, effort in enumerate(efforts.unbind(dim=1), start=1):
        scene.step(effort.contiguous())
        if frame in (1, 16, 64):
            state, _ = scene.snapshot()
            result[frame] = {key: state[key] for key in ("q", "qd")}
    return result


def audit(
    output: Path, *, device: str, worlds: int, legacy: Path | None, optimized: bool
) -> None:
    model = NeRDBase.load(output / "model.pt", device=device).eval()
    test_start = model.metadata.get("test_world_start")
    if test_start is None:
        test_start = json.loads((output / "train.json").read_text())["test_world_start"]
    windows = TrajectoryWindows(
        output / "data", length=64, device=device, worlds=slice(test_start, None)
    )
    precision = "tf32" if optimized else "fp32"
    stats = rollout_error(
        model, windows, rollout_count=256, precision=precision, compile=False
    )
    result = {
        "open_loop": {k: asdict(value) for k, value in stats.items()},
        "precision": precision,
        "runtime": runtime_info(device),
    }
    robot = model.metadata["robot"]
    if robot != "anymal_c":
        prepare_reference_assets()
        batch = windows.batch(torch.arange(min(worlds, len(windows)), device=device))
        initial = {
            key: batch.frames[key][:, 0].contiguous() for key in ("joint_q", "joint_qd")
        }
        efforts = batch.frames["joint_f"][:, :64]
        if robot == "ant":
            efforts = torch.nn.functional.pad(efforts, (6, 0))
        worlds = len(efforts)
        with _teacher(robot, worlds, device) as teacher:
            teacher_signature = teacher.manifest["physics_signature"]
            expected = _native_trajectory(teacher, initial, efforts)
        native = partial(
            DynamicsSimulation,
            robot,
            device=device,
            num_envs=worlds,
            physics_profile="warp_reference",
            num_substeps=1,
            use_cuda_graph=False,
        )
        sources = {
            "newton_neural": (
                native,
                {
                    "checkpoint": str((output / "model.pt").resolve()),
                    "precision": precision,
                    "compile": optimized,
                    "use_cuda_graph": optimized,
                },
                model.metadata.get("reference_friction_mapping"),
            ),
        }
        if legacy is not None:
            legacy_manifest = json.loads((legacy / "manifest.json").read_text())
            if legacy_manifest["physics_signature"] == teacher_signature:
                sources["nerd"] = (native, {"checkpoint": str(legacy.resolve())}, None)
            else:
                result["legacy_admission"] = {
                    "status": "incompatible_physics_signature",
                    "checkpoint": str(legacy.resolve()),
                    "reference": teacher_signature,
                    "checkpoint_signature": legacy_manifest["physics_signature"],
                }
        result["live"] = {}
        result["live_worlds"] = worlds
        for name, (builder, options, friction) in sources.items():
            with builder(
                solver={"solver_type": name, "options": options},
                friction_mapping=friction,
            ) as scene:
                actual = _native_trajectory(scene, initial, efforts)
            if robot == "ant":
                # Quaternion sign is immaterial to the floating-base orientation.
                for step, state in expected.items():
                    quaternion = actual[step]["q"][:, 3:7]
                    same_hemisphere = (quaternion * state["q"][:, 3:7]).sum(
                        -1, keepdim=True
                    ) >= 0
                    quaternion.copy_(
                        torch.where(same_hemisphere, quaternion, -quaternion)
                    )
            result["live"][name] = {
                step: {
                    field: (actual[step][field] - value)
                    .square()
                    .mean(dim=0)
                    .sqrt()
                    .tolist()
                    for field, value in state.items()
                }
                for step, state in expected.items()
            }
    write_report(
        output / ("audit.optimized.json" if optimized else "audit.json"), result
    )
