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

"""Generate paired PPO deployments and record DexUni policy trajectories."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import newton
import torch
import warp as wp
import yaml
from dexsim.engine.newton_physics.backend_registry import get_newton_backend
from newton_neural.contacts import ContactInputSet
from newton_neural.data import TrajectoryWriter
from newton_neural.models import FlashNeRD
from newton_neural.systems import SystemArticulation

import embodichain.extensions.tasks
from embodichain.extensions.solvers.physics.newton_neural import _physics_fingerprint
from embodichain.extensions.tasks.locomotion.velocity.contracts.anymal_c.config import (
    load_config,
)
from embodichain.lab.gym.utils.registration import (
    discover_task_packages,
    execute_init_hooks,
)
from embodichain.learning.rl.evaluation import (
    infer_policy_action,
    convert_policy_action_for_env,
)
from embodichain.learning.rl.policy_evaluation.cli import _load_policy_state_dict
from embodichain.learning.rl.runtime import build_gym_policy_runtime
from embodichain.utils.device_utils import current_warp_stream

from ._artifacts import runtime_info, write_report

_TASK = (
    Path(embodichain.extensions.tasks.__file__).parent
    / "configs/tasks/locomotion/velocity/anymal_c_flat"
)
_FRAME_DT = 0.02
_SHARD_FRAMES = 64


def prepare_ppo(
    output: Path,
    checkpoint: Path | None,
    *,
    seed: int,
    optimized: bool,
    action_bounds: Path | None = None,
) -> Path:
    gym_config = yaml.safe_load((_TASK / "env.newton.yaml").read_text())
    config = yaml.safe_load((_TASK / "agents/ppo.newton.yaml").read_text())
    gym_config.update(id="ANYmalCFlatNeuralBench-v1", sensor=[])
    gym_config["env"].update(sim_steps_per_control=1, episode_context_in_info=False)
    if action_bounds is not None:
        coverage = json.loads(action_bounds.read_text())
        if coverage["joint_names"] != list(load_config().joint_names):
            raise ValueError(
                "Calibrated bounds do not match ANYmal-C policy joint order"
            )
        gym_config["env"]["actions"]["joint_position"]["params"][
            "normalized_bounds"
        ] = coverage["normalized_bounds"]
    physics = gym_config["physics_config"]
    physics.update(physics_dt=_FRAME_DT, num_substeps=4)
    name = "dexuni"
    if checkpoint is not None:
        checkpoint = checkpoint.expanduser().resolve(strict=True)
        name = "newton_neural"
        physics.update(num_substeps=1, use_cuda_graph=False)
        physics["collision_cfg"] = {"reduce_contacts": False, "broad_phase": "explicit"}
        physics["solver_cfg"] = {
            "solver_type": name,
            "options": {
                "checkpoint": str(checkpoint),
                "precision": "tf32" if optimized else "fp32",
                "compile": optimized,
                "use_cuda_graph": optimized,
            },
        }
    environment = output / f"env.{name}.yaml"
    environment.write_text(yaml.safe_dump(gym_config, sort_keys=False))
    config["trainer"].update(
        gym_config=str(environment.resolve()),
        seed=seed,
        renderer="no-render",
        exp_name=f"anymal_c_flat_neural_benchmark_{name}",
    )
    training = output / f"ppo.{name}.yaml"
    training.write_text(yaml.safe_dump(config, sort_keys=False))
    return training


class _PolicyFrames:
    """Copy pre-step state, control and collision features into bounded shards."""

    def __init__(
        self,
        env: Any,
        writer: TrajectoryWriter,
        backend: Any,
        binding: Any,
        model: FlashNeRD,
    ):
        self._env, self._writer, self._backend, self._binding = (
            env,
            writer,
            backend,
            binding,
        )
        self._pipeline = newton.CollisionPipeline(
            backend.model, broad_phase="explicit", reduce_contacts=False
        )
        self._contacts = self._pipeline.contacts()
        self._sensor = model.contact_input.sensor(backend.model, binding)
        self._stream = current_warp_stream(env.device)
        self._buffers: dict[str, torch.Tensor] = {}
        self.episode_start = torch.ones(
            env.num_envs, dtype=torch.bool, device=env.device
        )
        self._starts = self.episode_start.new_empty((env.num_envs, _SHARD_FRAMES))
        self._valid = torch.ones_like(self._starts)
        self._peak_overflow = torch.zeros((), dtype=torch.int32, device=env.device)
        self._native_count = wp.to_torch(self._contacts.rigid_contact_count)[:1]
        self._peak_count = torch.zeros_like(self._native_count)
        self._length = 0
        self._continues = False

    def __call__(self) -> None:
        state = self._backend.state_0
        with wp.ScopedStream(self._stream):
            self._pipeline.collide(state, self._contacts)
            contact = self._sensor.update(state, self._contacts)
        overflow = wp.to_torch(self._sensor.overflow)
        torch.maximum(self._peak_overflow, overflow.max(), out=self._peak_overflow)
        torch.maximum(self._peak_count, self._native_count, out=self._peak_count)
        frames = (
            self._binding.read_state(state)
            | self._binding.read_control(self._backend.control)
            | contact
        )
        if not self._buffers:
            self._buffers = {
                key: value.new_empty(
                    (self._env.num_envs, _SHARD_FRAMES, *value.shape[1:])
                )
                for key, value in frames.items()
            }
        for key, value in frames.items():
            self._buffers[key][:, self._length].copy_(value)
        self._starts[:, self._length].copy_(self.episode_start)
        self._valid[:, self._length] = (
            torch.isfinite(frames["joint_q"]).all(dim=1)
            & torch.isfinite(frames["joint_qd"]).all(dim=1)
            & (overflow == 0)
        )
        self._length += 1
        if self._length == _SHARD_FRAMES:
            self.flush()

    def flush(self) -> None:
        if self._length:
            self._writer.write(
                {key: value[:, : self._length] for key, value in self._buffers.items()},
                self._starts[:, : self._length],
                self._valid[:, : self._length],
                continues=self._continues,
            )
            self._continues = True
            self._length = 0

    def check_capacity(self) -> None:
        if (
            int(self._peak_overflow)
            or int(self._peak_count) >= self._contacts.rigid_contact_max
        ):
            raise RuntimeError(
                "ANYmal-C trajectory contacts exceeded the recording capacity"
            )


@torch.no_grad()
def record_anymal(
    output: Path,
    *,
    config_path: Path,
    teacher: Path,
    worlds: int,
    frames: int,
    device: str,
    seed: int,
    restart_every: int = 0,
    restart_perturbed_every: int = 0,
) -> None:
    config = yaml.safe_load(config_path.read_text())
    torch.manual_seed(seed)
    device = torch.device(device)
    discover_task_packages()
    execute_init_hooks()
    runtime = build_gym_policy_runtime(
        config,
        config_dir=config_path.parent,
        device=device,
        num_envs=worlds,
        headless=True,
        renderer="no-render",
        gpu_id=device.index or 0,
        seed=seed,
    )
    try:
        env = runtime.env.unwrapped
        if (
            runtime.env_id != "ANYmalCFlatNeuralBench-v1"
            or env.sim.physics.solver_type != "dexuni"
        ):
            raise ValueError(
                "ANYmal-C recording requires the DexUni experimental PPO config"
            )
        runtime.policy.load_state_dict(_load_policy_state_dict(teacher))
        runtime.policy.eval()
        backend = get_newton_backend(env.sim.get_world())
        system = SystemArticulation.from_model(
            backend.model, control=("joint_target_q",)
        )
        binding = system.bind(backend.model)
        model = FlashNeRD(
            system,
            contact_input=ContactInputSet.from_system(system),
            frame_dt=_FRAME_DT,
        )
        model.metadata = {
            "robot": "anymal_c",
            "embodichain_physics_sha256": _physics_fingerprint(backend.model, binding),
        }
        report = {
            **model.metadata,
            "teacher_config": str(config_path.resolve()),
            "teacher_policy": str(teacher.resolve()),
            "worlds": worlds,
            "frames_per_world": frames,
            "restart_every": restart_every,
            "restart_perturbed_every": restart_perturbed_every,
            "seed": seed,
            "frame_dt": _FRAME_DT,
            "runtime": runtime_info(device),
        }
        with TrajectoryWriter(
            output / "data", model.signals, _FRAME_DT, generation=report
        ) as writer:
            recorder = _PolicyFrames(env, writer, backend, binding, model)
            env._record_dynamics_frame = recorder
            generator = torch.Generator(device=device).manual_seed(seed)
            perturbed_ids = torch.arange(1, worlds, 2, device=device)
            perturb = torch.zeros((worlds, 1), dtype=torch.bool, device=device)
            perturb[perturbed_ids] = True
            obs, _ = runtime.env.reset(seed=seed)
            restart_interval = restart_every or restart_perturbed_every
            for frame in range(frames):
                if restart_interval and frame and frame % restart_interval == 0:
                    if restart_every:
                        obs, _ = runtime.env.reset()
                        recorder.episode_start.fill_(True)
                    else:
                        obs, _ = runtime.env.reset(options={"reset_ids": perturbed_ids})
                        recorder.episode_start[perturbed_ids] = True
                action = infer_policy_action(
                    runtime.policy, obs, device=device, num_envs=worlds
                )
                noise = (
                    torch.randn(action.shape, generator=generator, device=device) * 0.15
                )
                action = torch.where(perturb, (action + noise).clamp(-1.0, 1.0), action)
                obs, _, terminated, truncated, _ = runtime.env.step(
                    convert_policy_action_for_env(runtime.env, action)
                )
                recorder.episode_start.copy_(terminated | truncated)
            recorder.flush()
            recorder.check_capacity()
            env._record_dynamics_frame = None
            del recorder, backend
        model.save(output / "untrained.pt")
        write_report(output / "record.json", report)
    finally:
        runtime.close()
