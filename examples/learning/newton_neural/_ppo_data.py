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

"""Record DexUni transitions on control sequences from trained PPO policies."""

from __future__ import annotations

from contextlib import contextmanager
from collections.abc import Iterator, Sequence
from pathlib import Path

import newton
import torch
import warp as wp
import yaml
from dexsim.engine.newton_physics.backend_registry import get_newton_backend
from newton_neural import Frames
from newton_neural.data import TrajectoryWriter
from newton_neural.models import NeRDBase
from newton_neural.solvers import same_duration

from embodichain.lab.gym.utils.registration import (
    discover_task_packages,
    execute_init_hooks,
)
from embodichain.lab.sim import SimulationManager
from embodichain.learning.rl.policy_evaluation.cli import _load_policy_state_dict
from embodichain.learning.rl.runtime import PolicyRuntime, build_gym_policy_runtime

from ._anymal import _FRAME_DT
from ._artifacts import runtime_info, write_report
from ._finetune import _LiveContacts
from ._qualification import _ALIGNMENT_ATOL, _HORIZONS, _Replay, _replay

__all__ = []

_STATE = ("joint_q", "joint_qd")
_POST_FAILURE_FRAMES = 6
_LEARNED_BRANCH_STEPS = 32
_NEAR_FAILURE_STEPS = 20


@contextmanager
def _runtime(
    config: Path, solver: str, device: torch.device, worlds: int, seed: int
) -> Iterator[PolicyRuntime]:
    torch.manual_seed(seed)
    runtime = build_gym_policy_runtime(
        yaml.safe_load(config.read_text()),
        config_dir=config.parent,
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
            or env.sim.physics.solver_type != solver
            or not same_duration(env.step_dt, _FRAME_DT)
        ):
            raise ValueError(f"Expected the 50 Hz {solver} ANYmal-C geometry benchmark")
        yield runtime
    finally:
        runtime.close()
        SimulationManager.flush_cleanup_queue()


def _first_failure(alive: torch.Tensor) -> torch.Tensor:
    step = torch.arange(alive.shape[0], device=alive.device)[:, None] + 1
    return torch.where(alive, alive.shape[0] + 1, step).amin(dim=0)


def _window(
    trajectory: _Replay, starts: torch.Tensor, steps: int
) -> tuple[Frames, torch.Tensor]:
    rows = torch.arange(starts.numel(), device=starts.device)
    initial = {
        "joint_q": trajectory.pose[starts, rows],
        "joint_qd": trajectory.velocity[starts, rows],
    }
    times = starts + torch.arange(steps, device=starts.device)[:, None]
    return initial, trajectory.targets[times, rows]


class _DexUniRecorder:
    """Label a fixed batch and reuse its native collision and trajectory buffers."""

    def __init__(
        self, runtime: PolicyRuntime, model: NeRDBase, writer: TrajectoryWriter
    ) -> None:
        self.backend = get_newton_backend(runtime.env.unwrapped.sim.get_world())
        self.live = _LiveContacts(self.backend.model, model)
        self.ground = runtime.env.unwrapped._ground_contacts
        self.writer = writer
        self.continues = False

    def write(
        self, states: Frames, controls: torch.Tensor, failure: torch.Tensor
    ) -> int:
        frames: dict[str, list[torch.Tensor]] = {
            name: [] for name in self.writer.signals
        }
        valid = []
        saturated = torch.zeros_like(self.live.exceeded)
        for i, target in enumerate(controls):
            state = {name: value[i] for name, value in states.items()}
            sample = state | self.live(state) | {"joint_target_q": target}
            saturated.logical_or_(
                (self.live.contact_count >= self.live.contacts.rigid_contact_max).any()
            )
            for name, value in sample.items():
                frames[name].append(value)
            valid.append(
                torch.isfinite(state["joint_q"]).all(dim=-1)
                & torch.isfinite(state["joint_qd"]).all(dim=-1)
                & (self.live.overflow == 0)
                & (i <= failure + _POST_FAILURE_FRAMES)
            )
        if bool(saturated):
            raise RuntimeError("The collision pipeline exceeded its recording capacity")
        valid = torch.stack(valid, dim=1)
        begins = torch.zeros_like(valid)
        begins[:, 0] = True
        self.writer.write(
            {name: torch.stack(values, dim=1) for name, values in frames.items()},
            begins,
            valid,
            continues=self.continues,
        )
        self.continues = True
        if int(self.ground.peak_count) >= self.ground.capacity:
            raise RuntimeError("ANYmal-C ground collision capacity was reached")
        return int(valid.sum())

    def branch(self, initial: Frames, controls: torch.Tensor) -> int:
        backend = self.backend
        binding = self.live.binding
        old_graph = backend.cfg.use_cuda_graph
        backend.cfg.use_cuda_graph = False
        try:
            with wp.ScopedStream(self.live.stream):
                native = backend.state_0
                binding.write_state(native, initial)
                newton.eval_fk(backend.model, native.joint_q, native.joint_qd, native)
                backend.clear_solver_state(sync_joint_state=True)
            states = {name: [value] for name, value in initial.items()}
            alive = torch.ones_like(initial["joint_q"][:, 0], dtype=torch.bool)
            survival = []
            for target in controls:
                with wp.ScopedStream(self.live.stream):
                    binding.write_control(backend.control, {"joint_target_q": target})
                    backend.step(dt=_FRAME_DT)
                    following = binding.read_state(backend.state_0)
                    for name, value in following.items():
                        states[name].append(value.clone())
                self.ground.sample(0.0)
                alive = alive & ~self.ground.illegal[:, 0]
                survival.append(alive)
            return self.write(
                {name: torch.stack(values) for name, values in states.items()},
                torch.cat((controls, controls[-1:])),
                _first_failure(torch.stack(survival)),
            )
        finally:
            backend.cfg.use_cuda_graph = old_graph


@torch.no_grad()
def record_ppo_dynamics(
    output: Path,
    *,
    reference_config: Path,
    source_config: Path,
    policies: Sequence[Path],
    checkpoint: Path,
    device: str,
    worlds: int,
    rounds: int,
    seed: int,
) -> None:
    """Label unchanged PPO target tapes and short branches around failure."""
    discover_task_packages()
    execute_init_hooks()
    device = torch.device(device)
    model = NeRDBase.load(checkpoint, device=device).eval()
    if model.frame_dt is None or not same_duration(model.frame_dt, _FRAME_DT):
        raise ValueError("PPO dynamics recording needs a 50 Hz ANYmal-C checkpoint")
    weights = [_load_policy_state_dict(policy) for policy in policies]
    generated = []
    with _runtime(source_config, "newton_neural", device, worlds, seed) as runtime:
        for i in range(rounds):
            policy_index = i % len(weights)
            runtime.policy.load_state_dict(weights[policy_index])
            runtime.policy.eval()
            replay = _replay(runtime, seed + i, None)
            generated.append((seed + i, policy_index, replay))
    report = {
        "robot": "anymal_c",
        "embodichain_physics_sha256": model.metadata["embodichain_physics_sha256"],
        "teacher_config": str(reference_config),
        "source_config": str(source_config),
        "source_policies": [str(policy) for policy in policies],
        "checkpoint": str(checkpoint),
        "worlds": worlds,
        "rounds": rounds,
        "seed": seed,
        "post_failure_frames": _POST_FAILURE_FRAMES,
        "runtime": runtime_info(device),
    }
    sampled = []
    horizon = _HORIZONS[-1]
    random = torch.Generator(device=device).manual_seed(seed)
    with (
        _runtime(reference_config, "dexuni", device, worlds, seed) as runtime,
        TrajectoryWriter(
            output / "data", model.signals, _FRAME_DT, generation=report
        ) as writer,
    ):
        recorder = _DexUniRecorder(runtime, model, writer)
        for run_seed, policy_index, learned in generated:
            dexuni = _replay(runtime, run_seed, learned.actions)
            alignment = max(
                float((dexuni.pose[0] - learned.pose[0]).abs().max()),
                float((dexuni.velocity[0] - learned.velocity[0]).abs().max()),
                float((dexuni.targets - learned.targets).abs().max()),
            )
            if alignment > _ALIGNMENT_ATOL:
                raise ValueError("The captured PPO tape did not match DexUni controls")
            failed = _first_failure(dexuni.alive)
            reference_frames = recorder.write(
                dict(zip(_STATE, (dexuni.pose, dexuni.velocity), strict=True)),
                torch.cat((dexuni.targets, dexuni.targets[-1:])),
                failed,
            )
            # Keep the source row identity across branches and rounds. A world
            # split then keeps every branch of that row on the same side.
            learned_start = torch.randint(
                4,
                horizon - _LEARNED_BRANCH_STEPS + 1,
                (worlds,),
                generator=random,
                device=device,
            )
            state, controls = _window(learned, learned_start, _LEARNED_BRANCH_STEPS)
            learned_frames = recorder.branch(state, controls)
            before_failure = (failed - 12).clamp(0, horizon - _NEAR_FAILURE_STEPS)
            state, controls = _window(dexuni, before_failure, _NEAR_FAILURE_STEPS)
            failure_frames = recorder.branch(state, controls)
            sampled.append(
                {
                    "seed": run_seed,
                    "policy": str(policies[policy_index]),
                    "failed_dexuni": int((~dexuni.alive[-1]).sum()),
                    "alignment_max_error": alignment,
                    "reset_replay_valid_frames": reference_frames,
                    "learned_state_branch_valid_frames": learned_frames,
                    "pre_failure_branch_valid_frames": failure_frames,
                }
            )
            print(sampled[-1], flush=True)
    write_report(output / "record.json", report | {"sampled": sampled})
