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

"""Qualify an ANYmal-C dynamics model against a frozen DexUni policy."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from dexsim.engine.newton_physics.backend_registry import get_newton_backend
from newton_neural.systems import SystemArticulation
import torch
import yaml

from embodichain.lab.gym.utils.registration import (
    discover_task_packages,
    execute_init_hooks,
)
from embodichain.lab.sim import SimulationManager
from embodichain.learning.rl.evaluation import (
    convert_policy_action_for_env,
    infer_policy_action,
)
from embodichain.learning.rl.policy_evaluation.cli import _load_policy_state_dict
from embodichain.learning.rl.runtime import PolicyRuntime, build_gym_policy_runtime

from ._artifacts import runtime_info, write_report
from ._evaluate import _TRACKING, evaluate_runtime

_HORIZONS = (1, 16, 32, 64)
_FAILURE_LIMIT = 0.05
_TRACKING_LIMIT = 1.10
_ALIGNMENT_ATOL = 1e-5


@dataclass
class _Replay:
    actions: torch.Tensor
    targets: torch.Tensor
    pose: torch.Tensor
    velocity: torch.Tensor
    contact: torch.Tensor
    tracking: torch.Tensor
    alive: torch.Tensor


def _replay(runtime: PolicyRuntime, seed: int, actions: torch.Tensor | None) -> _Replay:
    env = runtime.env.unwrapped
    device = runtime.device
    backend = get_newton_backend(env.sim.get_world())
    system = SystemArticulation.from_model(backend.model, control=("joint_target_q",))
    binding = system.bind(backend.model)
    env._replay_no_auto_reset = True
    obs, _ = runtime.env.reset(seed=seed)
    initial = binding.read_state(backend.state_0)
    pose = [initial["joint_q"].clone()]
    velocity = [initial["joint_qd"].clone()]
    applied_actions, targets, contacts, tracking, survival = [], [], [], [], []
    alive = torch.ones(env.num_envs, dtype=torch.bool, device=device)

    def capture_target() -> None:
        targets.append(binding.read_control(backend.control)["joint_target_q"].clone())

    env._record_dynamics_frame = capture_target
    try:
        for step in range(_HORIZONS[-1]):
            action = (
                infer_policy_action(
                    runtime.policy, obs, device=device, num_envs=env.num_envs
                )
                if actions is None
                else actions[step]
            )
            applied_actions.append(action.clone())
            obs, _, terminated, truncated, info = runtime.env.step(
                convert_policy_action_for_env(runtime.env, action)
            )
            alive &= ~(terminated | truncated)
            survival.append(alive.clone())
            state = binding.read_state(backend.state_0)
            pose.append(state["joint_q"].clone())
            velocity.append(state["joint_qd"].clone())
            contacts.append(env._ground_contacts.touching.clone())
            tracking.append(
                torch.stack([info["metrics"][name] for name in _TRACKING], dim=-1)
            )
    finally:
        env._record_dynamics_frame = None
        env._replay_no_auto_reset = False
    return _Replay(
        *(
            torch.stack(values)
            for values in (
                applied_actions,
                targets,
                pose,
                velocity,
                contacts,
                tracking,
                survival,
            )
        )
    )


def _tracking_ratios(
    reference: Sequence[float], candidate: Sequence[float]
) -> dict[str, float]:
    return {
        name: candidate_value / max(reference_value, 1e-8)
        for name, reference_value, candidate_value in zip(
            _TRACKING, reference, candidate, strict=True
        )
    }


def _compare_replays(reference: _Replay, neural: _Replay) -> dict:
    # Compare state and tracking while both rows are active. Failures are
    # counted independently, so an unstable rollout cannot hide behind masking.
    alive = reference.alive & neural.alive
    ratios = (
        _tracking_ratios(
            reference.tracking[alive].mean(0).tolist(),
            neural.tracking[alive].mean(0).tolist(),
        )
        if bool(alive.any())
        else {}
    )
    initial_error = max(
        float((reference.pose[0] - neural.pose[0]).abs().max()),
        float((reference.velocity[0] - neural.velocity[0]).abs().max()),
    )
    target_error = float((reference.targets - neural.targets).abs().max())
    failures = {
        name: 1.0 - float(run.alive[-1].float().mean())
        for name, run in (("dexuni", reference), ("newton_neural", neural))
    }
    horizons = {}
    for step in _HORIZONS:
        keep = alive[step - 1]
        if not bool(keep.any()):
            horizons[step] = {"surviving_pairs": 0}
            continue
        a, b = reference.pose[step, keep], neural.pose[step, keep]
        qdot = (a[:, 3:7] * b[:, 3:7]).sum(-1).abs().clamp(max=1.0)
        horizons[step] = {
            "surviving_pairs": int(keep.sum()),
            "base_height_mae_m": float((a[:, 2] - b[:, 2]).abs().mean()),
            "base_xy_velocity_error_m_s": float(
                (reference.velocity[step, keep, :2] - neural.velocity[step, keep, :2])
                .norm(dim=-1)
                .mean()
            ),
            "base_rotation_error_degrees": float(
                torch.rad2deg(2.0 * torch.acos(qdot)).mean()
            ),
            "foot_contact_disagreement": float(
                (reference.contact[step - 1, keep] ^ neural.contact[step - 1, keep])
                .float()
                .mean()
            ),
        }
    return {
        "passed": (
            initial_error <= _ALIGNMENT_ATOL
            and target_error <= _ALIGNMENT_ATOL
            and failures["newton_neural"] - failures["dexuni"] <= _FAILURE_LIMIT
            and bool(ratios)
            and max(ratios.values()) <= _TRACKING_LIMIT
        ),
        "initial_state_max_error": initial_error,
        "applied_target_max_error_rad": target_error,
        "failure_rate": failures,
        "tracking_error_ratios": ratios,
        "horizons": horizons,
    }


@torch.no_grad()
def capture_ppo_replay(
    output: Path,
    *,
    config_path: Path,
    policy: Path,
    device: str,
    worlds: int,
    seed: int,
) -> None:
    """Freeze actions and applied targets from an already trained neural PPO policy."""
    discover_task_packages()
    execute_init_hooks()
    device = torch.device(device)
    torch.manual_seed(seed)
    runtime = build_gym_policy_runtime(
        yaml.safe_load(config_path.read_text()),
        config_dir=config_path.parent,
        device=device,
        num_envs=worlds,
        headless=True,
        renderer="no-render",
        gpu_id=device.index or 0,
        seed=seed,
    )
    try:
        if (
            runtime.env_id != "ANYmalCFlatNeuralBench-v1"
            or runtime.env.unwrapped.sim.physics.solver_type != "newton_neural"
        ):
            raise ValueError("PPO replay capture requires the neural benchmark config")
        runtime.policy.load_state_dict(_load_policy_state_dict(policy))
        runtime.policy.eval()
        replay = _replay(runtime, seed, None)
        pending = output.with_suffix(".pending.pt")
        torch.save(
            {
                "seed": seed,
                "policy": str(policy),
                "config": str(config_path),
                "actions": replay.actions.cpu(),
                "targets": replay.targets.cpu(),
                "initial_pose": replay.pose[0].cpu(),
                "initial_velocity": replay.velocity[0].cpu(),
            },
            pending,
        )
        pending.replace(output)
    finally:
        runtime.close()
        SimulationManager.flush_cleanup_queue()


def _compare_ppo_replay(reference: _Replay, neural: _Replay, tape: dict) -> dict:
    results = _compare_replays(reference, neural)
    initial_error = max(
        float((reference.pose[0] - tape["initial_pose"]).abs().max()),
        float((reference.velocity[0] - tape["initial_velocity"]).abs().max()),
    )
    target_error = float((reference.targets - tape["targets"]).abs().max())
    failures = results["failure_rate"]
    failure_difference = abs(failures["newton_neural"] - failures["dexuni"])
    # PPO actions can legitimately cause a fall in DexUni. The same margin
    # also applies when the learned dynamics miss those reference failures.
    results["passed"] &= (
        max(initial_error, target_error) <= _ALIGNMENT_ATOL
        and failure_difference <= _FAILURE_LIMIT
    )
    return results | {
        "seed": tape["seed"],
        "policy": tape["policy"],
        "source_config": tape["config"],
        "source_initial_state_max_error": initial_error,
        "source_applied_target_max_error_rad": target_error,
        "absolute_failure_rate_delta": failure_difference,
        "row_failure_disagreement": float(
            (reference.alive[-1] != neural.alive[-1]).float().mean()
        ),
    }


@torch.no_grad()
def qualify(
    output: Path,
    *,
    reference_config: Path,
    neural_config: Path,
    teacher: Path,
    device: str,
    worlds: int,
    episodes: int,
    seed: int,
    ppo_replays: Sequence[Path] = (),
) -> None:
    discover_task_packages()
    execute_init_hooks()
    device = torch.device(device)
    state_dict = _load_policy_state_dict(teacher)
    tapes = {
        path: torch.load(path, map_location=device, weights_only=True)
        for path in ppo_replays
    }
    for path, tape in tapes.items():
        if tape["actions"].ndim != 3 or tape["actions"].shape[:2] != (
            _HORIZONS[-1],
            worlds,
        ):
            raise ValueError(
                f"Expected a 64-step PPO replay with {worlds} rows in {path}"
            )
    replays = {}
    ppo_runs = {path: {} for path in tapes}
    cross = {}
    bounds_by_solver = {}
    for solver, path in (
        ("dexuni", reference_config),
        ("newton_neural", neural_config),
    ):
        config = yaml.safe_load(path.read_text())
        torch.manual_seed(seed)
        runtime = build_gym_policy_runtime(
            config,
            config_dir=path.parent,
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
            ):
                raise ValueError(f"Expected the {solver} ANYmal-C geometry benchmark")
            term = runtime.gym_config["env"]["actions"]["joint_position"]
            bounds_by_solver[solver] = term["params"].get("normalized_bounds")
            if bounds_by_solver[solver] != bounds_by_solver["dexuni"]:
                raise ValueError("Paired rollouts require identical action bounds")
            runtime.policy.load_state_dict(state_dict)
            runtime.policy.eval()
            actions = None if solver == "dexuni" else replays["dexuni"].actions
            replays[solver] = _replay(runtime, seed, actions)
            cross[solver] = evaluate_runtime(runtime, episodes=episodes, seed=seed)
            for path, tape in tapes.items():
                ppo_runs[path][solver] = _replay(runtime, tape["seed"], tape["actions"])
        finally:
            runtime.close()
            SimulationManager.flush_cleanup_queue()

    replay = _compare_replays(replays["dexuni"], replays["newton_neural"])
    ppo = {
        str(path): _compare_ppo_replay(
            ppo_runs[path]["dexuni"], ppo_runs[path]["newton_neural"], tape
        )
        for path, tape in tapes.items()
    }
    replay_passed = replay["passed"] and all(run["passed"] for run in ppo.values())
    ratios = _tracking_ratios(
        [cross["dexuni"][name] for name in _TRACKING],
        [cross["newton_neural"][name] for name in _TRACKING],
    )
    failure_delta = (
        cross["newton_neural"]["failure_rate"] - cross["dexuni"]["failure_rate"]
    )
    evaluation_passed = (
        cross["dexuni"]["failure_rate"] <= _FAILURE_LIMIT
        and failure_delta <= _FAILURE_LIMIT
        and max(ratios.values()) <= _TRACKING_LIMIT
    )
    write_report(
        output,
        {
            "qualified": replay_passed and evaluation_passed,
            "same_action_replay_passed": replay_passed,
            "replay": replay,
            "ppo_replays": ppo,
            "cross_evaluation": {
                "passed": evaluation_passed,
                "tracking_error_ratios": ratios,
                "failure_rate_delta": failure_delta,
                **cross,
            },
            "tracking_ratio_limit": _TRACKING_LIMIT,
            "failure_rate_delta_limit": _FAILURE_LIMIT,
            "worlds": worlds,
            "episodes_per_solver": episodes,
            "seed": seed,
            "teacher_policy": str(teacher),
            "normalized_bounds": bounds_by_solver["dexuni"],
            "reference_config": str(reference_config),
            "neural_config": str(neural_config),
            "runtime": runtime_info(device),
        },
    )
