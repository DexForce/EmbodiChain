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
"""Shared physical collector for streaming ODS and synchronous batch DAgger."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import time
from typing import Any, Callable

import psutil
import torch
import yaml

from embodichain.data_pipeline.engine import (
    LabelledGroup,
    OnlineDataEngine,
    OnlineDataEngineCfg,
)
from embodichain.learning.il import dagger_actions

from ._nominal import INSTRUCTION
from ._placement import PhysicalTrace, Placement, Policy, rgb_array
from ._policy import init
from ._producer import RGB, STATE
from ._reactive_expert import ReactiveStackExpert
from ._stages import summarize
from ._study_data import Episode, read_group, write_group
from ._study_gpu import validate_visible_device
from ._study_protocol import (
    CONTROLS,
    WIDTH,
    digest,
    journal,
    read,
    schedule,
    snapshot_step,
    write,
)

__all__ = ["configure", "make_engine", "fill", "create_env", "rollout", "collect_group"]


def _phases(directory: Path, generation: int, episodes: list[Episode]) -> None:
    labels = torch.full((WIDTH, CONTROLS), -1, dtype=torch.int8)
    for lane, (meta, values) in enumerate(episodes):
        labels[lane, meta["begin"] : meta["end"]] = values["phase"]
    torch.save(labels, directory / f"phases_{generation}.pt")


def _canonical_zeros(value: torch.Tensor) -> torch.Tensor:
    """Give numerically equal signed zeros one representation before archiving."""
    return torch.where(value == 0, torch.zeros_like(value), value)


class BoundedPolicy(Policy):
    """Use the evaluated first-action convention and physical request bounds."""

    def __init__(self, spec: dict[str, Any]) -> None:
        super().__init__(spec)
        self.snapshot = spec

    def action(
        self, obs: dict[str, Any], tick: int, *, origin: int = 0
    ) -> torch.Tensor:
        result = super().action(obs, tick, origin=origin).clone()
        for block, bound in [(slice(0, 3), 0.048), (slice(3, 6), 0.24)]:
            value = result[:, block]
            result[:, block] = value * (
                bound / value.norm(dim=-1, keepdim=True).clamp_min(bound)
            )
        return result


def configure(root: Path, seed: int, arm: str) -> Path:
    """Bind an existing flat physical task to one experiment collector."""
    protocol = read(root / "protocol.json")
    directory = root / str(seed) / arm
    directory.mkdir(parents=True, exist_ok=True)
    mapping = yaml.safe_load(Path(__file__).with_name("task.yaml").read_text())
    mapping["robot"]["fpath"] = protocol["panda_urdf"]
    mapping.update(num_envs=WIDTH, seed=0, device="cuda:0", gpu_id=0)
    mapping["env"]["extensions"] = {
        "stack_ods": {
            "root": str(root),
            "seed": seed,
            "arm": arm,
            "output": str(directory),
            "query_period": 1,
            "controls": CONTROLS,
            "stable_controls": 20,
            "grasp_consecutive_controls": 5,
        }
    }
    path = directory / "producer.yaml"
    path.write_text(yaml.safe_dump(mapping))
    return path


def make_engine(path: Path) -> OnlineDataEngine:
    """Keep the public ODS group publication and successful-draw contracts."""
    return OnlineDataEngine(
        OnlineDataEngineCfg(
            gym_config_path=str(path),
            state_dim=9,
            action_dim=7,
            buffer_size=20,
            max_episode_steps=CONTROLS,
            camera_color_channels=3,
            refill_policy="manual",
            group_min_draws=192,
            include_provenance=True,
            action_semantics="policy_request",
            action_contracts=("eef_pose.relative_substep_dls@1", "gripper.parallel@1"),
            labelled_group_runner="examples.learning.act.stack_cube._study_collect:fill",
            initialization_timeout=900,
            shutdown_timeout=45,
        )
    )


def create_env(path: Path) -> Any:
    """Create the same native environment without constructing an ODS engine."""
    os.environ["EMBODICHAIN_SIM_EXIT_PROCESS"] = "0"
    from embodichain.lab.gym.envs import EmbodiedEnv
    from embodichain.lab.gym.utils.gym_utils import config_to_cfg, get_manager_modules
    from embodichain.lab.gym.utils.registration import (
        discover_task_packages,
        execute_init_hooks,
    )

    discover_task_packages()
    execute_init_hooks()
    mapping = yaml.safe_load(path.read_text())
    cfg = config_to_cfg(
        mapping,
        manager_modules=[*get_manager_modules(), __package__ + "._terms"],
        source_path=str(path),
    )
    cfg.ignore_terminations = True
    env = EmbodiedEnv(cfg)
    env._replay_no_auto_reset = True
    return env


@torch.no_grad()
def rollout(
    env: Any,
    rows: list[dict[str, Any]],
    spec: dict[str, Any],
    student: BoundedPolicy | None,
    should_stop: Callable[[], bool],
    *,
    record_images: bool = True,
) -> tuple[list[bool], list[dict[Any, torch.Tensor]]]:
    """Record current expert labels before executing the real student or expert."""
    obj = env.unwrapped
    obj.cfg.ignore_terminations = True
    obj.event_manager.get_functor_cfg("requests").func.set_requests(rows)
    observation, _ = env.reset(seed=rows[0]["seed"], options={"save_data": False})
    trace = PhysicalTrace(env, observation, 20)
    expert = ReactiveStackExpert(env)
    tracker = Placement(trace, spec)
    held = torch.zeros(WIDTH, dtype=torch.bool, device=obj.device)
    released = held.clone()
    active = torch.ones_like(held)
    beta = (
        max(0.0, 0.5 * (1 - student.snapshot["step"] / spec["beta_end_update"]))
        if student is not None
        else 1.0
    )
    generator = torch.Generator(device=obj.device).manual_seed(
        spec["seed"] + rows[0]["seed"]
    )
    arrays: dict[Any, torch.Tensor] = {}
    for tick in range(CONTROLS):
        if should_stop():
            return [False] * WIDTH, []
        obs = trace.obs
        target, phase, available, _ = expert.query()
        active &= torch.as_tensor(available, device=obj.device)
        if student is None:
            ready, _ = tracker.grasp(obs)
            held |= ready
            released |= held & (target[:, 6] > 0)
            phase = torch.where(released, 2, held.long()).cpu()
            executed, labels = target, target
            expert_control = active.clone()
        else:
            proposed = student.action(obs, tick)
            takeover = (
                torch.rand(WIDTH, device=obj.device, generator=generator) < beta
            ) & active
            decision = dagger_actions(
                proposed,
                target,
                takeover=takeover,
                expert_available=active,
                relabel_all=True,
            )
            executed, labels, expert_control = (
                decision.executed,
                decision.target,
                takeover,
            )
        executed = executed.clone()
        executed[~active] = 0
        executed[~active, 6] = 1
        values = {
            STATE: obs["robot"]["eef_state"].cpu(),
            "actions": labels.cpu(),
            "queried_actions": target.cpu(),
            "executed_actions": executed.cpu(),
            "phase": torch.as_tensor(phase, dtype=torch.int8),
            "label_valid": active.cpu(),
            "expert_control": expert_control.cpu(),
        }
        if record_images:
            values.update(
                {
                    key: rgb_array(obs, camera).cpu()
                    for key, camera in zip(RGB, ("front", "wrist"), strict=True)
                }
            )
        for key, value in values.items():
            if value.is_floating_point():
                value = _canonical_zeros(value)
            if key not in arrays:
                arrays[key] = torch.empty(
                    (WIDTH, CONTROLS, *value.shape[1:]), dtype=value.dtype
                )
            arrays[key][:, tick].copy_(value)
        trace.step(executed)
    native = torch.stack(trace.rows).cpu().transpose(0, 1).contiguous()
    arrays["native_trace"] = native
    flags = summarize(native.transpose(0, 1))["final_stable"]
    result = []
    for lane in range(WIDTH):
        valid = arrays["label_valid"][lane].nonzero().flatten()
        if not len(valid):
            result.append({})
            continue
        assert valid.tolist() == list(range(int(valid[0]), int(valid[-1]) + 1))
        begin, end = int(valid[0]), int(valid[-1]) + 1
        data = {key: value[lane, begin:end].clone() for key, value in arrays.items()}
        data["ods_frame_index"] = torch.arange(begin, end)
        result.append(data)
    return flags, result


def collect_group(
    env: Any,
    generation: int,
    should_stop: Callable[[], bool],
    *,
    implicit_captures: int,
) -> list[Episode] | None:
    """Collect or copy one predeclared group, durably preserving every valid label."""
    torch.set_float32_matmul_precision("highest")
    obj = env.unwrapped
    spec = dict(obj.cfg.extensions["stack_ods"])
    root, directory = Path(spec["root"]), Path(spec["output"])
    protocol = read(root / "protocol.json")
    spec["beta_end_update"] = protocol["beta_end_update"]
    initial = root / str(spec["seed"]) / "initial"
    for _ in range(2 - implicit_captures):
        obj.get_obs()
    obj._replay_no_auto_reset = True
    borrowed = generation == 1 and spec["arm"] != "initial"
    old_buffer, old_record = obj.rollout_buffer, obj._record_raw_actions
    obj.rollout_buffer, obj._record_raw_actions = None, False
    try:
        if borrowed:
            episodes = read_group(initial, 1)
            obj._study_cursors = read(initial / "collection_cursors.json")
            write(directory / "collection_cursors.json", obj._study_cursors)
            write_group(directory, generation, episodes)
            _phases(directory, generation, episodes)
            return episodes
        kinds = (
            ["nominal"] if spec["arm"] == "initial" else schedule(protocol, spec["arm"])
        )
        if generation > len(kinds):
            raise RuntimeError(
                "Producer requested beyond its frozen acquisition budget"
            )
        kind = kinds[generation - 1]
        if not hasattr(obj, "_study_cursors"):
            obj._study_cursors = {
                "nominal": 0 if spec["arm"] == "initial" else WIDTH,
                "student_labels": 0,
            }
        name = "nominal" if kind == "nominal" else "corrective"
        requests = read(root / "manifests" / f"{spec['seed']}_{name}.json")["requests"]
        student = None
        version = None
        if kind == "student_labels":
            epoch = snapshot_step(protocol, spec["arm"], generation)
            weights = directory / f"ck{epoch}/weights.pt"
            start = time.monotonic()
            while not (weights.parent / "checkpoint.json").exists():
                if should_stop():
                    return None
                if time.monotonic() - start > 900:
                    raise TimeoutError(
                        "The matched collection-policy epoch was not published"
                    )
                time.sleep(0.1)
            checkpoint = read(weights.parent / "checkpoint.json")
            version = checkpoint["sha256"]
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                student = BoundedPolicy(
                    {
                        **spec,
                        "step": epoch,
                        "checkpoint": str(weights),
                        "checkpoint_sha256": version,
                        "norm": str(initial / "norm_stats.json"),
                        "norm_sha256": checkpoint["stats_sha256"],
                    }
                )
        accepted: list[Episode] = []
        for _ in range(100):
            if len(accepted) >= WIDTH:
                break
            cursor = obj._study_cursors[kind]
            rows = requests[cursor : cursor + WIDTH]
            if len(rows) != WIDTH:
                raise RuntimeError(
                    "Frozen per-kind training request candidates exhausted"
                )
            obj._study_cursors[kind] += WIDTH
            outcomes, data = rollout(env, rows, spec, student, should_stop)
            if should_stop():
                return None
            retained = 0
            for request, outcome, values in zip(rows, outcomes, data, strict=True):
                if len(accepted) == WIDTH:
                    break
                if not values or (kind == "nominal" and not outcome):
                    continue
                ticks = values["ods_frame_index"]
                meta = {
                    "request_id": request["request_id"],
                    "source": kind,
                    "policy": version,
                    "policy_snapshot_step": (
                        student.snapshot["step"] if student else None
                    ),
                    "success": bool(outcome),
                    "begin": int(ticks[0]),
                    "end": int(ticks[-1]) + 1,
                    "episode_id": (generation - 1) * WIDTH + len(accepted),
                    "supervision_horizon": 20 if kind == "nominal" else 1,
                }
                accepted.append((meta, values))
                retained += 1
            journal(
                directory / "attempts.jsonl",
                {
                    "generation": generation,
                    "kind": kind,
                    "requests": [row["request_id"] for row in rows],
                    "accepted": retained,
                    "policy": version,
                },
            )
        if len(accepted) != WIDTH:
            raise RuntimeError(
                "A group could not be filled within its bounded attempts"
            )
        write_group(directory, generation, accepted)
        _phases(directory, generation, accepted)
        write(directory / "collection_cursors.json", obj._study_cursors)
        return accepted
    finally:
        obj.rollout_buffer, obj._record_raw_actions = old_buffer, old_record


@torch.no_grad()
def fill(
    env: Any, *, buffer: Any, generation: int, should_stop: Callable[[], bool]
) -> LabelledGroup | None:
    """Write expert targets into ODS only after a lossless archive is complete."""
    episodes = collect_group(env, generation, should_stop, implicit_captures=1)
    if episodes is None:
        return None
    buffer["valid"].zero_()
    buffer["continuity_id"].fill_(-1)
    phases = torch.full((WIDTH, CONTROLS), -1, dtype=torch.int8)
    for lane, (meta, values) in enumerate(episodes):
        begin, end = meta["begin"], meta["end"]
        for key in (*RGB, STATE, "actions"):
            buffer[key][lane, begin:end].view(torch.uint8).copy_(
                values[key].contiguous().view(torch.uint8)
            )
        buffer["valid"][lane, begin:end] = True
        buffer["continuity_id"][lane, begin:end] = lane
        phases[lane, begin:end] = values["phase"]
    return LabelledGroup(
        tuple(meta["end"] for meta, _ in episodes),
        tuple(meta["success"] for meta, _ in episodes),
        INSTRUCTION,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--owner-pid", type=int, required=True)
    args = parser.parse_args()
    mapping = yaml.safe_load(args.config.read_text())
    spec = mapping["env"]["extensions"]["stack_ods"]
    root, directory = Path(spec["root"]), Path(spec["output"])
    validate_visible_device(read(root / "protocol.json"))
    owner_time = psutil.Process(args.owner_pid).create_time()

    def stop() -> bool:
        if (directory / "producer_stop.json").exists():
            return True
        try:
            process = psutil.Process(args.owner_pid)
            return (
                not process.is_running()
                or process.create_time() != owner_time
                or process.status() == psutil.STATUS_ZOMBIE
            )
        except psutil.NoSuchProcess:
            return True

    init(0)
    torch.set_float32_matmul_precision("highest")
    env = create_env(args.config)
    generation = 0
    try:
        while not stop():
            request = directory / "producer_request.json"
            if request.exists():
                expected = read(request)["generation"]
                if expected == generation + 1:
                    result = collect_group(env, expected, stop, implicit_captures=0)
                    if result is None:
                        break
                    generation = expected
                    write(directory / "producer_ready.json", {"generation": generation})
            time.sleep(0.05)
    finally:
        env.close(exit_process=False)
        write(
            directory / "producer_exit.json",
            {"completed_generations": generation, "unix": time.time()},
        )


if __name__ == "__main__":
    main()
