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

"""Measure a verified Task Program with one final rigid-object position target."""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

from _grasp_evidence import _validated_grasp
from inspect_task import _inspect, _newton_config
from run_trials import _solver_path, _write

if TYPE_CHECKING:
    from embodichain.lab.sim.atomic_skills.bindings import EndpointBinding, SkillBinding


# Branch zero is the nominal plan. The adapter requests two unseen branches.
_SAMPLING_COUNT = 3


def _check_planning(episode: dict[str, Any]) -> None:
    if any(episode["truncated"]):
        raise RuntimeError("Truncated episode. Check episode.json.")
    # A failed plan can still send a final stop command through env.step().
    for segment in episode["segments"]:
        if segment["success"]:
            continue
        runtime = segment["metadata"].get("runtime") or {}
        # Parallel barriers store the event stream on each branch.
        for result in (runtime, *runtime.get("branches", {}).values()):
            # An exception during call preparation can leave the event stream empty.
            if any(f.get("phase") == "preparation" for f in result.get("failures", ())):
                raise RuntimeError(
                    f"Preparation failed in {segment['name']}. Check episode.json."
                )
            if any(
                event.get("kind") == "skill_planning_failed"
                or event.get("failure_code") == "planning_failed"
                for event in result.get("events", ())
            ):
                raise RuntimeError(
                    f"Planning failed in {segment['name']}. Check episode.json."
                )


def _grasp_endpoint(
    binding: SkillBinding, name: str | None = None, control_part: str | None = None
) -> EndpointBinding:
    """Match the executing arm, a named slot, or the sole bound hand."""
    hands = [ep for ep in binding.endpoints if ep.endpoint_id == "grasp"]
    if control_part is not None:
        # The planner can swap the arms assigned to a pair of sampling roles.
        hands = [
            ep
            for ep in hands
            if binding.endpoint(ep.slot_id, "motion").target.target_id == control_part
        ]
    elif len(hands) != 1:
        hands = [ep for ep in hands if ep.slot_id == name]
    if len(hands) != 1:
        raise ValueError(
            f"Cannot identify a unique grasp endpoint for {name!r} on {control_part!r}"
        )
    return hands[0]


def _recorded_pick(request, plan, endpoint: EndpointBinding) -> dict:
    """Freeze the source and the actual recorded joint commands for this Pick."""
    metadata = plan.diagnostics.metadata
    if plan.diagnostics.backend != "external_nominal" or not metadata.get(
        "prototype_sha256"
    ):
        raise ValueError("Missing recorded Pick provenance")
    identity = {
        key: metadata[key]
        for key in (
            "source_id",
            "source_revision",
            "unit_id",
            "authority",
            "gripper_mode",
            "prototype_sha256",
        )
    }
    hand = endpoint.target
    identity["hand"] = hand.target_id
    identity["entity_id"] = getattr(
        getattr(request.goal, "semantics", None), "entity_id", None
    )
    if identity["authority"] == "qpos":
        motion = request.binding.endpoint(endpoint.slot_id, "motion").target
        joints = [*motion.joint_ids, *hand.joint_ids]
        trajectory = plan.joint_trajectory
        digest = hashlib.sha256()
        for tensor in (trajectory.positions[:, :, joints], trajectory.dt):
            digest.update(tensor.detach().cpu().numpy().tobytes())
        identity["command_sha256"] = digest.hexdigest()
    return identity


def _refined_grasp(request, plan, report: dict, endpoint: EndpointBinding) -> dict:
    """Read the selected anchor and paired closing target from the final Pick."""
    import torch

    index = report["candidate_index"]
    held = plan.expected_effects.held_object_updates[endpoint.task_state_key]
    if held is None or type(index) is not int or index < 0:
        raise ValueError("Missing refined Pick candidate or held-object transform")
    pose = held.object_to_eef
    close = held.grasp_qpos
    if close is None:
        # Recorded fingers retain the closed command through the last lift sample.
        close = plan.joint_trajectory.positions[:, -1, list(endpoint.target.joint_ids)]
    if (
        pose.shape != (1, 4, 4)
        or close.shape != (1, len(endpoint.target.joint_ids))
        or not close.numel()
        or not torch.isfinite(pose).all()
        or not torch.isfinite(close).all()
    ):
        raise ValueError("Invalid refined Pick pose or closing command")
    return {
        "skill": request.skill_id,
        "endpoint": endpoint.endpoint_id,
        "entity_id": request.goal.semantics.entity_id,
        "hand": endpoint.target.target_id,
        "label": f"{report.get('label_key', 'mesh')}:{report.get('label_id', index)}:None",
        "candidate_index": index,
        "pose": pose[0].tolist(),
        "close_qpos": close[0].tolist(),
    }


def _record_grasps(selected: list[dict], recorded: list[dict], branch: int, seed: int):
    """Observe the final label choice, changing only grasp sampling for holdouts."""
    from embodichain.lab.sim.affordance.sampling import (
        AffordanceSamplingContext,
        _row_sample,
    )
    from embodichain.lab.sim.atomic_skills.engine import AtomicSkillEngine
    from embodichain.lab.sim.atomic_skills._grasp_selection import (
        SAMPLED_GRASP_SKILLS,
        _grasp_label_inputs,
    )

    original = AtomicSkillEngine._plan_request

    def plan(engine, request, context=None, **kwargs):
        if request.skill_id not in SAMPLED_GRASP_SKILLS:
            return original(engine, request, context, **kwargs)
        source = kwargs.get("nominal_source")
        current = context if context is not None else engine.initial_context()
        if source is not None:
            sampled = (
                getattr(source, "refinement", None) is not None
                and request.goal.grasp_xpos is None
                and request.skill_options.fixed_object_to_eef is None
            )
        else:
            sampled = any(
                _grasp_label_inputs(
                    request,
                    engine.grasp_pose_generators,
                    current,
                    require_all_hands=False,
                    handover_from_held=False,
                )
            )
        if not sampled and source is None:
            return original(engine, request, context, **kwargs)
        if branch and sampled:
            stream = current.affordance_sampling or AffordanceSamplingContext(seed=seed)
            current = replace(
                current,
                affordance_sampling=replace(
                    stream,
                    count=_SAMPLING_COUNT,
                    branch_override=branch,
                    branch_overrides=None,
                ),
            )
        result = original(engine, request, current, **kwargs)
        if not result.plan_success.any():
            # Preserve the planner's own failure code in the runtime events.
            return result
        if source is not None:
            endpoint = _grasp_endpoint(request.binding)
            identity = _recorded_pick(request, result, endpoint)
            report = result.diagnostics.metadata.get("refinement") or {}
            origin = report.get("anchor_origin")
            if sampled and origin != "affordance_mesh":
                raise ValueError(
                    "Missing sampled refinement evidence for external Pick"
                )
            if report:
                identity["anchor_origin"] = origin
                grasp = _refined_grasp(request, result, report, endpoint)
                if origin == "affordance_mesh":
                    selected.append(grasp)
                else:
                    identity["fixed_grasp"] = grasp
            recorded.append(identity)
            return result
        before = len(selected)
        samples = result.diagnostics.metadata.get("affordance_sample") or {}
        for name, sample in samples.items():
            if isinstance(sample, dict) and "label_keys" in sample:
                row = _row_sample(sample, 0, 1)
                endpoint = _grasp_endpoint(
                    request.binding, name, row.get("control_parts")
                )
                selected.append(
                    dict(
                        skill=request.skill_id,
                        endpoint=name,
                        entity_id=request.goal.semantics.entity_id,
                        hand=endpoint.target.target_id,
                        **_validated_grasp(row),
                    )
                )
        if len(selected) == before:
            raise ValueError(f"Missing physical grasp selection for {request.skill_id}")
        return result

    return patch.object(AtomicSkillEngine, "_plan_request", plan)


def _trial(directory: Path) -> dict[str, Any] | None:
    request = json.loads((directory / "request.json").read_text())
    case = request["case"]
    if request.get("resample"):
        _write(
            directory / "holdouts.json",
            [{"case": f"{case}#branch-{i}"} for i in range(1, _SAMPLING_COUNT)],
        )
        return None

    import torch

    from embodichain.lab.gym.envs.demo import execute_demo_episode
    from embodichain.lab.gym.envs.task_program._grasp_preparation import (
        _prepare_program_grasps,
    )
    from embodichain.lab.gym.utils.gym_utils import config_to_cfg
    from embodichain.lab.gym.utils.registration import make
    from embodichain.lab.task_program.compiler.program import (
        CompiledObjectNearTargetValidator,
    )
    from embodichain.lab.task_program.semantics.calls import SemanticPose

    deployment, marker, suffix = case.rpartition("#branch-")
    branch = int(suffix) if marker else 0
    info = _inspect(deployment if marker else case)
    _write(directory / "task.json", info)
    if info["execution"] != "expert" or info["effect_assurance"] != "verified":
        raise ValueError("This adapter requires verified expert execution.")
    path = Path(info["components"]["deployment"])
    data, env_owner_dir = _newton_config(path)
    # Let Gym select the renderer from the deployment's enabled sensors.
    data["headless"] = True
    cfg = config_to_cfg(data, source_path=path)
    cfg.__env_owner_dir__ = env_owner_dir
    if cfg.num_envs != 1:
        raise ValueError("Use a single-environment deployment.")
    cfg.dataset = None
    cfg.filter_dataset_saving = True
    cfg.record_trajectory = cfg.init_rollout_buffer = False
    if cfg.seed is None:
        cfg.seed = 7
    physics = cfg.sim_cfg.physics_cfg
    changes = request["overrides"]
    steps = changes.get("num_substeps", physics.num_substeps)
    if set(changes) - {"num_substeps"} or type(steps) is not int or steps <= 0:
        raise ValueError("Only a positive integer num_substeps is supported.")
    physics.num_substeps = steps
    env = make(info["environment_id"], cfg=cfg)
    try:
        env.reset(seed=cfg.seed, options={"save_data": False})
        _solver_path(env.sim.spawn_result.get_solver_diagnostics(include_options=True))
        if request.get("preflight"):
            from collision_check import _inspect_scene

            _inspect_scene(env.sim, directory, list(info["components"].values()))
            return None
        adapter = env.task_program_adapter
        program = adapter.compile(cfg.task_program)
        goals = [
            check
            for check in tuple(program.iter_segments())[-1].validators
            if isinstance(check, CompiledObjectNearTargetValidator)
        ]
        if len(goals) != 1 or not isinstance(goals[0].target_pose, SemanticPose):
            raise ValueError(
                "Need exactly one world-frame object_near_target final validator."
            )
        goal = goals[0]
        uid = info["rigid_bindings"][goal.object.entity_id]
        obj = env.sim.get_rigid_object(uid)
        digest = hashlib.sha256(f"{cfg.seed}:{info['program_fingerprint']}".encode())
        for owner in info["components"].values():
            digest.update(Path(owner).read_bytes())
        prepared = False
        for _, _, label in _prepare_program_grasps(
            adapter.assemble_runtime(program.integration),
            program,
            nominal_sources=adapter.configured_nominal_sources,
        ):
            prepared = True
            digest.update(label.read_bytes())
        positions = [obj.get_local_pose()[0, :3].clone()]

        def observe(*_: object) -> None:
            positions.append(obj.get_local_pose()[0, :3].clone())

        start = perf_counter()
        selected = []
        recorded = []
        with _record_grasps(selected, recorded, branch, cfg.seed):
            episode = execute_demo_episode(env, step_observer=observe)
        trace = torch.stack(positions).cpu()
        duration = perf_counter() - start
        metadata = episode.to_metadata()
        _write(directory / "episode.json", metadata)
        diagnostics = env.sim.spawn_result.get_solver_diagnostics(include_options=True)
        _write(directory / "solver_diagnostics.json", diagnostics)
        _check_planning(metadata)
        if (branch or (prepared and not recorded)) and not selected:
            raise ValueError("Missing selected grasp evidence for this program")
        if recorded:
            digest.update(json.dumps(recorded, sort_keys=True).encode())
        identity = None
        if selected:
            identity = json.dumps(
                [
                    (
                        g["skill"],
                        g["endpoint"],
                        g["entity_id"],
                        g["hand"],
                        g["label"],
                        g.get("candidate_index"),
                    )
                    for g in selected
                ]
            )
            digest.update(identity.encode())
        if len(trace) < 2 or not torch.isfinite(trace).all():
            raise RuntimeError("No finite physical trajectory. Check episode.json.")
        if not diagnostics or diagnostics["num_substeps"] != steps:
            raise RuntimeError("DexUni did not confirm the requested substeps.")
        error = float(
            torch.linalg.vector_norm(trace[-1] - goal.target_pose.position.cpu())
        )
        return {
            "dexsim": version("dexsim-engine"),
            "solver_diagnostics": diagnostics,
            "parameters": {"num_substeps": diagnostics["num_substeps"]},
            "fingerprint": digest.hexdigest(),
            "grasp": identity,
            "resample": bool(selected),
            "program_grasps": selected,
            "recorded_picks": recorded,
            "metrics": {
                "success": episode.completed and episode.all_success,
                "loss": error,
                "seed": cfg.seed,
                "delivery_error_m": error,
                "peak_lift_m": float(trace[:, 2].max() - trace[0, 2]),
                "control_steps": len(trace) - 1,
                "episode_s": duration,
            },
        }
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    result = _trial(directory)
    if result is not None:
        _write(directory / "result.json", result)
