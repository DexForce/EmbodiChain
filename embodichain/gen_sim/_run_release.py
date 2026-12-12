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

"""Choose how high above a container floor a bound object is let go.

The binder lands an object put in a container on the container floor, lets it
go its release clearance above that landing, and lists how much higher it may
be let go instead, up to where it clears the container top. Before execution the deployment's own pick is planned, as the run
will plan it, with its look-ahead target raised to these heights; the object is
let go at the lowest one the pick can be planned to, and the deployment is
rewritten to match. The pick screens a limited number of grasp labels; when a
release is raised, the deployment's picks screen the same ones, so execution
plans the grasp the height was chosen with. The run selects the heights in a process of their own
(``python -m embodichain.gen_sim._run_release``), as it prepares grasps: the
environment ID the deployment registers stays registered with the integration
it had, so execution builds the rewritten deployment in a fresh process.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import replace
import json
from pathlib import Path
import sys
import time
from typing import Any

__all__: list[str] = []

# Unless the deployment's pick limits them itself, a probe screens at most this
# many ranked grasp labels along each approach direction, four screening
# batches, so a height no grasp reaches fails within minutes instead of after
# every label is screened.
_SCREENED_LABELS = 100


def _lowest_feasible(
    heights: list[float], feasible: Callable[[float], bool]
) -> int | None:
    """Return the index of the lowest height ``feasible`` accepts.

    A higher release may lose IK reachability or hit a different obstacle,
    even after the hand clears the rim. Probe in ascending order.

    Args:
        heights: Raises of the release over the floor landing, lowest first.
        feasible: Whether the object can be let go at a height.

    Returns:
        The first feasible index, or None if no listed height works.
    """
    return next((i for i, height in enumerate(heights) if feasible(height)), None)


def _probed(
    probe: Callable[[float], tuple[bool, list[str]]], heights: list[float]
) -> tuple[int | None, list[dict[str, Any]]]:
    """Probe release heights for the lowest one a pick can be planned to.

    Args:
        probe: Plans the pick to let the object go at a height, and returns
            whether it was planned and why not.
        heights: Raises of the release over the floor landing, lowest first.

    Returns:
        The index of the lowest feasible height, or None, and each probed
        height with its result, its planning time and why it failed.
    """
    rows: list[dict[str, Any]] = []

    def feasible(height: float) -> bool:
        start = time.monotonic()
        planned, messages = probe(height)
        rows.append(
            {
                "height": height,
                "planned": planned,
                "seconds": round(time.monotonic() - start, 1),
                **({} if planned else {"messages": messages}),
            }
        )
        return planned

    return _lowest_feasible(heights, feasible), rows


def _replace_validators(node: Any, replacements: list[list[dict[str, Any]]]) -> int:
    """Replace each listed validator of a program declaration in place.

    Args:
        node: Program declaration, or a part of it.
        replacements: Pairs of a validator and the one replacing it.

    Returns:
        How many validators were replaced.
    """
    count = 0
    if isinstance(node, dict):
        validators = node.get("validators")
        if isinstance(validators, list):
            for index, validator in enumerate(validators):
                for old, new in replacements:
                    if validator == old:
                        validators[index] = new
                        count += 1
                        break
        for key, value in node.items():
            if key != "validators":
                count += _replace_validators(value, replacements)
    elif isinstance(node, list):
        for value in node:
            count += _replace_validators(value, replacements)
    return count


def _raise_release(
    root: Path, placement: dict[str, Any], height: float, *, call: str, labels: int
) -> None:
    """Rewrite a deployment so that an object is let go ``height`` higher.

    Its container target is raised along the container's vertical, as the
    binder raises it by the release clearance, and the checks of its landing
    become the checks that it ends inside the container. The picks screen the
    grasp labels the height was chosen with: screening every label instead can
    take hours when only a few grasps reach the raised target.

    Args:
        root: Directory of the deployment.
        placement: The placement as the binder lists it.
        height: How much higher than over its floor landing to let it go.
        call: Semantic call whose options the probed pick lowers.
        labels: Grasp labels screened along each approach direction.
    """
    import yaml

    from .task_engine.orchestration.workflow_artifacts import write_run_json

    path = root / "integration.yaml"
    integration = yaml.safe_load(path.read_text())
    targets = [
        affordance
        for entity in integration["scene_binding"].get("rigid_objects", [])
        for affordance in entity.get("affordances", [])
        if affordance.get("entity_id") == placement["affordance"]
    ]
    if len(targets) != 1:
        raise ValueError(
            f"Deployment declares {len(targets)} container targets "
            f"{placement['affordance']!r}"
        )
    targets[0]["object_target_pose"][11] += height
    options = integration["profile"]["action_options"].get(call)
    if options is None:
        raise ValueError(f"Deployment profile has no action options of {call!r}")
    options["max_screened_labels"] = labels
    path.write_text(yaml.safe_dump(integration, sort_keys=False))
    program = json.loads((root / "program.json").read_text())
    if not _replace_validators(program, placement["validators"]):
        raise ValueError(
            f"Deployment program has no check of {placement['object']!r} "
            f"landing in {placement['container']!r}"
        )
    write_run_json(root / "program.json", program)


def _first_pick(assembly: Any, program: Any, context: Any) -> tuple[Any, str] | None:
    """Return the program's first call, as the run lowers it, and its call ID.

    Only the first call starts from the state the environment is reset to, so
    only its plan can be known before execution. None when the program does
    not start with a pick.
    """
    import torch

    for analysis in program.preflight_analyses():
        if analysis.kind != "sequential_stretch" or analysis.segment_indices[0] != 0:
            continue
        workflow = assembly.compiler.analyze(
            analysis.calls, workflow_id=analysis.analysis_id, path=analysis.source_path
        )
        if (
            not workflow.calls
            or workflow.calls[0].bound.linked.descriptor.skill_id != "pick_up"
        ):
            return None
        invocation, _ = assembly.compiler.lower_invocation(
            workflow.calls[0],
            context,
            torch.ones_like(context.env_ids, dtype=torch.bool),
            path=analysis.source_path,
            invocation_id=f"{workflow.workflow_id}:0",
        )
        return invocation, workflow.calls[0].call.semantic_id
    return None


def _release_probe(
    assembly: Any,
    invocation: Any,
    context: Any,
    placement: dict[str, Any],
    *,
    labels: int,
) -> tuple[Callable[[float], tuple[bool, list[str]]] | None, str]:
    """Return a probe planning a pick with its container target raised.

    The target and the pose above it, from which the place approaches it, are
    raised together along the container's vertical, as the binder raises a
    target by its release clearance. The pick is planned without the policy's
    fallback that leaves the dynamic obstacles out, so a plan keeps clear of
    the container.

    Args:
        assembly: Runtime assembled for the deployment's program.
        invocation: The program's first call, as the run lowers it.
        context: Observation of the environment after reset.
        placement: The placement as the binder lists it.
        labels: Grasp labels to screen along each approach direction.

    Returns:
        The probe, which plans the pick to let the object go at a height and
        returns whether it was planned and why not, or None with the reason the
        pick cannot be probed.
    """
    from embodichain.lab.sim.atomic_skills.goals import (
        SceneEntityPose,
        resolve_pose_goal,
    )
    from embodichain.lab.sim.atomic_skills.primitives.pick_up import PickUpOptions
    from embodichain.lab.sim.atomic_skills.policies import DynamicCollisionMode

    options = invocation.skill_options

    def names_target(target: Any) -> bool:
        return (
            isinstance(target, SceneEntityPose)
            and target.entity_id == placement["affordance"]
        )

    if not isinstance(options, PickUpOptions) or not any(
        map(names_target, options.downstream_object_target_poses)
    ):
        return None, "its pick is not the program's first call"
    if not options.screen_downstream_approach:
        return None, "its pick does not screen the approach of the place"
    # Per-skill overrides can replace the binding policy. Check the resolved
    # request and the runtime world before certifying any release height.
    policy = assembly.engine.resolve(invocation).motion_policy
    generator = assembly.engine.motion_generator
    container = placement["container"]
    if (
        policy.strategy != "motion_gen"
        or not policy.exclude_touched_obstacles
        or policy.dynamic_collision_mode is DynamicCollisionMode.OFF
        or not generator.supports_dynamic_collision_world
        or not generator.supports_joint_trajectory_validation
        or container not in generator.dynamic_collision_entity_ids
        or container not in context.scene.collision_entity_ids
    ):
        raise ValueError(
            f"Release selection for {container!r} requires a motion_gen pick with "
            "exclude_touched_obstacles and live container collision checks."
        )
    up = resolve_pose_goal(
        SceneEntityPose(placement["container"]), context, name="Release container"
    )[:, :3, 2]

    def raised(target: Any, height: float) -> Any:
        offset = up * height
        if target.world_displacement is not None:
            offset = target.world_displacement.to(offset) + offset
        return replace(target, world_displacement=offset)

    def probe(height: float) -> tuple[bool, list[str]]:
        targets = tuple(
            raised(target, height) if names_target(target) else target
            for target in options.downstream_object_target_poses
        )
        request = assembly.engine.resolve(
            replace(
                invocation,
                skill_options=replace(
                    options,
                    downstream_object_target_poses=targets,
                    max_screened_labels=labels,
                ),
            )
        )
        # The hand must keep clear of the container. A policy's fallback plans
        # once more with the dynamic obstacles, the container among them, left
        # out, which would accept a grasp that meets the container walls.
        request = replace(
            request,
            motion_policy=replace(
                request.motion_policy, dynamic_obstacle_fallback=False
            ),
        )
        plan = assembly.engine.plan_request(request, context)
        return bool(plan.plan_success.all()), list(plan.diagnostics.messages)

    return probe, ""


def _select_release_heights(
    deployment: Path,
    output: Path,
    *,
    device: str | None,
    headless: bool,
) -> list[dict[str, Any]]:
    """Let each listed object go at the lowest height its pick can be planned to.

    The deployment's environment is built and reset as for execution, and its
    first call is lowered as the run lowers it. When that call picks a listed
    object, it is planned with its look-ahead target, the container target and
    the pose above it, raised to the listed heights (see ``_lowest_feasible``),
    screening the grasp labels its options limit it to, or
    ``_SCREENED_LABELS`` along each approach direction. The lowest one, when it
    raises the release, is written into the deployment, with that limit, and
    noted beside the binding. A placement keeps its floor
    landing when its pick is not the first call, or does not screen the
    approach of the place, so that a raised release would be judged no better.

    Args:
        deployment: The deployment's Gym configuration.
        output: Run directory holding the binding report.
        device: Simulation device, or None for the deployment's own.
        headless: Run without a viewer.

    Returns:
        Each listed placement with its probes and the height chosen.

    Raises:
        ValueError: If a pick cannot be planned to any listed height.
    """
    import yaml

    from ._run_binding import (
        _RELEASE_HEIGHTS_FILE,
        _RELEASE_HEIGHTS_SCHEMA,
        _checked_deployment,
    )
    from ._run_execution import _deployment_environment
    from .task_engine.orchestration.workflow_artifacts import write_run_json

    root = deployment.parent
    listed = root / _RELEASE_HEIGHTS_FILE
    if not listed.is_file():
        return []
    data = json.loads(listed.read_text())
    if data.get("schema_version") != _RELEASE_HEIGHTS_SCHEMA:
        raise ValueError(f"{listed} is not a list of release heights")
    placements = data["placements"]
    clearance = data.get("release_clearance", 0.0)
    with _deployment_environment(deployment, device=device, headless=headless) as (
        env,
        cfg,
        _,
    ):
        adapter = env.unwrapped.task_program_adapter
        program = adapter.compile(cfg.task_program)
        assembly = adapter.assemble_runtime(program.integration)
        context = assembly.observation_provider.observe(assembly.runtime.task_state)
        first = _first_pick(assembly, program, context)
        invocation, call = first if first is not None else (None, "")
        labels = (
            getattr(invocation.skill_options, "max_screened_labels", None)
            if invocation is not None
            else None
        ) or _SCREENED_LABELS
        data["screened_labels"] = labels
        for placement in placements:
            probe, reason = (
                (None, "its pick is not the program's first call")
                if invocation is None
                else _release_probe(
                    assembly, invocation, context, placement, labels=labels
                )
            )
            if probe is None:
                placement.update(
                    release_height=0.0,
                    probes=[],
                    note=f"{reason}, so it keeps its floor landing",
                )
                continue
            index, placement["probes"] = _probed(probe, placement["heights"])
            placement["release_height"] = (
                None if index is None else placement["heights"][index]
            )
    raised = [item for item in placements if item.get("release_height")]
    for placement in raised:
        _raise_release(
            root, placement, placement["release_height"], call=call, labels=labels
        )
    if raised:
        # The integration changed: validate it again and record its fingerprint.
        task = yaml.safe_load(deployment.read_text())
        integration = yaml.safe_load((root / "integration.yaml").read_text())
        profile = yaml.safe_load((root / "embodiment.yaml").read_text())
        fingerprint, _ = _checked_deployment(
            root, task, integration["scene_binding"], profile["skill_profile"]
        )
        for path in (
            root / "semantic_task_graph.json",
            output / "preflight_report.json",
        ):
            if path.is_file():
                value = json.loads(path.read_text())
                value["integration_fingerprint"] = fingerprint
                write_run_json(path, value)
        lowering = output / "intent_lowering.json"
        if lowering.is_file():
            report = json.loads(lowering.read_text())
            notes = report.setdefault("binding_approximations", [])
            notes.extend(
                f"{item['object']!r} is let go "
                f"{100 * (item['release_height'] + clearance):.0f} cm above its "
                f"landing on the floor of {item['container']!r} instead of "
                f"{100 * clearance:.0f} cm, the lowest its pick can be planned "
                f"to; it is checked to end inside {item['container']!r}"
                for item in raised
            )
            notes.append(
                f"Picks screen the first {labels} grasp labels along each "
                "approach direction, those the release height was chosen with"
            )
            write_run_json(lowering, report)
    write_run_json(listed, data)
    message = _unreachable(placements, labels, clearance)
    if message:
        raise ValueError(message)
    return placements


def _unreachable(
    placements: list[dict[str, Any]], labels: int, clearance: float
) -> str:
    """Return why the objects no listed height can be planned to are not let go.

    Args:
        placements: The listed placements, with the heights chosen for them.
        labels: Grasp labels screened along each approach direction.
        clearance: Height above its landing an object is let go at unraised.

    Returns:
        The reason for each such object, or an empty string when there is none.
    """
    return "; ".join(
        f"No pick of {item['object']!r} among its first {labels} "
        f"grasp labels along each approach direction can be planned to let it "
        f"go in {item['container']!r} at any height from "
        f"{100 * (item['heights'][0] + clearance):.0f} to "
        f"{100 * (item['heights'][-1] + clearance):.0f} cm above its floor "
        "landing, where it clears the container top"
        for item in placements
        if "release_height" in item and item["release_height"] is None
    )


def _check_release_selection(deployment: Path, returncode: int, log: Path) -> None:
    """Raise why a release selection run in its own process failed.

    Args:
        deployment: The deployment's Gym configuration.
        returncode: Exit status of the selecting process.
        log: Where the selecting process wrote its output.

    Raises:
        ValueError: If no listed height can be planned to for an object.
        RuntimeError: If the selecting process failed otherwise.
    """
    from ._run_binding import _RELEASE_HEIGHTS_FILE

    listed = deployment.parent / _RELEASE_HEIGHTS_FILE
    data = json.loads(listed.read_text()) if listed.is_file() else {}
    message = _unreachable(
        data.get("placements", []),
        data.get("screened_labels", _SCREENED_LABELS),
        data.get("release_clearance", 0.0),
    )
    if message:
        raise ValueError(message)
    if returncode:
        raise RuntimeError(f"Release selection exited with {returncode}; see {log}")


def _main(argv: Sequence[str] | None = None) -> int:
    """Select release heights for a deployment, as a run does before execution."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("deployment", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device")
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args(argv)
    try:
        _select_release_heights(
            args.deployment, args.output, device=args.device, headless=args.headless
        )
    except ValueError as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
