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

"""Ground skill goals and mesh/gripper evidence for prototype refinement."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
import math

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from embodichain.lab.sim.affordance.grasp.cache import (
    RankedGrasps,
    validated_label_provider,
)

from embodichain.lab.sim.motion.refinement import MotionRefinementCfg
from embodichain.toolkits.graspkit.pg_grasp.fixed_geometry import (
    FixedGripperCollisionGeometry,
)
from embodichain.toolkits.graspkit.pose_generator import GraspPoseGenerator

from ._grasp_selection import (
    grasp_commands,
    pickup_adjustment,
    reachable_path,
)
from embodichain.lab.sim.affordance.interactions import AntipodalAffordance
from .bindings import JointPositionTarget
from .goals import resolve_pose_goal
from .invocation import ResolvedSkillRequest
from .state import PlanningContext
from .trajectory_ops import resolve_pose_target

__all__: list[str] = []


def _world_goal(value: object, context: PlanningContext, name: str) -> np.ndarray:
    """Resolve a single exact semantic target using the ordinary goal resolver."""
    pose = resolve_pose_target(
        resolve_pose_goal(value, context, name=name),
        num_envs=1,
        device=context.robot.qpos.device,
    )
    if pose.ndim == 4:
        if pose.shape[1] != 1:
            raise ValueError("refinement currently requires one semantic target pose")
        pose = pose[:, 0]
    return pose[0].detach().cpu().numpy()


def _ranked_pick_refinements(
    request: ResolvedSkillRequest,
    generator: GraspPoseGenerator | None,
    world_object: torch.Tensor,
    direction: torch.Tensor,
    *,
    recorded_hand: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, str, torch.Tensor] | None:
    """Keep each eligible refinement TCP paired with its tested hand command."""
    if validated_label_provider(generator) is None:
        return None
    endpoint = request.binding.endpoint("primary", "grasp")
    commands = grasp_commands(
        endpoint, num_envs=1, device=direction.device, dtype=direction.dtype
    )
    labels = validated_label_provider(
        generator,
        commands,
        fixed_grasp=recorded_hand or "grasp" in endpoint.overridden_commands,
        tcp_tolerance_deg=math.degrees(
            request.skill_options.approach_alignment_max_angle
        ),
    )
    affordance = request.goal.semantics.affordance
    ranked = labels(
        affordance.mesh_vertices,
        affordance.mesh_triangles,
        affordance.validation_attrs,
        world_object,
        direction,
        request.skill_options.pick_object_part,
        pose_adjustment=pickup_adjustment(request.skill_options),
    )
    local, order, cache_key = ranked
    selected = order[0, order[0] >= 0]
    close = ranked.close_qpos[selected] if isinstance(ranked, RankedGrasps) else None
    ids = ranked.label_ids[selected] if isinstance(ranked, RankedGrasps) else selected
    return world_object @ local[selected], close, cache_key, ids


def _validated_pick_refinement_command(
    request: ResolvedSkillRequest,
    generator: GraspPoseGenerator | None,
    object_pose: torch.Tensor,
    grasp_pose: torch.Tensor,
    index: object,
) -> torch.Tensor:
    """Resolve the reported candidate against the engine's own grasp labels."""
    request.goal.semantics.affordance.require_whole_object_mesh()
    pool = _ranked_pick_refinements(
        request,
        generator,
        object_pose,
        request.skill_options.approach_direction.to(object_pose),
    )
    if pool is None:
        raise ValueError("External grasp refinement has no validated labels")
    poses, commands, _, _ = pool
    if (
        commands is None
        or type(index) is not int
        or not 0 <= index < len(poses)
        or not torch.allclose(poses[index : index + 1], grasp_pose, atol=1e-5, rtol=0)
    ):
        raise ValueError("External grasp does not match a validated refinement")
    return commands[index : index + 1]


def _pick_refinement_anchor(
    request: ResolvedSkillRequest,
    context: PlanningContext,
    object_pose: np.ndarray,
    source_anchor: np.ndarray,
    cfg: MotionRefinementCfg,
    generators: Mapping[str, GraspPoseGenerator],
    motion_generator: object,
    *,
    recorded_hand: bool = False,
) -> tuple[np.ndarray, str, dict[str, object], torch.Tensor | None]:
    """Choose a bounded mesh-aware anchor without mutating source or task state."""
    goal = request.goal
    affordance = goal.semantics.affordance
    if not isinstance(affordance, AntipodalAffordance):
        raise ValueError("Pick refinement requires an antipodal grasp affordance")
    affordance.require_whole_object_mesh()
    if affordance.mesh_vertices is None or affordance.mesh_triangles is None:
        raise ValueError("Pick refinement requires explicit object mesh geometry")
    endpoint = request.binding.endpoint("primary", "grasp")
    hand = endpoint.require_target(JointPositionTarget)
    generator = generators.get(hand.control_part)
    model = getattr(generator, "gripper_data", None)
    if not isinstance(model, dict):
        raise ValueError("Pick refinement requires calibrated gripper geometry")
    vertices = affordance.mesh_vertices.detach().cpu().numpy().astype(np.float64)
    triangles = affordance.mesh_triangles.detach().cpu().numpy().astype(np.int64)
    digest = hashlib.sha256(
        vertices.astype("<f8").tobytes() + triangles.astype("<i8").tobytes()
    )
    digest.update(json.dumps(model, sort_keys=True).encode())
    geometry = getattr(generator, "collision_geometry", None)
    if geometry is not None and not isinstance(geometry, FixedGripperCollisionGeometry):
        raise ValueError("Pick refinement requires explicit fixed collision geometry")
    if geometry is not None:
        digest.update(json.dumps(geometry.provenance, sort_keys=True).encode())
        digest.update(geometry.points.numpy().astype("<f8").tobytes())
    calibration = (
        request.skill_options.grasp_frame_to_eef.detach()
        .cpu()
        .numpy()
        .astype(np.float64)
    )
    digest.update(calibration.astype("<f8").tobytes())
    labels = None
    commands_by_candidate = None
    if goal.grasp_xpos is not None:
        candidates = _world_goal(goal.grasp_xpos, context, "grasp_xpos")[None]
        origin = "explicit_goal"
    elif request.skill_options.fixed_object_to_eef is not None:
        fixed = request.skill_options.fixed_object_to_eef.detach().cpu().numpy()
        if fixed.shape == (1, 4, 4):
            fixed = fixed[0]
        candidates = (object_pose @ fixed)[None]
        origin = "configured_object_grasp"
    else:
        direction = torch.as_tensor(
            request.skill_options.approach_direction,
            dtype=context.robot.qpos.dtype,
            device=context.robot.qpos.device,
        )
        device = context.robot.qpos.device
        world_object = torch.as_tensor(
            object_pose, dtype=direction.dtype, device=device
        )[None]
        labels = _ranked_pick_refinements(
            request, generator, world_object, direction, recorded_hand=recorded_hand
        )
        if labels is not None:
            world, commands_by_candidate, cache_key, label_ids = labels
            digest.update(cache_key.encode())
            candidates = world.cpu().numpy()
        else:
            devices = [] if device.type == "cpu" else [device.index or 0]
            # The source generator predates explicit RNG arguments. Isolate its
            # torch stream instead of changing process-wide RNG state permanently.
            with torch.random.fork_rng(devices=devices):
                torch.default_generator.manual_seed(cfg.seed)
                if devices:
                    torch.cuda.default_generators[devices[0]].manual_seed(cfg.seed)
                pool = affordance.get_grasp_candidates(
                    generator,
                    world_object,
                    direction,
                    obj_longest_axis=(
                        None
                        if request.skill_options.pick_object_part == "center"
                        else torch.tensor([0.0, 0.0, 1.0], device=device)
                    ),
                    is_positive_part=request.skill_options.pick_object_part != "bottom",
                )
            eligible = pool.valid[0] & torch.isfinite(pool.costs[0])
            candidates = pool.poses[0, eligible].detach().cpu().numpy()
        origin = "affordance_mesh"
    if not len(candidates):
        raise ValueError("refinement found no legal grasp candidates")
    # Registered mesh generators return runtime TCP poses. Custom services
    # without a geometry mapping retain the explicit service-to-EEF calibration.
    # Explicit/fixed goals already name EEF, as in ordinary PickUp planning.
    if geometry is not None:
        grasp_from_tcp = np.asarray(geometry.provenance["grasp_from_tcp"])
        canonical_candidates = candidates @ np.linalg.inv(grasp_from_tcp)
        if origin == "affordance_mesh" and labels is None:
            candidates = candidates @ calibration
    elif origin == "affordance_mesh" and labels is None:
        canonical_candidates = candidates
        candidates = canonical_candidates @ calibration
    else:
        canonical_candidates = candidates @ np.linalg.inv(calibration)
    translation = np.linalg.norm(candidates[:, :3, 3] - source_anchor[:3, 3], axis=1)
    angular = Rotation.from_matrix(
        candidates[:, :3, :3] @ source_anchor[:3, :3].T
    ).magnitude()
    valid = (translation <= cfg.max_translation_m) & (angular <= cfg.max_rotation_rad)
    if origin == "affordance_mesh":
        approach = direction.detach().cpu().numpy().reshape(3)
        approach = approach / np.linalg.norm(approach)
        tcp_z = candidates[:, :3, 2]
        alignment = (tcp_z @ approach) / np.linalg.norm(tcp_z, axis=1)
        valid &= alignment >= math.cos(
            request.skill_options.approach_alignment_max_angle
        )
    order = (
        np.arange(len(candidates))
        if labels is not None
        else np.argsort(
            translation / cfg.max_translation_m + angular / cfg.max_rotation_rad,
            kind="stable",
        )
    )
    indices = order[valid[order]][: cfg.max_candidates]
    arm = request.binding.endpoint("primary", "motion").require_target(
        JointPositionTarget
    )
    seed = context.robot.qpos[:, list(arm.joint_ids)]
    # A prototype has one environment. An explicit sampling branch advances
    # through feasible anchors without reordering the validated hand commands.
    sampling = context.affordance_sampling
    skip = (
        sampling.branch_for(0, row_index=0)
        if origin == "affordance_mesh" and sampling is not None
        else 0
    )
    batch_size = 50 if labels is not None else 1
    for offset in range(0, len(indices), batch_size):
        batch = indices[offset : offset + batch_size]
        targets = torch.as_tensor(
            candidates[batch], dtype=seed.dtype, device=seed.device
        )
        if labels is not None:
            ok = reachable_path(
                motion_generator.robot,
                arm.control_part,
                seed,
                context.env_ids,
                (targets[None],),
            )[0].tolist()
        else:
            solved = motion_generator.robot.compute_ik(
                targets,
                joint_seed=seed,
                name=arm.control_part,
                env_ids=context.env_ids.tolist(),
            )
            ok = [
                solved is not None
                and isinstance(solved[0], torch.Tensor)
                and bool(solved[0].all())
            ]
        for tested, (index, reachable) in enumerate(
            zip(batch, ok, strict=True), start=offset + 1
        ):
            if not reachable:
                continue
            candidate = candidates[index]
            local = np.linalg.inv(canonical_candidates[index]) @ object_pose
            points = vertices @ local[:3, :3].T + local[:3, 3]
            width = float(np.ptp(points[:, 0]))
            # Aperture is a necessary contact-pair condition. Actual hand, robot
            # and scene collision/contact checks belong to the provider's full
            # geometry validator; width bounds do not invent finger envelopes.
            if not model["min_opening_width"] <= width <= model["max_opening_width"]:
                continue
            if float(points[:, 0].min()) > 0 or float(points[:, 0].max()) < 0:
                continue
            if skip:
                skip -= 1
                continue
            evidence = {}
            if labels is not None:
                evidence.update(label_key=cache_key, label_id=int(label_ids[index]))
            return (
                candidate.copy(),
                digest.hexdigest(),
                {
                    **evidence,
                    "anchor_origin": origin,
                    "gripper_model_id": model["model_id"],
                    "object_opening_extent_m": width,
                    "candidate_index": int(index),
                    "candidates_tested": tested,
                    "anchor_ik_verified": True,
                    "source_grasp_translation_error_m": float(translation[index]),
                    "source_grasp_rotation_error_rad": float(angular[index]),
                },
                (
                    None
                    if commands_by_candidate is None
                    else commands_by_candidate[index : index + 1]
                ),
            )
    raise ValueError("refinement has no grasp within geometry and correction budgets")
