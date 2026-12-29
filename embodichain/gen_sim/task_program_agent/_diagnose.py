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

"""Universal read-only physical diagnosis for Task Program deployments.

Provides a single structured pass over a Task Program deployment without
mutating assets, caches, or configs, reporting:
  1. Static deployment contract and resolved GLB-safe renderer.
  2. Grasp cache revision / key presence and live approach-cone coverage.
  3. Per-segment execution telemetry: planner diagnostics, joint continuity
     (max per-step joint jump, nearest joint-limit margin), and inter-segment
     object displacement / unintended disturbance detection.
  4. Final acceptance (``evaluation.yaml``) rule margins.
  5. Deterministic first-failure-layer classification across the 5 canonical
     Task Program debugging layers.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import yaml

from ._isolate import (
    DEFAULT_ADMIT_GIB,
    DEFAULT_STOP_GIB,
    EVAL_GPU_PYTHONPATH,
    check,
    child,
    gpu_free_mib,
    sandbox,
    serial_lock,
)
from ._workspace import resolve_sim_renderer

__all__: list[str] = []

SCHEMA_VERSION = "task-program-diagnosis/v1"
MULTI_SCHEMA_VERSION = "task-program-diagnosis-multi/v1"
DEFAULT_DISTURBANCE_POS_M = 0.015
DEFAULT_DISTURBANCE_ROT_DEG = 10.0

LAYER_STATIC_DECODE = "static_decode"
LAYER_AFFORDANCE_GRASP = "affordance_or_grasp_cache"
LAYER_PLANNING_IK = "planning_or_ik_retiming"
LAYER_DYNAMIC_EXEC = "dynamic_execution_or_disturbance"
LAYER_POST_EVAL = "post_policy_validator_or_final_acceptance"
LAYER_NONE = "none"


def _quat_angle_deg(q1: Sequence[float], q2: Sequence[float]) -> float:
    """Return geodesic rotation difference in degrees between two xyzw quaternions."""
    dot = abs(sum(float(a) * float(b) for a, b in zip(q1, q2, strict=True)))
    dot = min(1.0, max(-1.0, dot))
    return math.degrees(2.0 * math.acos(dot))


def _pos_dist(p1: Sequence[float], p2: Sequence[float]) -> float:
    return math.sqrt(
        sum((float(a) - float(b)) ** 2 for a, b in zip(p1[:3], p2[:3], strict=True))
    )


def compute_object_displacements(
    before_poses: Mapping[str, Sequence[float]],
    after_poses: Mapping[str, Sequence[float]],
    reset_poses: Mapping[str, Sequence[float]],
    *,
    target_uid: str | None = None,
    disturbance_pos_m: float = DEFAULT_DISTURBANCE_POS_M,
    disturbance_rot_deg: float = DEFAULT_DISTURBANCE_ROT_DEG,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compute per-object pose deltas across one segment and flag unintended disturbances.

    Args:
        before_poses: Rigid object 7D ``xyz+xyzw`` poses at segment entry.
        after_poses: Rigid object 7D ``xyz+xyzw`` poses at segment exit.
        reset_poses: Rigid object 7D ``xyz+xyzw`` poses immediately after reset.
        target_uid: Optional target entity UID for the segment (excluded from
            unintended-disturbance alerts when it matches).
        disturbance_pos_m: Position delta threshold (metres) for flagging
            unintended motion of non-target dynamic objects.
        disturbance_rot_deg: Rotation delta threshold (degrees) for flagging
            unintended tilt/spin of non-target dynamic objects.

    Returns:
        ``(displacements, unintended_disturbances)`` lists of compact dicts.
    """
    displacements: list[dict[str, Any]] = []
    disturbances: list[dict[str, Any]] = []
    for uid in sorted(before_poses):
        if uid not in after_poses:
            continue
        b = before_poses[uid]
        a = after_poses[uid]
        r = reset_poses.get(uid, b)
        d_pos = _pos_dist(b, a)
        d_z = float(a[2]) - float(b[2])
        d_rot = _quat_angle_deg(b[3:7], a[3:7])
        drift_pos = _pos_dist(r, a)
        drift_z = float(a[2]) - float(r[2])
        row = {
            "uid": uid,
            "delta_pos_m": round(d_pos, 4),
            "delta_z_m": round(d_z, 4),
            "delta_rot_deg": round(d_rot, 2),
            "drift_from_reset_m": round(drift_pos, 4),
            "z_after_m": round(float(a[2]), 4),
            "dz_from_reset_m": round(drift_z, 4),
        }
        if d_pos >= 0.002 or d_rot >= 1.5 or drift_pos >= 0.005:
            displacements.append(row)
        is_target = bool(
            target_uid and (uid == target_uid or uid.lower() == target_uid.lower())
        )
        if not is_target and (
            d_pos >= disturbance_pos_m or d_rot >= disturbance_rot_deg
        ):
            disturbances.append(row)
    return displacements, disturbances


def classify_first_failure(
    *,
    static_error: str | None = None,
    grasp_coverage: Sequence[Mapping[str, Any]] = (),
    segments: Sequence[Mapping[str, Any]] = (),
    episode_completed: bool = False,
    episode_success: bool = False,
    terminal_reason: str | None = None,
    final_acceptance: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministically classify the earliest failure layer for one diagnosis run.

    Layers match the 5-step triage ladder in ``debug-task-program/SKILL.md``:
      1. ``static_decode``
      2. ``affordance_or_grasp_cache``
      3. ``planning_or_ik_retiming``
      4. ``dynamic_execution_or_disturbance``
      5. ``post_policy_validator_or_final_acceptance``
      6. ``none`` (all passed)

    Args:
        static_error: Configuration error observed before execution, if any.
        grasp_coverage: Grasp-cache and approach-cone evidence by target.
        segments: Segment results in execution order.
        episode_completed: Whether the episode reached completion.
        episode_success: Whether the simulator marked the episode successful.
        terminal_reason: Simulator termination reason, if available.
        final_acceptance: Outcome of the declared terminal conditions.

    Returns:
        First supported failure layer and its evidence, or a no-failure result.
    """
    if static_error:
        return {
            "layer": LAYER_STATIC_DECODE,
            "segment_index": None,
            "segment_name": None,
            "reason": static_error[:400],
            "evidence": {},
        }

    # First failing segment, if any.
    first_bad: Mapping[str, Any] | None = None
    first_bad_idx: int | None = None
    for idx, seg in enumerate(segments):
        if not seg.get("success", False):
            first_bad = seg
            first_bad_idx = idx
            break

    if first_bad is not None:
        outcome = str(first_bad.get("outcome_kind") or "")
        reason = str(first_bad.get("failure_reason") or outcome or "segment_failed")
        rt_failures = first_bad.get("runtime_failures") or []
        plan_failures = first_bad.get("plan_failures") or []
        term_events = first_bad.get("terminal_events") or []
        rt_text = " | ".join(
            f"{f.get('code')}: {f.get('message')}"
            for f in rt_failures
            if isinstance(f, Mapping)
        )
        ev_text = " | ".join(
            f"{e.get('failure_code') or e.get('kind')}: {e.get('message')}"
            for e in term_events
            if isinstance(e, Mapping) and e.get("message")
        )
        # Prefer concrete terminal event details over the generic runner wrapper message.
        if ev_text and (
            not rt_text or "inspect its terminal events" in rt_text.lower()
        ):
            rt_text = ev_text
        plan_text = " | ".join(
            f"{p.get('failure')}: {' '.join(str(m) for m in (p.get('messages') or []))}"
            for p in plan_failures
            if isinstance(p, Mapping)
        )
        combined = f"{reason} {rt_text} {ev_text} {plan_text}".lower()

        # Check grasp cache / zero in-cone affordance signatures first.
        missing_caches = [
            g for g in grasp_coverage if g.get("cache_status") == "missing_key"
        ]
        zero_cone = [
            g
            for g in grasp_coverage
            if g.get("cache_status") == "present" and g.get("in_cone_grasps") == 0
        ]
        if (
            "_missinglabelkey" in combined
            or "missing prepared grasp cache" in combined
            or "grasp cache key" in combined
            or "grasp pose" in combined
            or "grasp candidate" in combined
            or "articulated-part grasp" in combined
            or "no valid grasp" in combined
            or (missing_caches and outcome == "runtime_failed")
        ):
            return {
                "layer": LAYER_AFFORDANCE_GRASP,
                "segment_index": first_bad_idx,
                "segment_name": first_bad.get("name"),
                "reason": (rt_text or plan_text or reason)[:400],
                "evidence": {
                    "missing_grasp_caches": missing_caches[:4],
                    "zero_in_cone_grasps": zero_cone[:4],
                },
            }

        # Check planning / IK / retiming signatures.
        if (
            "planning_failed" in combined
            or "toppra" in combined
            or "retiming" in combined
            or "cartesian timing" in combined
            or "ik" in combined
            or "plan_mask" in combined
            or "unreachable" in combined
            or bool(plan_failures)
        ):
            return {
                "layer": LAYER_PLANNING_IK,
                "segment_index": first_bad_idx,
                "segment_name": first_bad.get("name"),
                "reason": (ev_text or plan_text or rt_text or reason)[:400],
                "evidence": {
                    "plan_failures": list(plan_failures)[:3],
                    "terminal_events": list(term_events)[:4],
                    "joint_continuity": first_bad.get("joint_continuity"),
                },
            }

        # Check if prior segments caused unintended disturbance before this failure.
        prior_disturbances = [
            {
                "segment_index": p_idx,
                "segment_name": p_seg.get("name"),
                "disturbances": p_seg.get("unintended_disturbances"),
            }
            for p_idx, p_seg in enumerate(segments[: first_bad_idx or 0])
            if p_seg.get("unintended_disturbances")
        ]

        if outcome in ("post_policy_failed", "validation_failed"):
            layer = (
                LAYER_DYNAMIC_EXEC
                if (
                    prior_disturbances
                    or first_bad.get("unintended_disturbances")
                    or "slip" in combined
                    or "drop" in combined
                )
                else LAYER_POST_EVAL
            )
            return {
                "layer": layer,
                "segment_index": first_bad_idx,
                "segment_name": first_bad.get("name"),
                "reason": (rt_text or reason)[:400],
                "evidence": {
                    "outcome_kind": outcome,
                    "validators": first_bad.get("validators"),
                    "post_policies": first_bad.get("post_policies"),
                    "prior_disturbances": prior_disturbances[:4],
                    "segment_displacements": first_bad.get("object_displacements"),
                },
            }

        return {
            "layer": LAYER_DYNAMIC_EXEC,
            "segment_index": first_bad_idx,
            "segment_name": first_bad.get("name"),
            "reason": (rt_text or reason)[:400],
            "evidence": {
                "outcome_kind": outcome,
                "terminal_events": list(term_events)[:4],
                "prior_disturbances": prior_disturbances[:4],
                "segment_displacements": first_bad.get("object_displacements"),
                "joint_continuity": first_bad.get("joint_continuity"),
            },
        }

    # All segments passed; check final acceptance rules.
    if final_acceptance is not None and not (
        final_acceptance.get("accepted") is True
        and final_acceptance.get("physical_satisfied") is True
    ):
        failed_conds = {}
        for name, condition in (final_acceptance.get("conditions") or {}).items():
            if not isinstance(condition, Mapping):
                continue
            # Live rule reports are batched; the diagnosis and its masks use row 0.
            status = condition.get("status")
            if isinstance(status, (list, tuple)):
                status = status[0] if status else None
            if status != "satisfied":
                failed_conds[name] = condition
        return {
            "layer": LAYER_POST_EVAL,
            "segment_index": None,
            "segment_name": "final_acceptance",
            "reason": f"Final acceptance failed: {sorted(failed_conds) or final_acceptance.get('reason')}",
            "evidence": {"failed_conditions": failed_conds},
        }

    if not episode_completed or not episode_success:
        return {
            "layer": LAYER_DYNAMIC_EXEC,
            "segment_index": None,
            "segment_name": None,
            "reason": str(terminal_reason or "episode_incomplete"),
            "evidence": {},
        }

    return {
        "layer": LAYER_NONE,
        "segment_index": None,
        "segment_name": None,
        "reason": "all_passed",
        "evidence": {},
    }


def _snapshot_rigid_poses(sim: Any) -> dict[str, list[float]]:
    poses: dict[str, list[float]] = {}
    for uid in sim.get_rigid_object_uid_list():
        obj = sim.get_rigid_object(uid)
        if getattr(obj, "is_non_dynamic", False):
            continue
        pose = obj.get_local_pose()[0].detach().cpu().tolist()
        poses[str(uid)] = [float(v) for v in pose]
    return poses


def _snapshot_articulation_qpos(sim: Any) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    getter = getattr(sim, "get_articulation_uid_list", None)
    if not callable(getter):
        return out
    for uid in getter():
        art = sim.get_articulation(uid)
        if art is None:
            continue
        q = art.get_qpos()[0].detach().cpu().tolist()
        out[str(uid)] = [round(float(v), 5) for v in q]
    return out


def _rigid_uids(adapter: Any) -> dict[str, str]:
    registration = getattr(adapter, "_registration", None)
    if registration is None:
        return {}
    scene_binding = getattr(registration, "scene_binding", None)
    if scene_binding is None:
        return {}
    bindings = (
        *(getattr(scene_binding, "rigid_objects", ()) or ()),
        *(getattr(scene_binding, "rigidized_articulations", ()) or ()),
    )
    return {
        name: binding.simulation_uid
        for binding in bindings
        for name in (binding.entity_id, *getattr(binding, "aliases", ()))
    }


def _rigid_local_vertices(obj: Any) -> Any | None:
    """Safely extract local rigid-object vertices without invoking DexSim's empty-mesh segfault path."""
    import numpy as np

    entities = getattr(obj, "_entities", None)
    if entities:
        ent0 = entities[0]
        get_mesh = getattr(ent0, "get_mesh", None)
        if callable(get_mesh):
            for mesh_type in ("collision", "visual"):
                try:
                    verts, _ = get_mesh(mesh_type)
                    arr = np.asarray(verts, dtype=np.float32)
                    if arr.ndim == 2 and arr.shape[0] > 0 and arr.shape[1] == 3:
                        return arr
                except Exception:
                    continue
            return None

    verts_fn = getattr(obj, "get_vertices", None)
    if callable(verts_fn):
        verts = verts_fn(env_ids=[0], scale=True)
        if hasattr(verts, "ndim") and verts.numel() > 0:
            v = verts[0] if verts.ndim == 3 else verts
            return v.detach().cpu().float().numpy()
    return None


def _snapshot_scene_geometry(sim: Any, robot: Any) -> dict[str, Any]:
    """Collect compact read-only object bounds, articulation limits, and EEF state at reset."""
    rigid_info: dict[str, Any] = {}
    rigid_getter = getattr(sim, "get_rigid_object_uid_list", None)
    if callable(rigid_getter):
        for uid in rigid_getter():
            obj = sim.get_rigid_object(uid)
            if obj is None or getattr(obj, "is_non_dynamic", False):
                continue
            entry: dict[str, Any] = {}
            try:
                v_np = _rigid_local_vertices(obj)
                if v_np is not None and len(v_np) > 0:
                    lo = v_np.min(axis=0).tolist()
                    hi = v_np.max(axis=0).tolist()
                    ext = [hi[i] - lo[i] for i in range(3)]
                    entry["local_aabb_min"] = [round(float(x), 4) for x in lo]
                    entry["local_aabb_max"] = [round(float(x), 4) for x in hi]
                    entry["extents_m"] = [round(float(x), 4) for x in ext]
            except Exception:
                pass
            if "extents_m" not in entry:
                shape = getattr(getattr(obj, "cfg", None), "shape", None)
                size = getattr(shape, "size", None)
                if size is not None and len(size) == 3:
                    entry["extents_m"] = [round(float(x), 4) for x in size]
            if entry:
                rigid_info[str(uid)] = entry

    art_info: dict[str, Any] = {}
    art_getter = getattr(sim, "get_articulation_uid_list", None)
    if callable(art_getter):
        for uid in art_getter():
            art = sim.get_articulation(uid)
            if art is None:
                continue
            entry = {}
            try:
                jnames = list(
                    getattr(art, "active_joint_names", None)
                    or getattr(art, "joint_names", ())
                    or ()
                )
                if jnames:
                    entry["joint_names"] = [str(n) for n in jnames]
                qpos = art.get_qpos()[0].detach().cpu().tolist()
                entry["qpos"] = [round(float(v), 4) for v in qpos]
                lim_fn = getattr(art, "get_qpos_limits", None)
                if callable(lim_fn):
                    lim = lim_fn()[0].detach().cpu().tolist()
                    entry["qpos_limits"] = [
                        [round(float(lo), 4), round(float(hi), 4)] for lo, hi in lim
                    ]
            except Exception:
                pass
            if entry:
                art_info[str(uid)] = entry

    eef_info: dict[str, Any] = {}
    control_parts = getattr(robot, "control_parts", None) or {}
    if isinstance(control_parts, Mapping):
        for part in sorted(control_parts):
            part_l = str(part).lower()
            is_eef = "eef" in part_l or "gripper" in part_l or "hand" in part_l
            is_arm = "arm" in part_l and "dual" not in part_l
            if not (is_eef or is_arm):
                continue
            p_entry: dict[str, Any] = {}
            try:
                if is_eef:
                    q = robot.get_qpos(name=part)[0].detach().cpu().tolist()
                    p_entry["qpos"] = [round(float(v), 4) for v in q]
                    lim_fn = getattr(robot, "get_qpos_limits", None)
                    if callable(lim_fn):
                        ids_fn = getattr(robot, "get_joint_ids", None)
                        jids = ids_fn(name=part) if callable(ids_fn) else None
                        lim = (
                            lim_fn(joint_ids=jids)[0].detach().cpu().tolist()
                            if jids is not None
                            else None
                        )
                        if lim is not None:
                            p_entry["qpos_limits"] = [
                                [round(float(lo), 4), round(float(hi), 4)]
                                for lo, hi in lim
                            ]
                if is_arm and callable(getattr(robot, "compute_fk", None)):
                    q_arm = robot.get_qpos(name=part)
                    fk = (
                        robot.compute_fk(qpos=q_arm, name=part, to_matrix=True)[0]
                        .detach()
                        .cpu()
                        .float()
                    )
                    p_entry["tcp_pos_m"] = [
                        round(float(v), 4) for v in fk[:3, 3].tolist()
                    ]
                    p_entry["tcp_z_axis"] = [
                        round(float(v), 4) for v in fk[:3, 2].tolist()
                    ]
            except Exception:
                pass
            if p_entry:
                eef_info[str(part)] = p_entry

    return {
        "rigid_objects": rigid_info,
        "articulations": art_info,
        "robot_parts": eef_info,
    }


def _sample_trace_point(
    sim: Any,
    robot: Any,
    *,
    step: int,
    arm_parts: Sequence[str],
    eef_parts: Sequence[str],
) -> dict[str, Any]:
    """Capture one lightweight step snapshot for failing-segment trajectory debugging."""
    sample: dict[str, Any] = {"step": int(step)}
    tcp_map: dict[str, dict[str, list[float]]] = {}
    for part in arm_parts:
        try:
            q_arm = robot.get_qpos(name=part)
            fk = (
                robot.compute_fk(qpos=q_arm, name=part, to_matrix=True)[0]
                .detach()
                .cpu()
                .float()
            )
            tcp_map[part] = {
                "pos": [round(float(v), 4) for v in fk[:3, 3].tolist()],
                "z": [round(float(v), 3) for v in fk[:3, 2].tolist()],
            }
        except Exception:
            pass
    if tcp_map:
        sample["tcp"] = tcp_map

    eef_map: dict[str, list[float]] = {}
    for part in eef_parts:
        try:
            q = robot.get_qpos(name=part)[0].detach().cpu().tolist()
            eef_map[part] = [round(float(v), 4) for v in q]
        except Exception:
            pass
    if eef_map:
        sample["eef_qpos"] = eef_map

    rigid_pos: dict[str, list[float]] = {}
    rigid_getter = getattr(sim, "get_rigid_object_uid_list", None)
    if callable(rigid_getter):
        for uid in rigid_getter():
            obj = sim.get_rigid_object(uid)
            if obj is None or getattr(obj, "is_non_dynamic", False):
                continue
            try:
                p = obj.get_local_pose()[0, :3].detach().cpu().tolist()
                rigid_pos[str(uid)] = [round(float(v), 4) for v in p]
            except Exception:
                pass
    if rigid_pos:
        sample["rigid_pos"] = rigid_pos

    art_q = _snapshot_articulation_qpos(sim)
    if art_q:
        sample["art_qpos"] = art_q
    return sample


def _subsample_trace(
    samples: Sequence[dict[str, Any]], max_points: int = 8
) -> list[dict[str, Any]]:
    """Return up to ``max_points`` evenly spaced trace points keeping first and last."""
    n = len(samples)
    if n <= max_points:
        return list(samples)
    if max_points <= 1:
        return [samples[-1]]
    indices = sorted({round(i * (n - 1) / (max_points - 1)) for i in range(max_points)})
    return [samples[i] for i in indices]


def inspect_grasp_coverage(
    env: Any, program: Any, adapter: Any
) -> list[dict[str, Any]]:
    """Audit sampled-grasp cache status and live approach-cone coverage (read-only).

    Uses ``_program_grasp_inputs(..., for_visualization=True)`` and
    ``ValidatedGraspCache._lookup`` without ever writing or precomputing caches.

    Args:
        env: Live environment owned by the caller.
        program: Task Program whose grasp inputs are being inspected.
        adapter: Active simulation adapter with registered scene bindings.

    Returns:
        Per-target cache and directional coverage records.
    """
    import torch
    from embodichain.lab.gym.envs.task_program._grasp_preparation import (
        _program_grasp_inputs,
    )
    from embodichain.lab.sim.affordance.grasp.cache import _MissingLabelKey
    from embodichain.lab.sim.affordance.grasp.config import (
        DEFAULT_TCP_APPROACH_TOLERANCE_DEG,
        VALIDATION_REVISION,
    )

    records: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    try:
        assembly = adapter.assemble_runtime(program.integration)
        recorded = frozenset(
            source.call_index
            for source in getattr(adapter, "configured_nominal_sources", ())
            if getattr(source, "refinement", None) is not None
            and getattr(source, "gripper_mode", None) == "recorded"
        )
        sim = env.unwrapped.sim
        rigid_uids = _rigid_uids(adapter)
        for src in _program_grasp_inputs(
            assembly,
            program,
            for_visualization=True,
            recorded_refinements=recorded,
        ):
            for opened, closed in src.commands:
                cache = src.cache.with_commands(
                    torch.stack((opened, closed)).detach().cpu()
                )
                key, _urdf, _sig, _alg = cache._label_job(
                    src.affordance.mesh_vertices,
                    src.affordance.mesh_triangles,
                    src.affordance.validation_attrs,
                    src.pose_adjustment,
                )
                dedup = (src.hand, src.target, key)
                if dedup in seen:
                    continue
                seen.add(dedup)

                tol_deg = (
                    float(src.approach.tcp_tolerance_deg)
                    if src.approach is not None
                    and src.approach.tcp_tolerance_deg is not None
                    else float(DEFAULT_TCP_APPROACH_TOLERANCE_DEG)
                )
                approach_dirs = (
                    src.approach.directions.detach().cpu().float()
                    if src.approach is not None
                    else None
                )
                link_local = bool(src.approach.link_local) if src.approach else False

                entry: dict[str, Any] = {
                    "hand": src.hand,
                    "target": src.target,
                    "cache_key": key,
                    "expected_validation_revision": VALIDATION_REVISION,
                    "link_local": link_local,
                    "tcp_tolerance_deg": round(tol_deg, 2),
                    "approach_directions": (
                        [
                            [round(float(x), 4) for x in row]
                            for row in approach_dirs.tolist()
                        ]
                        if approach_dirs is not None
                        else None
                    ),
                }
                try:
                    loaded, _, _ = cache._lookup(
                        src.affordance.mesh_vertices,
                        src.affordance.mesh_triangles,
                        src.affordance.validation_attrs,
                        src.pose_adjustment,
                    )
                    poses = loaded.get("grasp_pose")
                    if poses is None:
                        poses = loaded.get("poses")
                    n_total = (
                        int(poses.shape[0]) if isinstance(poses, torch.Tensor) else 0
                    )
                    entry["cache_status"] = "present"
                    entry["total_grasps"] = n_total

                    if n_total > 0 and approach_dirs is not None:
                        tcp_z = torch.nn.functional.normalize(
                            poses[:, :3, 2].float().cpu(), dim=-1
                        )
                        # Resolve object rotation if world-frame approach direction.
                        obj_rot = None
                        if not link_local:
                            uid = rigid_uids.get(src.target, src.target)
                            obj = sim.get_rigid_object(uid)
                            if obj is None and callable(
                                getattr(sim, "get_articulation", None)
                            ):
                                obj = sim.get_articulation(uid)
                            if obj is None:
                                raise ValueError(
                                    f"Cannot resolve world-frame approach for {src.target!r} (uid={uid!r})"
                                )
                            obj_pose = (
                                obj.get_local_pose(to_matrix=True)[0]
                                .detach()
                                .cpu()
                                .float()
                            )
                            obj_rot = obj_pose[:3, :3]
                        per_grasp_min_angles: torch.Tensor | None = None
                        for d_vec in approach_dirs:
                            if obj_rot is not None:
                                local_d = (d_vec.unsqueeze(0) @ obj_rot).squeeze(0)
                            else:
                                local_d = d_vec
                            local_d = torch.nn.functional.normalize(local_d, dim=-1)
                            cos_vals = torch.clamp(tcp_z @ local_d, -1.0, 1.0)
                            angles_deg = torch.rad2deg(torch.acos(cos_vals))
                            per_grasp_min_angles = (
                                angles_deg
                                if per_grasp_min_angles is None
                                else torch.minimum(per_grasp_min_angles, angles_deg)
                            )
                        if per_grasp_min_angles is not None:
                            entry["in_cone_grasps"] = int(
                                (per_grasp_min_angles <= tol_deg + 1e-6).sum().item()
                            )
                            entry["min_angle_deg"] = round(
                                float(per_grasp_min_angles.min().item()), 2
                            )
                        else:
                            entry["in_cone_grasps"] = 0
                            entry["min_angle_deg"] = 180.0
                    else:
                        entry["in_cone_grasps"] = None
                        entry["min_angle_deg"] = None
                except _MissingLabelKey as miss:
                    entry["cache_status"] = "missing_key"
                    entry["total_grasps"] = 0
                    entry["in_cone_grasps"] = 0
                    entry["error"] = str(miss)[:320]
                except Exception as err:
                    entry["cache_status"] = "error"
                    entry["error"] = f"{type(err).__name__}: {err}"[:320]
                records.append(entry)
    except Exception as err:
        records.append(
            {
                "cache_status": "inspection_error",
                "error": f"{type(err).__name__}: {err}"[:320],
            }
        )
    return records


def _manipulated_objects(runtime: Mapping[str, Any]) -> set[str]:
    """Identify motion subjects, not placement supports or destination frames."""
    objects: set[str] = set()
    for branch in (runtime.get("branches") or {}).values():
        objects.update(_manipulated_objects(branch))
    calls = list(runtime.get("calls") or ())
    calls.extend(item.get("call") for item in runtime.get("workflow_recoveries") or ())
    for trace in calls:
        if not isinstance(trace, Mapping):
            continue
        entered = (trace.get("masks") or {}).get("entered")
        if entered and not entered[0]:
            continue
        call = trace.get("call") or {}
        args = call.get("arguments") or {}
        # Registered calls wrap their payload; built-ins serialize a SceneObjectRef.
        subject = (args.get("arguments") or args).get("object")
        if isinstance(subject, Mapping):
            subject = subject.get("entity_id")
        if isinstance(subject, str):
            objects.add(subject)
        elif trace.get("skill_id") == "move_held_object":
            # Only the participating hand's load moves, not every held object.
            policy = trace.get("resolved_core_policy") or {}
            keys = {
                ep.get("task_state_key") or ep["resource_id"]
                for ep in policy.get("endpoints", ())
            }
            held = (runtime.get("task_state") or {}).get("held_objects", ())
            for item in held:
                active = item.get("active_mask")
                if item["resource_id"] in keys and (not active or active[0]):
                    objects.add(item["object_id"])
    return objects


_TERMINAL_EVENT_TOKENS = (
    "fail",
    "lost",
    "error",
    "timeout",
    "exhaust",
    "abort",
    "recovery",
    "tracking",
    "violat",
    "reject",
    "cancel",
)


def extract_terminal_events(
    runtime: Mapping[str, Any], *, max_events: int = 4
) -> list[dict[str, Any]]:
    """Extract compact diagnostic terminal/failure events from a Task Program runtime trace.

    Args:
        runtime: Recorded runtime metadata for a segment.
        max_events: Maximum number of events to include.

    Returns:
        Bounded event records relevant to termination or recovery.
    """
    raw_events: list[Mapping[str, Any]] = []

    def _collect(node: Mapping[str, Any]) -> None:
        for branch in (node.get("branches") or {}).values():
            if isinstance(branch, Mapping):
                _collect(branch)
        for ev in node.get("events") or ():
            if isinstance(ev, Mapping):
                raw_events.append(ev)
        for call in node.get("calls") or ():
            if isinstance(call, Mapping):
                for ev in call.get("events") or ():
                    if isinstance(ev, Mapping):
                        raw_events.append(ev)
        for rec in node.get("workflow_recoveries") or ():
            if isinstance(rec, Mapping) and isinstance(rec.get("call"), Mapping):
                for ev in rec["call"].get("events") or ():
                    if isinstance(ev, Mapping):
                        raw_events.append(ev)

    _collect(runtime)
    selected: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for ev in raw_events:
        kind = str(ev.get("kind") or "")
        fcode = ev.get("failure_code")
        msg = str(ev.get("message") or "").strip()
        if not fcode and not any(tok in kind.lower() for tok in _TERMINAL_EVENT_TOKENS):
            continue
        # Skip boilerplate wrapper when a more specific preceding event exists.
        if (
            kind == "session_failed"
            and msg == "No environment remains eligible for execution."
            and selected
        ):
            continue
        sig = (kind, str(fcode or ""), msg[:160])
        if sig in seen:
            continue
        seen.add(sig)
        item: dict[str, Any] = {"kind": kind}
        if fcode:
            item["failure_code"] = str(fcode)
        if ev.get("skill_id"):
            item["skill_id"] = str(ev["skill_id"])
        if ev.get("segment_name"):
            item["segment_name"] = str(ev["segment_name"])
        if msg:
            item["message"] = msg[:240]
        selected.append(item)
    return selected[-max_events:]


def _extract_segment_diag(
    seg_res: Any,
    *,
    before_poses: Mapping[str, Sequence[float]],
    after_poses: Mapping[str, Sequence[float]],
    reset_poses: Mapping[str, Sequence[float]],
    joint_continuity: Mapping[str, Any],
    rigid_uids: Mapping[str, str],
    disturbance_pos_m: float,
    disturbance_rot_deg: float,
) -> dict[str, Any]:
    meta = seg_res.metadata or {}
    rt = meta.get("runtime") or {}
    rt_failures = [
        {
            "code": item.get("code"),
            "semantic_id": item.get("semantic_id"),
            "message": str(item.get("message", ""))[:320],
        }
        for item in (rt.get("failures") or [])
        if isinstance(item, Mapping)
    ]
    terminal_events = extract_terminal_events(rt) if not bool(seg_res.success) else []
    plan_failures: list[dict[str, Any]] = []
    for call in rt.get("calls") or []:
        if not isinstance(call, Mapping):
            continue
        attempts = call.get("plan_attempts") or []
        if attempts and isinstance(attempts[-1], Mapping):
            diag = attempts[-1].get("planner_diagnostics") or {}
            if diag.get("failure") or diag.get("messages"):
                plan_failures.append(
                    {
                        "semantic_id": call.get("semantic_id"),
                        "backend": diag.get("backend"),
                        "failure": diag.get("failure"),
                        "messages": [
                            str(m)[:240] for m in (diag.get("messages") or [])[:4]
                        ],
                    }
                )
    validation = meta.get("validation") or {}
    validators = [
        {
            "kind": v.get("kind"),
            "result_mask": v.get("result_mask"),
            "result": v.get("result"),
        }
        for v in (validation.get("validators") or [])
        if isinstance(v, Mapping)
    ]
    post_policies = [
        {
            "kind": p.get("kind"),
            "result_mask": p.get("result_mask"),
            "result": p.get("result"),
        }
        for p in (meta.get("post_policies") or [])
        if isinstance(p, Mapping)
    ]
    subjects = {rigid_uids.get(name, name) for name in _manipulated_objects(rt)}
    target_uid = getattr(seg_res, "target_uid", None)
    if target_uid is None and len(subjects) == 1:
        target_uid = next(iter(subjects))
    displacements, disturbances = compute_object_displacements(
        before_poses,
        after_poses,
        reset_poses,
        target_uid=target_uid,
        disturbance_pos_m=disturbance_pos_m,
        disturbance_rot_deg=disturbance_rot_deg,
    )
    return {
        "segment_id": int(seg_res.segment_id),
        "name": seg_res.name,
        "target_uid": target_uid,
        "success": bool(seg_res.success),
        "outcome_kind": getattr(seg_res, "outcome_kind", None)
        or ("succeeded" if seg_res.success else "failed"),
        "failure_reason": seg_res.failure_reason,
        "start_step": int(seg_res.start_step),
        "end_step": int(seg_res.end_step),
        "steps": int(seg_res.end_step) - int(seg_res.start_step),
        "runtime_failures": rt_failures,
        "terminal_events": terminal_events,
        "plan_failures": plan_failures,
        "validators": validators,
        "post_policies": post_policies,
        "joint_continuity": dict(joint_continuity),
        "object_displacements": displacements,
        "unintended_disturbances": [
            d for d in disturbances if d["uid"] not in subjects
        ],
    }


def diagnose_live_env(
    env: Any,
    *,
    seed: int,
    selector_path: Path,
    renderer: str = "no-render",
    renderer_reason: str = "",
    disturbance_pos_m: float = DEFAULT_DISTURBANCE_POS_M,
    disturbance_rot_deg: float = DEFAULT_DISTURBANCE_ROT_DEG,
    skip_reset: bool = False,
    custom_segments: Any = None,
    start_segment_index: int = 0,
    initial_reset_rigid: Mapping[str, Sequence[float]] | None = None,
    initial_seg_poses: Mapping[str, Sequence[float]] | None = None,
    on_segment_state: Any = None,
) -> dict[str, Any]:
    """Run one complete read-only physical diagnosis pass on a live ``EmbodiedEnv``.

    Does not modify environment assets, grasp caches, or deployment files.
    When ``skip_reset`` and ``custom_segments`` are supplied (used by resident
    segment-checkpoint resume), executes only the resumed segment suffix while
    still reporting joint continuity, displacements, final acceptance, and
    first-failure classification.

    Args:
        env: Live environment owned by the caller.
        seed: Episode seed.
        selector_path: Path to the runnable Task Program deployment.
        renderer: Rendering mode for the simulated scene.
        renderer_reason: Explanation for the selected rendering mode.
        disturbance_pos_m: Translation threshold for flagging disturbance, in meters.
        disturbance_rot_deg: Rotation threshold for flagging disturbance, in degrees.
        skip_reset: Continue from the caller's restored state instead of resetting.
        custom_segments: Segment sequence to execute in place of the full program.
        start_segment_index: Index of the first segment in the original program.
        initial_reset_rigid: Original reset poses keyed by rigid object ID.
        initial_seg_poses: Reference poses at the start of the resumed segment.
        on_segment_state: Optional callback for capturing segment boundary states.

    Returns:
        Segment traces, measurements and first-failure evidence.
    """
    import torch
    from embodichain.lab.gym.envs.demo import execute_demo_episode

    started = time.monotonic()
    target_env = env.unwrapped
    sim = target_env.sim
    robot = target_env.robot

    if not skip_reset:
        env.reset(seed=seed, options={"save_data": False})
    current_rigid = _snapshot_rigid_poses(sim)
    reset_rigid = (
        {str(k): [float(v) for v in vals] for k, vals in initial_reset_rigid.items()}
        if initial_reset_rigid is not None
        else dict(current_rigid)
    )
    reset_art = _snapshot_articulation_qpos(sim)
    scene_geometry = _snapshot_scene_geometry(sim, robot)

    adapter = getattr(target_env, "_task_program_adapter", None)
    rigid_uids = _rigid_uids(adapter)
    tp_cfg = getattr(target_env.cfg, "task_program", None)
    compiled = (
        target_env.compile_task_program(tp_cfg)
        if adapter is not None and tp_cfg is not None
        else None
    )

    grasp_coverage = (
        inspect_grasp_coverage(env, compiled, adapter)
        if compiled is not None and adapter is not None
        else []
    )

    joint_names = list(getattr(robot, "joint_names", ()))
    control_parts = sorted(getattr(robot, "control_parts", {}).keys())
    arm_parts = [
        p for p in control_parts if "arm" in p.lower() and "dual" not in p.lower()
    ]
    eef_parts = [
        p
        for p in control_parts
        if any(tok in p.lower() for tok in ("eef", "gripper", "hand"))
    ]
    qpos_limits = getattr(getattr(robot, "body_data", None), "qpos_limits", None)
    if isinstance(qpos_limits, torch.Tensor):
        limits_cpu = qpos_limits[0].detach().cpu().float()
    else:
        limits_cpu = None

    seg_before_poses = (
        {str(k): [float(v) for v in vals] for k, vals in initial_seg_poses.items()}
        if initial_seg_poses is not None
        else dict(current_rigid)
    )
    prev_qpos = robot.get_qpos()[0].detach().cpu().float().clone()
    seg_max_jump = 0.0
    seg_max_jump_joint = None
    seg_max_jump_step = None
    seg_min_limit_margin = float("inf")
    seg_min_limit_joint = None
    seg_nonfinite = 0
    step_counter = 0
    seg_step_counter = 0
    seg_trace_buf: list[dict[str, Any]] = []

    def _reset_seg_joint_stats() -> None:
        nonlocal seg_max_jump, seg_max_jump_joint, seg_max_jump_step
        nonlocal seg_min_limit_margin, seg_min_limit_joint, seg_nonfinite, prev_qpos
        nonlocal seg_step_counter
        prev_qpos = robot.get_qpos()[0].detach().cpu().float().clone()
        seg_max_jump = 0.0
        seg_max_jump_joint = None
        seg_max_jump_step = None
        seg_min_limit_margin = float("inf")
        seg_min_limit_joint = None
        seg_nonfinite = 0
        seg_step_counter = 0
        seg_trace_buf.clear()

    def step_observer(_active: tuple[bool, ...], _action: Any, _obs: Any) -> None:
        nonlocal prev_qpos, seg_max_jump, seg_max_jump_joint, seg_max_jump_step
        nonlocal seg_min_limit_margin, seg_min_limit_joint, seg_nonfinite
        nonlocal step_counter, seg_step_counter
        step_counter += 1
        seg_step_counter += 1
        if seg_step_counter == 1 or seg_step_counter % 4 == 0:
            seg_trace_buf.append(
                _sample_trace_point(
                    sim,
                    robot,
                    step=step_counter,
                    arm_parts=arm_parts,
                    eef_parts=eef_parts,
                )
            )
        q = robot.get_qpos()[0].detach().cpu().float().clone()
        if not bool(torch.isfinite(q).all()):
            seg_nonfinite += 1
            return
        dq = (q - prev_qpos).abs()
        max_val, max_idx = dq.max(dim=0)
        mv = float(max_val.item())
        if mv > seg_max_jump:
            seg_max_jump = mv
            j_idx = int(max_idx.item())
            seg_max_jump_joint = (
                joint_names[j_idx] if j_idx < len(joint_names) else f"joint_{j_idx}"
            )
            seg_max_jump_step = step_counter
        if limits_cpu is not None and limits_cpu.shape[0] == q.shape[0]:
            low_m = q - limits_cpu[:, 0]
            high_m = limits_cpu[:, 1] - q
            margins = torch.minimum(low_m, high_m)
            min_val, min_idx = margins.min(dim=0)
            min_v = float(min_val.item())
            if min_v < seg_min_limit_margin:
                seg_min_limit_margin = min_v
                j_idx = int(min_idx.item())
                seg_min_limit_joint = (
                    joint_names[j_idx] if j_idx < len(joint_names) else f"joint_{j_idx}"
                )
        prev_qpos = q

    segment_diags: list[dict[str, Any]] = []

    def on_segment_completed(seg_res: Any) -> None:
        nonlocal seg_before_poses
        after_poses = _snapshot_rigid_poses(sim)
        continuity = {
            "max_step_joint_delta_rad": round(seg_max_jump, 4),
            "max_step_joint_name": seg_max_jump_joint,
            "max_step_index": seg_max_jump_step,
            "min_joint_limit_margin_rad": (
                round(seg_min_limit_margin, 4)
                if math.isfinite(seg_min_limit_margin)
                else None
            ),
            "min_limit_joint_name": seg_min_limit_joint,
            "nonfinite_steps": seg_nonfinite,
        }
        diag_row = _extract_segment_diag(
            seg_res,
            before_poses=seg_before_poses,
            after_poses=after_poses,
            reset_poses=reset_rigid,
            joint_continuity=continuity,
            rigid_uids=rigid_uids,
            disturbance_pos_m=disturbance_pos_m,
            disturbance_rot_deg=disturbance_rot_deg,
        )
        if not bool(seg_res.success):
            final_pt = _sample_trace_point(
                sim,
                robot,
                step=step_counter,
                arm_parts=arm_parts,
                eef_parts=eef_parts,
            )
            if not seg_trace_buf or seg_trace_buf[-1]["step"] != final_pt["step"]:
                seg_trace_buf.append(final_pt)
            if seg_trace_buf:
                diag_row["trace_samples"] = _subsample_trace(
                    seg_trace_buf, max_points=8
                )
        prog_seg_idx = (seg_res.metadata or {}).get("program_segment_index")
        if isinstance(prog_seg_idx, int):
            diag_row["segment_id"] = prog_seg_idx
        elif start_segment_index > 0:
            diag_row["segment_id"] = int(seg_res.segment_id) + start_segment_index
        segment_diags.append(diag_row)
        if on_segment_state is not None:
            on_segment_state(
                seg_res,
                program_segment_index=int(diag_row["segment_id"]),
                reset_rigid=reset_rigid,
                after_poses=after_poses,
            )
        seg_before_poses = after_poses
        _reset_seg_joint_stats()

    ep_res = execute_demo_episode(
        env,
        segments=custom_segments,
        step_observer=step_observer,
        on_segment_completed=on_segment_completed,
    )

    final_acceptance: dict[str, Any] | None = None
    final_rules = getattr(target_env, "_final_acceptance_rules", ())
    if final_rules:
        try:
            from embodichain.lab.gym.envs.task_program._final_acceptance import (
                _rule_report,
            )

            accepted_mask, completion_mask, measurement = (
                target_env._evaluate_final_task_acceptance()
            )
            conds: dict[str, Any] = {}
            if measurement is not None:
                raw_conds = getattr(measurement, "conditions", None)
                if isinstance(raw_conds, Mapping):
                    for cname, cres in raw_conds.items():
                        conds[str(cname)] = {
                            "status": getattr(cres, "status", None),
                            "reason": getattr(cres, "reason", None),
                            "metrics": {
                                str(k): (
                                    float(v[0].item())
                                    if isinstance(v, torch.Tensor) and v.numel() >= 1
                                    else v
                                )
                                for k, v in (
                                    getattr(cres, "metrics", None) or {}
                                ).items()
                            },
                        }
                elif isinstance(raw_conds, Sequence):
                    for idx, cres in enumerate(raw_conds):
                        ref = (
                            str(final_rules[idx][0])
                            if idx < len(final_rules)
                            else f"rule_{idx}"
                        )
                        try:
                            rule_entry = _rule_report(cres)
                        except Exception:
                            status_val = getattr(cres, "status", None)
                            if (
                                isinstance(status_val, torch.Tensor)
                                and status_val.numel() >= 1
                            ):
                                status_val = int(status_val[0].item())
                            rule_entry = {"status": status_val}
                        st_row = rule_entry.get("status")
                        if isinstance(st_row, (list, tuple)):
                            st_row = st_row[0] if st_row else None
                        if st_row != "satisfied" and idx < len(final_rules):
                            _annotate_failed_rule_margins(
                                final_rules[idx][1],
                                getattr(measurement, "frame", None),
                                rule_entry,
                            )
                        conds[ref] = rule_entry
            final_acceptance = {
                "accepted": bool(accepted_mask[0].item()),
                "program_completed": bool(completion_mask[0].item()),
                "physical_satisfied": bool(
                    measurement is not None and bool(measurement.satisfied[0].item())
                ),
                "conditions": conds,
            }
        except Exception as err:
            final_acceptance = {
                "accepted": False,
                "physical_satisfied": False,
                "error": f"{type(err).__name__}: {err}",
            }

    first_failure = classify_first_failure(
        grasp_coverage=grasp_coverage,
        segments=segment_diags,
        episode_completed=bool(ep_res.completed),
        episode_success=bool(ep_res.all_success),
        terminal_reason=ep_res.terminal_reason,
        final_acceptance=final_acceptance,
    )
    if first_failure.get("segment_index") is not None and 0 <= int(
        first_failure["segment_index"]
    ) < len(segment_diags):
        first_failure["segment_index"] = int(
            segment_diags[int(first_failure["segment_index"])]["segment_id"]
        )

    final_rigid = seg_before_poses
    final_art = _snapshot_articulation_qpos(sim)
    return {
        "schema": SCHEMA_VERSION,
        "deployment": str(selector_path),
        "seed": int(seed),
        "renderer": renderer,
        "renderer_reason": renderer_reason,
        "robot_uid": getattr(robot, "uid", None),
        "control_parts": sorted(getattr(robot, "control_parts", {}).keys()),
        "wall_s": round(time.monotonic() - started, 3),
        "completed": bool(ep_res.completed),
        "success": bool(ep_res.all_success),
        "terminal_reason": ep_res.terminal_reason,
        "total_steps": int(ep_res.length),
        "segments_passed": sum(1 for s in segment_diags if s["success"]),
        "segments_total": len(segment_diags),
        "first_failure": first_failure,
        "grasp_coverage": grasp_coverage,
        "reset_rigid_poses": {
            uid: [round(v, 4) for v in pose] for uid, pose in reset_rigid.items()
        },
        "final_rigid_poses": {
            uid: [round(v, 4) for v in pose] for uid, pose in final_rigid.items()
        },
        "reset_articulation_qpos": reset_art,
        "final_articulation_qpos": final_art,
        "scene_geometry": scene_geometry,
        "final_acceptance": final_acceptance,
        "segments": segment_diags,
    }


def _close_env_safely(env: Any) -> None:
    """Close an ``EmbodiedEnv`` without letting ``SimulationManager.destroy`` call ``os._exit``."""
    target = getattr(env, "unwrapped", env)
    try:
        target.close(exit_process=False)
    except TypeError:
        env.close()


def run_diagnosis_in_process(
    selector_path: Path,
    *,
    seed: int = 0,
    device: str | None = None,
    renderer: str = "auto",
    disable_sensor: bool = True,
    disturbance_pos_m: float = DEFAULT_DISTURBANCE_POS_M,
    disturbance_rot_deg: float = DEFAULT_DISTURBANCE_ROT_DEG,
) -> dict[str, Any]:
    """Build a fresh environment in-process, run read-only physical diagnosis, and close cleanly.

    Args:
        selector_path: Path to the runnable Task Program deployment.
        seed: Episode seed.
        device: Simulation device, such as cpu or cuda:0.
        renderer: Rendering mode for the simulated scene.
        disable_sensor: Whether to disable simulation sensors.
        disturbance_pos_m: Translation threshold for flagging disturbance, in meters.
        disturbance_rot_deg: Rotation threshold for flagging disturbance, in degrees.

    Returns:
        Diagnostic observations and outcome for the requested seed.
    """
    selector_path = selector_path.resolve(strict=True)
    started = time.monotonic()
    try:
        raw_selector = yaml.safe_load(selector_path.read_text(encoding="utf-8")) or {}
        env_ref = raw_selector.get("environment")
        from embodichain.utils.config_paths import resolve_config_path

        if isinstance(env_ref, Mapping) and isinstance(env_ref.get("component"), str):
            env_path = resolve_config_path(
                env_ref["component"], base_dir=selector_path.parent
            )
            env_raw = yaml.safe_load(env_path.read_text(encoding="utf-8")) or {}
        elif isinstance(env_ref, str):
            env_path = resolve_config_path(env_ref, base_dir=selector_path.parent)
            env_raw = yaml.safe_load(env_path.read_text(encoding="utf-8")) or {}
        else:
            env_raw = raw_selector
        resolved_renderer, renderer_reason, _ = resolve_sim_renderer(
            raw_selector, env_raw, override=renderer, disable_sensor=disable_sensor
        )
        physics = str(
            raw_selector.get("physics") or env_raw.get("physics") or "default"
        )
        effective_device = device or ("cuda:0" if physics == "newton" else "cpu")
    except Exception as err:
        return {
            "schema": SCHEMA_VERSION,
            "deployment": str(selector_path),
            "seed": int(seed),
            "wall_s": round(time.monotonic() - started, 3),
            "completed": False,
            "success": False,
            "terminal_reason": "static_decode_failed",
            "first_failure": classify_first_failure(
                static_error=f"{type(err).__name__}: {err}"
            ),
            "grasp_coverage": [],
            "segments": [],
        }

    import gymnasium as gym
    from embodichain.lab.gym.utils.gym_utils import (
        add_env_launcher_args_to_parser,
        build_env_cfg_from_args,
    )
    from embodichain.lab.gym.utils.registration import (
        discover_task_packages,
        execute_init_hooks,
    )

    env = None
    try:
        discover_task_packages()
        execute_init_hooks()
        parser = argparse.ArgumentParser()
        add_env_launcher_args_to_parser(parser, require_gym_config=True)
        argv = [
            "--gym-config",
            str(selector_path),
            "--seed",
            str(seed),
            "--device",
            effective_device,
            "--headless",
            "--renderer",
            resolved_renderer,
            "--filter-dataset-saving",
        ]
        if disable_sensor:
            argv.append("--disable-sensor")
        args = parser.parse_args(argv)
        cfg, merged, kwargs = build_env_cfg_from_args(args)
        env = gym.make(merged["id"], cfg=cfg, **kwargs)
        return diagnose_live_env(
            env,
            seed=seed,
            selector_path=selector_path,
            renderer=resolved_renderer,
            renderer_reason=renderer_reason,
            disturbance_pos_m=disturbance_pos_m,
            disturbance_rot_deg=disturbance_rot_deg,
        )
    except Exception as err:
        return {
            "schema": SCHEMA_VERSION,
            "deployment": str(selector_path),
            "seed": int(seed),
            "renderer": resolved_renderer,
            "renderer_reason": renderer_reason,
            "wall_s": round(time.monotonic() - started, 3),
            "completed": False,
            "success": False,
            "terminal_reason": "diagnosis_exception",
            "first_failure": classify_first_failure(
                static_error=f"{type(err).__name__}: {err}"
            ),
            "grasp_coverage": [],
            "segments": [],
        }
    finally:
        if env is not None:
            _close_env_safely(env)


def run_multi_seed_diagnosis_in_process(
    selector_path: Path,
    *,
    seeds: Sequence[int],
    device: str | None = None,
    renderer: str = "auto",
    disable_sensor: bool = True,
    disturbance_pos_m: float = DEFAULT_DISTURBANCE_POS_M,
    disturbance_rot_deg: float = DEFAULT_DISTURBANCE_ROT_DEG,
) -> dict[str, Any]:
    """Build one live environment in-process and aggregate diagnosis across multiple seeds.

    Args:
        selector_path: Path to the runnable Task Program deployment.
        seeds: Episode seeds in evaluation order.
        device: Simulation device, such as cpu or cuda:0.
        renderer: Rendering mode for the simulated scene.
        disable_sensor: Whether to disable simulation sensors.
        disturbance_pos_m: Translation threshold for flagging disturbance, in meters.
        disturbance_rot_deg: Rotation threshold for flagging disturbance, in degrees.

    Returns:
        Aggregated evidence for the requested seeds.
    """
    seed_list = [int(s) for s in seeds]
    if not seed_list:
        raise ValueError("seeds must be non-empty")
    selector_path = selector_path.resolve(strict=True)
    started = time.monotonic()
    try:
        raw_selector = yaml.safe_load(selector_path.read_text(encoding="utf-8")) or {}
        env_ref = raw_selector.get("environment")
        from embodichain.utils.config_paths import resolve_config_path

        if isinstance(env_ref, Mapping) and isinstance(env_ref.get("component"), str):
            env_path = resolve_config_path(
                env_ref["component"], base_dir=selector_path.parent
            )
            env_raw = yaml.safe_load(env_path.read_text(encoding="utf-8")) or {}
        elif isinstance(env_ref, str):
            env_path = resolve_config_path(env_ref, base_dir=selector_path.parent)
            env_raw = yaml.safe_load(env_path.read_text(encoding="utf-8")) or {}
        else:
            env_raw = raw_selector
        resolved_renderer, renderer_reason, _ = resolve_sim_renderer(
            raw_selector, env_raw, override=renderer, disable_sensor=disable_sensor
        )
        physics = str(
            raw_selector.get("physics") or env_raw.get("physics") or "default"
        )
        effective_device = device or ("cuda:0" if physics == "newton" else "cpu")
    except Exception as err:
        per_seed = [
            {
                "schema": SCHEMA_VERSION,
                "deployment": str(selector_path),
                "seed": s,
                "wall_s": round(time.monotonic() - started, 3),
                "completed": False,
                "success": False,
                "terminal_reason": "static_decode_failed",
                "first_failure": classify_first_failure(
                    static_error=f"{type(err).__name__}: {err}"
                ),
                "grasp_coverage": [],
                "segments": [],
            }
            for s in seed_list
        ]
        return aggregate_multi_seed_diagnosis(per_seed)

    import random
    import gymnasium as gym
    import numpy as np
    import torch
    from embodichain.lab.gym.utils.gym_utils import (
        add_env_launcher_args_to_parser,
        build_env_cfg_from_args,
    )
    from embodichain.lab.gym.utils.registration import (
        discover_task_packages,
        execute_init_hooks,
    )

    env = None
    reports: list[dict[str, Any]] = []
    try:
        discover_task_packages()
        execute_init_hooks()
        parser = argparse.ArgumentParser()
        add_env_launcher_args_to_parser(parser, require_gym_config=True)
        argv = [
            "--gym-config",
            str(selector_path),
            "--seed",
            str(seed_list[0]),
            "--device",
            effective_device,
            "--headless",
            "--renderer",
            resolved_renderer,
            "--filter-dataset-saving",
        ]
        if disable_sensor:
            argv.append("--disable-sensor")
        args = parser.parse_args(argv)
        cfg, merged, kwargs = build_env_cfg_from_args(args)
        env = gym.make(merged["id"], cfg=cfg, **kwargs)
        for s in seed_list:
            random.seed(s)
            np.random.seed(s)
            torch.manual_seed(s)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(s)
            rep = diagnose_live_env(
                env,
                seed=s,
                selector_path=selector_path,
                renderer=resolved_renderer,
                renderer_reason=renderer_reason,
                disturbance_pos_m=disturbance_pos_m,
                disturbance_rot_deg=disturbance_rot_deg,
            )
            reports.append(rep)
            env.reset(options={"save_data": False})
    except Exception as err:
        reports.append(
            {
                "schema": SCHEMA_VERSION,
                "deployment": str(selector_path),
                "seed": seed_list[min(len(reports), len(seed_list) - 1)],
                "renderer": resolved_renderer,
                "renderer_reason": renderer_reason,
                "wall_s": round(time.monotonic() - started, 3),
                "completed": False,
                "success": False,
                "terminal_reason": "diagnosis_exception",
                "first_failure": classify_first_failure(
                    static_error=f"{type(err).__name__}: {err}"
                ),
                "grasp_coverage": [],
                "segments": [],
            }
        )
    finally:
        if env is not None:
            _close_env_safely(env)
    return aggregate_multi_seed_diagnosis(reports)


def aggregate_multi_seed_diagnosis(
    reports: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Aggregate per-seed diagnosis reports into cross-seed fragile-segment telemetry.

    Args:
        reports: Individual seed reports for the same deployment.

    Returns:
        Cross-seed outcomes and a summary of fragile segments.
    """
    if not reports:
        raise ValueError("reports must be non-empty")

    first = reports[0]
    seeds_run: list[int] = []
    passed_count = 0
    total_wall_s = 0.0
    layer_counts: dict[str, int] = {}
    per_seed_rows: list[dict[str, Any]] = []

    seg_buckets: dict[int, dict[str, Any]] = {}
    grasp_buckets: dict[tuple[str, str], dict[str, Any]] = {}

    for rep in reports:
        seed = int(rep.get("seed", 0))
        seeds_run.append(seed)
        ok = bool(rep.get("success", False))
        if ok:
            passed_count += 1
        total_wall_s += float(rep.get("wall_s") or 0.0)
        ff = rep.get("first_failure") or {}
        layer = str(ff.get("layer") or LAYER_NONE)
        layer_counts[layer] = layer_counts.get(layer, 0) + 1
        per_seed_rows.append(
            {
                "seed": seed,
                "success": ok,
                "completed": bool(rep.get("completed", False)),
                "segments_passed": int(rep.get("segments_passed") or 0),
                "segments_total": int(rep.get("segments_total") or 0),
                "wall_s": round(float(rep.get("wall_s") or 0.0), 3),
                "first_failure_layer": layer,
                "first_failure_segment": ff.get("segment_index"),
                "first_failure_segment_name": ff.get("segment_name"),
                "first_failure_reason": ff.get("reason"),
            }
        )

        for seg in rep.get("segments") or ():
            if not isinstance(seg, Mapping):
                continue
            seg_id = int(seg.get("segment_id", 0))
            bucket = seg_buckets.setdefault(
                seg_id,
                {
                    "segment_id": seg_id,
                    "name": str(seg.get("name") or f"seg_{seg_id}"),
                    "attempts": 0,
                    "passed": 0,
                    "failed": 0,
                    "failure_seeds": [],
                    "disturbance_seeds": [],
                    "max_joint_jump_rad": 0.0,
                    "min_limit_margin_rad": None,
                    "sample_reasons": [],
                },
            )
            bucket["attempts"] += 1
            if seg.get("success"):
                bucket["passed"] += 1
            else:
                bucket["failed"] += 1
                bucket["failure_seeds"].append(seed)
                reason_bits: list[str] = []
                if seg.get("outcome_kind"):
                    reason_bits.append(str(seg["outcome_kind"]))
                for rf in seg.get("runtime_failures") or ():
                    if isinstance(rf, Mapping) and rf.get("message"):
                        reason_bits.append(str(rf["message"])[:120])
                for pf in seg.get("plan_failures") or ():
                    if isinstance(pf, Mapping) and pf.get("messages"):
                        reason_bits.append(str(pf["messages"][0])[:120])
                summary_reason = " | ".join(reason_bits) or str(
                    seg.get("failure_reason") or "failed"
                )
                if (
                    summary_reason not in bucket["sample_reasons"]
                    and len(bucket["sample_reasons"]) < 3
                ):
                    bucket["sample_reasons"].append(summary_reason)
            if seg.get("unintended_disturbances"):
                bucket["disturbance_seeds"].append(seed)
            jc = seg.get("joint_continuity") or {}
            jump = jc.get("max_step_joint_delta_rad")
            if isinstance(jump, (int, float)):
                bucket["max_joint_jump_rad"] = round(
                    max(bucket["max_joint_jump_rad"], float(jump)), 4
                )
            margin = jc.get("min_joint_limit_margin_rad")
            if isinstance(margin, (int, float)):
                prev = bucket["min_limit_margin_rad"]
                bucket["min_limit_margin_rad"] = (
                    round(float(margin), 4)
                    if prev is None
                    else round(min(float(prev), float(margin)), 4)
                )

        for gc in rep.get("grasp_coverage") or ():
            if not isinstance(gc, Mapping):
                continue
            key = (str(gc.get("hand") or ""), str(gc.get("target") or ""))
            gb = grasp_buckets.setdefault(
                key,
                {
                    "hand": key[0],
                    "target": key[1],
                    "cache_statuses": set(),
                    "in_cone_counts": [],
                },
            )
            if gc.get("cache_status"):
                gb["cache_statuses"].add(str(gc["cache_status"]))
            in_cone = gc.get("in_cone_grasps")
            if isinstance(in_cone, int):
                gb["in_cone_counts"].append(in_cone)

    per_segment: list[dict[str, Any]] = []
    for seg_id in sorted(seg_buckets):
        b = seg_buckets[seg_id]
        attempts = max(1, b["attempts"])
        b["pass_rate"] = round(b["passed"] / attempts, 3)
        per_segment.append(b)

    fragile_segments = sorted(
        [s for s in per_segment if s["failed"] > 0],
        key=lambda s: (s["pass_rate"], s["segment_id"]),
    )
    grasp_summary = [
        {
            "hand": gb["hand"],
            "target": gb["target"],
            "cache_statuses": sorted(gb["cache_statuses"]),
            "min_in_cone_grasps": (
                min(gb["in_cone_counts"]) if gb["in_cone_counts"] else None
            ),
            "max_in_cone_grasps": (
                max(gb["in_cone_counts"]) if gb["in_cone_counts"] else None
            ),
        }
        for _, gb in sorted(grasp_buckets.items())
    ]
    all_passed = passed_count == len(reports)
    return {
        "schema": MULTI_SCHEMA_VERSION,
        "deployment": first.get("deployment"),
        "renderer": first.get("renderer"),
        "seeds_run": seeds_run,
        "passed_count": passed_count,
        "total_count": len(reports),
        "all_passed": all_passed,
        "success": all_passed,
        "total_wall_s": round(total_wall_s, 3),
        "first_failure_layer_counts": layer_counts,
        "fragile_segments": fragile_segments,
        "grasp_coverage_summary": grasp_summary,
        "per_seed": per_seed_rows,
        "per_segment": per_segment,
    }


def format_multi_seed_diagnosis_summary(report: Mapping[str, Any]) -> str:
    """Format a compact cross-seed diagnosis digest highlighting fragile segments.

    Args:
        report: Structured diagnosis to summarize.

    Returns:
        Compact JSON text with seed outcomes and failure patterns.
    """
    compact: dict[str, Any] = {
        "schema": report.get("schema"),
        "renderer": report.get("renderer"),
        "seeds_run": report.get("seeds_run", []),
        "passed_count": report.get("passed_count"),
        "total_count": report.get("total_count"),
        "all_passed": report.get("all_passed"),
        "total_wall_s": report.get("total_wall_s"),
        "first_failure_layer_counts": report.get("first_failure_layer_counts", {}),
        "fragile_segments": report.get("fragile_segments", []),
        "grasp_coverage_summary": report.get("grasp_coverage_summary", []),
        "per_seed": [
            {k: v for k, v in row.items() if v is not None}
            for row in (report.get("per_seed") or ())
            if isinstance(row, Mapping)
        ],
    }
    return json.dumps(compact, ensure_ascii=False, separators=(",", ":"))


def _annotate_failed_rule_margins(spec: Any, frame: Any, entry: dict[str, Any]) -> None:
    """Attach entity bindings and axis-wise containment margin errors (mm) for failed rules."""
    nodes = getattr(spec, "_nodes", None)
    if not nodes:
        return
    frame_fields = getattr(frame, "fields", None)
    if not isinstance(frame_fields, Mapping):
        frame_fields = {}

    diagnostics: dict[str, Any] = {}
    for node_name, node in nodes:
        bindings = getattr(node, "bindings", None)
        kind = getattr(node, "kind", None)
        if not isinstance(bindings, Mapping) or not kind:
            continue
        node_info: dict[str, Any] = {
            "kind": str(kind),
            "bindings": {str(k): str(v) for k, v in bindings.items()},
        }
        if kind in ("corner_containment", "corner_containment_in_object"):
            params = getattr(node, "params", None) or {}
            pose_f = frame_fields.get(bindings.get("pose"))
            ref_f = frame_fields.get(bindings.get("frame"))
            if (
                pose_f is not None
                and ref_f is not None
                and params.get("corners") is not None
                and params.get("lower") is not None
                and params.get("upper") is not None
            ):
                try:
                    import torch
                    from embodichain.lab.evaluation._predicates import (
                        _corners_in_frame,
                    )

                    pose_v = pose_f.values[:1].detach().cpu().float()
                    ref_v = ref_f.values[:1].detach().cpu().float()
                    local_corners = pose_v.new_tensor(
                        params["corners"], dtype=torch.float32
                    )
                    in_ref = _corners_in_frame(pose_v, ref_v, local_corners)[0]
                    tol = float(params.get("tolerance", 0.0))
                    lower = [float(x) - tol for x in params["lower"]]
                    upper = [float(x) + tol for x in params["upper"]]
                    corners_list = []
                    violations_mm = []
                    for pt in in_ref.tolist():
                        corners_list.append([round(float(v), 5) for v in pt])
                        viol = []
                        for axis in range(3):
                            val = float(pt[axis])
                            if val < lower[axis]:
                                viol.append(round((val - lower[axis]) * 1000.0, 2))
                            elif val > upper[axis]:
                                viol.append(round((val - upper[axis]) * 1000.0, 2))
                            else:
                                viol.append(0.0)
                        violations_mm.append(viol)
                    node_info["corners_in_ref_m"] = corners_list
                    node_info["axis_violation_mm"] = violations_mm
                except Exception:
                    pass
        diagnostics[str(node_name)] = node_info
    if diagnostics:
        entry["margin_diagnostics"] = diagnostics


def _compact_final_acceptance(fa: Mapping[str, Any]) -> dict[str, Any]:
    """Keep failed condition details while summarizing passing conditions concisely."""
    out: dict[str, Any] = {
        "accepted": fa.get("accepted"),
        "program_completed": fa.get("program_completed"),
        "physical_satisfied": fa.get("physical_satisfied"),
    }
    if fa.get("error"):
        out["error"] = fa["error"]
    conds = fa.get("conditions")
    if isinstance(conds, Mapping) and conds:
        failed_conds: dict[str, Any] = {}
        passed_names: list[str] = []
        for cname, cval in conds.items():
            if not isinstance(cval, Mapping):
                continue
            st = cval.get("status")
            if isinstance(st, (list, tuple)):
                st = st[0] if st else None
            if st == "satisfied":
                passed_names.append(str(cname))
            else:
                failed_conds[str(cname)] = cval
        if failed_conds:
            out["failed_conditions"] = failed_conds
        if passed_names:
            out["passed_conditions"] = passed_names
    return out


def format_diagnosis_summary(
    report: Mapping[str, Any], *, include_scene_geometry: bool = True
) -> str:
    """Format a compact high-signal JSON digest for CLI or Codex consumption.

    Args:
        report: Structured diagnosis to summarize.
        include_scene_geometry: Include geometry not already delivered to the client.

    Returns:
        Compact JSON text with the main observations and failure evidence.
    """
    ff_raw = report.get("first_failure") or {}
    ff = {k: v for k, v in ff_raw.items() if v is not None and v != {} and v != []}
    if isinstance(ff.get("evidence"), Mapping):
        ev = {
            k: v
            for k, v in ff["evidence"].items()
            if v is not None
            and v != {}
            and v != []
            and k not in ("validators", "post_policies")
        }
        if ev:
            ff["evidence"] = ev
        else:
            ff.pop("evidence", None)

    segments = list(report.get("segments") or [])
    first_failed_trace = None
    for s in segments:
        if not s.get("success") and s.get("trace_samples"):
            first_failed_trace = {
                "segment_id": s.get("segment_id"),
                "segment_name": s.get("name"),
                "samples": list(s["trace_samples"])[:6],
            }
            break

    compact_segments: list[dict[str, Any]] = []
    for s in segments:
        jc = s.get("joint_continuity") or {}
        row: dict[str, Any] = {
            "id": s.get("segment_id"),
            "name": s.get("name"),
            "ok": s.get("success"),
            "steps": s.get("steps"),
        }
        if not s.get("success") and s.get("outcome_kind"):
            row["outcome"] = s.get("outcome_kind")
        if jc.get("max_step_joint_delta_rad") is not None:
            row["max_jump"] = jc.get("max_step_joint_delta_rad")
        if jc.get("min_joint_limit_margin_rad") is not None:
            row["min_margin"] = jc.get("min_joint_limit_margin_rad")
        if s.get("unintended_disturbances"):
            row["unintended_disturbances"] = s["unintended_disturbances"]
        if s.get("terminal_events"):
            row["terminal_events"] = s["terminal_events"]
        elif s.get("runtime_failures"):
            row["runtime_failures"] = s["runtime_failures"]
        if s.get("plan_failures"):
            row["plan_failures"] = s["plan_failures"]
        if not s.get("success") and s.get("validators"):
            failed_vals = []
            for v in s["validators"]:
                if not isinstance(v, Mapping):
                    continue
                rmask = v.get("result_mask")
                if isinstance(rmask, (list, tuple)) and rmask and not rmask[0]:
                    res = (
                        v.get("result") if isinstance(v.get("result"), Mapping) else {}
                    )
                    v_item: dict[str, Any] = {
                        "kind": v.get("kind"),
                        "ref": res.get("ref"),
                    }
                    rules = res.get("rules")
                    if isinstance(rules, Mapping):
                        bad_rules = {}
                        for rname, rval in rules.items():
                            if not isinstance(rval, Mapping):
                                continue
                            rst = rval.get("status")
                            if isinstance(rst, (list, tuple)):
                                rst = rst[0] if rst else None
                            if rst != "satisfied":
                                bad_rules[str(rname)] = {
                                    k: rval.get(k)
                                    for k in ("status", "reasons", "metrics")
                                    if rval.get(k)
                                }
                        if bad_rules:
                            v_item["failed_rules"] = bad_rules
                    failed_vals.append(v_item)
            if failed_vals:
                row["failed_validators"] = failed_vals
        compact_segments.append(row)

    compact: dict[str, Any] = {
        "schema": report.get("schema"),
        "seed": report.get("seed"),
        "renderer": report.get("renderer"),
        "completed": report.get("completed"),
        "success": report.get("success"),
        "terminal_reason": report.get("terminal_reason"),
        "segments_passed": report.get("segments_passed"),
        "segments_total": report.get("segments_total"),
        "total_steps": report.get("total_steps"),
        "wall_s": report.get("wall_s"),
        "first_failure": ff,
    }
    if report.get("grasp_coverage"):
        compact["grasp_coverage"] = report["grasp_coverage"]
    if isinstance(report.get("final_acceptance"), Mapping):
        compact["final_acceptance"] = _compact_final_acceptance(
            report["final_acceptance"]
        )
    compact["segments"] = compact_segments
    if not report.get("success"):
        if report.get("final_rigid_poses"):
            compact["final_rigid_poses"] = report["final_rigid_poses"]
        if report.get("final_articulation_qpos"):
            compact["final_articulation_qpos"] = report["final_articulation_qpos"]
    scene_geom = report.get("scene_geometry")
    if include_scene_geometry and isinstance(scene_geom, Mapping):
        trimmed_geom = {k: v for k, v in scene_geom.items() if v}
        if trimmed_geom:
            compact["scene_geometry"] = trimmed_geom
    if first_failed_trace is not None:
        compact["first_failed_segment_trace"] = first_failed_trace
    return json.dumps(compact, ensure_ascii=False, separators=(",", ":"))


def run_diagnosis_sandboxed(
    selector_in_sandbox: str,
    *,
    work_dir: Path,
    repo_root: Path,
    data_root: Path,
    cache_dir: Path,
    out_json_host: Path,
    log_path: Path,
    seed: int = 0,
    seeds: Sequence[int] | None = None,
    device: str = "cpu",
    renderer: str = "no-render",
    disable_sensor: bool = True,
    python_prefix: Path | None = None,
    extra_ro_binds: Sequence[tuple[Path, str]] = (),
    extra_rw_binds: Sequence[tuple[Path, str]] = (),
    masked_paths: Sequence[str] = (),
    timeout_s: float = 360.0,
    lock_paths: Sequence[Path] = (),
    admit_gib: float = DEFAULT_ADMIT_GIB,
    stop_gib: float = DEFAULT_STOP_GIB,
    min_gpu_free_mib: int = 2048,
    stats: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], int, float]:
    """Run read-only physical diagnosis (single- or multi-seed) inside one offline GPU sandbox.

    Args:
        selector_in_sandbox: Deployment path visible inside the sandbox.
        work_dir: Host workspace bound to the simulator job.
        repo_root: SDK checkout to expose read-only inside the sandbox.
        data_root: Local simulation asset root.
        cache_dir: Writable sandbox cache root.
        out_json_host: Host path for the structured diagnosis result.
        log_path: Simulation log path.
        seed: Episode seed.
        seeds: Episode seeds in evaluation order.
        device: Simulation device, such as cpu or cuda:0.
        renderer: Rendering mode for the simulated scene.
        disable_sensor: Whether to disable simulation sensors.
        python_prefix: Python environment prefix mounted for the simulator.
        extra_ro_binds: Additional read-only host and sandbox path pairs.
        extra_rw_binds: Additional writable host and sandbox path pairs.
        masked_paths: Sandbox source paths hidden from the model.
        timeout_s: Time limit in seconds.
        lock_paths: Host resource locks, acquired in stable path order.
        admit_gib: Minimum available host RAM for admission, in GiB.
        stop_gib: Available host RAM floor during execution, in GiB.
        min_gpu_free_mib: Required free device memory in MiB.
        stats: Mutable execution counters and resource telemetry.

    Returns:
        Diagnosis report, child exit code and elapsed seconds.
    """
    from ._evaluator import _sim_data_overlay_args, _sim_rw_binds
    from ._workspace import HARNESS_REPO_RELPATH

    effective_masked = tuple(
        p for p in masked_paths if not p.rstrip("/").endswith(HARNESS_REPO_RELPATH)
    )

    out_json_host = out_json_host.resolve()
    out_json_host.parent.mkdir(parents=True, exist_ok=True)
    if out_json_host.exists():
        out_json_host.unlink()
    python_env = (python_prefix or Path(sys.prefix)).resolve()
    out_mount = "/diag_out"

    multi_seeds = [int(s) for s in seeds] if seeds is not None else []
    use_multi = len(multi_seeds) > 1
    if use_multi:
        inner_script = (
            "import json, sys; from pathlib import Path; "
            "from embodichain.gen_sim.task_program_agent._diagnose import run_multi_seed_diagnosis_in_process; "
            "sel, seeds_s, dev, ren, ds_s, out_p = sys.argv[1:7]; "
            "seeds = [int(x) for x in seeds_s.split(',') if x.strip()]; "
            "rep = run_multi_seed_diagnosis_in_process(Path(sel), seeds=seeds, device=dev, renderer=ren, disable_sensor=(ds_s=='1')); "
            "Path(out_p).write_text(json.dumps(rep, indent=2, ensure_ascii=False) + '\\n', encoding='utf-8'); "
            "sys.exit(0 if rep.get('all_passed') else 2)"
        )
        seed_arg = ",".join(str(s) for s in multi_seeds)
    else:
        effective_seed = multi_seeds[0] if len(multi_seeds) == 1 else int(seed)
        inner_script = (
            "import json, sys; from pathlib import Path; "
            "from embodichain.gen_sim.task_program_agent._diagnose import run_diagnosis_in_process; "
            "sel, seed_s, dev, ren, ds_s, out_p = sys.argv[1:7]; "
            "rep = run_diagnosis_in_process(Path(sel), seed=int(seed_s), device=dev, renderer=ren, disable_sensor=(ds_s=='1')); "
            "Path(out_p).write_text(json.dumps(rep, indent=2, ensure_ascii=False) + '\\n', encoding='utf-8'); "
            "sys.exit(0 if rep.get('success') else 2)"
        )
        seed_arg = str(effective_seed)

    cmd = (
        sandbox(
            work_dir,
            gpu=True,
            python=python_env,
            pythonpath=EVAL_GPU_PYTHONPATH,
            ro_binds=(
                (repo_root.resolve(), "/src"),
                *extra_ro_binds,
            ),
            rw_binds=_sim_rw_binds(
                cache_dir,
                data_root,
                extra=((out_json_host.parent, out_mount), *extra_rw_binds),
            ),
            masked_paths=effective_masked,
        )
        + _sim_data_overlay_args(data_root, cache_dir, assets_dir=work_dir / "assets")
        + [
            "--",
            "/opt/py/bin/python",
            "-B",
            "-c",
            inner_script,
            selector_in_sandbox,
            seed_arg,
            device,
            renderer,
            "1" if disable_sensor else "0",
            f"{out_mount}/{out_json_host.name}",
        ]
    )

    shared_stats = stats if stats is not None else {}

    def _exec() -> tuple[int, float]:
        free_vram = gpu_free_mib()
        if free_vram is not None and free_vram < min_gpu_free_mib:
            raise MemoryError(
                f"GPU free VRAM {free_vram} MiB < {min_gpu_free_mib} MiB admission floor"
            )
        started = time.monotonic()
        with child(cmd, log_path, admit_gib=admit_gib) as proc:
            while proc.poll() is None:
                check(started, timeout_s, shared_stats, stop_gib=stop_gib)
                time.sleep(0.1)
            rc = proc.returncode
        return rc, time.monotonic() - started

    if lock_paths:
        with serial_lock(lock_paths):
            rc, wall = _exec()
    else:
        rc, wall = _exec()

    if out_json_host.is_file():
        report = json.loads(out_json_host.read_text(encoding="utf-8"))
    else:
        tail = (
            log_path.read_bytes()[-1200:].decode(errors="replace")
            if log_path.is_file()
            else ""
        )
        report = {
            "schema": SCHEMA_VERSION,
            "deployment": selector_in_sandbox,
            "seed": seed,
            "wall_s": round(wall, 3),
            "completed": False,
            "success": False,
            "terminal_reason": f"diagnosis_no_output_rc_{rc}",
            "first_failure": classify_first_failure(
                static_error=tail.strip() or f"Diagnosis exited with rc={rc}"
            ),
            "grasp_coverage": [],
            "segments": [],
        }
    return report, rc, wall
