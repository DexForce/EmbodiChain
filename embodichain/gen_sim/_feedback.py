# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Bounded corrections for immutable, single-placement GenSim plans."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import hashlib
import json
import math
import shutil
from pathlib import Path
import time
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from ._run_config import _RunCfg
    from .services.runtime import GenSimServices

from .task_engine.orchestration.workflow_artifacts import write_run_json
from .task_spec import canonical_hash

__all__: list[str] = []


def _validate_policy(policy: dict) -> None:
    if not isinstance(policy, dict) or set(policy) - {
        "max_attempts",
        "timeout_s",
        "stable_steps",
        "support_gap_m",
        "pick_poses",
        "alternatives",
        "resume",
    }:
        raise ValueError("Invalid feedback fields")
    for key, minimum in (("max_attempts", 1), ("timeout_s", 1), ("stable_steps", 2)):
        value = policy.get(key, minimum)
        if type(value) is not int or value < minimum:
            raise ValueError(f"feedback.{key} must be an integer >= {minimum}")
    tolerance = policy.get("support_gap_m", 0.004)
    if type(tolerance) not in (int, float) or not 0 < tolerance <= 0.01:
        raise ValueError("feedback.support_gap_m must be in (0,0.01]")
    if type(policy.get("resume", False)) is not bool:
        raise ValueError("feedback.resume must be boolean")
    poses = policy.get("pick_poses", [])
    if not isinstance(poses, list):
        raise ValueError("pick_poses must be a list")
    for pose in poses:
        import numpy as np

        if (
            not isinstance(pose, list)
            or len(pose) != 16
            or not all(type(v) in (float, int) and math.isfinite(v) for v in pose)
        ):
            raise ValueError("Expected flattened finite object-to-TCP transforms")
        m = np.asarray(pose).reshape(4, 4)
        r = m[:3, :3]
        if not (
            np.allclose(m[3], [0, 0, 0, 1])
            and np.allclose(r.T @ r, np.eye(3), atol=1e-5)
            and np.isclose(np.linalg.det(r), 1)
        ):
            raise ValueError("Pick poses must be proper rigid transforms")
    if not isinstance(policy.get("alternatives", []), list):
        raise ValueError("Expected a list of approved alternatives")
    for patch in policy.get("alternatives", []):
        if (
            not isinstance(patch, dict)
            or patch.keys() != {"operation", "uid", "expected", "value"}
            or patch["operation"] not in ("set_position", "set_members")
        ):
            raise ValueError("Invalid feedback alternative")
        if (
            not isinstance(patch["uid"], str)
            or not patch["uid"]
            or patch["expected"] == patch["value"]
        ):
            raise ValueError("Alternative requires an object and a changed value")
        for v in (patch["expected"], patch["value"]):
            if not isinstance(v, list) or not v:
                raise ValueError("An alternative must supply the old and new lists")
            if patch["operation"] == "set_position" and (
                len(v) != 3
                or not all(type(x) in (int, float) and math.isfinite(x) for x in v)
            ):
                raise ValueError("Positions must contain three finite coordinates")
            if patch["operation"] == "set_members" and not all(
                isinstance(n, str) and n.strip() for n in v
            ):
                raise ValueError("Members must be exact names")


def _sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _inputs(cfg: _RunCfg) -> str:
    from ._run_binding import _load_runtime

    policy = dict(cfg.feedback)
    policy.pop("resume", None)
    files = [cfg.image, cfg.runtime, cfg.execution_policy]
    if cfg.task:
        files.append(cfg.task / "task_plan_manifest.json")
    return canonical_hash(
        {
            "instruction": cfg.instruction,
            "task_id": cfg.task_id,
            "inputs": [_sha(f) for f in files],
            "provider": cfg.scene_provider,
            "binding": cfg.binding,
            "policy": policy,
            "device": cfg.device,
            "camera": cfg.input_camera,
            "recording": cfg.recording,
            "runtime": _load_runtime(cfg)[0],
        }
    )


def _diagnose(folder: Path, run: dict) -> tuple[str, dict]:
    if not run["execution_ready"]:
        status = _read(folder / "qualification/scene_qualification.json")
        for issue in status["issues"]:
            if issue.get("retry_scope") == "regenerate_scene" and issue["code"] in (
                "placement_infeasible",
                "scene_binding_failed",
            ):
                return issue["code"], issue
        return "qualification_rejected", status
    report = _read(folder / "execution_report.json")
    if run["status"] != "succeeded":
        segment = next((s for s in report["segments"] if not s["success"]), None)
        if segment is None:
            return "execution_failed", {}
        trace = segment["metadata"].get("runtime", {})
        messages = [event.get("message", "") for event in trace.get("events", [])]
        events = {event["kind"] for event in trace.get("events", [])}
        picking = any(c.get("semantic_id") == "pick" for c in trace.get("calls", []))
        if picking and events & {"held_object_lost", "phase_effect_gate_failed"}:
            return "grip_failed", {"messages": messages[-5:]}
        if (
            picking
            and "skill_planning_failed" in events
            and any(
                "Failed to resolve a grasp pose."
                in (a.get("planner_diagnostics") or {}).get("messages", [])
                for c in trace["calls"]
                for a in c.get("plan_attempts", [])
            )
        ):
            return "no_grasp", {"messages": messages[-5:]}
        if "skill_planning_failed" in events:
            return "planning_failed", {"messages": messages[-5:]}
        return "execution_failed", {
            "segment": segment["name"],
            "messages": messages[-5:],
        }
    if not (folder / "physical_report.json").is_file():
        return "unavailable", {"reason": report.get("placement_error")}
    evidence = _read(folder / "physical_report.json")
    capture = evidence["capture"]
    if evidence["evaluation"]["certificate_ready"]:
        return "accepted", {}
    if evidence["evaluation"]["status"] != "failed":
        return "unavailable", {}
    checks = capture["checks"]
    uid = capture["reference"]
    if not checks["initial_rest"]:
        return "initially_unstable", {}
    if not checks["initial_unsolved"]:
        return "initially_solved", {}
    if (
        not checks["support_height"]
        and checks["contact"]
        and checks["footprint"]
        and checks["stable"]
    ):
        return "support_height_mismatch", {
            "uid": uid,
            "gap_m": capture["final"]["support_gap_m"][0],
        }
    return "placement_failed", {"uid": uid, "checks": checks}


def _proposal(
    folder: Path,
    policy: dict,
    issue: str,
    detail: dict,
    used: list[dict],
    binding: dict,
) -> dict | None:
    if issue == "support_height_mismatch":
        uid = detail["uid"]
        data = _read(folder / "scene/provenance.json")["objects"][uid]["physics"]
        if data["body"] == "static" and data["collision"] == "convex_hull":
            return {
                "uid": uid,
                "operation": "set_static_collision",
                "expected": "convex_hull",
                "value": "triangle_mesh",
            }
    if issue in {"no_grasp", "grip_failed", "planning_failed"}:
        pick = binding.get("profile", {}).get("action_options", {}).get("pick", {})
        current = pick.get("fixed_object_to_eef")
        for pose in policy.get("pick_poses", []):
            if pose != current and not any(
                p["operation"] == "select_grasp" and pose in (p["expected"], p["value"])
                for p in used
            ):
                return {"operation": "select_grasp", "expected": current, "value": pose}
    op = {
        "scene_binding_failed": "set_members",
        "placement_infeasible": "set_members",
        "planning_failed": "set_position",
        "placement_failed": "set_position",
        "initially_solved": "set_position",
        "initially_unstable": "set_position",
    }.get(issue)
    for change in policy.get("alternatives", []):
        if change["operation"] != op or change in used:
            continue
        previous = next(
            (
                c
                for c in reversed(used)
                if c.get("uid") == change["uid"] and c["operation"] == op
            ),
            None,
        )
        if previous is None or previous["value"] == change["expected"]:
            return change
    return None


def _verify(folder: Path, run: dict) -> None:
    from .workflow import load_generated_scene, load_task_plan
    from .task_spec.publication import evaluate_attempt_observations
    from ._placement_capture import _ID_FIELDS

    task = load_task_plan(folder / "task")
    load_generated_scene(folder / "scene")
    if task["plan_digest"] != run["plan_digest"]:
        raise ValueError("Plan changed after execution")
    if not run["execution_ready"]:
        return
    if (
        Path(run["deployment"]).resolve().parent
        != (folder / "prepared/deployment").resolve()
    ):
        raise ValueError("Unexpected deployment path")
    bundle = Path(run["deployment"]).parent
    if (
        canonical_hash(
            {
                p.relative_to(bundle).as_posix(): _sha(p)
                for p in bundle.rglob("*")
                if p.is_file()
            }
        )
        != run["bundle_digest"]
        or _sha(bundle / "program.json") != run["program_digest"]
        or _sha(folder / "scene/generated_scene.json") != run["scene_digest"]
    ):
        raise ValueError("Deployment changed after execution")
    feedback = _read(folder / "attempt_feedback.json")
    report = _read(folder / "execution_report.json")
    if feedback["execution_report_digest"] != canonical_hash(report):
        raise ValueError("Execution record changed")
    if (folder / "physical_report.json").exists():
        evidence = _read(folder / "physical_report.json")
        result = evaluate_attempt_observations(
            task["task_document"], {k: run[k] for k in _ID_FIELDS}, evidence["capture"]
        )
        if (
            result != evidence["evaluation"]
            or result["status"] != run["task_spec_verdict"]
            or result["capture_step"] != report["length"]
        ):
            raise ValueError("Mismatched physical report")


def _inventory(folder: Path) -> dict:
    return {
        p.relative_to(folder).as_posix(): _sha(p)
        for p in folder.rglob("*")
        if p.is_file()
    }


def _run_feedback(cfg: _RunCfg, *, services: GenSimServices | None) -> dict:
    import fcntl
    from .task_engine.orchestration.workflow_artifacts import (
        validate_run_output_directory,
    )

    if (
        cfg.scene is not None
        or cfg.scene_provider["id"] != "blender"
        or not cfg.scene_provider.get("options")
    ):
        raise ValueError(
            "feedback requires a Blender scene provider, without a --scene override"
        )
    root = validate_run_output_directory(cfg.output)
    root.mkdir(parents=True, exist_ok=cfg.feedback.get("resume", False))
    with (root / "feedback.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _drive(cfg, services, root)


def _history(root: Path, journal: Path, identity: str) -> dict:
    if journal.exists():
        state = _read(journal)
        if state["inputs"] != identity:
            raise ValueError("Feedback inputs changed")
        for i, receipt in enumerate(state["attempts"], 1):
            if receipt["path"] != f"attempt-{i:02d}":
                raise ValueError("Unexpected archived path")
            folder = root / receipt["path"]
            if _inventory(folder) != receipt["inventory"]:
                raise ValueError("Archived attempt changed")
            archived = _read(folder / "run_manifest.json")
            _verify(folder, archived)
            if (
                _read(folder / "decision.json")
                != {k: v for k, v in receipt.items() if k != "inventory"}
                or _diagnose(folder, archived)[0] != receipt["issue"]
            ):
                raise ValueError("Archived decision changed")
        recorded = [r["proposal"] for r in state["attempts"]]
        if (
            state["changes"] != recorded[: len(state["changes"])]
            or (state["status"] == "running" and len(state["changes"]) != len(recorded))
            or (
                state["status"] == "succeeded"
                and (
                    not recorded
                    or state["attempts"][-1]["issue"] != "accepted"
                    or state["accepted"] != state["attempts"][-1]["path"]
                )
            )
        ):
            raise ValueError("Invalid feedback history")
        return state
    return {
        "schema_version": "embodichain.placement-feedback/v1",
        "inputs": identity,
        "status": "running",
        "started": time.time(),
        "attempts": [],
        "changes": [],
    }


def _candidate_key(corrections: list[dict], binding: dict) -> str:
    """Collapse edit history so undoing a change cannot buy a new attempt."""
    initial, effective = {}, {}
    for change in corrections:
        key = (change["uid"], change["operation"])
        initial.setdefault(key, change["expected"])
        effective[key] = change["value"]
    return canonical_hash(
        [
            [
                [*key, value]
                for key, value in sorted(effective.items())
                if value != initial[key]
            ],
            binding,
        ]
    )


def _next_request(
    cfg: _RunCfg, root: Path, changes: list[dict], attempts: list[dict]
) -> tuple[dict, dict, Path | None, Path | None, str]:
    binding = deepcopy(cfg.binding)
    provider = deepcopy(cfg.scene_provider)
    corrections = []
    for change in changes:
        if change["operation"] == "select_grasp":
            opts = binding.setdefault("profile", {}).setdefault("action_options", {})
            opts.setdefault("pick", {"kind": "pick_up"})["fixed_object_to_eef"] = (
                change["value"]
            )
        else:
            corrections.append(change)
    task = cfg.task
    scene = None
    if attempts:
        task = root / attempts[0]["path"] / "task"
        previous = root / attempts[-1]["path"]
        if changes[-1]["operation"] == "select_grasp":
            scene = previous / "scene"
        else:
            provider["options"].update(
                corrections=corrections,
                parent_candidate_id=attempts[-1]["scene_id"],
                feedback_sha256=canonical_hash(attempts[-1]),
                attempt_id=str(len(attempts) + 1),
            )
    return provider, binding, task, scene, _candidate_key(corrections, binding)


def _recover(
    folder: Path,
    root: Path,
    provider: dict,
    state: dict,
    pending: dict,
    task: Path | None,
) -> Path | None:
    if folder.exists():
        if state.get("pending") != pending:
            raise ValueError("Mismatched pending attempt")
        # Only a pre-execution interruption can replay a generation job.
        # A possibly executed episode cannot be repeated under the same budget.
        previous_run = folder / "run_manifest.json"
        if not previous_run.is_file() or _read(previous_run).get("execution_ready"):
            raise ValueError(
                "Unsealed attempt may have executed. Review before starting a new run."
            )
        if (folder / "scene_job_ref.json").is_file():
            from .scene_providers import SceneJobRef, load_scene_generation_provider

            ref = _read(folder / "scene_job_ref.json")
            adapter = load_scene_generation_provider(
                provider["id"], provider["profile"]
            )
            adapter.resume(
                SceneJobRef(
                    ref["provider"],
                    ref["job_id"],
                    ref["request_hash"],
                    ref["metadata"],
                )
            )
        interrupted = root / (folder.name + f"-interrupted-{time.time_ns()}")
        folder.rename(interrupted)
        if (interrupted / "task/task_plan_manifest.json").exists():
            task = interrupted / "task"
    return task


def _drive(cfg: _RunCfg, services: GenSimServices | None, root: Path) -> dict:
    from ._workflow import _run_once

    policy = cfg.feedback
    identity = _inputs(cfg)
    journal = root / "run_manifest.json"
    state = _history(root, journal, identity)
    if state["status"] != "running":
        return state
    attempts = state["attempts"]
    max_attempts = policy.get("max_attempts", 4)
    while len(attempts) < max_attempts:
        remaining = policy.get("timeout_s", 1800) - (time.time() - state["started"])
        if remaining <= 0:
            state.update(status="failed", reason="time_budget")
            break
        if identity != _inputs(cfg):
            raise ValueError("Frozen run inputs changed")
        changes = state["changes"]
        provider, binding, task, scene, candidate = _next_request(
            cfg, root, changes, attempts
        )
        if any(r["candidate"] == candidate for r in attempts):
            state.update(status="failed", reason="duplicate_candidate")
            break
        folder = root / f"attempt-{len(attempts)+1:02d}"
        pending = {"path": folder.name, "candidate": candidate}
        task = _recover(folder, root, provider, state, pending, task)
        state["pending"] = pending
        write_run_json(journal, state)
        current = replace(
            cfg,
            output=folder,
            binding=binding,
            scene_provider=provider,
            scene=scene,
            task=task,
            scene_wait_timeout_s=max(1, min(cfg.scene_wait_timeout_s, int(remaining))),
        )
        try:
            run = _run_once(
                current, services=services, expected_bindings=state.get("bindings")
            )
        except ValueError:
            if not (folder / "qualification/scene_qualification.json").exists():
                raise
            run = _read(folder / "run_manifest.json")
            if (
                _read(folder / "qualification/scene_qualification.json")["status"]
                == "accepted"
            ):
                raise
        if scene is not None:
            shutil.copytree(scene, folder / "scene")
        if identity != _inputs(cfg) or (
            attempts and attempts[0]["plan_digest"] != run["plan_digest"]
        ):
            raise ValueError("Feedback attempt changed frozen inputs")
        _verify(folder, run)
        qualification = _read(folder / "qualification/scene_qualification.json")
        if qualification["status"] == "accepted":
            bindings = qualification["bindings"]
            if state.setdefault("bindings", bindings) != bindings:
                raise ValueError("Frozen role or robot binding changed")
        issue, detail = _diagnose(folder, run)
        proposal = _proposal(folder, policy, issue, detail, changes, binding)
        result = {
            "path": folder.name,
            "candidate": candidate,
            "plan_digest": run["plan_digest"],
            "scene_id": _read(folder / "scene/generated_scene.json")["scene_id"],
            "spec_digest": run["spec_digest"],
            "runtime": run["runtime_evidence_status"],
            "physical": run["task_spec_verdict"],
            "issue": issue,
            "detail": detail,
            "proposal": proposal,
        }
        write_run_json(folder / "decision.json", result, overwrite=False)
        receipt = {**result, "inventory": _inventory(folder)}
        if receipt["inventory"] != _inventory(folder):
            raise ValueError("Archive changed during publication")
        attempts.append(receipt)
        del state["pending"]
        if issue == "accepted":
            state.update(status="succeeded", accepted=folder.name)
            break
        if not proposal or len(attempts) >= max_attempts:
            state.update(
                status="failed", reason=issue if not proposal else "attempt_budget"
            )
            break
        changes.append(proposal)
        write_run_json(journal, state)
    write_run_json(journal, state)
    return state
