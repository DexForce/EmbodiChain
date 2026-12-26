# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Independent, single-environment E1 measurements for the feedback controller."""

from __future__ import annotations

from collections import deque
import json
from pathlib import Path
from typing import Any

import numpy as np

from .task_spec import canonical_hash
from .task_spec.publication import evaluate_attempt_observations

__all__: list[str] = []

_ID_FIELDS = (
    "run_id",
    "attempt_id",
    "spec_digest",
    "scene_digest",
    "program_digest",
    "bundle_digest",
)


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _roles(doc: dict, coverage: dict, bindings: dict) -> tuple[str, str, str, str, str]:
    """Only grant physical observations for the exact supported predicate pair."""
    goals = doc["objectives"]
    if (
        len(goals["goal"]) != 1
        or len(goals["milestones"]) != 1
        or any(goals[k] for k in ("init", "temporal", "invariants"))
    ):
        raise ValueError("Physical feedback requires a single E1 on placement")
    (goal,) = goals["goal"]
    (milestone,) = goals["milestones"][0]["achieve"]

    def semantics(p: dict) -> dict:
        return {k: v for k, v in p.items() if k != "id"}

    if (
        semantics(goal) != semantics(milestone)
        or goal["predicate"] != "semantic_goal"
        or goal["relation"] != "on"
        or goal["arguments"] != {"task_type": "E1"}
        or goal["expected"] is not True
        or goal["operator"] != "eq"
    ):
        raise ValueError("Unsupported physical feedback predicate")
    (obj,) = coverage["role_entities"][goal["subject"]]
    (ref,) = coverage["role_entities"][goal["reference"]]
    if obj == ref or bindings[obj] == bindings[ref]:
        raise ValueError("Feedback requires distinct placement roles")
    return obj, bindings[obj], bindings[ref], goal["id"], milestone["id"]


def _receipt(report: dict, logical: str) -> dict:
    """Verify native attachment and release evidence from this episode."""
    pick, place = report["segments"]
    stamps = []
    for segment, kind, slot, value in (
        (pick, "pick", "destination", True),
        (place, "place", "source", False),
    ):
        effect = segment["metadata"]["runtime"]["effects"][-1]
        spec = effect["effect_spec"]
        (expectation,) = spec["state_expectations"]
        evidence = effect["evidence"][slot + ".constraint"]
        pose = effect["evidence"][slot + ".pose"]
        if (
            segment["success"] is not True
            or spec["semantic_id"] != kind
            or expectation["relation"] != ("attached" if value else "detached")
            or expectation["object_id"] != logical
            or effect["boundary"]["kind"] != "terminal"
            or spec["env_ids"] != [0]
            or not np.isfinite(effect["timestamp"])
            or any(
                channel["timestamp"] != effect["timestamp"] or channel["env_ids"] != [0]
                for channel in (evidence, pose)
            )
            or evidence["valid_mask"] != [True]
            or pose["valid_mask"] != [True]
            or evidence["values"] != [value]
            or effect["decision"]["success_mask"] != [True]
        ):
            raise ValueError(f"No verified {kind} receipt")
        stamps.append(
            {
                "invocation": spec["invocation_id"],
                "time": effect["timestamp"],
                "resource": expectation["resource_id"],
                "evidence_digest": canonical_hash(effect),
            }
        )
    if (
        stamps[0]["time"] >= stamps[1]["time"]
        or stamps[0]["resource"] != stamps[1]["resource"]
    ):
        raise ValueError("Inconsistent pickup and release")
    return {"pick": stamps[0], "release": stamps[1]}


class _PlacementCapture:
    def __init__(
        self, task: Path, scene: Path, qualification: Path, identity: dict, policy: dict
    ) -> None:
        from ._run_binding import _generated_scene_data, _z_up_mesh
        from .workflow import load_generated_scene
        from embodichain.compute.geometry.landing import planar_floor_region
        import torch

        self.identity = {k: identity[k] for k in _ID_FIELDS}
        self.document = _read(task / "task_spec_v1.json")
        bindings = _read(qualification / "scene_qualification.json")["bindings"][
            "objects"
        ]
        self.logical, self.uid, self.reference, self.goal, self.milestone = _roles(
            self.document, _read(task / "plan_coverage.json"), bindings
        )
        _, entries = _generated_scene_data(scene, load_generated_scene(scene))
        if (
            entries[self.uid]["body_type"] != "dynamic"
            or entries[self.reference]["body_type"] != "static"
        ):
            raise ValueError("Feedback requires a dynamic payload and a static target")
        self.floor = planar_floor_region(_z_up_mesh(entries[self.reference], scene))
        if self.floor is None:
            raise ValueError("Missing measurable target floor")
        self.vertices = torch.from_numpy(
            np.array(_z_up_mesh(entries[self.uid], scene).vertices)
        )[None]
        self.frames: deque[dict] = deque(maxlen=policy.get("stable_steps", 4))
        self.tolerance = policy.get("support_gap_m", 0.004)
        self.error = None
        self.registry = None
        self.steps = 0
        self.initial_motion = 0.0

    def _geometry(self) -> dict:
        from embodichain.compute.geometry.landing import planar_placement_metrics

        return planar_placement_metrics(
            self.vertices,
            [self.floor],
            self.obj.get_local_pose(to_matrix=True).detach().cpu(),
            self.target.get_local_pose(to_matrix=True).detach().cpu(),
        )

    def start(self, env: Any) -> None:
        from embodichain.lab.sim.sensors.contact.sensor import ContactSensorCfg
        from embodichain.lab.sim.sensors.support_observation import (
            SupportObservationRegistry,
        )

        if env.num_envs != 1:
            raise ValueError("Physical feedback requires num_envs=1")
        self.env = env
        self.episode = int(env.episode_context.episode_ids[0])
        self.dt = float(env.step_dt)
        self.obj = env.sim.get_rigid_object(self.uid)
        self.target = env.sim.get_rigid_object(self.reference)
        self.initial = self._geometry()
        self.height = self.initial["object_pose"][0][2][3]
        self.registry = SupportObservationRegistry(
            env.sim, acquisition_clock=lambda: env.sim.simulation_time
        )
        self.observer = self.registry.acquire(
            self.obj,
            self.target,
            entity_id=self.uid,
            reference_id=self.reference,
            observer_name="gensim_placement",
            sensor_cfg=ContactSensorCfg(
                uid="gensim_support",
                rigid_uid_list=[self.uid, self.reference],
                max_contacts_per_env=128,
            ),
        )

    def sample(self) -> None:
        self.steps += 1
        if self.error:
            return
        try:
            if int(self.env.episode_context.episode_ids[0]) != self.episode:
                raise ValueError("Episode changed during placement")
            fact = self.observer.observe_current()
            if not bool(fact.support.valid[0]):
                raise ValueError("Invalid support acquisition")
            pose = fact.metadata["object_pose"][0]
            if self.steps <= 3:
                start = np.asarray(self.initial["object_pose"][0])
                self.initial_motion = max(
                    self.initial_motion,
                    float(np.linalg.norm(start[:3, 3] - np.asarray(pose)[:3, 3])),
                )
            self.height = max(self.height, pose[2][3])
            self.frames.append(
                {
                    "step": self.steps,
                    "time": self.env.sim.simulation_time,
                    "pose": pose,
                    "reference_pose": fact.metadata["reference_pose"][0],
                    "supported": bool(fact.support.values[0]),
                    "patch": fact.metadata["rows"][0],
                }
            )
        except (KeyError, TypeError, RuntimeError, ValueError) as error:
            self.error = str(error)

    def close(self) -> None:
        if self.registry is not None:
            self.registry.close()

    def finish(self, report: dict) -> dict:
        if (
            self.error
            or self.steps != report["length"]
            or len(self.frames) != self.frames.maxlen
        ):
            raise ValueError(self.error or "Incomplete physical window")
        receipt = _receipt(report, self.logical)
        if self.frames[0]["step"] * self.dt < receipt["release"]["time"] - 1e-6:
            raise ValueError("Insufficient support samples after release")
        times = np.array([f["time"] for f in self.frames])
        if not np.allclose(np.diff(times), self.dt, rtol=1e-4, atol=1e-6):
            raise ValueError(
                "Support observations do not cover consecutive control steps"
            )
        final = self._geometry()
        poses = np.asarray([f["pose"] for f in self.frames])
        if (
            not np.allclose(poses[-1], final["object_pose"][0], atol=1e-6)
            or not np.allclose(
                [f["reference_pose"] for f in self.frames],
                final["reference_pose"][0],
                atol=1e-6,
            )
            or not np.isfinite(poses).all()
        ):
            raise ValueError("Final sample does not match the episode boundary")
        gap = final["support_gap_m"][0]
        stable = bool(
            np.max(np.linalg.norm(poses[:, :3, 3] - poses[-1, :3, 3], axis=1)) <= 0.001
            and np.max(np.abs(poses[:, :3, :3] - poses[-1, :3, :3])) <= 0.01
        )
        checks = {
            "initial_rest": self.initial_motion <= 0.005,
            "initial_unsolved": not (
                self.initial["full_footprint_inside"][0]
                and abs(self.initial["support_gap_m"][0]) <= self.tolerance
            ),
            "lifted": self.height - self.initial["object_pose"][0][2][3] > 0.01,
            "footprint": bool(final["full_footprint_inside"][0]),
            "support_height": abs(gap) <= self.tolerance,
            "contact": all(f["supported"] for f in self.frames),
            "stable": stable,
        }
        passed = all(checks.values())
        capture = {
            "identity": self.identity,
            "step": self.steps,
            "episode": self.episode,
            "object": self.uid,
            "reference": self.reference,
            "checks": checks,
            "initial": self.initial,
            "final": final,
            "receipts": receipt,
            "highest_z": self.height,
            "initial_motion_m": self.initial_motion,
            "step_dt": self.dt,
            "gap_tolerance_m": self.tolerance,
            "frames": list(self.frames),
            "observations": {
                "goal": {self.goal: passed},
                "trajectory": [{self.milestone: passed}],
            },
        }
        result = evaluate_attempt_observations(self.document, self.identity, capture)
        return {"capture": capture, "evaluation": result}
