# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Durable, content-bound Blender scene generation jobs on Linux."""

from __future__ import annotations

from collections.abc import Mapping
import fcntl
import hashlib
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import Any

from embodichain.gen_sim.scene_providers import (
    CancellationReport,
    SceneGenerationRequest,
    SceneJobRef,
    SceneJobStatus,
)
from ._recipe import (
    _check_objects,
    configuration,
    digest,
    fingerprint,
    inputs,
    lock,
    read,
    write,
)

__all__ = ["BlenderProvider"]


class BlenderProvider:
    """Manage one on-disk store of Blender scene jobs.

    Args:
        profile: Inline settings or an absolute worker_config YAML path.
    """

    provider_id = "blender"

    def __init__(self, profile: Mapping[str, Any]) -> None:
        self.cfg = configuration(dict(profile))
        self.jobs = Path(self.cfg["jobs_root"])
        self.jobs.mkdir(exist_ok=True, parents=True)

    def pinned_options(self) -> dict[str, str]:
        """Compute the generation options for this worker and its current sources.

        Returns:
            The mode and content digests to freeze in the GenSim request.
        """
        return inputs(self.cfg)[1]

    def _root(self, job: SceneJobRef) -> Path:
        if job.provider != self.provider_id or not re.fullmatch(
            "[a-f0-9]{64}", job.job_id
        ):
            raise ValueError("Invalid Blender job")
        root = self.jobs / job.job_id
        if (
            digest(root / "request.json")
            != read(root / "snapshot.json")["request_sha256"]
            or read(root / "request.json")["request_hash"] != job.request_hash
        ):
            raise ValueError("Job request mismatch")
        return root

    def submit(
        self, request: SceneGenerationRequest, *, idempotency_key: str
    ) -> SceneJobRef:
        """Snapshot trusted sources and launch a worker once per key.

        Args:
            request: Verified image, requirements and pinned generation options.
            idempotency_key: Stable nonempty logical submission key.

        Returns:
            Durable reference for inspection, cancellation or recovery.
        """
        if not idempotency_key.strip():
            raise ValueError("Empty submission key")
        key = hashlib.sha256(idempotency_key.encode()).hexdigest()
        root = self.jobs / key
        job = SceneJobRef(self.provider_id, key, request.request_hash)
        with lock(self.jobs / (key + ".lock")):
            if root.exists():
                self._root(job)
                return job
            recipe, pins, files = inputs(self.cfg)
            opts = dict(request.options)
            if any(
                opts.get(k) != v for k, v in pins.items()
            ) or opts.keys() - pins.keys() - {
                "seed",
                "corrections",
                "parent_candidate_id",
                "feedback_sha256",
                "attempt_id",
            }:
                raise ValueError(
                    "Unknown options or stale Blender pins. Recompute the worker pins."
                )
            if type(opts.get("seed", 0)) is not int:
                raise ValueError("seed must be an integer")
            if "corrections" in opts:
                _correct(recipe, opts)
                parent = self.jobs / opts["parent_candidate_id"]
                previous = read(parent / "request.json")
                if (
                    read(parent / "status.json")["status"] != "succeeded"
                    or previous["image_sha256"] != request.image_sha256
                    or previous["requirements_sha256"] != request.requirements_sha256
                    or previous["task_id"] != request.task_id
                    or previous.get("task_spec_sha256") != request.task_spec_sha256
                    or any(
                        previous["options"].get(k) != opts.get(k)
                        for k in (*pins, "seed")
                    )
                    or previous["options"].get("corrections", [])
                    != opts["corrections"][:-1]
                ):
                    raise ValueError(
                        "Correction is not a child of this Blender candidate"
                    )
            elif opts.keys() & {"attempt_id", "feedback_sha256", "parent_candidate_id"}:
                raise ValueError("Feedback identity requires a correction")
            spec = {
                **request.to_dict(),
                "request_hash": request.request_hash,
                "profile": self.cfg,
                "recipe": recipe,
                "files": {},
                "image_name": "image" + request.image_path.suffix,
            }
            with TemporaryDirectory(dir=self.jobs) as tmp:
                stage = Path(tmp) / "snapshot"
                (stage / "sources").mkdir(parents=True)
                for name, path in files.items():
                    file = name + path.suffix
                    shutil.copyfile(path, stage / "sources" / file)
                    spec["files"][file] = name
                for field, target in (
                    ("image", spec["image_name"]),
                    ("requirements", "requirements.json"),
                    ("task_spec", "task_spec.json"),
                ):
                    if field + "_path" in spec:
                        shutil.copyfile(spec.pop(field + "_path"), stage / target)
                        if digest(stage / target) != spec[field + "_sha256"]:
                            raise ValueError("Changed " + field)
                write(stage / "request.json", spec)
                write(
                    stage / "snapshot.json",
                    {"request_sha256": digest(stage / "request.json")},
                )
                write(stage / "status.json", {"status": "queued"})
                stage.rename(root)
            _start(root)
        return job

    def inspect(self, job: SceneJobRef) -> SceneJobStatus:
        """Read state, detecting a lost worker without starting a second one.

        Args:
            job: Matching durable reference.

        Returns:
            Job and observed state.
        """
        root = self._root(job)
        with lock(self.jobs / (root.name + ".lock")):
            state = read(root / "status.json")
            if state["status"] in {"running", "queued"}:
                with (root / "lease").open("a") as fp:
                    try:
                        fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        pass
                    else:
                        state = read(root / "status.json")
                        if state["status"] in {"running", "queued"}:
                            state = {"status": "unknown", "reason": "Worker lease lost"}
        return SceneJobStatus(
            job,
            state["status"],
            root.name if state["status"] == "succeeded" else None,
            state.get("reason"),
            {"stage": state.get("stage")},
        )

    def resume(self, job: SceneJobRef) -> SceneJobStatus:
        """Reconnect or restart an interrupted worker from its verified cache.

        Args:
            job: Existing job.

        Returns:
            Reconciled state.
        """
        root = self._root(job)
        if self.inspect(job).status == "unknown":
            with lock(self.jobs / (root.name + ".lock")):
                _start(root)
        return self.inspect(job)

    def cancel(self, job: SceneJobRef) -> CancellationReport:
        """Request cancellation at a stage boundary.

        Args:
            job: Existing job.

        Returns:
            Whether the worker has stopped and any partial effects are possible.
        """
        root = self._root(job)
        with lock(root / "state.lock"):
            if read(root / "status.json")["status"] in ("running", "queued"):
                (root / "cancel").touch()
        status = self.inspect(job).status
        return CancellationReport(
            job, status, status in ("succeeded", "failed", "cancelled"), True
        )

    def materialize(self, job: SceneJobRef, output: Path) -> Path:
        """Recheck the publication before an atomic copy outside the job store.

        Args:
            job: Completed job.
            output: New publication path or an identical existing publication.

        Returns:
            Validated scene directory.
        """
        from embodichain.gen_sim.workflow import load_generated_scene

        root = self._root(job)
        if self.inspect(job).status != "succeeded":
            raise ValueError("Scene is not ready")
        output = Path(output).absolute()
        if output.resolve().is_relative_to(self.jobs) or output.is_symlink():
            raise ValueError("Publish outside the Blender jobs store")
        output.parent.mkdir(exist_ok=True, parents=True)
        source = root / "scene"
        expected = read(root / "status.json")["manifest_sha256"]
        with lock(root / "publish.lock"):
            if digest(source / "generated_scene.json") != expected:
                raise ValueError("Corrupt scene manifest")
            manifest = load_generated_scene(source)
            if manifest["source"]["request_hash"] != job.request_hash:
                raise ValueError("Scene request mismatch")
            if output.exists():
                if digest(output / "generated_scene.json") != expected:
                    raise FileExistsError(output)
                load_generated_scene(output)
                return output
            with TemporaryDirectory(dir=output.parent) as tmp:
                dest = Path(tmp) / "scene"
                shutil.copytree(source, dest)
                load_generated_scene(dest)
                dest.rename(output)
        return output


def _correct(recipe: dict, options: dict) -> None:
    changes = options["corrections"]
    if (
        not isinstance(changes, list)
        or not changes
        or not options.get("attempt_id")
        or not all(
            isinstance(options.get(k), str) and re.fullmatch("[0-9a-f]{64}", options[k])
            for k in ("parent_candidate_id", "feedback_sha256")
        )
    ):
        raise ValueError("Corrections require parent and feedback identities")
    rows = {o["uid"]: o for o in recipe["objects"]}
    fields = {
        "set_static_collision": "collision",
        "set_position": "position_m",
        "set_members": "members",
    }
    for change in changes:
        if not isinstance(change, dict) or set(change) != {
            "operation",
            "uid",
            "expected",
            "value",
        }:
            raise ValueError("Invalid correction")
        row = rows.get(change["uid"])
        field = fields.get(change["operation"])
        if not row or not field or field not in row or change["expected"] != row[field]:
            raise ValueError("Unsupported or stale correction")
        if field == "collision" and (
            row["body"] != "static"
            or row[field] != "convex_hull"
            or change["value"] != "triangle_mesh"
        ):
            raise ValueError("Expected a static hull to triangle mesh correction")
        row[field] = change["value"]
        _check_objects(recipe)


def _start(root: Path) -> None:
    with (root / "lease").open("a") as lease, (root / "worker.log").open("ab") as log:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        if read(root / "status.json")["status"] not in ("queued", "running"):
            return
        subprocess.Popen(
            [sys.executable, "-m", "embodichain_blender._worker", str(root)],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            start_new_session=True,
            pass_fds=(lease.fileno(),),
        )
