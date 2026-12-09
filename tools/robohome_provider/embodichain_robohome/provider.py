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

"""Durable local GenSim jobs backed by an independently installed RoboHome."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

from embodichain.gen_sim.scene_providers import (
    CancellationReport,
    SceneGenerationRequest,
    SceneJobRef,
    SceneJobStatus,
)

__all__ = ["RoboHomeProvider"]


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        hasher = hashlib.sha256()
        for block in iter(lambda: stream.read(1048576), b""):
            hasher.update(block)
    return hasher.hexdigest()


def write_json(path: Path, value: Any) -> None:
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as fp:
        json.dump(value, fp, ensure_ascii=False, allow_nan=False, indent=2)
        fp.write("\n")
    os.replace(fp.name, path)


def read(path: Path) -> Any:
    return json.loads(path.read_text())


@contextmanager
def lock(path: Path) -> Iterator[None]:
    with path.open("a") as fp:
        fcntl.flock(fp, fcntl.LOCK_EX)
        yield


class RoboHomeProvider:
    """Run Linux workers under a durable, host-local job directory."""

    provider_id = "robohome"

    def __init__(self, profile: Mapping[str, Any]) -> None:
        base = Path.cwd()
        if "worker_config" in profile:
            import yaml

            if set(profile) != {"worker_config"}:
                raise ValueError("Use worker_config or inline settings")
            filename = Path(profile["worker_config"]).resolve(strict=True)
            profile = yaml.safe_load(filename.read_text())
            base = filename.parent
        self.profile = dict(profile)
        for key in (
            "checkout",
            "jobs_root",
            "floorplans",
            "task_assets",
            "release_lock",
        ):
            if key in self.profile:
                self.profile[key] = str((base / self.profile[key]).resolve())
        self.jobs = Path(self.profile["jobs_root"])
        self.jobs.mkdir(parents=True, exist_ok=True)

    def _job(self, job: SceneJobRef) -> Path:
        if (
            job.provider != self.provider_id
            or len(job.job_id) != 64
            or any(c not in "0123456789abcdef" for c in job.job_id)
        ):
            raise ValueError("Invalid RoboHome job reference")
        root = self.jobs / job.job_id
        if read(root / "request.json")["request_hash"] != job.request_hash:
            raise ValueError("Job request hash mismatch")
        return root

    def submit(
        self, request: SceneGenerationRequest, *, idempotency_key: str
    ) -> SceneJobRef:
        """Start a worker or recover the existing submission.

        Args:
            request: GenSim task inputs and generation options.
            idempotency_key: Durable identity shared across submission retries.

        Returns:
            Reference usable across provider instances sharing this job store.
        """
        opts = dict(request.options)
        if set(opts) - {
            "mode",
            "description",
            "floorplan_id",
            "seed",
            "task_assets_sha256",
            "floorplan_sha256",
            "release_sha256",
        }:
            raise ValueError("Unknown RoboHome generation option")
        if (
            not idempotency_key.strip()
            or opts.get("mode", "shell") not in {"shell", "furnished"}
            or type(opts.get("seed", 42)) is not int
        ):
            raise ValueError("Invalid job key, seed or generation mode")
        checkout = Path(self.profile["checkout"]).resolve(strict=True)
        revision = subprocess.check_output(
            ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
        ).strip()
        if revision != self.profile["revision"]:
            raise ValueError("RoboHome checkout differs from pinned revision")
        library = Path(
            self.profile.get(
                "floorplans",
                checkout / "src/engine/source/configs/floorplans/demo_floorplans.json",
            )
        )
        matches = [
            p
            for p in read(library)["plans"]
            if p["plan_id"] == opts.get("floorplan_id", "demo_1br")
        ]
        if len(matches) != 1:
            raise ValueError("Expected one matching floorplan")
        plan_hash = hashlib.sha256(
            json.dumps(matches[0], sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        if opts.get("floorplan_sha256", plan_hash) != plan_hash:
            raise ValueError("Floorplan content mismatch")
        root = self.jobs / hashlib.sha256(idempotency_key.encode()).hexdigest()
        root.mkdir(exist_ok=True)
        job = SceneJobRef(self.provider_id, root.name, request.request_hash)
        spec = {
            **request.to_dict(),
            "request_hash": job.request_hash,
            "profile": self.profile,
            "revision": revision,
            "plan_hash": plan_hash,
        }
        with lock(root / "submission.lock"):
            if (root / "request.json").exists():
                old = read(root / "request.json")
                for key in ("request_hash", "plan_hash", "revision", "profile"):
                    if old[key] != spec[key]:
                        raise ValueError(
                            "Idempotency key bound to different generation inputs"
                        )
                return job
            for field, sha in (
                ("image_path", "image_sha256"),
                ("requirements_path", "requirements_sha256"),
                ("task_spec_path", "task_spec_sha256"),
            ):
                if field in spec:
                    dst = root / (field + Path(spec[field]).suffix)
                    shutil.copyfile(spec[field], dst)
                    if digest(dst) != spec[sha]:
                        raise ValueError(f"Changed input {field}")
                    spec[field] = str(dst)
            write_json(root / "plans.json", {"plans": matches})
            write_json(root / "status.json", {"status": "queued"})
            write_json(root / "request.json", spec)
            with (
                (root / "worker.lock").open("a") as lease,
                (root / "worker.log").open("ab") as log,
            ):
                fcntl.flock(lease, fcntl.LOCK_EX)
                try:
                    subprocess.Popen(
                        [
                            sys.executable,
                            "-m",
                            "embodichain_robohome.worker",
                            str(root),
                        ],
                        stdout=log,
                        stderr=log,
                        stdin=subprocess.DEVNULL,
                        pass_fds=(lease.fileno(),),
                        start_new_session=True,
                    )
                except OSError as exc:
                    write_json(
                        root / "status.json", {"status": "failed", "reason": str(exc)}
                    )
                    raise
        return job

    def inspect(self, job: SceneJobRef) -> SceneJobStatus:
        """Read the recorded stage and detect workers that lost their lease.

        Args:
            job: Reference returned by submit.

        Returns:
            Current status and the last recorded generation stage.
        """
        root = self._job(job)
        with lock(root / "submission.lock"):
            state = read(root / "status.json")
            if state["status"] in {"running", "queued"}:
                with (root / "worker.lock").open("a") as fp:
                    try:
                        fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        pass
                    else:
                        state = read(root / "status.json")
                        if state["status"] in {"running", "queued"}:
                            state = {
                                "status": "unknown",
                                "reason": "Worker exited without a terminal record",
                            }
        return SceneJobStatus(
            job,
            state["status"],
            job.job_id if state["status"] == "succeeded" else None,
            state.get("reason"),
            {"stage": state.get("stage")},
        )

    def resume(self, job: SceneJobRef) -> SceneJobStatus:
        """Reconnect to a durable job.

        Args:
            job: Reference from a previous submission.

        Returns:
            Reconciled worker status.
        """
        return self.inspect(job)

    def cancel(self, job: SceneJobRef) -> CancellationReport:
        """Request cooperative cancellation.

        Args:
            job: Job to stop.

        Returns:
            Observed termination state and possible partial effects.
        """
        root = self._job(job)
        (root / "cancel").touch()
        state = self.inspect(job)
        return CancellationReport(
            job,
            state.status,
            state.status in {"cancelled", "succeeded", "failed"},
            partial_effects=True,
        )

    def materialize(self, job: SceneJobRef, output: Path) -> Path:
        """Publish a checked candidate at the caller's destination.

        Args:
            job: Completed generation job.
            output: Destination directory outside the job store.

        Returns:
            Path of the validated publication.
        """
        from embodichain.gen_sim.workflow import load_generated_scene

        root = self._job(job)
        if self.inspect(job).status != "succeeded":
            raise ValueError("Job has no completed scene")
        output = Path(output).absolute()
        if output.resolve().is_relative_to(self.jobs):
            raise ValueError("Publish outside the job store")
        output.parent.mkdir(parents=True, exist_ok=True)
        with lock(root / "publish.lock"):
            src = root / "candidate"
            if output.exists():
                load_generated_scene(output)
                if digest(src / "generated_scene.json") != digest(
                    output / "generated_scene.json"
                ):
                    raise FileExistsError(output)
                return output
            with tempfile.TemporaryDirectory(dir=output.parent) as temp:
                stage = Path(temp) / "scene"
                shutil.copytree(src, stage)
                load_generated_scene(stage)
                stage.rename(output)
        return output
