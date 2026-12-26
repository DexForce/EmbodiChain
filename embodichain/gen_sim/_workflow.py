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

"""GenSim CLI and application workflow through configured Task Program execution."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import shutil
import uuid
import time
import subprocess
import sys
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from ._run_config import _RunCfg
    from .scene_providers import SceneGenerationProvider, SceneJobRef, SceneJobStatus
    from .services.runtime import GenSimServices

__all__: list[str] = []


def main(
    argv: Sequence[str] | None = None, *, prog: str = "embodichain gensim run"
) -> None:
    """Generate, automatically bind, preflight and execute a configured task.

    Args:
        argv: Arguments after the workflow command.
        prog: Display name supplied by the unified GenSim dispatcher.
    """
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument(
        "--config", type=Path, required=True, help="Versioned GenSim run YAML."
    )
    parser.add_argument("--image", type=Path, help="Override the input photograph.")
    parser.add_argument("--instruction", help="Override the complete task instruction.")
    parser.add_argument(
        "--output",
        "--output-root",
        "--output_root",
        type=Path,
        help="New run directory.",
    )
    parser.add_argument(
        "--scene", type=Path, help="Reuse a scene workspace instead of generating it."
    )
    parser.add_argument(
        "--task", type=Path, help="Reuse a published task plan instead of planning it."
    )
    parser.add_argument("--task-id", "--task_id", help="Override the task identity.")
    parser.add_argument("--device", help="Execution device, for example cpu or cuda:0.")
    parser.add_argument(
        "--headless", action=argparse.BooleanOptionalAction, default=None
    )
    args = parser.parse_args(argv)
    from ._run_config import _load_run_config

    try:
        cfg = _load_run_config(args)
    except (OSError, ValueError, TypeError) as error:
        parser.error(str(error))
    report = _run(cfg)
    print(f"Run manifest: {cfg.output / 'run_manifest.json'}")
    if report["status"] != "succeeded":
        raise SystemExit(1)


def _wait_for_scene_job(
    provider: SceneGenerationProvider, job: SceneJobRef, output: Path, timeout_s: int
) -> SceneJobStatus:
    from .task_engine.orchestration.workflow_artifacts import write_run_json

    write_run_json(output / "scene_job_ref.json", job.to_dict())
    deadline = time.monotonic() + timeout_s
    while True:
        status = provider.inspect(job)
        if (
            status.job.provider,
            status.job.job_id,
            status.job.request_hash,
        ) != (job.provider, job.job_id, job.request_hash):
            raise ValueError("Scene provider returned a different job")
        write_run_json(output / "scene_job.json", status.to_dict())
        if status.status not in {"queued", "running"}:
            break
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"Scene job still active: {job.job_id}")
        time.sleep(min(1.0, remaining))
    return status


def _run(cfg: _RunCfg, *, services: GenSimServices | None = None) -> dict[str, Any]:
    if cfg.feedback is not None:
        from ._feedback import _run_feedback

        return _run_feedback(cfg, services=services)
    return _run_once(cfg, services=services)


def _run_once(
    cfg: _RunCfg,
    *,
    services: GenSimServices | None = None,
    expected_bindings: dict | None = None,
) -> dict[str, Any]:
    from PIL import Image
    from .services.runtime import service_scope
    from .task_engine.orchestration.workflow_artifacts import (
        validate_run_output_directory,
        write_run_json,
    )
    from ._run_binding import _bind_deployment, _load_runtime
    from ._run_execution import _execute_deployment
    from ._run_image import _find_previous_cleanup, _prepare_image

    # Decode the trusted robot/policy inputs before incurring generation costs.
    runtime, policy, profile = _load_runtime(cfg)
    with Image.open(cfg.image) as image:
        image.verify()
        size = image.size
    raw_sha256 = hashlib.sha256(cfg.image.read_bytes()).hexdigest()
    camera = cfg.input_camera
    if camera is not None and (camera["sha256"] != raw_sha256 or size != (640, 480)):
        raise ValueError("input_camera must match the exact 640 × 480 raw head frame")
    previous_cleanup = None
    reused_plan = None
    if cfg.task is not None:
        from .workflow import load_task_plan

        reused_plan = load_task_plan(cfg.task)
        if reused_plan["instruction"] != cfg.instruction.strip() or (
            camera is None and reused_plan["image_sha256"] != raw_sha256
        ):
            raise ValueError(
                "task was planned for a different instruction or image than this run"
            )
        if camera is not None:
            previous_cleanup = _find_previous_cleanup(cfg.task, reused_plan, camera)
    output = validate_run_output_directory(cfg.output)
    output.mkdir(parents=True, exist_ok=False)
    source = output / ("source_image" + cfg.image.suffix.lower())
    shutil.copyfile(cfg.image, source)
    if hashlib.sha256(source.read_bytes()).hexdigest() != raw_sha256:
        raise ValueError("Input image changed while copying it into the run")
    manifest: dict[str, Any] = {
        "schema_version": "embodichain.gensim-run/v1",
        "task_id": cfg.task_id,
        "policy_sha256": hashlib.sha256(cfg.execution_policy.read_bytes()).hexdigest(),
        "instruction": cfg.instruction,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_image_sha256": raw_sha256,
        "image_sha256": raw_sha256,
        "status": "running",
        "run_id": uuid.uuid4().hex,
        "stages": {},
        "execution_ready": False,
        "runtime_evidence_status": "not_run",
        "task_spec_verdict": "not_evaluated",
    }
    stage = "image_preprocessing" if camera is not None else "task_plan"

    def update(status: str) -> None:
        manifest["stage"] = stage
        manifest["stages"][stage] = status
        write_run_json(output / "run_manifest.json", manifest)

    run = None
    try:
        with service_scope(services) as run:
            if camera is not None:
                update("running")
                prepared = output / "image_preprocessing"
                source = _prepare_image(
                    source,
                    prepared,
                    run,
                    previous_cleanup=previous_cleanup,
                    expected_sha256=(
                        reused_plan["image_sha256"] if reused_plan is not None else None
                    ),
                )
                manifest["image_sha256"] = hashlib.sha256(
                    source.read_bytes()
                ).hexdigest()
                manifest["image_preprocessing"] = {
                    "view": camera["view"],
                    "input_image": str(source),
                    "report": str(prepared / "preparation.json"),
                }
                if previous_cleanup is not None:
                    manifest["image_preprocessing"]["reused_from"] = str(
                        previous_cleanup
                    )
                update("reused" if previous_cleanup is not None else "succeeded")
                stage = "task_plan"
            from .workflow import (
                load_generated_scene,
                load_task_plan,
                materialize_scene_generation,
                plan_image_task,
                prepare_task_deployment,
                qualify_task_scene,
                submit_scene_generation,
            )
            from .scene_providers import (
                SceneGenerationRequest,
                load_scene_generation_provider,
            )

            if cfg.task is not None:
                # Reuse a published plan read-only, as --scene reuses a scene.
                task = output / "task"
                shutil.copytree(cfg.task, task)
                manifest["task_reused_from"] = str(cfg.task)
                update("reused")
            else:
                update("running")
                task = plan_image_task(
                    source,
                    cfg.instruction,
                    output / "task",
                    task_id=cfg.task_id,
                    services=run,
                    max_repairs=cfg.planning_repairs,
                )
                update("succeeded")
            plan = load_task_plan(task)
            if plan["image_sha256"] != manifest["image_sha256"]:
                raise ValueError(
                    "Task plan and effective run image have different hashes"
                )
            manifest["task_id"] = plan["task_id"]
            manifest["instruction"] = plan["instruction"]
            manifest["spec_digest"] = plan.get("spec_digest")
            manifest["graph_digest"] = plan["semantic_graph_sha256"]
            manifest["plan_digest"] = plan["plan_digest"]

            stage = "scene"
            update("running")
            scene = cfg.scene
            if scene is None:
                requirements = task / "scene_requirements.json"
                provider_profile = dict(cfg.scene_provider["profile"])
                if cfg.scene_provider["id"] == "legacy_scene_engine":
                    provider_profile["_services"] = run
                provider = load_scene_generation_provider(
                    cfg.scene_provider["id"], provider_profile
                )
                task_document = plan.get("task_document")
                task_spec = (
                    task / "task_spec_v1.json"
                    if task_document is not None
                    and any(
                        row.get("consumer") == "scene"
                        and row.get("key") == "scene_objects"
                        for row in task_document["configuration"]["requirements"]
                    )
                    else None
                )
                request = SceneGenerationRequest(
                    task_id=plan["task_id"],
                    image_path=source,
                    image_sha256=manifest["image_sha256"],
                    requirements_path=requirements,
                    requirements_sha256=hashlib.sha256(
                        requirements.read_bytes()
                    ).hexdigest(),
                    output=output / "scene-job",
                    options=cfg.scene_provider.get("options", {}),
                    task_spec_path=task_spec,
                    task_spec_sha256=(
                        plan["artifacts"]["task_spec_v1.json"]
                        if task_spec is not None
                        else None
                    ),
                )
                request_key = hashlib.sha256(
                    (
                        cfg.scene_provider["id"]
                        + request.request_hash
                        + plan["task_id"]
                    ).encode("utf-8")
                ).hexdigest()
                job = submit_scene_generation(
                    provider, request, idempotency_key=request_key
                )
                status = _wait_for_scene_job(
                    provider, job, output, cfg.scene_wait_timeout_s
                )
                if status.status != "succeeded":
                    raise RuntimeError(
                        f"Scene generation {status.status}: {status.reason or job.job_id}"
                    )
                scene = materialize_scene_generation(provider, job, output / "scene")
            manifest["scene"] = str(scene)
            manifest["task"] = str(task)
            update("succeeded")
            stage = "binding"
            update("running")
            if (
                hashlib.sha256(cfg.execution_policy.read_bytes()).hexdigest()
                != manifest["policy_sha256"]
            ):
                raise ValueError("Execution policy changed after task planning")
            if (scene / "generated_scene.json").is_file():
                load_generated_scene(scene)
                qualification = qualify_task_scene(
                    task,
                    scene,
                    cfg.runtime,
                    cfg.execution_policy,
                    output / "qualification",
                    services=run,
                )
                qualification_value = json.loads(
                    (qualification / "scene_qualification.json").read_text()
                )
                if qualification_value["status"] != "accepted":
                    raise ValueError(
                        "Generated scene qualification "
                        + qualification_value["status"]
                        + ": "
                        + json.dumps(qualification_value["issues"], ensure_ascii=False)
                    )
                if (
                    expected_bindings is not None
                    and qualification_value["bindings"] != expected_bindings
                ):
                    raise ValueError(
                        "Feedback revision changed a frozen role or robot binding"
                    )
                deployment = prepare_task_deployment(
                    task,
                    scene,
                    qualification,
                    cfg.runtime,
                    cfg.execution_policy,
                    output / "prepared",
                    skill_options=cfg.binding.get("profile", {}).get("action_options"),
                    expected_revisions={"plan_digest": manifest["plan_digest"]},
                )
            else:
                deployment = _bind_deployment(
                    cfg,
                    scene,
                    task,
                    runtime,
                    policy,
                    profile,
                    services=run,
                    expected_plan_digest=manifest["plan_digest"],
                )
            manifest["deployment"] = str(deployment)
            update("succeeded")
            if cfg.prepare_grasps:
                stage = "grasp_preparation"
                update("running")
                with (output / "grasp_preparation.log").open(
                    "w", encoding="utf-8"
                ) as log:
                    subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "embodichain",
                            "affordance",
                            "precompute-grasp-cache",
                            "--gym-config",
                            str(deployment),
                        ],
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=True,
                    )
                update("succeeded")
            stage = "execution"
            manifest["execution_ready"] = True
            manifest["runtime_evidence_status"] = "running"
            from .task_spec import canonical_hash

            bundle_files = {}
            for path in deployment.parent.rglob("*"):
                if path.is_file():
                    digest = hashlib.sha256()
                    with path.open("rb") as stream:
                        while block := stream.read(1024 * 1024):
                            digest.update(block)
                    bundle_files[path.relative_to(deployment.parent).as_posix()] = (
                        digest.hexdigest()
                    )
            manifest["attempt_id"] = uuid.uuid4().hex
            manifest["bundle_digest"] = canonical_hash(bundle_files)
            manifest["program_digest"] = bundle_files["program.json"]
            manifest["scene_digest"] = hashlib.sha256(
                (
                    (scene / "generated_scene.json")
                    if (scene / "generated_scene.json").is_file()
                    else (scene / "scene_export" / "scene_config.json")
                ).read_bytes()
            ).hexdigest()
            update("running")
            capture_options = {}
            if cfg.feedback is not None:
                from ._placement_capture import _PlacementCapture

                capture_options["placement_capture"] = _PlacementCapture(
                    task, scene, qualification, manifest, cfg.feedback
                )
            report = _execute_deployment(
                deployment,
                device=cfg.device,
                headless=cfg.headless,
                recording=output / "recording" if cfg.recording else None,
                **capture_options,
            )
            physical_verdict = "unavailable"
            if cfg.feedback is not None:
                evidence = report.pop("placement_evidence", None)
                if evidence is not None:
                    physical_verdict = evidence["evaluation"]["status"]
                    write_run_json(output / "physical_report.json", evidence)
                manifest["task_spec_verdict"] = physical_verdict
            write_run_json(output / "execution_report.json", report)
            write_run_json(
                output / "attempt_feedback.json",
                {
                    "schema_version": "embodichain.attempt-feedback/v1",
                    **{
                        key: manifest[key]
                        for key in (
                            "run_id",
                            "attempt_id",
                            "spec_digest",
                            "graph_digest",
                            "plan_digest",
                            "bundle_digest",
                            "scene_digest",
                            "program_digest",
                            "policy_sha256",
                        )
                    },
                    "static_validation": "validated",
                    "planning_feasibility": "see_execution_segments",
                    "execution": report["status"],
                    "physical_verdict": physical_verdict,
                    "persistence": "unverified",
                    "capture_step": report.get("length"),
                    "execution_report": "execution_report.json",
                    "execution_report_digest": canonical_hash(report),
                    "issues": [
                        {
                            "node_id": s.get("name"),
                            "code": s.get("failure_reason"),
                            "expected": "segment success",
                            "measured": s.get("success"),
                        }
                        for s in report.get("segments", [])
                        if s.get("success") is False
                    ],
                    "missing_evidence": (
                        []
                        if physical_verdict in {"satisfied", "failed"}
                        else ["independent_task_spec_evaluation"]
                    ),
                },
            )
            manifest["runtime_evidence_status"] = report["status"]
            manifest["status"] = (
                "succeeded"
                if report["completed"] and report["all_success"]
                else "failed"
            )
            update(manifest["status"])
            from .task_engine._review import write_review

            try:
                write_review(task, output / "task_review.html", output)
            except (ValueError, OSError, KeyError, TypeError) as error:
                manifest["review_error"] = str(error)
                write_run_json(output / "run_manifest.json", manifest)
    except BaseException as error:
        manifest["status"] = (
            "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        )
        manifest["error_type"] = type(error).__name__
        manifest["error"] = str(error)
        if stage == "execution":
            manifest["runtime_evidence_status"] = "unavailable"
        update(manifest["status"])
        raise
    finally:
        if run is not None:
            run.write_records(output / "service_calls.json")
    return manifest
