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

"""Contract tests for GitHub Actions workflows."""

from __future__ import annotations

import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile
from urllib.error import HTTPError
from zipfile import ZipFile

import pytest
import yaml

pytestmark = pytest.mark.no_sim

_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def _load_workflow(name: str) -> dict:
    workflow_path = _REPOSITORY_ROOT / ".github" / "workflows" / name
    return yaml.load(workflow_path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)


def _eligible_jobs(
    name: str,
    event_name: str,
    *,
    draft: bool = False,
    packaging: bool = True,
    ref: str = "refs/heads/main",
) -> set[str]:
    """Evaluate the workflows' boolean job conditions with successful dependencies."""
    workflow = _load_workflow(name)
    conditions = {
        name: job.get("if", "true").removeprefix("${{").removesuffix("}}")
        for name, job in workflow["jobs"].items()
    }
    # JavaScript shares the operators used by these GitHub Actions conditions.
    # Translate the hyphenated job identifier to JavaScript bracket notation.
    conditions = {
        name: condition.replace("needs.docs-changes", "needs['docs-changes']")
        for name, condition in conditions.items()
    }
    context = {
        "github": {
            "event_name": event_name,
            "event": (
                {"pull_request": {"draft": draft}}
                if event_name == "pull_request"
                else {}
            ),
            "ref": ref,
        },
        "needs": {
            name: {
                "result": "success",
                "outputs": {
                    "required": "true",
                    "packaging": "true" if packaging else "false",
                    "needs_tests": "true",
                    "needs_gpu": "true",
                    "split_gpu": "true" if event_name != "pull_request" else "false",
                    "needs_docs": "true",
                },
            }
            for name in workflow["jobs"]
        },
        "conditions": conditions,
    }
    script = """
const {github, needs, conditions} = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const always = () => true;
const startsWith = (value, prefix) => value.startsWith(prefix);
const eligible = Object.entries(conditions).filter(([, condition]) =>
  new Function('github', 'needs', 'always', 'startsWith', `return (${condition});`)(
    github, needs, always, startsWith));
process.stdout.write(JSON.stringify(eligible.map(([name]) => name)));
"""
    result = subprocess.run(
        ["node", "-e", script],
        input=json.dumps(context),
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )
    return set(json.loads(result.stdout))


@pytest.mark.parametrize("workflow_name", ["main.yml", "dataset-tooling.yml"])
def test_draft_pr_skips_every_ci_job(workflow_name: str) -> None:
    assert _eligible_jobs(workflow_name, "pull_request", draft=True) == set()


@pytest.mark.parametrize("workflow_name", ["main.yml", "dataset-tooling.yml"])
def test_ready_pr_triggers_and_runs_ci(workflow_name: str) -> None:
    workflow = _load_workflow(workflow_name)
    assert {"opened", "synchronize", "reopened", "ready_for_review"} <= set(
        workflow["on"]["pull_request"]["types"]
    )
    assert _eligible_jobs(workflow_name, "pull_request") == set(workflow["jobs"]) - {
        "test_gpu"
    }


def test_package_build_is_selective_and_only_tags_upload() -> None:
    assert "release-build" not in _eligible_jobs(
        "main.yml", "pull_request", packaging=False
    )
    steps = _load_workflow("main.yml")["jobs"]["release-build"]["steps"]
    upload = next(
        step for step in steps if step.get("name") == "Upload validated distributions"
    )
    assert (
        upload["if"]
        == "github.event_name == 'push' && startsWith(github.ref, 'refs/tags/v')"
    )


def test_publisher_requires_complete_matching_pair(tmp_path: Path) -> None:
    """Stop a partial, mixed-version or unexpected download before the first upload."""
    steps = _load_workflow("release-publish.yml")["jobs"]["publish"]["steps"]
    guard = next(
        step for step in steps if step.get("name") == "Verify paired release files"
    )
    publish = next(
        step for step in steps if "gh-action-pypi-publish" in step.get("uses", "")
    )
    assert steps.index(guard) < steps.index(publish)
    dist = tmp_path / "dist"
    dist.mkdir()
    for project in ("embodichain", "embodichain_extensions"):
        for suffix in ("-py3-none-any.whl", ".tar.gz"):
            (dist / f"{project}-1.2.3{suffix}").write_bytes(b"artifact")

    def check() -> int:
        return subprocess.run(
            ["bash", "-c", guard["run"]],
            cwd=tmp_path,
            env={**os.environ, "RELEASE_TAG": "v1.2.3"},
            timeout=10,
        ).returncode

    assert check() == 0
    source = dist / "embodichain_extensions-1.2.3.tar.gz"
    source.rename(dist / "embodichain_extensions-1.2.2.tar.gz")
    assert check() != 0
    source.write_bytes(b"artifact")
    assert check() != 0
    (dist / "embodichain_extensions-1.2.2.tar.gz").unlink()
    source.unlink()
    assert check() != 0


def test_publisher_runs_projects_independently() -> None:
    job = _load_workflow("release-publish.yml")["jobs"]["publish"]
    assert job["strategy"]["fail-fast"] == "false"
    assert set(job["strategy"]["matrix"]["package"]) == {"sdk", "extensions"}
    (upload,) = [
        step
        for step in job["steps"]
        if "gh-action-pypi-publish" in step.get("uses", "")
    ]
    assert upload["with"]["packages-dir"] == "publish/${{ matrix.package }}/"


def test_publisher_resume_requires_main() -> None:
    assert _eligible_jobs("release-publish.yml", "workflow_dispatch") == {"publish"}
    assert not _eligible_jobs(
        "release-publish.yml", "workflow_dispatch", ref="refs/heads/other"
    )


@pytest.mark.parametrize(
    "mode", ["fresh", "partial", "complete", "mismatch", "unavailable"]
)
def test_publisher_stages_only_missing_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """A retry must preserve the validated input and never replace published files."""
    steps = _load_workflow("release-publish.yml")["jobs"]["publish"]["steps"]
    stage = next(step for step in steps if step.get("id") == "stage")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RELEASE_TAG", "v0.4.0")
    monkeypatch.setenv(
        "GITHUB_EVENT_NAME", "release" if mode == "fresh" else "workflow_dispatch"
    )
    output = tmp_path / "outputs"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    dist = tmp_path / "dist"
    dist.mkdir()
    files = {}
    for project in ("embodichain", "embodichain-extensions"):
        files[project] = []
        for suffix in ("-py3-none-any.whl", ".tar.gz"):
            name = f"{project.replace('-', '_')}-0.4.0{suffix}"
            (dist / name).write_bytes(name.encode())
            files[project].append(name)

    def lookup(url: str, *, timeout: int) -> BytesIO:
        assert mode != "fresh"
        project = url.split("/")[-3]
        assert url == f"https://pypi.org/pypi/{project}/0.4.0/json"
        if mode == "unavailable":
            raise HTTPError(url, 503, "Unavailable", {}, None)
        if mode == "partial" and project == "embodichain-extensions":
            raise HTTPError(url, 404, "Not found", {}, None)
        rows = []
        for name in files[project][: 1 if mode == "partial" else 2]:
            digest = hashlib.sha256(name.encode()).hexdigest()
            if mode == "mismatch" and project == "embodichain-extensions":
                digest = "0" * 64
            rows.append({"filename": name, "digests": {"sha256": digest}})
        return BytesIO(json.dumps({"urls": rows}).encode())

    monkeypatch.setattr("urllib.request.urlopen", lookup)
    if mode in {"mismatch", "unavailable"}:
        with pytest.raises(SystemExit if mode == "mismatch" else HTTPError):
            exec(stage["run"], {})
        return
    exec(stage["run"], {})
    for key, project in (
        ("sdk", "embodichain"),
        ("extensions", "embodichain-extensions"),
    ):
        expected = set(files[project])
        if mode == "complete":
            expected.clear()
        elif mode == "partial" and key == "sdk":
            expected.remove(files[project][0])
        staged = tmp_path / "publish" / key
        assert {path.name for path in staged.iterdir()} == expected
        assert f"{key}={str(bool(expected)).lower()}" in output.read_text().splitlines()
        for name in expected:
            assert (staged / name).read_bytes() == (dist / name).read_bytes()
    assert len(list(dist.iterdir())) == 4


@pytest.mark.parametrize("event_name", ["schedule", "workflow_dispatch"])
def test_non_pr_test_runs_do_not_require_a_pull_request(event_name: str) -> None:
    assert _eligible_jobs("main.yml", event_name) == set(
        _load_workflow("main.yml")["jobs"]
    ) - {"release-build"}


def test_main_push_preserves_lint_and_docs_build() -> None:
    assert _eligible_jobs("main.yml", "push") == {"lint", "docs-changes", "build"}


def test_release_tag_preserves_distribution_build() -> None:
    assert _eligible_jobs("main.yml", "push", ref="refs/tags/v0.3.1") == {
        "lint",
        "docs-changes",
        "release-build",
    }


def test_dataset_tools_can_still_run_manually() -> None:
    assert _eligible_jobs("dataset-tooling.yml", "workflow_dispatch") == {
        "offline-tools",
        "lerobot-sdk",
        "lerobot-export",
    }


def test_automatic_pages_deployment_requires_existing_docs_artifact() -> None:
    jobs = _load_workflow("docs-pages.yml")["jobs"]

    assert "inspect-docs-artifact" in jobs

    inspection = jobs["inspect-docs-artifact"]
    deployment = jobs["deploy-from-artifact"]
    assert "environment" not in inspection
    assert inspection["outputs"]["exists"] == "${{ steps.artifact.outputs.exists }}"
    assert deployment["needs"] == "inspect-docs-artifact"
    deploy_condition = deployment["if"]
    assert deploy_condition.startswith("always() &&")
    assert "needs.inspect-docs-artifact.outputs.exists == 'true'" in deploy_condition
    assert "inputs.artifact_run_id != ''" in deploy_condition


def test_manual_docs_build_trusts_checkout_before_architecture_generation() -> None:
    jobs = _load_workflow("docs-pages.yml")["jobs"]
    steps = jobs["build-and-deploy"]["steps"]
    step_names = [step.get("name", "") for step in steps]

    trust_index = step_names.index("Trust checked-out repository")
    build_index = step_names.index("Build docs site")
    trust_command = steps[trust_index]["run"]

    assert trust_index < build_index
    assert (
        'git config --global --add safe.directory "$GITHUB_WORKSPACE"' in trust_command
    )


@pytest.mark.parametrize("job_name", ["deploy-from-artifact", "deploy-manual-build"])
def test_pages_paths_merge_under_deployment_lock_and_verify_versions(
    job_name: str,
) -> None:
    workflow = _load_workflow("docs-pages.yml")
    assert "'github-pages'" in workflow["concurrency"]["group"]
    assert workflow["concurrency"]["cancel-in-progress"] == "false"
    steps = workflow["jobs"][job_name]["steps"]
    names = [step.get("name", "") for step in steps]
    prepare = names.index("Preserve currently published versions")
    upload = names.index("Upload Pages artifact")
    publish = names.index("Deploy GitHub Pages")
    verify = names.index("Verify deployed artifact")
    assert prepare < upload < publish < verify
    assert "prepare_docs_deployment.py prepare" in steps[prepare]["run"]
    assert "prepare_docs_deployment.py verify" in steps[verify]["run"]
    assert steps[upload]["with"]["retention-days"] == "90"
    checkout = next(
        step for step in steps if step.get("uses", "").startswith("actions/checkout@")
    )
    assert checkout["with"]["ref"] == "${{ github.workflow_sha }}"


def test_release_dispatch_reports_child_without_timing_out_while_queued() -> None:
    steps = _load_workflow("docs-pages.yml")["jobs"]["redispatch-release"]["steps"]
    command = steps[0]["run"]
    assert "gh workflow run docs-pages.yml" in command
    assert "gh run watch" not in command
    assert "GITHUB_STEP_SUMMARY" in command


@pytest.mark.parametrize(
    ("workflow_name", "job_name", "step_name"),
    [
        ("main.yml", "test", "Install test package"),
        ("main.yml", "test_gpu", "Install test package"),
        ("main.yml", "build", "Build docs"),
        ("docs-pages.yml", "build-and-deploy", "Build docs site"),
    ],
)
def test_package_install_uses_explicit_public_index_and_private_sources(
    workflow_name: str, job_name: str, step_name: str
) -> None:
    steps = _load_workflow(workflow_name)["jobs"][job_name]["steps"]
    install = next(step for step in steps if step.get("name") == step_name)
    script = install["run"].replace("\\\n", " ")
    commands = [
        line.lstrip()
        for line in script.splitlines()
        if line.lstrip().startswith(
            (
                "pip install ",
                "python -m pip --isolated install ",
                "python scripts/install_dev.py ",
                '"${install[@]}" ',
            )
        )
    ]

    # Each invocation must override any mirror inherited from the runner image.
    assert commands
    assert all("--index-url https://pypi.org/simple" in command for command in commands)
    package_install = next(
        command for command in commands if "--extra-index-url" in command
    )
    assert "python scripts/install_dev.py" in script
    assert "--extra-index-url http://pyp.open3dv.site:2345/simple/" in package_install
    assert "--trusted-host pyp.open3dv.site" in package_install
    assert "--extra-index-url https://download.blender.org/pypi/" in package_install


@pytest.mark.parametrize(
    ("workflow_name", "job_name", "step_name"),
    [
        ("main.yml", "build", "Build docs"),
        ("main.yml", "test_docs", "Install docs test dependencies"),
        ("docs-pages.yml", "build-and-deploy", "Build docs site"),
    ],
)
def test_docs_dependencies_override_inherited_pip_index(
    workflow_name: str, job_name: str, step_name: str
) -> None:
    steps = _load_workflow(workflow_name)["jobs"][job_name]["steps"]
    install = next(step for step in steps if step.get("name") == step_name)
    commands = install["run"].replace("\\\n", " ").splitlines()
    arguments = shlex.split(
        next(command for command in commands if "docs/requirements.txt" in command)
    )
    assert "--isolated" in arguments
    assert arguments[arguments.index("--index-url") + 1] == "https://pypi.org/simple"


def test_simulator_test_job_installs_node_before_workflow_contract_tests() -> None:
    steps = _load_workflow("main.yml")["jobs"]["test"]["steps"]
    setup_index = next(
        i
        for i, step in enumerate(steps)
        if step.get("uses", "").startswith("actions/setup-node@")
    )
    tests_index = next(
        i for i, step in enumerate(steps) if step.get("name") == "Run selected tests"
    )
    assert steps[setup_index]["with"]["node-version"] == "22"
    assert setup_index < tests_index
    capture_index = next(
        i
        for i, step in enumerate(steps)
        if step.get("name") == "Preserve Node path for login shells"
    )
    assert setup_index < capture_index < tests_index
    assert "GITHUB_ENV" in steps[capture_index]["run"]
    assert 'export PATH="${CI_NODE_BIN_DIR}:${PATH}"' in steps[tests_index]["run"]


def test_test_job_restores_git_access_before_running_selected_tests(
    tmp_path: Path,
) -> None:
    """Run the workflow preparation against a checkout with untrusted ownership."""
    steps = _load_workflow("main.yml")["jobs"]["test"]["steps"]
    tests = next(step for step in steps if step.get("name") == "Run selected tests")
    assert tests["shell"] == "bash -l {0}"
    preparation = tests["run"].split("python scripts/ci/run_test_plan.py", 1)[0]
    preparation = preparation.replace(
        'source activate "$EMBODICHAIN_ENV"', ":"
    ).replace("node --version", ":")
    repository = tmp_path / "checkout with spaces"
    repository.mkdir()
    config = tmp_path / "gitconfig"
    config.write_text("")
    environment = os.environ.copy()
    environment.update(
        GIT_CONFIG_GLOBAL=str(config),
        GIT_CONFIG_NOSYSTEM="1",
        GITHUB_WORKSPACE=str(repository),
        CI_NODE_BIN_DIR="",
        XDG_RUNTIME_DIR=str(tmp_path / "xdg-runtime"),
    )
    for args in (
        ["init", "-q"],
        [
            "-c",
            "user.name=CI Test",
            "-c",
            "user.email=ci@example.org",
            "commit",
            "--allow-empty",
            "-qm",
            "fixture",
        ],
    ):
        subprocess.run(["git", *args], cwd=repository, env=environment, check=True)
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=repository, env=environment, text=True
    ).strip()
    environment["GIT_TEST_ASSUME_DIFFERENT_OWNER"] = "1"
    untrusted = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repository,
        env=environment,
        capture_output=True,
        text=True,
    )
    assert untrusted.returncode != 0
    assert "dubious ownership" in untrusted.stderr
    prepared = subprocess.run(
        ["bash", "-e", "-c", preparation],
        cwd=repository,
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert prepared.returncode == 0, prepared.stdout + prepared.stderr
    assert (
        subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repository, env=environment, text=True
        ).strip()
        == revision
    )


def test_gpu_test_job_prepares_headless_sdl_runtime() -> None:
    jobs = _load_workflow("main.yml")["jobs"]
    assert jobs["build"]["env"]["PIP_CACHE_DIR"] == "/cache/pip"
    for job_name, step_name in (
        ("test", "Run selected tests"),
        ("test_gpu", "Run GPU tests"),
    ):
        job = jobs[job_name]
        activation = next(
            step
            for step in job["steps"]
            if step.get("uses") == "./.github/actions/activate-conda"
        )
        assert activation["with"]["profile"] == "py312"
        assert job["env"]["SDL_VIDEODRIVER"] == "dummy"
        assert job["env"]["XDG_RUNTIME_DIR"] == "/tmp/embodichain-ci-runtime"
        assert job["env"]["WARP_CACHE_PATH"] == "/cache/warp-py312-cu128"
        assert job["env"]["CUDA_CACHE_PATH"] == "/cache/nv-compute-cu128"
        assert job["env"]["TORCHINDUCTOR_CACHE_DIR"] == "/cache/torchinductor-py312"
        assert job["env"]["HF_HOME"] == "/cache/huggingface"
        selected = next(step for step in job["steps"] if step.get("name") == step_name)
        assert 'install -d -m 0700 "$XDG_RUNTIME_DIR"' in selected["run"]


@pytest.mark.parametrize(
    "event,mode,slow_only,split",
    [
        ("pull_request", "full-pr", False, False),
        ("pull_request", "partial", True, False),
        ("schedule", "full", False, True),
        ("workflow_dispatch", "partial", False, False),
    ],
)
def test_accelerator_job_selection(
    tmp_path: Path, event: str, mode: str, slow_only: bool, split: bool
) -> None:
    jobs = _load_workflow("main.yml")["jobs"]
    plan = next(step for step in jobs["test_plan"]["steps"] if step.get("id") == "plan")
    script = (
        plan["run"].split("python - <<'PY'")[1].split("\n", 1)[1].rsplit("\nPY", 1)[0]
    )
    lanes = (
        {"slow_lanes": {"slow-gpu": ["tests/test_a.py"]}}
        if slow_only
        else {"lanes": {"gpu": ["tests"]}}
    )
    (tmp_path / "test-plan.json").write_text(json.dumps({"mode": mode, **lanes}))
    lines = subprocess.check_output(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        env={**os.environ, "EVENT_NAME": event},
        text=True,
    )
    output = dict(line.split("=", 1) for line in lines.splitlines())
    assert output["needs_gpu"] == "true"
    assert output["split_gpu"] == str(split).lower()
    assert json.loads(output["gpu_shards"]) == ([1, 2] if split else [1])


def test_accelerator_lane_has_one_owner_and_required_coverage_evidence() -> None:
    jobs = _load_workflow("main.yml")["jobs"]
    test_run = next(
        step["run"]
        for step in jobs["test"]["steps"]
        if step.get("name") == "Run selected tests"
    )
    gpu_run = next(
        step["run"]
        for step in jobs["test_gpu"]["steps"]
        if step.get("name") == "Run GPU tests"
    )
    assert "--lane gpu" in test_run and "SPLIT_GPU" in test_run
    assert "--lane fast" in test_run and "--lane sim" in test_run
    assert "--lane gpu" in gpu_run
    assert "--shard-index" in gpu_run and "--shard-total" in gpu_run
    assert (
        jobs["test_gpu"]["strategy"]["matrix"]["shard"]
        == "${{ fromJson(needs.test_plan.outputs.gpu_shards) }}"
    )
    assert "needs_gpu" in jobs["test_plan"]["outputs"]
    assert "gpu_shards" in jobs["test_plan"]["outputs"]
    assert "split_gpu" in jobs["test_gpu"]["if"]
    for job, run in (("test", test_run), ("test_gpu", gpu_run)):
        proof = next(
            step
            for step in jobs[job]["steps"]
            if step.get("name") == "Publish required test coverage"
        )
        assert "--coverage-output " + proof["with"]["path"] in run
        assert proof["with"]["if-no-files-found"] == "error"
        assert proof.get("continue-on-error", "false") == "false"
    assert not any(
        "cache/restore" in step.get("uses", "") for step in jobs["test_gpu"]["steps"]
    )
    assert any(
        "coverage_audit.py" in s.get("run", "") for s in jobs["test_gate"]["steps"]
    )


@pytest.mark.parametrize(
    (
        "test_result",
        "gpu_needed",
        "gpu_result",
        "packaging_needed",
        "packaging_result",
        "expected",
    ),
    [
        ("success", "true", "success", "true", "success", 0),
        ("failure", "true", "success", "false", "skipped", 1),
        ("success", "true", "failure", "false", "skipped", 1),
        ("success", "true", "skipped", "false", "skipped", 1),
        ("success", "false", "skipped", "false", "skipped", 0),
        ("success", "false", "failure", "false", "skipped", 1),
        ("success", "false", "skipped", "true", "failure", 1),
        ("success", "false", "skipped", "true", "skipped", 1),
    ],
)
def test_metrics_upload_is_optional_but_required_checks_block(
    test_result: str,
    gpu_needed: str,
    gpu_result: str,
    packaging_needed: str,
    packaging_result: str,
    expected: int,
) -> None:
    jobs = _load_workflow("main.yml")["jobs"]
    for job_name, upload_name, run_name in (
        ("test", "Upload test phase metrics", "Run selected tests"),
        ("test_gpu", "Upload GPU test phase metrics", "Run GPU tests"),
    ):
        steps = jobs[job_name]["steps"]
        upload = next(step for step in steps if step.get("name") == upload_name)
        assert upload["if"] == "always()"
        assert upload["continue-on-error"] == "true"
        selected = next(step for step in steps if step.get("name") == run_name)
        assert selected.get("continue-on-error", "false") == "false"
        assert jobs[job_name].get("continue-on-error", "false") == "false"
    assert {"test", "test_gpu", "docs-changes", "release-build"} <= set(
        jobs["test_gate"]["needs"]
    )
    gate = jobs["test_gate"]["steps"][0]
    assert gate["env"]["TEST_RESULT"] == "${{ needs.test.result }}"
    assert gate["env"]["TEST_GPU_RESULT"] == "${{ needs.test_gpu.result }}"
    assert gate["env"]["GPU_NEEDED"] == "${{ needs.test_plan.outputs.split_gpu }}"
    result = subprocess.run(
        ["bash", "-c", gate["run"]],
        env={
            **os.environ,
            "LINT_RESULT": "success",
            "PACKAGING_NEEDED": packaging_needed,
            "PACKAGING_RESULT": packaging_result,
            "PLAN_RESULT": "success",
            "DOCS_RESULT": "success",
            "DOCS_NEEDED": "true",
            "TESTS_NEEDED": "true",
            "TEST_RESULT": test_result,
            "GPU_NEEDED": gpu_needed,
            "TEST_GPU_RESULT": gpu_result,
        },
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == expected


@pytest.mark.parametrize(
    "invalid_contents",
    [
        None,
        "missing_robots",
        "missing_models",
        "missing_sensors",
        "missing_solvers",
        "missing_entry_point",
        "missing_task_mesh",
        "wrong_entry_point_group",
        "missing_asset_entry_point",
        "retired_robot_module",
        "foreign_package",
        "bytecode",
        "extensions_in_core",
        "required_extensions",
        "wrong_sdk_license",
        "missing_extension_notice",
        "stale_source_notice",
    ],
)
def test_release_guard_validates_core_and_extension_wheels(
    tmp_path: Path, invalid_contents: str | None
) -> None:
    """Execute the release guard against wheels, including invalid artifacts."""
    steps = _load_workflow("main.yml")["jobs"]["release-build"]["steps"]
    guard = next(
        step for step in steps if step.get("name") == "Validate wheel contents"
    )
    script = guard["run"].split("python - <<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
    version = "0.1.0"
    (tmp_path / "VERSION").write_text(version)
    task_config = "embodichain/extensions/tasks/configs/tasks/manipulation/tableware/pour_water/env.yaml"
    source = tmp_path / "extensions/src" / task_config
    source.parent.mkdir(parents=True)
    source.write_text("physics: default\n")
    mesh_source = source.parent / "boundaries/cup.obj"
    mesh_source.parent.mkdir()
    mesh_source.write_text("v 0 0 0\n")
    task_mesh = mesh_source.relative_to(tmp_path / "extensions/src").as_posix()
    entry_points = (
        "[embodichain.tasks]\nofficial_tasks = embodichain.extensions.tasks\n\n"
        "[embodichain.robots]\nofficial = embodichain.extensions.robots._catalog:ROBOT_CONFIGS\n"
        "\n[embodichain.assets]\n"
        "official_robots = embodichain.extensions.robots._asset_catalog:ROBOT_ASSETS\n"
    )
    if invalid_contents == "missing_entry_point":
        entry_points = entry_points.replace(
            "[embodichain.robots]\nofficial = embodichain.extensions.robots._catalog:ROBOT_CONFIGS\n",
            "",
        )
    elif invalid_contents == "wrong_entry_point_group":
        entry_points = entry_points.replace("[embodichain.robots]", "[other.robots]")
    elif invalid_contents == "missing_asset_entry_point":
        entry_points = entry_points.split("[embodichain.assets]", 1)[0]
    core_info = f"embodichain-{version}.dist-info"
    extension_info = f"embodichain_extensions-{version}.dist-info"
    core_metadata = [f"Version: {version}"]
    for extra in ("extensions", "policy-deploy", "rigidformer"):
        core_metadata.append(f"Provides-Extra: {extra}")
        requirement = "embodichain-extensions"
        if invalid_contents != "required_extensions" or extra != "extensions":
            requirement += f'; extra == "{extra}"'
        core_metadata.append(f"Requires-Dist: {requirement}")
    core_members = {
        "embodichain/VERSION": version,
        "embodichain/gen_sim/asset_engine/configs/gen_config.json": "{}",
        "embodichain/data/_asset_registry.py": "",
        f"embodichain-{version}.data/data/share/embodichain/examples/__init__.py": "",
        f"{core_info}/METADATA": "\n".join(core_metadata) + "\n",
        f"{core_info}/entry_points.txt": (
            "[console_scripts]\nembodichain = embodichain.__main__:main\n"
        ),
    }
    members = {
        "embodichain/extensions/__init__.py": "",
        "embodichain/extensions/solvers/__init__.py": "",
        "embodichain/extensions/sensors/__init__.py": "",
        "embodichain/extensions/tasks/__init__.py": "",
        task_config: source.read_text(),
        task_mesh: mesh_source.read_text(),
        "embodichain/extensions/robots/__init__.py": "",
        "embodichain/extensions/robots/_catalog.py": "ROBOT_CONFIGS = {}\n",
        "embodichain/extensions/robots/_asset_catalog.py": "ROBOT_ASSETS = {}\n",
        "embodichain/extensions/robots/franka/assets.py": "",
        "embodichain/extensions/robots/dexforce/w1/assets.py": "",
        "embodichain/extensions/benchmarks/__init__.py": "",
        "embodichain/extensions/models/__init__.py": "",
        f"{extension_info}/METADATA": (
            f"Version: {version}\nRequires-Dist: embodichain[learning]=={version}\n"
            "Requires-Dist: roma==1.5.4\n"
        ),
        f"{extension_info}/entry_points.txt": entry_points,
    }
    if invalid_contents == "missing_robots":
        members = {
            path: data
            for path, data in members.items()
            if not path.startswith("embodichain/extensions/robots/")
        }
    elif invalid_contents == "missing_models":
        members = {
            path: data
            for path, data in members.items()
            if not path.startswith("embodichain/extensions/models/")
        }
    elif invalid_contents in {"missing_sensors", "missing_solvers"}:
        prefix = (
            "embodichain/extensions/" + invalid_contents.removeprefix("missing_") + "/"
        )
        members = {
            path: data for path, data in members.items() if not path.startswith(prefix)
        }
    elif invalid_contents == "retired_robot_module":
        members["embodichain/extensions/robots/franka_panda.py"] = ""
    elif invalid_contents == "foreign_package":
        members["foreign/__init__.py"] = ""
    elif invalid_contents == "bytecode":
        members[
            "embodichain/extensions/robots/__pycache__/_catalog.cpython-311.pyc"
        ] = ""
    elif invalid_contents == "extensions_in_core":
        core_members["embodichain/extensions/__init__.py"] = ""
    elif invalid_contents == "missing_task_mesh":
        del members[task_mesh]
    notices = {
        "LICENSE": "Apache text",
        "NOTICE": "Attribution",
        "licenses/model.txt": "Model terms",
    }
    for path, text in notices.items():
        (tmp_path / path).parent.mkdir(exist_ok=True)
        (tmp_path / path).write_text(text)
    dist = tmp_path / "dist"
    dist.mkdir()
    for name, files in (
        ("embodichain", core_members),
        ("embodichain_extensions", members),
    ):
        info = f"{name}-{version}.dist-info"
        expression = (
            "MIT"
            if invalid_contents == "wrong_sdk_license" and info == core_info
            else "Apache-2.0"
        )
        files[f"{info}/METADATA"] += f"License-Expression: {expression}\n"
        with tarfile.open(dist / f"{name}-{version}.tar.gz", "w:gz") as archive:
            for path, text in notices.items():
                source_file = tmp_path / path
                if invalid_contents == "stale_source_notice" and path == "NOTICE":
                    source_file = tmp_path / "LICENSE"
                archive.add(source_file, arcname=f"{name}-{version}/{path}")
                files[f"{info}/METADATA"] += f"License-File: {path}\n"
                files[f"{info}/licenses/{path}"] = text
        if invalid_contents == "missing_extension_notice" and info == extension_info:
            del files[f"{info}/licenses/NOTICE"]
        with ZipFile(dist / f"{name}-{version}-py3-none-any.whl", "w") as wheel:
            for path, data in files.items():
                wheel.writestr(path, data)

    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
    )

    if invalid_contents is None:
        assert result.returncode == 0, result.stdout + result.stderr
    else:
        assert result.returncode != 0
        if invalid_contents == "stale_source_notice":
            assert "Invalid source distribution contents" in result.stderr
        else:
            assert "Invalid wheel contents" in result.stderr
