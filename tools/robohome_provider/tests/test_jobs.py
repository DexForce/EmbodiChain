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

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import time

import pytest
from embodichain.gen_sim.scene_providers import SceneGenerationRequest
from embodichain_robohome.provider import RoboHomeProvider, digest


@pytest.fixture
def submission(tmp_path):
    repo = tmp_path / "upstream"
    library = repo / "src/engine/source/configs/floorplans/demo_floorplans.json"
    library.parent.mkdir(parents=True)
    library.write_text(json.dumps({"plans": [{"plan_id": "demo_1br"}]}))
    (repo / "scene_workflow.py").write_text(
        "import time\nprint('entered',flush=True)\ntime.sleep(60)\n"
    )
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=fixture",
            "-c",
            "user.email=fixture@example.org",
            "commit",
            "-qm",
            "fixture",
        ],
        cwd=repo,
        check=True,
    )
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=repo, text=True
    ).strip()
    profile = dict(
        checkout=str(repo),
        revision=revision,
        jobs_root=str(tmp_path / "jobs"),
        python=sys.executable,
    )
    image = tmp_path / "input.png"
    image.write_bytes(b"fixture")
    req = tmp_path / "requirements.json"
    req.write_text("{}")
    request = SceneGenerationRequest(
        "job_test", image, digest(image), req, digest(req), tmp_path / "out"
    )
    return RoboHomeProvider(profile), request


def until(call, predicate):
    end = time.monotonic() + 20
    while time.monotonic() < end:
        value = call()
        if predicate(value):
            return value
        time.sleep(0.05)
    pytest.fail("timed out")


def test_concurrent_submit_resume_cancel(submission):
    provider, r = submission
    with ThreadPoolExecutor(2) as pool:
        refs = list(
            pool.map(lambda _: provider.submit(r, idempotency_key="key"), range(2))
        )
    job = refs[0]
    try:
        assert refs[1] == job
        with pytest.raises(ValueError, match="different generation inputs"):
            provider.submit(replace(r, options={"seed": 5}), idempotency_key="key")
        again = RoboHomeProvider(provider.profile)
        until(lambda: again.resume(job), lambda s: s.metadata["stage"] == "shell")
        assert again.cancel(job).job == job
        status = until(lambda: again.inspect(job), lambda s: s.status == "cancelled")
        assert status.candidate_id is None
        with pytest.raises(ValueError, match="no completed scene"):
            again.materialize(job, r.output)
        assert (
            len(
                list((Path(provider.profile["checkout"]) / "src/engine/runs").iterdir())
            )
            == 1
        )
    finally:
        provider.cancel(job)


def test_missing_furniture_release_is_explicit(submission):
    p, r = submission
    job = p.submit(replace(r, options={"mode": "furnished"}), idempotency_key="release")
    status = until(lambda: p.inspect(job), lambda s: s.status == "failed")
    assert "RHG_ROOTFS" in status.reason
    assert not (p.jobs / job.job_id / "candidate").exists()
