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

"""Exercise the 3DGS asset, launcher, and saved-report boundaries without a GPU."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.benchmark.tech_reports.assets.rendering.gaussian_splatting import (
    download_assets,
)

pytestmark = pytest.mark.no_sim

_ROOT = Path(__file__).resolve().parents[3]
_LAUNCHERS = (
    _ROOT / "scripts/benchmark/tech_reports/rendering/experiments/gaussian_splatting"
)
_PREFIX = "reports/3dgs-benchmark/inputs/gaussian_splatting"
_PUBLIC_REPO = "DexForceAI/embodichain_reports"
_GARDEN_REPO = "DexForceAI/embodichain_3dgs_garden"


@pytest.fixture
def asset_inventory(tmp_path: Path) -> tuple[Path, list[dict], dict[str, bytes]]:
    """Create a small inventory with the same split as the published inputs."""
    document = download_assets.load_manifest(download_assets.DEFAULT_MANIFEST)
    document["assets"] = [record for record in document["assets"] if record["required"]]
    bodies = {record["id"]: record["id"].encode() for record in document["assets"]}
    for record in document["assets"]:
        data = bodies[record["id"]]
        record.update(size_bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    for bundle, digit in zip(document["hub"]["bundles"], ("a", "b"), strict=True):
        bundle["revision"] = digit * 40
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(document))
    return path, document["assets"], bodies


def test_public_asset_selection_and_private_offline_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    asset_inventory: tuple[Path, list[dict], dict[str, bytes]],
) -> None:
    """Filter requests by scene and retain the PLY names in the Hub snapshot."""
    monkeypatch.delenv("BENCH_3DGS_OFFLINE", raising=False)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    manifest, records, bodies = asset_inventory
    requests: list[dict] = []
    blobs = tmp_path / "blobs"
    blobs.mkdir()
    for name, data in bodies.items():
        (blobs / name).write_bytes(data)

    def download(**options: object) -> str:
        requests.append(options)
        repo = options["repo_id"]
        name = str(options["filename"])
        private = repo == _GARDEN_REPO
        snapshot = tmp_path / ("garden-snapshot" if private else "public-snapshot")
        snapshot.mkdir(exist_ok=True)
        selected = [r for r in records if (r["group"] == "garden") == private]
        files = {
            f"{_PREFIX}/" + ("Garden/" if private else "") + r["path"]: r
            for r in selected
        }
        path = snapshot / name
        if name == "index.json":
            bundle_id = (
                "3dgs-benchmark-garden" if private else "3dgs-benchmark-splatting"
            )
            path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "bundles": {
                            bundle_id: {
                                "report_id": "3dgs-benchmark",
                                "benchmark_id": "gaussian_splatting",
                                "files": [
                                    {
                                        "path": filename,
                                        "sha256": r["sha256"],
                                        "size_bytes": r["size_bytes"],
                                    }
                                    for filename, r in files.items()
                                ],
                            }
                        },
                    }
                )
            )
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.is_symlink():
                path.symlink_to(blobs / files[name]["id"])
        return str(path)

    monkeypatch.setitem(
        sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=download)
    )
    root = tmp_path / "local assets"
    parser = download_assets.build_parser()
    args = ["--manifest", str(manifest), "--asset-root", str(root)]
    public = download_assets.run(
        parser.parse_args([*args, "--ensure-inputs", str(root / "dexshop3.ply")])
    )
    assert public["status"] == "ok"
    assert [request["filename"] for request in requests] == [
        "index.json",
        f"{_PREFIX}/dexshop3.ply",
    ]
    assert all(
        r["repo_id"] == _PUBLIC_REPO
        and r["revision"] == "a" * 40
        and r["token"] is False
        and not r["local_files_only"]
        for r in requests
    )
    assert Path(public["requested_paths"][0]).name == "dexshop3.ply"

    requests.clear()
    garden = root / "Garden/garden_normals.ply"
    paths = [str(garden), str(garden) + ".gsmesh"]
    private_args = [*args, "--ensure-inputs", *paths]
    authorized = download_assets.run(parser.parse_args(private_args))
    assert authorized["status"] == "ok"
    assert all(
        r["repo_id"] == _GARDEN_REPO
        and r["revision"] == "b" * 40
        and r["token"] is True
        for r in requests
    )
    assert (
        authorized["requested_paths"][1] == authorized["requested_paths"][0] + ".gsmesh"
    )

    requests.clear()
    offline = download_assets.run(parser.parse_args([*private_args, "--offline"]))
    assert offline["requested_paths"] == authorized["requested_paths"]
    assert requests and all(
        r["local_files_only"] and r["token"] is False for r in requests
    )


def test_local_file_mismatch_is_reported_and_preserved(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    asset_inventory: tuple[Path, list[dict], dict[str, bytes]],
) -> None:
    manifest, _, bodies = asset_inventory
    path = tmp_path / "dexshop3.ply"
    contents = bodies["dexshop3"].upper()
    path.write_bytes(contents)

    def unexpected_download(**options: object) -> str:
        pytest.fail(f"Local validation unexpectedly fetched {options['filename']}")

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(hf_hub_download=unexpected_download),
    )
    args = download_assets.build_parser().parse_args(
        [
            "--manifest",
            str(manifest),
            "--asset-root",
            str(tmp_path),
            "--verify-only",
            "--asset",
            "dexshop3",
        ]
    )
    result = download_assets.run(args)
    assert result["status"] == "failed"
    assert result["files"][0]["reason"] == "sha256_mismatch"
    assert path.read_bytes() == contents


def test_suite_dry_run_handles_caller_relative_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("BENCH_ASSET_ROOT", raising=False)
    result = subprocess.run(
        [
            str(_LAUNCHERS / "run_all.sh"),
            "--dry-run",
            "--quick",
            "--no-relighting",
            "--offline",
            "--asset-root",
            "local assets",
            "--session-dir",
            "smoke result",
        ],
        cwd=tmp_path,
        env={**os.environ, "DEXSIM_PYTHON": "/unavailable/bin/python"},
        capture_output=True,
        text=True,
        check=True,
    )
    output = result.stdout
    assert "engines dexsim-splatting,dexsim-hlod,genesis-nyx" in output
    assert "4 warmup / 20 measured / 1 repeats" in output
    assert f"{tmp_path}/smoke result" in output
    assert f"{tmp_path}/local\\ assets/dexshop3.ply" in output
    assert f"--lod {tmp_path}/local\\ assets/University" in output
    assert "Relighting plan command" not in output
    assert not list(tmp_path.iterdir())


def test_report_rebuild_reads_legacy_partial_session(tmp_path: Path) -> None:
    stage = tmp_path / "legacy suite" / "dexshop3"
    stage.mkdir(parents=True)
    source = stage / "comparison.json"
    source.write_text(
        json.dumps(
            {
                "schema": "dexsim-3dgs-renderer-comparison/v1",
                "configuration": {
                    "ply": "dexshop3.ply",
                    "engines": ["dexsim-splatting"],
                    "cameras": [1],
                },
                "results": [
                    {
                        "case_engine": "dexsim-splatting",
                        "camera_count": 1,
                        "repeat": 0,
                        "status": "failed",
                        "reason": "worker verification fixture",
                    },
                ],
            }
        )
    )
    original = source.read_bytes()
    result = subprocess.run(
        [str(_LAUNCHERS / "build_report.sh"), "--session-dir", "legacy suite"],
        cwd=tmp_path,
        env={**os.environ, "DEXSIM_PYTHON": sys.executable, "HF_HUB_OFFLINE": "1"},
        capture_output=True,
        text=True,
        check=True,
    )
    report = (stage.parent / "comparison.html").read_text()
    assert "using available inputs" in result.stderr
    assert 'class="status failed">failed' in report
    assert "DexShop3" in report
    assert source.read_bytes() == original
