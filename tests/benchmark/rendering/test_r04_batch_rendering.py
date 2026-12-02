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

"""Check the R-04 input and paired-report contracts without a simulator."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest

from scripts.benchmark.tech_reports.assets.rendering import r04_assets as assets
from scripts.benchmark.tech_reports.rendering.experiments import _r04_results as results
from scripts.benchmark.tech_reports.rendering.experiments._r04_workload import (
    comparison_views,
)
from scripts.benchmark.tech_reports.rendering.experiments.r04_batch_rendering import (
    _rr_evidence,
)
from scripts.benchmark.tech_reports.rendering.platforms.isaaclab_r04 import (
    rtx_settings,
    srgb_lut,
)

pytestmark = pytest.mark.no_sim

_REVISION = "a" * 40
_NAME = "franka_workstation/scene.json"
_BODY = b"preview fixture"


@pytest.fixture
def manifest(monkeypatch: pytest.MonkeyPatch) -> dict:
    """Replace the release manifest with a one-file equivalent for download tests."""
    value = {
        "dataset_revision": _REVISION,
        "files": {_NAME: hashlib.sha256(_BODY).hexdigest()},
        "archive_root": "preview-v4",
    }
    monkeypatch.setattr(assets, "load_manifest", lambda: value)
    return value


def test_download_checks_the_pinned_index_and_offline_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, manifest: dict
) -> None:
    """Repair one corrupt online file and reject a corrupt offline cache."""
    entry = {
        "path": f"{assets.INPUT_PREFIX}/{_NAME}",
        "sha256": manifest["files"][_NAME],
        "size_bytes": len(_BODY),
    }
    index = {
        "schema_version": 1,
        "bundles": {
            assets.BUNDLE_ID: {
                "report_id": assets.REPORT_ID,
                "benchmark_id": assets.BENCHMARK_ID,
                "files": [entry],
            }
        },
    }
    (tmp_path / "index.json").write_text(json.dumps(index))
    path = tmp_path / entry["path"]
    path.parent.mkdir(parents=True)
    path.write_bytes(b"wrong contents!")
    calls = []

    def download(*, filename: str, **options: object) -> str:
        calls.append((filename, options))
        if options["force_download"]:
            path.write_bytes(_BODY)
        return str(tmp_path / filename)

    monkeypatch.setitem(
        sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=download)
    )
    root, metadata = assets.prepare_assets(destination=tmp_path / "unused")
    assert root / _NAME == path
    assert metadata["revision"] == _REVISION
    assert metadata["files"] == [entry]
    assert [(name, opt["force_download"]) for name, opt in calls] == [
        ("index.json", False),
        (entry["path"], False),
        (entry["path"], True),
    ]
    assert all(
        options["revision"] == _REVISION and options["token"] is False
        for _, options in calls
    )

    calls.clear()
    assets.prepare_assets(destination=tmp_path / "unused", offline=True)
    assert all(options["local_files_only"] for _, options in calls)
    path.write_bytes(b"wrong contents!")
    calls.clear()
    with pytest.raises(ValueError, match="checksum or size mismatch"):
        assets.prepare_assets(destination=tmp_path / "unused", offline=True)
    assert all(not options["force_download"] for _, options in calls)

    entry["path"] = f"{assets.INPUT_PREFIX}/../scene.json"
    (tmp_path / "index.json").write_text(json.dumps(index))
    calls.clear()
    with pytest.raises(ValueError, match="Unexpected path"):
        assets.prepare_assets(destination=tmp_path / "unused")
    assert [name for name, _ in calls] == ["index.json"]


def test_offline_archive_extracts_the_checked_input_only(
    tmp_path: Path, manifest: dict
) -> None:
    """Keep extra ZIP entries out of the validated input directory."""
    archive = tmp_path / "source.zip"
    with ZipFile(archive, "w") as bundle:
        bundle.writestr(f"preview-v4/{_NAME}", _BODY)
        bundle.writestr("preview-v4/benchmark/preview.png", b"extra")
        bundle.writestr("../escape.txt", b"extra")
    manifest["archive_sha256"] = assets.sha256_file(archive)
    root, provenance = assets.prepare_assets(
        destination=tmp_path / "prepared", asset_archive=archive
    )
    assert (root / _NAME).read_bytes() == _BODY
    assert len(list(root.rglob("*.*"))) == 1
    assert provenance["archive_sha256"] == manifest["archive_sha256"]
    with (root / _NAME).open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        assets.prepare_assets(destination=tmp_path / "unused", asset_root=root)


def test_source_views_and_rr_quality_are_preserved() -> None:
    """Check source view order and historical Q2 and Q3 parameter mapping."""
    views = comparison_views(1024)
    assert views[0]["eye"] == pytest.approx(
        [-0.28940278191378344, -2.034134220746719, 1.4603805874842208]
    )
    assert views[-1]["eye"] == pytest.approx(
        [-0.7395788584399503, -1.3549674452612925, 2.057685047670233]
    )
    assert comparison_views(16) == views[:16]
    assert comparison_views(2048) == views * 2
    assert [rtx_settings(quality)["/rtx/post/dlss/execMode"] for quality in (2, 3)] == [
        1,
        2,
    ]
    assert srgb_lut()[[0, 1, 55, 128, 255]].tolist() == [0, 13, 128, 188, 255]


def test_quality_counts_each_camera_and_common_valid_depth() -> None:
    """Compare one point with valid depth and a final camera with missed depth."""
    first = {"rgb": np.zeros((2, 1, 1, 3), dtype=np.uint8), "depth": np.ones((2, 1, 1))}
    second = {
        "rgb": np.array([0, 2], dtype=np.uint8)[:, None, None, None].repeat(3, -1),
        "depth": np.array([1.25, np.inf])[:, None, None],
    }
    metrics = results.quality_metrics(first, second)
    assert metrics["rgb_mae"] == 1.0
    assert metrics["rgb_rmse"] == pytest.approx(np.sqrt(2))
    assert metrics["depth_mask_iou"] == 0.5
    assert metrics["depth_mae_m"] == 0.25
    second["depth"][:] = np.inf
    with pytest.raises(ValueError, match="no overlapping"):
        results.quality_metrics(first, second)


def test_only_complete_pairs_produce_a_ratio_and_report_rebuilds(
    tmp_path: Path,
) -> None:
    """Use the median throughput of complete independent repeats."""
    report = {"settings": {}, "status": "success", "cases": [], "pairs": []}
    for repeat, dexsim_ms in enumerate((10, 20, 100), start=1):
        pair_id = f"pair-{repeat}"
        key = {"arenas": 16, "quality": 2, "mode": "static", "repeat": repeat}
        for backend, ms in (("dexsim", dexsim_ms), ("isaaclab", 40)):
            folder = f"{pair_id}-{backend}"
            case = {
                **key,
                "backend": backend,
                "status": "success",
                "directory": folder,
                "pair_id": pair_id,
            }
            report["cases"].append(case)
            (tmp_path / folder).mkdir()
            raw = {
                "config": {"frames": 1},
                "samples_s": [[0.0, ms / 1000, ms / 1000]],
                "telemetry_summary": dict.fromkeys(
                    [
                        "device_peak_mib",
                        "device_delta_mib",
                        "rss_delta_mib",
                        "gpu_mean_percent",
                    ]
                ),
            }
            (tmp_path / folder / "result.json").write_text(json.dumps(raw))
        report["pairs"].append(
            {
                **key,
                "id": pair_id,
                "rgb_mae": 0.0,
                "rgb_rmse": 0.0,
                "rgb_identical": True,
                "depth_mae_m": 0.0,
                "depth_mask_iou": 1.0,
                "image": f"{pair_id}/quality.png",
            }
        )
    summary = results.summarize(tmp_path, report)[0]
    assert summary["dexsim"]["batch_per_s"] == 50
    assert summary["dexsim"]["camera_frames_per_s"] == 800
    assert summary["speedup"] == 2
    report["cases"][-1]["status"] = "failed"
    report["pairs"].pop()
    assert results.summarize(tmp_path, report)[0]["speedup"] is None
    markdown = results.write_report(tmp_path, report).read_text()
    assert "| pair-3 | incomplete |" in markdown
    assert "2/3" in markdown
    assert markdown.count("## Leaderboard") == 1


def test_rr_uses_ready_evidence_and_rejects_fallback(tmp_path: Path) -> None:
    """A compatible driver may omit the optional DexSim batched-tile banner."""
    log = tmp_path / "process.log"
    configured = "DLSS configured for FastRT offscreen target: RR=true, SR=false\n"
    log.write_text(configured)
    with pytest.raises(RuntimeError, match="RR-ready evidence"):
        _rr_evidence(tmp_path, "dexsim", {})
    ready = (
        configured
        + "DLSS ready: render=74x74, target=128x128, cameras=1, RR=true, SR=false\n"
    )
    log.write_text(ready)
    assert "DLSS-ready" in _rr_evidence(tmp_path, "dexsim", {})[0]
    log.write_text(ready + "DLSS evaluation failed\n")
    with pytest.raises(RuntimeError, match="fallback or failure"):
        _rr_evidence(tmp_path, "dexsim", {})
