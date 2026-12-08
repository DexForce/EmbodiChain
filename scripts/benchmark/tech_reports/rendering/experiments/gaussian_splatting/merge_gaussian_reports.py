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
"""Merge independently measured renderer reports without pooling reference runs."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

from ._gaussian_compare_common import SCHEMA_VERSION, asset_fingerprint
from .gaussian_compare_html import generate_html_document
from ._gaussian_comparison_modes import (
    SPLATTING_ENGINES,
    canonical_engine,
    report_payload,
)
from .run_gaussian_compare import (
    DEFAULT_CAMERAS,
    DEFAULT_ENGINES,
    _add_batch_quality,
    _add_scaling_metrics,
    _engines,
    _write_reports,
)

__all__ = ["collect_reports", "merge_reports", "main"]

_CONFIG_FIELDS = (
    "cameras",
    "resolution",
    "camera_motion",
    "warmup",
    "measure",
    "repeats",
)


def _resolve_path(value: str, report_path: Path) -> Path:
    path = Path(value)
    return (path if path.is_absolute() else report_path.parent / path).resolve()


def _fingerprint_sha(value: Any, report_path: Path, field: str) -> str:
    if isinstance(value, dict) and value.get("sha256"):
        return str(value["sha256"])
    if isinstance(value, str) and value:
        return str(asset_fingerprint(_resolve_path(value, report_path))["sha256"])
    raise ValueError(f"{report_path}: successful row omitted {field} SHA256")


def _row_contract(row: dict[str, Any], report_path: Path) -> dict[str, Any]:
    """Normalize identity fields while preserving the original row verbatim."""
    gpu_ids = {
        str(row[field]["uuid"]).lower()
        for field in ("gpu", "gpu_identity")
        if isinstance(row.get(field), dict) and row[field].get("uuid")
    }
    if len(gpu_ids) != 1:
        raise ValueError(f"{report_path}: successful row needs one consistent GPU UUID")
    required = (
        "resolution",
        "camera_motion",
        "sh_degree",
        "warmup_frames",
        "measure_frames",
    )
    missing = [field for field in required if row.get(field) is None]
    if missing:
        raise ValueError(f"{report_path}: successful row omitted {missing}")
    return {
        "asset_sha256": _fingerprint_sha(row.get("asset"), report_path, "asset"),
        "camera_sha256": _fingerprint_sha(
            row.get("camera_file"), report_path, "camera_file"
        ),
        "gpu_uuid": next(iter(gpu_ids)),
        **{field: row[field] for field in required},
    }


def _validate_against_configuration(
    contract: dict[str, Any], config: dict[str, Any], report_path: Path
) -> None:
    for row_field, config_field in (
        ("resolution", "resolution"),
        ("camera_motion", "camera_motion"),
        ("warmup_frames", "warmup"),
        ("measure_frames", "measure"),
    ):
        if contract[row_field] != config[config_field]:
            raise ValueError(
                f"{report_path}: row/configuration mismatch for {config_field}"
            )
    if config.get("camera_file"):
        camera_sha = _fingerprint_sha(config["camera_file"], report_path, "camera_file")
        if camera_sha != contract["camera_sha256"]:
            raise ValueError(f"{report_path}: row/configuration camera SHA256 mismatch")


def _reference_identity(row: dict[str, Any]) -> tuple[Any, ...]:
    version = row.get("engine_version")
    if not version:
        raise ValueError("duplicate gsplat rows require an explicit engine_version")
    return version, row.get("engine_commit"), row.get("packed")


def _batch_api_identity(row: dict[str, Any]) -> dict[str, str | None] | None:
    native_api = row.get("batch_api")
    mode = row.get("batch_api_mode")
    if row["case_engine"] == "isaacsim":
        if mode is None:
            mode = {
                "multiple RenderProducts in one blocking Replicator step": "render-products",
            }.get(native_api)
        if mode not in ("tiled", "render-products") or not native_api:
            raise ValueError(
                "Isaac successful rows require an unambiguous batching mode and native API"
            )
    if native_api is None and mode is None:
        return None
    return {"mode": mode, "native_api": native_api}


def collect_reports(
    report_paths: list[Path], expected_engines: list[str] | None = None
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Validate reports and retain exactly one row for every measured matrix cell.

    Only successful gsplat duplicates can be omitted, after checking their
    renderer version and capture file SHA256. Missing cells become explicit
    failed rows, so downstream aggregation cannot mistake a partial run for a
    complete requested matrix. Repeat and camera counts come from the saved configuration.
    """
    declared_engines = [
        canonical_engine(engine)
        for engine in (
            DEFAULT_ENGINES if expected_engines is None else expected_engines
        )
    ]
    if set(declared_engines) - {*SPLATTING_ENGINES, "gsplat", "ovrtx"}:
        raise ValueError(
            "merge_reports merges splatting participants only; combine separate relighting JSON using build_report.sh --relighting-json"
        )
    if (
        not report_paths
        or not declared_engines
        or len(set(declared_engines)) != len(declared_engines)
    ):
        raise ValueError("provide input reports and unique expected engines")
    # Legacy callers listed gsplat among the compared engines. Its captures
    # remain required for quality, independently of the participant matrix.
    engines = [engine for engine in declared_engines if engine != "gsplat"]
    config: dict[str, Any] | None = None
    shared_contract: dict[str, Any] | None = None
    engine_batch_apis: dict[str, dict[str, str | None]] = {}
    cells: dict[tuple[str, int, int], dict[str, Any]] = {}
    provenance: dict[str, Any] = {
        "policy": "first input gsplat timing retained; duplicate timings are never pooled",
        "projection_note": (
            "The camera-file calibration defines actual projection matrices. "
            "Legacy input/worker fx_fy values can retain synthetic-camera CLI defaults; "
            "the merged configuration derives intrinsics from the camera file."
        ),
        "inputs": [],
        "omitted_reference_rows": [],
        "expected_cameras": list(DEFAULT_CAMERAS),
        "expected_engines": engines,
        "reference_engine": "gsplat",
    }
    for input_path in report_paths:
        report_path = input_path.resolve()
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report.get("schema") != SCHEMA_VERSION:
            raise ValueError(f"{report_path}: unsupported report schema")
        report = report_payload(report)
        current_config = report["configuration"]
        if current_config.get("reference_engine", "gsplat") != "gsplat":
            raise ValueError(
                f"{report_path}: report merging requires a gsplat quality reference; "
                "keep DexSim-flat self-comparisons as separate reports"
            )
        missing = [field for field in _CONFIG_FIELDS if field not in current_config]
        if missing:
            raise ValueError(f"{report_path}: configuration omitted {missing}")
        if (
            not isinstance(current_config["repeats"], int)
            or current_config["repeats"] < 1
        ):
            raise ValueError(f"{report_path}: repeats must be a positive integer")
        if config is None:
            config = copy.deepcopy(current_config)
        for field in _CONFIG_FIELDS:
            if current_config[field] != config[field]:
                raise ValueError(
                    f"{report_path}: incompatible configuration for {field}"
                )
        report_sha = asset_fingerprint(report_path)["sha256"]
        provenance["inputs"].append(
            {
                "path": str(report_path),
                "sha256": report_sha,
                "created_at": report.get("created_at"),
                "configuration": copy.deepcopy(current_config),
                "provenance": copy.deepcopy(report.get("provenance", {})),
            }
        )
        source_rows = [
            (collection, row_index, original)
            for collection in ("results", "reference_results")
            for row_index, original in enumerate(report.get(collection, []))
        ]
        for collection, row_index, original in source_rows:
            row = copy.deepcopy(original)
            engine = row.get("case_engine")
            cameras, repeat = row.get("camera_count"), row.get("repeat")
            if collection == "reference_results" and engine != "gsplat":
                raise ValueError(
                    f"{report_path}: reference_results contains non-reference engine {engine}"
                )
            if engine not in engines and engine != "gsplat":
                raise ValueError(f"{report_path}: unexpected engine {engine}")
            if cameras not in config.get(
                "cameras", DEFAULT_CAMERAS
            ) or repeat not in range(config["repeats"]):
                raise ValueError(
                    f"{report_path}: unexpected matrix cell {(engine, cameras, repeat)}"
                )
            key = engine, cameras, repeat
            source = {
                "path": str(report_path),
                "sha256": report_sha,
                "row_index": row_index,
                "row_collection": collection,
            }
            row["merge_source"] = source
            if row.get("sample_output"):
                row["sample_output"] = str(
                    _resolve_path(row["sample_output"], report_path)
                )
            if row.get("status") == "ok":
                batch_api = _batch_api_identity(row)
                if batch_api is not None:
                    if (
                        engine in engine_batch_apis
                        and engine_batch_apis[engine] != batch_api
                    ):
                        raise ValueError(
                            f"{report_path}: mixed batch APIs or modes for {engine}"
                        )
                    engine_batch_apis[engine] = batch_api
                    if engine == "isaacsim" and current_config.get(
                        "isaac_batch_api"
                    ) not in (
                        None,
                        batch_api["mode"],
                    ):
                        raise ValueError(
                            f"{report_path}: Isaac row/configuration batch API mismatch"
                        )
                contract = _row_contract(row, report_path)
                _validate_against_configuration(contract, current_config, report_path)
                if shared_contract is None:
                    shared_contract = contract
                for field, value in shared_contract.items():
                    if contract[field] != value:
                        raise ValueError(
                            f"{report_path}: incompatible row contract for {field}"
                        )
                capture = row.get("capture_output")
                if not capture:
                    raise ValueError(
                        f"{report_path}: successful cell {key} omitted capture"
                    )
                capture_path = _resolve_path(capture, report_path)
                row["capture_output"] = str(capture_path)
                row["merge_capture_sha256"] = asset_fingerprint(capture_path)["sha256"]
                # Canonical fingerprints let quality reuse verify relocated
                # report paths without importing any GPU renderer.
                row["camera_file"] = {
                    "path": (
                        str(_resolve_path(row["camera_file"], report_path))
                        if isinstance(row["camera_file"], str)
                        else row["camera_file"].get("path")
                    ),
                    "sha256": contract["camera_sha256"],
                }
            if key in cells:
                kept = cells[key]
                if engine != "gsplat":
                    raise ValueError(
                        f"{report_path}: duplicate non-reference cell {key}"
                    )
                if row.get("status") != "ok" or kept.get("status") != "ok":
                    raise ValueError(
                        f"{report_path}: failed gsplat duplicate cannot be omitted"
                    )
                if _reference_identity(row) != _reference_identity(kept):
                    raise ValueError(
                        f"{report_path}: duplicate gsplat version/options differ for {key}"
                    )
                if row["merge_capture_sha256"] != kept["merge_capture_sha256"]:
                    raise ValueError(
                        f"{report_path}: duplicate gsplat capture SHA256 differs for {key}"
                    )
                provenance["omitted_reference_rows"].append(
                    {
                        **source,
                        "camera_count": cameras,
                        "repeat": repeat,
                        "capture_output": row["capture_output"],
                        "capture_sha256": row["merge_capture_sha256"],
                        "engine_version": row["engine_version"],
                        "retained_source": copy.deepcopy(kept["merge_source"]),
                    }
                )
                continue
            cells[key] = row
    assert config is not None
    results = []
    for engine in [*engines, "gsplat"]:
        for cameras in config.get("cameras", DEFAULT_CAMERAS):
            for repeat in range(config["repeats"]):
                results.append(
                    cells.get(
                        (engine, cameras, repeat),
                        {
                            "case_engine": engine,
                            "camera_count": cameras,
                            "repeat": repeat,
                            "status": "failed",
                            "reason": "missing expected independent-process matrix cell",
                        },
                    )
                )
    config.update(engines=engines, cameras=list(config.get("cameras", DEFAULT_CAMERAS)))
    provenance["expected_cameras"] = config["cameras"]
    provenance["expected_repeats"] = config["repeats"]
    config["isaac_batch_api"] = engine_batch_apis.get("isaacsim", {}).get("mode")
    provenance["shared_contract"] = shared_contract
    provenance["engine_batch_apis"] = engine_batch_apis
    return config, results, provenance


def merge_reports(
    report_paths: list[Path],
    output_dir: Path,
    output_stem: str = "comparison",
    expected_engines: list[str] | None = None,
) -> tuple[list[Path], bool]:
    """Write the existing report formats and return paths plus matrix success."""
    if (output_dir / f"{output_stem}.json").resolve() in {
        path.resolve() for path in report_paths
    }:
        raise ValueError("the output report must not overwrite an input report")
    config, results, provenance = collect_reports(report_paths, expected_engines)
    participant_matrix_complete = all(
        row.get("status") == "ok"
        for row in results
        if row.get("case_engine") != "gsplat"
    )
    reference_matrix_complete = all(
        row.get("status") == "ok"
        for row in results
        if row.get("case_engine") == "gsplat"
    )
    _add_scaling_metrics(results)
    _add_batch_quality(results)
    synthetic_fx_fy = config.get("synthetic_fx_fy") or config["fx_fy"]
    args = argparse.Namespace(
        **{
            key: value
            for key, value in config.items()
            if key not in ("resolution", "fx_fy")
        },
        width=config["resolution"][0],
        height=config["resolution"][1],
        fx=synthetic_fx_fy[0],
        fy=synthetic_fx_fy[1],
        output_dir=output_dir,
        output_stem=output_stem,
    )
    args.ply = Path(args.ply)
    args.quality_reference = config.get("reference_engine", "gsplat")
    if getattr(args, "camera_file", None):
        args.camera_file = _resolve_path(args.camera_file, report_paths[0].resolve())
    paths = _write_reports(args, results)
    payload = json.loads(paths[0].read_text(encoding="utf-8"))
    payload["provenance"]["merge"] = provenance
    payload["participant_matrix_complete"] = participant_matrix_complete
    payload["reference_matrix_complete"] = reference_matrix_complete
    payload["matrix_complete"] = all(row.get("status") == "ok" for row in results)
    paths[0].write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    paths[3].write_text(
        generate_html_document(
            {
                **payload,
                "results": payload["summary"],
                "image_results": payload["results"],
            },
            source_label=paths[0].name,
            artifact_root=paths[0].parent,
        ),
        encoding="utf-8",
    )
    return paths, payload["matrix_complete"]


def main(argv: list[str] | None = None) -> int:
    """Merge reports, returning 1 for incomplete matrices and 2 for conflicts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--output-stem", default="comparison")
    parser.add_argument(
        "--expected-engines", type=_engines, default=list(DEFAULT_ENGINES)
    )
    args = parser.parse_args(argv)
    try:
        paths, complete = merge_reports(
            args.reports, args.output_dir, args.output_stem, args.expected_engines
        )
    except (ValueError, KeyError, OSError) as error:
        print(f"Cannot merge benchmark reports: {error}", file=sys.stderr)
        return 2
    for path in paths:
        print(path)
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
