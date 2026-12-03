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
"""Build a portable multi-scene 3DGS report from saved comparison JSON files.

Each supplied splatting asset is an independent sheet, retaining its available
flat/HLOD/compressed variants, quality metrics and native captures. The report
can include Shop, University of Opole and additional named scenes. The script is
CPU-only: it never imports a renderer, so it can rebuild the report after an
Isaac Sim core dump or a reboot without touching the GPU.

Run
  ./build_report.sh \
    --dexshop-json results/suite_.../dexshop3/comparison.json \
    --hlod-json results/suite_.../hlod/comparison.json \
    --output results/suite_.../comparison.html
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Mapping

from .gaussian_compare_html import generate_suite_document
from ._gaussian_comparison_modes import report_payload

__all__ = ["build_report", "main"]

SHEET_KEYS = ("dexshop", "hlod")


def _load_payload(path: Path) -> dict[str, Any]:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"comparison JSON not found: {resolved}")
    try:
        payload = json.loads(resolved.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{resolved}: invalid JSON ({error})") from error
    if not isinstance(payload, Mapping):
        raise ValueError(f"{resolved}: comparison JSON root must be an object")
    if not isinstance(payload.get("results"), list):
        raise ValueError(f"{resolved}: comparison JSON has no results list")
    return dict(payload)


def _as_sheet_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve the summary rows and retain raw rows for the image gallery."""
    return {
        **payload,
        "results": payload.get("summary") or payload.get("results", []),
        "image_results": payload.get("image_results", payload.get("results", [])),
    }


def _describe(label: str, payload: Mapping[str, Any]) -> dict[str, Any]:
    payload = report_payload(payload)
    configuration = payload.get("configuration") or {}
    rows = [row for row in payload.get("results", []) if isinstance(row, Mapping)]
    ok = [row for row in rows if row.get("status") == "ok"]
    failed = [
        row for row in rows if row.get("status") not in ("ok", "skipped", "unsupported")
    ]
    return {
        "sheet": label,
        "asset": Path(str(configuration.get("ply") or "")).name or None,
        "engines": configuration.get("engines"),
        "cameras": configuration.get("cameras"),
        "rows": len(rows),
        "ok": len(ok),
        "failed": len(failed),
        "skipped": list(configuration.get("skipped_cells") or [])
        + [
            f"{row.get('case_engine')}:{row.get('camera_count')}"
            for row in rows
            if row.get("status") in ("skipped", "unsupported")
        ],
        "reference_engine": configuration.get("reference_engine"),
    }


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def _discover_preview_captures(
    hlod_json: Path | None, preview_root: Path | None
) -> dict[str, Path]:
    """Locate the 32-view university preview walls for Sheet 2 when present."""
    roots: list[Path] = []
    if preview_root is not None:
        roots.append(preview_root.expanduser())
    if hlod_json is not None:
        roots.append(
            hlod_json.expanduser().resolve().parent.parent / "university-views"
        )
    candidates = (
        ("dexsim-splatting", Path("dexsim-flat") / "wall_flat_32.npy"),
        ("dexsim-hlod", Path("dexsim-hlod") / "wall_hlod_32.npy"),
    )
    for root in roots:
        found = {
            engine: root / relative
            for engine, relative in candidates
            if (root / relative).is_file()
        }
        if found:
            return found
    return {}


def build_report(
    dexshop_json: Path | None,
    hlod_json: Path | None,
    output: Path,
    *,
    title: str = "DexSim 3DGS benchmark",
    preview_root: Path | None = None,
    relighting_json: Path | None = None,
    additional_splatting: Mapping[str, Path] | None = None,
) -> dict[str, Any]:
    """Build one portable report without pooling different asset cohorts."""
    if (
        dexshop_json is None
        and hlod_json is None
        and relighting_json is None
        and not additional_splatting
    ):
        raise ValueError("provide at least one splatting or relighting report")
    dexshop_payload = _load_payload(dexshop_json) if dexshop_json else None
    hlod_payload = _load_payload(hlod_json) if hlod_json else None
    relighting_payload = _load_payload(relighting_json) if relighting_json else None
    for label, payload in (("dexshop", dexshop_payload), ("hlod", hlod_payload)):
        if (
            payload is not None
            and (payload.get("configuration") or {}).get("comparison", "splatting")
            != "splatting"
        ):
            raise ValueError(
                f"--{label}-json requires a splatting report; use --relighting-json for relighting"
            )
    if (
        relighting_payload is not None
        and (relighting_payload.get("configuration") or {}).get("comparison")
        != "relighting"
    ):
        raise ValueError(
            "--relighting-json must contain a relighting comparison, not historical emissive captures"
        )
    relighting_sheet = (
        _as_sheet_payload(relighting_payload)
        if relighting_payload is not None
        else None
    )
    preview_captures = _discover_preview_captures(hlod_json, preview_root)
    sources: dict[str, tuple[Path, dict[str, Any]]] = {}
    for key, path, payload in (
        ("dexshop3", dexshop_json, dexshop_payload),
        ("hlod", hlod_json, hlod_payload),
    ):
        if path is not None and payload is not None:
            sources[key] = (path, payload)
    extra = dict(additional_splatting or {})
    for key, path in extra.items():
        if key in sources:
            raise ValueError(f"duplicate splatting report: {key}")
        sources[key] = (path, _load_payload(path))
    labels = {
        "dexshop3": "DexShop3 · splatting",
        "hlod": "University of Opole · splatting and HLOD",
    }
    sections = []
    for key, (path, payload) in sources.items():
        if (payload.get("configuration") or {}).get(
            "comparison", "splatting"
        ) != "splatting":
            raise ValueError(f"{key} requires splatting results")
        sheet_payload = _as_sheet_payload(payload)
        if key in ("dexshop3", "hlod"):
            sheet_payload["configuration"] = {
                **(sheet_payload.get("configuration") or {}),
                "quality_camera_index": 10 if key == "dexshop3" else 13,
            }
        sections.append(
            {
                "key": key,
                "title": labels.get(key, key.replace("-", " ")),
                "payload": sheet_payload,
                "source_label": str(path),
                "artifact_root": path.parent,
                "include_lod": True,
                "preview_captures": preview_captures if key == "hlod" else None,
            }
        )
    document = generate_suite_document(
        sections,
        title=title,
        relighting_payload=relighting_sheet,
        relighting_label=str(relighting_json) if relighting_json else "",
        relighting_root=relighting_json.parent if relighting_json else None,
    )
    sheets = list(sources)
    if relighting_payload is not None:
        relighting_config = relighting_payload.get("configuration") or {}
        sheets.append("render-quality")
        if not relighting_config.get("capture_only"):
            if relighting_config.get("single_camera_efficiency_sheet") is not False:
                sheets.append("render-efficiency")
            sheets.append("batch-efficiency")
    else:
        sheets.append("relighting-pending")
    _write_atomic(output.expanduser().resolve(), document)
    summary = {
        "sheets": sheets,
        "html": str(output.expanduser().resolve()),
        "preview_walls": {
            engine: str(path) for engine, path in preview_captures.items()
        },
        "dexshop": (
            _describe("dexshop3", dexshop_payload)
            if dexshop_payload is not None
            else None
        ),
        "hlod": _describe("hlod", hlod_payload) if hlod_payload is not None else None,
        "additional_splatting": {
            key: _describe(key, payload)
            for key, (_, payload) in sources.items()
            if key not in ("dexshop3", "hlod")
        },
        "relighting": (
            _describe("relighting", relighting_payload)
            if relighting_payload is not None
            else None
        ),
    }
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--relighting-json",
        type=Path,
        help="Saved relighting matrix (five cases, separate visual/batch workloads)",
    )
    parser.add_argument("--dexshop-json", type=Path, help="DexShop3 comparison JSON")
    parser.add_argument(
        "--splatting-json",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="Additional asset/variant report; repeat to retain separate cohorts",
    )
    parser.add_argument(
        "--hlod-json", type=Path, help="University HLOD comparison JSON"
    )
    parser.add_argument("--output", type=Path, required=True, help="Output HTML")
    parser.add_argument(
        "--preview-root",
        type=Path,
        help=(
            "Directory with dexsim-flat/wall_flat_32.npy and "
            "dexsim-hlod/wall_hlod_32.npy for the Sheet 2 32-view walls."
        ),
    )
    parser.add_argument(
        "--title",
        default="DexSim 3DGS benchmark",
        help="Top-level document title",
    )
    return parser


def _additional_reports(values: list[str]) -> dict[str, Path]:
    result = {}
    for value in values:
        name, separator, raw = value.partition("=")
        if not separator or not name or not raw or name in result:
            raise ValueError("--splatting-json requires unique NAME=PATH values")
        result[name] = Path(raw).expanduser().resolve()
    return result


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        summary = build_report(
            args.dexshop_json,
            args.hlod_json,
            args.output,
            title=args.title,
            preview_root=args.preview_root,
            relighting_json=args.relighting_json,
            additional_splatting=_additional_reports(args.splatting_json),
        )
    except (FileNotFoundError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    for label in ("dexshop", "hlod", "relighting"):
        sheet = summary.get(label)
        if sheet is None:
            print(f"{label}: not included")
            continue
        print(
            f"{sheet['sheet']}: {sheet['ok']} ok / {sheet['failed']} failed / "
            f"{sheet['rows']} rows | asset {sheet['asset']} | "
            f"reference {sheet['reference_engine']}"
        )
    previews = summary.get("preview_walls") or {}
    if previews:
        print(
            "preview walls: "
            + ", ".join(
                f"{engine}={Path(path).name}" for engine, path in previews.items()
            )
        )
    print(f"wrote {summary['html']} (sheets: {', '.join(summary['sheets'])})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
