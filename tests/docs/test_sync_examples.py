# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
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

"""Verify featured gallery generation, validation, and drift detection."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "docs/scripts"))
from sync_examples import (  # noqa: E402
    _DOCS_SITE,
    _GENERATED_HEADER,
    main as sync_examples_main,
    render_galleries,
    sync_galleries,
)


def _build_fixture_repo(
    root: Path,
    *,
    manifest_overrides: dict[str, Any] | None = None,
    include_workflow_details: bool = True,
) -> Path:
    """Create a minimal workspace tree accepted by sync_examples."""
    (root / "examples/demo_wf").mkdir(parents=True)
    (root / "examples/demo_wf/__main__.py").write_text("pass\n", encoding="utf-8")
    (root / "examples/demo_wf/README.md").write_text("# WF\n", encoding="utf-8")
    (root / "examples/demo_hl.py").write_text("pass\n", encoding="utf-8")
    (root / "examples/demo_hl.md").write_text("# HL\n", encoding="utf-8")
    (root / "examples/README.md").write_text(
        "# Gallery\n\n<!-- featured:start -->\n<!-- featured:end -->\n",
        encoding="utf-8",
    )

    static_dir = root / "docs/source/_static/examples/featured"
    static_dir.mkdir(parents=True)
    (static_dir / "wf.jpg").write_bytes(b"jpg")
    (static_dir / "hl.jpg").write_bytes(b"jpg")
    (static_dir / "hl.mp4").write_bytes(b"mp4")

    (root / "docs/source/tutorial/advanced").mkdir(parents=True)
    (root / "docs/source/tutorial/advanced/wf.rst").write_text(
        "WF\n==\n", encoding="utf-8"
    )
    (root / "docs/source/tutorial/hl.md").write_text("# HL\n", encoding="utf-8")

    details_dir = root / "docs/source/examples/details"
    details_dir.mkdir(parents=True)
    if include_workflow_details:
        (details_dir / "wf").with_suffix(".inc").write_text(
            ".. _demo-extra:\n\nExtra\n-----\n", encoding="utf-8"
        )

    manifest: dict[str, Any] = {
        "lead": {
            "id": "wf",
            "link_text": "Open replay",
            "body": "to inspect the recorded run.",
        },
        "more_experiments": [
            {"ref": "demo-extra", "label": "Extra experiment"},
        ],
        "examples": [
            {
                "id": "wf",
                "section": "workflow",
                "title": "Workflow Demo",
                "category": "Workflow",
                "summary": "Workflow summary.",
                "entry": "demo_wf",
                "requirements": "CPU",
                "arguments": ["--output", "outputs/wf"],
                "preview": "docs/source/_static/examples/featured/wf.jpg",
                "embed": {
                    "src": "../_static/streaming/index.html",
                    "title": "Interactive replay",
                    "link_text": "Open in a new tab",
                    "height": 720,
                },
                "readme": "demo_wf/README.md",
                "tutorial": "tutorial/advanced/wf",
                "result": "Check output.",
                "explore": "Change seed.",
            },
            {
                "id": "hl",
                "section": "highlight",
                "title": "Highlight Demo",
                "category": "Highlight",
                "summary": "Highlight summary.",
                "entry": "demo_hl",
                "requirements": "GPU",
                "arguments": [],
                "preview": "docs/source/_static/examples/featured/hl.jpg",
                "video": True,
                "readme": "demo_hl.md",
                "tutorial": "tutorial/hl",
                "result": "Watch video.",
                "explore": "Change steps.",
            },
        ],
    }
    if manifest_overrides:
        manifest.update(manifest_overrides)
    (root / "examples/featured.yaml").write_text(
        yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8"
    )
    return root


def test_render_galleries_uses_docs_html_links_exact_refs_and_output_notes(
    tmp_path: Path,
) -> None:
    root = _build_fixture_repo(tmp_path)
    table, pages = render_galleries(root)

    assert f"[Lesson]({_DOCS_SITE}/tutorial/advanced/wf.html)" in table
    assert f"[Lesson]({_DOCS_SITE}/tutorial/hl.html)" in table
    assert ".rst)" not in table

    index_rst = pages["index"]
    assert "**Workflow Demo** · :doc:`Open replay <wf>`" in index_rst
    assert ":ref:`Extra experiment <demo-extra>`" in index_rst

    wf_rst = pages["wf"]
    assert "**Requires** CPU. Use a fresh output path." in wf_rst
    assert 'src="../_static/streaming/index.html"' in wf_rst
    assert "height:720px" in wf_rst
    assert ".. include:: details/wf.inc" in wf_rst

    hl_rst = pages["hl"]
    assert "**Requires** GPU.\n" in hl_rst
    assert "Use a fresh output path." not in hl_rst
    assert (
        '<source src="../_static/examples/featured/hl.mp4" type="video/mp4">' in hl_rst
    )


@pytest.mark.parametrize(
    ("mutator", "include_details", "match"),
    [
        (lambda m: None, False, "Missing workflow details include"),
        (
            lambda m: m["examples"][0].update({"section": "unknown"}),
            True,
            "Unknown gallery section",
        ),
        (
            lambda m: m["examples"][0].update({"video": True}),
            True,
            "cannot set both video and embed",
        ),
        (
            lambda m: m["examples"][0]["embed"].update(
                {"src": "../_static/../secret.html"}
            ),
            True,
            "Invalid embed configuration",
        ),
        (
            lambda m: m["lead"].update({"id": "missing"}),
            True,
            "Invalid gallery lead configuration",
        ),
        (
            lambda m: m["examples"][0].update({"tutorial": "tutorial/advanced/wf.rst"}),
            True,
            "Invalid path or tutorial docname",
        ),
        (
            lambda m: m["examples"][0].update({"tutorial": "../outside"}),
            True,
            "Invalid path or tutorial docname",
        ),
        (
            lambda m: m["examples"][0].update({"readme": "../../outside.md"}),
            True,
            "Path escapes repository root",
        ),
    ],
)
def test_render_galleries_rejects_invalid_manifest_contracts(
    tmp_path: Path,
    mutator: Any,
    include_details: bool,
    match: str,
) -> None:
    root = _build_fixture_repo(tmp_path, include_workflow_details=include_details)
    manifest_path = root / "examples/featured.yaml"
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    mutator(manifest)
    manifest_path.write_text(
        yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8"
    )

    with pytest.raises(ValueError, match=match):
        render_galleries(root)


def test_sync_galleries_detects_and_prunes_only_stale_generated_pages(
    tmp_path: Path,
) -> None:
    root = _build_fixture_repo(tmp_path)
    assert sync_galleries(root, check=False)
    assert sync_galleries(root, check=True) == []

    stale_generated = root / "docs/source/examples/retired.rst"
    stale_generated.write_text(f"{_GENERATED_HEADER}\n\nRetired\n=======\n", "utf-8")
    manual_page = root / "docs/source/examples/manual_notes.rst"
    manual_page.write_text("Manual notes\n============\n", "utf-8")

    drift = sync_galleries(root, check=True)
    assert any("retired.rst" in item for item in drift)
    assert stale_generated.exists()

    sync_galleries(root, check=False)
    assert not stale_generated.exists()
    assert manual_page.exists()
    assert sync_galleries(root, check=True) == []


def test_sync_examples_main_check_exit_codes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _build_fixture_repo(tmp_path)
    monkeypatch.setattr(
        sys.modules["sync_examples"],
        "sync_galleries",
        lambda *, check=False: sync_galleries(root, check=check),
    )

    assert sync_examples_main(["--check"]) == 1
    assert "Out of date:" in capsys.readouterr().out

    assert sync_examples_main([]) == 0
    assert sync_examples_main(["--check"]) == 0
    assert capsys.readouterr().out == ""


def test_repository_gallery_matches_featured_manifest() -> None:
    assert sync_galleries(_REPO_ROOT, check=True) == []
