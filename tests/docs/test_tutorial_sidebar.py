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

"""Exercise the book theme's sidebar output on a minimal documentation tree."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest


def test_sidebar_preserves_nested_groups_and_current_lesson(tmp_path: Path) -> None:
    """Keep the section labels, order and active link on a leaf page."""
    pytest.importorskip("sphinx_book_theme")
    from bs4 import BeautifulSoup

    scripts = Path(__file__).resolve().parents[2] / "docs" / "scripts"
    source = tmp_path / "source"
    track = source / "tutorial" / "track"
    track.mkdir(parents=True)
    (source / "conf.py").write_text(
        f"import sys\nsys.path.insert(0, {str(scripts)!r})\n"
        "extensions = ['tutorial_sidebar']\n"
        "html_theme = 'sphinx_book_theme'\n"
        "html_theme_options = {'max_navbar_depth': 4, 'collapse_navbar': False}\n"
    )
    (source / "index.rst").write_text(
        "Docs\n====\n\n.. toctree::\n\n   tutorial/index\n"
    )
    (source / "tutorial/index.rst").write_text(
        "Topics\n======\n\n.. toctree::\n\n   track/index\n"
    )
    (track / "index.rst").write_text(
        "Track\n=====\n\nPath\n----\n\n.. toctree::\n\n   01 Start <start>\n\n"
        "Projects\n--------\n\nModels\n~~~~~~\n\n.. toctree::\n\n   Arm <arm>\n\n"
        "Motion\n~~~~~~\n\n.. toctree::\n\n   Plan <plan>\n"
    )
    for name in ("start", "arm", "plan"):
        (track / f"{name}.rst").write_text(f"{name}\n=====\n")

    output = tmp_path / "html"
    subprocess.run(
        [sys.executable, "-m", "sphinx", "-W", "-b", "html", str(source), str(output)],
        check=True,
    )
    page = BeautifulSoup(
        (output / "tutorial/track/arm.html").read_bytes(), "html.parser"
    )
    nav = page.select_one("nav.bd-docs-nav")
    assert [a.text for a in nav.select('ul[aria-label="Path"] a')] == ["01 Start"]
    topics = nav.select('ul[aria-label="Projects"] a')
    assert [(a.text, a["href"]) for a in topics] == [
        ("Arm", "#"),
        ("Plan", "plan.html"),
    ]
    assert "current" in topics[0]["class"]
