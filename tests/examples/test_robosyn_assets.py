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

"""Asset preparation must also work from the installed examples tree."""

from __future__ import annotations

from pathlib import Path
import runpy
import shutil
import sys

import pytest

pytestmark = pytest.mark.no_sim


def test_wheel_example_finds_pinned_manifest_outside_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    example = Path("examples/gensim/robosyn/prepare_assets.py")
    installed = tmp_path / "prefix/share/embodichain" / example
    installed.parent.mkdir(parents=True)
    shutil.copyfile(Path(__file__).resolve().parents[2] / example, installed)
    monkeypatch.chdir(tmp_path)
    archive = tmp_path / "wrong.zip"
    archive.write_bytes(b"not a pinned archive")
    monkeypatch.setattr(
        sys,
        "argv",
        [str(installed), str(archive), "--task", "10", "--state-root", "state"],
    )
    # The digest check must run against the packaged manifest before extraction.
    with pytest.raises(ValueError, match="Archive SHA-256 differs"):
        runpy.run_path(str(installed), run_name="__main__")
    assert not (tmp_path / "state").exists()
