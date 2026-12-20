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

"""Shared session-scoped wheel builder for non-editable packaging tests."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import pytest
from filelock import FileLock

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]

STALE_WHEEL_MODULES = (
    "embodichain/data/assets/planner_assets.py",
    "embodichain/neural_planning.py",
    "embodichain/_json_contract.py",
    "embodichain/_material_catalog.py",
)

_ROOT_BUILD_FILES = (
    "setup.py",
    "pyproject.toml",
    "VERSION",
    "README.md",
    "LICENSE",
    "MANIFEST.in",
)


def _session_run_root(
    tmp_path_factory: pytest.TempPathFactory, pytestconfig: pytest.Config
) -> Path:
    run_root = tmp_path_factory.getbasetemp()
    if hasattr(pytestconfig, "workerinput"):
        run_root = run_root.parent
    return run_root


def build_shared_wheel(
    tmp_path_factory: pytest.TempPathFactory,
    pytestconfig: pytest.Config,
    *,
    extensions: bool = False,
) -> Path:
    """Build each requested distribution once per pytest run across local workers.

    The isolated source copy includes retired ``build/lib`` staging files so
    packaging tests can assert that ``setup.py bdist_wheel`` excludes stale
    modules before the staging copy is removed.
    """
    run_root = _session_run_root(tmp_path_factory, pytestconfig)
    distribution = "embodichain_extensions" if extensions else "embodichain"
    published_dir = run_root / f"shared-{distribution}-wheel"
    with FileLock(published_dir.with_suffix(".lock")):
        if not published_dir.exists():
            workspace = Path(
                tempfile.mkdtemp(prefix="embodichain-wheel-build-", dir=run_root)
            )
            source = workspace / "source"
            ignore = shutil.ignore_patterns(
                "__pycache__", "*.pyc", "*.egg-info", ".env", "build", "dist"
            )
            if extensions:
                shutil.copytree(REPOSITORY_ROOT / "extensions", source, ignore=ignore)
            else:
                source.mkdir()
                for name in _ROOT_BUILD_FILES:
                    shutil.copy2(REPOSITORY_ROOT / name, source / name)
                for name in ("embodichain", "examples"):
                    shutil.copytree(
                        REPOSITORY_ROOT / name, source / name, ignore=ignore
                    )

                # Reused SDK staging must not ship retired modules or extensions.
                staging = source / "build" / "lib"
                for name in (
                    "embodichain_tasks",
                    "embodichain/extensions",
                    "embodichain/learning/inference/nmg",
                    "embodichain/planning",
                ):
                    stale = staging / name
                    stale.mkdir(parents=True)
                    (stale / "__init__.py").touch()
                for name in STALE_WHEEL_MODULES:
                    stale = staging / name
                    stale.parent.mkdir(parents=True, exist_ok=True)
                    stale.touch()

            dist_dir = workspace / "dist"
            built = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "setup.py",
                    "bdist_wheel",
                    "--dist-dir",
                    str(dist_dir),
                ],
                cwd=source,
                capture_output=True,
                text=True,
                timeout=180,
            )
            assert built.returncode == 0, built.stdout + built.stderr
            shutil.rmtree(source)
            published_dir.symlink_to(dist_dir, target_is_directory=True)
        (wheel,) = published_dir.resolve().glob(f"{distribution}-*.whl")
        return wheel
