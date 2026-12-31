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

"""Protect container qualification from source-checkout imports and resources."""

from __future__ import annotations

from importlib.metadata import Distribution
import importlib.util
from pathlib import Path
import shutil
import sys
from types import ModuleType
import venv

import pytest


def _load_verifier() -> ModuleType:
    verifier = Path(__file__).resolve().parents[2] / "docker/verify.py"
    spec = importlib.util.spec_from_file_location("container_verify", verifier)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_container_licenses_distinguish_runtime_and_framework(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _load_verifier()

    def install(
        name: str, version: str, license_field: str, files: tuple[str, ...]
    ) -> Path:
        info = tmp_path / f"{name}.dist-info"
        notices = info / "licenses"
        notices.mkdir(parents=True, exist_ok=True)
        (info / "METADATA").write_text(
            f"Name: {name}\nVersion: {version}\n{license_field}\n"
            + "".join(f"License-File: {file}\n" for file in files)
        )
        for file in files:
            (notices / file).write_text("Fixture notice")
        return notices

    monkeypatch.setattr(
        module,
        "distribution",
        lambda name: Distribution.at(tmp_path / f"{name}.dist-info"),
    )
    for name in ("embodichain", "embodichain-extensions"):
        install(name, "1", "License-Expression: Apache-2.0", ("LICENSE", "NOTICE"))
    install("dexsim-engine", "0.7.0", "License: Proprietary", ())
    assert module._licenses()["dexsim-engine"]["license"] == "Proprietary"

    install("dexsim-engine", "1", "License: Proprietary", ())
    with pytest.raises(ValueError, match="DexSim runtime notices"):
        module._licenses()
    runtime = install(
        "dexsim-engine",
        "1",
        "License-Expression: LicenseRef-Proprietary",
        ("LICENSE.txt", "THIRD_PARTY_NOTICES.txt"),
    )
    assert module._licenses()["dexsim-engine"]["license"] == "LicenseRef-Proprietary"
    (runtime / "THIRD_PARTY_NOTICES.txt").unlink()
    with pytest.raises(ValueError, match="THIRD_PARTY_NOTICES"):
        module._licenses()


@pytest.mark.parametrize("installation", ["wheel", "missing-resource", "editable"])
def test_qualification_requires_installed_code_and_resources(
    installation: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    module = _load_verifier()

    # A small installed distribution isolates the packaging contract from the
    # heavyweight SDK. Expose pytest's dependencies explicitly: a nested venv
    # does not inherit the invoking venv's site packages through this flag.
    environment = tmp_path / "runtime"
    venv.EnvBuilder(with_pip=False, system_site_packages=True).create(environment)
    site = (
        environment
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
    )
    dependency_roots = {
        str(Path(importlib.util.find_spec(name).origin).parent.parent)
        for name in ("pytest", "pluggy", "packaging", "iniconfig", "pygments")
    }
    (site / "pytest-runtime.pth").write_text("\n".join(sorted(dependency_roots)) + "\n")
    # Qualification tests its explicit payload and collector, not host plugins.
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    metadata = site / "embodichain-0.0.0.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Name: embodichain\nVersion: 0.0.0\n")
    repo = tmp_path / "checkout"
    package_names = (
        "embodichain",
        "embodichain.extensions.tasks",
        "embodichain.extensions.robots",
    )
    for name in package_names:
        for base in (site, repo):
            package = base.joinpath(*name.split("."))
            package.mkdir(parents=True)
            source = (
                "raise RuntimeError('source checkout imported')\n"
                if base == repo and installation == "wheel"
                else ""
            )
            (package / "__init__.py").write_text(source)
    (repo / "embodichain/payload.txt").write_text("shipped")
    if installation == "wheel":
        (site / "embodichain/payload.txt").write_text("shipped")
    if installation == "editable":
        shutil.rmtree(site / "embodichain")
        (site / "editable.pth").write_text(str(repo) + "\n")

    (repo / "scripts").mkdir()
    (repo / "scripts/support.py").write_text("EXPECTED = 'shipped'\n")
    (repo / "tests").mkdir()
    (repo / "pyproject.toml").write_text("[tool.pytest.ini_options]\n")
    (repo / "tests/test_payload.py").write_text(
        "from importlib.resources import files\n"
        "import subprocess, sys\n"
        "from scripts.support import EXPECTED\n\n"
        "def test_packaged_payload():\n"
        "    assert files('embodichain').joinpath('payload.txt').read_text() == EXPECTED\n"
        "    child = subprocess.check_output([sys.executable, '-c', "
        '"from importlib.resources import files; '
        "print(files('embodichain').joinpath('payload.txt').read_text())\"], text=True)\n"
        "    assert child.strip() == EXPECTED\n"
    )
    monkeypatch.setenv("PYTHONPATH", str(repo))
    monkeypatch.setattr(module.sys, "executable", str(environment / "bin/python"))

    if installation == "wheel":
        result = module._pytest_checks(repo, ["tests/test_payload.py"])
        assert result == {
            "cases": 1,
            "imports": {
                name: str(site.joinpath(*name.split("."))) for name in package_names
            },
        }
    else:
        with pytest.raises(RuntimeError, match="Qualification pytest failed"):
            module._pytest_checks(repo, ["tests/test_payload.py"])
        output = capfd.readouterr()
        expected = (
            "FileNotFoundError"
            if installation == "missing-resource"
            else "Qualification requires installed wheel"
        )
        assert expected in output.out + output.err
