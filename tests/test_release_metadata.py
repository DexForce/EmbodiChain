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

import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from urllib.parse import urlsplit
from zipfile import ZipFile

import pytest
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name, parse_wheel_filename
from setuptools import Distribution
from setuptools.command.build_py import build_py
from setuptools.config.pyprojecttoml import apply_configuration

import setup as package_setup
from scripts.validate_wheel_metadata import WheelMetadataError, validate_wheel
from setup import get_packages

_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
_TEST_VERSION = "0.2.4"


def _read_project_metadata() -> dict:
    with (_REPOSITORY_ROOT / "pyproject.toml").open("rb") as stream:
        return tomllib.load(stream)


def test_docker_locks_match_core_dexsim_requirement() -> None:
    dependencies = _read_project_metadata()["project"]["dependencies"]
    core = next(
        requirement
        for requirement in map(Requirement, dependencies)
        if canonicalize_name(requirement.name) == "dexsim-engine"
    )

    for profile in ("py311", "py312"):
        requirements = []
        for directory in ("profiles", "locks"):
            path = (
                _REPOSITORY_ROOT
                / "docker"
                / directory
                / f"{profile}.{'in' if directory == 'profiles' else 'txt'}"
            )
            lines = [
                line
                for line in path.read_text().splitlines()
                if line.startswith("dexsim-engine @ ")
            ]
            assert len(lines) == 1
            requirements.append(Requirement(lines[0]))
        assert requirements[0].url == requirements[1].url

        wheel_name = Path(urlsplit(requirements[0].url).path).name
        package_name, version, _, tags = parse_wheel_filename(wheel_name)
        assert canonicalize_name(package_name) == "dexsim-engine"
        assert core.specifier == SpecifierSet(f"=={version}")
        assert any(tag.interpreter == f"cp{profile[2:]}" for tag in tags)


def _write_test_wheel(tmp_path: Path, requirements: list[str]) -> Path:
    metadata_lines = [
        "Metadata-Version: 2.4",
        "Name: embodichain",
        f"Version: {_TEST_VERSION}",
        *(f"Requires-Dist: {requirement}" for requirement in requirements),
        "",
    ]
    wheel_path = tmp_path / f"embodichain-{_TEST_VERSION}-py3-none-any.whl"
    with ZipFile(wheel_path, "w") as wheel:
        wheel.writestr(
            f"embodichain-{_TEST_VERSION}.dist-info/METADATA",
            "\n".join(metadata_lines),
        )
    return wheel_path


def test_official_task_registration_belongs_to_optional_distribution() -> None:
    core = _read_project_metadata()["project"]
    assert "extensions" not in core["optional-dependencies"]
    assert "embodichain.tasks" not in core["entry-points"]
    assert "official_robots" not in core["entry-points"]["embodichain.assets"]
    metadata_path = _REPOSITORY_ROOT / "extensions/pyproject.toml"
    with metadata_path.open("rb") as stream:
        extensions = tomllib.load(stream)["project"]
    assert "Private :: Do Not Upload" in extensions["classifiers"]
    assert extensions["entry-points"]["embodichain.tasks"] == {
        "official_tasks": "embodichain.extensions.tasks"
    }


def test_core_package_discovery_excludes_extensions() -> None:
    packages = get_packages()
    assert {
        "embodichain",
        "embodichain.compute",
        "embodichain.lab.gym.envs.managers.observations",
    } <= set(packages)
    assert not any(
        name == "embodichain.extensions" or name.startswith("embodichain.extensions.")
        for name in packages
    )
    assert all(package.partition(".")[0] == "embodichain" for package in packages)


def test_development_install_uses_official_extension_sources(tmp_path: Path) -> None:
    """Install both editables even when a retired source directory still exists."""
    checkout = tmp_path / "checkout"
    for name in (
        "setup.py",
        "pyproject.toml",
        "MANIFEST.in",
        "VERSION",
        "README.md",
        "LICENSE",
        "NOTICE",
        "embodichain/__init__.py",
        "extensions/pyproject.toml",
        "extensions/requirements.txt",
        "scripts/install_dev.py",
        "extensions/setup.py",
        "extensions/VERSION",
        "extensions/LICENSE",
        "extensions/NOTICE",
        "extensions/README.md",
        "extensions/licenses/YamI2rt-MIT.txt",
    ):
        destination = checkout / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(_REPOSITORY_ROOT / name, destination)
    shutil.copytree(_REPOSITORY_ROOT / "licenses", checkout / "licenses")

    (checkout / "embodichain/extensions/tasks").mkdir(parents=True)
    extension_root = checkout / "extensions/src/embodichain/extensions"
    extension_root.mkdir(parents=True)
    (extension_root / "__init__.py").touch()
    for name in ("tasks", "robots", "models", "solvers", "sensors", "benchmarks"):
        package = extension_root / name
        package.mkdir()
        (package / "__init__.py").touch()

    target = tmp_path / "installed"
    subprocess.run(
        [
            sys.executable,
            str(checkout / "scripts/install_dev.py"),
            "--",
            "--no-build-isolation",
            "--no-index",
            "--no-deps",
            "--target",
            str(target),
        ],
        cwd=tmp_path,
        check=True,
        timeout=60,
    )
    native = checkout / ".venv/lib/native.so"
    native.parent.mkdir(parents=True)
    native.touch()
    subprocess.run([sys.executable, "setup.py", "clean"], cwd=checkout, check=True)
    assert native.is_file()
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            "-c",
            """
from importlib.metadata import distribution, entry_points
from importlib.util import find_spec
import json
from pathlib import Path
from site import addsitedir
import sys

addsitedir(sys.argv[1])
source = Path(sys.argv[2])
# An older bundled checkout must not supply the extension of this SDK.
foreign = source.parents[4] / "foreign"
for package in ("embodichain", "embodichain/extensions", "embodichain/extensions/tasks"):
    (foreign / package).mkdir(parents=True, exist_ok=True)
    (foreign / package / "__init__.py").touch()
sys.path.insert(sys.path.index(str(source.parents[1])), str(foreign))
core = distribution("embodichain")
extensions = distribution("embodichain-extensions")
assert core.version == extensions.version
for dist in (core, extensions):
    assert json.loads(dist.read_text("direct_url.json"))["dir_info"]["editable"]
for name in ("tasks", "robots", "models", "solvers", "sensors", "benchmarks"):
    actual = Path(find_spec(f"embodichain.extensions.{name}").origin).resolve()
    assert actual == source / name / "__init__.py", actual
entry, = entry_points(group="embodichain.tasks", name="official_tasks")
assert entry.dist.name == "embodichain-extensions"
""",
            str(target),
            str(extension_root),
        ],
        cwd=tmp_path,
        check=True,
        timeout=30,
    )


@pytest.mark.parametrize("dry_run", [False, True])
def test_build_staging_prunes_retired_packages(tmp_path: Path, dry_run: bool) -> None:
    stale_dirs = [
        tmp_path / name
        for name in (
            "embodichain_tasks",
            "embodichain/extensions",
            "embodichain/learning/inference/retired_policy",
            "embodichain/lab/_scene_config",
            "embodichain/lab/sim/atomic_actions",
            "embodichain/toolkits/graspkit/scripts",
        )
    ]
    for stale_dir in stale_dirs:
        stale_dir.mkdir(parents=True)
        (stale_dir / "__init__.py").touch()
    inference = tmp_path / "embodichain/learning/inference"
    removed = inference / "obsolete.py"
    removed.touch()
    current = inference / "executor.py"
    current.touch()
    stale_link = tmp_path / "embodichain_models"
    stale_link.symlink_to(stale_dirs[0], target_is_directory=True)

    cable_config = (
        tmp_path
        / "embodichain/extensions/tasks/configs/tasks/manipulation/cable"
        / "route_the_cable/task.yam.yaml"
    )
    cable_config.parent.mkdir(parents=True)
    cable_config.touch()

    distribution = Distribution()
    distribution.dry_run = dry_run
    command = package_setup.BuildPy(distribution)
    command.build_lib = str(tmp_path)
    command.ensure_finalized()
    command.run()

    for directory in stale_dirs:
        assert directory.exists() == dry_run
    assert removed.exists() == dry_run
    assert current.is_file()
    assert stale_link.is_symlink() == dry_run
    assert cable_config.is_file() == dry_run


def test_new_extension_package_and_resources_are_discovered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source"
    shutil.copytree(
        Path(__file__).resolve().parents[1] / "extensions",
        source,
        ignore=shutil.ignore_patterns("build", "dist", "*.egg-info", "__pycache__"),
    )
    package = source / "src/embodichain/extensions/example"
    (package / "feature").mkdir(parents=True)
    for module in (package, package / "feature"):
        (module / "__init__.py").touch()
    resources = {
        "README.md": "Extension usage",
        "LICENSE": "Source license",
        "feature/LICENSE.txt": "Dependency license",
        "feature/THIRD_PARTY_LICENSES": "Third-party attribution",
        "feature/REFERENCE_SOURCES.json": "{}",
        "feature/profile.json": '{"robot": {}}',
        "feature/configs/default.yaml": "enabled: true\n",
        "feature/configs/override.yml": "enabled: false\n",
        "feature/model.urdf": '<robot name="example"/>',
        "feature/preview.png": "Preview image",
    }
    excluded = {
        ".private/secret.json": "Private resource",
        "feature/unrelated.txt": "Unrelated file",
        "feature/output.png": "Generated image",
        "feature/module.pyc": "Cached bytecode",
    }
    for relative, content in {**resources, **excluded}.items():
        path = package / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    monkeypatch.chdir(source)
    distribution = apply_configuration(
        Distribution({"script_name": "setup.py"}), "pyproject.toml"
    )
    assert {
        "embodichain.extensions.example",
        "embodichain.extensions.example.feature",
    } <= set(distribution.packages)
    command = build_py(distribution)
    command.build_lib = str(tmp_path / "lib")
    command.ensure_finalized()
    command.run()
    output = Path(command.build_lib) / package.relative_to(source / "src")
    for relative, content in resources.items():
        assert (output / relative).read_text() == content
    for relative in excluded:
        assert not (output / relative).exists(), relative


def test_project_metadata_has_no_direct_dependencies() -> None:
    project = _read_project_metadata()["project"]
    requirements = list(project["dependencies"])
    for optional_requirements in project["optional-dependencies"].values():
        requirements.extend(optional_requirements)

    direct_dependencies = [
        requirement
        for requirement in requirements
        if Requirement(requirement).url is not None
    ]

    assert direct_dependencies == []


def test_wheel_metadata_accepts_index_dependencies(tmp_path: Path) -> None:
    wheel_path = _write_test_wheel(
        tmp_path,
        ["gymnasium>=0.29.1", 'viser==1.0.21; python_version >= "3.11"'],
    )

    validate_wheel(wheel_path)


def test_wheel_metadata_rejects_direct_dependencies(tmp_path: Path) -> None:
    direct_dependency = (
        "nvidia-curobo[cu12] @ "
        'git+https://github.com/NVlabs/curobo.git@v0.8.0; extra == "curobo-cu12"'
    )
    wheel_path = _write_test_wheel(tmp_path, [direct_dependency])

    with pytest.raises(WheelMetadataError, match="nvidia-curobo"):
        validate_wheel(wheel_path)


@pytest.mark.parametrize("version", ["0.2.4", "0.2.4.post1", "0.2.4.post10"])
def test_setup_preserves_full_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: str
) -> None:
    (tmp_path / "VERSION").write_text(f"{version}\n", encoding="utf-8")
    monkeypatch.setattr(package_setup, "__file__", str(tmp_path / "setup.py"))

    assert package_setup.get_version() == version
