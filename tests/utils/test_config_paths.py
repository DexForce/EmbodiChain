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

"""Tests for stable configuration-path resolution."""

from __future__ import annotations

from importlib.machinery import ModuleSpec
from pathlib import Path

import pytest

from embodichain.utils import resolve_config_path as exported_resolve_config_path
from embodichain.utils import config_paths
from embodichain.utils.config_paths import resolve_config_path

_TASK_CONFIG_PREFIX = "embodichain/extensions/tasks/configs"


def test_resolve_config_path_preserves_existing_path(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text("id: Test-v0\n", encoding="utf-8")

    assert resolve_config_path(config_path) == config_path


def test_resolve_config_path_is_exported_from_utils_package() -> None:
    assert exported_resolve_config_path is resolve_config_path


def test_resolve_config_path_preserves_ordinary_relative_path(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.chdir(tmp_path)

    assert resolve_config_path("local/config.yaml") == Path("local/config.yaml")


def test_resolve_config_path_redirects_packaged_task_config(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.chdir(tmp_path)

    resolved = resolve_config_path(
        f"{_TASK_CONFIG_PREFIX}/tasks/manipulation/tableware/"
        "pour_water/task.cobotmagic.yaml"
    )

    assert resolved.is_file()
    assert resolved.name == "task.cobotmagic.yaml"
    assert resolved.parent.name == "pour_water"


def test_resolve_config_path_finds_separately_installed_extensions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    extensions = tmp_path / "extensions/src"
    reference = Path(_TASK_CONFIG_PREFIX) / "tasks/task.yaml"
    expected = extensions / reference
    expected.parent.mkdir(parents=True)
    expected.touch()
    module_name = "embodichain.extensions"
    spec = ModuleSpec(
        module_name,
        loader=None,
        origin=str(extensions / "embodichain/extensions/__init__.py"),
        is_package=True,
    )
    monkeypatch.setattr(
        config_paths, "find_spec", lambda name: spec if name == module_name else None
    )

    assert resolve_config_path(reference, base_dir=tmp_path) == expected


def test_resolve_config_path_rejects_packaged_path_escape(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ValueError, match="stay within the package"):
        resolve_config_path(f"{_TASK_CONFIG_PREFIX}/../VERSION")


def test_owner_relative_config_ignores_same_named_cwd_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An explicit owner directory controls ordinary relative references."""
    owner = tmp_path / "owner"
    owner.mkdir()
    (owner / "config.yaml").write_text("owner: true\n")
    (tmp_path / "config.yaml").write_text("shadow: true\n")
    monkeypatch.chdir(tmp_path)

    assert resolve_config_path("config.yaml", base_dir=owner) == owner / "config.yaml"
    assert resolve_config_path("config.yaml") == Path("config.yaml")
    assert resolve_config_path(owner / "config.yaml", base_dir=tmp_path) == (
        owner / "config.yaml"
    )


def test_owned_official_config_ignores_same_named_cwd_shadow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Component references bind packaged configs to their imported SDK."""
    reference = Path(f"{_TASK_CONFIG_PREFIX}/components/embodiments/franka_panda.yaml")
    shadow = tmp_path / reference
    shadow.parent.mkdir(parents=True)
    shadow.write_text("shadow: true\n")
    monkeypatch.chdir(tmp_path)
    expected = (
        Path(__file__).resolve().parents[2]
        / "extensions/src/embodichain/extensions/tasks/configs/components/embodiments/franka_panda.yaml"
    )

    assert resolve_config_path(reference, base_dir=tmp_path / "deployment") == expected
    assert resolve_config_path(reference) == reference


def test_owned_official_config_rejects_escape_even_when_cwd_target_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An existing CWD file cannot bypass the packaged selector boundary."""
    shadow_root = tmp_path / Path(_TASK_CONFIG_PREFIX).parent
    (shadow_root / "configs").mkdir(parents=True)
    (shadow_root / "VERSION").write_text("shadow\n")
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ValueError, match="stay within the package"):
        resolve_config_path(
            f"{_TASK_CONFIG_PREFIX}/../VERSION", base_dir=tmp_path / "deployment"
        )
