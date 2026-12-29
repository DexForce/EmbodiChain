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

"""Stable path resolution for user and packaged configuration files."""

from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path
import re

__all__ = [
    "list_official_components",
    "resolve_component_path",
    "resolve_config_path",
]

_OFFICIAL_TASK_CONFIGS = Path("embodichain/extensions/tasks/configs")
_NAMED_COMPONENT_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_CONFIG_FILE_SUFFIXES = frozenset({".yaml", ".yml", ".json"})


def _official_task_configs_root() -> Path:
    """Return the root directory of packaged official task configurations."""
    # Use the extension package's origin so editable finders and wheels agree.
    extension = find_spec("embodichain.extensions")
    extension_root = (
        Path(extension.origin).resolve().parent
        if extension is not None and extension.origin is not None
        else Path(__file__).resolve().parents[1] / "extensions"
    )
    return extension_root / "tasks/configs"


def _is_named_component_reference(value: str) -> bool:
    """Return whether ``value`` is a short logical component name rather than a path."""
    if not _NAMED_COMPONENT_PATTERN.fullmatch(value):
        return False
    if ".." in value:
        return False
    return Path(value).suffix.lower() not in _CONFIG_FILE_SUFFIXES


def list_official_components(category: str) -> tuple[str, ...]:
    """List sorted logical names of packaged official components in ``category``.

    Args:
        category: Component subdirectory under ``configs/components/``, such as
            ``"embodiments"``, ``"execution_policies"``, or ``"expansion_policies"``.

    Returns:
        Sorted tuple of component names without their ``.yaml``/``.yml`` suffix.
    """
    if not _NAMED_COMPONENT_PATTERN.fullmatch(category) or ".." in category:
        raise ValueError(f"Invalid component category: {category!r}.")
    directory = _official_task_configs_root() / "components" / category
    if not directory.is_dir():
        return ()
    names = {
        path.stem
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in {".yaml", ".yml"}
    }
    return tuple(sorted(names))


def resolve_component_path(
    path: str | Path,
    *,
    category: str,
    base_dir: str | Path | None = None,
) -> Path:
    """Resolve a component reference by short official name or filesystem path.

    Bare logical component names (such as ``"franka_panda"`` or
    ``"trajectory_open_loop"``) without directory separators or config file
    extensions resolve to ``components/<category>/<name>.yaml`` inside the
    official task-configs package. Relative, absolute, and repository-style
    paths preserve :func:`resolve_config_path` behavior unchanged.

    Args:
        path: Logical component name or configuration file path.
        category: Component subdirectory under ``configs/components/``, e.g.
            ``"embodiments"`` or ``"execution_policies"``.
        base_dir: Owning configuration directory for relative paths.

    Returns:
        Resolved path to the component file.

    Raises:
        FileNotFoundError: If a bare logical name does not match any official
            component in ``category``.
        ValueError: If ``category`` is invalid or a package path escapes its root.
    """
    if isinstance(path, str) and _is_named_component_reference(path):
        if not _NAMED_COMPONENT_PATTERN.fullmatch(category) or ".." in category:
            raise ValueError(f"Invalid component category: {category!r}.")
        directory = _official_task_configs_root() / "components" / category
        for suffix in (".yaml", ".yml"):
            candidate = directory / f"{path}{suffix}"
            if candidate.is_file():
                return candidate
        available = list_official_components(category)
        hint = (
            f" Available {category}: {', '.join(available)}."
            if available
            else f" No official components found under components/{category}."
        )
        raise FileNotFoundError(f"Unknown {category} component {path!r}.{hint}")
    return resolve_config_path(path, base_dir=base_dir)


def resolve_config_path(
    path: str | Path, *, base_dir: str | Path | None = None
) -> Path:
    """Resolve one configuration path without opening the target file.

    Existing, absolute, and ordinary relative paths preserve their normal
    filesystem meaning. Repository-style paths below
    ``embodichain/extensions/tasks/configs`` resolve to the packaged task
    resources when opening them from outside the checkout.

    With an explicit owner directory, ordinary relative references resolve
    from that directory even when a same-named CWD file exists. Official-task
    references bind to this SDK's packaged configs and ignore CWD shadows.

    Args:
        path: User path or repository-style official-task configuration path.
        base_dir: Owning configuration directory for nested references. ``None``
            preserves the existing filesystem and CWD behavior.

    Returns:
        Expanded filesystem path, resolved through the packaged task resource
        only when the input uses the official-task configuration prefix.

    Raises:
        TypeError: If ``path`` is not path-like.
        ValueError: If a packaged config path escapes the config root.
    """
    resolved_path = Path(path).expanduser()
    if resolved_path.is_absolute() or (base_dir is None and resolved_path.exists()):
        return resolved_path

    if not resolved_path.is_relative_to(_OFFICIAL_TASK_CONFIGS):
        return (
            resolved_path
            if base_dir is None
            else Path(base_dir).expanduser() / resolved_path
        )

    relative_path = resolved_path.relative_to(_OFFICIAL_TASK_CONFIGS)
    if ".." in relative_path.parts:
        raise ValueError(f"Config path must stay within the package: {relative_path}")

    return _official_task_configs_root() / relative_path
