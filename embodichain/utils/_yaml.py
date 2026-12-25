# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""YAML 1.2 boolean-safe loader helpers for declarative configurations."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
import re
from typing import Any

import yaml

__all__: list[str] = []

_YAML12_BOOL_PATTERN = re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$")
_CONFIG_TEXT_OVERRIDES: ContextVar[dict[Path, str] | None] = ContextVar(
    "embodichain_config_text_overrides", default=None
)


class Yaml12SafeLoader(yaml.SafeLoader):
    """Safe YAML loader using YAML 1.2 core booleans.

    YAML 1.1 treats unquoted ``on``, ``off``, ``yes``, and ``no`` as booleans,
    breaking declarative keys such as ``place.on`` and enum values such as
    ``dynamic_collision_mode: off``. Restricting implicit boolean resolution to
    ``true``/``false`` preserves those identifiers as exact strings.
    """


Yaml12SafeLoader.yaml_implicit_resolvers = {
    key: [(tag, regexp) for tag, regexp in resolvers if tag != "tag:yaml.org,2002:bool"]
    for key, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
for _first_char in "tTfF":
    Yaml12SafeLoader.yaml_implicit_resolvers.setdefault(_first_char, []).append(
        ("tag:yaml.org,2002:bool", _YAML12_BOOL_PATTERN)
    )


def safe_load_yaml(stream: Any) -> Any:
    """Parse one YAML document using :class:`Yaml12SafeLoader`."""
    return yaml.load(stream, Loader=Yaml12SafeLoader)


def get_config_text_override(path: str | Path) -> str | None:
    """Return an active in-memory config text override for ``path``, if any."""
    overrides = _CONFIG_TEXT_OVERRIDES.get()
    if not overrides:
        return None
    return overrides.get(Path(path).resolve())


@contextmanager
def override_config_files(overrides: Mapping[Path, str]) -> Iterator[None]:
    """Temporarily serve virtual config file text without mutating disk files."""
    current = _CONFIG_TEXT_OVERRIDES.get()
    merged = dict(current) if current else {}
    for file_path, text in overrides.items():
        merged[Path(file_path).resolve()] = text
    token = _CONFIG_TEXT_OVERRIDES.set(merged)
    try:
        yield
    finally:
        _CONFIG_TEXT_OVERRIDES.reset(token)
