# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""YAML 1.2 boolean-safe loader helpers for declarative configurations."""

from __future__ import annotations

import re
from typing import Any

import yaml

__all__: list[str] = []

_YAML12_BOOL_PATTERN = re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$")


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
