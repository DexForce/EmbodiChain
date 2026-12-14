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

import os
import sys
from pathlib import Path as _Path

embodichain_dir = os.path.dirname(__file__)


def _extension_path() -> str | None:
    """Accept a separate extension root without merging other SDK checkouts."""
    sdk = _Path(embodichain_dir).resolve()
    if (sdk / "extensions" / "__init__.py").is_file():
        return None  # Both wheels share the same site-packages directory.
    local = sdk.parent / "extensions" / "src"
    for entry in sys.path:
        if not isinstance(entry, str) or not entry:
            continue
        parent = _Path(entry) / "embodichain"
        if not (parent / "extensions" / "__init__.py").is_file():
            continue
        if (parent / "__init__.py").is_file():
            continue  # Never add another full SDK to this package.
        if local.is_dir() and parent.parent.resolve() != local:
            # Allow an installed extension wheel but never a foreign source project.
            if (parent.parent.parent / "pyproject.toml").is_file():
                continue
        return str(parent)
    return None


if _extensions := _extension_path():
    __path__.append(_extensions)

# Keep public planner imports available from the package root on demand.
__path__.append(os.path.join(embodichain_dir, "planning", "_compat"))


# Read version from VERSION file
def _get_version() -> str:
    version_file = os.path.join(embodichain_dir, "VERSION")
    try:
        with open(version_file, "r") as f:
            return f.read().strip()
    except FileNotFoundError:
        print("VERSION file not found.", file=sys.stderr)
        return "unknown"


__version__ = _get_version()
