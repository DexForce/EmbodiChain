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

"""Report SDK and official extension origins and versions."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from importlib import metadata
from importlib.util import find_spec

import embodichain

__all__: list[str] = []


def main(argv: Sequence[str] | None = None) -> None:
    """Report active import origins without importing plugins or starting simulation."""
    argparse.ArgumentParser(prog="embodichain doctor").parse_args(argv)
    print(f"embodichain {embodichain.__version__} ({embodichain.__file__})")
    spec = find_spec("embodichain.extensions")
    try:
        version = metadata.version("embodichain-extensions")
    except metadata.PackageNotFoundError:
        if spec is None or spec.origin is None:
            print("Official extensions absent (core only).")
            return
        raise SystemExit(
            f"Unregistered extensions at {spec.origin}. Install the extension project."
        )
    if spec is None or spec.origin is None:
        raise SystemExit(
            f"Cannot locate registered extensions {version} for this SDK. Reinstall the pair from one checkout."
        )
    print(f"embodichain-extensions {version} ({spec.origin})")
    if version != embodichain.__version__:
        raise SystemExit(
            "Version mismatch. From the repository root, run "
            "'python -m pip install -e . -e ./extensions'."
        )
