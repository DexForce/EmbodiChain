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

"""Install the checkout's core and all official extensions in editable mode."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp

from stage_extensions import stage_extensions

__all__: list[str] = []

_ROOT = Path(__file__).resolve().parents[1]


def _main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Pass additional pip install arguments after --.",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--extra",
        action="append",
        default=[],
        metavar="NAME",
        help="Enable an optional core feature, such as gensim. May be repeated.",
    )
    parser.add_argument("pip_args", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)
    args = parser.parse_args()
    pip_args = args.pip_args
    if pip_args[:1] == ["--"]:
        pip_args = pip_args[1:]

    # Keep the staged project available for editable installs and pip metadata.
    # A fresh directory also preserves editable paths in other environments.
    build = _ROOT / "build"
    build.mkdir(exist_ok=True)
    extension_project = Path(mkdtemp(prefix="dev-extensions-", dir=build)) / "project"
    stage_extensions(extension_project, editable=True)
    core = str(_ROOT)
    if args.extra:
        core += f"[{','.join(args.extra)}]"
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-e",
            core,
            "-e",
            str(extension_project),
            *pip_args,
        ],
        cwd=_ROOT,
        check=False,
    ).returncode


if __name__ == "__main__":
    raise SystemExit(_main())
