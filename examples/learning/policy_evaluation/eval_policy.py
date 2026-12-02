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

"""Evaluate the public ANYmal-C checkpoint from the example directory."""

from __future__ import annotations

import os
import sys
from pathlib import Path

__all__ = ["example_arguments", "main"]

DEFAULT_CACHE = Path.home() / ".cache/embodichain/examples/anymal_c_velocity"


def example_arguments(argv: list[str]) -> list[str]:
    """Add the example Profile, checkpoint, and resource paths.

    Args:
        argv: Evaluation options accepted by ``eval-policy``.

    Returns:
        Arguments ready for the EmbodiChain evaluation CLI.
    """
    cache = Path(os.environ.get("ANYMAL_C_EXAMPLE_CACHE", DEFAULT_CACHE))
    resource_root = cache / "upstream"
    checkpoint = resource_root / "anybotics_anymal_c/rl_policies/mjw_anymal.pt"
    return [
        "--profile",
        "newton-anymal-c-velocity",
        "--checkpoint",
        str(checkpoint),
        "--resource-root",
        str(resource_root),
        *argv,
    ]


def main(argv: list[str] | None = None) -> None:
    """Run visual policy evaluation of the installed ANYmal-C Profile.

    Args:
        argv: Evaluation options. Uses command-line arguments when omitted.
    """
    from embodichain.learning.rl.policy_evaluation.cli import cli

    cli(example_arguments(sys.argv[1:] if argv is None else argv))


if __name__ == "__main__":
    main()
