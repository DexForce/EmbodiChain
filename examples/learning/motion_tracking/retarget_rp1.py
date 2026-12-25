# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Convert prepared LAFAN1G1 motions to the RoboParty RP1 tracking profile."""

from __future__ import annotations

import argparse
from pathlib import Path

from embodichain.data.constants import EMBODICHAIN_DEFAULT_DATA_ROOT
from embodichain.extensions.robots.roboparty.rp1.retargeting import retarget_g1_library


def main() -> None:
    """Retarget all prepared clips without modifying the source library."""
    root = Path(EMBODICHAIN_DEFAULT_DATA_ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=root / "LAFAN1G1")
    parser.add_argument("--output", type=Path, default=root / "LAFAN1RP1")
    args = parser.parse_args()
    print(retarget_g1_library(args.source, args.output))


if __name__ == "__main__":
    main()
