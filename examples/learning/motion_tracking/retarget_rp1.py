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
