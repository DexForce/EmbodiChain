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
"""Download the RP1 PartyMimic policy and write its step-up clip into OUTPUT."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

from embodichain.cli.run_example import _examples_root

output = Path(sys.argv[1])
sys.path.insert(0, str(_examples_root().parent))
from examples.learning.partymimic import prepare
from examples.learning.partymimic.export_clip import export_step_up_clip

rp1, upstream = output / "rp1", output / "cache/upstream"
rp1.mkdir(parents=True, exist_ok=True)
upstream.parent.mkdir(parents=True, exist_ok=True)
prepare._upstream(upstream)
prepare._robot(upstream)
prepare._download_policy(rp1, upstream)
shutil.copytree(upstream / prepare._ROBOT_DIR, rp1 / "robot", dirs_exist_ok=True)
export_step_up_clip(
    rp1 / "step_up.npz", rp1 / "rp1_sparse5.onnx", rp1 / "robot" / prepare._XML
)
