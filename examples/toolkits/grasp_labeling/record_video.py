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

"""Record an 8 × 8 grasp video for the Franka repeated pick-and-place deployment.

Run from the repository root. The example reuses keyed labels in the output
directory and prepares any missing labels before recording.

    python examples/toolkits/grasp_labeling/record_video.py

Override ``--gym-config`` or ``--output-dir`` to record a different deployment
or use another label directory. Videos are written to ``<output-dir>/videos/``.
"""

from __future__ import annotations

import sys

from embodichain.lab.scripts.label_grasps import cli

if __name__ == "__main__":
    cli(
        [
            "--record-video",
            "--gym-config",
            "embodichain/extensions/tasks/configs/tasks/manipulation/repeated_pick_place/task.franka.yaml",
            "--output-dir",
            "outputs/grasp-labeling/franka_cube",
            *sys.argv[1:],
        ]
    )
