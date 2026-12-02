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

"""Record cached Franka cube grasps from the repeated pick-and-place deployment.

Run from the repository root after preparing the deployment's labels:

    task=embodichain/extensions/tasks/configs/tasks/manipulation/repeated_pick_place/task.franka.yaml
    python -m embodichain label-grasps --gym-config "$task" --output-dir outputs/grasp-labeling/franka_cube
    python examples/toolkits/grasp_labeling/record_video.py

Play each printed MP4 with ffplay. To visualize another deployment, pass the
same arguments as ``python -m embodichain visualize-grasps``.
"""

from __future__ import annotations

import sys

from embodichain.cli.affordance import main

if __name__ == "__main__":
    args = sys.argv[1:] or [
        "--gym-config",
        "embodichain/extensions/tasks/configs/tasks/manipulation/repeated_pick_place/task.franka.yaml",
        "--grasp-labels",
        "outputs/grasp-labeling/franka_cube",
    ]
    main(["visualize-grasps", *args])
