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
"""Download the ANYmal-C policy and write its Policy Spec into OUTPUT."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from embodichain.cli.run_example import _examples_root

output = Path(sys.argv[1])
sys.path.insert(0, str(_examples_root() / "learning/policy_evaluation"))
from prepare_resources import prepare_resources

prepare_resources(output / "cache")
os.environ["ANYMAL_C_EXAMPLE_CACHE"] = str(output / "cache")
from export_spec import main

main([str(output / "anymal_c_velocity.policy.yaml")])
