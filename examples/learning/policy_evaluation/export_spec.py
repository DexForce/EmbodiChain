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

"""Write the ANYmal-C velocity Policy Spec for a DexSim capability YAML."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
import yaml

from eval_policy import DEFAULT_CACHE

__all__ = ["main"]


def main(argv: list[str] | None = None) -> None:
    """Build the ANYmal-C Profile from the prepared cache and write its Spec.

    Args:
        argv: Command-line arguments. Uses ``sys.argv`` when omitted.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Policy Spec YAML to write")
    parser.add_argument("--device", default="cpu", help="Adapter inference device")
    args = parser.parse_args(argv)

    from anymal_c.profile import build_profile
    from embodichain.learning.rl.policy_evaluation import MotionProfileRequest

    resource_root = (
        Path(os.environ.get("ANYMAL_C_EXAMPLE_CACHE", DEFAULT_CACHE)) / "upstream"
    )
    built = build_profile(
        MotionProfileRequest(
            checkpoint=resource_root / "anybotics_anymal_c/rl_policies/mjw_anymal.pt",
            device=torch.device(args.device),
            resource_root=resource_root,
        )
    )
    args.output.write_text(
        yaml.safe_dump(built.policy_spec, sort_keys=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
