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

"""Subprocess entry used by DexPilot MCP ``prepare_capability`` for registry policies."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from embodichain.policy_registry import get_policy_spec

from .composition import compose_robot_policy

__all__: list[str] = []


def prepare_registry_capability(
    policy_id: str,
    output_dir: str | Path,
    *,
    device: str = "cpu",
    cache_dir: str | Path | None = None,
    revision: str | None = None,
    offline: bool = False,
) -> Path:
    """Prepare shared policy artifacts and write its DexSim capability YAML."""
    spec = get_policy_spec(policy_id)
    composed = compose_robot_policy(
        spec.robot.robot_id,
        spec,
        variant=spec.robot.default_variant,
        cache_dir=cache_dir,
    )
    session_cap = composed.build_session_capability(
        device=device,
        cache_dir=cache_dir,
        output_dir=output_dir,
        auto_prepare=True,
        offline=offline,
        revision=revision,
    )
    return session_cap.write(output_dir)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m embodichain.lab.policy._prepare_capability",
        description="Prepare a registered EmbodiChain policy for DexPilot MCP.",
    )
    parser.add_argument("policy_id", help="Registered policy ID.")
    parser.add_argument("output_dir", type=Path, help="Capability output directory.")
    parser.add_argument("--device", default="cpu", help="Inference device.")
    parser.add_argument("--cache-dir", type=Path, help="Shared policy cache directory.")
    parser.add_argument("--revision", help="Optional upstream revision.")
    parser.add_argument("--offline", action="store_true", help="Disallow network I/O.")
    args = parser.parse_args(argv)
    cap_path = prepare_registry_capability(
        args.policy_id,
        args.output_dir,
        device=args.device,
        cache_dir=args.cache_dir,
        revision=args.revision,
        offline=args.offline,
    )
    print(cap_path)


if __name__ == "__main__":
    main()
