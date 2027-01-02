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

"""CLI entrypoint for ``embodichain run-example learning/diff_mujoco_rl``."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path

from ._registry import register_all_envs

_CONFIG_ROOT = Path(__file__).resolve().parent / "configs"


def _list_configs() -> list[Path]:
    return sorted(_CONFIG_ROOT.rglob("*.yaml"))


def main(argv: Sequence[str] | None = None) -> None:
    """List configurations or launch training from a YAML file."""
    parser = argparse.ArgumentParser(
        prog="embodichain run-example learning/diff_mujoco_rl",
        description="Paired manipulation configurations for the CUDA adjoint simulator.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser(
        "train-config",
        help="Train a paired SHAC or PPO configuration.",
    )
    p_train.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to a YAML config under examples/learning/diff_mujoco_rl/configs/.",
    )
    p_train.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Optional checkpoint path to resume training from.",
    )

    sub.add_parser(
        "list-configs",
        help="List all bundled differentiable RL and PPO comparison YAML configs.",
    )
    args = parser.parse_args(argv)
    register_all_envs()

    if args.command == "list-configs":
        for cfg_path in _list_configs():
            print(cfg_path.relative_to(Path(__file__).resolve().parent).as_posix())
        return

    if args.command == "train-config":
        from embodichain.learning.rl.train import train_from_config

        cfg_path = args.config.expanduser()
        if not cfg_path.is_file():
            candidate = Path(__file__).resolve().parent / cfg_path
            if candidate.is_file():
                cfg_path = candidate
        summary = train_from_config(
            str(cfg_path.resolve()),
            resume=str(args.resume.expanduser().resolve()) if args.resume else None,
        )
        print(json.dumps({k: str(v) for k, v in summary.items()}, indent=2))
        return


if __name__ == "__main__":
    main()
