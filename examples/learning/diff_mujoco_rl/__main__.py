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
import sys

from ._registry import register_all_envs

_CONFIG_ROOT = Path(__file__).resolve().parent / "configs"


def _list_configs() -> list[Path]:
    return sorted(_CONFIG_ROOT.rglob("*.yaml"))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="embodichain run-example learning/diff_mujoco_rl",
        description=(
            "Differentiable MuJoCo RL benchmark suite (S1-S5, S5b Grad-AdvDR/SysID, "
            "SuperMimic 5-task ARX5 suite) with paired SHAC/AHAC/CG-SHAC vs PPO configs."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser(
        "train-config",
        help="Train any paired differentiable (SHAC/AHAC/CG-SHAC) or PPO YAML config via PR #1378 train_from_config.",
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
    sub.add_parser(
        "bench-s1-s5",
        help="Run the S1-S5 multi-algorithm benchmark CLI (passes remaining flags to run_bench.py).",
    )
    sub.add_parser(
        "bench-s5b",
        help="Run S5b (Grad-AdvDR + Sub-Second CUDA-Graph Online System ID).",
    )
    sub.add_parser(
        "bench-supermimic",
        help="Run the 5-task ARX5 SuperMimic 3-way suite (CG-SHAC vs SuperMimic vs PPO).",
    )
    sub.add_parser(
        "verify",
        help="Run FD gradient & CG-SHAC throughput verification across all 10 tasks.",
    )

    args, extra = parser.parse_known_args(argv)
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

    if args.command == "bench-s1-s5":
        from .run_bench import main as run_bench_main

        sys.argv = ["run_bench.py", *extra]
        run_bench_main()
        return

    if args.command == "bench-s5b":
        from .tasks.s5b_grad_advdr_sysid import main as run_s5b_main

        sys.argv = ["s5b_grad_advdr_sysid.py", *extra]
        run_s5b_main()
        return

    if args.command == "bench-supermimic":
        from .supermimic.run_suite import main as run_suite_main

        sys.argv = ["run_suite.py", *extra]
        run_suite_main()
        return

    if args.command == "verify":
        from .supermimic.verify_all_5_tasks import main as verify_arx5_main
        from .verify_s1_s5_micro import main as verify_s1_s5_main

        verify_s1_s5_main()
        verify_arx5_main()
        return


if __name__ == "__main__":
    main()
