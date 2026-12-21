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
"""Collect stable threaded states from an independent open-loop initialization."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import torch

from .run_manipulation import _order_contacts
from .tasks.cad_assembly import CADAssembly

__all__ = ["main"]


@torch.no_grad()
def main() -> None:
    """Apply a single development action tape to fresh scenes before splitting."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tape",
        type=Path,
        required=True,
        help="Development NPZ with a shared avg[time,1,5] action sequence",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(11)
    with np.load(args.tape) as data:
        actions = data["avg"][:380]
    if (
        actions.shape != (380, 1, 5)
        or not np.isfinite(actions).all()
        or np.abs(actions).max() > 1
    ):
        parser.error(
            "Expected 380 finite, bounded control samples with shape (380,1,5)"
        )
    regions = {
        "train": slice(0, 1024),
        "dev": slice(1024, 1088),
        "test": slice(1088, 1344),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    if any((args.out / f"recovery_{name}.pt").exists() for name in regions):
        parser.error("Select a directory without existing recovery banks")
    env = CADAssembly("forge_nut", 1344, variant="r12")
    try:
        _order_contacts(env)
        env.reset(seed=1403201)
        safe = torch.ones_like(env.held, dtype=torch.bool)
        for act in env.command.new_tensor(actions):
            env.step(act.expand(env.num_envs, -1).contiguous())
            safe &= env.load <= env.limit
        if not (safe & (env.held >= 8)).all() or not env._phys_state.isfinite().all():
            raise RuntimeError("A start was unsafe or not seated for eight steps")
        if torch.unique(env._phys_state, dim=0).shape[0] != env.num_envs:
            raise RuntimeError("Duplicate physics states in initialization")
        batch = {
            k: getattr(env, k)
            for k in ("held", "load", "command", "turn", "limit", "peak")
        }
        batch.update(
            state=env._phys_state,
            action=env._prev_action,
            contacts=env._last_con_out,
            safe=safe,
        )
        for key, region in regions.items():
            torch.save(
                {k: v[region].cpu().contiguous() for k, v in batch.items()},
                args.out / f"recovery_{key}.pt",
            )
    finally:
        env.close()


if __name__ == "__main__":
    main()
