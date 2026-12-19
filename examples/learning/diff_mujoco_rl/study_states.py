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

"""Freeze training resets or replay a final policy on reference test states."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path

import numpy as np
import torch

from embodichain.learning.rl.normalization import RunningObservationNormalizer

from .core.runner import build_actor_critic, build_actor_only
from .run_manipulation import _evaluate, _order_contacts, _put
from .tasks.cad_assembly import CADAssembly
from .tasks.material_lift import MaterialLift

__all__ = ["main"]


def _freeze(folder: Path, count: int, seed: int) -> None:
    folder.mkdir(parents=True, exist_ok=False)
    for task in ("soft_camera", "cable", "cloth_camera"):
        env = MaterialLift(
            task, count, variant="r9", seed=seed, curriculum_steps=4194304
        )
        try:
            _order_contacts(env)
            env.prepare_curriculum(seed)
            original = env._phys_state.clone()
            path = folder / f"{env.kind}_{count}_{seed}.npz"
            np.savez(
                path,
                kind=env.kind,
                count=count,
                seed=seed,
                **{f"pool{i}": v.cpu().numpy() for i, v in enumerate(env.bank)},
            )
            env._load_curriculum(folder, seed)
            torch.testing.assert_close(env._phys_state, original, rtol=0, atol=0)
            _put(path.with_suffix(".json"), env.curriculum_info)
            print(path, env.curriculum_info["sha256"], flush=True)
        finally:
            env.close()


def _reset_difference(target: np.ndarray, native: np.ndarray) -> float:
    """Allow only sub-microradian differences in the arm IK initialization."""
    if (
        target.ndim != 2
        or target.shape != native.shape
        or target.shape[1] < 7
        or target.dtype != native.dtype
        or not np.isfinite(target).all()
        or not np.array_equal(target[:, 7:], native[:, 7:])
    ):
        raise ValueError("Reference and native test scenes differ")
    error = float(np.abs(target[:, :7] - native[:, :7]).max())
    if not error < 1e-6:
        raise ValueError("Reference arm reset differs by at least one microradian")
    return error


def _replay(folder: Path, reference: Path) -> None:
    output = folder / "paired.npz"
    if output.exists() or output.with_suffix(".json").exists():
        raise FileExistsError("Paired evaluation already exists")
    ck = torch.load(folder / "final.pt", weights_only=True, map_location="cpu")
    if (
        ck["variant"] not in ("r9", "r10", "r10_control", "r11", "r12", "r13")
        or ck["at_step"] != ck["steps"]
    ):
        raise ValueError("A final paired study checkpoint is required")
    with (
        np.load(reference, allow_pickle=False) as ref,
        np.load(folder / "test.npz", allow_pickle=False) as test,
    ):
        target, native = ref["initial"], test["initial"]
    error = _reset_difference(target, native)
    task = ck["task"]
    model = (
        CADAssembly
        if task.endswith("nut") or task in ("forge_gear", "nist")
        else MaterialLift
    )
    variant = (
        "r12" if task.endswith("nut") and ck["variant"] == "r13" else ck["variant"]
    )
    env = model(task, len(target), variant=variant)
    try:
        _order_contacts(env)
        generate = env._sample_initial_state

        def paired(
            count: int, generator: torch.Generator | None = None
        ) -> torch.Tensor:
            # Consume the usual random draws. Only replace the full seeded reset.
            state = generate(count, generator)
            if generator is not None:
                _reset_difference(target, state.cpu().numpy())
                state.copy_(torch.from_numpy(target).to(state.device))
            return state

        env._sample_initial_state = paired
        builder = build_actor_critic if ck["method"] == "ppo" else build_actor_only
        policy = builder(env.obs_dim, env.action_dim, env.device, hidden=(128, 64))
        policy.load_state_dict(ck["actor"])
        norm = None
        if ck["norm"] is not None:
            norm = RunningObservationNormalizer(env.obs_dim, env.device)
            norm.load_state_dict(ck["norm"])
        result = _evaluate(env, policy, norm, ck["holdout"], output)
        if result["sha"] != hashlib.sha256(target.tobytes()).hexdigest():
            raise RuntimeError("Evaluation did not use the reference initial states")
        result["strict"] = result.get("opposed_hits", result["hits"])
        result["max_reset_difference_rad"] = error
        _put(output.with_suffix(".json"), result)
        print(task, ck["method"], result["strict"], result["sha"])
    finally:
        env.close()


def main() -> None:
    """Prepare common material resets or compare checkpoints on identical scenes."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("freeze")
    freeze.add_argument("--out", type=Path, required=True)
    freeze.add_argument("--num-envs", type=int, default=512)
    freeze.add_argument("--seed", type=int, default=11)
    replay = commands.add_parser("replay")
    replay.add_argument("--run", type=Path, required=True)
    replay.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    if args.command == "freeze":
        torch.manual_seed(args.seed)
        _freeze(args.out, args.num_envs, args.seed)
    else:
        _replay(args.run, args.reference)


if __name__ == "__main__":
    main()
