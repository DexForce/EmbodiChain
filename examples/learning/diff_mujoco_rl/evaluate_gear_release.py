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
"""Replay an R14 gear checkpoint, open the fingers and verify free seating."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict

from embodichain.learning.rl.normalization import RunningObservationNormalizer
from .core import runner
from .run_manipulation import _order_contacts
from .tasks.precision_assembly import PrecisionGear
from .tasks.gear_release import release_gear, seat_checks

__all__ = ["main"]


class _EvaluationGear(PrecisionGear):
    def _action_to_ctrl(self, action: torch.Tensor) -> torch.Tensor:
        self.last_target = super()._action_to_ctrl(action)
        return self.last_target


class _FineReleaseGear(PrecisionGear):
    """Separate solver for 0.25 ms replay. No policy or training steps."""

    _ticks_per_ms = 4


@torch.no_grad()
def _refine_release(
    e: _EvaluationGear,
    released: dict[str, torch.Tensor],
    held: torch.Tensor,
    peak: torch.Tensor,
    weight: float,
    out: Path,
) -> dict:
    """Replay the same one-second opening and report paired load errors."""
    fine = _FineReleaseGear(e.num_envs, controller=e.controller)
    try:
        _order_contacts(fine)
        fine.reset(seed=11)
        fine._phys_state = e._phys_state.clone()
        fine.scales = e.scales.clone()
        fine._set_material()
        trace = release_gear(fine, e.last_target)
        if not torch.equal(trace["ctrl"], released["ctrl"]):
            raise RuntimeError("Opening targets changed in the refinement")
        if not all(torch.isfinite(v).all() for v in trace.values()):
            raise FloatingPointError("Non-finite refined release")
        checks = seat_checks(trace, e.limit, weight, ticks_per_ms=fine._ticks_per_ms)
        passed = held & torch.stack(list(checks.values())).all(0)
        baseline = released["load"].amax(0)
        refined = trace["load"].amax(0)
        error = (refined - baseline).abs()
        paired = dict(
            start=e._phys_state,
            ctrl=e.last_target,
            limit=e.limit,
            peak_1ms=baseline,
            peak_025ms=refined,
            impulse_1ms=released["load"].double().sum(0) * e.dt,
            impulse_025ms=trace["load"].double().sum(0) * fine.dt,
            fine_passed=passed,
            **checks,
        )
        np.savez_compressed(
            out / "refinement.npz", **{k: v.cpu().numpy() for k, v in paired.items()}
        )
        return dict(
            dt_ms=1000 * fine.dt,
            safe350=int(passed.sum()),
            p95_350_n=float(torch.quantile(torch.maximum(peak, refined), 0.95)),
            p95_abs_release_difference_n=float(torch.quantile(error, 0.95)),
        )
    finally:
        fine.close()


@torch.no_grad()
def _assess(e: _EvaluationGear, data: dict, out: Path, *, refine: bool = False) -> dict:
    builder = (
        runner.build_actor_critic
        if data["method"] in ("ppo", "shac")
        else runner.build_actor_only
    )
    policy = builder(
        e.obs_dim,
        e.action_dim,
        e.device,
        hidden=(128, 64),
        **(
            {"actor_obs_norm": False, "critic_obs_norm": False}
            if data["method"] == "shac"
            else {}
        ),
    )
    policy.load_state_dict(data["actor"])
    policy.eval()
    norm = None
    if data["norm"] is not None:
        norm = RunningObservationNormalizer(e.obs_dim, e.device)
        norm.load_state_dict(data["norm"])
    obs, _ = e.reset(seed=data["holdout"])
    initial = e._phys_state.clone()
    valid = []
    peaks = []
    if e.release:
        e.max_episode_steps = 251
    for step in range(1, 251):
        x = norm.normalize(obs) if norm is not None else obs
        td = TensorDict({"obs": x}, batch_size=[len(x)], device=e.device)
        action = policy.get_action(td, deterministic=True)["action"]
        # Suppress reset but preserve the original observation clock at 150.
        if not e.release and step >= 150:
            e._step_count.fill_(148)
        obs, *_ = e.step(action.clamp(-1, 1))
        if not e.release and step >= 150:
            e._step_count.fill_(150)
            obs = e._compute_obs(e._phys_state, None, None, None)
        valid.append(e.held > 0)
        peaks.append(e.load)
    released = release_gear(e, e.last_target)
    if not all(torch.isfinite(t).all() for t in released.values()):
        raise FloatingPointError("Non-finite gear release")
    weight = float(-e.mj_model.body_mass[-1] * e.mj_model.opt.gravity[2])
    masks = seat_checks(released, e.limit, weight)
    ok = torch.stack(valid)
    load = torch.stack(peaks)
    safe = load <= e.limit
    timely = ok[142:150].all(0) & safe[:150].all(0)
    held = ok[142:].all(0) & safe.all(0)
    final = held & torch.stack(list(masks.values())).all(0)
    peak = load.amax(0)
    whole = torch.maximum(peak, released["load"].amax(0))
    arrays = dict(
        initial=initial,
        limit=e.limit,
        valid=ok,
        peak=peak,
        peak_with_release=whole,
        timely=timely,
        held=held,
        passed=final,
        **masks,
    )
    out.mkdir(exist_ok=False, parents=True)
    np.savez_compressed(
        out / "seat.npz", **{k: v.cpu().numpy() for k, v in arrays.items()}
    )
    summary = dict(
        method=data["method"],
        steps=data["at_step"],
        seed=data["seed"],
        holdout=data["holdout"],
        n=e.num_envs,
        safe150=int(timely.sum()),
        safe250=int(held.sum()),
        safe350=int(final.sum()),
        p95_250_n=float(np.percentile(peak.cpu().numpy(), 95)),
        p95_350_n=float(np.percentile(whole.cpu().numpy(), 95)),
    )
    if refine:
        summary["refinement"] = _refine_release(e, released, held, peak, weight, out)
    return summary


def main() -> None:
    """Evaluate a frozen R14 gear policy without updating its normalizers."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--refine-release",
        action="store_true",
        help="Additionally replay the same opening at 0.25 ms without replacing the 1 ms result",
    )
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    data = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if (
        data["task"] != "forge_gear"
        or data["variant"] != "r14"
        or not data["ordered_contacts"]
        or data["method"] not in ("apg", "shac", "no_load", "ppo")
    ):
        parser.error("Expected an ordered R14 FORGE gear checkpoint")
    torch.manual_seed(data["seed"])
    env = _EvaluationGear(
        256,
        controller=data["controller"],
        brake=data.get("gear_brake", False),
        impulse=data.get("gear_impulse", False),
        credit=data.get("gear_credit", False),
        release=data.get("gear_release", False),
        transfer=data.get("gear_transfer", False),
        seat=data.get("gear_seat", False),
        soft_feedback=data.get("gear_feedback", False),
    )
    try:
        _order_contacts(env)
        result = _assess(env, data, args.out, refine=args.refine_release)
        (args.out / "seat.json").write_text(
            json.dumps(result, indent=2, allow_nan=False)
        )
        print(result)
    finally:
        env.close()


if __name__ == "__main__":
    main()
