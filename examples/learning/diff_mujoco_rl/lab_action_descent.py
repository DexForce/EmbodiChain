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
"""Improve an OpenArm drawer action sequence directly with the simulator's gradient.

No policy and no critic: Adam on one zero-initialized action sequence per world,
maximizing the summed task reward. Prints the reward sum, the drawer opening and
the per-world gradient norm every ten iterations.

Example::

    python -m examples.learning.diff_mujoco_rl.lab_action_descent --out action_descent.json
"""

from __future__ import annotations

import argparse
import importlib
import json
import time

import torch

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--out", type=str, required=True, help="JSON file for the per-iteration history."
)
parser.add_argument("--worlds", type=int, default=64)
parser.add_argument(
    "--steps", type=int, default=150, help="Control steps per sequence (150 = 2.5 s)."
)
parser.add_argument("--iterations", type=int, default=120)
parser.add_argument("--lr", type=float, default=0.02)
args = parser.parse_args()
N, T, ITERS = args.worlds, args.steps, args.iterations
env = importlib.import_module(
    "examples.learning.diff_mujoco_rl.tasks.lab_openarm"
).make_env(N, "fp32_refined", 0)
dev = env.device
env.reset(seed=1)
t0, m0 = env.capture_checkpoint_state()
t0, m0 = tuple(x.detach().clone() for x in t0), m0["step_count"].clone()
A = torch.zeros(T, N, env.action_dim, device=dev, requires_grad=True)
opt = torch.optim.Adam([A], lr=args.lr)
hist, start = [], time.time()
for it in range(ITERS):
    env.restore_checkpoint_state(
        tuple(x.clone() for x in t0), {"step_count": m0.clone()}
    )
    tot, peak = 0, torch.zeros(N, device=dev)
    for t in range(T):
        _, r, _, _, info = env.step(A[t])
        tot = tot + r
        peak = torch.maximum(peak, info["metrics"]["opening"].detach())
    opt.zero_grad()
    (-tot.sum()).backward()
    g = A.grad.permute(1, 0, 2).reshape(N, -1).norm(dim=1)
    hist.append(
        dict(
            it=it,
            reward=float(tot.mean()),
            peak_med=float(peak.median()),
            peak_max=float(peak.max()),
            opened=int((peak > 0.3).sum()),
            moved=int((peak > 0.05).sum()),
            gmed=float(g.median()),
            gmax=float(g.max()),
            finite=bool(torch.isfinite(A.grad).all()),
            amax=float(A.detach().abs().max()),
            sat=float((A.detach()[:, :, :7].abs() > 1).float().mean()),
        )
    )
    A.grad.nan_to_num_(0.0, 0.0, 0.0)
    opt.step()
    if it % 10 == 0 or it == ITERS - 1:
        h = hist[-1]
        print(
            f"iter {it:3d} reward over 2.5 s {h['reward']:.2f}  drawer peak median {h['peak_med']:.3f} max {h['peak_max']:.3f}  opened {h['opened']}/{N} moved>5cm {h['moved']}/{N}  grad norm median {h['gmed']:.3g} max {h['gmax']:.3g} finite {h['finite']}  |action| max {h['amax']:.2f}  [{time.time()-start:.0f}s]",
            flush=True,
        )
        json.dump(hist, open(args.out, "w"))
print("OPT DONE", flush=True)
