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
"""Compare the reward gradient of an Isaac Lab drawer task with central differences.

For windows of 16 control steps, compare per world the analytic directional
derivative of the summed reward with central finite differences at three step
sizes, and report the gradient norm, whether the window had hand-cabinet
contact, and the run-to-run noise of the summed reward. Without
``--trajectory`` the windows start after 0, 30 and 120 random steps; with it
they start from states a saved policy visited (steps 60, 180, 300 and 420).

Example::

    python -m examples.learning.diff_mujoco_rl.lab_gradient_check --out gradient_check.json
"""

from __future__ import annotations

import argparse
import importlib
import json

import numpy as np
import torch

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--task", default="openarm", help="Module suffix under tasks/lab_*."
)
parser.add_argument("--precision", default="fp32_refined")
parser.add_argument(
    "--out", type=str, required=True, help="JSON file for the raw records."
)
parser.add_argument(
    "--trajectory",
    type=str,
    default=None,
    help="trajectory.npz written by evaluate_lab.py; windows then start from states that policy visited.",
)
args = parser.parse_args()
task, mode, out = args.task, args.precision, args.out
N, H = 64, 16
mod = importlib.import_module("examples.learning.diff_mujoco_rl.tasks.lab_" + task)
env = mod.make_env(N, mode, 0)
dev = env.device
con_log, adv = [], env._advance


def tap(x, a):
    y, c = adv(x, a)
    con_log.append(c.detach()[:, :, 16].abs().sum(-1))
    return y, c


env._advance = tap


def snap():
    t, m = env.capture_checkpoint_state()
    return tuple(x.detach().clone() for x in t), m["step_count"].clone()


def restore(s):
    env.restore_checkpoint_state(
        tuple(x.clone() for x in s[0]), {"step_count": s[1].clone()}
    )


def rollout(A):
    con_log.clear()
    rs, opening = [], None
    for t in range(H):
        _, r, _, _, info = env.step(A[t])
        rs.append(r)
        opening = info["metrics"]["opening"]
    return torch.stack(rs).sum(0), opening


per_env = lambda X: X.permute(1, 0, 2).reshape(N, -1)
res = []
traj = np.load(args.trajectory) if args.trajectory else None
for warm in ((60, 180, 300, 420) if traj is not None else (0, 30, 120)):
    env.reset(seed=1)
    g = torch.Generator(device="cpu").manual_seed(warm + 5)
    if traj is not None:
        f32 = lambda a: torch.tensor(
            np.ascontiguousarray(a), dtype=torch.float32, device=dev
        )
        env._phys_state = f32(traj["state"][warm, :N])
        env._prev_action = f32(traj["action"][warm - 1, :N])
        env._issued = env._prev_action.clone()
        env._step_count = torch.full_like(env._step_count, warm)
        env._last_con_out = torch.zeros_like(env._last_con_out)
        s0 = snap()
        A = f32(traj["action"][warm : warm + H, :N]).requires_grad_(True)
    else:
        with torch.no_grad():
            for _ in range(warm):
                env.step((0.3 * torch.randn(N, env.action_dim, generator=g)).to(dev))
        s0 = snap()
        A = (
            (0.3 * torch.randn(H, N, env.action_dim, generator=g))
            .to(dev)
            .requires_grad_(True)
        )
    restore(s0)
    J, opening = rollout(A)
    J.sum().backward()
    G = A.grad.detach().clone()
    contact = (torch.stack(con_log).sum(0) > 0).cpu().numpy()
    with torch.no_grad():
        restore(s0)
        J1, _ = rollout(A.detach())
        restore(s0)
        J2, _ = rollout(A.detach())
    rec = {
        "warm": warm,
        "gnorm": per_env(G).norm(dim=1).cpu().tolist(),
        "contact": contact.tolist(),
        "noise": (J1 - J2).abs().cpu().tolist(),
        "J": J.detach().cpu().tolist(),
        "opening": opening.cpu().tolist(),
        "finite": bool(torch.isfinite(G).all()),
        "gnorm_by_step": G.norm(dim=2).cpu().tolist(),
        "probes": [],
    }
    for k in range(3):
        D = torch.randn(H, N, env.action_dim, generator=g).to(dev)
        D = D / per_env(D).norm(dim=1)[None, :, None]
        an = (G * D).sum((0, 2))
        for eps in (1e-4, 1e-3, 1e-2):
            with torch.no_grad():
                restore(s0)
                Jp, _ = rollout(A.detach() + eps * D)
                restore(s0)
                Jm, _ = rollout(A.detach() - eps * D)
            rec["probes"].append(
                {
                    "k": k,
                    "eps": eps,
                    "an": an.cpu().tolist(),
                    "fd": ((Jp - Jm) / (2 * eps)).cpu().tolist(),
                }
            )
    # the gradient direction itself: does a small step along the analytic gradient raise the reward?
    Gd = G / per_env(G).norm(dim=1).clamp_min(1e-12)[None, :, None]
    for eps in (1e-4, 1e-3, 1e-2):
        with torch.no_grad():
            restore(s0)
            Jp, _ = rollout(A.detach() + eps * Gd)
            restore(s0)
            Jm, _ = rollout(A.detach() - eps * Gd)
        rec["probes"].append(
            {
                "k": "grad",
                "eps": eps,
                "an": per_env(G).norm(dim=1).cpu().tolist(),
                "fd": ((Jp - Jm) / (2 * eps)).cpu().tolist(),
            }
        )
    res.append(rec)
    print("warm", warm, "done", flush=True)
json.dump(res, open(out, "w"))

# Per window: gradient norms with and without contact, then analytic vs measured slope.
for rec in res:
    gn, con, noise = (
        np.array(rec["gnorm"]),
        np.array(rec["contact"]),
        np.array(rec["noise"]),
    )
    print(
        f"== window starting at step {rec['warm']}: worlds with contact in the window {con.sum()}/{len(con)}, finite {rec['finite']}, reward-sum noise median {np.median(noise):.2e} max {noise.max():.2e}, opening max {max(rec['opening']):.3f}"
    )
    for name, m in (("no contact", ~con), ("contact", con)):
        if m.any():
            print(
                f"   grad norm [{name:10s}] n={m.sum():2d} median {np.median(gn[m]):.3g} p90 {np.percentile(gn[m],90):.3g} max {gn[m].max():.3g}"
            )
    top = np.argsort(-gn)[:3]
    print(
        f"   share of the summed gradient norm held by the top 3 worlds: {gn[top].sum()/gn.sum():.2f}"
    )
    for p in rec["probes"]:
        an, fd = np.array(p["an"]), np.array(p["fd"])
        ok = np.abs(fd) > 10 * noise / (2 * p["eps"])

        def line(m):
            if m.sum() < 2:
                return f"n={m.sum()}"
            rel = np.abs(an[m] - fd[m]) / np.maximum(np.abs(fd[m]), 1e-12)
            return f"n={m.sum():2d} sign agree {np.mean(np.sign(an[m])==np.sign(fd[m])):.2f} rel.err median {np.median(rel):.2g} p90 {np.percentile(rel,90):.2g} corr {np.corrcoef(an[m],fd[m])[0,1]:.3f}"

        print(
            f"   probe {str(p['k']):4s} eps {p['eps']:g}: usable {ok.sum():2d}/{len(ok)} | no contact: {line(ok & ~con)} | contact: {line(ok & con)}"
        )
    p = [q for q in rec["probes"] if q["k"] == "grad" and q["eps"] == 1e-3][0]
    an, fd = np.array(p["an"]), np.array(p["fd"])
    worst = np.argsort(-gn)[:8]
    print(
        "   largest-gradient worlds (contact, analytic slope along its own gradient, measured slope): "
        + "; ".join(f"{bool(con[i])} {an[i]:.3g} {fd[i]:.3g}" for i in worst)
    )
