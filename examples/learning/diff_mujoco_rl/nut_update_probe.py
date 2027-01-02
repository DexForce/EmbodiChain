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
"""Measure one paired FORGE nut update on a fixed validation checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict
from torch.nn.utils import parameters_to_vector as vec, vector_to_parameters

from .reproduce import _INDEX, _check
from .replay_seed11 import _restore
from .run_manipulation import _order_contacts, _put
from .tasks.p0_nut import P0Nut

__all__ = ["main"]


def _run(label: str, record: dict, folder: Path, destination: Path) -> None:
    """Calibrate on one stream and evaluate distinct directions on an unseen stream."""
    probe = record["probe"]
    path = folder / (label + "_probe.pt")
    _check(path, probe["weight_sha256"])
    origin = dict(
        validation=probe["validation"],
        dev=probe["dev"],
        controller=record["control"],
        method=record["method"],
        policy=probe["weight_sha256"],
        source=record["source"],
    )
    destination.mkdir(exist_ok=False, parents=True)
    controller = record["control"]
    grad_seed = 2700111
    conditions = ["entry", "axial", "twist"]
    task = "forge_nut"

    def sha(array):
        return hashlib.sha256(array.tobytes()).hexdigest()

    def predict(p, n, o):
        y = n.normalize(o) if n is not None else o
        td = TensorDict({"obs": y}, batch_size=[len(y)], device=y.device)
        return p.get_action(td, deterministic=True)["action"].clamp(-1, 1)

    class Block(P0Nut):
        start = None
        no_controller_grad = False

        def _sample_initial_state(self, n, generator=None):
            if self.start is None:
                return super()._sample_initial_state(n, generator)
            self._live_plan = getattr(self, "plan", None)
            self._spawn, self.plan, self.fresh, self.fresh_limit = [
                x.clone() for x in self.start
            ]
            return self._spawn

        def _action_to_ctrl(self, a):
            old = self._phys_state, self.turn
            if self.no_controller_grad:
                self._phys_state, self.turn = old[0].detach(), old[1].detach()
            try:
                u = super()._action_to_ctrl(a)
            finally:
                self._phys_state, self.turn = old
            self.u = u
            return u

    def build(n, cls):
        e = cls(
            task,
            n,
            seed=11,
            refinement=True,
            persistence=True,
            timed=True,
            coordinated=True,
            study_control=controller,
        )
        e.enable_position_carry()
        _order_contacts(e)
        return e

    @torch.no_grad()
    def start(n, seeds, copies):
        ref = build(n, P0Nut)
        batch = []
        for seed in seeds:
            for mode in conditions:
                ref.condition = mode
                ref.reset(seed=seed)
                batch.append(
                    [
                        t.clone()
                        for t in (ref._phys_state, ref.plan, ref.fresh, ref.fresh_limit)
                    ]
                )
        ref.close()
        del ref
        e = build(n * len(batch) * copies, Block)
        e.start = tuple(torch.cat(x * copies, 0) for x in zip(*batch))
        o, _ = e.reset(seed=seeds[0])
        assert torch.equal(e._phys_state, e.start[0])
        return e, o

    def actor(env):
        p, n = _restore(env, torch.load(path, map_location="cpu", weights_only=True))

        def act(o):
            y = n.normalize(o) if n else p.actor_obs_normalizer(o)
            return p.actor(y).clamp(-1, 1)

        return p, n, act

    def gradient():
        e, o = start(16, [grad_seed, grad_seed + 1], 1)
        p, n, act = actor(e)
        net = p.actor
        params = list(net.parameters())
        theta = vec(params).detach().clone()
        with torch.no_grad():
            for i in range(417):
                a = act(o)
                if i % 80 == 0:
                    assert torch.equal(a, predict(p, n, o))
                o, *_ = e.step(a)
            st, md = e.capture_checkpoint_state()
            st = tuple(x.detach().clone() for x in st)
        assert md["step_count"].eq(417).all()
        width = (e.ctrl_range[:, 1] - e.ctrl_range[:, 0]).clamp_min(0.001).clone()
        print("ctrl range", width, flush=True)
        assert (width > 0).all() and width.isfinite().all()

        def replay(which="full"):
            e.no_controller_grad = which == "no_feedback"
            e.direct_only = which == "direct"
            x = e.restore_checkpoint_state(tuple(t.clone() for t in st), md)
            assert torch.equal(x, o), float((x - o).abs().max())
            out = []
            ctrl = []
            aa = []
            for i in range(32):
                a = act(x)
                x, v, _, _, b = e.step(a)
                out.append(v.flatten().double() * (0.99**i))
                ctrl.append(e.u.detach().clone())
                aa.append(a.detach())
            return (
                torch.stack(out).sum(0),
                torch.stack(ctrl),
                torch.stack(aa),
                b["isaac_valid"].detach().clone(),
            )

        with torch.no_grad():
            ref = replay()
        directions = {}
        logs = {}
        for k in ["full", "direct"] + (["no_feedback"] if controller == "c1" else []):
            v = replay(k)
            assert all(torch.equal(a, b.detach()) for a, b in zip(ref, v)), k
            g = vec(torch.autograd.grad(v[0][:48].mean(), params)).detach()
            assert torch.isfinite(g).all()
            directions[k] = g
            print(k, "norm", float(g.norm()), flush=True)
            del v
        if (
            directions["direct"].norm() < 1e-8
            or directions["direct"].norm() < directions["full"].norm() * 1e-8
        ):
            directions["random"] = torch.randn_like(theta)
        if directions["full"].norm() < 1e-10:
            raise RuntimeError("no meaningful full direction")

        @torch.no_grad()
        def measure(g, h):
            vector_to_parameters(theta + h * g / g.norm().clamp_min(1e-12), params)
            rr, uu, aa, ok = replay()
            rel = (uu[:, 48:] - ref[1][:, 48:]) / width
            return dict(
                h=h,
                rms=float(rel.double().square().mean().sqrt()),
                act_rms=float((aa[:, 48:] - ref[2][:, 48:]).square().mean().sqrt()),
                value=float((rr[48:] - ref[0][48:]).mean()),
                hit=int(ok[48:].sum()),
            )

        # Unit-norm clip applied to one common SGD step. Also equalize command RMS.
        for k, g in directions.items():
            raw = 0.002 * min(1.0, float(g.norm()))
            logs[k] = dict(
                norm=float(g.norm()),
                cos=float(torch.cosine_similarity(g, directions["full"], dim=0)),
                raw=measure(g, raw),
            )
        key = "random" if "random" in directions else "direct"
        if logs[key]["raw"]["rms"] == 0.0 and key != "random":
            key = "random"
            g = directions[key] = torch.randn_like(theta)
            logs[key] = dict(
                norm=float(g.norm()),
                cos=float(torch.cosine_similarity(g, directions["full"], dim=0)),
                raw=measure(g, 0.002),
            )
        target = min(logs[x]["raw"]["rms"] for x in ["full", key])
        assert target > 0
        for k, g in directions.items():
            best = logs[k]["raw"]
            lower, upper = 0.0, best["h"]
            attempts = [best]
            if best["rms"] > target * 1.025:
                for j in range(8):
                    h = (upper + lower) * 0.5 if j else upper * target / best["rms"]
                    q = measure(g, h)
                    attempts.append(q)
                    if abs(q["rms"] - target) < abs(best["rms"] - target):
                        best = q
                    if abs(best["rms"] / target - 1) < 0.025:
                        break
                    if q["rms"] > target:
                        upper = h
                    else:
                        lower = h
            logs[k].update(target=target, match=best, trials=attempts)
            print("cal", k, logs[k], flush=True)
        torch.save(
            dict(
                theta=theta.cpu(),
                g={k: v.cpu() for k, v in directions.items()},
                logs=logs,
                origin=origin,
            ),
            destination / "branch.pt",
        )
        _put(
            destination / "cal.json",
            dict(
                **origin,
                logs=logs,
                reference=int(ref[-1][48:].sum()),
                grad=grad_seed,
                calibration=grad_seed + 1,
                control_width=width.tolist(),
                control_key=key,
            ),
        )
        e.close()

    @torch.no_grad()
    def test():
        data = torch.load(
            destination / "branch.pt", map_location="cpu", weights_only=True
        )
        assert data["origin"] == origin
        theta = data["theta"]
        labs = ["base"]
        arms = [theta]
        for k, g in data["g"].items():
            for var in ("raw", "match"):
                h = data["logs"][k][var]["h"]
                x = (
                    theta.cuda() + h * g.cuda() / g.cuda().norm().clamp_min(1e-12)
                ).cpu()
                labs.append(k + "_" + var)
                arms.append(x)
        unique = []
        mapping = []
        for t in arms:
            if not any(torch.equal(x, t) for x in unique):
                unique.append(t)
            mapping.append(next(i for i, x in enumerate(unique) if torch.equal(x, t)))
        n = 256
        seed = 2700123
        block = n * len(conditions)
        e, x = start(n, [seed], len(unique))
        ps = []
        for w in unique:
            p, norm, act = actor(e)
            assert torch.equal(theta, vec(p.actor.parameters()).cpu())
            vector_to_parameters(w.to(x.device), p.actor.parameters())
            ps.append((p, norm, act))
        fingerprints = [sha(t[:block].cpu().numpy()) for t in e.start]
        assert all(torch.equal(y, t[:block]) for t in e.start for y in t.split(block))
        print("blind evaluation", origin, len(unique), flush=True)
        rows = []
        moves = []
        for i in range(600):
            a = torch.cat([p[2](o) for p, o in zip(ps, x.split(block))], 0)
            x, v, t, d, b = e.step(a)
            rows.append(
                torch.stack(
                    [
                        b["isaac_valid"],
                        b["held"] > 0,
                        b["load_n"] > b["limit_n"],
                        b["finite"],
                        b["isaac_z_m"],
                        b["isaac_yaw_rad"],
                        b["isaac_xy_m"],
                        v.flatten(),
                        a[:, 2],
                        b["load_n"],
                        b["limit_n"],
                    ],
                    1,
                )
            )
            if i >= 417 and i < 449:
                moves.append(e.u)
        assert (d | t).all()
        z = torch.stack(rows).cpu().numpy().reshape(600, len(unique), block, -1)
        assert np.isfinite(z).all() and z[..., 3].all()
        w = torch.stack(moves).reshape(32, len(unique), block, -1)
        rms = (
            (
                (w - w[:, :1])
                / (e.ctrl_range[:, 1] - e.ctrl_range[:, 0]).clamp_min(0.001)
            )
            .double()
            .square()
            .mean((0, 2, 3))
            .sqrt()
        ).tolist()
        result = {}
        for lab, j in zip(labs, mapping):
            row = z[:, j]
            hit = row[448, :, 0] > 0
            safe = ~row[:, :, 2].any(0)
            joint = hit & (row[449, :, 0] > 0) & safe & row[442:, :, 1].all(0)
            result[lab] = dict(
                success=int(hit.sum()),
                by_condition=hit.reshape(3, -1).sum(1).tolist(),
                joint=int(joint.sum()),
                over=int((~safe).sum()),
                blind_control_rms=rms[j],
            )
        np.savez_compressed(
            destination / "blind.npz",
            labels=labs,
            mapping=mapping,
            z=z,
            initial=e.start[0][:block].cpu().numpy(),
            plan=e.start[1][:block].cpu().numpy(),
        )
        _put(
            destination / "result.json",
            dict(**origin, signatures=fingerprints, seed=seed, results=result),
        )
        print("fork done", result)

        e.close()

    gradient()
    test()


def main() -> None:
    """Use each algorithm only as the origin of a single paired gradient experiment."""
    records = json.loads(_INDEX.read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "record", choices=[k for k, v in records.items() if "probe" in v]
    )
    parser.add_argument("--bundle", type=Path, default=Path("seed11"))
    parser.add_argument("--out", type=Path, default=Path("outputs/seed11/update"))
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(11)
    np.random.seed(11)
    _run(args.record, records[args.record], args.bundle, args.out / args.record)


if __name__ == "__main__":
    main()
