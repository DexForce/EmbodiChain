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
"""Recount archived trials, replay policies, or retrain the seed-11 comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np

__all__ = ["main"]

_PACKAGE = "examples.learning.diff_mujoco_rl."
_INDEX = Path(__file__).with_name("seed11.json")
_NATIVE = ("cube", "cable")
_PAIR = ("forge_nut", "pin")


def _score(task: str, x: dict[str, np.ndarray]) -> dict[str, int]:
    """Compute the published endpoint and keep secondary safety gates separate."""
    extra = {}
    if task in _NATIVE:
        reached = x["valid"] & (x["distance"] < 0.05)
        if task == "cube":
            reached &= x["mean_z"] > 0.04
        ok = reached.any(0)
    elif task in ("nut", "forge_nut"):
        # Four 256-scene blocks. The nominal block is excluded from the headline.
        held = x["held"][442:, 256:].all(0)
        if task == "nut":
            ok = held
        else:
            ok = x["reference"][448, 256:]
            joint = ok & x["reference"][449, 256:] & held & x["safe"][:, 256:].all(0)
            extra["joint"] = int(joint.sum())
    elif task == "pin":
        ok = x["reference"][148]
        joint = (
            ok
            & x["reference"][149]
            & x["strict"]
            & x["pad_grip"][-8:].all(0)
            & ~x["pad_wall"].any(0)
        )
        extra["joint"] = int(joint.sum())
    elif task == "forge_gear":
        ok = x["valid"][142:250].all(0) & x["safe"][:250].all(0) & x["release"].all(0)
    elif "opposed" in x:
        window = 25 if task == "openarm" else 15
        ok = (x["opposed"] & x["lifted"] & x["at_goal"])[-window:].all(0)
    else:
        ok = x["strict"].copy()
        if task == "forge_pin":
            ok &= x["safe"].all(0)
        if task == "disassemble":
            ok &= x["carry_success"]
        if task in ("automate", "disassemble") and "mesh_veto" in x:
            ok &= ~x["mesh_veto"]
    if (
        ok.shape != ((768,) if task in ("nut", "forge_nut") else (256,))
        or ok.dtype != bool
    ):
        raise ValueError(f"Unexpected scoring vector for {task}")
    return {"hits": int(ok.sum()), "total": int(ok.size), **extra}


def _fields(task: str, raw: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Project a live evaluation trace to the same arrays used by offline scoring."""
    if task in _NATIVE:
        return {k: raw[k] for k in ("valid", "distance", "mean_z")}
    if task == "forge_gear":
        return dict(
            valid=raw["valid"],
            safe=raw["peak"] <= raw["limit"],
            release=np.stack(
                [raw[k] for k in ("safe", "clear", "aligned", "supported", "stable")]
            ),
        )
    if task in ("nut", "forge_nut"):
        return {k: raw[k] for k in ("held", "reference", "safe")}
    t = raw["trace"]
    if not np.isfinite(t).all() or not t[:, :, 5].all():
        raise ValueError("Non-finite rollout")
    if "grasp" in raw:
        return dict(
            opposed=raw["grasp"][:, :, 2].astype(bool),
            lifted=t[:, :, 1].astype(bool),
            at_goal=t[:, :, 2].astype(bool),
        )
    x = {"strict": t[-1, :, 3].astype(bool)}
    if task == "forge_pin":
        ll = raw["load_limit_n"]
        x["safe"] = ll[:, :, 0] <= ll[:, :, 1]
    if task == "pin":
        x.update(
            reference=raw["isaac_valid"].astype(bool),
            pad_grip=raw["pad_grip"].astype(bool),
            pad_wall=raw["pad_wall"].astype(bool),
        )
    if task == "disassemble":
        x["carry_success"] = raw["carry_success"].astype(bool)
    return x


def _check(path: Path, digest: str) -> None:
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Checksum mismatch: {path}")


def _train(record: dict, bundle: Path, out: Path) -> tuple[list[str], Path]:
    task, method = record["task"], record["method"]
    base = [sys.executable, "-m"]
    if method not in ("apg", "ppo"):
        raise ValueError("Only APG and PPO are trained")
    if task in _NATIVE:
        count = record["updates"]
        cmd = base + [
            _PACKAGE + "run_native_continuation",
            task,
            str(bundle / record["start_file"]),
            str(out),
            method,
            "--n",
            "512",
            "--h",
            "24",
            "--updates",
            str(count),
            "--variant",
            "both",
            "--lr",
            "0.0001",
            "--kl",
            "0.0005",
            "--anchor",
            "0.035",
            "--ppo-lr",
            "0.0001",
        ]
        cmd.extend(
            "--" + name.replace("_", "-")
            for name in ("protect", "paired_step", "retain_opt")
            if record[name]
        )
        return cmd, out / f"model_{count}.pt"
    cmd = base + [
        _PACKAGE + "run_gradient_study",
        "--task",
        task,
        "--method",
        method,
        "--seed",
        "11",
        "--num-envs",
        str(record["worlds"]),
        "--eval-envs",
        "256",
        "--intervals",
        "8",
        "--steps",
        "4194304",
        "--variant",
        record["variant"],
        "--out",
        str(out),
    ]
    if task == "forge_gear":
        cmd.extend(["--controller", "c0"])
        cmd.extend(
            "--gear-" + x
            for x in (
                "brake",
                "impulse",
                "credit",
                "release",
                "transfer",
                "stable",
                "seat",
                "feedback",
            )
        )
    if task in _PAIR:
        ctrl = record["control"]
        cmd.extend(["--study-control", "c1" if ctrl == "original" else ctrl])
        if task == "forge_nut":
            cmd.extend(
                ["--seat-study", "original" if ctrl == "original" else "compensated"]
            )
        if method == "apg":
            cmd.extend(["--study-bptt", "32" if task == "forge_nut" else "16"])
        elif task == "pin":
            cmd.append("--pin-drift-recovery")
    return cmd, out / f"{task}_{method}_11/final.pt"


def _verify(label: str, record: dict, bundle: Path) -> dict[str, int]:
    """Verify inputs before deserializing any model or launching a GPU process."""
    _check(bundle / f"{label}.pt", record["weight_sha256"])
    if "start" in record:
        _check(bundle / record["start_file"], record["start"])
    scores = bundle / f"{label}.npz"
    _check(scores, record["scores_sha256"])
    with np.load(scores, allow_pickle=False) as values:
        counts = _score(record["task"], values)
    if counts != {
        key: record[key] for key in ("hits", "total", "joint") if key in record
    }:
        raise ValueError(f"{label}: archive and published counts differ")
    return counts


def _probe_counts(label: str, record: dict, bundle: Path) -> dict[str, int]:
    """Count one-step comparisons without treating the two origins as independent seeds."""
    meta = record["probe"]
    _check(bundle / (label + "_probe.pt"), meta["weight_sha256"])
    path = bundle / (label + "_probe.npz")
    _check(path, meta["scores_sha256"])
    counts = {}
    with np.load(path, allow_pickle=False) as archive:
        for key in ("base", "full_match", "direct_match"):
            conditions = archive[key]
            if conditions.shape != (4, 768) or conditions.dtype != bool:
                raise ValueError(f"Unexpected update probe layout for {label}")
            counts[key] = int(conditions[0].sum())
            counts[key + "_joint"] = int(conditions.all(0).sum())
    return counts


def main() -> None:
    """Run selected task and controller combinations, each in its own output tree."""
    records = json.loads(_INDEX.read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("verify", "evaluate", "train"))
    parser.add_argument(
        "task", choices=["all"] + sorted({r["task"] for r in records.values()})
    )
    parser.add_argument("--bundle", type=Path, default=Path("seed11"))
    parser.add_argument("--out", type=Path, default=Path("outputs/seed11"))
    parser.add_argument(
        "--method", choices=sorted({r["method"] for r in records.values()})
    )
    parser.add_argument(
        "--level", choices=("medium", "high"), help="Continuation starting policy"
    )
    parser.add_argument(
        "--record",
        help="Single manifest label for verification or replay, including secondary comparisons",
    )
    parser.add_argument("--control", choices=("c0", "c1", "original"))
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Check the bundle and print commands without allocating a GPU",
    )
    args = parser.parse_args()
    if args.record and (
        args.operation == "train" or args.control or args.level or args.method
    ):
        parser.error("Use --record alone with verify or evaluate")
    if args.level and args.task not in _NATIVE:
        parser.error("--level applies only to cube and cable")
    if args.control == "original" and args.task != "forge_nut":
        parser.error("The uncompensated C1 control applies only to FORGE nut")
    if args.task == "all" and args.operation != "verify":
        parser.error("Choose one task for GPU runs")
    if args.operation == "train" and args.method not in (None, "apg", "ppo"):
        parser.error(
            "Historical ablations are available for verification and replay only"
        )
    bundle = args.bundle.resolve()
    labels = []
    for name, r in records.items():
        if args.task not in (r["task"], "all"):
            continue
        if args.record:
            if name == args.record:
                labels.append(name)
            continue
        if args.level and r.get("level") != args.level:
            continue
        if args.method and args.method != r["method"]:
            continue
        if args.control and args.control != r["control"]:
            continue
        if args.operation != "verify":
            if (
                r.get("selected")
                or r.get("cross")
                or (not args.level and r.get("level") == "high")
            ):
                continue
            if not args.method and r["method"] not in ("apg", "ppo"):
                continue
            if not args.control and r["control"] == "original":
                continue
        labels.append(name)
    if not labels:
        parser.error("No archived run matches this selection")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    probes = {}
    for label in labels:
        r = records[label]
        expected = _verify(label, r, bundle)
        print(label, "archive", json.dumps(expected), flush=True)
        if args.operation == "verify":
            if "probe" in r:
                counts = _probe_counts(label, r, bundle)
                probes.setdefault(r["control"], []).append(counts)
            continue
        out = args.out.resolve() / args.operation / label
        if not args.dry_run and out.exists():
            raise FileExistsError(f"Choose a fresh --out directory: {out}")
        if args.operation == "train":
            train, ckpt = _train(r, bundle, out / "fit")
            print(shlex.join(train), flush=True)
            if not args.dry_run:
                subprocess.run(train, check=True)
        else:
            ckpt = bundle / f"{label}.pt"
        replay = [
            sys.executable,
            "-m",
            _PACKAGE + "replay_seed11",
            label,
            str(ckpt),
            str(out / "evaluation"),
            "--bundle",
            str(bundle),
        ]
        print(shlex.join(replay), flush=True)
        if not args.dry_run:
            subprocess.run(replay, check=True)
    for control, arms in probes.items():
        totals = {k: sum(v[k] for v in arms) for k in arms[0]}
        n = len(arms) * 768
        gain = 100 * (totals["full_match"] - totals["direct_match"]) / n
        print(
            f"forge_nut {control} single update n={n} full-direct={gain:+.2f} pp",
            json.dumps(totals),
        )
    print(
        f"{len(labels)} records checked for {len({records[k]['task'] for k in labels})} tasks."
    )


if __name__ == "__main__":
    main()
