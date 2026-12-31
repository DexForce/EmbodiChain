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
"""Replay a seed-11 final checkpoint on its published holdout, in a fresh process."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from tensordict import TensorDict

from . import run_gradient_study as study
from .reproduce import _INDEX, _NATIVE, _PACKAGE, _fields, _score, _verify
from .run_manipulation import RunningObservationNormalizer, _evaluate, _order_contacts

__all__ = ["main"]


def _restore(env, data: dict):
    build = (
        study.runner.build_actor_critic
        if data["method"] in ("ppo", "shac")
        else study.runner.build_actor_only
    )
    policy = build(
        env.obs_dim,
        env.action_dim,
        env.device,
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
        norm = RunningObservationNormalizer(env.obs_dim, env.device)
        norm.load_state_dict(data["norm"])
    return policy, norm


class _NativeActor(torch.nn.Module):
    def __init__(self, state: dict):
        super().__init__()
        self.state = state

    def get_action(
        self, td: TensorDict, deterministic: bool = True
    ) -> dict[str, torch.Tensor]:
        """Apply the frozen RSL-RL observation normalization and mean policy."""
        x = td["obs"]
        st = self.state
        if "obs_normalizer._mean" in st:
            x = (x - st["obs_normalizer._mean"]) / (st["obs_normalizer._std"] + 0.01)
        for i in (0, 2, 4, 6):
            x = torch.nn.functional.linear(
                x, st[f"mlp.{i}.weight"], st[f"mlp.{i}.bias"]
            )
            if i != 6:
                x = torch.nn.functional.elu(x)
        return {"action": x}


def _native(record: dict, checkpoint: Path, path: Path) -> None:
    from .run_native_cable import _evaluate as evaluate
    from .tasks.native_cable_env import NativeCableEnv
    from .tasks.native_cube import NativeCubeEnv

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(1)
    data = torch.load(checkpoint, map_location="cuda", weights_only=True)
    actor = _NativeActor(data["actor_state_dict"])
    if record["task"] == "cube":
        xml = _INDEX.parent / "configs/native_lift/panda_cube_firm_sat.xml"
        e = NativeCubeEnv(
            256,
            seed=11,
            training=False,
            model_path=str(xml),
            drive_profile="legacy_resolve",
        )
    else:
        e = NativeCableEnv(256, seed=11, training=False)
    try:
        evaluate(e, actor, None, record["stream"], e.max_episode_steps, path)
    finally:
        e.close()


def _nut(record: dict, data: dict, path: Path) -> None:
    from .tasks.p0_nut import P0Nut

    class Block(P0Nut):
        start = None

        def _sample_initial_state(self, count, generator=None):
            if self.start is None:
                return super()._sample_initial_state(count, generator)
            self._live_plan = getattr(self, "plan", None)
            self._spawn, self.plan, self.fresh, self.fresh_limit = [
                v.clone() for v in self.start
            ]
            return self._spawn

    task = record["task"]
    forge = task == "forge_nut"
    opts = dict(seed=11, refinement=True)
    if forge:
        ctrl = record["control"]
        opts.update(
            persistence=True,
            timed=True,
            coordinated=True,
            study_control="c1" if ctrl == "original" else ctrl,
        )
    ref = P0Nut(task, 256, **opts)
    batch = []
    try:
        _order_contacts(ref)
        for condition in ("plain", "entry", "axial", "twist"):
            ref.condition = condition
            ref.reset(seed=record["stream"])
            batch.append(
                [
                    a.clone()
                    for a in (ref._phys_state, ref.plan, ref.fresh, ref.fresh_limit)
                ]
            )
    finally:
        ref.close()
    e = Block(task, 1024, **opts)
    try:
        _order_contacts(e)
        if forge and ((record["control"] != "original") != record.get("cross", False)):
            e.enable_position_carry()
        e.start = tuple(torch.cat(group, 0) for group in zip(*batch))
        policy, norm = _restore(e, data)
        obs, _ = e.reset(seed=record["stream"])
        rows = []
        for i in range(600):
            if not forge and i >= 449:
                e._step_count.fill_(448)
            x = norm.normalize(obs) if norm is not None else obs
            td = TensorDict({"obs": x}, batch_size=[len(x)], device=x.device)
            a = policy.get_action(td, deterministic=True)["action"]
            obs, _, terminated, truncated, b = e.step(a.clamp(-1, 1))
            held = b["held"] if forge else e.held
            safe = (
                b["load_n"] <= b["limit_n"]
                if forge
                else torch.ones_like(held, dtype=torch.bool)
            )
            rows.append(
                torch.stack(
                    [
                        held > 0,
                        b["isaac_valid"],
                        safe,
                        b["finite"].bool(),
                        (terminated | truncated).reshape(-1),
                    ],
                    1,
                )
            )
        t = torch.stack(rows).cpu().numpy().astype(bool)
        before_reset = 599 if forge else 600
        if not t[:, :, 3].all() or t[:before_reset, :, 4].any():
            raise RuntimeError("Non-finite or interrupted nut replay")
        np.savez_compressed(
            path,
            held=t[:, :, 0],
            reference=t[:, :, 1],
            safe=t[:, :, 2],
            initial=e.start[0].cpu().numpy(),
        )
    finally:
        e.close()


def _environment(record: dict):
    task = record["task"]
    if task == "pin":
        from .tasks.p0_pin import P0Pin

        return P0Pin(
            256,
            seed=11,
            refinement=True,
            clearance=True,
            timed=True,
            coordinated=True,
            study_control=record["control"],
            friction_scales=(1.2,),
        )
    if task in ("automate", "disassemble"):
        return study._paired_assembly(task, 256, 11, 0, refinement=True)
    if task in study.INSERTIONS:
        return study.INSERTIONS[task](256)
    if task in study.LIFT_VARIANTS:
        return study.MaterialLift(task, 256, variant=record["variant"])
    if task in study.ASSEMBLY_TASKS:
        return study.CADAssembly(task, 256, variant=record["variant"])
    return study.StudyLift(task, 256)


def _standard(record: dict, data: dict, path: Path, archive: Path) -> None:
    e = _environment(record)
    try:
        _order_contacts(e)
        policy, norm = _restore(e, data)
        # RGB scores used the archived random draw after a device change.
        if record["variant"] == "r9":
            with np.load(archive, allow_pickle=False) as ref:
                initial = ref["initial"]
            sample = e._sample_initial_state

            def paired(count, generator=None):
                state = sample(count, generator)
                if generator is not None:
                    np.testing.assert_allclose(
                        state.cpu().numpy(), initial, atol=1e-6, rtol=0
                    )
                    state.copy_(torch.as_tensor(initial, device=state.device))
                    e._sample_initial_state = sample
                return state

            e._sample_initial_state = paired
        _evaluate(e, policy, norm, record["stream"], path)
    finally:
        e.close()


def _mesh_veto(path: Path) -> np.ndarray:
    assets = Path(
        os.environ.get("LIFT_ASSETS", Path.home() / ".cache/embodichain/lift")
    )
    target = path.parent.parent / "mesh"
    subprocess.run(
        [
            sys.executable,
            "-m",
            _PACKAGE + "audit_automate",
            str(path),
            "--assets",
            str(assets),
            "--pack",
            str(assets / "contact/automate_p0.npz"),
            "--out",
            str(target),
        ],
        check=True,
    )
    with (target / "scenes.csv").open() as f:
        rows = sorted(csv.DictReader(f), key=lambda v: int(v["scene"]))
    if [int(v["scene"]) for v in rows] != list(range(256)):
        raise RuntimeError("Incomplete mesh audit")
    if any(int(v["unresolved_frames"]) and not int(v["veto"]) for v in rows):
        raise RuntimeError(
            "Unresolved mesh frames after winding check. See mesh/scenes.csv"
        )
    return np.array([bool(int(v["veto"])) for v in rows])


@torch.no_grad()
def main() -> None:
    """Run one live replay. Report deviations from the archive without replacing it."""
    records = json.loads(_INDEX.read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label", choices=records)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bundle", type=Path, required=True)
    args = parser.parse_args()
    rec = records[args.label]
    expected = _verify(args.label, rec, args.bundle)
    task = rec["task"]
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(11)
    np.random.seed(11)
    path = args.output / "test.npz"
    if task == "forge_gear":
        subprocess.run(
            [
                sys.executable,
                "-m",
                _PACKAGE + "evaluate_gear_release",
                str(args.checkpoint),
                "--out",
                str(args.output),
            ],
            check=True,
        )
        path = args.output / "seat.npz"
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        if task in _NATIVE:
            _native(rec, args.checkpoint, path)
        else:
            torch.use_deterministic_algorithms(True)
            torch.set_float32_matmul_precision("highest")
            data = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
            if (data["task"], data["method"], data["seed"], data["at_step"]) != (
                task,
                rec["method"],
                11,
                rec.get("at_step", 4194304),
            ):
                raise ValueError("Wrong task, method, seed or training budget")
            if task in ("nut", "forge_nut"):
                _nut(rec, data, path)
            else:
                _standard(rec, data, path, args.bundle / (args.label + ".npz"))
    with np.load(path, allow_pickle=False) as raw:
        values = _fields(task, raw)
    if task in ("automate", "disassemble"):
        values["mesh_veto"] = _mesh_veto(path)
    actual = _score(task, values)
    report = dict(
        label=args.label,
        actual=actual,
        archive=expected,
        delta={k: actual[k] - v for k, v in expected.items()},
    )
    text = json.dumps(report, indent=2)
    (args.output / "comparison.json").write_text(text + "\n")
    print(text, flush=True)


if __name__ == "__main__":
    main()
