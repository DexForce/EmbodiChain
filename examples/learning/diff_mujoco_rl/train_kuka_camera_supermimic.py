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
"""Run the unchanged SuperMimic trainer and evaluate the concurrent actor.

Run from a fresh output directory (or set ``out``):
python -m examples.learning.diff_mujoco_rl.train_kuka_camera_supermimic kuka_lift_approx
"""

from __future__ import annotations

import time

start = time.time()
import sys, os, json, hashlib, random, dataclasses, shutil
from pathlib import Path
import numpy as np
import torch
from examples.learning.diff_mujoco_rl.tasks import _kuka_wm
from examples.learning.diff_mujoco_rl.evaluate_dex import DexEvaluator
from examples.learning.diff_mujoco_rl.supermimic import supermimic_algo as sm

from examples.learning.diff_mujoco_rl.tasks._kuka_camera_policy import install

install()
from examples.learning.diff_mujoco_rl.tasks import _kuka_camera

task = sys.argv[1]
rot = "reorient" in task
root = Path(os.environ.get("out", "."))
case = root / "runs" / task / "supermimic"
case.mkdir(parents=True, exist_ok=False)
(case / "pid").write_text(str(os.getpid()))
cfgfile = (
    Path(_kuka_wm.__file__).parents[1]
    / "configs"
    / ("lab_" + task.replace("_approx", "_camera"))
    / "sm.yaml"
)
digest = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
cfg = sm.SuperMimicTrainCfg(total_steps=157286400, eval_interval_steps=15728640, seed=0)
n = 256
torch.cuda.set_device(0)
torch.cuda.reset_peak_memory_stats()
torch.manual_seed(0)
random.seed(0)
np.random.seed(0)
meta = dict(
    start=start,
    task=task,
    method="supermimic",
    seed=0,
    budget=cfg.total_steps,
    worlds=n,
    gpu=os.environ.get("CUDA_VISIBLE_DEVICES", ""),
    config=dataclasses.asdict(cfg),
    sha256=digest(sm.__file__),
    camera_sha=digest(_kuka_camera.__file__),
    adapter_sha=digest(_kuka_wm.__file__),
    checkpoints=[],
    eval_seconds=0.0,
)


def save():
    meta.update(
        peak_allocated=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(),
    )
    p = case / "process.tmp"
    p.write_text(json.dumps(meta, indent=2))
    p.replace(case / "process.json")


save()
env = _kuka_camera.CameraWM(n, "fp32", 0, rot)
ev = None
step0 = env.step
num = 0
stats = torch.zeros(5, device=env.device)


@torch.no_grad()
def probe(wm, buf):
    if buf.size < 8:
        return {}
    w = buf.sample_windows(512, 8)
    now = w["s"][:, 0]
    results = {}
    for j in range(8):
        a = w["a"][:, j]
        now = env.wm_integrate(now, wm.predict_delta(now, a))
        gold = w["s1"][:, j]
        if j in (0, 7):
            m = w["mask"][:, j].bool()
            err = env.wm_targets(gold, now)[m]
            scale = wm.out_norm.std().clamp_min(0.005)
            results[str(j + 1)] = dict(
                n=int(m.sum()),
                normalized_rmse=float((err / scale).square().mean().sqrt()),
                pos_m=float(err[:, 23:26].norm(dim=1).mean()),
                angle_rad=float(err[:, 26:29].norm(dim=1).mean()),
                force_rmse=float(err[:, 58:70].square().mean().sqrt()),
            )
    return results


def evaluate_at(actor, local, k):
    global ev
    before = time.time()
    dest = case / str(k)
    dest.mkdir(exist_ok=True)
    rng = random.getstate()
    nrng = np.random.get_state()
    wm = local["wm"]
    try:
        with torch.random.fork_rng(devices=[0]), torch.no_grad():
            if ev is None:
                ev = DexEvaluator(cfgfile, 256, 777)
                ev.policy = sm.SuperMimicActor(
                    env.obs_dim,
                    env.action_dim,
                    hidden=cfg.policy_hidden,
                    use_bf16=cfg.use_bf16,
                ).to(env.device)
            ck = dest / "policy.pt"
            torch.save(dict(policy=actor.state_dict()), ck)
            torch.save(wm.state_dict(), dest / "wm.pt")
            data = ev.evaluate(ck, dest, True)
            wm_errors = probe(wm, local["buf"])
    finally:
        random.setstate(rng)
        np.random.set_state(nrng)
    meta["eval_seconds"] += time.time() - before
    updates = {}
    for key in ("act", "cri", "wm"):
        st = local[key + "_opt"].state
        updates[key] = int(next(iter(st.values()))["step"]) if st else 0
    rec = dict(
        steps=k,
        checkpoint=str(ck),
        seconds=time.time() - start,
        updates=updates,
        success=data["metrics"]["success"],
        eval_return=data["metrics"]["episode_return"],
        eval_success=data["metrics"]["success"],
        wm_errors=wm_errors,
        difficulty=float(env.level.mean()),
        stage=float(env.difficulty),
        gravity=float(env.gravity[:, 2].mean()),
        wm_loss=float(local.get("wm_loss_val", 0.0)),
        train_totals=stats.tolist(),
    )
    meta["checkpoints"].append(rec)
    save()
    print("EVAL", rec, flush=True)
    return rec


def evaluate(actor):
    local = sys._getframe(1).f_locals
    return evaluate_at(actor, local, local.get("env_steps", 0))


def tracked(act):
    global num
    if num and num % cfg.collect_steps_per_iter == 0:
        i = num // cfg.collect_steps_per_iter
        local = sys._getframe(1).f_locals
        k = num * n
        assert local["env_steps"] == k
        stop = (root / "STOP").exists()
        force = (root / "EVAL").exists()
        if force:
            (root / "EVAL").rename(root / f"EVAL.{i}")
        if (
            stop or force or i in (50, 1000, 4096, 5000) or i % 1920 == 0
        ) and k != meta["checkpoints"][-1]["steps"]:
            evaluate_at(local["actor"], local, k)
        if stop:
            meta.update(stopped=True, end=time.time(), steps=k)
            save()
            raise SystemExit(0)
        if i % 25 == 0 or i == 1:
            print(
                "STATUS",
                i,
                k,
                round(time.time() - start, 2),
                "level",
                float(env.level.mean()),
                "stage",
                float(env.difficulty),
                "gravity",
                float(env.gravity[:, 2].mean()),
                "peak",
                torch.cuda.max_memory_reserved(),
                "wm_loss",
                float(local["wm_loss_val"]),
                "totals",
                stats.tolist(),
                flush=True,
            )
    obs, r, t, tr, info = step0(act)
    stats.add_(
        torch.stack(
            [
                r.sum(),
                t.sum(),
                tr.sum(),
                env.last_hit.sum(),
                (env.force.norm(dim=2) > 0.01).sum(),
            ]
        )
    )
    num += 1
    return obs, r, t, tr, info


env.step = tracked
meta["training_start"] = time.time()
save()
try:
    _, records, summary = sm.train_supermimic(env, evaluate, cfg)
    meta.update(end=time.time(), steps=num * n, summary=summary)
    assert num * n == cfg.total_steps
finally:
    save()
    if ev is not None:
        ev.close()
