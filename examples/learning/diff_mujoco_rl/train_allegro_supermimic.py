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
"""Run unmodified SuperMimic and score the live actor using DexEvaluator.

Run from a fresh output directory (or set ``out``):
python -m examples.learning.diff_mujoco_rl.train_allegro_supermimic
"""

from __future__ import annotations

import time

start = time.time()
import collections
import dataclasses
import hashlib
import json
import os
import random
import sys
import traceback
from pathlib import Path
import numpy as np
import torch
import yaml
from examples.learning.diff_mujoco_rl.tasks import lab_allegro_wm as lab
from examples.learning.diff_mujoco_rl.evaluate_dex import DexEvaluator
from examples.learning.diff_mujoco_rl.supermimic import supermimic_algo as sm

root = Path(os.environ.get("out", "."))
task, seed = "allegro_approx", 0
case = root / "runs" / task / "supermimic"
case.mkdir(exist_ok=False, parents=True)
source = Path(lab.__file__).parents[1] / "configs/lab_allegro_approx/apg.yaml"
tr = yaml.safe_load(source.read_text())["trainer"]
budget = tr["total_timesteps"]
interval = budget // 10
cfg = sm.SuperMimicTrainCfg(seed=seed, total_steps=budget, eval_interval_steps=interval)
assert (
    tr["save_frequency_updates"] * tr["num_envs"] * cfg.collect_steps_per_iter
    == interval
)
assert tr["num_envs"] == 4096 and tr["num_eval_envs"] == 256 and tr["eval_seed"] == 777
assert (
    cfg.buffer_steps + cfg.horizon < lab.AllegroWM._rows
    and cfg.horizon <= lab.AllegroWM._ahead
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


torch.cuda.set_device(0)
torch.cuda.reset_peak_memory_stats()
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
meta = dict(
    task=task,
    revision=os.environ.get("sm_revision", ""),
    seed=seed,
    method="SuperMimic",
    start=start,
    gpu=os.environ.get("CUDA_VISIBLE_DEVICES", ""),
    budget=budget,
    num_envs=tr["num_envs"],
    precision="fp32",
    cfg=dataclasses.asdict(cfg),
    trainer_sha=digest(sm.__file__),
    adapter_sha=digest(lab.__file__),
    config_sha=digest(source),
    checkpoints=[],
    eval_seconds=0,
)


def write():
    meta.update(
        peak_allocated=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(),
    )
    tmp = case / "process.tmp"
    tmp.write_text(json.dumps(meta, indent=2, allow_nan=False))
    tmp.replace(case / "process.json")


write()
runner = None
samples = []


def capture(e):
    real = e.step

    def tapped(action):
        if len(samples) >= 16:
            return real(action)
        x = e._phys_state
        count = e._step_count.clone()
        key = torch.arange(e.num_envs, device=e.device) + len(samples) * env.num_envs
        s = torch.cat((x, e.goal, count[:, None].float(), key[:, None].float()), 1)
        result = real(action)
        _, _, term, trunc, info = result
        done = term | trunc
        goal = torch.where(done[:, None], info["goal"], e.goal)
        s1 = torch.cat(
            (
                info["state"],
                goal,
                (count + 1)[:, None].float(),
                (key + env.num_envs)[:, None].float(),
            ),
            1,
        )
        samples.append((s, action, s1, done))
        return result

    e.step = tapped


def steps(opt):
    if not opt.state:
        return 0
    return int(next(iter(opt.state.values()))["step"].item())


def evaluate(actor):
    global runner
    # Read-only observation: the original API exposes only actor to eval_fn.
    # Save the concurrent WM and Adam counters without replacing any optimizer or sampler.
    caller = sys._getframe(1)
    assert caller.f_code is sm.train_supermimic.__code__
    local = caller.f_locals
    k = local.get("env_steps", 0)
    wm = local["wm"]
    updates = {key: steps(local[key + "_opt"]) for key in ("wm", "act", "cri")}
    it = local.get("it", 0)
    pol = max(0, it - local["warmup_iters"]) * cfg.policy_updates_per_iter
    expected = {
        "act": pol,
        "wm": it * cfg.wm_updates_per_iter,
        "cri": pol * cfg.critic_epochs * cfg.critic_minibatches,
    }
    assert k == it * cfg.collect_steps_per_iter * env.num_envs
    assert k == (len(meta["checkpoints"]) + int("initial" in meta)) * interval
    torch.cuda.synchronize()
    before = time.time()
    dest = case / str(k)
    dest.mkdir()
    rng = random.getstate()
    np_rng = np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[0]):
            if runner is None:
                runner = DexEvaluator(source, tr["num_eval_envs"], tr["eval_seed"])
                runner.policy = sm.SuperMimicActor(env.obs_dim, env.action_dim).to(
                    env.device
                )
                capture(runner.env)
            samples.clear()
            checkpoint = dest / "policy.pt"
            torch.save(dict(policy=actor.state_dict()), checkpoint)
            torch.save(wm.state_dict(), dest / "wm.pt")
            data = runner.evaluate(checkpoint, dest, k == budget)
            assert data["worlds"] == 256 and data["seed"] == 777
            real, act, post, done_mask = [
                torch.stack(a).cpu().numpy() for a in zip(*samples)
            ]
            assert real.shape == (16, 256, env.wm_state_dim)
            np.savez(dest / "probe.npz", s=real, a=act, s1=post, done=done_mask)
            samples.clear()
            assert (
                data["parameters_hash"]
                == "725feec11219845b992dbb504892b4fb34f3c579fca1171aa105d5f7faf6897b"
            )
            capacity = env.counters.numpy().tolist()
            assert not capacity[1]
            extra = dict(
                capacity=capacity,
                updates=updates,
                skips={key: expected[key] - v for key, v in updates.items()},
                checkpoint=str(checkpoint),
                wm_sha=digest(dest / "wm.pt"),
                sha256=data["sha256"],
                successes=data["successes"],
                nonfinite=data["nonfinite_episodes"],
                eval_return=data["metrics"]["episode_return"],
                eval_success=data["metrics"]["success"],
            )
    finally:
        random.setstate(rng)
        np.random.set_state(np_rng)
    torch.cuda.synchronize()
    stamp = time.time()
    meta["eval_seconds"] += stamp - before
    return dict(**extra, seconds=stamp - start, seconds_saved=before - start)


import collections

curve, window, calls = [], collections.deque(maxlen=100), [0]


def log(rec):
    (case / "train_curve.json").write_text(json.dumps(curve))
    if rec["env_steps"] == 0:
        meta["initial"] = rec
    else:
        meta["checkpoints"].append(rec)
    write()
    print("EVAL", rec, flush=True)


try:
    env = lab.AllegroWM(tr["num_envs"], seed=seed)
    # Record the mean reward of the last 100 finished training episodes once per collection round, like the other
    # trainers do. The trainer itself is untouched: only the step call of the training worlds is observed.
    ep_ret = torch.zeros(env.num_envs, device=env.device)
    real_step = env.step

    def tracked(act):
        out = real_step(act)
        ep_ret.add_(out[1].detach())
        idx = (out[2] | out[3]).nonzero().flatten()
        if idx.numel():
            window.extend(ep_ret[idx].cpu().tolist()[-100:])
            ep_ret[idx] = 0.0
        calls[0] += 1
        if calls[0] % cfg.collect_steps_per_iter == 0 and window:
            curve.append((calls[0] * env.num_envs, sum(window) / len(window)))
        if calls[0] % (cfg.collect_steps_per_iter * 5) == 0:
            print(
                "progress",
                calls[0] * env.num_envs,
                "reward100",
                curve[-1] if curve else None,
                "capacity",
                env.counters.numpy().tolist(),
                flush=True,
            )
        return out

    env.step = tracked
    meta["dims"] = [env.wm_state_dim, env.wm_delta_dim, env.obs_dim, env.action_dim]
    meta["training_start"] = time.time()
    write()
    _, records, summary = sm.train_supermimic(env, evaluate, cfg, log_fn=log)
    torch.cuda.synchronize()
    assert len(records) == 11 and records[-1]["env_steps"] == budget
    meta.update(
        end=time.time(),
        steps=budget,
        training_seconds=summary["pure_train_sec"],
        summary=summary,
    )
    meta["seconds"] = meta["end"] - start
    print("DONE", task, seed, meta["steps"], meta["seconds"], flush=True)
except BaseException:
    meta["error"] = traceback.format_exc()
    raise
finally:
    write()
    if runner is not None:
        runner.close()
