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
"""Time suite training and evaluate every written checkpoint without altering updates.

LAB_ALLEGRO_ADJOINT_SLOTS=64 was set for the recorded cg_shac run.

Run from a fresh output directory (or set ``out``):
python -m examples.learning.diff_mujoco_rl.train_allegro allegro_approx ppo_official
"""

from __future__ import annotations
import time

start = time.time()

import json, os, sys, random, shutil, traceback
from pathlib import Path
import numpy as np
import torch, yaml
from embodichain.learning.rl.train import (
    train_from_config,
    Trainer,
    DifferentiableTrainer,
)
from examples.learning.diff_mujoco_rl.evaluate_dex import (
    DexEvaluator as LabEvaluator,
    register_all_envs,
)

task, method = sys.argv[1:3]
root = Path(os.environ.get("out", "."))
case = root / "runs" / task / method
case.mkdir(parents=True, exist_ok=True)
config = (
    Path("examples/learning/diff_mujoco_rl/configs")
    / ("lab_" + task)
    / (("ppo" if method == "ppo_official" else method) + ".yaml")
)
if not config.exists():  # no copy under the working directory: use the tree's own
    config = Path(__file__).parent / "configs" / config.parent.name / config.name
shutil.copy2(config, case / "config.yaml")
tr = yaml.safe_load(config.read_text())["trainer"]
register_all_envs()
torch.cuda.set_device(0)
torch.cuda.reset_peak_memory_stats()
meta = dict(
    start=start,
    task=task,
    method=method,
    gpu=os.environ.get("CUDA_VISIBLE_DEVICES", ""),
    budget=tr["total_timesteps"],
    eval_seconds=0.0,
    training_start=None,
    checkpoints=[],
)


def write():
    meta.update(
        peak_allocated=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(),
    )
    (case / "process.json").write_text(json.dumps(meta, indent=2))


write()
cls = Trainer if method in ("ppo", "ppo_official") else DifferentiableTrainer
from examples.learning.diff_mujoco_rl.tasks._lab_dex import DexEnv

original_bind = DexEnv.bind
training_env = None


def bind(self, *args, **kwargs):
    global training_env
    original_bind(self, *args, **kwargs)
    if self.num_envs == tr["num_envs"]:
        training_env = self


DexEnv.bind = bind
orig_train = cls.train
orig_save = cls.save_checkpoint
evaluator = None


def begin(self, *args, **kwargs):
    torch.cuda.synchronize()
    meta["training_start"] = time.time()
    write()
    return orig_train(self, *args, **kwargs)


def observe(self, *args, **kwargs):
    global evaluator
    path = Path(orig_save(self, *args, **kwargs)).resolve()
    torch.cuda.synchronize()
    stamp = time.time()
    steps = self.global_step
    record = dict(
        steps=steps,
        checkpoint=str(path),
        seconds_saved=stamp - start,
        skipped=getattr(self, "num_skipped_updates", 0),
    )
    if training_env is not None:
        record["capacity"] = training_env.counters.numpy().tolist()
        if hasattr(training_env, "peak_contacts"):
            record["peak_contacts"] = int(training_env.peak_contacts.numpy()[0])
            record["adjoint_slots"] = training_env.adjoint.max_contacts
            record["invalid_substeps"] = int(training_env._invalid.sum().item())
            assert record["peak_contacts"] <= record["adjoint_slots"]
        record["device_used_bytes"] = (
            torch.cuda.mem_get_info()[1] - torch.cuda.mem_get_info()[0]
        )
        assert not record["capacity"][1], record
        if hasattr(training_env, "level"):
            record["difficulty"] = training_env.level.float().mean().item()
    meta["checkpoints"].append(record)
    write()
    rng = random.getstate()
    np_rng = np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[0]):
            if evaluator is None:
                evaluator = LabEvaluator(config, tr["num_eval_envs"], tr["eval_seed"])
            data = evaluator.evaluate(
                path, case / str(steps), steps == tr["total_timesteps"]
            )
            record.update(
                success=data["metrics"]["success"], nonfinite=data["nonfinite_episodes"]
            )
    except Exception:
        record["evaluation_error"] = traceback.format_exc()
        print(record["evaluation_error"], flush=True)
    finally:
        random.setstate(rng)
        np.random.set_state(np_rng)
    torch.cuda.synchronize()
    record["seconds"] = time.time() - start
    meta["eval_seconds"] += start + record["seconds"] - stamp
    print(record, flush=True)
    write()
    return str(path)


cls.train = begin
cls.save_checkpoint = observe
try:
    summary = train_from_config(str(config))
    torch.cuda.synchronize()
    meta.update(end=time.time(), steps=summary["global_step"])
    meta["seconds"] = meta["end"] - start
    meta["training_seconds"] = (
        meta["end"] - meta["training_start"] - meta["eval_seconds"]
    )
    (case / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    assert meta["steps"] == tr["total_timesteps"]
    print("trained", meta["steps"], meta["seconds"])
finally:
    write()
    if evaluator is not None:
        evaluator.close()
