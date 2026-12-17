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
"""Train one Isaac Lab task and evaluate every saved checkpoint on held-out episodes.

The checkpoints are evaluated by :class:`LabEvaluator` (256 episodes, evaluation
seed from the config) without touching the training random state. Results go to
``<out>/runs/<task>/<method>/``: ``process.json`` (timing and success rate per
checkpoint) and one folder per checkpoint with ``episodes.csv``.

Example::

    python -m examples.learning.diff_mujoco_rl.train_lab openarm cg_shac --out outputs/lab_openarm_cg_shac
"""

from __future__ import annotations

import time

start = time.time()

import argparse
import json
import os
import random
import shutil
import sys
import traceback
from pathlib import Path

import numpy as np
import torch
import yaml

from embodichain.learning.rl.train import (
    DifferentiableTrainer,
    Trainer,
    train_from_config,
)
from examples.learning.diff_mujoco_rl.evaluate_lab import (
    LabEvaluator,
    register_all_envs,
)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "task", help="Config folder suffix, e.g. openarm for configs/lab_openarm."
)
parser.add_argument("method", help="Config file stem: cg_shac, shac, apg or ppo.")
parser.add_argument("--out", type=Path, required=True, help="Output folder.")
parser.add_argument(
    "--config",
    type=Path,
    default=None,
    help="Use this YAML instead of configs/lab_<task>/<method>.yaml.",
)
args = parser.parse_args()
task, method = args.task, args.method
config = (
    args.config
    or Path(__file__).resolve().parent
    / "configs"
    / ("lab_" + task)
    / (method + ".yaml")
).resolve()
root = args.out.resolve()
case = root / "runs" / task / method
case.mkdir(parents=True, exist_ok=True)
# Task modules are imported lazily, after the working directory has moved.
repo_root = str(Path(__file__).resolve().parents[3])
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)
os.chdir(root)  # the trainer writes its own logs and checkpoints under ./outputs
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


def write() -> None:
    meta.update(
        peak_allocated=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(),
    )
    (case / "process.json").write_text(json.dumps(meta, indent=2))


write()
cls = Trainer if method == "ppo" else DifferentiableTrainer
orig_train = cls.train
orig_save = cls.save_checkpoint
evaluator = None


def begin(self, *a, **kw):
    torch.cuda.synchronize()
    meta["training_start"] = time.time()
    write()
    return orig_train(self, *a, **kw)


def observe(self, *a, **kw):
    global evaluator
    path = Path(orig_save(self, *a, **kw)).resolve()
    torch.cuda.synchronize()
    stamp = time.time()
    steps = self.global_step
    record = dict(
        steps=steps,
        checkpoint=str(path),
        seconds_saved=stamp - start,
        skipped=getattr(self, "num_skipped_updates", 0),
    )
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
                success=data["metrics"]["success"],
                nonfinite=data["nonfinite_episodes"],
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
