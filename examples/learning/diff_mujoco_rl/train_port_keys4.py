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
"""Run the unchanged benchmark algorithms, monitoring held-out episodes.

Covers keyboard_approx. Run from a fresh output directory (or set ``out``):
python -m examples.learning.diff_mujoco_rl.train_port_keys4 keyboard_approx apg
"""

from __future__ import annotations

import time

START = time.time()
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import sys
import numpy as np
import torch
import yaml
from embodichain.learning.rl.train import (
    train_from_config,
    Trainer,
    DifferentiableTrainer,
)
from .port_eval_keys3 import register, Evaluator
from .supermimic import supermimic_algo as sm

__all__: list[str] = []

ROOT = Path(__file__).parent
task, method = sys.argv[1:3]
dest = Path(os.environ.get("out", "."))
source = ROOT / "configs" / ("lab_" + task) / (method + ".yaml")
cfg = yaml.safe_load(source.read_text())
tr = cfg["trainer"]
assert tr["seed"] == 0 and tr["num_eval_envs"] == 256 and tr["eval_seed"] == 777
from .tasks._port_key_events import install, ORIGINAL, Keyboard

assert task == "keyboard_approx"
assert not ORIGINAL or method == "ppo"
if ORIGINAL:
    install()
else:
    from .tasks._port_key_state import install as install_state

    install_state()
if method == "ppo":
    Keyboard.njmax = 512
register(task)
torch.cuda.set_device(0)
torch.cuda.reset_peak_memory_stats()
random.seed(0)
np.random.seed(0)
torch.manual_seed(0)
runner = None
training_env = None
if task == "keyboard_approx":
    from .tasks.lab_keyboard_approx import Keyboard as Hand
else:
    from .tasks.lab_shadow_approx import Hand
old_init = Hand.__init__


def init(self, *args: object, **kwargs: object) -> None:
    global training_env
    old_init(self, *args, **kwargs)
    if self.num_envs == tr["num_envs"]:
        training_env = self
        if hasattr(self, "vision_training"):
            if "resume" in meta:
                prior = torch.load(
                    meta["resume"], map_location="cpu", weights_only=False
                )
                self.encoder.load_state_dict(prior["vision"])
                if "vision_optimizer" in prior:
                    self.optim.load_state_dict(prior["vision_optimizer"])
                meta["vision_moments_restored"] = "vision_optimizer" in prior
                print("RESTORE CNN", meta["vision_moments_restored"], flush=True)
            self.vision_training = True


Hand.__init__ = init
shutil.copy2(source, dest / "config.yaml")
meta = dict(
    start=START,
    reward_version=0 if ORIGINAL else 4,
    njmax=Keyboard.njmax,
    task=task,
    method=method,
    gpu=os.environ.get("CUDA_VISIBLE_DEVICES", ""),
    budget=tr["total_timesteps"],
    worlds=tr["num_envs"],
    checkpoints=[],
    eval_seconds=0.0,
)
(dest / "pid").write_text(str(os.getpid()))


def write() -> None:
    meta.update(
        peak_allocated=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(),
    )
    tmp = dest / "process.tmp"
    tmp.write_text(json.dumps(meta, indent=2, default=str))
    tmp.replace(dest / "process.json")


class StopRun(Exception):
    pass


def measure(path: Path, steps: int, extra: dict[str, object]) -> dict[str, object]:
    global runner
    torch.cuda.synchronize()
    before = time.time()
    here = dest / str(steps)
    here.mkdir(parents=True, exist_ok=True)
    if hasattr(training_env, "vision_state"):
        ck = torch.load(path, weights_only=False, map_location="cpu")
        ck.update(
            vision=training_env.vision_state(),
            vision_optimizer=training_env.optim.state_dict(),
        )
        torch.save(ck, path)
    rng = random.getstate()
    nrng = np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[0]):
            if runner is None:
                runner = Evaluator(task, cfg, sm=method == "supermimic")
            data = runner.run(path, here)
    finally:
        random.setstate(rng)
        np.random.set_state(nrng)
    torch.cuda.synchronize()
    rec = dict(
        steps=steps,
        checkpoint=str(path),
        successes=data["successes"],
        seconds_saved=before - START,
        seconds=time.time() - START,
        metrics=data["metrics"],
        initial_hash=data["initial_hash"],
        physical_hash=data["physical_hash"],
        **extra,
    )
    if training_env is not None:
        rec["capacity"] = training_env.counters.numpy().tolist()
        if hasattr(training_env, "loss"):
            rec["vision_loss"] = training_env.loss.item()
        if hasattr(training_env, "_invalid"):
            rec["invalid"] = int(training_env._invalid.sum().item())
    meta["eval_seconds"] += time.time() - before
    meta["checkpoints"].append(rec)
    print("EVAL", json.dumps(rec), flush=True)
    write()
    assert not rec.get("capacity", [0, 0])[1], rec
    # Count only completed policy evaluations, including the half-budget point.
    prior = meta.get("previous_scores", [])
    if method == "ppo" and steps == 491520000:
        best = max(prior + [r["successes"] for r in meta["checkpoints"]])
        meta["best_at_half"] = best
        if best <= 8:
            raise StopRun(f"best at half budget {best} <= 8")
    if method != "ppo":
        valid = [
            r
            for r in meta["checkpoints"]
            if r["steps"] > (15728640 if method == "supermimic" else 0)
        ]
        if len(valid) >= 3 and all(
            r["metrics"]["final_closer"] == 0.0 for r in valid[-3:]
        ):
            raise StopRun(
                "no closer final buffer in three consecutive policy evaluations"
            )
    if (dest / "STOP").exists():
        raise StopRun("requested at evaluation")
    return data


def regular() -> None:
    cls = Trainer if method == "ppo" else DifferentiableTrainer
    orig = cls.save_checkpoint
    update = "_log_train" if method == "ppo" else "update_once"
    original = getattr(cls, update)

    def save(self, *args, **kwargs):
        path = Path(orig(self, *args, **kwargs)).resolve()
        if (
            not meta["checkpoints"]
            or self.global_step > meta["checkpoints"][-1]["steps"]
        ):
            measure(
                path,
                self.global_step,
                dict(skipped=getattr(self, "num_skipped_updates", 0)),
            )
        return str(path)

    def log(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        u = self.num_updates
        if u in (1, 2, 4, 8) or u % 20 == 0:
            meta.update(updates=u, steps=self.global_step, elapsed=time.time() - START)
            print(
                "UPDATE", u, self.global_step, round(time.time() - START, 2), flush=True
            )
            write()
        if (
            u in (8, 40, 120)
            or (method == "ppo" and u % 125 == 0 and u >= 250)
            or (dest / "STOP").exists()
            or (dest / "EVAL").exists()
        ):
            if (dest / "EVAL").exists():
                (dest / "EVAL").rename(dest / f"evaluated_{u}")
            save(self)
        return result

    cls.save_checkpoint = save
    setattr(cls, update, log)
    if os.environ.get("PORT_HOST_TAPE") == "pool":
        assert method in ("apg", "shac", "cg_shac") and task == "handover_approx"
        from .port_captured_storage import pooled_tape

        meta["pinned_host_tape"] = "pool"
        with pooled_tape(tr["num_envs"]):
            summary = train_from_config(str(source))
    elif os.environ.get("PORT_HOST_TAPE") == "1":
        assert method in ("apg", "shac") and task == "handover_approx"
        from .port_storage import host_tape

        meta["pinned_host_tape"] = True
        with host_tape(tr["num_envs"]):
            summary = train_from_config(str(source))
    elif os.getenv("PORT_CONTINUE") == "1":
        assert (task, method) in (
            ("shadow_approx", "ppo"),
            ("handover_approx", "ppo"),
            ("shadow_approx", "apg"),
            ("keyboard_approx", "ppo"),
            ("shadow_camera_approx", "ppo"),
        )
        prior = dest.parent / (
            "ppo_v2" if task in ("keyboard_approx", "shadow_camera_approx") else method
        )
        assert dest != prior and (prior / "train.rc").read_text().strip() == "0"
        assert yaml.safe_load((prior / "config.yaml").read_text()) == cfg
        previous = json.loads((prior / "process.json").read_text())
        last = previous["checkpoints"][-1]
        meta.update(
            resume=last["checkpoint"],
            resume_steps=last["steps"],
            prior_elapsed=previous["elapsed"],
            steps=last["steps"],
        )
        write()
        print("RESUME", task, last["steps"], last["checkpoint"], flush=True)
        summary = train_from_config(
            str(source), resume=last["checkpoint"], resume_scheduler="restore"
        )
    else:
        summary = train_from_config(str(source))
    (dest / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    meta["steps"] = summary["global_step"]


def supermimic() -> None:
    import importlib

    module = importlib.import_module(
        "examples.learning.diff_mujoco_rl.tasks.lab_" + task
    )
    env = module.make_env(tr["num_envs"], "fp32", 0)
    settings = sm.SuperMimicTrainCfg(
        seed=0,
        total_steps=tr["total_timesteps"],
        eval_interval_steps=tr["save_frequency_updates"] * tr["num_envs"] * 16,
    )
    meta["settings"] = dataclasses.asdict(settings)
    meta["trainer_sha"] = hashlib.sha256(Path(sm.__file__).read_bytes()).hexdigest()

    def snapshot(actor, local, k, completed):
        here = dest / str(k)
        here.mkdir(parents=True, exist_ok=True)
        path = here / "policy.pt"
        torch.save(dict(policy=actor.state_dict()), path)
        torch.save(local["wm"].state_dict(), here / "wm.pt")
        data = measure(
            path, k, dict(wm_loss=local.get("wm_loss_val"), iteration=completed)
        )
        return dict(
            eval_success=data["metrics"]["success"],
            eval_return=data["metrics"]["episode_return"],
        )

    def evaluation(actor):
        local = sys._getframe(1).f_locals
        return snapshot(actor, local, local.get("env_steps", 0), local.get("it", 0))

    # Observe completed iterations without changing the warmup or the algorithm's evaluation schedule.
    real_step = env.step
    steps_per_iter = env.num_envs * settings.collect_steps_per_iter
    calls = 0

    def watched_step(action):
        nonlocal calls
        if calls and calls % settings.collect_steps_per_iter == 0:
            local = sys._getframe(1).f_locals
            u = calls // settings.collect_steps_per_iter
            k = u * steps_per_iter
            assert local["env_steps"] == k
            warmup = local["warmup_iters"]
            if u in (1, 2, 4, 8) or u % 20 == 0:
                meta.update(
                    updates=u,
                    steps=k,
                    elapsed=time.time() - START,
                    wm_loss=local.get("wm_loss_val"),
                )
                print(
                    "UPDATE",
                    u,
                    k,
                    round(time.time() - START, 2),
                    meta["wm_loss"],
                    flush=True,
                )
                write()
            if (
                u in (warmup + 8, warmup + 40, warmup + 120)
                or (dest / "STOP").exists()
                or (dest / "EVAL").exists()
            ):
                if (dest / "EVAL").exists():
                    (dest / "EVAL").rename(dest / f"evaluated_{u}")
                if meta["checkpoints"][-1]["steps"] < k:
                    snapshot(local["actor"], local, k, u)
                elif (dest / "STOP").exists():
                    raise StopRun("stop after evaluation")
        calls += 1
        return real_step(action)

    env.step = watched_step

    def log(rec):
        meta.update(steps=rec["env_steps"], elapsed=time.time() - START)
        write()

    _, records, summary = sm.train_supermimic(env, evaluation, settings, log_fn=log)
    (dest / "summary.json").write_text(
        json.dumps(dict(summary=summary, records=records), indent=2)
    )


if __name__ == "__main__":
    write()
    try:
        supermimic() if method == "supermimic" else regular()
        meta["completed"] = True
    except StopRun as exc:
        meta["stop"] = str(exc)
    finally:
        meta.update(end=time.time(), elapsed=time.time() - START)
        write()
