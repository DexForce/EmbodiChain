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
"""First-episode evaluation on 256 held-out starts, sharing the forward model."""

from __future__ import annotations

from typing import Any
import csv
import hashlib
import importlib
import json
from pathlib import Path
import numpy as np
import torch

from embodichain.learning.rl.evaluation import infer_policy_action
from embodichain.learning.rl.normalization import RunningObservationNormalizer
from embodichain.learning.rl.runtime import build_learning_policy_runtime
from embodichain.learning.rl.env import register_learning_env
from ._registry import _make_standard_factory
from .supermimic.supermimic_algo import SuperMimicActor

__all__: list[str] = ["register", "env_name", "first_episodes", "Evaluator"]


def register(task: str) -> None:
    from .core import cuda_graph_bptt

    for suffix in ("", "_grad"):
        module = "examples.learning.diff_mujoco_rl.tasks.lab_" + task + suffix
        register_learning_env(
            env_name(task + suffix), _make_standard_factory(module), override=True
        )


def env_name(task: str) -> str:
    return "DiffMuJoCoLab" + "".join(w.capitalize() for w in task.split("_")) + "-v1"


def first_episodes(env: Any, raw: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    h, n = raw["reward"].shape
    tick = np.arange(1, h + 1)[:, None]
    steps = np.where(raw["done"], tick, h).min(0)
    mask = tick <= steps
    last = (steps - 1, np.arange(n))
    bad = (
        (~np.isfinite(raw["state"]).all(-1) | ~np.isfinite(raw["reward"])) & mask
    ).any(0)
    drop = (mask & raw["term"]).any(0)
    hit = mask & raw["hit"]
    count = hit.sum(0)
    columns = dict(
        lane=np.arange(n),
        steps=steps,
        episode_return=np.where(mask, raw["reward"], 0.0).sum(0),
        nonfinite=bad,
        dropped=drop,
        goals=count,
        success=(count > 0) & ~bad,
        goal_fraction=count / (count + 1),
        first_hit_s=np.where(count > 0, np.where(hit, tick, h + 1).min(0) / 60.0, -1.0),
        min_distance_m=np.where(mask, raw["distance"], np.inf).min(0),
        final_distance_m=raw["distance"][last],
    )
    if env.hands == 0:
        columns.pop("dropped")
        columns.pop("min_distance_m")
        columns.pop("final_distance_m")
        columns.pop("goal_fraction")
        initial = raw["distance"][0]
        minimum = np.where(mask, raw["distance"], 99).min(0)
        columns.update(
            first_hit_s=np.where(count > 0, steps / 25.0, -1.0),
            force_end=(raw["state"][:, :, 228][last] > 20),
            speed_end=(abs(raw["state"][:, :, 6:12][last]).max(1) > 30),
            initial_edits=initial,
            ever_closer=minimum < initial,
            final_closer=raw["distance"][last] < initial,
            prefix_improved=np.where(mask, raw["error"], 0).max(0) > raw["error"][0],
            aborted=((raw["term"] & ~hit) & mask).any(0),
            min_edits=minimum,
            final_edits=raw["distance"][last],
            peak_prefix=np.where(mask, raw["error"], 0).max(0),
            key_changes=(((raw["goal"][1:] != raw["goal"][:-1]).any(2)) & mask[1:]).sum(
                0
            ),
            target_length=(raw["target"][0] >= 0).sum(1),
        )
    elif env.hands == 1:
        columns.update(
            ever_hit=columns["success"],
            three_kept=(count >= 3) & ~drop & ~bad,
            min_angle_rad=np.where(mask, raw["error"], np.inf).min(0),
            final_angle_rad=raw["error"][last],
        )
        columns["success"] = columns["three_kept"]
    else:
        columns.update(
            near_steps=((raw["distance"] < 0.1) & mask).sum(0),
            round_trip=(count >= 2) & ~bad,
        )
    return columns


class Evaluator:
    def __init__(self, task: str, cfg: dict[str, object], sm: bool = False) -> None:
        import copy

        self.task, self.sm = task, sm
        register(task)
        cfg = copy.deepcopy(cfg)
        spec = cfg["trainer"]["learning_env"]
        spec["name"] = env_name(task)
        spec["cfg"]["precision_mode"] = "fp32"
        self.runtime = build_learning_policy_runtime(
            cfg, num_envs=256, device=torch.device("cuda:0")
        )
        e = self.env = self.runtime.env
        self.policy = (
            SuperMimicActor(e.obs_dim, e.action_dim).to(e.device)
            if sm
            else self.runtime.policy
        )
        self.env.record = True
        self.env.evaluating = True

    @torch.no_grad()
    def run(self, checkpoint: Path, dest: Path) -> dict[str, object]:
        dest.mkdir(exist_ok=True, parents=True)
        e = self.env
        ck = torch.load(checkpoint, weights_only=False, map_location=e.device)
        self.policy.load_state_dict(ck["policy"])
        self.policy.eval()
        transform = None
        if ck.get("observation_normalizer") is not None:
            norm = RunningObservationNormalizer(e.obs_dim, e.device)
            norm.load_state_dict(ck["observation_normalizer"])
            transform = norm.normalize
        if hasattr(e, "load_vision"):
            e.load_vision(ck["vision"])
        obs, _ = e.reset(seed=777)
        init = e.extract_wm_state(e._phys_state).cpu().numpy()
        digest = hashlib.sha256(init.tobytes()).hexdigest()
        # The camera embedding depends on the trained encoder. Hash physical
        # state and goal separately to verify matching held-out starts.
        paired = init[:, :67] if hasattr(e, "vision_state") else init
        physical_hash = hashlib.sha256(paired.tobytes()).hexdigest()
        np.savez_compressed(dest / "initial.npz", state=paired)
        raw = {}
        live = torch.ones(e.num_envs, device=e.device, dtype=torch.bool)
        for step in range(e.max_episode_steps):
            a = infer_policy_action(
                self.policy,
                obs,
                device=e.device,
                num_envs=e.num_envs,
                observation_transform=transform,
            )
            obs, r, t, tr, info = e.step(a)
            frame = dict(
                state=info["state"],
                action=a,
                reward=r,
                term=t,
                done=t | tr,
                goal=info["goal"],
                target=info["target"],
                hit=info["hit"],
                error=info["error"],
                distance=info["distance"],
            )
            for key, v in frame.items():
                raw.setdefault(key, []).append(v.detach().clone())
            live &= ~(t | tr)
            if step % 16 == 15 and not live.any():
                break
        z = {k: torch.stack(v).cpu().numpy() for k, v in raw.items()}
        rows = first_episodes(e, z)
        with (dest / "episodes.csv").open("w") as f:
            w = csv.writer(f)
            w.writerow(rows)
            w.writerows(zip(*rows.values()))
        k = rows["steps"][0]
        np.savez_compressed(
            dest / "lane0.npz", initial=init[0], **{k1: v[:k, 0] for k1, v in z.items()}
        )
        metrics = {k: float(v.mean()) for k, v in rows.items() if k != "lane"}
        data = dict(
            task=self.task,
            worlds=e.num_envs,
            seed=777,
            initial_hash=digest,
            physical_hash=physical_hash,
            successes=int(rows["success"].sum()),
            nonfinite_episodes=int(rows["nonfinite"].sum()),
            capacity=e.counters.numpy().tolist(),
            metrics=metrics,
        )
        (dest / "metrics.json").write_text(json.dumps(data, indent=2))
        if data["successes"] >= 205:
            np.savez_compressed(dest / "trajectory.npz", initial=init, **z)
        assert data["capacity"][1] == 0 and data["nonfinite_episodes"] == 0, data
        return data


if __name__ == "__main__":
    # python -m examples.learning.diff_mujoco_rl.port_eval_keys3 <task> <method> <checkpoint> <output dir>
    import sys
    import yaml

    _task, _method, _checkpoint, _output = sys.argv[1:5]
    _source = Path(__file__).parent / "configs" / ("lab_" + _task) / (_method + ".yaml")
    from .tasks._port_key_events import install, ORIGINAL, Keyboard

    if ORIGINAL:
        install()
    else:
        from .tasks._port_key_state import install as install_state

        install_state()
    if _method == "ppo":
        Keyboard.njmax = 512
    _runner = Evaluator(
        _task, yaml.safe_load(_source.read_text()), sm=_method == "supermimic"
    )
    print(_runner.run(Path(_checkpoint), Path(_output))["successes"])
