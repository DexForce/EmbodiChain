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
"""First-episode, physical-state evaluation for the three Lab dexterity tasks."""

from __future__ import annotations


from pathlib import Path
import argparse, csv, hashlib, json
import numpy as np
from scipy.spatial import ConvexHull
import torch
import mujoco as mj
import warp as wp
import yaml
from embodichain.learning.rl.evaluation import infer_policy_action
from embodichain.learning.rl.normalization import RunningObservationNormalizer
from embodichain.learning.rl.runtime import build_learning_policy_runtime
from . import register_all_envs
from ._registry import DIFF_MUJOCO_ENV_SPECS


def palm_hull(m):
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    g = m.geom("c1").id
    a = m.geom_dataid[g]
    i = m.mesh_vertadr[a]
    verts = (
        m.mesh_vert[i : i + m.mesh_vertnum[a]] @ d.geom_xmat[g].reshape(3, 3).T
        + d.geom_xpos[g]
    )
    return ConvexHull(verts[:, :2]).equations, verts.mean(0)[2]


def episodes(task, z):
    h, n = z["reward"].shape
    tick = np.arange(1, h + 1)[:, None]
    end = np.where(z["done"], tick, h).min(0)
    valid = tick <= end
    x = z["state"][1:].astype(float)
    bad = ((~np.isfinite(x).all(2) | ~np.isfinite(z["reward"])) & valid).any(0)
    # State is [qpos, qvel]. The free joint ends qpos.
    j = 16 if task == "allegro_approx" else 23
    assert x.shape[-1] == 2 * j + 13
    obj = x[..., j : j + 3]
    q = x[..., j + 3 : j + 7]
    goal = z["goal"]
    distance = np.linalg.norm(obj - goal[..., :3], axis=-1)
    dot = np.abs(np.sum(q * goal[..., 3:], -1)) / (
        np.linalg.norm(q, axis=-1) * np.linalg.norm(goal[..., 3:], axis=-1)
    ).clip(1e-12)
    err = 2 * np.arccos(np.clip(dot, 0, 1))
    last = (end - 1, np.arange(n))
    out = dict(
        lane=np.arange(n),
        steps=end,
        elapsed_s=end / 30,
        nonfinite=bad,
        episode_return=np.where(valid, z["reward"], 0.0).sum(0),
        final_distance_m=distance[last],
        final_angle_rad=err[last],
    )
    if task == "allegro_approx":
        drop = ((distance > 0.24) & valid).any(0)
        hit = (err < 0.2) & valid & ~z["done"]
        count = hit.sum(0)
        ok = (count >= 3) & ~drop & ~bad
        plane = z["palm_plane"]
        above = (obj[:, :, 2] > z["palm_z"]) & (
            (obj[:, :, :2] @ plane[:, :2].T + plane[:, 2]) <= 1e-7
        ).all(2)
        after = np.maximum.accumulate(z["touch"], 0) & valid
        expected = after.any(0) & (above | ~after).all(0)
        out.update(goals=count, dropped=drop, palm_side=expected)
    else:
        fingers = z["force"] > 0.01
        grip = fingers[:, :, 3] & fingers[:, :, :3].any(2)
        hit = (distance < 0.05) & grip & valid
        if task == "kuka_reorient_approx":
            hit &= err < 0.5
        ok = hit.any(0) & ~bad
        first = np.where(hit, tick, h + 1).min(0)
        # Use the actual bottom of the oriented mesh in each pre-reset frame.
        lower = z["bottom"]
        table = (lower <= 0.255 + 1e-4) & valid
        departure = np.where(table & (tick < first), tick, 0).max(0)
        lift = (tick > departure) & (tick <= first) & valid
        seen = (departure > 0) | z["on_table0"]
        expected = seen & lift.any(0) & ((fingers.sum(2) >= 2) | ~lift).all(0)
        out.update(
            shape=z["shape"],
            table_observed=seen,
            table_lift=seen & ok,
            dual_fingers=expected,
            max_height_m=np.where(valid, obj[..., 2], -np.inf).max(0),
            abnormal=(z["abnormal"] & valid).any(0),
        )
    first = np.where(hit, tick, h + 1).min(0)
    out.update(
        first_hit_s=np.where(first <= h, first / 30, -1.0),
        success=ok,
        intended=ok & expected,
    )
    return out


class DexEvaluator:
    def __init__(self, config, worlds=256, seed=777):
        register_all_envs()
        cfg = yaml.safe_load(Path(config).read_text())
        # Policies trained through the adjoint are scored in the forward environment.
        spec = cfg["trainer"]["learning_env"]
        if spec["name"].endswith("Grad-v1"):
            spec["name"] = spec["name"].replace("Grad-v1", "-v1")
            spec["cfg"]["precision_mode"] = "fp32"
        self.task = DIFF_MUJOCO_ENV_SPECS[spec["name"]][1][4:]
        self.seed = seed
        self.runtime = build_learning_policy_runtime(
            cfg, num_envs=worlds, device=torch.device("cuda:0")
        )
        self.env, self.policy = self.runtime.env, self.runtime.policy
        self.env.record = True
        self.env.evaluating = True

    @torch.no_grad()
    def evaluate(self, checkpoint, output, trajectory=False):
        output = Path(output)
        output.mkdir(exist_ok=True, parents=True)
        e = self.env
        ck = torch.load(checkpoint, weights_only=False, map_location=e.device)
        self.policy.load_state_dict(ck["policy"])
        self.policy.eval()
        transform = None
        if ck.get("observation_normalizer") is not None:
            norm = RunningObservationNormalizer(e.obs_dim, e.device)
            norm.load_state_dict(ck["observation_normalizer"])
            transform = norm.normalize
        torch.manual_seed(self.seed)
        obs, _ = e.reset(seed=self.seed)
        hand = self.task == "allegro_approx"
        z = {}
        if hand:
            z["palm_plane"], z["palm_z"] = palm_hull(e.mj_model)
        else:
            z["shape"] = e.shape_id.cpu().numpy()
            z["on_table0"] = (e.bottom() <= 0.2551).cpu().numpy()
        for k in ("body_mass", "geom_friction", "actuator_gainprm", "actuator_biasprm"):
            z[k] = e._fields[k].cpu().numpy().copy()
        if not hand:
            z["dof_armature"] = e._fields["dof_armature"].cpu().numpy().copy()
            z["gravity"] = e.gravity.cpu().numpy().copy()
        raw = {"state": [e._phys_state]}
        for _ in range(e.max_episode_steps):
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
                done=t | tr,
                terminated=t,
                goal=info["goal"],
            )
            if hand:
                frame["goal"] = torch.cat([e.anchor, frame["goal"]], 1)
                d = e.d
                c = int(d.nacon.numpy()[0])
                geom = wp.to_torch(d.contact.geom)[:c]
                obj = e.mj_model.geom("object").id
                mask = (geom == obj).any(1) & (
                    geom != e.mj_model.geom("ground").id
                ).all(1)
                w = wp.to_torch(d.contact.worldid)[:c].long()
                frame["touch"] = (
                    torch.zeros_like(t, dtype=torch.int32).scatter_add_(
                        0, w, mask.int()
                    )
                    > 0
                )
            else:
                for k in ("force", "abnormal", "bottom"):
                    frame[k] = info[k]
            for k, v in frame.items():
                raw.setdefault(k, []).append(v.detach().clone())
        for k, values in raw.items():
            z[k] = torch.stack(values).cpu().numpy()
        rows = episodes(self.task, z)
        with (output / "episodes.csv").open("w") as f:
            w = csv.writer(f)
            w.writerow(rows)
            w.writerows(zip(*rows.values()))
        if trajectory:
            np.savez_compressed(output / "trajectory.npz", **z)
        stats = e.counters.numpy().tolist()
        data = dict(
            task=self.task,
            seed=self.seed,
            worlds=e.num_envs,
            dt=1 / 30,
            checkpoint=str(checkpoint),
            sha256=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
            initial_hash=hashlib.sha256(z["state"][0].tobytes()).hexdigest(),
            parameters_hash=hashlib.sha256(z["body_mass"].tobytes()).hexdigest(),
            max_rows=stats[0],
            overflow=stats[1],
            max_total_contacts=stats[2],
            successes=int(rows["success"].sum()),
            intended=int(rows["intended"].sum()),
            nonfinite_episodes=int(rows["nonfinite"].sum()),
            metrics={
                k: float(np.mean(v))
                for k, v in rows.items()
                if k not in ("lane", "shape")
            },
        )
        (output / "metrics.json").write_text(json.dumps(data, indent=2))
        assert not stats[1] and not data["nonfinite_episodes"]
        return data

    def close(self):
        self.runtime.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("config", "checkpoint", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    ev = DexEvaluator(args.config)
    print(ev.evaluate(args.checkpoint, args.output, True))
    ev.close()
