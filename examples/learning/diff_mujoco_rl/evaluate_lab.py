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

"""Evaluate saved policies from simulator states before automatic resets."""

from __future__ import annotations

import argparse
import os
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch
import yaml

from embodichain.learning.rl.evaluation import infer_policy_action
from embodichain.learning.rl.normalization import RunningObservationNormalizer
from embodichain.learning.rl.runtime import build_learning_policy_runtime
from examples.learning.diff_mujoco_rl import register_all_envs
from examples.learning.diff_mujoco_rl._registry import DIFF_MUJOCO_ENV_SPECS


def _episodes(task: str, z: dict[str, np.ndarray], dt: float) -> dict[str, np.ndarray]:
    x = z["state"].astype(np.float64)
    h, n = z["reward"].shape
    tick = np.arange(1, h + 1)[:, None]
    end = np.where(z["done"], tick, h).min(axis=0)
    valid = tick <= end
    lane = np.arange(n)
    duration = end * dt
    rows = dict(
        lane=lane,
        steps=end,
        elapsed_s=duration,
        episode_return=np.where(valid, z["reward"], 0.0).sum(0, dtype=np.float64),
    )
    ok = np.all(
        ~valid
        | (
            np.isfinite(x[1:]).all(-1)
            & np.isfinite(z["reward"])
            & np.isfinite(z["action"]).all(-1)
        ),
        axis=0,
    )
    rows["nonfinite"] = ~ok
    full = (end == h) & ok
    if task in ("cartpole", "cartpole_showcase", "cartpole_camera"):
        theta = abs((x[:, :, 1] + np.pi) % (2 * np.pi) - np.pi)
        pos = abs(x[:, :, 0])
        used = np.arange(h + 1)[:, None] <= end
        lost = (theta >= np.pi / 2) | (pos > 3.0)
        first = np.where(used & lost, np.arange(h + 1)[:, None], end).min(0)
        rows.update(
            max_angle_rad=np.where(used, theta, 0).max(0),
            max_position_m=np.where(used, pos, 0).max(0),
            mean_angle_rad=np.where(valid, theta[1:], 0.0).sum(0) / end,
            balanced_s=first * dt,
            success=full & ~(used & lost).any(0),
        )
    elif task == "pendulum":
        # Retain the source precision for the two wrapped angle comparisons.
        q, p, r = np.moveaxis(z["state"][1:, :, :3], 2, 0)
        upper = np.abs((p + np.pi) % (2 * np.pi) - np.pi)
        lower = np.abs((p + r + np.pi) % (2 * np.pi) - np.pi)
        upright = (upper <= np.pi / 12) & (lower <= np.pi / 12)
        failed = (np.abs(q) > 3.0) | (np.abs(p) > np.pi / 2)
        elapsed = round(5.0 / dt) - 1
        timed_out = (end == elapsed) & z["done"][end - 1, lane]
        streak = end - np.where(valid & ~upright, tick, 0).max(0)
        rows.update(
            upper_abs_rad=np.where(valid, upper, 0.0).sum(0, dtype=np.float64) / end,
            lower_abs_rad=np.where(valid, lower, 0.0).sum(0, dtype=np.float64) / end,
            upright_s=(valid & upright).sum(0) * dt,
            final_upright_s=streak * dt,
            timeout=timed_out,
            success=ok
            & timed_out
            & ~(failed & valid).any(0)
            & (streak >= round(1.0 / dt)),
        )
    elif task in ("ant", "humanoid"):
        height = 0.31 if task == "ant" else 0.8
        lowest = np.where(valid, x[1:, :, 2], np.inf).min(0)
        speed = (x[end, lane, 0] - x[0, :, 0]) / duration
        rows.update(
            min_height_m=lowest,
            forward_m_s=speed,
            alive_s=duration,
            success=full & (lowest >= height) & (speed >= 1.0),
        )
    elif task == "arl":
        pos = np.linalg.norm(x[1:, :, :3] - z["target"][None, :, :3], axis=-1)
        vel = np.linalg.norm(x[1:, :, 7:10], axis=-1)
        omega = np.linalg.norm(x[1:, :, 10:13], axis=-1)
        crash = ((x[1:, :, 2] < -3.0) & valid).any(0)
        collision = ((z["contacts"] > 0) & valid).any(0)
        last = valid & (tick > end - round(1.0 / dt))
        a, b, c = [np.where(last, v, 0.0).max(0) for v in (pos, vel, omega)]
        rows.update(
            distance_m=pos[end - 1, lane],
            speed_m_s=vel[end - 1, lane],
            omega_rad_s=omega[end - 1, lane],
            crash=crash,
            collision=collision,
            max_distance_m=a,
            max_speed_m_s=b,
            max_omega_rad_s=c,
            success=full & ~crash & ~collision & (a <= 0.2) & (b <= 0.2) & (c <= 0.5),
        )
    elif task == "arl_nav":
        pos = np.linalg.norm(x[1:, :, :3] - z["target"][None], axis=-1)
        final = pos[end - 1, lane]
        rows.update(
            distance_m=final,
            crash=(end < h) & ok,
            success=full & (final < 1.5),
        )
    elif task in ("franka", "openarm"):
        opening = x[1:, :, 9]
        # Open: three quarters of the travel, which is 0.4 m for Franka and 0.3 m for OpenArm.
        line = 0.225 if task == "openarm" else 0.30
        peak = np.where(valid, opening, 0.0).max(0)
        last = valid & (tick > end - round(1.0 / dt))
        minimum = np.where(last, opening, np.inf).min(0)
        both = z["fingers"].all(-1) & valid
        # Clamped: both pads touch the handle, one on top of the bar and one underneath.
        clamped = both & (z["hold"] > 0.5)
        crossed = np.where(valid & (opening > line), tick, h + 1).min(0)
        pulling = valid & (opening > 0.02) & (tick <= crossed)
        share = (pulling & clamped).sum(0) / np.maximum(pulling.sum(0), 1)
        first = np.where(both, tick, h + 1).min(0)
        after = (tick > first) & valid
        lost = (after & ~both).any(0)
        off = after & ~z["fingers"].any(-1)
        released = off[end - 1, lane]
        final = opening[end - 1, lane]
        rows.update(
            max_opening_m=peak,
            final_opening_m=final,
            last_second_min_m=minimum,
            opened_at_end=full & (final > line),
            held=full & (minimum > line),
            grasped=both.any(0),
            clamped_share_of_pull=share,
            opened_any_way=ok & (peak > line),
            lost_grip=lost,
            released=released,
            released_final_sum_m=np.where(released, final, 0.0),
            # Opened past the line with the handle clamped for most of the pull.
            success=ok & (peak > line) & (share >= 0.8),
        )
    else:
        raise ValueError(task)
    return rows


class LabEvaluator:
    """Replay the first episode in each held-out world with a deterministic policy."""

    def __init__(self, config: Path, worlds: int = 256, seed: int = 777) -> None:
        register_all_envs()
        cfg = yaml.safe_load(config.read_text())
        self.seed = seed
        env_name = cfg["trainer"]["learning_env"]["name"]
        self.task = DIFF_MUJOCO_ENV_SPECS[env_name][1].removeprefix("lab_")
        self.runtime = build_learning_policy_runtime(
            cfg, num_envs=worlds, device=torch.device("cuda:0")
        )
        self.env, self.policy = self.runtime.env, self.runtime.policy
        self.states: list[torch.Tensor] = []
        self.contacts: list[torch.Tensor] = []
        reward = self.env._compute_reward_and_done

        def capture(*args, **kwargs):
            state = kwargs["next_state"] if "next_state" in kwargs else args[1]
            contact = kwargs["con_out"] if "con_out" in kwargs else args[6]
            self.states.append(state.detach().clone())
            self.contacts.append((contact[:, :, 16].abs() > 0).sum(1))
            return reward(*args, **kwargs)

        self.env._compute_reward_and_done = capture

    @torch.no_grad()
    def evaluate(
        self, checkpoint: Path, output: Path, trajectory: bool = False
    ) -> dict[str, Any]:
        """Score a checkpoint and retain per-episode measurements.

        Args:
            checkpoint: Trusted local suite checkpoint.
            output: Directory for the measurements.
            trajectory: Save every action and pre-reset state.

        Returns:
            The metrics written to disk.
        """
        output.mkdir(parents=True, exist_ok=True)
        env, policy = self.env, self.policy
        payload = torch.load(checkpoint, weights_only=False, map_location="cuda:0")
        policy.load_state_dict(payload["policy"])
        policy.eval()
        transform = None
        if payload.get("observation_normalizer") is not None:
            norm = RunningObservationNormalizer(env.obs_dim, env.device)
            norm.load_state_dict(payload["observation_normalizer"])
            transform = norm.normalize
        if self.task == "arl_nav":
            # Score every checkpoint at one obstacle density.
            env.fixed_level = int(os.environ.get("NAV_EVAL_LEVEL", "0"))
        torch.manual_seed(self.seed)
        obs, _ = env.reset(seed=self.seed)
        self.states.clear()
        self.contacts.clear()
        self.states.append(env._phys_state.clone())
        z = {}
        if self.task in ("arl", "arl_nav"):
            z["target"] = env.target.detach().cpu().numpy().copy()
        if self.task == "arl_nav":
            z["box_pos"] = env._box_pos.cpu().numpy().copy()
            z["box_rot"] = env._box_rot.cpu().numpy().copy()
            z["box_on"] = env._box_on.cpu().numpy().copy()
            z["box_half"] = env._half.cpu().numpy().copy()
        if self.task in ("franka", "openarm"):
            import warp as wp

            z["friction"] = env.friction.detach().cpu().numpy().copy()
            pads = [env.mj_model.geom(k + "_finger_pad").id for k in ("left", "right")]
            handles = [env.mj_model.geom(env._handle + str(i)).id for i in range(3)]
            fingers, holds = [], []
        rewards, actions, dones = [], [], []
        for _ in range(env.max_episode_steps):
            a = infer_policy_action(
                policy,
                obs,
                device=env.device,
                num_envs=env.num_envs,
                observation_transform=transform,
            )
            obs, r, term, trunc, step_info = env.step(a)
            if self.task in ("franka", "openarm"):
                holds.append(step_info["metrics"]["hold"])
                d = env.solver.mujoco_solver.mjw_data
                g = wp.to_torch(d.contact.geom)
                ids = wp.to_torch(d.contact.worldid)
                active = (
                    torch.arange(len(ids), device=env.device) < wp.to_torch(d.nacon)[0]
                ) & (wp.to_torch(d.contact.dist) <= 0.0)
                i, j = g.unbind(1)

                def handle(k):
                    return (k == handles[0]) | (k == handles[1]) | (k == handles[2])

                seen = []
                for pad in pads:
                    pair = active & (
                        ((i == pad) & handle(j)) | ((j == pad) & handle(i))
                    )
                    counts = torch.zeros(
                        env.num_envs, device=env.device, dtype=torch.int32
                    )
                    counts.scatter_add_(
                        0, ids.long().clamp(0, env.num_envs - 1), pair.int()
                    )
                    seen.append(counts > 0)
                fingers.append(torch.stack(seen, 1))
            rewards.append(r)
            actions.append(a)
            dones.append(term | trunc)
        for key, arr in (
            ("state", self.states),
            ("contacts", self.contacts),
            ("action", actions),
            ("reward", rewards),
            ("done", dones),
        ):
            z[key] = torch.stack(arr).cpu().numpy()
        self.states.clear()
        self.contacts.clear()
        assert len(z["state"]) == env.max_episode_steps + 1
        dt = env.dt * env.control_substeps
        if self.task in ("franka", "openarm"):
            z["fingers"] = torch.stack(fingers).cpu().numpy()
            z["hold"] = torch.stack(holds).cpu().numpy()
            np.savez_compressed(
                output / "drawer.npz",
                opening=z["state"][1:, :, 9],
                fingers=z["fingers"],
                hold=z["hold"],
                friction=z["friction"],
            )
        rows = _episodes(self.task, z, dt)
        with (output / "episodes.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(rows.keys())
            writer.writerows(zip(*rows.values()))
        if trajectory:
            np.savez_compressed(output / "trajectory.npz", **z)
            mujoco.mj_saveModel(env.mj_model, str(output / "model.mjb"), None)
        avg = {k: float(np.mean(v)) for k, v in rows.items() if k != "lane"}
        data = dict(
            task=self.task,
            checkpoint=str(checkpoint),
            sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            seed=self.seed,
            worlds=env.num_envs,
            dt=dt,
            initial_hash=hashlib.sha256(z["state"][0].tobytes()).hexdigest(),
            successes=int(rows["success"].sum()),
            nonfinite_episodes=int(rows["nonfinite"].sum()),
            metrics=avg,
        )
        if self.task in ("franka", "openarm"):
            data["friction_hash"] = hashlib.sha256(z["friction"].tobytes()).hexdigest()
            data["grip"] = {
                "lost_given_grasp": (
                    float(rows["lost_grip"].sum() / rows["grasped"].sum())
                    if rows["grasped"].any()
                    else None
                ),
                "opening_after_release_m": (
                    float(rows["final_opening_m"][rows["released"]].mean())
                    if rows["released"].any()
                    else None
                ),
            }
        (output / "metrics.json").write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n"
        )
        return data

    def close(self) -> None:
        """Release the policy runtime."""
        self.runtime.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--worlds", type=int, default=256)
    args = parser.parse_args()
    runner = LabEvaluator(args.config, args.worlds, args.seed)
    try:
        print(runner.evaluate(args.checkpoint, args.output, True))
    finally:
        runner.close()
