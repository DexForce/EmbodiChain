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
"""Cross-Engine Physical Fidelity Evaluator: DexSim vs Official Isaac Lab v3.0.0 (Metric #6).

Two-stage standalone CLI so each simulator runs in its native Python environment:
  Stage 1 (``--stage dexsim``, inside DexSim/EmbodiChain container):
    - Evaluates a portable checkpoint on 256 held-out DexSim scenes
    - Exports pure-PyTorch actor weights + normalizer + 50-step open-loop action/state bundle
  Stage 2 (``--stage isaaclab``, inside local IsaacLab-3.0-EA ``.venv/bin/python``):
    - Loads the official Isaac Lab v3.0.0 velocity env (Newton/MJWarp backend)
    - Reconstructs the exact policy with automatic joint-name permutation
    - Evaluates closed-loop 256-scene success & error metrics + 50-step open-loop replay drift
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


def _extract_pure_actor(
    policy: nn.Module, obs_norm: Any, ckpt: dict[str, Any]
) -> dict[str, Any]:
    """Extract pure-PyTorch Sequential actor weights & normalization stats."""
    if hasattr(policy, "net") and isinstance(policy.net, nn.Sequential):
        seq = policy.net
    elif hasattr(policy, "actor") and isinstance(policy.actor, nn.Sequential):
        seq = policy.actor
    else:
        raise TypeError(f"Cannot extract Sequential actor from {type(policy).__name__}")

    mean = None
    std = None
    if obs_norm is not None:
        mean = obs_norm.mean.detach().cpu()
        std = obs_norm.std.detach().cpu()
    elif hasattr(policy, "obs_norm") and hasattr(policy.obs_norm, "mean"):
        mean = policy.obs_norm.mean.detach().cpu()
        std = policy.obs_norm.std().detach().cpu()
    elif getattr(policy, "actor_obs_normalizer", None) is not None:
        an = policy.actor_obs_normalizer
        if hasattr(an, "mean") and hasattr(an, "scale"):
            mean = an.mean.detach().cpu().reshape(-1)
            std = an.scale.detach().cpu().reshape(-1)
        elif hasattr(an, "mean") and hasattr(an, "var"):
            mean = an.mean.detach().cpu().reshape(-1)
            std = torch.sqrt(an.var.detach().cpu().reshape(-1) + 1e-8)

    return {
        "obs_dim": int(ckpt["obs_dim"]),
        "action_dim": int(ckpt["action_dim"]),
        "hidden": list(ckpt["policy_hidden"]),
        "action_scale": float(ckpt["action_scale"]),
        "action_clip": float(ckpt["action_clip"]),
        "action_tanh_bound": ckpt.get(
            "action_tanh_bound", getattr(policy, "action_tanh_bound", None)
        ),
        "actor_state_dict": {k: v.detach().cpu() for k, v in seq.state_dict().items()},
        "norm_mean": mean,
        "norm_std": std,
    }


def _build_pure_actor(
    spec: dict[str, Any], device: torch.device
) -> tuple[nn.Sequential, torch.Tensor | None, torch.Tensor | None]:
    layers: list[nn.Module] = []
    d = int(spec["obs_dim"])
    for h in spec["hidden"]:
        layers.append(nn.Linear(d, int(h)))
        layers.append(nn.ELU())
        d = int(h)
    layers.append(nn.Linear(d, int(spec["action_dim"])))
    net = nn.Sequential(*layers).to(device)
    net.load_state_dict(spec["actor_state_dict"])
    net.eval()
    mean = spec["norm_mean"].to(device) if spec["norm_mean"] is not None else None
    std = spec["norm_std"].to(device) if spec["norm_std"] is not None else None
    return net, mean, std


def run_stage_dexsim(args: argparse.Namespace) -> None:
    from .bench_robustness import load_portable_policy
    from .env import IsaacVelocityDiffEnv
    from .metrics import evaluate_velocity_policy

    dev = torch.device(args.device)
    ckpt_path = Path(args.checkpoint)
    ckpt, policy, obs_norm = load_portable_policy(ckpt_path, dev)
    task_id = str(ckpt["task_id"])

    env = IsaacVelocityDiffEnv(
        task_id,
        num_envs=min(args.num_scenes, args.batch_size),
        precision_mode="fp32",
        device=dev,
        seed=args.eval_seed,
        enable_dr=True,
        enable_obs_noise=False,
        enable_push=False,
        enable_physics_dr=False,
        eval_mode=True,
    )
    try:
        dex_metrics = evaluate_velocity_policy(
            env,
            policy,
            obs_normalizer=obs_norm,
            num_scenes=args.num_scenes,
            eval_seed=args.eval_seed,
        )

        # Record N_open trajectories of open_steps (50 steps = 1.0s) for open-loop replay
        n_open = min(int(args.open_loop_envs), env.num_envs)
        open_steps = int(args.open_loop_steps)
        obs, _ = env.reset(seed=args.eval_seed)
        st0 = env._phys_state[:n_open].detach().cpu().clone()
        cmd0 = env._vel_cmd[:n_open].detach().cpu().clone()

        act_seq: list[torch.Tensor] = []
        rpos_seq: list[torch.Tensor] = []
        rquat_seq: list[torch.Tensor] = []
        jpos_seq: list[torch.Tensor] = []
        alive_ol_seq: list[torch.Tensor] = []
        alive_ol = torch.ones(n_open, dtype=torch.bool, device=dev)
        with torch.no_grad():
            from tensordict import TensorDict

            for _ in range(open_steps):
                obs_in = obs_norm.normalize(obs) if obs_norm is not None else obs
                td = TensorDict({"obs": obs_in}, batch_size=[env.num_envs], device=dev)
                act = policy.get_action(td, deterministic=True)["action"].clamp(
                    -float(env.spec.action_clip), float(env.spec.action_clip)
                )
                act_seq.append(act[:n_open].cpu())
                obs, _, term, trunc, _ = env.step(act)
                alive_ol = alive_ol & (~(term[:n_open] | trunc[:n_open]))
                alive_ol_seq.append(alive_ol.cpu().clone())
                st = env._phys_state[:n_open].detach().cpu()
                rpos_seq.append(st[:, env._root_qadr : env._root_qadr + 3])
                rquat_seq.append(st[:, env._root_qadr + 3 : env._root_qadr + 7])
                jpos_seq.append(st[:, env._act_qadr.cpu()])

        bundle = {
            "checkpoint": str(ckpt_path),
            "task_id": task_id,
            "isaac_env_id": env.spec.isaac_env_id,
            "asset_relpath": env.spec.asset_relpath,
            "method": ckpt["method"],
            "seed": ckpt["seed"],
            "env_steps": ckpt["env_steps"],
            "is_rough": bool(env.is_rough),
            "yaw_frame": bool(env.spec.rewards.track_lin_vel_yaw_frame),
            "world_w": bool(env.spec.rewards.track_ang_vel_world_frame),
            "vel_xy_success_th": float(env.spec.vel_xy_success_th),
            "vel_yaw_success_th": float(env.spec.vel_yaw_success_th),
            "joint_names": list(env.joint_names),
            "default_joint_pos": env._q_default.detach().cpu().tolist(),
            "root_qadr": int(env._root_qadr),
            "root_dadr": int(env._root_dadr),
            "act_qadr": env._act_qadr.cpu().tolist(),
            "act_dadr": env._act_dadr.cpu().tolist(),
            "nq": int(env.nq),
            "pure_actor": _extract_pure_actor(policy, obs_norm, ckpt),
            "dexsim_closed_loop": dex_metrics,
            "open_loop": {
                "n_envs": n_open,
                "steps": open_steps,
                "step_dt": float(env.step_dt),
                "init_state": st0,
                "init_cmd": cmd0,
                "actions": torch.stack(act_seq, dim=0),
                "root_pos": torch.stack(rpos_seq, dim=0),
                "root_quat_wxyz": torch.stack(rquat_seq, dim=0),
                "joint_pos": torch.stack(jpos_seq, dim=0),
                "alive_mask": torch.stack(alive_ol_seq, dim=0),
            },
        }
        bundle_path = Path(args.bundle)
        bundle_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(bundle, bundle_path)
        print(
            f"[FIDELITY-DEXSIM][{task_id}][{ckpt['method']} s={ckpt['seed']}] "
            f"succ={dex_metrics['eval_success']*100:.1f}% surv={dex_metrics['eval_survival_rate']*100:.1f}% "
            f"-> saved {bundle_path}",
            flush=True,
        )
    finally:
        env.close()


def run_stage_isaaclab(args: argparse.Namespace) -> None:
    """Run closed-loop 256-scene & open-loop replay inside official Isaac Lab v3.0.0-GA."""
    if not args.out:
        raise ValueError("--out is required for --stage isaaclab")

    import warp as wp

    wp.config.enable_backward = False

    import gymnasium as gym
    from isaaclab.app import add_launcher_args, launch_simulation
    import isaaclab_tasks  # noqa: F401
    from isaaclab_tasks.utils import parse_env_cfg

    bundle_path = Path(args.bundle)
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
    env_id = str(args.isaac_env_id or bundle["isaac_env_id"])
    dev = torch.device(args.device)

    launcher_parser = argparse.ArgumentParser()
    add_launcher_args(launcher_parser)
    launcher_parser.set_defaults(
        device=str(dev), visualizer=None, visualizer_explicit=True
    )
    launcher_args = launcher_parser.parse_args([])

    env_cfg = parse_env_cfg(
        env_id,
        device=str(dev),
        num_envs=int(args.num_scenes),
        overrides=["physics=newton_mjwarp"],
    )
    if hasattr(env_cfg.sim.physics, "deterministic_mode"):
        env_cfg.sim.physics.deterministic_mode = "not_guaranteed"
    orig_ep_len_s = float(getattr(env_cfg, "episode_length_s", 20.0))
    orig_max_ep_steps = int(
        round(orig_ep_len_s / (float(env_cfg.sim.dt) * int(env_cfg.decimation)))
    )
    # Disable remote S3 visual assets & noise/push/DR for clean offline fidelity eval
    if hasattr(env_cfg, "scene"):
        if hasattr(env_cfg.scene, "sky_light"):
            env_cfg.scene.sky_light = None
        if hasattr(env_cfg.scene, "terrain") and env_cfg.scene.terrain is not None:
            env_cfg.scene.terrain.visual_material = None
        if (
            args.local_usd
            and hasattr(env_cfg.scene, "robot")
            and hasattr(env_cfg.scene.robot, "spawn")
        ):
            env_cfg.scene.robot.spawn.usd_path = str(args.local_usd)
            is_embodichain_usd = str(args.local_usd).endswith(".usda")
            if (
                is_embodichain_usd
                and hasattr(env_cfg.scene, "contact_forces")
                and env_cfg.scene.contact_forces is not None
            ):
                env_cfg.scene.contact_forces.prim_path = "{ENV_REGEX_NS}/Robot/.*"
            # Remap body/joint regexes ONLY when evaluating EmbodiChain .usda assets inside Isaac Lab
            if is_embodichain_usd and bundle["task_id"] in (
                "go2_flat",
                "go2_flat_implicit",
                "go2_rough",
                "go2_rough_implicit",
            ):
                if hasattr(env_cfg, "terminations") and hasattr(
                    env_cfg.terminations, "base_contact"
                ):
                    env_cfg.terminations.base_contact.params[
                        "sensor_cfg"
                    ].body_names = "base_link"
                if hasattr(env_cfg, "rewards") and hasattr(
                    env_cfg.rewards, "feet_air_time"
                ):
                    env_cfg.rewards.feet_air_time.params["sensor_cfg"].body_names = (
                        ".*_calf"
                    )
                if hasattr(env_cfg, "events"):
                    for ev_name in (
                        "add_base_mass",
                        "base_com",
                        "base_external_force_torque",
                    ):
                        ev_term = getattr(env_cfg.events, ev_name, None)
                        if ev_term is not None and "asset_cfg" in ev_term.params:
                            ev_term.params["asset_cfg"].body_names = "base_link"
            elif is_embodichain_usd and bundle["task_id"] in ("h1_flat", "h1_rough"):

                def _h1_jpat(pat: str) -> str:
                    if pat.endswith(".*") or pat.endswith("_joint"):
                        return pat
                    return f"{pat}(_joint)?"

                rob = env_cfg.scene.robot
                if hasattr(rob, "init_state") and isinstance(
                    rob.init_state.joint_pos, dict
                ):
                    rob.init_state.joint_pos = {
                        _h1_jpat(k): v for k, v in rob.init_state.joint_pos.items()
                    }
                if hasattr(rob, "actuators") and isinstance(rob.actuators, dict):
                    for act_cfg in rob.actuators.values():
                        if isinstance(getattr(act_cfg, "joint_names_expr", None), list):
                            act_cfg.joint_names_expr = [
                                _h1_jpat(x) for x in act_cfg.joint_names_expr
                            ]
                        for attr in (
                            "stiffness",
                            "damping",
                            "armature",
                            "effort_limit",
                            "effort_limit_sim",
                        ):
                            val = getattr(act_cfg, attr, None)
                            if isinstance(val, dict):
                                setattr(
                                    act_cfg,
                                    attr,
                                    {_h1_jpat(k): v for k, v in val.items()},
                                )
                if hasattr(env_cfg, "rewards"):
                    for rname in (
                        "dof_pos_limits",
                        "joint_deviation_hip",
                        "joint_deviation_arms",
                        "joint_deviation_torso",
                    ):
                        rterm = getattr(env_cfg.rewards, rname, None)
                        if rterm is not None and "asset_cfg" in rterm.params:
                            jn = rterm.params["asset_cfg"].joint_names
                            if isinstance(jn, str):
                                rterm.params["asset_cfg"].joint_names = _h1_jpat(jn)
                            elif isinstance(jn, list):
                                rterm.params["asset_cfg"].joint_names = [
                                    _h1_jpat(x) for x in jn
                                ]
            elif bundle["task_id"] in ("go1_flat", "anymal_c_flat"):
                from isaaclab.actuators import ImplicitActuatorCfg

                rob = env_cfg.scene.robot
                if bundle["task_id"] == "go1_flat":
                    rob.actuators = {
                        "base_legs": ImplicitActuatorCfg(
                            joint_names_expr=[
                                ".*_hip_joint",
                                ".*_thigh_joint",
                                ".*_calf_joint",
                            ],
                            stiffness={
                                ".*_hip_joint": 20.0,
                                ".*_thigh_joint": 20.0,
                                ".*_calf_joint": 25.0,
                            },
                            damping={
                                ".*_hip_joint": 0.8,
                                ".*_thigh_joint": 0.8,
                                ".*_calf_joint": 1.0,
                            },
                            armature=0.01,
                            effort_limit_sim={
                                ".*_hip_joint": 23.7,
                                ".*_thigh_joint": 23.7,
                                ".*_calf_joint": 35.55,
                            },
                        )
                    }
                elif bundle["task_id"] == "anymal_c_flat":
                    rob.actuators = {
                        "legs": ImplicitActuatorCfg(
                            joint_names_expr=[".*HAA", ".*HFE", ".*KFE"],
                            stiffness=40.0,
                            damping=5.0,
                            armature=0.01,
                            effort_limit_sim=80.0,
                        )
                    }
    if getattr(args, "local_actnet", None) and hasattr(env_cfg, "scene"):
        for act_cfg in getattr(env_cfg.scene.robot, "actuators", {}).values():
            if hasattr(act_cfg, "network_file") and act_cfg.network_file:
                act_cfg.network_file = str(args.local_actnet)
    if getattr(args, "matched_implicit_pd", False) and hasattr(env_cfg, "scene"):
        from isaaclab.actuators import ImplicitActuatorCfg

        if bundle["task_id"] in (
            "go2_flat",
            "go2_flat_implicit",
            "go2_rough",
            "go2_rough_implicit",
        ):
            env_cfg.scene.robot.actuators = {
                "base_legs": ImplicitActuatorCfg(
                    joint_names_expr=[
                        ".*_hip_joint",
                        ".*_thigh_joint",
                        ".*_calf_joint",
                    ],
                    stiffness=25.0,
                    damping=0.5,
                    armature=0.02,
                    effort_limit_sim={
                        ".*_hip_joint": 23.7,
                        ".*_thigh_joint": 23.7,
                        ".*_calf_joint": 45.43,
                    },
                )
            }
    if hasattr(env_cfg, "events"):
        for ev_name in (
            "push_robot",
            "add_base_mass",
            "base_com",
            "physics_material",
            "base_external_force_torque",
        ):
            if hasattr(env_cfg.events, ev_name):
                setattr(env_cfg.events, ev_name, None)
    if hasattr(env_cfg, "curriculum") and env_cfg.curriculum is not None:
        if hasattr(env_cfg.curriculum, "terrain_levels"):
            env_cfg.curriculum.terrain_levels = None
    if hasattr(env_cfg, "observations") and hasattr(env_cfg.observations, "policy"):
        env_cfg.observations.policy.enable_corruption = False
    # Prevent timeout auto-reset at step H-1 so final eval frame is strictly pre-reset
    env_cfg.episode_length_s = max(orig_ep_len_s * 5.0, 100.0)

    with launch_simulation(env_cfg, launcher_args):
        _run_isaaclab_body(args, bundle, env_id, env_cfg, dev, orig_max_ep_steps)


def _run_isaaclab_body(
    args: argparse.Namespace,
    bundle: dict[str, Any],
    env_id: str,
    env_cfg: Any,
    dev: torch.device,
    eval_horizon: int,
) -> None:
    import gymnasium as gym

    env = gym.make(env_id, cfg=env_cfg)
    unwrapped = env.unwrapped
    robot = unwrapped.scene["robot"]
    il_jnames = list(robot.joint_names)
    dex_jnames = list(bundle["joint_names"])

    # Verify joint correspondence & build permutation maps (support optional "_joint" suffix parity, e.g. Unitree H1)
    def _canon_jname(name: str) -> str:
        return name[:-6] if name.endswith("_joint") else name

    if set(il_jnames) == set(dex_jnames):
        il_idx_for_dex = torch.tensor(
            [il_jnames.index(n) for n in dex_jnames], dtype=torch.long, device=dev
        )
        dex_idx_for_il = torch.tensor(
            [dex_jnames.index(n) for n in il_jnames], dtype=torch.long, device=dev
        )
    else:
        il_canon = [_canon_jname(n) for n in il_jnames]
        dex_canon = [_canon_jname(n) for n in dex_jnames]
        if len(set(il_canon)) == len(il_jnames) and set(il_canon) == set(dex_canon):
            il_idx_for_dex = torch.tensor(
                [il_canon.index(c) for c in dex_canon], dtype=torch.long, device=dev
            )
            dex_idx_for_il = torch.tensor(
                [dex_canon.index(c) for c in il_canon], dtype=torch.long, device=dev
            )
        else:
            env.close()
            out = {
                "task": bundle["task_id"],
                "isaac_env_id": env_id,
                "method": bundle["method"],
                "seed": bundle["seed"],
                "compatible_joints": False,
                "dex_only_joints": sorted(set(dex_jnames) - set(il_jnames)),
                "isaaclab_only_joints": sorted(set(il_jnames) - set(dex_jnames)),
                "dexsim_closed_loop": bundle["dexsim_closed_loop"],
                "note": "Robot asset joint topology differs between EmbodiChain asset and Isaac Lab official asset; fidelity replay requires matched asset topology.",
            }
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
            print(
                f"[FIDELITY-ISAACLAB] Joint mismatch ({len(dex_jnames)} vs {len(il_jnames)}); wrote note to {args.out}"
            )
            return
    N = len(dex_jnames)
    actor, norm_mean, norm_std = _build_pure_actor(bundle["pure_actor"], dev)
    act_clip = float(bundle["pure_actor"]["action_clip"])
    act_tanh_bound = bundle["pure_actor"].get("action_tanh_bound")
    dex_def_q = torch.tensor(
        bundle["default_joint_pos"], dtype=torch.float32, device=dev
    )

    def _perm_obs_il_to_dex(il_obs: torch.Tensor) -> torch.Tensor:
        # Isaac Lab obs layout: [lin_vel(3), ang_vel(3), proj_grav(3), cmd(3), q_rel(N), qd(N), prev_act(N), (optional height_scan)]
        head = il_obs[:, :12]
        q_rel = il_obs[:, 12 : 12 + N][:, il_idx_for_dex]
        qd = il_obs[:, 12 + N : 12 + 2 * N][:, il_idx_for_dex]
        pa = il_obs[:, 12 + 2 * N : 12 + 3 * N][:, il_idx_for_dex]
        parts = [head, q_rel, qd, pa]
        if il_obs.shape[1] > 12 + 3 * N:
            parts.append(il_obs[:, 12 + 3 * N :])
        return torch.cat(parts, dim=-1)

    yaw_frame = bool(bundle.get("yaw_frame", False))
    world_w = bool(bundle.get("world_w", False))

    try:
        # 1. Closed-loop 256-scene evaluation in Isaac Lab v3.0.0-GA
        # Stratify rough terrain across all rows x cols before reset
        terrain = getattr(unwrapped.scene, "terrain", None)
        if (
            terrain is not None
            and getattr(terrain, "terrain_origins", None) is not None
        ):
            n_rows, n_cols = int(terrain.terrain_origins.shape[0]), int(
                terrain.terrain_origins.shape[1]
            )
            idx_t = torch.arange(int(args.num_scenes), dtype=torch.long, device=dev)
            terrain.terrain_levels[: len(idx_t)] = idx_t % n_rows
            terrain.terrain_types[: len(idx_t)] = (idx_t // n_rows) % n_cols
            terrain.env_origins[: len(idx_t)] = terrain.terrain_origins[
                terrain.terrain_levels[: len(idx_t)],
                terrain.terrain_types[: len(idx_t)],
            ]

        obs_dict, _ = env.reset(seed=int(args.eval_seed))
        obs_il = obs_dict["policy"]
        B = obs_il.shape[0]
        H = int(eval_horizon)
        alive = torch.ones(B, dtype=torch.bool, device=dev)
        survived = torch.ones(B, dtype=torch.bool, device=dev)
        surv_steps = torch.zeros(B, dtype=torch.float32, device=dev)
        vel_steps = torch.zeros(B, dtype=torch.float32, device=dev)
        ep_ret = torch.zeros(B, dtype=torch.float32, device=dev)
        sum_xy = torch.zeros(B, dtype=torch.float32, device=dev)
        sum_yaw = torch.zeros(B, dtype=torch.float32, device=dev)

        with torch.no_grad():
            for _ in range(H):
                cmd_pre = unwrapped.command_manager.get_command("base_velocity").clone()
                obs_dex = _perm_obs_il_to_dex(obs_il)
                if norm_mean is not None and norm_std is not None:
                    obs_dex = (obs_dex - norm_mean) / norm_std
                if act_tanh_bound is not None:
                    act_dex = (
                        float(act_tanh_bound)
                        * torch.tanh(actor(obs_dex.clamp(-10.0, 10.0)))
                    ).clamp(-act_clip, act_clip)
                else:
                    act_dex = actor(obs_dex).clamp(-act_clip, act_clip)
                act_il = act_dex[:, dex_idx_for_il]
                obs_dict, rew, term, trunc, _ = env.step(act_il)
                obs_il = obs_dict["policy"]

                if hasattr(unwrapped, "termination_manager") and hasattr(
                    unwrapped.termination_manager, "terminated"
                ):
                    term_b = unwrapped.termination_manager.terminated.bool()
                else:
                    term_b = term.bool()
                state_valid = alive & (~term_b)

                if yaw_frame:
                    from isaaclab.utils.math import quat_apply_inverse, yaw_quat

                    q_w = robot.data.root_quat_w
                    q_w_t = q_w.torch if hasattr(q_w, "torch") else q_w
                    v_w = robot.data.root_lin_vel_w
                    v_w_t = (v_w.torch if hasattr(v_w, "torch") else v_w)[:, :3]
                    lin_v = quat_apply_inverse(yaw_quat(q_w_t), v_w_t)[:, :2]
                else:
                    vb = robot.data.root_lin_vel_b
                    lin_v = (vb.torch if hasattr(vb, "torch") else vb)[:, :2]
                w_src = (
                    robot.data.root_ang_vel_w if world_w else robot.data.root_ang_vel_b
                )
                ang_v = (w_src.torch if hasattr(w_src, "torch") else w_src)[:, 2]
                exy = torch.linalg.norm(cmd_pre[:, :2] - lin_v, dim=-1)
                eyaw = torch.abs(cmd_pre[:, 2] - ang_v)

                ep_ret += torch.where(alive, rew, torch.zeros_like(rew))
                surv_steps += alive.float()
                vel_steps += state_valid.float()
                sum_xy += torch.where(state_valid, exy, torch.zeros_like(exy))
                sum_yaw += torch.where(state_valid, eyaw, torch.zeros_like(eyaw))
                survived &= ~(alive & term_b)
                alive &= ~(term_b | trunc.bool())
                if not bool(alive.any()):
                    break

        denom = vel_steps.clamp_min(1.0)
        m_xy = sum_xy / denom
        m_yaw = sum_yaw / denom
        full_ep = surv_steps >= float(H)
        il_succ = (
            survived
            & full_ep
            & (m_xy < float(bundle["vel_xy_success_th"]))
            & (m_yaw < float(bundle["vel_yaw_success_th"]))
        )
        il_closed = {
            "eval_scenes": float(B),
            "eval_return": float(ep_ret.mean().item()),
            "eval_success": float(il_succ.float().mean().item()),
            "eval_survival_rate": float((survived & full_ep).float().mean().item()),
            "eval_survival_time_s": float(
                (surv_steps * unwrapped.step_dt).mean().item()
            ),
            "eval_error_vel_xy": float(m_xy.mean().item()),
            "eval_error_vel_yaw": float(m_yaw.mean().item()),
        }

        # 2. Open-loop action replay drift (50 steps = 1.0s)
        ol = bundle["open_loop"]
        n_ol = min(int(ol["n_envs"]), B)
        ol_steps = int(ol["steps"])
        env.reset(seed=int(args.eval_seed))
        init_st = ol["init_state"][:n_ol].to(dev)
        rq, rd, nq = (
            int(bundle["root_qadr"]),
            int(bundle["root_dadr"]),
            int(bundle["nq"]),
        )
        aq = torch.tensor(bundle["act_qadr"], dtype=torch.long, device=dev)
        ad = torch.tensor(bundle["act_dadr"], dtype=torch.long, device=dev)

        env_ids = torch.arange(n_ol, dtype=torch.long, device=dev)
        # Set root state & joint state in Isaac Lab 3.0.0 Newton:
        # CRITICAL (P0-07): Newton expects quaternion in (x, y, z, w) whereas MuJoCo stores (w, x, y, z)!
        root_pos = init_st[:, rq : rq + 3] + unwrapped.scene.env_origins[:n_ol]
        root_quat_wxyz = init_st[:, rq + 3 : rq + 7]
        root_quat_xyzw = torch.cat(
            (root_quat_wxyz[:, 1:4], root_quat_wxyz[:, 0:1]), dim=-1
        )
        root_lin = init_st[:, nq + rd : nq + rd + 3]
        root_ang_b = init_st[:, nq + rd + 3 : nq + rd + 6]
        qw, qx, qy, qz = root_quat_wxyz.unbind(dim=-1)
        r00 = 1.0 - 2.0 * (qy * qy + qz * qz)
        r01 = 2.0 * (qx * qy - qw * qz)
        r02 = 2.0 * (qx * qz + qw * qy)
        r10 = 2.0 * (qx * qy + qw * qz)
        r11 = 1.0 - 2.0 * (qx * qx + qz * qz)
        r12 = 2.0 * (qy * qz - qw * qx)
        r20 = 2.0 * (qx * qz - qw * qy)
        r21 = 2.0 * (qy * qz + qw * qx)
        r22 = 1.0 - 2.0 * (qx * qx + qy * qy)
        R_root = torch.stack(
            (
                torch.stack((r00, r01, r02), dim=-1),
                torch.stack((r10, r11, r12), dim=-1),
                torch.stack((r20, r21, r22), dim=-1),
            ),
            dim=-2,
        )
        root_ang_w = torch.einsum("bij,bj->bi", R_root, root_ang_b)
        robot.write_root_state_to_sim(
            torch.cat((root_pos, root_quat_xyzw, root_lin, root_ang_w), dim=-1),
            env_ids=env_ids,
        )
        jpos0_il = init_st[:, aq][:, dex_idx_for_il]
        jvel0_il = init_st[:, nq + ad][:, dex_idx_for_il]
        robot.write_joint_state_to_sim(jpos0_il, jvel0_il, env_ids=env_ids)

        # Verify t=0 readback alignment (catches quat convention / frame bugs immediately!)
        rb_pos = (
            robot.data.root_pos_w.torch
            if hasattr(robot.data.root_pos_w, "torch")
            else robot.data.root_pos_w
        )[:n_ol] - unwrapped.scene.env_origins[:n_ol]
        rb_quat = (
            robot.data.root_quat_w.torch
            if hasattr(robot.data.root_quat_w, "torch")
            else robot.data.root_quat_w
        )[:n_ol]
        t0_pos_err = float((rb_pos - init_st[:, rq : rq + 3]).abs().max().item())
        t0_quat_dot = float((rb_quat * root_quat_xyzw).sum(dim=-1).abs().min().item())

        ol_rpos_err: list[float] = []
        ol_jpos_err: list[float] = []
        ol_actions = ol["actions"].to(dev)
        gt_rpos = ol["root_pos"].to(dev)
        gt_jpos = ol["joint_pos"].to(dev)
        dex_alive_seq = ol.get(
            "alive_mask", torch.ones((ol_steps, n_ol), dtype=torch.bool)
        ).to(dev)
        il_alive = torch.ones(n_ol, dtype=torch.bool, device=dev)

        with torch.no_grad():
            for t in range(ol_steps):
                act_full = torch.zeros((B, N), device=dev)
                act_full[:n_ol] = ol_actions[t, :n_ol][:, dex_idx_for_il]
                _, _, term_ol, trunc_ol, _ = env.step(act_full)
                il_alive = il_alive & (
                    ~(term_ol[:n_ol].bool() | trunc_ol[:n_ol].bool())
                )
                both_alive = il_alive & dex_alive_seq[t, :n_ol]
                cur_rpos = (
                    robot.data.root_pos_w.torch
                    if hasattr(robot.data.root_pos_w, "torch")
                    else robot.data.root_pos_w
                )[:n_ol] - unwrapped.scene.env_origins[:n_ol]
                cur_jpos_dex = (
                    robot.data.joint_pos.torch
                    if hasattr(robot.data.joint_pos, "torch")
                    else robot.data.joint_pos
                )[:n_ol][:, il_idx_for_dex]
                if bool(both_alive.any()):
                    ol_rpos_err.append(
                        float(
                            torch.sqrt(
                                (cur_rpos[both_alive] - gt_rpos[t, :n_ol][both_alive])
                                .square()
                                .mean()
                            ).item()
                        )
                    )
                    ol_jpos_err.append(
                        float(
                            torch.sqrt(
                                (
                                    cur_jpos_dex[both_alive]
                                    - gt_jpos[t, :n_ol][both_alive]
                                )
                                .square()
                                .mean()
                            ).item()
                        )
                    )
                else:
                    ol_rpos_err.append(ol_rpos_err[-1] if ol_rpos_err else float("nan"))
                    ol_jpos_err.append(ol_jpos_err[-1] if ol_jpos_err else float("nan"))

        dex_closed = bundle["dexsim_closed_loop"]
        out = {
            "task": bundle["task_id"],
            "isaac_env_id": env_id,
            "method": bundle["method"],
            "seed": bundle["seed"],
            "env_steps": bundle["env_steps"],
            "compatible_joints": True,
            "dexsim_closed_loop": dex_closed,
            "isaaclab_closed_loop": il_closed,
            "closed_loop_success_gap": round(
                float(dex_closed["eval_success"] - il_closed["eval_success"]), 4
            ),
            "closed_loop_abs_success_gap": round(
                abs(float(dex_closed["eval_success"] - il_closed["eval_success"])), 4
            ),
            "open_loop_drift": {
                "steps": ol_steps,
                "n_envs": n_ol,
                "t0_pos_max_err_m": round(t0_pos_err, 6),
                "t0_quat_min_abs_dot": round(t0_quat_dot, 6),
                "root_pos_rmse_0.2s_m": round(ol_rpos_err[min(9, ol_steps - 1)], 5),
                "root_pos_rmse_0.5s_m": round(ol_rpos_err[min(24, ol_steps - 1)], 5),
                "root_pos_rmse_1.0s_m": round(ol_rpos_err[-1], 5),
                "joint_pos_rmse_0.2s_rad": round(ol_jpos_err[min(9, ol_steps - 1)], 5),
                "joint_pos_rmse_0.5s_rad": round(ol_jpos_err[min(24, ol_steps - 1)], 5),
                "joint_pos_rmse_1.0s_rad": round(ol_jpos_err[-1], 5),
            },
        }
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(
            f"[FIDELITY-RESULT][{bundle['task_id']}][{bundle['method']} s={bundle['seed']}] "
            f"DexSim={dex_closed['eval_success']*100:.1f}% vs IsaacLab={il_closed['eval_success']*100:.1f}% "
            f"(gap={out['closed_loop_success_gap']*100:+.1f}%) | "
            f"open-loop 0.5s rpos={out['open_loop_drift']['root_pos_rmse_0.5s_m']:.4f}m "
            f"jpos={out['open_loop_drift']['joint_pos_rmse_0.5s_rad']:.4f}rad",
            flush=True,
        )
    finally:
        env.close()


def main() -> None:
    p = argparse.ArgumentParser(
        description="DexSim vs Isaac Lab v3.0.0 Physical Fidelity"
    )
    p.add_argument("--stage", choices=["dexsim", "isaaclab"], required=True)
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--bundle", type=str, required=True)
    p.add_argument("--out", type=str, default=None)
    p.add_argument("--isaac-env-id", type=str, default=None)
    p.add_argument("--local-usd", type=str, default=None)
    p.add_argument("--local-actnet", type=str, default=None)
    p.add_argument("--matched-implicit-pd", action="store_true")
    p.add_argument("--num-scenes", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--eval-seed", type=int, default=9999)
    p.add_argument("--open-loop-envs", type=int, default=32)
    p.add_argument("--open-loop-steps", type=int, default=50)
    p.add_argument("--device", type=str, default="cuda:0")
    args = p.parse_args()

    if args.stage == "dexsim":
        run_stage_dexsim(args)
    else:
        run_stage_isaaclab(args)


if __name__ == "__main__":
    main()
