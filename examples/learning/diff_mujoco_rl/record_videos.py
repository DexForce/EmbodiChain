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

"""Train representative policies and record side-by-side offscreen EGL videos.

Produces 6 browser-ready H.264 MP4 videos (960x448, yuv420p, +faststart):
  1. s1_bimanual_flip.mp4     : AHAC (150k) vs PPO (300k)
  2. s2_dex_inhand_cube.mp4   : CG-SHAC (300k) vs PPO (300k)
  3. s3_arm_peg_insert.mp4    : CG-SHAC (150k) vs PPO (150k)
  4. s4_quadruped_track.mp4   : CG-SHAC (250k) vs PPO (250k)
  5. s5_force_slide.mp4       : CG-SHAC (250k) vs PPO (250k)
  6. s5b_advdr_worst_corner.mp4: Grad-AdvDR-SHAC vs Nominal-SHAC (Regime 5 Worst Corner)

Also saves ``video_metrics.json`` and a 6x3 keyframe inspection grid
``videos_preview_grid.png``.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from tensordict import TensorDict

from embodichain.learning.rl.algo import APGActorCritic, APGActorCriticCfg, PPO, PPOCfg
from embodichain.learning.rl.bptt import (
    AdaptiveTruncatedBPTTStrategy,
    TruncatedBPTTStrategy,
)
from embodichain.learning.rl.buffer import RolloutBuffer
from embodichain.learning.rl.collector import SyncCollector
from embodichain.learning.rl.differentiable_trainer import (
    DifferentiableTrainer,
    DifferentiableTrainerCfg,
)
from embodichain.learning.rl.utils import OptimizerCfg

from examples.learning.diff_mujoco_rl.core.cuda_graph_bptt import (
    CUDAGraphTruncatedBPTTStrategy,
)
from examples.learning.diff_mujoco_rl.core.runner import (
    build_actor_critic,
    evaluate_policy,
)
from examples.learning.diff_mujoco_rl.tasks import (
    s1_bimanual_flip,
    s2_dex_inhand_cube,
    s3_arm_peg_insert,
    s4_quadruped_track,
    s5_force_slide,
    s5b_grad_advdr_sysid,
)

# Video layout constants (all divisible by 16 for clean H.264 macroblocks)
VIEW_W = 480
VIEW_H = 352
TOP_H = 48
BOT_H = 48
FRAME_W = VIEW_W * 2  # 960
FRAME_H = TOP_H + VIEW_H + BOT_H  # 448


# --------------------------------------------------------------------------- #
# Fonts & HUD Drawing Helpers
# --------------------------------------------------------------------------- #
def _load_font(path: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


FONT_BOLD_15 = _load_font("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
FONT_BOLD_13 = _load_font("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 13)
FONT_REG_12 = _load_font("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)
FONT_MONO_13 = _load_font(
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 13
)
FONT_MONO_12 = _load_font("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 12)


def _draw_pill(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    bg: tuple[int, int, int],
    fg: tuple[int, int, int] = (255, 255, 255),
    font: Any = FONT_BOLD_13,
    align_right: bool = False,
) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    pad_x, pad_y = 9, 4
    w = tw + pad_x * 2
    h = th + pad_y * 2
    x0 = x - w if align_right else x
    draw.rounded_rectangle([x0, y, x0 + w, y + h], radius=5, fill=bg)
    draw.text((x0 + pad_x, y + pad_y - 1), text, fill=fg, font=font)


def _compose_frame(
    img_left: np.ndarray,
    img_right: np.ndarray,
    *,
    left_title: str,
    left_subtitle: str,
    left_batch_pill: str,
    right_title: str,
    right_subtitle: str,
    right_batch_pill: str,
    left_hud: str,
    left_status: tuple[str, tuple[int, int, int]],
    right_hud: str,
    right_status: tuple[str, tuple[int, int, int]],
    progress: float,
    step_label: str,
) -> np.ndarray:
    canvas = Image.new("RGB", (FRAME_W, FRAME_H), (11, 17, 32))
    canvas.paste(Image.fromarray(img_left), (0, TOP_H))
    canvas.paste(Image.fromarray(img_right), (VIEW_W, TOP_H))

    draw = ImageDraw.Draw(canvas)

    # Top accent stripes
    draw.rectangle([0, 0, VIEW_W - 1, 3], fill=(16, 185, 129))  # Emerald
    draw.rectangle([VIEW_W, 0, FRAME_W - 1, 3], fill=(245, 158, 11))  # Amber

    # Center vertical divider
    draw.rectangle([VIEW_W - 1, 0, VIEW_W, FRAME_H - 1], fill=(30, 41, 59))
    # Horizontal separators
    draw.line([(0, TOP_H - 1), (FRAME_W - 1, TOP_H - 1)], fill=(30, 41, 59), width=1)
    draw.line(
        [(0, TOP_H + VIEW_H), (FRAME_W - 1, TOP_H + VIEW_H)],
        fill=(30, 41, 59),
        width=1,
    )

    # Left header
    draw.text((12, 8), left_title, fill=(248, 250, 252), font=FONT_BOLD_15)
    draw.text((12, 27), left_subtitle, fill=(148, 163, 184), font=FONT_REG_12)
    _draw_pill(
        draw,
        VIEW_W - 10,
        12,
        left_batch_pill,
        bg=(6, 95, 70),
        fg=(167, 243, 208),
        font=FONT_BOLD_13,
        align_right=True,
    )

    # Right header
    draw.text((VIEW_W + 12, 8), right_title, fill=(248, 250, 252), font=FONT_BOLD_15)
    draw.text((VIEW_W + 12, 27), right_subtitle, fill=(148, 163, 184), font=FONT_REG_12)
    _draw_pill(
        draw,
        FRAME_W - 10,
        12,
        right_batch_pill,
        bg=(120, 53, 15),
        fg=(253, 230, 138),
        font=FONT_BOLD_13,
        align_right=True,
    )

    # Subtle timestamp chip top-center on viewport
    _draw_pill(
        draw,
        VIEW_W - 38,
        TOP_H + 8,
        step_label,
        bg=(15, 23, 42),
        fg=(203, 213, 225),
        font=FONT_MONO_12,
        align_right=False,
    )

    # Bottom HUD Left
    by = TOP_H + VIEW_H + 11
    draw.text((12, by + 2), left_hud, fill=(226, 232, 240), font=FONT_MONO_13)
    _draw_pill(
        draw,
        VIEW_W - 10,
        by - 2,
        left_status[0],
        bg=left_status[1],
        fg=(255, 255, 255),
        font=FONT_BOLD_13,
        align_right=True,
    )

    # Bottom HUD Right
    draw.text((VIEW_W + 12, by + 2), right_hud, fill=(226, 232, 240), font=FONT_MONO_13)
    _draw_pill(
        draw,
        FRAME_W - 10,
        by - 2,
        right_status[0],
        bg=right_status[1],
        fg=(255, 255, 255),
        font=FONT_BOLD_13,
        align_right=True,
    )

    # Bottom episode progress bar
    bar_y = FRAME_H - 4
    draw.rectangle([0, bar_y, FRAME_W - 1, FRAME_H - 1], fill=(30, 41, 59))
    prog_w = int(round(max(0.0, min(1.0, progress)) * FRAME_W))
    if prog_w > 0:
        draw.rectangle([0, bar_y, prog_w, FRAME_H - 1], fill=(56, 189, 248))

    return np.asarray(canvas, dtype=np.uint8)


# --------------------------------------------------------------------------- #
# MuJoCo Visual Scene Decorators (Zero Physics Mutation)
# --------------------------------------------------------------------------- #
def _setup_studio_vis_model(mj_model: mujoco.MjModel) -> mujoco.MjModel:
    vis_m = copy.deepcopy(mj_model)
    vis_m.vis.global_.offwidth = max(int(vis_m.vis.global_.offwidth), 640)
    vis_m.vis.global_.offheight = max(int(vis_m.vis.global_.offheight), 480)
    vis_m.vis.headlight.ambient[:] = [0.46, 0.49, 0.56]
    vis_m.vis.headlight.diffuse[:] = [0.80, 0.82, 0.86]
    vis_m.vis.headlight.specular[:] = [0.32, 0.34, 0.38]
    vis_m.vis.rgba.haze[:] = [0.09, 0.13, 0.20, 1.0]
    vis_m.vis.map.fogstart = 4.0
    vis_m.vis.map.fogend = 14.0
    return vis_m


def _find_body_id(m: mujoco.MjModel, suffix: str) -> int:
    exact = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, suffix))
    if exact >= 0:
        return exact
    for b in range(int(m.nbody)):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
        if nm == suffix or nm.endswith(f"_{suffix}") or nm.endswith(f"/{suffix}"):
            return b
    return -1


def _find_geom_id(m: mujoco.MjModel, suffix: str) -> int:
    exact = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, suffix))
    if exact >= 0:
        return exact
    for g in range(int(m.ngeom)):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if (
            nm == suffix
            or nm.endswith(f"_{suffix}")
            or nm.endswith(f"/{suffix}")
            or f"/{suffix}_" in nm
        ):
            return g
    return -1


def _geom_name(m: mujoco.MjModel, g: int) -> str:
    return mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""


def _add_box(
    scene: mujoco.MjvScene,
    pos: np.ndarray | list[float],
    mat3: np.ndarray,
    size: list[float] | tuple[float, float, float],
    rgba: list[float] | tuple[float, float, float, float],
) -> None:
    if scene.ngeom >= scene.maxgeom:
        return
    mujoco.mjv_initGeom(
        scene.geoms[scene.ngeom],
        int(mujoco.mjtGeom.mjGEOM_BOX),
        np.asarray(size, dtype=np.float64),
        np.asarray(pos, dtype=np.float64),
        np.asarray(mat3, dtype=np.float64).reshape(9),
        np.asarray(rgba, dtype=np.float32),
    )
    scene.ngeom += 1


def _add_cylinder(
    scene: mujoco.MjvScene,
    pos: np.ndarray | list[float],
    mat3: np.ndarray,
    radius: float,
    half_len: float,
    rgba: list[float] | tuple[float, float, float, float],
) -> None:
    if scene.ngeom >= scene.maxgeom:
        return
    mujoco.mjv_initGeom(
        scene.geoms[scene.ngeom],
        int(mujoco.mjtGeom.mjGEOM_CYLINDER),
        np.array([radius, half_len, 0.0], dtype=np.float64),
        np.asarray(pos, dtype=np.float64),
        np.asarray(mat3, dtype=np.float64).reshape(9),
        np.asarray(rgba, dtype=np.float32),
    )
    scene.ngeom += 1


def _add_sphere(
    scene: mujoco.MjvScene,
    pos: np.ndarray | list[float],
    radius: float,
    rgba: list[float] | tuple[float, float, float, float],
) -> None:
    if scene.ngeom >= scene.maxgeom:
        return
    mujoco.mjv_initGeom(
        scene.geoms[scene.ngeom],
        int(mujoco.mjtGeom.mjGEOM_SPHERE),
        np.array([radius, 0.0, 0.0], dtype=np.float64),
        np.asarray(pos, dtype=np.float64),
        np.eye(3, dtype=np.float64).reshape(9),
        np.asarray(rgba, dtype=np.float32),
    )
    scene.ngeom += 1


def _add_capsule(
    scene: mujoco.MjvScene,
    p1: np.ndarray | list[float],
    p2: np.ndarray | list[float],
    radius: float,
    rgba: list[float] | tuple[float, float, float, float],
) -> None:
    if scene.ngeom >= scene.maxgeom:
        return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        g,
        int(mujoco.mjtGeom.mjGEOM_CAPSULE),
        np.zeros(3, dtype=np.float64),
        np.zeros(3, dtype=np.float64),
        np.eye(3, dtype=np.float64).reshape(9),
        np.asarray(rgba, dtype=np.float32),
    )
    mujoco.mjv_connector(
        g,
        int(mujoco.mjtGeom.mjGEOM_CAPSULE),
        float(radius),
        np.asarray(p1, dtype=np.float64),
        np.asarray(p2, dtype=np.float64),
    )
    scene.ngeom += 1


def _add_floor_grid(
    scene: mujoco.MjvScene,
    cx: float,
    cy: float,
    half_x: float,
    half_y: float,
    step: float,
    z: float = 0.001,
    rgba: tuple[float, float, float, float] = (0.34, 0.42, 0.54, 0.55),
    thick: float = 0.003,
) -> None:
    I3 = np.eye(3, dtype=np.float64)
    x0 = math.floor((cx - half_x) / step) * step
    x1 = cx + half_x
    y0 = math.floor((cy - half_y) / step) * step
    y1 = cy + half_y
    x = x0
    while x <= x1 + 1e-6:
        _add_box(scene, [x, cy, z], I3, [thick, half_y, 0.0008], rgba)
        x += step
    y = y0
    while y <= y1 + 1e-6:
        _add_box(scene, [cx, y, z], I3, [half_x, thick, 0.0008], rgba)
        y += step


# --------------------------------------------------------------------------- #
# Training Helpers (CG-SHAC, AHAC, PPO)
# --------------------------------------------------------------------------- #
def _snapshot_policy(policy: torch.nn.Module, obs_norm: Any = None) -> dict[str, Any]:
    snap = {
        "policy": {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()},
        "obs_norm": None,
    }
    if obs_norm is not None:
        snap["obs_norm"] = {
            k: (
                v.detach().cpu().clone()
                if isinstance(v, torch.Tensor)
                else copy.deepcopy(v)
            )
            for k, v in obs_norm.state_dict().items()
        }
    return snap


def _restore_snapshot(
    policy: torch.nn.Module, snap: dict[str, Any], obs_norm: Any = None
) -> None:
    policy.load_state_dict(snap["policy"])
    if obs_norm is not None and snap["obs_norm"] is not None:
        obs_norm.load_state_dict(snap["obs_norm"])


def train_diff_policy(
    task_mod: Any,
    *,
    algo_mode: str,  # "cg_shac" | "ahac"
    num_envs: int,
    total_steps: int,
    cosine_lr: bool,
    seed: int = 0,
    eval_interval: int = 50_000,
    keep_best: bool = True,
) -> tuple[torch.nn.Module, Any, dict[str, float]]:
    """Train a differentiable-physics policy and return (policy, obs_norm, stats)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda:0")
    spec = dict(getattr(task_mod, "TASK_SPEC", {}))
    horizon = int(spec.get("horizon", 16))
    actor_lr = float(spec.get("actor_lr", 1.5e-3))
    critic_lr = float(spec.get("critic_lr", 4e-3))
    hidden = tuple(spec.get("hidden", (256, 128)))

    env = task_mod.make_env(num_envs, "fp32_refined", seed)
    eval_env = task_mod.make_env(64, "fp32", seed + 1000)

    policy = build_actor_critic(
        env.obs_dim,
        env.action_dim,
        device,
        hidden=hidden,
        initial_std=0.3,
        actor_obs_norm=False,
        critic_obs_norm=False,
    )
    algo = APGActorCritic(
        APGActorCriticCfg(
            device=str(device),
            optimizer=OptimizerCfg(name="adam", learning_rate=actor_lr),
            critic_optimizer=OptimizerCfg(name="adam", learning_rate=critic_lr),
            gamma=float(spec.get("gamma", 0.99)),
            gae_lambda=float(spec.get("gae_lambda", 0.95)),
            max_grad_norm=1.0,
            critic_max_grad_norm=1.0,
            critic_epochs=int(spec.get("shac_critic_epochs", 8)),
            critic_minibatches=4,
            ent_coef=float(spec.get("shac_ent_coef", 0.0)),
            normalize_return=True,
            update_critic_normalization=False,
            skip_nonfinite_updates=True,
        ),
        policy,
    )
    if algo_mode == "cg_shac":
        strategy = CUDAGraphTruncatedBPTTStrategy(
            warmup_steps=2,
            capture_critic_update=True,
            use_fused_warp_fk=True,
            track_episode_stats=False,
        )
        rollout_mode = "cuda_graph_shac"
    elif algo_mode == "ahac":
        strategy = AdaptiveTruncatedBPTTStrategy(
            min_segment_length=int(spec.get("ahac_min_segment", 4)),
            contact_metric_key="contact_impulse",
            contact_threshold=spec.get("ahac_contact_threshold", None),
            shrink_factor=0.5,
            growth_step=2,
            max_clipped_fraction=0.25,
        )
        rollout_mode = "adaptive_truncated_bptt"
    else:
        raise ValueError(algo_mode)

    trainer = DifferentiableTrainer(
        cfg=DifferentiableTrainerCfg(
            segment_length=horizon,
            update_horizon=horizon,
            rollout_mode=rollout_mode,
            deterministic_actions=False,
            clip_actions_to_space=True,
            action_adjoint_max_norm=float(spec.get("action_adjoint_max_norm", 10.0)),
            normalize_observations=True,
            use_wandb=False,
        ),
        env=env,
        policy=policy,
        algorithm=algo,
        bptt_strategy=strategy,
    )

    # Warmup kernels
    env.reset(seed=seed)
    a_w = torch.zeros(
        (env.num_envs, env.action_dim),
        device=device,
        dtype=torch.float32,
        requires_grad=True,
    )
    _, r_w, _, _, _ = env.step(a_w)
    r_w.mean().backward()
    env.detach_state()
    trainer.collector.reset(seed=seed)

    est_upds = max(1, math.ceil(total_steps / (horizon * env.num_envs)))
    actor_sched = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            algo.optimizer, T_max=est_upds, eta_min=actor_lr * 0.08
        )
        if cosine_lr
        else None
    )
    critic_sched = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            algo.critic_optimizer, T_max=est_upds, eta_min=critic_lr * 0.1
        )
        if cosine_lr
        else None
    )

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    pure_train_sec = 0.0
    env_steps = 0
    next_eval = eval_interval
    best_score = -1e18
    best_snap: dict[str, Any] | None = None
    best_ev: dict[str, float] = {}
    best_steps = 0
    best_train_sec = 0.0

    while env_steps < total_steps:
        torch.cuda.synchronize()
        ts = time.perf_counter()
        collected, _ = trainer.bptt_strategy.run_update(trainer)
        if actor_sched is not None:
            actor_sched.step()
        if critic_sched is not None:
            critic_sched.step()
        torch.cuda.synchronize()
        pure_train_sec += time.perf_counter() - ts
        env_steps += collected * env.num_envs

        if env_steps >= next_eval or env_steps >= total_steps:
            ev = evaluate_policy(
                eval_env,
                policy,
                obs_normalizer=trainer.observation_normalizer,
                seed=9999,
            )
            score = ev["eval_return"] + 400.0 * ev["eval_success"]
            print(
                f"  [{algo_mode.upper():7s}] steps={env_steps:7d} "
                f"train_t={pure_train_sec:5.1f}s ret={ev['eval_return']:7.2f} "
                f"succ={ev['eval_success']*100:5.1f}%",
                flush=True,
            )
            if (not keep_best) or score > best_score:
                best_score = score
                best_snap = _snapshot_policy(policy, trainer.observation_normalizer)
                best_ev = dict(ev)
                best_steps = env_steps
                best_train_sec = pure_train_sec
            next_eval += eval_interval

    if best_snap is not None:
        _restore_snapshot(policy, best_snap, trainer.observation_normalizer)
    wall_total = time.perf_counter() - t0
    obs_norm = trainer.observation_normalizer

    if hasattr(strategy, "reset_graph"):
        strategy.reset_graph()
    env.close()
    eval_env.close()
    del env, eval_env, trainer, algo, strategy
    gc.collect()
    torch.cuda.empty_cache()

    stats = {
        "algo": algo_mode,
        "steps": int(best_steps if keep_best else env_steps),
        "total_steps": int(env_steps),
        "pure_train_sec": round(
            float(best_train_sec if keep_best else pure_train_sec), 2
        ),
        "wall_total_sec": round(float(wall_total), 2),
        "eval_return": round(float(best_ev["eval_return"]), 2),
        "eval_success": round(float(best_ev["eval_success"]), 4),
    }
    return policy, obs_norm, stats


def train_ppo_policy(
    task_mod: Any,
    *,
    num_envs: int,
    total_steps: int,
    seed: int = 0,
    eval_interval: int = 50_000,
    keep_best: bool = True,
) -> tuple[torch.nn.Module, dict[str, float]]:
    """Train a black-box PPO baseline for matched budget and return (policy, stats)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda:0")
    spec = dict(getattr(task_mod, "TASK_SPEC", {}))
    hidden = tuple(spec.get("hidden", (256, 128)))
    rollout_steps = int(spec.get("ppo_horizon", 32))
    ppo_minibatches = int(spec.get("ppo_minibatches", 4))

    env = task_mod.make_env(num_envs, "fp32", seed)
    eval_env = task_mod.make_env(64, "fp32", seed + 1000)

    policy = build_actor_critic(
        env.obs_dim,
        env.action_dim,
        device,
        hidden=hidden,
        initial_std=0.6,
        actor_obs_norm=True,
        critic_obs_norm=True,
    )
    batch_total = num_envs * rollout_steps
    mb_size = max(64, batch_total // ppo_minibatches)
    ppo_cfg = PPOCfg(
        device=str(device),
        optimizer=OptimizerCfg(
            name="adam", learning_rate=float(spec.get("ppo_lr", 5e-4))
        ),
        batch_size=mb_size,
        gamma=float(spec.get("gamma", 0.99)),
        gae_lambda=float(spec.get("gae_lambda", 0.95)),
        n_epochs=int(spec.get("ppo_epochs", 5)),
        clip_coef=0.2,
        ent_coef=float(spec.get("ppo_ent_coef", 0.005)),
        vf_coef=0.5,
        max_grad_norm=1.0,
        use_clipped_value_loss=True,
        schedule="adaptive",
        desired_kl=float(spec.get("ppo_desired_kl", 0.015)),
        minimum_learning_rate=1e-5,
        maximum_learning_rate=3e-3,
        num_mini_batches=ppo_minibatches,
    )
    algo = PPO(ppo_cfg, policy)
    buffer = RolloutBuffer(
        num_envs=num_envs,
        rollout_len=rollout_steps,
        obs_dim=env.obs_dim,
        action_dim=env.action_dim,
        device=device,
        distribution_param_dim=policy.distribution_param_dim,
    )
    collector = SyncCollector(
        env=env, policy=policy, device=device, bootstrap_timeouts=True
    )

    _ = evaluate_policy(eval_env, policy, seed=9999)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    pure_train_sec = 0.0
    env_steps = 0
    next_eval = eval_interval
    best_score = -1e18
    best_snap: dict[str, Any] | None = None
    best_ev: dict[str, float] = {}
    best_steps = 0
    best_train_sec = 0.0

    while env_steps < total_steps:
        torch.cuda.synchronize()
        ts = time.perf_counter()
        rollout = buffer.start_rollout()
        rollout = collector.collect(num_steps=rollout_steps, rollout=rollout)
        buffer.add(rollout)
        algo.update(buffer.get(flatten=False))
        torch.cuda.synchronize()
        pure_train_sec += time.perf_counter() - ts
        env_steps += batch_total

        if env_steps >= next_eval or env_steps >= total_steps:
            ev = evaluate_policy(eval_env, policy, seed=9999)
            score = ev["eval_return"] + 400.0 * ev["eval_success"]
            print(
                f"  [PPO    ] steps={env_steps:7d} "
                f"train_t={pure_train_sec:5.1f}s ret={ev['eval_return']:7.2f} "
                f"succ={ev['eval_success']*100:5.1f}%",
                flush=True,
            )
            if (not keep_best) or score > best_score:
                best_score = score
                best_snap = _snapshot_policy(policy, None)
                best_ev = dict(ev)
                best_steps = env_steps
                best_train_sec = pure_train_sec
            next_eval += eval_interval

    if best_snap is not None:
        _restore_snapshot(policy, best_snap, None)
    wall_total = time.perf_counter() - t0

    env.close()
    eval_env.close()
    del env, eval_env, algo, buffer, collector
    gc.collect()
    torch.cuda.empty_cache()

    stats = {
        "algo": "ppo",
        "steps": int(best_steps if keep_best else env_steps),
        "total_steps": int(env_steps),
        "pure_train_sec": round(
            float(best_train_sec if keep_best else pure_train_sec), 2
        ),
        "wall_total_sec": round(float(wall_total), 2),
        "eval_return": round(float(best_ev["eval_return"]), 2),
        "eval_success": round(float(best_ev["eval_success"]), 4),
    }
    return policy, stats


# --------------------------------------------------------------------------- #
# Deterministic Trajectory Recording on Identical Eval Batch
# --------------------------------------------------------------------------- #
@torch.no_grad()
def rollout_batch_trajectories(
    env: Any,
    policy: torch.nn.Module,
    *,
    obs_normalizer: Any = None,
    seed: int = 9999,
) -> dict[str, Any]:
    policy.eval()
    obs, _ = env.reset(seed=seed)
    H = int(env.max_episode_steps)
    B = int(env.num_envs)

    qpos_seq = np.zeros((H + 1, B, env.nq), dtype=np.float32)
    qpos_seq[0] = env._phys_state[:, : env.nq].detach().cpu().numpy()

    target_xy = (
        env._target_xy.detach().cpu().numpy().copy()
        if hasattr(env, "_target_xy")
        else None
    )

    rewards = np.zeros((H, B), dtype=np.float32)
    succ_seq = np.zeros((H, B), dtype=np.bool_)
    term_seq = np.zeros((H, B), dtype=np.bool_)
    alive = np.ones(B, dtype=np.bool_)
    metrics_seq: dict[str, np.ndarray] = {}

    for t in range(H):
        obs_in = obs_normalizer.normalize(obs) if obs_normalizer is not None else obs
        td = TensorDict({"obs": obs_in}, batch_size=[B], device=env.device)
        out = policy.get_action(td, deterministic=True)
        action = out["action"].clamp(-1.0, 1.0)
        obs, reward, terminated, truncated, info = env.step(action)

        # Keep frozen final qpos for terminated envs so video stays cleanly settled
        q_now = env._phys_state[:, : env.nq].detach().cpu().numpy()
        qpos_seq[t + 1] = np.where(alive[:, None], q_now, qpos_seq[t])

        rew_np = reward.detach().cpu().numpy()
        rewards[t] = np.where(alive, rew_np, 0.0)
        if "success" in info and isinstance(info["success"], torch.Tensor):
            succ_seq[t] = alive & info["success"].detach().cpu().numpy().astype(bool)

        for k, v in info.items():
            if k in ("terminal_observation", "contact_impulse", "success"):
                continue
            if isinstance(v, torch.Tensor) and v.ndim == 1 and v.shape[0] == B:
                if k not in metrics_seq:
                    metrics_seq[k] = np.zeros((H, B), dtype=np.float32)
                val_np = v.detach().cpu().numpy()
                metrics_seq[k][t] = np.where(
                    alive, val_np, metrics_seq[k][t - 1] if t > 0 else val_np
                )

        done_now = (terminated | truncated).detach().cpu().numpy().astype(bool)
        term_seq[t] = terminated.detach().cpu().numpy().astype(bool)
        alive = alive & (~done_now)

    total_ret = rewards.sum(axis=0)
    succ_ever = succ_seq.any(axis=0)
    return {
        "qpos": qpos_seq,  # (H+1, B, nq)
        "rewards": rewards,  # (H, B)
        "total_ret": total_ret,  # (B,)
        "succ_seq": succ_seq,  # (H, B)
        "succ_ever": succ_ever,  # (B,)
        "term_seq": term_seq,  # (H, B)
        "metrics": metrics_seq,  # dict[k -> (H, B)]
        "target_xy": target_xy,
        "batch_return": float(total_ret.mean()),
        "batch_success": float(succ_ever.mean()),
    }


def _select_demo_env(
    traj_l: dict[str, Any],
    traj_r: dict[str, Any],
    *,
    extra_filter: Callable[[int], bool] | None = None,
) -> int:
    """Pick an illustrative shared env_idx (Left succeeds strongly, Right median/typical)."""
    B = len(traj_l["total_ret"])
    med_r = float(np.median(traj_r["total_ret"]))
    candidates = [i for i in range(B) if (extra_filter is None or extra_filter(i))]
    if not candidates:
        candidates = list(range(B))

    # Prefer indices where Left succeeds and Right fails (if Right's batch_success < 0.85)
    if traj_r["batch_success"] < 0.85:
        strict = [
            i
            for i in candidates
            if traj_l["succ_ever"][i] and (not traj_r["succ_ever"][i])
        ]
        if strict:
            candidates = strict
        else:
            l_ok = [i for i in candidates if traj_l["succ_ever"][i]]
            if l_ok:
                candidates = l_ok
    else:
        l_ok = [i for i in candidates if traj_l["succ_ever"][i]]
        if l_ok:
            candidates = l_ok

    # Pick highest gap (Left high return, Right close to its own median)
    best_i = max(
        candidates,
        key=lambda i: float(traj_l["total_ret"][i])
        - 0.6 * abs(float(traj_r["total_ret"][i]) - med_r)
        - 0.35 * float(traj_r["total_ret"][i]),
    )
    return int(best_i)


# --------------------------------------------------------------------------- #
# H.264 FFmpeg Writer
# --------------------------------------------------------------------------- #
def encode_mp4_h264(frames: list[np.ndarray], out_path: Path, fps: int = 25) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{FRAME_W}x{FRAME_H}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for fr in frames:
            proc.stdin.write(np.ascontiguousarray(fr, dtype=np.uint8).tobytes())
    finally:
        proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed with exit code {rc} for {out_path}")


# --------------------------------------------------------------------------- #
# Per-Task Visual Stylers & Video Recorders
# --------------------------------------------------------------------------- #
def _render_pair_frames(
    vis_m: mujoco.MjModel,
    traj_l: dict[str, Any],
    traj_r: dict[str, Any],
    env_idx: int,
    *,
    dt_step: float,
    stride: int,
    fps: int,
    hold_last: int,
    cam_fn: Callable[[mujoco.MjData, bool], mujoco.MjvCamera],
    decorate_fn: Callable[[mujoco.MjvScene, mujoco.MjData, int, bool], None],
    hud_fn: Callable[
        [dict[str, Any], int, int], tuple[str, tuple[str, tuple[int, int, int]]]
    ],
    left_title: str,
    left_subtitle: str,
    left_batch_pill: str,
    right_title: str,
    right_subtitle: str,
    right_batch_pill: str,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Render side-by-side frames and return (all_frames, [start, mid, end] keyframes)."""
    vis_d = mujoco.MjData(vis_m)
    renderer = mujoco.Renderer(vis_m, height=VIEW_H, width=VIEW_W)
    H = traj_l["rewards"].shape[0]
    step_indices = list(range(0, H, stride))
    if step_indices[-1] != H - 1:
        step_indices.append(H - 1)

    frames: list[np.ndarray] = []
    for t in step_indices:
        # Left viewport
        vis_d.qpos[:] = traj_l["qpos"][t + 1, env_idx]
        mujoco.mj_forward(vis_m, vis_d)
        cam_l = cam_fn(vis_d, True)
        renderer.update_scene(vis_d, camera=cam_l)
        decorate_fn(renderer.scene, vis_d, t, True)
        img_l = renderer.render().copy()

        # Right viewport
        vis_d.qpos[:] = traj_r["qpos"][t + 1, env_idx]
        mujoco.mj_forward(vis_m, vis_d)
        cam_r = cam_fn(vis_d, False)
        renderer.update_scene(vis_d, camera=cam_r)
        decorate_fn(renderer.scene, vis_d, t, False)
        img_r = renderer.render().copy()

        l_hud, l_stat = hud_fn(traj_l, env_idx, t)
        r_hud, r_stat = hud_fn(traj_r, env_idx, t)
        sim_t = (t + 1) * dt_step
        frame = _compose_frame(
            img_l,
            img_r,
            left_title=left_title,
            left_subtitle=left_subtitle,
            left_batch_pill=left_batch_pill,
            right_title=right_title,
            right_subtitle=right_subtitle,
            right_batch_pill=right_batch_pill,
            left_hud=l_hud,
            left_status=l_stat,
            right_hud=r_hud,
            right_status=r_stat,
            progress=(t + 1) / float(H),
            step_label=f"t={sim_t:.2f}s",
        )
        frames.append(frame)

    renderer.close()
    keyframes = [frames[0], frames[len(frames) // 2], frames[-1]]
    for _ in range(hold_last):
        frames.append(frames[-1])
    return frames, keyframes


def _make_cam(
    lookat: list[float], distance: float, azimuth: float, elevation: float
) -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    cam.type = int(mujoco.mjtCamera.mjCAMERA_FREE)
    cam.lookat[:] = lookat
    cam.distance = float(distance)
    cam.azimuth = float(azimuth)
    cam.elevation = float(elevation)
    return cam


# ---- S1: Bimanual Parcel Flip ----
def record_s1(out_dir: Path) -> tuple[dict[str, Any], list[np.ndarray]]:
    print("\n=== [1/6] S1: Dual-Arm Piper Parcel Flip (AHAC vs PPO) ===", flush=True)
    pol_l, norm_l, st_l = train_diff_policy(
        s1_bimanual_flip,
        algo_mode="ahac",
        num_envs=256,
        total_steps=200_000,
        cosine_lr=False,
        seed=0,
        eval_interval=25_000,
        keep_best=True,
    )
    pol_r, st_r = train_ppo_policy(
        s1_bimanual_flip,
        num_envs=256,
        total_steps=300_000,
        seed=0,
        eval_interval=50_000,
        keep_best=True,
    )

    eval_env = s1_bimanual_flip.make_env(64, "fp32", seed=1000)
    traj_l = rollout_batch_trajectories(
        eval_env, pol_l, obs_normalizer=norm_l, seed=777
    )
    traj_r = rollout_batch_trajectories(eval_env, pol_r, obs_normalizer=None, seed=777)

    # Prefer an env that starts face-down and flips cleanly upright on Left
    def _s1_filter(i: int) -> bool:
        r22_seq = traj_l["metrics"]["ldot"][:, i]
        return bool(r22_seq[0] < -0.3 and r22_seq[-1] > 0.85)

    env_idx = _select_demo_env(traj_l, traj_r, extra_filter=_s1_filter)
    vis_m = _setup_studio_vis_model(eval_env.mj_model)
    parcel_bid = _find_body_id(vis_m, "parcel")
    arm_bids: dict[str, list[int]] = {}
    for side in ("left", "right"):
        arm_bids[side] = [_find_body_id(vis_m, f"{side}_link{k}") for k in range(1, 7)]

    for g in range(int(vis_m.ngeom)):
        nm = _geom_name(vis_m, g).lower()
        if "table" in nm or "plane" in nm:
            vis_m.geom_rgba[g] = [0.16, 0.21, 0.29, 1.0]
        elif "parcel" in nm:
            vis_m.geom_rgba[g] = [0.80, 0.62, 0.42, 1.0]  # Kraft cardboard
        elif "pad" in nm:
            vis_m.geom_rgba[g] = [0.10, 0.14, 0.22, 1.0]  # High-grip dark rubber pads
        elif "left" in nm:
            vis_m.geom_rgba[g] = [0.78, 0.85, 0.94, 1.0]
        elif "right" in nm:
            vis_m.geom_rgba[g] = [0.78, 0.82, 0.94, 1.0]
        else:
            vis_m.geom_rgba[g] = [0.75, 0.80, 0.86, 1.0]

    I3 = np.eye(3, dtype=np.float64)

    def _decorate_s1(
        scene: mujoco.MjvScene, d: mujoco.MjData, t: int, is_left: bool
    ) -> None:
        del t, is_left
        _add_floor_grid(scene, 0.25, 0.0, 0.80, 0.65, 0.10, z=0.0008)
        # Dual-arm base pedestals & full 6-DOF Piper kinematic chains
        for side, base_y, accent in (
            ("left", +0.295, [0.18, 0.56, 0.96, 1.0]),
            ("right", -0.295, [0.48, 0.40, 0.96, 1.0]),
        ):
            _add_cylinder(
                scene, [0.0, base_y, 0.075], I3, 0.052, 0.075, [0.22, 0.28, 0.38, 1.0]
            )
            _add_sphere(scene, [0.0, base_y, 0.18], 0.042, accent)
            bids = arm_bids[side]
            pts = [d.xpos[b] for b in bids if b >= 0]
            # Connect shoulder -> elbow -> forearm -> wrist -> palm
            for k in range(len(pts) - 1):
                if np.linalg.norm(pts[k + 1] - pts[k]) > 1e-3:
                    rad = 0.029 if k <= 1 else (0.025 if k == 2 else 0.021)
                    _add_capsule(
                        scene, pts[k], pts[k + 1], rad, [0.80, 0.85, 0.92, 1.0]
                    )
                _add_sphere(scene, pts[k + 1], 0.028 if k <= 2 else 0.023, accent)
            if bids[-1] >= 0:
                p6 = d.xpos[bids[-1]]
                R6 = d.xmat[bids[-1]].reshape(3, 3)
                _add_box(
                    scene,
                    p6 + R6 @ np.array([0.0, 0.0, 0.012]),
                    R6,
                    [0.024, 0.042, 0.012],
                    accent,
                )
        # Outfeed conveyor target strip (+Y = 0.20)
        _add_box(
            scene,
            [0.34, 0.20, 0.0018],
            I3,
            [0.11, 0.12, 0.0015],
            [0.06, 0.72, 0.50, 0.45],
        )
        # High-visibility shipping label (+Z body frame emerald + white barcode) and bottom warning (-Z red)
        if parcel_bid >= 0:
            p = d.xpos[parcel_bid]
            R = d.xmat[parcel_bid].reshape(3, 3)
            # Top (+Z) shipping label (GREEN = Target Label Up, matches R_22 = xmat[parcel_bid, 2, 2]!)
            _add_box(
                scene,
                p + R @ np.array([0.0, 0.0, 0.0285]),
                R,
                [0.056, 0.076, 0.0018],
                [0.06, 0.82, 0.52, 1.0],
            )
            # Barcode white stripe on +Z label
            _add_box(
                scene,
                p + R @ np.array([0.0, 0.025, 0.0305]),
                R,
                [0.036, 0.018, 0.0010],
                [0.97, 0.98, 1.00, 1.0],
            )
            # Bottom (-Z) upside-down marker (CORAL RED = Face Down)
            _add_box(
                scene,
                p + R @ np.array([0.0, 0.0, -0.0285]),
                R,
                [0.054, 0.074, 0.0018],
                [0.90, 0.26, 0.28, 1.0],
            )

    def _hud_s1(traj: dict[str, Any], idx: int, t: int):
        r22 = float(traj["metrics"]["ldot"][t, idx])
        py = float(traj["metrics"]["parcel_y"][t, idx])
        ok = r22 > 0.75
        stat = ("FLIPPED ✓", (5, 150, 105)) if ok else ("FACE DOWN", (180, 83, 9))
        return f"R22={r22:+.2f}  Y={py:+.2f}m  (Goal: R22>0.75)", stat

    frames, kfs = _render_pair_frames(
        vis_m,
        traj_l,
        traj_r,
        env_idx,
        dt_step=0.01,
        stride=2,
        fps=25,
        hold_last=18,
        cam_fn=lambda d, is_l: _make_cam([0.24, 0.03, 0.12], 1.04, 138, -26),
        decorate_fn=_decorate_s1,
        hud_fn=_hud_s1,
        left_title="AHAC (Diff MuJoCo)",
        left_subtitle=f"{st_l['steps']//1000}k steps · {st_l['pure_train_sec']:.1f}s train",
        left_batch_pill=f"64-Env: {traj_l['batch_success']*100:.0f}% | Ret {traj_l['batch_return']:.0f}",
        right_title="Black-Box PPO",
        right_subtitle=f"{st_r['steps']//1000}k steps · {st_r['pure_train_sec']:.1f}s train",
        right_batch_pill=f"64-Env: {traj_r['batch_success']*100:.0f}% | Ret {traj_r['batch_return']:.0f}",
    )
    out_mp4 = out_dir / "s1_bimanual_flip.mp4"
    encode_mp4_h264(frames, out_mp4, fps=25)
    eval_env.close()
    del eval_env, pol_l, pol_r, norm_l
    gc.collect()
    torch.cuda.empty_cache()

    info = {
        "video": out_mp4.name,
        "env_idx": env_idx,
        "left": {
            **st_l,
            "batch_return": round(traj_l["batch_return"], 2),
            "batch_success": round(traj_l["batch_success"], 4),
            "demo_return": round(float(traj_l["total_ret"][env_idx]), 2),
        },
        "right": {
            **st_r,
            "batch_return": round(traj_r["batch_return"], 2),
            "batch_success": round(traj_r["batch_success"], 4),
            "demo_return": round(float(traj_r["total_ret"][env_idx]), 2),
        },
    }
    print(f"  Saved {out_mp4.name} ({out_mp4.stat().st_size/1024:.0f} KB)", flush=True)
    return info, kfs


# ---- S2: 16-DOF Dexterous In-Hand Cube Spin ----
def record_s2(out_dir: Path) -> tuple[dict[str, Any], list[np.ndarray]]:
    print(
        "\n=== [2/6] S2: 16-DOF Dexterous In-Hand Cube Spin (CG-SHAC vs PPO) ===",
        flush=True,
    )
    pol_l, norm_l, st_l = train_diff_policy(
        s2_dex_inhand_cube,
        algo_mode="cg_shac",
        num_envs=256,
        total_steps=300_000,
        cosine_lr=False,
        seed=0,
        eval_interval=50_000,
        keep_best=True,
    )
    pol_r, st_r = train_ppo_policy(
        s2_dex_inhand_cube,
        num_envs=256,
        total_steps=300_000,
        seed=0,
        eval_interval=50_000,
        keep_best=True,
    )

    eval_env = s2_dex_inhand_cube.make_env(64, "fp32", seed=1000)
    traj_l = rollout_batch_trajectories(
        eval_env, pol_l, obs_normalizer=norm_l, seed=9999
    )
    traj_r = rollout_batch_trajectories(eval_env, pol_r, obs_normalizer=None, seed=9999)

    def _s2_filter(i: int) -> bool:
        spin_deg = float(np.degrees(traj_l["metrics"]["omega_z"][:, i].sum() * 0.01))
        return bool((not traj_l["term_seq"][:, i].any()) and spin_deg > 75.0)

    env_idx = _select_demo_env(traj_l, traj_r, extra_filter=_s2_filter)
    vis_m = _setup_studio_vis_model(eval_env.mj_model)
    cube_gid = _find_geom_id(vis_m, "cube_geom")

    for g in range(int(vis_m.ngeom)):
        nm = _geom_name(vis_m, g).lower()
        if "palm" in nm:
            vis_m.geom_rgba[g] = [0.26, 0.32, 0.42, 1.0]
        elif "cube" in nm:
            vis_m.geom_rgba[g] = [0.15, 0.18, 0.24, 1.0]  # Dark Rubik core frame
        elif "tip" in nm:
            vis_m.geom_rgba[g] = [
                0.14,
                0.78,
                0.96,
                1.0,
            ]  # Bright cyan tactile fingertips
        elif "mid" in nm:
            vis_m.geom_rgba[g] = [0.76, 0.83, 0.91, 1.0]
        else:
            vis_m.geom_rgba[g] = [0.56, 0.64, 0.75, 1.0]

    I3 = np.eye(3, dtype=np.float64)

    def _decorate_s2(
        scene: mujoco.MjvScene, d: mujoco.MjData, t: int, is_left: bool
    ) -> None:
        del t, is_left
        # Subtle pedestal disc under palm
        _add_cylinder(
            scene, [0.0, 0.0, -0.022], I3, 0.095, 0.008, [0.15, 0.20, 0.29, 1.0]
        )
        if cube_gid >= 0:
            p = d.geom_xpos[cube_gid]
            R = d.geom_xmat[cube_gid].reshape(3, 3)
            # 6 vibrant Rubik-style face stickers so rotation around +Z is unmistakable
            face_specs = [
                (
                    [+0.0285, 0, 0],
                    [0.0012, 0.022, 0.022],
                    [0.94, 0.27, 0.27, 1.0],
                ),  # +X Red
                (
                    [-0.0285, 0, 0],
                    [0.0012, 0.022, 0.022],
                    [0.96, 0.62, 0.05, 1.0],
                ),  # -X Amber
                (
                    [0, +0.0285, 0],
                    [0.022, 0.0012, 0.022],
                    [0.06, 0.78, 0.50, 1.0],
                ),  # +Y Emerald
                (
                    [0, -0.0285, 0],
                    [0.022, 0.0012, 0.022],
                    [0.23, 0.51, 0.96, 1.0],
                ),  # -Y Blue
                (
                    [0, 0, +0.0285],
                    [0.022, 0.022, 0.0012],
                    [0.96, 0.98, 1.00, 1.0],
                ),  # +Z White
                (
                    [0, 0, -0.0285],
                    [0.022, 0.022, 0.0012],
                    [0.58, 0.35, 0.96, 1.0],
                ),  # -Z Violet
            ]
            for off, sz, rgba in face_specs:
                _add_box(scene, p + R @ np.array(off), R, sz, rgba)
            # Bold pointer stripe on +Z face toward +X so spin angle pops out
            _add_box(
                scene,
                p + R @ np.array([0.008, 0.0, 0.0302]),
                R,
                [0.014, 0.0045, 0.0010],
                [0.05, 0.58, 0.45, 1.0],
            )

    def _hud_s2(traj: dict[str, Any], idx: int, t: int):
        wz = float(traj["metrics"]["omega_z"][t, idx])
        dist = float(traj["metrics"]["cube_dist"][t, idx]) * 100.0
        dropped = bool(traj["term_seq"][: t + 1, idx].any())
        cum_deg = float(
            np.degrees(traj["metrics"]["omega_z"][: t + 1, idx].sum() * 0.01)
        )
        if dropped:
            stat = ("DROPPED !", (220, 38, 38))
        elif wz > 0.8:
            stat = ("SPINNING ✓", (5, 150, 105))
        else:
            stat = ("STALLED", (180, 83, 9))
        return f"wz={wz:+.2f}rad/s  spin={cum_deg:+.0f}°  err={dist:.1f}cm", stat

    frames, kfs = _render_pair_frames(
        vis_m,
        traj_l,
        traj_r,
        env_idx,
        dt_step=0.01,
        stride=2,
        fps=25,
        hold_last=15,
        cam_fn=lambda d, is_l: _make_cam([0.0, 0.0, 0.045], 0.285, 42, -36),
        decorate_fn=_decorate_s2,
        hud_fn=_hud_s2,
        left_title="CG-SHAC (Diff MuJoCo)",
        left_subtitle=f"{st_l['steps']//1000}k steps · {st_l['pure_train_sec']:.1f}s train",
        left_batch_pill=f"64-Env: {traj_l['batch_success']*100:.0f}% | Ret {traj_l['batch_return']:.1f}",
        right_title="Black-Box PPO",
        right_subtitle=f"{st_r['steps']//1000}k steps · {st_r['pure_train_sec']:.1f}s train",
        right_batch_pill=f"64-Env: {traj_r['batch_success']*100:.0f}% | Ret {traj_r['batch_return']:.1f}",
    )
    out_mp4 = out_dir / "s2_dex_inhand_cube.mp4"
    encode_mp4_h264(frames, out_mp4, fps=25)
    eval_env.close()
    del eval_env, pol_l, pol_r, norm_l
    gc.collect()
    torch.cuda.empty_cache()

    info = {
        "video": out_mp4.name,
        "env_idx": env_idx,
        "left": {
            **st_l,
            "batch_return": round(traj_l["batch_return"], 2),
            "batch_success": round(traj_l["batch_success"], 4),
            "demo_return": round(float(traj_l["total_ret"][env_idx]), 2),
        },
        "right": {
            **st_r,
            "batch_return": round(traj_r["batch_return"], 2),
            "batch_success": round(traj_r["batch_success"], 4),
            "demo_return": round(float(traj_r["total_ret"][env_idx]), 2),
        },
    }
    print(f"  Saved {out_mp4.name} ({out_mp4.stat().st_size/1024:.0f} KB)", flush=True)
    return info, kfs


# ---- S3: 6-DOF 4mm Square Peg Insertion ----
def record_s3(out_dir: Path) -> tuple[dict[str, Any], list[np.ndarray]]:
    print(
        "\n=== [3/6] S3: 6-DOF 4mm Square Peg Insertion (CG-SHAC vs PPO) ===",
        flush=True,
    )
    pol_l, norm_l, st_l = train_diff_policy(
        s3_arm_peg_insert,
        algo_mode="cg_shac",
        num_envs=128,
        total_steps=150_000,
        cosine_lr=True,
        seed=0,
        eval_interval=25_000,
        keep_best=True,
    )
    pol_r, st_r = train_ppo_policy(
        s3_arm_peg_insert,
        num_envs=256,
        total_steps=150_000,
        seed=0,
        eval_interval=50_000,
        keep_best=True,
    )

    eval_env = s3_arm_peg_insert.make_env(64, "fp32", seed=1000)
    traj_l = rollout_batch_trajectories(
        eval_env, pol_l, obs_normalizer=norm_l, seed=9999
    )
    traj_r = rollout_batch_trajectories(eval_env, pol_r, obs_normalizer=None, seed=9999)

    env_idx = _select_demo_env(traj_l, traj_r)
    vis_m = _setup_studio_vis_model(eval_env.mj_model)
    peg_gid = _find_geom_id(vis_m, "peg_geom")

    for g in range(int(vis_m.ngeom)):
        nm = _geom_name(vis_m, g).lower()
        if "floor" in nm:
            vis_m.geom_rgba[g] = [0.15, 0.19, 0.27, 1.0]
        elif "socket_bottom" in nm:
            vis_m.geom_rgba[g] = [0.28, 0.34, 0.44, 1.0]
        elif "wall_ny" in nm or "wall_px" in nm:
            # Semi-transparent front socket walls so insertion depth is crystal clear!
            vis_m.geom_rgba[g] = [0.46, 0.56, 0.70, 0.34]
        elif "wall" in nm:
            vis_m.geom_rgba[g] = [0.38, 0.46, 0.58, 0.92]
        elif "peg" in nm:
            vis_m.geom_rgba[g] = [0.96, 0.68, 0.14, 1.0]  # Precision anodized gold peg
        else:
            vis_m.geom_rgba[g] = [0.7, 0.75, 0.8, 1.0]

    I3 = np.eye(3, dtype=np.float64)

    def _decorate_s3(
        scene: mujoco.MjvScene, d: mujoco.MjData, t: int, is_left: bool
    ) -> None:
        del t, is_left
        _add_floor_grid(scene, 0.0, 0.0, 0.30, 0.30, 0.04, z=0.0005, thick=0.0012)
        # Emerald glowing socket seat pad at z=0.0055
        _add_box(
            scene,
            [0.0, 0.0, 0.006],
            I3,
            [0.022, 0.022, 0.0015],
            [0.06, 0.82, 0.52, 0.95],
        )
        if peg_gid >= 0:
            p = d.geom_xpos[peg_gid]
            R = d.geom_xmat[peg_gid].reshape(3, 3)
            # Dark compliant robotic wrist flange & vertical spindle above peg
            _add_cylinder(
                scene,
                p + R @ np.array([0.0, 0.0, 0.052]),
                R,
                0.026,
                0.011,
                [0.20, 0.25, 0.34, 1.0],
            )
            _add_cylinder(
                scene,
                p + R @ np.array([0.0, 0.0, 0.098]),
                R,
                0.012,
                0.038,
                [0.52, 0.60, 0.72, 1.0],
            )
            # Alignment marker bar on peg +X face
            _add_box(
                scene,
                p + R @ np.array([0.0206, 0.0, 0.0]),
                R,
                [0.0010, 0.0045, 0.036],
                [0.98, 0.98, 1.00, 1.0],
            )

    def _hud_s3(traj: dict[str, Any], idx: int, t: int):
        tz = float(traj["metrics"]["tip_z"][t, idx]) * 1000.0
        dxy = float(traj["metrics"]["d_xy"][t, idx]) * 1000.0
        fn = float(traj["metrics"]["fn_tot"][t, idx])
        ok = bool(traj["succ_seq"][t, idx])
        if ok:
            stat = ("INSERTED ✓", (5, 150, 105))
        elif fn > 12.0:
            stat = ("JAMMED !", (220, 38, 38))
        else:
            stat = ("ALIGNING", (180, 83, 9))
        return f"tip_z={tz:4.1f}mm  d_xy={dxy:4.1f}mm  Fn={fn:4.1f}N", stat

    frames, kfs = _render_pair_frames(
        vis_m,
        traj_l,
        traj_r,
        env_idx,
        dt_step=0.01,
        stride=2,
        fps=25,
        hold_last=18,
        cam_fn=lambda d, is_l: _make_cam([0.0, 0.0, 0.062], 0.34, 132, -24),
        decorate_fn=_decorate_s3,
        hud_fn=_hud_s3,
        left_title="CG-SHAC (Diff MuJoCo)",
        left_subtitle=f"{st_l['steps']//1000}k steps · {st_l['pure_train_sec']:.1f}s train",
        left_batch_pill=f"64-Env: {traj_l['batch_success']*100:.0f}% | Ret {traj_l['batch_return']:.0f}",
        right_title="Black-Box PPO",
        right_subtitle=f"{st_r['steps']//1000}k steps · {st_r['pure_train_sec']:.1f}s train",
        right_batch_pill=f"64-Env: {traj_r['batch_success']*100:.0f}% | Ret {traj_r['batch_return']:.0f}",
    )
    out_mp4 = out_dir / "s3_arm_peg_insert.mp4"
    encode_mp4_h264(frames, out_mp4, fps=25)
    eval_env.close()
    del eval_env, pol_l, pol_r, norm_l
    gc.collect()
    torch.cuda.empty_cache()

    info = {
        "video": out_mp4.name,
        "env_idx": env_idx,
        "left": {
            **st_l,
            "batch_return": round(traj_l["batch_return"], 2),
            "batch_success": round(traj_l["batch_success"], 4),
            "demo_return": round(float(traj_l["total_ret"][env_idx]), 2),
        },
        "right": {
            **st_r,
            "batch_return": round(traj_r["batch_return"], 2),
            "batch_success": round(traj_r["batch_success"], 4),
            "demo_return": round(float(traj_r["total_ret"][env_idx]), 2),
        },
    }
    print(f"  Saved {out_mp4.name} ({out_mp4.stat().st_size/1024:.0f} KB)", flush=True)
    return info, kfs


# ---- S4: 18-DOF Quadruped Agile Velocity Tracking ----
def record_s4(out_dir: Path) -> tuple[dict[str, Any], list[np.ndarray]]:
    print(
        "\n=== [4/6] S4: 18-DOF Quadruped Agile Velocity Tracking (CG-SHAC vs PPO) ===",
        flush=True,
    )
    pol_l, norm_l, st_l = train_diff_policy(
        s4_quadruped_track,
        algo_mode="cg_shac",
        num_envs=64,
        total_steps=250_000,
        cosine_lr=True,
        seed=0,
        eval_interval=50_000,
        keep_best=True,
    )
    pol_r, st_r = train_ppo_policy(
        s4_quadruped_track,
        num_envs=256,
        total_steps=250_000,
        seed=0,
        eval_interval=50_000,
        keep_best=True,
    )

    eval_env = s4_quadruped_track.make_env(64, "fp32", seed=1000)
    traj_l = rollout_batch_trajectories(
        eval_env, pol_l, obs_normalizer=norm_l, seed=9999
    )
    traj_r = rollout_batch_trajectories(eval_env, pol_r, obs_normalizer=None, seed=9999)

    env_idx = _select_demo_env(traj_l, traj_r)
    vis_m = _setup_studio_vis_model(eval_env.mj_model)
    trunk_bid = _find_body_id(vis_m, "trunk")
    leg_bids = {}
    for leg in ("fl", "fr", "rl", "rr"):
        leg_bids[leg] = (
            _find_body_id(vis_m, f"{leg}_hip"),
            _find_body_id(vis_m, f"{leg}_thigh"),
            _find_body_id(vis_m, f"{leg}_calf"),
            _find_geom_id(vis_m, f"{leg}_foot"),
        )

    for g in range(int(vis_m.ngeom)):
        nm = _geom_name(vis_m, g).lower()
        if "floor" in nm:
            vis_m.geom_rgba[g] = [0.14, 0.19, 0.27, 1.0]
        elif "foot" in nm:
            vis_m.geom_rgba[g] = [0.06, 0.80, 0.56, 1.0]

    I3 = np.eye(3, dtype=np.float64)

    def _decorate_s4(
        scene: mujoco.MjvScene, d: mujoco.MjData, t: int, is_left: bool
    ) -> None:
        del t
        tp = d.xpos[trunk_bid]
        tR = d.xmat[trunk_bid].reshape(3, 3)

        # Moving floor grid + bright 0.5m distance markers so 1.2 m/s sprint pops visually
        cx = round(float(tp[0]) * 2.0) / 2.0
        cy = round(float(tp[1]) * 2.0) / 2.0
        _add_floor_grid(scene, cx, cy, 2.0, 1.2, 0.25, z=0.001, thick=0.004)
        for mx in np.arange(math.floor(cx - 2.0), cx + 2.5, 0.5):
            _add_box(
                scene,
                [mx, cy, 0.0016],
                I3,
                [0.012, 0.90, 0.0008],
                [0.22, 0.58, 0.84, 0.65],
            )

        # Sleek quadruped trunk chassis + glowing front visor (+X)
        accent = [0.06, 0.82, 0.56, 1.0] if is_left else [0.96, 0.62, 0.05, 1.0]
        _add_box(scene, tp, tR, [0.21, 0.095, 0.044], [0.18, 0.24, 0.34, 1.0])
        _add_box(
            scene,
            tp + tR @ np.array([0.0, 0.0, 0.046]),
            tR,
            [0.16, 0.072, 0.006],
            accent,
        )
        # Glowing front visor nose at +X
        _add_box(
            scene,
            tp + tR @ np.array([0.212, 0.0, 0.006]),
            tR,
            [0.012, 0.068, 0.022],
            [0.22, 0.82, 0.98, 1.0],
        )

        # 4 articulated legs: hip hubs, silver thighs, knee spheres, dark slate calves
        for leg, (b_hip, b_thigh, b_calf, g_foot) in leg_bids.items():
            if b_hip < 0 or b_thigh < 0 or b_calf < 0 or g_foot < 0:
                continue
            p_hip = d.xpos[b_hip]
            p_thigh = d.xpos[b_thigh]
            p_calf = d.xpos[b_calf]
            p_foot = d.geom_xpos[g_foot]
            _add_sphere(scene, p_hip, 0.032, [0.32, 0.40, 0.52, 1.0])
            _add_capsule(scene, p_hip, p_thigh, 0.022, [0.42, 0.50, 0.62, 1.0])
            _add_capsule(scene, p_thigh, p_calf, 0.024, [0.84, 0.88, 0.94, 1.0])
            _add_sphere(scene, p_calf, 0.027, accent)
            _add_capsule(scene, p_calf, p_foot, 0.019, [0.26, 0.33, 0.45, 1.0])

    def _cam_s4(d: mujoco.MjData, is_left: bool) -> mujoco.MjvCamera:
        del is_left
        tp = d.xpos[trunk_bid]
        return _make_cam([float(tp[0]) + 0.14, float(tp[1]), 0.22], 1.28, 118, -16)

    def _hud_s4(traj: dict[str, Any], idx: int, t: int):
        vx = float(traj["metrics"]["vx"][t, idx])
        hz = float(traj["metrics"]["height"][t, idx])
        fallen = bool(traj["term_seq"][: t + 1, idx].any())
        if fallen:
            stat = ("FALLEN !", (220, 38, 38))
        elif vx > 0.8:
            stat = ("SPRINT ✓", (5, 150, 105))
        else:
            stat = ("SLOW", (180, 83, 9))
        return f"vx={vx:+.2f}m/s (Goal 1.20)  h={hz:.2f}m", stat

    frames, kfs = _render_pair_frames(
        vis_m,
        traj_l,
        traj_r,
        env_idx,
        dt_step=0.01,
        stride=2,
        fps=30,
        hold_last=15,
        cam_fn=_cam_s4,
        decorate_fn=_decorate_s4,
        hud_fn=_hud_s4,
        left_title="CG-SHAC B=64 (Diff MuJoCo)",
        left_subtitle=f"{st_l['steps']//1000}k steps · {st_l['pure_train_sec']:.1f}s train",
        left_batch_pill=f"64-Env: {traj_l['batch_success']*100:.0f}% | Ret {traj_l['batch_return']:.0f}",
        right_title="Black-Box PPO",
        right_subtitle=f"{st_r['steps']//1000}k steps · {st_r['pure_train_sec']:.1f}s train",
        right_batch_pill=f"64-Env: {traj_r['batch_success']*100:.0f}% | Ret {traj_r['batch_return']:.0f}",
    )
    out_mp4 = out_dir / "s4_quadruped_track.mp4"
    encode_mp4_h264(frames, out_mp4, fps=30)
    eval_env.close()
    del eval_env, pol_l, pol_r, norm_l
    gc.collect()
    torch.cuda.empty_cache()

    info = {
        "video": out_mp4.name,
        "env_idx": env_idx,
        "left": {
            **st_l,
            "batch_return": round(traj_l["batch_return"], 2),
            "batch_success": round(traj_l["batch_success"], 4),
            "demo_return": round(float(traj_l["total_ret"][env_idx]), 2),
        },
        "right": {
            **st_r,
            "batch_return": round(traj_r["batch_return"], 2),
            "batch_success": round(traj_r["batch_success"], 4),
            "demo_return": round(float(traj_r["total_ret"][env_idx]), 2),
        },
    }
    print(f"  Saved {out_mp4.name} ({out_mp4.stat().st_size/1024:.0f} KB)", flush=True)
    return info, kfs


# ---- Shared Force-Slide Decorator (S5 & S5b) ----
def _make_force_slide_decorator(
    vis_m: mujoco.MjModel,
    target_xy: np.ndarray,
    traj_l: dict[str, Any],
    traj_r: dict[str, Any],
    env_idx: int,
    *,
    heavy_mode: bool = False,
):
    tip_gid = _find_geom_id(vis_m, "tip_geom")
    box_gid = _find_geom_id(vis_m, "box_geom")

    for g in range(int(vis_m.ngeom)):
        nm = _geom_name(vis_m, g).lower()
        if "floor" in nm:
            vis_m.geom_rgba[g] = (
                [0.22, 0.19, 0.16, 1.0] if heavy_mode else [0.16, 0.21, 0.29, 1.0]
            )
        elif "box" in nm:
            vis_m.geom_rgba[g] = (
                [0.24, 0.27, 0.33, 1.0] if heavy_mode else [0.22, 0.49, 0.90, 1.0]
            )
        elif "tip" in nm:
            vis_m.geom_rgba[g] = [0.94, 0.30, 0.32, 1.0]

    I3 = np.eye(3, dtype=np.float64)
    gx, gy = float(target_xy[env_idx, 0]), float(target_xy[env_idx, 1])

    def _decorate(
        scene: mujoco.MjvScene, d: mujoco.MjData, t: int, is_left: bool
    ) -> None:
        _add_floor_grid(scene, 0.15, 0.0, 0.55, 0.45, 0.08, z=0.0008, thick=0.002)
        # Emerald glowing goal target pad on floor
        _add_cylinder(
            scene, [gx, gy, 0.0018], I3, 0.105, 0.0014, [0.06, 0.80, 0.52, 0.50]
        )
        _add_cylinder(
            scene, [gx, gy, 0.0028], I3, 0.025, 0.0015, [0.35, 0.98, 0.72, 0.95]
        )
        if box_gid >= 0:
            bp = d.geom_xpos[box_gid]
            bR = d.geom_xmat[box_gid].reshape(3, 3)
            # Top-face bullseye / heavy-payload hazard stripes
            _add_box(
                scene,
                bp + bR @ np.array([0.0, 0.0, 0.0608]),
                bR,
                [0.055, 0.055, 0.0012],
                [0.96, 0.72, 0.12, 1.0] if heavy_mode else [0.92, 0.96, 1.00, 0.95],
            )
            if heavy_mode:
                _add_box(
                    scene,
                    bp + bR @ np.array([0.0, 0.0, 0.0615]),
                    bR,
                    [0.032, 0.032, 0.0012],
                    [0.16, 0.18, 0.22, 1.0],
                )
        if tip_gid >= 0:
            tp = d.geom_xpos[tip_gid]
            # Vertical Cartesian force probe shaft + collar
            _add_cylinder(
                scene,
                tp + np.array([0.0, 0.0, 0.065]),
                I3,
                0.024,
                0.014,
                [0.22, 0.28, 0.38, 1.0],
            )
            _add_cylinder(
                scene,
                tp + np.array([0.0, 0.0, 0.135]),
                I3,
                0.013,
                0.065,
                [0.68, 0.75, 0.84, 1.0],
            )
            # Live force feedback ring on collar: Emerald when ~6N, Amber when weak, Red when 0N slip!
            tr = traj_l if is_left else traj_r
            fn = float(tr["metrics"]["fn_tip"][t, env_idx])
            if abs(fn - 6.0) <= 1.5:
                f_rgba = [0.06, 0.88, 0.56, 1.0]
            elif fn > 1.5:
                f_rgba = [0.96, 0.65, 0.08, 1.0]
            else:
                f_rgba = [0.94, 0.24, 0.26, 1.0]
            _add_cylinder(
                scene, tp + np.array([0.0, 0.0, 0.050]), I3, 0.032, 0.005, f_rgba
            )

    return _decorate


# ---- S5: Force-Controlled 6N Box Slide ----
def record_s5(out_dir: Path) -> tuple[dict[str, Any], list[np.ndarray]]:
    print(
        "\n=== [5/6] S5: Force-Controlled 6N Box Slide (CG-SHAC vs PPO) ===", flush=True
    )
    pol_l, norm_l, st_l = train_diff_policy(
        s5_force_slide,
        algo_mode="cg_shac",
        num_envs=64,
        total_steps=250_000,
        cosine_lr=True,
        seed=0,
        eval_interval=50_000,
        keep_best=True,
    )
    pol_r, st_r = train_ppo_policy(
        s5_force_slide,
        num_envs=256,
        total_steps=250_000,
        seed=0,
        eval_interval=50_000,
        keep_best=True,
    )

    eval_env = s5_force_slide.make_env(64, "fp32", seed=1000)
    traj_l = rollout_batch_trajectories(
        eval_env, pol_l, obs_normalizer=norm_l, seed=9999
    )
    traj_r = rollout_batch_trajectories(eval_env, pol_r, obs_normalizer=None, seed=9999)

    env_idx = _select_demo_env(traj_l, traj_r)
    vis_m = _setup_studio_vis_model(eval_env.mj_model)
    dec = _make_force_slide_decorator(
        vis_m, traj_l["target_xy"], traj_l, traj_r, env_idx, heavy_mode=False
    )

    def _hud_s5(traj: dict[str, Any], idx: int, t: int):
        fn = float(traj["metrics"]["fn_tip"][t, idx])
        dist = float(traj["metrics"]["box_dist"][t, idx]) * 100.0
        ok = bool(traj["succ_seq"][t, idx])
        if ok:
            stat = ("LOCKED ✓", (5, 150, 105))
        elif fn < 1.0:
            stat = ("SLIPPED !", (220, 38, 38))
        elif abs(fn - 6.0) <= 1.5:
            stat = ("6N DRAG", (14, 116, 144))
        else:
            stat = ("FORCE ERR", (180, 83, 9))
        return f"Fn={fn:4.1f}N (Goal 6.0N)  dist={dist:4.1f}cm", stat

    frames, kfs = _render_pair_frames(
        vis_m,
        traj_l,
        traj_r,
        env_idx,
        dt_step=0.01,
        stride=2,
        fps=25,
        hold_last=18,
        cam_fn=lambda d, is_l: _make_cam([0.14, 0.0, 0.08], 0.80, 128, -28),
        decorate_fn=dec,
        hud_fn=_hud_s5,
        left_title="CG-SHAC B=64 (Diff MuJoCo)",
        left_subtitle=f"{st_l['steps']//1000}k steps · {st_l['pure_train_sec']:.1f}s train",
        left_batch_pill=f"64-Env: {traj_l['batch_success']*100:.0f}% | Ret {traj_l['batch_return']:.0f}",
        right_title="Black-Box PPO",
        right_subtitle=f"{st_r['steps']//1000}k steps · {st_r['pure_train_sec']:.1f}s train",
        right_batch_pill=f"64-Env: {traj_r['batch_success']*100:.0f}% | Ret {traj_r['batch_return']:.0f}",
    )
    out_mp4 = out_dir / "s5_force_slide.mp4"
    encode_mp4_h264(frames, out_mp4, fps=25)
    eval_env.close()
    del eval_env, pol_l, pol_r, norm_l
    gc.collect()
    torch.cuda.empty_cache()

    info = {
        "video": out_mp4.name,
        "env_idx": env_idx,
        "left": {
            **st_l,
            "batch_return": round(traj_l["batch_return"], 2),
            "batch_success": round(traj_l["batch_success"], 4),
            "demo_return": round(float(traj_l["total_ret"][env_idx]), 2),
        },
        "right": {
            **st_r,
            "batch_return": round(traj_r["batch_return"], 2),
            "batch_success": round(traj_r["batch_success"], 4),
            "demo_return": round(float(traj_r["total_ret"][env_idx]), 2),
        },
    }
    print(f"  Saved {out_mp4.name} ({out_mp4.stat().st_size/1024:.0f} KB)", flush=True)
    return info, kfs


# ---- S5b: Grad-AdvDR-SHAC vs Nominal-SHAC on Adversarial Worst Corner ----
def record_s5b(out_dir: Path) -> tuple[dict[str, Any], list[np.ndarray]]:
    print(
        "\n=== [6/6] S5b: Grad-AdvDR-SHAC vs Nominal-SHAC (Adversarial Worst Corner) ===",
        flush=True,
    )
    dev = torch.device("cuda:0")
    pol_adv, norm_adv, info_adv = s5b_grad_advdr_sysid._train_single_policy(
        "grad_advdr",
        num_envs=64,
        eval_envs=64,
        horizon=16,
        num_updates=200,
        actor_lr=1.5e-3,
        critic_lr=3.0e-3,
        adv_interval=2,
        adv_alpha=0.10,
        adv_warmup_updates=40,
        adv_frac=0.50,
        adv_reseed_every_adv=4,
        adv_reseed_frac=0.25,
        precision_mode="fp32_refined",
        device=dev,
        seed=0,
    )
    pol_nom, norm_nom, info_nom = s5b_grad_advdr_sysid._train_single_policy(
        "nominal",
        num_envs=64,
        eval_envs=64,
        horizon=16,
        num_updates=200,
        actor_lr=1.5e-3,
        critic_lr=3.0e-3,
        adv_interval=2,
        adv_alpha=0.10,
        adv_warmup_updates=40,
        adv_frac=0.50,
        adv_reseed_every_adv=4,
        adv_reseed_frac=0.25,
        precision_mode="fp32_refined",
        device=dev,
        seed=0,
    )

    # Evaluate BOTH on Regime 5 Adversarial Worst Corner: 1.8kg, floor_mu=0.16, tip_mu=0.65, kp=0.65x
    worst_phi = torch.tensor((1.80, 0.16, 0.65, 0.65), dtype=torch.float32, device=dev)
    eval_env = s5b_grad_advdr_sysid.ParameterizedForceSlideBoxEnv(
        num_envs=64, precision_mode="fp32", device=dev, seed=1000
    )
    eval_env.set_phi(worst_phi)

    traj_l = rollout_batch_trajectories(
        eval_env, pol_adv, obs_normalizer=norm_adv, seed=9999
    )
    traj_r = rollout_batch_trajectories(
        eval_env, pol_nom, obs_normalizer=norm_nom, seed=9999
    )

    # Pick an env where Grad-AdvDR maintains solid contact & beats Nominal cleanly
    mean_fn_l = traj_l["metrics"]["fn_tip"].mean(axis=0)
    mean_fn_r = traj_r["metrics"]["fn_tip"].mean(axis=0)
    env_idx = int(
        np.argmax(
            (traj_l["total_ret"] - traj_r["total_ret"]) + 30.0 * (mean_fn_l - mean_fn_r)
        )
    )

    vis_m = _setup_studio_vis_model(eval_env.mj_model)
    dec = _make_force_slide_decorator(
        vis_m, traj_l["target_xy"], traj_l, traj_r, env_idx, heavy_mode=True
    )

    def _hud_s5b(traj: dict[str, Any], idx: int, t: int):
        fn = float(traj["metrics"]["fn_tip"][t, idx])
        dist = float(traj["metrics"]["box_dist"][t, idx]) * 100.0
        if fn >= 4.0:
            stat = ("CONTACT HELD ✓", (5, 150, 105))
        elif fn >= 1.5:
            stat = ("SLIPPING", (180, 83, 9))
        else:
            stat = ("LOST CONTACT !", (220, 38, 38))
        return f"Fn={fn:4.1f}N (1.8kg Worst)  dist={dist:4.1f}cm", stat

    batch_fn_l = float(mean_fn_l.mean())
    batch_fn_r = float(mean_fn_r.mean())

    frames, kfs = _render_pair_frames(
        vis_m,
        traj_l,
        traj_r,
        env_idx,
        dt_step=0.01,
        stride=2,
        fps=25,
        hold_last=18,
        cam_fn=lambda d, is_l: _make_cam([0.14, 0.0, 0.08], 0.80, 128, -28),
        decorate_fn=dec,
        hud_fn=_hud_s5b,
        left_title="Grad-AdvDR-SHAC (Diff Params)",
        left_subtitle=f"Worst Corner: 1.8kg · μ=0.16/0.65 · 0.65×kp",
        left_batch_pill=f"Mean Fn {batch_fn_l:.1f}N | Ret {traj_l['batch_return']:.0f}",
        right_title="Nominal-SHAC (No AdvDR)",
        right_subtitle=f"Same Worst Corner · {info_nom['env_steps']//1000}k steps",
        right_batch_pill=f"Mean Fn {batch_fn_r:.1f}N | Ret {traj_r['batch_return']:.0f}",
    )
    out_mp4 = out_dir / "s5b_advdr_worst_corner.mp4"
    encode_mp4_h264(frames, out_mp4, fps=25)
    eval_env.close()
    del eval_env, pol_adv, pol_nom, norm_adv, norm_nom
    gc.collect()
    torch.cuda.empty_cache()

    info = {
        "video": out_mp4.name,
        "env_idx": env_idx,
        "left": {
            "algo": "grad_advdr",
            "steps": info_adv["env_steps"],
            "wall_sec": info_adv["wall_sec"],
            "batch_return": round(traj_l["batch_return"], 2),
            "batch_fn_tip": round(batch_fn_l, 2),
            "demo_return": round(float(traj_l["total_ret"][env_idx]), 2),
        },
        "right": {
            "algo": "nominal",
            "steps": info_nom["env_steps"],
            "wall_sec": info_nom["wall_sec"],
            "batch_return": round(traj_r["batch_return"], 2),
            "batch_fn_tip": round(batch_fn_r, 2),
            "demo_return": round(float(traj_r["total_ret"][env_idx]), 2),
        },
    }
    print(f"  Saved {out_mp4.name} ({out_mp4.stat().st_size/1024:.0f} KB)", flush=True)
    return info, kfs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-dir",
        type=str,
        default="outputs/diff_mujoco_rl_bench/videos",
    )
    parser.add_argument(
        "--tasks",
        type=str,
        default="s1,s2,s3,s4,s5,s5b",
    )
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    want = [t.strip() for t in args.tasks.split(",") if t.strip()]

    dispatch = {
        "s1": record_s1,
        "s2": record_s2,
        "s3": record_s3,
        "s4": record_s4,
        "s5": record_s5,
        "s5b": record_s5b,
    }

    t_start = time.perf_counter()
    # Merge into existing video_metrics.json so partial re-renders preserve other tasks
    meta_path = out_dir / "video_metrics.json"
    all_meta: dict[str, Any] = (
        json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    )
    grid_rows: list[list[np.ndarray]] = []
    for k in want:
        info, kfs = dispatch[k](out_dir)
        all_meta[k] = info
        grid_rows.append(kfs)

    # Save JSON metadata
    meta_path.write_text(json.dumps(all_meta, indent=2), encoding="utf-8")

    # Save updated contact sheet for rendered tasks
    if grid_rows:
        tw, th = 480, 224
        grid = Image.new("RGB", (tw * 3, th * len(grid_rows)), (11, 17, 32))
        for r_idx, row in enumerate(grid_rows):
            for c_idx, fr in enumerate(row):
                thumb = Image.fromarray(fr).resize((tw, th), Image.Resampling.LANCZOS)
                grid.paste(thumb, (c_idx * tw, r_idx * th))
        grid_name = (
            "videos_preview_grid.png"
            if len(want) == 6
            else f"preview_{'_'.join(want)}.png"
        )
        grid.save(out_dir / grid_name, optimize=True)

    print(
        f"\nALL DONE in {time.perf_counter() - t_start:.1f}s! Outputs in {out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
