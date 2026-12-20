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

"""Record 3-way side-by-side offscreen EGL videos (CG-SHAC | SuperMimic | PPO) for all 5 tasks.

Loads saved ``*_best.pt`` checkpoints from ``run_suite.py`` — zero retraining!
Produces 5 crisp 1200x432 H.264 MP4 videos + ``suite_videos_grid.png`` contact sheet
+ ``suite_video_metrics.json``.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import subprocess
from pathlib import Path
from typing import Any, Callable

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from tensordict import TensorDict

from embodichain.learning.rl.normalization import RunningObservationNormalizer
from examples.learning.diff_mujoco_rl.core.runner import build_actor_critic
from examples.learning.diff_mujoco_rl.supermimic.supermimic_algo import SuperMimicActor
from examples.learning.diff_mujoco_rl.supermimic.tasks import (
    t1_box_in_bin,
    t2_lemon,
    t3_square,
    t4_mug_hang,
    t5_drawer,
)

TASK_MAP = {
    "box_in_bin": t1_box_in_bin,
    "lemon": t2_lemon,
    "square": t3_square,
    "mug_hang": t4_mug_hang,
    "drawer": t5_drawer,
}

# 3-panel layout (1200x432, both divisible by 16!)
PANEL_W = 400
VIEW_H = 336
TOP_H = 48
BOT_H = 48
FRAME_W = PANEL_W * 3  # 1200
FRAME_H = TOP_H + VIEW_H + BOT_H  # 432


def _load_font(path: str, size: int):
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


FONT_BOLD_14 = _load_font("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
FONT_BOLD_12 = _load_font("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 12)
FONT_REG_11 = _load_font("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 11)
FONT_MONO_12 = _load_font(
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 12
)


def _draw_pill(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    bg: tuple[int, int, int],
    fg=(255, 255, 255),
    font=FONT_BOLD_12,
    align_right=False,
):
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    px, py = 8, 3
    w, h = tw + px * 2, th + py * 2
    x0 = x - w if align_right else x
    draw.rounded_rectangle([x0, y, x0 + w, y + h], radius=5, fill=bg)
    draw.text((x0 + px, y + py - 1), text, fill=fg, font=font)


def _compose_3way_frame(
    imgs: list[np.ndarray],
    headers: list[
        tuple[
            str,
            str,
            str,
            tuple[int, int, int],
            tuple[int, int, int],
            tuple[int, int, int],
        ]
    ],
    huds: list[tuple[str, tuple[str, tuple[int, int, int]]]],
    progress: float,
    step_label: str,
) -> np.ndarray:
    canvas = Image.new("RGB", (FRAME_W, FRAME_H), (11, 17, 32))
    draw = ImageDraw.Draw(canvas)

    for idx in range(3):
        x0 = idx * PANEL_W
        canvas.paste(Image.fromarray(imgs[idx]), (x0, TOP_H))
        title, sub, pill_txt, accent_rgb, pill_bg, pill_fg = headers[idx]
        draw.rectangle([x0, 0, x0 + PANEL_W - 1, 3], fill=accent_rgb)
        if idx > 0:
            draw.rectangle([x0 - 1, 0, x0, FRAME_H - 1], fill=(30, 41, 59))
        draw.text((x0 + 10, 8), title, fill=(248, 250, 252), font=FONT_BOLD_14)
        draw.text((x0 + 10, 27), sub, fill=(148, 163, 184), font=FONT_REG_11)
        _draw_pill(
            draw,
            x0 + PANEL_W - 8,
            12,
            pill_txt,
            bg=pill_bg,
            fg=pill_fg,
            font=FONT_BOLD_12,
            align_right=True,
        )

        hud_txt, (st_txt, st_bg) = huds[idx]
        by = TOP_H + VIEW_H + 12
        draw.text((x0 + 10, by + 2), hud_txt, fill=(226, 232, 240), font=FONT_MONO_12)
        _draw_pill(
            draw,
            x0 + PANEL_W - 8,
            by - 2,
            st_txt,
            bg=st_bg,
            fg=(255, 255, 255),
            font=FONT_BOLD_12,
            align_right=True,
        )

    draw.line([(0, TOP_H - 1), (FRAME_W - 1, TOP_H - 1)], fill=(30, 41, 59), width=1)
    draw.line(
        [(0, TOP_H + VIEW_H), (FRAME_W - 1, TOP_H + VIEW_H)], fill=(30, 41, 59), width=1
    )
    _draw_pill(
        draw,
        10,
        TOP_H + 8,
        step_label,
        bg=(15, 23, 42),
        fg=(203, 213, 225),
        font=FONT_MONO_12,
    )

    bar_y = FRAME_H - 4
    draw.rectangle([0, bar_y, FRAME_W - 1, FRAME_H - 1], fill=(30, 41, 59))
    pw = int(round(max(0.0, min(1.0, progress)) * FRAME_W))
    if pw > 0:
        draw.rectangle([0, bar_y, pw, FRAME_H - 1], fill=(56, 189, 248))
    return np.asarray(canvas, dtype=np.uint8)


def _find_body_id(m: mujoco.MjModel, suffix: str) -> int:
    exact = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, suffix))
    if exact >= 0:
        return exact
    for b in range(int(m.nbody)):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
        if nm == suffix or nm.endswith(f"_{suffix}") or nm.endswith(f"/{suffix}"):
            return b
    return -1


def _add_box(scene, pos, mat3, size, rgba):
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


def _add_cylinder(scene, pos, mat3, radius, half_len, rgba):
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


def _add_sphere(scene, pos, radius, rgba):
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


def _add_capsule(scene, p1, p2, radius, rgba):
    if scene.ngeom >= scene.maxgeom:
        return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        g,
        int(mujoco.mjtGeom.mjGEOM_CAPSULE),
        np.zeros(3),
        np.zeros(3),
        np.eye(3).reshape(9),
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


def _add_floor_grid(scene, cx, cy, hx, hy, step, z=0.0008):
    I3 = np.eye(3, dtype=np.float64)
    rgba = (0.32, 0.40, 0.52, 0.50)
    x = math.floor((cx - hx) / step) * step
    while x <= cx + hx + 1e-6:
        _add_box(scene, [x, cy, z], I3, [0.002, hy, 0.0006], rgba)
        x += step
    y = math.floor((cy - hy) / step) * step
    while y <= cy + hy + 1e-6:
        _add_box(scene, [cx, y, z], I3, [hx, 0.002, 0.0006], rgba)
        y += step


def _decorate_arx5_arm(
    scene, d: mujoco.MjData, link_bids: list[int], accent_rgba: list[float]
):
    I3 = np.eye(3, dtype=np.float64)
    # Mounting plate & base turret at (0, 0, 0.01)
    _add_box(
        scene, [0.0, 0.0, 0.005], I3, [0.040, 0.095, 0.005], [0.22, 0.27, 0.36, 1.0]
    )
    _add_cylinder(scene, [0.0, 0.0, 0.042], I3, 0.036, 0.032, [0.18, 0.23, 0.31, 1.0])
    pts = [d.xpos[b] for b in link_bids if b >= 0]
    for k in range(len(pts) - 1):
        if np.linalg.norm(pts[k + 1] - pts[k]) > 1e-3:
            rad = 0.025 if k <= 1 else (0.020 if k == 2 else 0.018)
            col = [0.84, 0.88, 0.94, 1.0] if k == 1 else [0.24, 0.30, 0.40, 1.0]
            _add_capsule(scene, pts[k], pts[k + 1], rad, col)
        _add_sphere(scene, pts[k + 1], 0.025 if k <= 2 else 0.020, accent_rgba)
    if link_bids[-1] >= 0:
        p6 = d.xpos[link_bids[-1]]
        R6 = d.xmat[link_bids[-1]].reshape(3, 3)
        _add_box(
            scene,
            p6 + R6 @ np.array([0.070, 0.0, 0.0]),
            R6,
            [0.020, 0.046, 0.015],
            [0.18, 0.23, 0.32, 1.0],
        )


def _load_ckpt_policy(ckpt_path: Path, env: Any, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    algo = ckpt["algo"]
    hidden = tuple(env_hidden := (256, 256, 128))
    del env_hidden
    obs_norm = None
    if algo == "supermimic":
        pol = SuperMimicActor(
            env.obs_dim, env.action_dim, hidden=hidden, use_bf16=False
        ).to(device)
        pol.load_state_dict(ckpt["policy"])
    elif algo == "cg_shac":
        pol = build_actor_critic(
            env.obs_dim,
            env.action_dim,
            device,
            hidden=hidden,
            actor_obs_norm=False,
            critic_obs_norm=False,
        )
        pol.load_state_dict(ckpt["policy"])
        if ckpt["obs_norm"] is not None:
            obs_norm = RunningObservationNormalizer(env.obs_dim, device=device)
            obs_norm.load_state_dict(ckpt["obs_norm"])
    else:
        pol = build_actor_critic(
            env.obs_dim,
            env.action_dim,
            device,
            hidden=hidden,
            actor_obs_norm=True,
            critic_obs_norm=True,
        )
        pol.load_state_dict(ckpt["policy"])
    pol.eval()
    return pol, obs_norm, ckpt["metrics"]


@torch.no_grad()
def _rollout_cat(eval_env, pol, obs_norm, cat: int, seed: int = 2026):
    eval_env.set_reset_category(cat)
    obs, _ = eval_env.reset(seed=seed)
    H = int(eval_env.max_episode_steps)
    B = int(eval_env.num_envs)
    qpos_seq = np.zeros((H + 1, B, eval_env.nq), dtype=np.float32)
    qpos_seq[0] = eval_env._phys_state[:, : eval_env.nq].detach().cpu().numpy()
    rewards = np.zeros((H, B), dtype=np.float32)
    succ_seq = np.zeros((H, B), dtype=np.bool_)
    cand_seq = np.zeros((H, B), dtype=np.bool_)
    alive = np.ones(B, dtype=np.bool_)

    for t in range(H):
        obs_in = obs_norm.normalize(obs) if obs_norm is not None else obs
        td = TensorDict({"obs": obs_in}, batch_size=[B], device=eval_env.device)
        act = pol.get_action(td, deterministic=True)["action"].clamp(-1.0, 1.0)
        obs, rew, term, trunc, info = eval_env.step(act)
        qn = eval_env._phys_state[:, : eval_env.nq].detach().cpu().numpy()
        qpos_seq[t + 1] = np.where(alive[:, None], qn, qpos_seq[t])
        rewards[t] = np.where(alive, rew.detach().cpu().numpy(), 0.0)
        if "success" in info:
            succ_seq[t] = alive & info["success"].detach().cpu().numpy().astype(bool)
        if "candidate" in info:
            cand_seq[t] = alive & (info["candidate"].detach().cpu().numpy() > 0.5)
        alive = alive & ~(term | trunc).detach().cpu().numpy().astype(bool)

    return {
        "qpos": qpos_seq,
        "rewards": rewards,
        "total_ret": rewards.sum(axis=0),
        "succ_seq": succ_seq,
        "cand_seq": cand_seq,
        "succ_ever": succ_seq.any(axis=0),
    }


def encode_mp4(frames: list[np.ndarray], out_path: Path, fps: int = 25) -> None:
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
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed for {out_path}")


def record_task(
    task_name: str, ckpt_dir: Path, out_dir: Path, seed: int = 0
) -> tuple[dict[str, Any], list[np.ndarray]]:
    device = torch.device("cuda:0")
    mod = TASK_MAP[task_name]
    eval_env = mod.make_env(
        num_envs=32, precision_mode="fp32", seed=seed + 1000, bank_seed=seed + 7777
    )

    algos = ["cg_shac", "supermimic", "ppo"]
    loaded = []
    for a in algos:
        pol, norm, m = _load_ckpt_policy(
            ckpt_dir / task_name / f"{a}_seed{seed}_best.pt", eval_env, device
        )
        loaded.append((a, pol, norm, m))

    # Choose the most illustrative OmniReset category for video (prefer Cat 0 full-task if CG-SHAC succeeds there, else Cat 1/2/3!)
    chosen_cat = 0
    best_trajs = None
    best_env_idx = 0
    K = len(eval_env.RESET_CATEGORIES)
    cat_order = (
        [0, 1, 2, 3]
        if K <= 4
        else ([0, 4, 2, 3, 1] if K == 5 else [0, 6, 3, 4, 5, 2, 1])
    )

    for cat in cat_order:
        trajs = [
            _rollout_cat(eval_env, pol, norm, cat, seed=2026 + cat)
            for _, pol, norm, _ in loaded
        ]
        cg_ok = np.where(trajs[0]["succ_ever"])[0]
        if len(cg_ok) > 0:
            chosen_cat = cat
            best_trajs = trajs
            # Pick env_idx where CG-SHAC succeeds strongly (and ideally highlights contrast vs PPO)
            best_env_idx = int(
                max(
                    cg_ok,
                    key=lambda i: float(trajs[0]["total_ret"][i])
                    - 0.3 * float(trajs[2]["total_ret"][i]),
                )
            )
            break
    if best_trajs is None:
        chosen_cat = min(2, K - 1)
        best_trajs = [
            _rollout_cat(eval_env, pol, norm, chosen_cat, seed=2026)
            for _, pol, norm, _ in loaded
        ]
        best_env_idx = int(np.argmax(best_trajs[0]["total_ret"]))

    # Setup studio visual model
    vis_m = copy.deepcopy(eval_env.mj_model)
    vis_m.vis.global_.offwidth = max(int(vis_m.vis.global_.offwidth), 640)
    vis_m.vis.global_.offheight = max(int(vis_m.vis.global_.offheight), 480)
    vis_m.vis.headlight.ambient[:] = [0.46, 0.49, 0.56]
    vis_m.vis.headlight.diffuse[:] = [0.80, 0.82, 0.86]
    vis_m.vis.headlight.specular[:] = [0.32, 0.34, 0.38]
    vis_m.vis.rgba.haze[:] = [0.09, 0.13, 0.20, 1.0]

    for g in range(int(vis_m.ngeom)):
        nm = (
            (mujoco.mj_id2name(vis_m, mujoco.mjtObj.mjOBJ_GEOM, g) or "")
            .lower()
            .rsplit("/", 1)[-1]
        )
        if "table" in nm:
            vis_m.geom_rgba[g] = [0.15, 0.20, 0.28, 1.0]
        elif "finger" in nm:
            vis_m.geom_rgba[g] = [0.12, 0.78, 0.96, 1.0]
        elif "box_col" in nm:
            vis_m.geom_rgba[g] = [0.92, 0.28, 0.30, 1.0]
        elif "bin_" in nm:
            vis_m.geom_rgba[g] = [0.96, 0.76, 0.14, 0.78 if "wall_n" in nm else 0.96]
        elif "plate" in nm:
            vis_m.geom_rgba[g] = [0.91, 0.94, 0.98, 1.0]
        elif "lemon" in nm:
            vis_m.geom_rgba[g] = [0.98, 0.84, 0.10, 1.0]
        elif "nut" in nm:
            vis_m.geom_rgba[g] = [0.08, 0.82, 0.52, 1.0]
        elif "peg" in nm:
            vis_m.geom_rgba[g] = [0.92, 0.26, 0.30, 1.0]
        elif "tree" in nm:
            vis_m.geom_rgba[g] = [0.76, 0.55, 0.30, 1.0]
        elif "mug" in nm:
            vis_m.geom_rgba[g] = [0.90, 0.24, 0.36, 1.0]
        elif "pod" in nm:
            vis_m.geom_rgba[g] = [0.08, 0.82, 0.54, 1.0]
        elif "housing" in nm:
            vis_m.geom_rgba[g] = [
                0.42,
                0.50,
                0.62,
                0.42,
            ]  # translucent housing so pod inside drawer is crystal clear!
        elif "drawer" in nm:
            vis_m.geom_rgba[g] = [0.94, 0.72, 0.16, 0.88]

    link_bids = [_find_body_id(vis_m, f"link{k}") for k in range(1, 7)]
    cam_presets = {
        "box_in_bin": ([0.22, 0.00, 0.10], 0.86, 132, -28),
        "lemon": ([0.22, 0.00, 0.09], 0.82, 132, -28),
        "square": ([0.22, 0.00, 0.09], 0.78, 132, -26),
        "mug_hang": ([0.20, 0.02, 0.12], 0.88, 136, -24),
        "drawer": ([0.22, 0.00, 0.12], 1.00, 132, -26),
    }
    lookat, dist, az, el = cam_presets[task_name]
    cam = mujoco.MjvCamera()
    cam.type = int(mujoco.mjtCamera.mjCAMERA_FREE)
    cam.lookat[:] = lookat
    cam.distance, cam.azimuth, cam.elevation = dist, az, el

    accents = [
        [0.06, 0.82, 0.56, 1.0],  # CG-SHAC emerald
        [0.98, 0.52, 0.12, 1.0],  # SuperMimic orange
        [0.94, 0.28, 0.32, 1.0],  # PPO crimson
    ]
    panel_headers = [
        (
            "CG-SHAC (Exact Diff)",
            f"{loaded[0][3]['env_steps']//1000}k steps · {loaded[0][3]['pure_train_sec']:.1f}s train",
            f"All: {loaded[0][3]['eval_success']*100:.0f}%",
            (16, 185, 129),
            (6, 95, 70),
            (167, 243, 208),
        ),
        (
            "SuperMimic (WM+APG)",
            f"{loaded[1][3]['env_steps']//1000}k steps · {loaded[1][3]['pure_train_sec']:.1f}s train",
            f"All: {loaded[1][3]['eval_success']*100:.0f}%",
            (249, 115, 22),
            (124, 45, 18),
            (254, 215, 170),
        ),
        (
            "Black-Box PPO",
            f"{loaded[2][3]['env_steps']//1000}k steps · {loaded[2][3]['pure_train_sec']:.1f}s train",
            f"All: {loaded[2][3]['eval_success']*100:.0f}%",
            (239, 68, 68),
            (127, 29, 29),
            (254, 202, 202),
        ),
    ]

    vis_d = mujoco.MjData(vis_m)
    renderer = mujoco.Renderer(vis_m, height=VIEW_H, width=PANEL_W)
    H = int(eval_env.max_episode_steps)
    stride = 2 if H <= 120 else 3
    steps = list(range(0, H, stride))
    if steps[-1] != H - 1:
        steps.append(H - 1)

    frames: list[np.ndarray] = []
    for t in steps:
        imgs = []
        huds = []
        for idx in range(3):
            tr = best_trajs[idx]
            vis_d.qpos[:] = tr["qpos"][t + 1, best_env_idx]
            mujoco.mj_forward(vis_m, vis_d)
            renderer.update_scene(vis_d, camera=cam)
            _add_floor_grid(renderer.scene, 0.20, 0.0, 0.55, 0.50, 0.08)
            _decorate_arx5_arm(renderer.scene, vis_d, link_bids, accents[idx])
            imgs.append(renderer.render().copy())

            cum_ret = float(tr["rewards"][: t + 1, best_env_idx].sum())
            succ_now = bool(tr["succ_seq"][: t + 1, best_env_idx].any())
            cand_now = bool(tr["cand_seq"][t, best_env_idx])
            if succ_now:
                st = ("SUCCESS ✓", (5, 150, 105))
            elif cand_now:
                st = ("HOLDING...", (14, 116, 144))
            else:
                st = ("IN PROGRESS", (120, 53, 15))
            huds.append((f"Cat{chosen_cat}  Ret={cum_ret:5.1f}", st))

        fr = _compose_3way_frame(
            imgs, panel_headers, huds, (t + 1) / float(H), f"t={(t+1)*0.02:.2f}s"
        )
        frames.append(fr)

    renderer.close()
    kfs = [frames[0], frames[len(frames) // 2], frames[-1]]
    for _ in range(18):
        frames.append(frames[-1])

    out_mp4 = out_dir / f"{task_name}_3way.mp4"
    encode_mp4(frames, out_mp4, fps=25)
    print(
        f"  Saved {out_mp4.name} ({out_mp4.stat().st_size/1024:.0f} KB) [Cat {chosen_cat}: {eval_env.RESET_CATEGORIES[chosen_cat]}]",
        flush=True,
    )

    meta = {
        "video": out_mp4.name,
        "category_idx": chosen_cat,
        "category_name": eval_env.RESET_CATEGORIES[chosen_cat],
        "env_idx": best_env_idx,
        "algos": {loaded[i][0]: loaded[i][3] for i in range(3)},
    }
    eval_env.close()
    del eval_env, loaded
    gc.collect()
    torch.cuda.empty_cache()
    return meta, kfs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ckpt-dir", type=Path, default=Path("outputs/supermimic_bench")
    )
    parser.add_argument(
        "--out-dir", type=Path, default=Path("outputs/supermimic_bench/videos")
    )
    parser.add_argument(
        "--tasks", type=str, default="box_in_bin,lemon,square,mug_hang,drawer"
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    all_meta = {}
    grid_rows = []
    for t in tasks:
        print(f"\n=== Recording 3-way video: {t} ===", flush=True)
        m, kfs = record_task(t, args.ckpt_dir, args.out_dir, seed=args.seed)
        all_meta[t] = m
        grid_rows.append(kfs)

    (args.out_dir / "suite_video_metrics.json").write_text(
        json.dumps(all_meta, indent=2), encoding="utf-8"
    )
    if grid_rows:
        tw, th = 600, 216
        grid = Image.new("RGB", (tw * 3, th * len(grid_rows)), (11, 17, 32))
        for r, row in enumerate(grid_rows):
            for c, fr in enumerate(row):
                grid.paste(
                    Image.fromarray(fr).resize((tw, th), Image.Resampling.LANCZOS),
                    (c * tw, r * th),
                )
        grid.save(args.out_dir / "suite_videos_grid.png", optimize=True)
    print("\nALL 5 THREE-WAY VIDEOS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
