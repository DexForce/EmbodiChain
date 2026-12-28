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
"""Headless Policy Eval + DexSim FastRT (+ DLAA) Video Exporter for Benchmark Spec v1.0.

Two cleanly separated phases (avoiding C++ DFSimEngine singleton conflicts):
  1. ``--phase rollout``: loads a portable checkpoint (``latest.pt`` / ``best.pt``) in
     ``IsaacVelocityDiffEnv`` (num_envs=1, deterministic policy, clean scripted velocity
     schedule over 20 s = 1,000 control steps @ 50 Hz) and saves a compact ``.npz``
     trajectory + rollout metrics JSON.
  2. ``--phase render``: replays one or more ``.npz`` trajectories of the SAME robot/terrain
     inside one studio-lit DexSim FastRT + DLAA scene (``DIFF_LOCO_STUDIO_DIR`` +
     ``DIFF_LOCO_TERRAIN_DIR/rough_curriculum_5lvl_v1.obj`` + native blue/amber velocity
     arrows + top HUD bar) and encodes H.264 MP4 + poster PNG via ``ffmpeg``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

STUDIO_DIR = Path(
    os.environ.get("DIFF_LOCO_STUDIO_DIR", "outputs/diff_locomotion/studio")
)
ROUGH_OBJ = (
    Path(os.environ.get("DIFF_LOCO_TERRAIN_DIR", "outputs/diff_locomotion/terrains"))
    / "rough_curriculum_5lvl_v1.obj"
)


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for candidate in (
        os.environ.get("DIFF_LOCO_FONT", ""),
        Path.home() / ".local/share/fonts/MiSans/MiSans-Medium.ttf",
        "/usr/share/fonts/truetype/misans/MiSans-Medium.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    ):
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


FONT_TOP = _load_font(13)
FONT_SUB = _load_font(12)


def _quat_wxyz_to_mat4(pos: np.ndarray, q_wxyz: np.ndarray) -> np.ndarray:
    w, x, y, z = (float(v) for v in q_wxyz)
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        w, x, y, z = 1.0, 0.0, 0.0, 0.0
    else:
        w, x, y, z = w / n, x / n, y / n, z / n
    mat = np.eye(4, dtype=np.float32)
    mat[:3, :3] = np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )
    mat[:3, 3] = np.asarray(pos, dtype=np.float32).reshape(3)
    return mat


def _draw_top_hud(
    frame_rgb: np.ndarray,
    left_text: str,
    right_text: str,
    *,
    accent: tuple[int, int, int] = (0, 114, 178),
    progress: float = 0.0,
    alert: bool = False,
) -> np.ndarray:
    img = Image.fromarray(frame_rgb).convert("RGBA")
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    w, _ = img.size
    bar_h = 34
    d.rectangle([(0, 0), (w, bar_h)], fill=(21, 26, 32, 244))
    d.line([(0, bar_h), (w, bar_h)], fill=(70, 83, 97, 230), width=1)
    dot_col = (218, 92, 86, 255) if alert else (*accent, 255)
    d.ellipse([(12, 13), (20, 21)], fill=dot_col)
    rw = 0
    if right_text:
        bbox = d.textbbox((0, 0), right_text, font=FONT_SUB)
        rw = bbox[2] - bbox[0]
        d.text((w - rw - 12, 11), right_text, font=FONT_SUB, fill=(195, 206, 218, 255))
    max_left_w = max(80, w - rw - 54)
    shown_left = left_text
    while len(shown_left) > 4:
        lb = d.textbbox((0, 0), shown_left, font=FONT_TOP)
        if (lb[2] - lb[0]) <= max_left_w:
            break
        shown_left = shown_left[:-2] + "…"
    d.text((28, 10), shown_left, font=FONT_TOP, fill=(235, 240, 246, 255))
    y0, y1 = bar_h + 1, bar_h + 4
    d.rectangle([(0, y0), (w, y1)], fill=(30, 37, 45, 200))
    px = int(min(1.0, max(0.0, progress)) * w)
    if px > 0:
        d.rectangle([(0, y0), (px, y1)], fill=dot_col)
    return np.asarray(Image.alpha_composite(img, ov).convert("RGB"), dtype=np.uint8)


def _open_ffmpeg(
    out_mp4: Path, w: int, h: int, fps: int, crf: int = 24
) -> subprocess.Popen:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-nostats",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-vcodec",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "medium",
        "-crf",
        str(crf),
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL)


def rollout_locomotion(args: argparse.Namespace) -> None:
    import torch
    from tensordict import TensorDict

    from ..envs.env import IsaacVelocityDiffEnv
    from ..envs.robots import get_task_spec
    from ..runners.checkpoints import load_portable_policy, replay_reward

    device = torch.device("cuda:0")
    ckpt_path = Path(args.checkpoint)
    ckpt, policy, ext_norm = load_portable_policy(ckpt_path, device)
    task_name = str(args.task or ckpt.get("task_id") or ckpt.get("task"))
    spec = get_task_spec(task_name)

    env = IsaacVelocityDiffEnv(
        task_name,
        num_envs=1,
        device=str(device),
        seed=42,
        enable_dr=False,
        enable_obs_noise=False,
        enable_push=False,
        enable_physics_dr=False,
        max_episode_steps=2000,
        reward_mode=replay_reward(ckpt, args.reward_mode),
    )
    is_quad = (int(env.num_joints) == 12) and ("cassie" not in task_name.lower())
    is_rough = env.is_rough

    def _reset_env(seed_val: int):
        options = {"terrain_level": args.terrain_level} if is_rough else None
        obs0, _ = env.reset(seed=seed_val, options=options)
        return obs0

    obs = _reset_env(42)
    initial_level = int(env._terrain_level[0]) if is_rough else None
    initial_xy = env._ep_start_xy[0].detach().cpu().tolist()

    # 4 scripted velocity segments x 5s (250 steps each) = 20s showcase
    if "spot" in task_name.lower():
        cmd_schedule = [
            (1.20, 0.00, 0.00),
            (1.00, 0.00, 0.65),
            (1.40, 0.30, 0.00),
            (1.00, 0.00, -0.65),
        ]
    elif is_quad:
        cmd_schedule = [
            (0.85, 0.00, 0.00),
            (0.70, 0.00, 0.55),
            (0.95, 0.25, 0.00),
            (0.70, 0.00, -0.55),
        ]
    else:
        cmd_schedule = [
            (0.75, 0.00, 0.00),
            (0.65, 0.00, 0.45),
            (0.85, 0.00, 0.00),
            (0.65, 0.00, -0.45),
        ]

    total_steps = int(args.steps)
    qpos_seq = np.zeros((total_steps, env.nq), dtype=np.float32)
    cmd_seq = np.zeros((total_steps, 3), dtype=np.float32)
    vel_seq = np.zeros((total_steps, 3), dtype=np.float32)
    fallen_seq = np.zeros(total_steps, dtype=np.int32)

    falls = 0
    fall_hold = 0
    reset_idx = 0

    with torch.no_grad():
        for t in range(total_steps):
            seg = min(len(cmd_schedule) - 1, t // 250)
            cvx, cvy, cwz = cmd_schedule[seg]
            cmd_seq[t] = (cvx, cvy, cwz)

            if fall_hold > 0:
                qpos_seq[t] = qpos_seq[t - 1]
                vel_seq[t] = (0.0, 0.0, 0.0)
                fallen_seq[t] = 1
                fall_hold -= 1
                if fall_hold == 0:
                    reset_idx += 1
                    obs = _reset_env(100 + reset_idx)
                continue

            env._vel_cmd[0, 0] = cvx
            env._vel_cmd[0, 1] = cvy
            env._vel_cmd[0, 2] = cwz
            env._is_heading_env[:] = 0.0
            env._is_standing[:] = 0.0
            env._cmd_timer[:] = 999.0
            xpos_c, xmat_c = env._run_fk(env._phys_state[:, : env.nq])
            obs = env._compute_obs(env._phys_state, xpos_c, xmat_c, env._prev_action)

            obs_in = ext_norm.normalize(obs) if ext_norm is not None else obs
            td = TensorDict(
                {"obs": obs_in}, batch_size=[obs_in.shape[0]], device=device
            )
            if hasattr(policy, "get_action"):
                act = policy.get_action(td, deterministic=True)["action"]
            elif hasattr(policy, "actor"):
                act = policy.actor(obs_in)
            else:
                act = policy(obs_in)
            act = torch.clamp(act, -float(spec.action_clip), float(spec.action_clip))
            obs, _rew, term, trunc, _info = env.step(act)

            env._vel_cmd[0, 0] = cvx
            env._vel_cmd[0, 1] = cvy
            env._vel_cmd[0, 2] = cwz
            env._is_heading_env[:] = 0.0
            env._cmd_timer[:] = 999.0

            q_full = env._phys_state[0, : env.nq]
            v_full = env._phys_state[0, env.nq :]
            q_now = q_full.detach().cpu().numpy().astype(np.float32)
            r_mat = _quat_wxyz_to_mat4(q_now[:3], q_now[3:7])[:3, :3]
            lin_w = v_full[0:3].detach().cpu().numpy().astype(np.float32)
            ang_b = v_full[3:6].detach().cpu().numpy().astype(np.float32)
            lin_b = r_mat.T @ lin_w
            qpos_seq[t] = q_now
            vel_seq[t] = (float(lin_b[0]), float(lin_b[1]), float(ang_b[2]))

            if bool(term[0].item()):
                falls += 1
                fallen_seq[t] = 1
                fall_hold = 25
            elif bool(trunc[0].item()):
                reset_idx += 1
                obs = _reset_env(100 + reset_idx)

    m = env.mj_model
    jnames = [
        m.joint(jid).name for jid in range(m.njnt) if int(m.jnt_type[jid]) in (2, 3)
    ]

    alive_mask = fallen_seq == 0
    err_xy = (
        float(
            np.mean(
                np.linalg.norm(
                    vel_seq[alive_mask, :2] - cmd_seq[alive_mask, :2], axis=-1
                )
            )
        )
        if np.any(alive_mask)
        else 0.0
    )
    err_yaw = (
        float(np.mean(np.abs(vel_seq[alive_mask, 2] - cmd_seq[alive_mask, 2])))
        if np.any(alive_mask)
        else 0.0
    )
    eval_m = ckpt["eval_metrics"]

    meta = {
        "name": args.name,
        "reward_mode": env.reward_mode,
        "initial_terrain_level": initial_level,
        "initial_xy": initial_xy,
        "label": args.label or args.name,
        "task": task_name,
        "method": args.method,
        "seed": int(ckpt.get("seed", 11)),
        "asset_path": str(spec.resolved_asset_path()),
        "is_rough": bool(is_rough),
        "is_quad": bool(is_quad),
        "joint_names": jnames,
        "falls": int(falls),
        "mean_err_xy": round(err_xy, 4),
        "mean_err_yaw": round(err_yaw, 4),
        "eval_success": float(eval_m["eval_success"]),
        "eval_contact_slip_mps": float(eval_m["eval_contact_slip_mps"]),
        "eval_mech_work_jpm": float(eval_m["eval_mech_work_jpm"]),
        "accent": args.accent,
    }
    out_npz = Path(args.out_npz)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(out_npz),
        qpos=qpos_seq,
        cmd=cmd_seq,
        vel=vel_seq,
        fallen=fallen_seq,
        meta_json=np.array(json.dumps(meta)),
    )
    print(
        f"[rollout] {args.name} | falls={falls} exy={err_xy:.3f} eyaw={err_yaw:.3f} succ={meta['eval_success']*100:.1f}%",
        flush=True,
    )
    env.close()


def _add_studio_ground(builder, *, is_rough: bool) -> None:
    from dexsim import spawn

    grid_tex = STUDIO_DIR / "studio-grid.png"
    if is_rough and ROUGH_OBJ.exists():
        import trimesh

        mesh = trimesh.load(str(ROUGH_OBJ), force="mesh", process=False)
        verts = np.asarray(mesh.vertices, dtype=np.float32)
        faces = np.asarray(mesh.faces, dtype=np.int32)
        uv = (verts[:, :2] / 2.0).astype(np.float32)
        geom = spawn.GeometryDesc.mesh(vertices=verts, triangles=faces, uv_coords=uv)
        mat = spawn.MaterialDesc(
            name="rough_terrain_mat",
            base_color=(0.76, 0.79, 0.83, 1.0),
            roughness=0.88,
            metallic=0.05,
            base_color_map=str(grid_tex) if grid_tex.exists() else None,
        )
        builder.add_object(
            spawn.ObjectDesc(
                name="rough_terrain_vis",
                renders=[spawn.RenderDesc.from_geometry(geom, material=mat)],
                physics=None,
                per_env=False,
            )
        )
        return

    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=np.float32)
    vertices = np.column_stack((1000.0 * corners, np.full(4, -0.004, dtype=np.float32)))
    geom = spawn.GeometryDesc.mesh(
        vertices=vertices,
        triangles=np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32),
        uv_coords=(corners + 1.0) * 500.0,
    )
    mat = spawn.MaterialDesc(
        name="studio_floor_grid",
        base_color=(1.0, 1.0, 1.0, 1.0),
        roughness=1.0,
        metallic=0.0,
        base_color_map=str(grid_tex) if grid_tex.exists() else None,
    )
    builder.add_object(
        spawn.ObjectDesc(
            name="studio_floor",
            renders=[spawn.RenderDesc.from_geometry(geom, material=mat)],
            physics=None,
            per_env=False,
        )
    )


def _find_robot_articulation(scene) -> Any:
    for attr in ("articulations", "get_articulations"):
        obj = getattr(scene, attr, None)
        if obj is not None:
            vals = obj() if callable(obj) else obj
            if isinstance(vals, dict) and vals:
                return next(iter(vals.values()))
            if isinstance(vals, (list, tuple)) and vals:
                return vals[0]
    for name in (
        "robot",
        "pelvis",
        "base",
        "body",
        "base_link",
        "trunk",
        "torso_link",
        "h1",
        "g1",
        "go2",
        "go1",
        "anymal_d",
        "cassie",
        "spot",
    ):
        try:
            art = scene.get_articulation(name)
            if art is not None:
                return art
        except Exception:
            pass
    if hasattr(scene, "get_paths"):
        for p in scene.get_paths():
            cand = str(p).strip("/").split("/")[-1]
            for key in (str(p), cand):
                try:
                    art = scene.get_articulation(key)
                    if art is not None:
                        return art
                except Exception:
                    pass
    raise RuntimeError("Could not find robot articulation in finalized DexSim scene")


def _parse_accent(s: str) -> tuple[int, int, int]:
    parts = [int(x) for x in s.split(",")]
    return (parts[0], parts[1], parts[2])


def render_npz_list(args: argparse.Namespace) -> None:
    import dexsim
    from dexsim import spawn
    from dexsim.engine.newton_physics import MJWarpSolverCfg, NewtonCfg

    from .markers import DexSimVelocityMarkers

    npz_paths = [Path(p) for p in args.npz]
    first_data = np.load(str(npz_paths[0]), allow_pickle=False)
    meta0 = json.loads(str(first_data["meta_json"]))
    is_rough = bool(meta0.get("is_rough", False))
    is_quad = bool(meta0.get("is_quad", False))

    t_init = time.perf_counter()
    cfg = dexsim.WorldConfig()
    cfg.open_windows = False
    cfg.init_ground = False
    cfg.renderer = dexsim.types.Renderer.FASTRT
    cfg.backend = dexsim.types.Backend.VULKAN
    cfg.dlss_config.dlss_quality = 5
    cfg.raytrace_config.spp = int(args.spp)
    cfg.raytrace_config.render_iterations_per_frame = 1
    cfg.newton_cfg = NewtonCfg(
        device="cpu",
        dt=0.005,
        num_substeps=1,
        sync_to_dexsim=True,
        solver_cfg=MJWarpSolverCfg(use_mujoco_cpu=True),
    )
    world = dexsim.World(cfg)
    world.set_manual_update(True)
    world.enable_physics(True)

    builder = spawn.SceneBuilder(world)
    builder.add_light(
        spawn.LightDesc(
            "key",
            light_type="DIRECTION",
            direction=[-1.0, 0.7, -1.6],
            color=[1.0, 0.94, 0.86],
            intensity=12.0,
            shadow=True,
        )
    )
    builder.add_light(
        spawn.LightDesc(
            "fill",
            light_type="DIRECTION",
            direction=[0.5, -1.0, -0.8],
            color=[0.72, 0.83, 1.0],
            intensity=3.0,
            shadow=True,
        )
    )
    _add_studio_ground(builder, is_rough=is_rough)

    init_pose = np.eye(4, dtype=np.float32)
    init_pose[2, 3] = 1.05 if not is_quad else 0.45
    asset_path = Path(meta0["asset_path"])
    if asset_path.suffix.lower() == ".urdf":
        builder.add_urdf(
            "robot",
            str(asset_path),
            pose=init_pose,
            fix_root_link=False,
            read_inertia=True,
        )
    else:
        builder.add_usd("robot", str(asset_path), pose=init_pose)

    scene = builder.finalize()
    sky_hdr = STUDIO_DIR / "studio-sky.hdr"
    if sky_hdr.exists():
        try:
            scene.set_environment_lighting(mode="ibl", asset_path=str(sky_hdr))
        except Exception:
            pass

    robot = _find_robot_articulation(scene)
    dex_jnames = list(robot.get_actived_joint_names())
    src_jnames = list(meta0["joint_names"])

    def _norm_jname(s: str) -> str:
        s = s.split("/")[-1]
        if s.startswith("arena_0_"):
            s = s[len("arena_0_") :]
        return s

    src_idx = {n: i for i, n in enumerate(src_jnames)}
    src_norm_idx = {_norm_jname(n): i for i, n in enumerate(src_jnames)}
    pol_to_dex_list: list[int] = []
    for n in dex_jnames:
        if n in src_idx:
            pol_to_dex_list.append(src_idx[n])
        elif _norm_jname(n) in src_norm_idx:
            pol_to_dex_list.append(src_norm_idx[_norm_jname(n)])
        else:
            raise KeyError(
                f"Joint {n!r} not found in rollout joint_names={src_jnames[:8]}..."
            )
    pol_to_dex = np.array(pol_to_dex_list, dtype=np.int64)

    vel_markers = DexSimVelocityMarkers(scene, clearance=0.45 if is_quad else 0.90)
    width, height = int(args.width), int(args.height)
    cam = scene.add_camera(
        spawn.CameraDesc(
            name="rec_cam",
            width=width,
            height=height,
            headless=True,
            near=0.05,
            far=200.0,
        )
    )
    cam.open_camera()
    cam.set_visual_overlay_enabled(True)
    print(
        f"[render] FastRT ready in {time.perf_counter() - t_init:.1f}s ({width}x{height})",
        flush=True,
    )

    out_vid_dir = Path(args.out_video_dir)
    out_poster_dir = Path(args.out_poster_dir)
    out_meta_dir = Path(args.out_meta_dir)
    out_vid_dir.mkdir(parents=True, exist_ok=True)
    out_poster_dir.mkdir(parents=True, exist_ok=True)
    out_meta_dir.mkdir(parents=True, exist_ok=True)

    stride = int(args.stride)
    fps = int(round(50 / stride))

    for npz_path in npz_paths:
        t0 = time.perf_counter()
        data = np.load(str(npz_path), allow_pickle=False)
        meta = json.loads(str(data["meta_json"]))
        qpos_seq = data["qpos"]
        fallen_seq = data["fallen"]
        total_steps = len(qpos_seq)
        name = meta["name"]
        accent = _parse_accent(meta.get("accent", "0,114,178"))

        cam_off = np.array(
            [2.2, -2.2, 1.15] if is_quad else [2.9, -2.9, 1.45], dtype=np.float64
        )
        out_mp4 = out_vid_dir / f"{name}.mp4"
        out_poster = out_poster_dir / f"{name}.png"
        proc = _open_ffmpeg(out_mp4, width, height, fps=fps, crf=int(args.crf))
        assert proc.stdin is not None

        smooth_tgt: np.ndarray | None = None
        expected_frames = (total_steps + stride - 1) // stride
        poster_idx = min(expected_frames - 1, max(0, int(expected_frames * 0.25)))
        frame_i = 0

        def _apply_frame(step_i: int) -> None:
            q = qpos_seq[step_i]
            robot.set_world_pose(_quat_wxyz_to_mat4(q[:3], q[3:7]))
            robot.set_current_qpos(q[7:][pol_to_dex].astype(np.float32))
            c = data["cmd"][step_i]
            v = data["vel"][step_i]
            w_, x_, y_, z_ = (float(u) for u in q[3:7])
            yaw = math.atan2(2.0 * (w_ * z_ + x_ * y_), 1.0 - 2.0 * (y_ * y_ + z_ * z_))
            cy, sy = math.cos(yaw), math.sin(yaw)
            act_w_xy = np.array(
                [cy * v[0] - sy * v[1], sy * v[0] + cy * v[1]], dtype=np.float64
            )
            vel_markers.update(
                np.asarray(q[:3], dtype=np.float64),
                yaw,
                act_w_xy,
                float(v[2]),
                np.asarray(c, dtype=np.float64),
                elapsed=0.04,
            )
            scene.sync_render_state()

        _apply_frame(0)
        p0 = qpos_seq[0, :3].astype(np.float64)
        cam.look_at((p0 + cam_off).tolist(), p0.tolist(), [0.0, 0.0, 1.0])
        for _ in range(10):
            scene.render_cameras([cam])

        for step_i in range(0, total_steps, stride):
            _apply_frame(step_i)
            pos = qpos_seq[step_i, :3].astype(np.float64)
            tgt = pos.copy()
            tgt[2] = float(pos[2]) + (0.05 if is_quad else 0.0)
            smooth_tgt = (
                tgt.copy() if smooth_tgt is None else (0.85 * smooth_tgt + 0.15 * tgt)
            )
            cam.look_at(
                (smooth_tgt + cam_off).tolist(), smooth_tgt.tolist(), [0.0, 0.0, 1.0]
            )
            scene.render_cameras([cam])
            rgb = np.asarray(cam.get_rgb_map())[..., :3].copy()

            t_s = step_i * 0.02
            is_fall = bool(fallen_seq[step_i] > 0)
            c = data["cmd"][step_i]
            v = data["vel"][step_i]
            left = f"{meta['label']}"
            right = f"cmd ({c[0]:+.2f},{c[2]:+.2f}) act ({v[0]:+.2f},{v[2]:+.2f}) | {'FALL' if is_fall else 'OK'} | {t_s:4.1f}s"

            frame = _draw_top_hud(
                rgb,
                left,
                right,
                accent=accent,
                progress=step_i / max(1, total_steps - 1),
                alert=is_fall,
            )
            proc.stdin.write(frame.tobytes())
            if frame_i == poster_idx:
                Image.fromarray(frame).save(str(out_poster))
            frame_i += 1

        proc.stdin.close()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed ({rc}) for {out_mp4}")
        meta["video_file"] = out_mp4.name
        meta["poster_file"] = out_poster.name
        meta["video_kb"] = round(out_mp4.stat().st_size / 1024.0, 1)
        (out_meta_dir / f"{name}.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )
        print(
            f"[render] DONE {out_mp4.name} | {frame_i}f ({frame_i/fps:.1f}s) | {meta['video_kb']:.0f} KB | {time.perf_counter()-t0:.1f}s",
            flush=True,
        )

    cam.close_camera()
    scene.close()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=["rollout", "render"], required=True)
    # Rollout args
    p.add_argument("--checkpoint", type=str, default="")
    p.add_argument("--task", type=str, default="")
    p.add_argument("--method", type=str, default="")
    p.add_argument("--name", type=str, default="")
    p.add_argument("--label", type=str, default="")
    p.add_argument("--accent", type=str, default="0,114,178")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--terrain-level", type=int, choices=range(5), default=3)
    p.add_argument(
        "--reward-mode", choices=("diff_smooth", "diff_smooth_v2", "isaac_raw")
    )
    p.add_argument("--out-npz", type=str, default="")
    # Render args
    p.add_argument("--npz", nargs="+", default=[])
    p.add_argument(
        "--out-video-dir", type=str, default="outputs/diff_locomotion/videos/mp4"
    )
    p.add_argument(
        "--out-poster-dir", type=str, default="outputs/diff_locomotion/videos/posters"
    )
    p.add_argument(
        "--out-meta-dir", type=str, default="outputs/diff_locomotion/videos/meta"
    )
    p.add_argument("--width", type=int, default=720)
    p.add_argument("--height", type=int, default=404)
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--spp", type=int, default=4)
    p.add_argument("--crf", type=int, default=24)
    args = p.parse_args()
    if args.phase == "rollout":
        rollout_locomotion(args)
    else:
        render_npz_list(args)


if __name__ == "__main__":
    main()
