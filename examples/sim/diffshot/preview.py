# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers.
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

"""Stage-1 DexUni verification & visual preview runner for DiffShot basketball."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
import torch

from embodichain.lab.visualization import (
    add_viser_args_to_parser,
    visualization_cfg_from_args,
)

from .env import DiffShotBasketballEnv
from .scene import DiffShotSceneCfg
from .scoring import (
    SHOT_TYPE_BANK,
    SHOT_TYPE_NONE,
    SHOT_TYPE_RIM_IN,
    SHOT_TYPE_SWISH,
)

__all__ = ["build_parser", "main", "run_stage1_showcase"]

_SHOT_LABELS = {
    SHOT_TYPE_NONE: "MISS",
    SHOT_TYPE_SWISH: "SWISH",
    SHOT_TYPE_RIM_IN: "RIM-IN",
    SHOT_TYPE_BANK: "BANK SHOT",
}


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for Stage-1 DiffShot DexUni preview."""
    parser = argparse.ArgumentParser(
        description="DiffShot Stage-1 DexUni basketball scene verification & preview."
    )
    parser.add_argument(
        "--mode",
        choices=("showcase", "verify", "interactive"),
        default="showcase",
        help="showcase: verify + render PNGs/MP4; verify: headless physics report; interactive: live viewer/viser.",
    )
    parser.add_argument(
        "--renderer",
        choices=("fast-rt", "hybrid", "rt", "no-render"),
        default="fast-rt",
        help="Native renderer for visual capture (forced to no-render in verify mode).",
    )
    parser.add_argument(
        "--num-envs",
        type=int,
        default=4,
        help="Number of parallel DexUni arenas (default: 4).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/diffshot_stage1"),
        help="Output directory for preview images, MP4 video, and JSON report.",
    )
    parser.add_argument(
        "--viewer",
        action="store_true",
        help="Open native desktop window in interactive mode.",
    )
    parser.add_argument(
        "--no-video",
        action="store_true",
        help="Skip MP4 video encoding in showcase mode (only save PNGs & JSON).",
    )
    add_viser_args_to_parser(parser)
    return parser


def _render_cameras(
    env: DiffShotBasketballEnv, names: tuple[str, ...]
) -> dict[str, np.ndarray]:
    """Render selected cameras in one synchronized frame and return RGB uint8 arrays."""
    cams = [env.handles.cameras[n] for n in names if n in env.handles.cameras]
    if not cams:
        return {}
    group_ids = list({c.group_id for c in cams})
    with env.sim.render_frame():
        env.sim.render_camera_group(group_ids)
        for cam in cams:
            cam.update(fetch_only=True)
    return {
        name: env.handles.cameras[name].get_data()["color"][..., :3].cpu().numpy()
        for name in names
        if name in env.handles.cameras
    }


def _warmup_cameras(env: DiffShotBasketballEnv, frames: int = 4) -> None:
    """Warm up ray-traced denoising history before saving images or video."""
    if not env.handles.cameras:
        return
    group_ids = list({c.group_id for c in env.handles.cameras.values()})
    for _ in range(frames):
        with env.sim.render_frame():
            env.sim.render_camera_group(group_ids)


def _annotate_banner(
    frame_rgb: np.ndarray,
    title: str,
    subtitle: str = "",
    badge: str | None = None,
    badge_color: tuple[int, int, int] = (24, 196, 120),
) -> np.ndarray:
    """Draw a clean top HUD bar on an RGB frame for preview clarity."""
    img = Image.fromarray(frame_rgb.copy())
    w, h = img.size
    bar_h = 44 if subtitle else 30
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    draw.rectangle([(0, 0), (w, bar_h)], fill=(12, 18, 28, 200))
    draw.text((12, 6), title, fill=(240, 248, 255, 255))
    if subtitle:
        draw.text((12, 24), subtitle, fill=(165, 215, 245, 255))
    if badge:
        bw = max(90, len(badge) * 8 + 20)
        draw.rounded_rectangle(
            [(w - bw - 12, 6), (w - 12, bar_h - 6)],
            radius=6,
            fill=(*badge_color, 230),
        )
        draw.text((w - bw - 2, (bar_h - 12) // 2), badge, fill=(10, 14, 20, 255))
    composed = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    return np.asarray(composed)


def _make_grid(
    images: list[np.ndarray],
    labels: list[str],
    cols: int,
    *,
    header: str = "",
    cell_size: tuple[int, int] | None = None,
) -> Image.Image:
    """Assemble labeled RGB frames into a clean grid image."""
    if not images:
        raise ValueError("Cannot build grid from empty image list.")
    rows = math.ceil(len(images) / cols)
    cw, ch = cell_size or (images[0].shape[1], images[0].shape[0])
    pad = 8
    label_h = 24
    header_h = 34 if header else 0
    canvas_w = cols * cw + (cols + 1) * pad
    canvas_h = header_h + rows * (ch + label_h) + (rows + 1) * pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (14, 19, 28))
    draw = ImageDraw.Draw(canvas)
    if header:
        draw.text((pad, 10), header, fill=(235, 245, 255))

    for i, rgb in enumerate(images):
        r, c = divmod(i, cols)
        x = pad + c * (cw + pad)
        y = header_h + pad + r * (ch + label_h + pad)
        tile = Image.fromarray(rgb)
        if tile.size != (cw, ch):
            tile = tile.resize((cw, ch), Image.Resampling.LANCZOS)
        canvas.paste(tile, (x, y + label_h))
        draw.rectangle([(x, y), (x + cw, y + label_h)], fill=(24, 34, 50))
        lbl = labels[i] if i < len(labels) else f"Frame {i}"
        draw.text((x + 8, y + 6), lbl, fill=(210, 232, 250))
    return canvas


def run_stage1_showcase(args: argparse.Namespace) -> dict[str, Any]:
    """Run Stage-1 DexUni physics checks and render preview snapshots & MP4."""
    verify_only = args.mode == "verify"
    renderer = "no-render" if verify_only else args.renderer
    num_envs = max(4, int(args.num_envs))
    output_dir: Path = args.output
    output_dir.mkdir(parents=True, exist_ok=True)

    vis_cfg = visualization_cfg_from_args(args)
    scene_cfg = DiffShotSceneCfg(
        num_envs=num_envs,
        renderer=renderer,
        headless=not args.viewer,
        enable_broadcast_camera=not verify_only,
        enable_closeup_camera=not verify_only,
        enable_onboard_camera=not verify_only,
    )

    video_frames: list[np.ndarray] = []
    report: dict[str, Any] = {
        "mode": args.mode,
        "renderer": renderer,
        "num_envs": num_envs,
    }

    with DiffShotBasketballEnv(scene_cfg, visualization=vis_cfg) as env:
        report["solver_diagnostics"] = {
            k: str(v) for k, v in env.handles.solver_diagnostics.items()
        }
        if not verify_only:
            _warmup_cameras(env, frames=4)

        # ------------------------------------------------------------------
        # 1. Multi-Spot Court Setup + Standing Stability + Onboard RGB Check
        # ------------------------------------------------------------------
        radii, azimuth = env.reset_multi_spot(
            radius_range=(2.2, 4.6),
            angle_range_deg=(-55.0, 55.0),
            deterministic_grid=True,
            posture="ready_shoot",
        )
        if not verify_only:
            _warmup_cameras(env, frames=6)
        # Hold standing posture for 1.0 s (50 steps) to validate multi-env balance.
        init_root_z = env.handles.robot.get_local_pose()[:, 2].clone()
        foot_contact_frames = torch.zeros(num_envs, device=env.device)
        nan_detected = False
        for step_idx in range(50):
            tel = env.step()
            foot_contact_frames += tel.foot_ground_contact.float()
            if (
                not torch.isfinite(tel.robot_root_pose).all()
                or not torch.isfinite(tel.ball_pos).all()
            ):
                nan_detected = True
            if not verify_only and step_idx in (0, 24, 49) and step_idx == 24:
                caps = _render_cameras(env, ("broadcast", "onboard_rgb"))
                # Save full-res overview (Env 0) and 4-spot mosaics.
                if "broadcast" in caps:
                    overview = _annotate_banner(
                        caps["broadcast"][1],
                        "DiffShot Stage-1 · DexUni Basketball Court & Unitree G1",
                        f"Spot 1: dist={radii[1]:.2f}m, az={math.degrees(azimuth[1]):+.0f} deg | 50 Hz (4x5ms MuJoCo-Warp)",
                    )
                    Image.fromarray(overview).save(output_dir / "01_court_overview.png")
                    spot_labels = [
                        f"Env {i} | dist={radii[i]:.2f}m, az={math.degrees(azimuth[i]):+.0f} deg"
                        for i in range(min(4, num_envs))
                    ]
                    mosaic = _make_grid(
                        [caps["broadcast"][i] for i in range(min(4, num_envs))],
                        spot_labels,
                        cols=2,
                        header="Parallel DexUni Arenas · Multi-Spot Unitree G1 Placement",
                        cell_size=(512, 288),
                    )
                    mosaic.save(output_dir / "03_multi_spot_mosaic.png")
                    for _ in range(18):
                        video_frames.append(overview)
                if "onboard_rgb" in caps:
                    onboard_labels = [
                        f"G1 Head RGB · Env {i} (dist={radii[i]:.2f}m, az={math.degrees(azimuth[i]):+.0f} deg)"
                        for i in range(min(4, num_envs))
                    ]
                    onboard_grid = _make_grid(
                        [caps["onboard_rgb"][i] for i in range(min(4, num_envs))],
                        onboard_labels,
                        cols=2,
                        header="Unitree G1 Onboard Head RGB Camera · Arbitrary Court Positions",
                        cell_size=(480, 360),
                    )
                    onboard_grid.save(output_dir / "02_g1_onboard_rgb.png")

        final_root_z = env.handles.robot.get_local_pose()[:, 2]
        report["multi_spot_standing"] = {
            "radii_m": [round(float(x), 3) for x in radii.cpu()],
            "azimuth_deg": [round(math.degrees(float(x)), 1) for x in azimuth.cpu()],
            "init_pelvis_z_m": [round(float(x), 4) for x in init_root_z.cpu()],
            "final_pelvis_z_m": [round(float(x), 4) for x in final_root_z.cpu()],
            "foot_contact_ratio": [
                round(float(x) / 50.0, 2) for x in foot_contact_frames.cpu()
            ],
            "finite": not nan_detected,
        }

        # ------------------------------------------------------------------
        # 2. Ball Drop Bounce Calibration Check (1.80 m drop -> floor bounce)
        # ------------------------------------------------------------------
        env.reset_multi_spot(
            radius_range=(3.2, 3.2),
            angle_range_deg=(0.0, 0.0),
            deterministic_grid=True,
            posture="standing",
        )
        drop_pos = torch.tensor(
            [[-1.6, 0.0, 1.80]] * num_envs, dtype=torch.float32, device=env.device
        )
        env._set_ball_state(drop_pos)
        if not verify_only:
            _warmup_cameras(env, frames=6)
        drop_zs: list[float] = []
        bounce_frames: list[np.ndarray] = []
        bounce_labels: list[str] = []
        for step_idx in range(85):
            tel = env.step()
            z0 = float(tel.ball_pos[0, 2].item())
            drop_zs.append(z0)
            if not verify_only and step_idx % 2 == 0:
                caps = _render_cameras(env, ("broadcast",))
                if "broadcast" in caps:
                    frame = _annotate_banner(
                        caps["broadcast"][0],
                        "Test 1 · Basketball Bounce Calibration (1.80 m Drop)",
                        f"t={step_idx * 0.02:.2f}s | ball z={z0:.3f} m | solref={scene_cfg.ball_solref}",
                    )
                    video_frames.append(frame)
                    if step_idx in (0, 28, 52, 74):
                        bounce_frames.append(caps["broadcast"][0])
                        bounce_labels.append(f"t={step_idx * 0.02:.2f}s | z={z0:.2f}m")

        min_idx = min(range(10, 45), key=lambda k: drop_zs[k])
        apex_after_bounce = max(drop_zs[min_idx : min(len(drop_zs), min_idx + 40)])
        r_ball = scene_cfg.hoop.ball_radius
        eff_restitution = math.sqrt(
            max(0.0, (apex_after_bounce - r_ball) / (1.80 - r_ball))
        )
        report["bounce_calibration"] = {
            "drop_height_m": 1.80,
            "min_contact_z_m": round(drop_zs[min_idx], 4),
            "rebound_apex_z_m": round(apex_after_bounce, 4),
            "effective_restitution": round(eff_restitution, 3),
        }

        # ------------------------------------------------------------------
        # 3. Physical Hoop Geometry & Shot Scoring Verification
        #    Env 0: Mid-range Swish (3.0 m)
        #    Env 1: Free-Throw Line Swish (4.6 m)
        #    Env 2: Side-Angle Bank Shot (3.2 m, +35 deg)
        #    Env 3: Deliberate Rim-Miss Control Test
        # ------------------------------------------------------------------
        env.reset_multi_spot(
            radius_range=(3.2, 4.6),
            angle_range_deg=(-45.0, 45.0),
            deterministic_grid=True,
            posture="ready_shoot",
        )
        # Configure 4 distinct shot release points in front of the 4 G1 shooters.
        shot_specs = [
            ("Env 0 · Mid-Range Swish (3.0m)", [-3.0, 0.0, 1.55], "swish", 52.0),
            ("Env 1 · Free-Throw Swish (4.6m)", [-4.6, 0.0, 1.60], "swish", 50.0),
            ("Env 2 · Bank Shot (3.0m)", [-2.85, 0.85, 1.55], "bank", 48.0),
            ("Env 3 · Deliberate Miss Control", [-3.2, -0.6, 1.55], "rim_miss", 50.0),
        ]
        # Place G1 neatly behind each release point facing the hoop.
        g1_poses = torch.zeros((num_envs, 7), dtype=torch.float32, device=env.device)
        for i in range(num_envs):
            _, p0, _, _ = shot_specs[i % len(shot_specs)]
            dx = scene_cfg.hoop.rim_center[0] - p0[0]
            dy = scene_cfg.hoop.rim_center[1] - p0[1]
            norm = math.hypot(dx, dy)
            ux, uy = dx / norm, dy / norm
            g1_poses[i, 0] = p0[0] - 0.42 * ux
            g1_poses[i, 1] = p0[1] - 0.42 * uy
            g1_poses[i, 2] = 0.79
            yaw = math.atan2(dy, dx)
            g1_poses[i, 5] = math.sin(0.5 * yaw)
            g1_poses[i, 6] = math.cos(0.5 * yaw)
        env._set_robot_pose_and_posture(g1_poses, "ready_shoot", list(range(num_envs)))

        launch_velocities: list[list[float]] = []
        for i in range(num_envs):
            _, p0, style, angle = shot_specs[i % len(shot_specs)]
            vel, _ = env.launch_ballistic_shot(
                torch.tensor([p0], dtype=torch.float32, device=env.device),
                style=style,  # type: ignore[arg-type]
                entry_angle_deg=angle,
                effective_restitution=max(0.65, min(0.82, eff_restitution * 0.92)),
                env_ids=[i],
            )
            launch_velocities.append([round(float(v), 3) for v in vel[0].cpu()])
        if not verify_only:
            _warmup_cameras(env, frames=6)

        shot_strip_frames: list[np.ndarray] = []
        shot_strip_labels: list[str] = []
        for step_idx in range(95):
            tel = env.step()
            if not verify_only and step_idx % 2 == 0:
                caps = _render_cameras(env, ("broadcast", "rim_cam"))
                if "broadcast" in caps:
                    # Show Env 1 (4.6m Free-Throw) in first half, Env 2 (Bank) in rim close-up.
                    scored_ft = bool(tel.scoring["scored"][1].item())
                    ft_type = _SHOT_LABELS[int(tel.scoring["shot_type"][1].item())]
                    badge = ft_type if scored_ft else "IN FLIGHT"
                    badge_col = (35, 215, 130) if scored_ft else (245, 190, 45)
                    ft_frame = _annotate_banner(
                        caps["broadcast"][1],
                        "Test 2 · 4.6 m Free-Throw Swish Through 16-Segment Hollow Rim",
                        f"t={step_idx * 0.02:.2f}s | ball=({tel.ball_pos[1, 0]:.2f}, {tel.ball_pos[1, 1]:.2f}, {tel.ball_pos[1, 2]:.2f})m",
                        badge=badge,
                        badge_color=badge_col,
                    )
                    video_frames.append(ft_frame)
                if "rim_cam" in caps and step_idx in (28, 44, 52, 62):
                    # Capture key rim-entry moments for Env 1 (Free-Throw) and Env 2 (Bank).
                    for env_idx, tag in ((1, "Free-Throw Swish"), (2, "Bank Shot")):
                        sc = bool(tel.scoring["scored"][env_idx].item())
                        st = _SHOT_LABELS[int(tel.scoring["shot_type"][env_idx].item())]
                        shot_strip_frames.append(caps["rim_cam"][env_idx])
                        shot_strip_labels.append(
                            f"{tag} · t={step_idx * 0.02:.2f}s | {st if sc else 'flying'}"
                        )

        shot_results = []
        for i in range(min(4, num_envs)):
            name, p0, style, angle = shot_specs[i]
            scored = bool(env.score_tracker.scored[i].item())
            shot_type = _SHOT_LABELS[int(env.score_tracker.shot_type[i].item())]
            rad_err = float(env.score_tracker.crossing_radial_error[i].item())
            entry_deg = float(env.score_tracker.entry_angle_deg[i].item())
            shot_results.append(
                {
                    "env": i,
                    "label": name,
                    "style": style,
                    "scored": scored,
                    "detected_type": shot_type,
                    "touched_rim": bool(env.score_tracker.touched_rim[i].item()),
                    "touched_backboard": bool(
                        env.score_tracker.touched_backboard[i].item()
                    ),
                    "apex_z_m": round(float(env.score_tracker.apex_z[i].item()), 3),
                    "min_rim_dist_m": round(
                        float(env.score_tracker.min_rim_dist[i].item()), 4
                    ),
                    "crossing_radial_error_m": (
                        None if math.isnan(rad_err) else round(rad_err, 4)
                    ),
                    "entry_angle_deg": (
                        None if math.isnan(entry_deg) else round(entry_deg, 1)
                    ),
                }
            )
        report["hoop_shot_verification"] = shot_results

        if not verify_only and shot_strip_frames:
            # Order as Row 1 = Free-Throw Swish (4 keyframes), Row 2 = Bank Shot (4 keyframes).
            ft_imgs = shot_strip_frames[0::2]
            ft_lbls = shot_strip_labels[0::2]
            bk_imgs = shot_strip_frames[1::2]
            bk_lbls = shot_strip_labels[1::2]
            grid = _make_grid(
                ft_imgs + bk_imgs,
                ft_lbls + bk_lbls,
                cols=4,
                header="Rim Close-Up Sequence · Free-Throw Swish (Top) & Backboard Bank Shot (Bottom)",
                cell_size=(360, 202),
            )
            grid.save(output_dir / "04_shot_trajectories.png")

        # ------------------------------------------------------------------
        # 4. Catch-and-Shoot Pass & Hand-Ball Contact Sensor Verification
        # ------------------------------------------------------------------
        pass_info = env.reset_catch_and_shoot(
            radius_range=(3.2, 3.8),
            angle_range_deg=(-20.0, 20.0),
            deterministic_grid=True,
            pass_distance=1.8,
            pass_lateral_offset=0.65,
            flight_time=0.58,
        )
        if not verify_only:
            _warmup_cameras(env, frames=6)
        hand_contact_steps = torch.zeros(num_envs, dtype=torch.int64, device=env.device)
        first_contact_step = torch.full(
            (num_envs,), -1, dtype=torch.int64, device=env.device
        )
        min_hand_ball_dist = torch.full(
            (num_envs,), float("inf"), dtype=torch.float32, device=env.device
        )
        catch_frames: list[np.ndarray] = []
        catch_labels: list[str] = []
        for step_idx in range(60):
            tel = env.step()
            hand_mid = env.get_hand_midpoint()
            if hand_mid is not None:
                dist = torch.linalg.norm(tel.ball_pos - hand_mid, dim=-1)
                min_hand_ball_dist = torch.minimum(min_hand_ball_dist, dist)
            hit = tel.hand_ball_contact
            hand_contact_steps += hit.long()
            first_contact_step = torch.where(
                (first_contact_step < 0) & hit,
                torch.full_like(first_contact_step, step_idx),
                first_contact_step,
            )
            if not verify_only and step_idx % 2 == 0:
                caps = _render_cameras(env, ("broadcast",))
                if "broadcast" in caps:
                    in_contact = bool(hit[0].item())
                    badge = "HAND CONTACT" if in_contact else "PASS INCOMING"
                    bcol = (35, 215, 130) if in_contact else (55, 175, 245)
                    cframe = _annotate_banner(
                        caps["broadcast"][0],
                        "Test 3 · Catch-and-Shoot Human Pass -> Unitree G1 Hands",
                        f"t={step_idx * 0.02:.2f}s | hand-ball dist={float(dist[0]):.2f}m | contact_frames={int(hand_contact_steps[0])}",
                        badge=badge,
                        badge_color=bcol,
                    )
                    video_frames.append(cframe)
                    if step_idx in (2, 16, 28, 36):
                        catch_frames.append(caps["broadcast"][0])
                        catch_labels.append(
                            f"t={step_idx * 0.02:.2f}s | dist={float(dist[0]):.2f}m | contact={in_contact}"
                        )

        report["catch_and_shoot_pass"] = {
            "pass_flight_time_s": 0.58,
            "min_hand_ball_dist_m": [
                round(float(x), 4) for x in min_hand_ball_dist.cpu()
            ],
            "hand_contact_frames": [int(x) for x in hand_contact_steps.cpu()],
            "first_contact_step": [int(x) for x in first_contact_step.cpu()],
            "pass_vel_env0": [
                round(float(v), 3) for v in pass_info["pass_vel"][0].cpu()
            ],
        }

        if not verify_only and catch_frames:
            catch_grid = _make_grid(
                catch_frames,
                catch_labels,
                cols=4,
                header="Catch-and-Shoot Pass Reset · Incoming Toss into Unitree G1 Hands (ContactSensor Verified)",
                cell_size=(360, 202),
            )
            catch_grid.save(output_dir / "05_catch_and_shoot.png")

    if not verify_only and not args.no_video and video_frames:
        import imageio.v2 as imageio

        mp4_path = output_dir / "diffshot_stage1_preview.mp4"
        with imageio.get_writer(mp4_path, fps=25, codec="libx264", quality=8) as writer:
            for frame in video_frames:
                writer.append_data(frame)
        report["preview_video"] = str(mp4_path.resolve())

    report_path = output_dir / "verification_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nStage-1 artifacts written to: {output_dir.resolve()}")
    return report


def run_interactive(args: argparse.Namespace) -> None:
    """Launch an interactive native window or Viser browser preview loop."""
    vis_cfg = visualization_cfg_from_args(args)
    if bool(args.viewer) and vis_cfg.backend != "none":
        raise ValueError(
            "--viewer cannot be combined with browser visualization (--viser)."
        )
    use_window = bool(args.viewer) or vis_cfg.backend == "none"
    scene_cfg = DiffShotSceneCfg(
        num_envs=max(1, int(args.num_envs)),
        renderer=args.renderer if args.renderer != "no-render" else "fast-rt",
        headless=not use_window,
        enable_broadcast_camera=False,
        enable_closeup_camera=False,
        enable_onboard_camera=False,
    )
    with DiffShotBasketballEnv(scene_cfg, visualization=vis_cfg) as env:
        window_opened = False
        if use_window:
            window_opened = bool(env.sim.open_window())
            if window_opened and env.sim.viewer is not None:
                env.sim.viewer.set_look_at(
                    eye=np.array([-5.2, -5.6, 3.0]),
                    look_at=np.array([-1.5, 0.0, 1.75]),
                    up=np.array([0.0, 0.0, 1.0]),
                )
        cycle = 0
        try:
            while True:
                if cycle % 2 == 0:
                    env.reset_multi_spot(deterministic_grid=False)
                    ball_start = env.handles.basketball.get_local_pose()[
                        :, :3
                    ] + torch.tensor([0.0, 0.0, 0.35], device=env.device)
                    env.launch_ballistic_shot(ball_start, style="swish")
                    steps = 95
                else:
                    env.reset_catch_and_shoot(deterministic_grid=False)
                    steps = 65
                for _ in range(steps):
                    t0 = time.monotonic()
                    env.step(render_final_step=True)
                    if window_opened and not env.sim.is_viewer_open:
                        return
                    time.sleep(max(0.0, scene_cfg.physics_dt - (time.monotonic() - t0)))
                cycle += 1
        except KeyboardInterrupt:
            return


def main(argv: list[str] | None = None) -> None:
    """Entry point for ``python -m examples.sim.diffshot``."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.mode == "interactive" and args.viewer and getattr(args, "viser", False):
        parser.error("--viewer cannot be combined with --viser.")
    if args.mode == "interactive":
        run_interactive(args)
    else:
        run_stage1_showcase(args)


if __name__ == "__main__":
    main()
