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

"""Zero-shot G1 SuperMimic basketball motion tracking on the DexUni court."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch

from embodichain.compute.kinematics.matrix import matrix_product, matrix_vector_product
from embodichain.data_pipeline.datasets.motion import MotionLibrary
from embodichain.extensions.models.policy.motion_tracking import (
    MotionTrackingPolicy,
    MotionTrackingPolicyCfg,
)
from embodichain.lab.sim.cfg import VisualObjectCfg
from embodichain.lab.sim.material import VisualMaterialCfg
from embodichain.lab.sim.sensors import CameraCfg
from embodichain.lab.sim.shapes import SphereCfg
from embodichain.utils.math import matrix_from_quat, quat_from_matrix

from .env import DiffShotBasketballEnv
from .humanx_motion import convert_humanx_basketball_clips
from .preview import _annotate_banner, _make_grid, _render_cameras, _warmup_cameras
from .scene import DiffShotSceneCfg, resolve_unitree_g1_source
from .scoring import solve_pass_velocity

__all__ = [
    "G1SuperMimicController",
    "ensure_g1_supermimic_checkpoint",
    "run_supermimic_basketball_preview",
]

_SUPERMIMIC_REPO = "DexForceAI/embodichain_model"
_SUPERMIMIC_REV = "91fc38ab46030238eeb8762d38b3f3aac618ae18"
_SUPERMIMIC_FILE = "neural_dynamics/motion_tracking/g1/v1/weights.pt"
_DEFAULT_CACHE_DIR = (
    Path.home() / ".cache" / "embodichain" / "policies" / "g1-supermimic" / "v1"
)


def ensure_g1_supermimic_checkpoint(cache_dir: Path = _DEFAULT_CACHE_DIR) -> Path:
    """Resolve or download the official EmbodiChain ``g1-supermimic`` checkpoint."""
    expected = cache_dir / _SUPERMIMIC_FILE
    if expected.exists():
        return expected
    from huggingface_hub import hf_hub_download

    cache_dir.mkdir(parents=True, exist_ok=True)
    downloaded = hf_hub_download(
        repo_id=_SUPERMIMIC_REPO,
        filename=_SUPERMIMIC_FILE,
        revision=_SUPERMIMIC_REV,
        local_dir=str(cache_dir),
    )
    return Path(downloaded)


class G1SuperMimicController:
    """Self-contained zero-shot ``g1-supermimic`` actor matching ``UnitreeG1MotionRL-v1``.

    Implements the exact observation history (10 x 93 = 930), future-reference
    goal encoding (10 x 73 = 730), and hybrid leg-absolute / upper-body-residual
    setpoint mapping trained into ``weights.pt``.
    """

    def __init__(
        self,
        checkpoint_path: Path,
        num_envs: int,
        device: str | torch.device = "cuda:0",
    ) -> None:
        self.device = torch.device(device)
        self.num_envs = int(num_envs)
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

        pcfg = MotionTrackingPolicyCfg(**state["identity"]["policy"])
        pcfg.amp_bfloat16 = False
        self.policy = MotionTrackingPolicy(pcfg, self.device)
        self.policy.load_state_dict(state["policy"])
        self.policy.eval()

        wm_id = state["identity"]["wm"]
        self.joint_names: tuple[str, ...] = tuple(wm_id["joint_names"])
        self.dof = len(self.joint_names)
        self.resting = torch.tensor(
            wm_id["resting_position"], dtype=torch.float32, device=self.device
        )

        _, profile = resolve_unitree_g1_source()
        desc = profile["robot"]
        stiffness = dict(zip(desc["joint_names"], desc["stiffness"]))
        effort = dict(zip(desc["joint_names"], desc["effort_limit"]))
        self.scales = torch.tensor(
            [0.25 * float(effort[n]) / float(stiffness[n]) for n in self.joint_names],
            dtype=torch.float32,
            device=self.device,
        )
        # Legs (12) use resting-relative setpoints; waist + arms (17) use ref residuals.
        self.reference_weights = torch.tensor(
            [0.0] * 12 + [1.0] * 17, dtype=torch.float32, device=self.device
        )

        saved_mt = state["gym_config"]["env"]["extensions"]["motion_tracking"]
        self.reference_displacement = bool(
            saved_mt.get("reference_displacement", False)
        )
        self.history_steps = 10
        self.future_offsets = torch.arange(1, 11, dtype=torch.long, device=self.device)
        self.obs_dim = 3 * self.dof + 6
        self.history = torch.zeros(
            (self.num_envs, self.history_steps, self.obs_dim),
            dtype=torch.float32,
            device=self.device,
        )
        self.prev_action = torch.zeros(
            (self.num_envs, self.dof), dtype=torch.float32, device=self.device
        )

    @staticmethod
    def _local(rot: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
        return matrix_vector_product(rot.transpose(-1, -2), vec)

    @staticmethod
    def _orientation_6d(rot: torch.Tensor) -> torch.Tensor:
        return rot[..., :, :2].transpose(-1, -2).flatten(-2)

    def _encode_obs(self, state: dict[str, torch.Tensor]) -> torch.Tensor:
        gravity = -state["rot"][..., 2, :]
        return torch.cat(
            (
                state["q"] - self.resting,
                state["qd"],
                self._local(state["rot"], state["w"]),
                gravity,
                self.prev_action,
            ),
            dim=-1,
        )

    def _encode_goal(
        self,
        state: dict[str, torch.Tensor],
        reference: dict[str, torch.Tensor],
        future: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        origin = reference if self.reference_displacement else state
        disp = self._local(
            origin["rot"].unsqueeze(-3), future["pos"] - origin["pos"].unsqueeze(-2)
        )
        rel_rot = matrix_product(
            state["rot"].unsqueeze(-3).transpose(-1, -2), future["rot"]
        )
        return torch.cat(
            (
                disp,
                self._orientation_6d(rel_rot),
                future["q"],
                future["qd"],
                self._local(future["rot"], future["v"]),
                self._local(future["rot"], future["w"]),
            ),
            dim=-1,
        ).flatten(-2)

    def reset(self, state: dict[str, torch.Tensor]) -> None:
        """Initialize the 10-step proprioceptive history from the starting frame."""
        self.prev_action.zero_()
        obs = self._encode_obs(state)
        self.history[:] = obs.unsqueeze(1)

    @torch.no_grad()
    def act(
        self,
        state: dict[str, torch.Tensor],
        motion: MotionLibrary,
        frames: torch.Tensor,
        *,
        update_history: bool = True,
    ) -> torch.Tensor:
        """Compute 29-DOF target joint positions from current state and clip frame."""
        if update_history:
            obs = self._encode_obs(state)
            self.history = torch.cat((self.history[:, 1:], obs.unsqueeze(1)), dim=1)

        reference = motion.frame(frames)
        future = motion.future(frames, self.future_offsets)
        goal = self._encode_goal(state, reference, future)
        policy_in = torch.cat((self.history.flatten(1), goal), dim=-1)
        action = self.policy.actor(policy_in)
        self.prev_action = action

        next_frames = torch.minimum(
            frames + 1, motion.ends[motion.clip_ids(frames)] - 1
        )
        next_q = motion.frame(next_frames)["q"]
        setpoint = (
            action + self.reference_weights * (next_q - self.resting) / self.scales
        )
        return self.resting + self.scales * setpoint


def _read_robot_state(
    env: DiffShotBasketballEnv,
    policy_joint_ids: torch.Tensor,
    root_com: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Read root-origin world state in exact ``UnitreeG1MotionEnv`` convention."""
    robot = env.handles.robot
    assert robot is not None
    data = robot.body_data.fetch_state()
    pose = data["root_pose"]
    rot = matrix_from_quat(pose[:, 3:7])
    ang = data["root_ang_vel"]
    offset = (rot @ root_com.unsqueeze(-1)).squeeze(-1)
    return {
        "pos": pose[:, :3].clone(),
        "rot": rot,
        "quat": pose[:, 3:7].clone(),
        "q": data["qpos"].index_select(1, policy_joint_ids),
        "v": data["root_lin_vel"] - torch.cross(ang, offset, dim=-1),
        "w": ang.clone(),
        "qd": data["qvel"].index_select(1, policy_joint_ids),
    }


def _write_robot_state(
    env: DiffShotBasketballEnv,
    policy_joint_ids: torch.Tensor,
    root_com: torch.Tensor,
    state: dict[str, torch.Tensor],
) -> None:
    """Reset Unitree G1 to an exact reference clip start state (pose + velocity)."""
    robot = env.handles.robot
    assert robot is not None
    rot = state["rot"]
    ang = state["w"]
    offset = (rot @ root_com.unsqueeze(-1)).squeeze(-1)
    vel = state["v"] + torch.cross(ang, offset, dim=-1)
    robot.set_state(
        env_ids=list(range(env.num_envs)),
        joint_ids=policy_joint_ids.tolist(),
        root_pose=torch.cat((state["pos"], quat_from_matrix(rot)), dim=-1),
        qpos=state["q"],
        target_qpos=state["q"],
        qvel=state["qd"],
        root_velocity=torch.cat((vel, ang), dim=-1),
        clear_dynamics=True,
    )


def run_supermimic_basketball_preview(args: argparse.Namespace) -> dict[str, Any]:
    """Run zero-shot G1 SuperMimic on both HumanX basketball clips in DexUni."""
    output_dir: Path = args.output
    output_dir.mkdir(parents=True, exist_ok=True)
    verify_only = args.renderer == "no-render"

    checkpoint_path = ensure_g1_supermimic_checkpoint()
    bundle = convert_humanx_basketball_clips(
        spots_xy=((-2.75, 0.0), (-3.15, 0.0)),
        device="cuda:0",
    )
    motion = bundle.library
    num_envs = motion.num_clips  # 2: pumpfake_shot, catch_throw

    # Use nominal 1.0x G1 PD gains matching g1-supermimic training physics!
    scene_cfg = DiffShotSceneCfg(
        num_envs=num_envs,
        renderer=args.renderer,
        headless=True,
        g1_stiffness_scale=1.0,
        g1_damping_scale=1.0,
        g1_roll_boost=1.0,
        enable_broadcast_camera=not verify_only,
        enable_closeup_camera=False,
        enable_onboard_camera=not verify_only,
    )

    controller = G1SuperMimicController(checkpoint_path, num_envs, device="cuda:0")
    video_frames: list[np.ndarray] = []

    with DiffShotBasketballEnv(scene_cfg) as env:
        # Add a dedicated court-side shooter camera framing G1's full body + hoop.
        if not verify_only:
            fx = scene_cfg.camera_width * 0.72
            env.handles.cameras["shooter_cam"] = env.sim.add_sensor(
                CameraCfg(
                    uid="shooter_cam",
                    width=scene_cfg.camera_width,
                    height=scene_cfg.camera_height,
                    near=0.05,
                    far=35.0,
                    intrinsics=(
                        fx,
                        fx,
                        scene_cfg.camera_width * 0.5,
                        scene_cfg.camera_height * 0.5,
                    ),
                    enable_color=True,
                    enable_depth=False,
                    extrinsics=CameraCfg.ExtrinsicsCfg(
                        eye=(-4.9, -3.5, 2.25),
                        target=(-1.7, 0.0, 1.45),
                        up=(0.0, 0.0, 1.0),
                    ),
                )
            )
            # Small translucent cyan ghost ball showing HumanX reference ball path.
            ghost_ball = env.sim.add_visual_object(
                VisualObjectCfg(
                    uid="ref_ball_ghost",
                    init_pos=(-2.5, 0.0, 1.2),
                    shape=SphereCfg(
                        radius=0.075,
                        resolution=20,
                        visual_material=VisualMaterialCfg(
                            uid="ref_ball_cyan",
                            base_color=[0.10, 0.90, 0.98, 1.0],
                            metallic=0.0,
                            roughness=0.25,
                        ),
                    ),
                )
            )
            env.sim.prepare()
            _warmup_cameras(env, frames=4)
        else:
            ghost_ball = None

        robot = env.handles.robot
        assert robot is not None
        policy_joint_ids = torch.tensor(
            [robot.joint_names.index(n) for n in controller.joint_names],
            device=env.device,
        )
        root_com = robot.get_com_pose(["pelvis"])[:, 0, :3].clone()

        # Initialize both arenas to frame 0 of their respective HumanX basketball clips.
        frames = motion.starts.clone()
        start_state = motion.frame(frames)
        _write_robot_state(env, policy_joint_ids, root_com, start_state)

        # Initialize the physical basketball at each clip's aligned frame-0 pose & velocity.
        # Clamp initial height above ball radius so floor contact does not clip on frame 0;
        # for catch-and-throw, solve exact ballistic pass velocity to reach the catch frame.
        init_pos_list = []
        init_vel_list = []
        min_ball_z = scene_cfg.hoop.ball_radius + 0.02
        for name in motion.names:
            p0 = torch.tensor(
                bundle.obj_pos[name][0], dtype=torch.float32, device=env.device
            ).clone()
            p0[2] = max(float(p0[2].item()), min_ball_z)
            v0 = torch.tensor(
                bundle.obj_vel[name][0], dtype=torch.float32, device=env.device
            )
            in_c = np.where(bundle.contact[name] > 0.5)[0]
            if len(in_c) > 0 and int(in_c[0]) > 5:
                catch_f = int(in_c[0])
                p_catch = torch.tensor(
                    bundle.obj_pos[name][catch_f],
                    dtype=torch.float32,
                    device=env.device,
                )
                v0 = solve_pass_velocity(p0, p_catch, flight_time=catch_f * 0.02)
            init_pos_list.append(p0)
            init_vel_list.append(v0)
        init_ball_pos = torch.stack(init_pos_list, dim=0)
        init_ball_vel = torch.stack(init_vel_list, dim=0)
        env._set_ball_state(init_ball_pos, lin_vel=init_ball_vel)
        if ghost_ball is not None:
            gpose = torch.zeros((num_envs, 7), dtype=torch.float32, device=env.device)
            gpose[:, :3] = init_ball_pos
            gpose[:, 6] = 1.0
            ghost_ball.set_local_pose(gpose)

        state = _read_robot_state(env, policy_joint_ids, root_com)
        controller.reset(state)
        if not verify_only:
            _warmup_cameras(env, frames=6)

        max_steps = int(motion.lengths.max().item()) - 1
        clip_lengths = [int(x) for x in motion.lengths.cpu().tolist()]
        root_pos_errs = [[] for _ in range(num_envs)]
        joint_maes = [[] for _ in range(num_envs)]
        pelvis_zs = [[] for _ in range(num_envs)]
        tilts_deg = [[] for _ in range(num_envs)]
        hand_ref_ball_dists = [[] for _ in range(num_envs)]
        hand_phys_contact = [0 for _ in range(num_envs)]
        fallen_step = [-1 for _ in range(num_envs)]

        pumpfake_frames: list[np.ndarray] = []
        pumpfake_labels: list[str] = []
        catch_frames: list[np.ndarray] = []
        catch_labels: list[str] = []
        onboard_frames: list[np.ndarray] = []
        onboard_labels: list[str] = []

        # Keyframe indices for 6-panel visual contact sheets.
        pumpfake_kf = {0, 50, 105, 148, 175, 225}
        catch_kf = {0, 32, 52, 92, 122, 165}

        # Preload reference object trajectories as tensors.
        obj_pos_tensors = [
            torch.tensor(bundle.obj_pos[n], dtype=torch.float32, device=env.device)
            for n in motion.names
        ]
        contact_tensors = [
            torch.tensor(bundle.contact[n], dtype=torch.float32, device=env.device)
            for n in motion.names
        ]

        # Track target_qpos mapped back to robot's full joint order.
        inv_joint_ids = torch.argsort(policy_joint_ids)

        for step_idx in range(max_steps):
            target_policy_q = controller.act(
                state, motion, frames, update_history=(step_idx > 0)
            )
            target_robot_q = target_policy_q.index_select(1, inv_joint_ids)

            # Update reference ghost ball marker before stepping/rendering.
            local_f = (frames - motion.starts).clamp(min=0)
            ref_ball_now = torch.stack(
                [
                    obj_pos_tensors[i][min(int(local_f[i].item()), clip_lengths[i] - 1)]
                    for i in range(num_envs)
                ],
                dim=0,
            )
            if ghost_ball is not None:
                gpose = torch.zeros(
                    (num_envs, 7), dtype=torch.float32, device=env.device
                )
                gpose[:, :3] = ref_ball_now
                gpose[:, 6] = 1.0
                ghost_ball.set_local_pose(gpose)

            tel = env.step(joint_targets=target_robot_q)
            frames = torch.minimum(frames + 1, motion.ends - 1)
            state = _read_robot_state(env, policy_joint_ids, root_com)
            ref = motion.frame(frames)
            hand_mid = env.get_hand_midpoint()

            for i in range(num_envs):
                if step_idx >= clip_lengths[i] - 1:
                    continue
                pos_err = float(
                    torch.linalg.norm(state["pos"][i] - ref["pos"][i]).item()
                )
                j_mae = float(torch.mean(torch.abs(state["q"][i] - ref["q"][i])).item())
                pz = float(state["pos"][i, 2].item())
                up_dot = float(torch.clamp(state["rot"][i, 2, 2], -1.0, 1.0).item())
                tilt = math.degrees(math.acos(up_dot))
                root_pos_errs[i].append(pos_err)
                joint_maes[i].append(j_mae)
                pelvis_zs[i].append(pz)
                tilts_deg[i].append(tilt)
                if hand_mid is not None:
                    f_i = min(step_idx + 1, clip_lengths[i] - 1)
                    if contact_tensors[i][f_i].item() > 0.5:
                        d_hb = float(
                            torch.linalg.norm(
                                hand_mid[i] - obj_pos_tensors[i][f_i]
                            ).item()
                        )
                        hand_ref_ball_dists[i].append(d_hb)
                if bool(tel.hand_ball_contact[i].item()):
                    hand_phys_contact[i] += 1
                if fallen_step[i] < 0 and (pz < 0.42 or tilt > 55.0):
                    fallen_step[i] = step_idx

            if not verify_only:
                need_shot = (
                    step_idx % 2 == 0 or step_idx in pumpfake_kf or step_idx in catch_kf
                )
                if need_shot:
                    cam_names = (
                        ("shooter_cam", "onboard_rgb")
                        if step_idx in pumpfake_kf
                        else ("shooter_cam",)
                    )
                    caps = _render_cameras(env, cam_names)
                    scam = caps.get("shooter_cam")
                    if scam is not None:
                        if step_idx in pumpfake_kf:
                            pumpfake_frames.append(scam[0])
                            pumpfake_labels.append(
                                f"t={step_idx * 0.02:.2f}s | root_err={root_pos_errs[0][-1]:.2f}m | z={pelvis_zs[0][-1]:.2f}m"
                            )
                        if step_idx in catch_kf and step_idx < clip_lengths[1] - 1:
                            catch_frames.append(scam[1])
                            catch_labels.append(
                                f"t={step_idx * 0.02:.2f}s | root_err={root_pos_errs[1][-1]:.2f}m | z={pelvis_zs[1][-1]:.2f}m"
                            )
                        if step_idx in pumpfake_kf and "onboard_rgb" in caps:
                            onboard_frames.append(caps["onboard_rgb"][0])
                            onboard_labels.append(
                                f"Pump-Fake Head RGB · t={step_idx * 0.02:.2f}s"
                            )
                        if step_idx % 2 == 0:
                            # Compose side-by-side video frame (Pump-Fake left, Catch-Throw right).
                            left = Image.fromarray(scam[0]).resize(
                                (640, 368), Image.Resampling.LANCZOS
                            )
                            right = Image.fromarray(scam[1]).resize(
                                (640, 368), Image.Resampling.LANCZOS
                            )
                            combo = np.concatenate(
                                (np.asarray(left), np.asarray(right)), axis=1
                            )
                            st0 = "UPRIGHT" if fallen_step[0] < 0 else "FALLEN"
                            st1 = "UPRIGHT" if fallen_step[1] < 0 else "FALLEN"
                            vframe = _annotate_banner(
                                combo,
                                "Zero-Shot G1 SuperMimic on DexUni Basketball Court (HumanX Clips · 50 Hz)",
                                f"Left: Pump-Fake Shot ({st0}, err={root_pos_errs[0][-1]:.2f}m)  |  "
                                f"Right: Catch & Throw ({st1}, err={root_pos_errs[1][-1]:.2f}m)  |  Cyan=Ref Ball, Orange=Phys Ball",
                                badge=f"t={step_idx * 0.02:.2f}s",
                                badge_color=(
                                    (24, 196, 120)
                                    if (fallen_step[0] < 0 and fallen_step[1] < 0)
                                    else (245, 165, 35)
                                ),
                            )
                            video_frames.append(vframe)

    summary_clips = []
    for i, name in enumerate(motion.names):
        total_f = clip_lengths[i] - 1
        survived = total_f if fallen_step[i] < 0 else fallen_step[i]
        summary_clips.append(
            {
                "clip": name,
                "frames_50hz": clip_lengths[i],
                "duration_s": round(clip_lengths[i] / 50.0, 2),
                "survived_frames": survived,
                "survival_ratio": round(survived / max(1, total_f), 3),
                "mean_root_pos_err_m": round(float(np.mean(root_pos_errs[i])), 4),
                "max_root_pos_err_m": round(float(np.max(root_pos_errs[i])), 4),
                "mean_joint_mae_rad": round(float(np.mean(joint_maes[i])), 4),
                "mean_joint_mae_deg": round(
                    math.degrees(float(np.mean(joint_maes[i]))), 2
                ),
                "min_pelvis_z_m": round(float(np.min(pelvis_zs[i])), 4),
                "max_pelvis_z_m": round(float(np.max(pelvis_zs[i])), 4),
                "max_torso_tilt_deg": round(float(np.max(tilts_deg[i])), 1),
                "mean_hand_to_ref_ball_during_contact_m": (
                    round(float(np.mean(hand_ref_ball_dists[i])), 4)
                    if hand_ref_ball_dists[i]
                    else None
                ),
                "physical_hand_ball_contact_frames": hand_phys_contact[i],
            }
        )

    if not verify_only:
        if pumpfake_frames:
            _make_grid(
                pumpfake_frames[:6],
                pumpfake_labels[:6],
                cols=3,
                header="Zero-Shot G1 SuperMimic · HumanX Pump-Fake & Shot (DexUni 50 Hz)",
                cell_size=(480, 270),
            ).save(output_dir / "01_pumpfake_sequence.png")
        if catch_frames:
            _make_grid(
                catch_frames[:6],
                catch_labels[:6],
                cols=3,
                header="Zero-Shot G1 SuperMimic · HumanX Catch, Hold & Throw (DexUni 50 Hz)",
                cell_size=(480, 270),
            ).save(output_dir / "02_catch_throw_sequence.png")
        if onboard_frames:
            _make_grid(
                onboard_frames[:6],
                onboard_labels[:6],
                cols=3,
                header="Unitree G1 Onboard Head RGB Camera During Zero-Shot Pump-Fake Shot",
                cell_size=(420, 315),
            ).save(output_dir / "03_onboard_rgb_sequence.png")
        if video_frames:
            import imageio.v2 as imageio

            mp4_path = output_dir / "supermimic_basketball_preview.mp4"
            with imageio.get_writer(
                mp4_path, fps=25, codec="libx264", quality=8
            ) as writer:
                for frame in video_frames:
                    writer.append_data(frame)

    report = {
        "policy": "g1-supermimic (zero-shot, LAFAN1 pretrained)",
        "checkpoint": str(checkpoint_path),
        "motion_archive": str(bundle.motion_npz_path),
        "clips": summary_clips,
        "output_dir": str(output_dir.resolve()),
    }
    (output_dir / "supermimic_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run zero-shot G1 SuperMimic on HumanX basketball clips in DexUni."
    )
    parser.add_argument(
        "--renderer",
        choices=("fast-rt", "hybrid", "rt", "no-render"),
        default="fast-rt",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/diffshot_supermimic"),
    )
    run_supermimic_basketball_preview(parser.parse_args(argv))


if __name__ == "__main__":
    main()
