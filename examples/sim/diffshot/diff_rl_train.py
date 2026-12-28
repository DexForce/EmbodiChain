# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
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

"""Train and evaluate a closed-loop Differentiable RL Unitree G1 shooting policy.

Trains a single neural shooting policy ``pi_theta(o_t)`` on top of
:class:`DiffShotShootRLEnv` using EmbodiChain's native
:class:`DifferentiableTrainer` + :class:`APG` (``FullBPTTStrategy``,
``rollout_mode="complete"``) or optional ``--algo shac``
(:class:`APGActorCritic` + ``TruncatedBPTTStrategy``), then validates the
frozen policy inside an independent non-differentiable 16-segment hollow-rim
DexUni basketball court across three physical benchmarks:

1. **Standard 16 Half-Court Spots** (``OVERHEAD_16_SPOTS``) with exact
   ``verify_trajectory_parity`` release check and optional ``director_demo``
   recording export;
2. **Unseen Continuous 32-Spot Half-Court Generalization** (continuous random
   distances, court azimuths, and robot heading yaw misalignments);
3. **Mid-Lift Shooting-Arm Disturbance Recovery** (exact ``diff_mpc_shoot``
   step-2 actuator perturbation comparing Open-Loop vs. real-time closed-loop
   DiffRL policy).

Run::

    python -m examples.sim.diffshot.diff_rl_train \
      --updates 300 --num-envs 32 --output outputs/diffshot_rl
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from tensordict import TensorDict

from embodichain.compute.trajectory import (
    BSplineTrajectoryParam,
    BSplineTrajectorySpec,
)
from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import (
    ArticulationRootPropertiesCfg,
    JointDrivePropertiesCfg,
    NewtonPhysicsCfg,
    RenderCfg,
    RigidObjectCfg,
    RobotCfg,
)
from embodichain.lab.sim.diff import verify_trajectory_parity
from embodichain.lab.sim.sensors import ContactSensorCfg
from embodichain.lab.sim.shapes import PlaneCfg, SphereCfg
from embodichain.learning.models import MLP
from embodichain.learning.rl.algo import (
    APG,
    APGActorCritic,
    APGActorCriticCfg,
    APGCfg,
)
from embodichain.learning.rl.differentiable_trainer import (
    DifferentiableTrainer,
    DifferentiableTrainerCfg,
)
from embodichain.learning.rl.normalization import RunningObservationNormalizer
from embodichain.learning.rl.policies import ActorCritic, ActorOnly, Policy
from embodichain.learning.rl.utils import OptimizerCfg

from .diff_mpc_shoot import (
    DEFAULT_MPC_G1_SPOTS,
    _build_arm_disturb_vector,
)
from .diff_overhead_16spot import (
    DiffShotSpot,
    NUM_KNOTS,
    OVERHEAD_16_SPOTS,
    PELVIS_HEIGHT_M,
    UPPER_DOF_COUNT,
    UPPER_START_IDX,
    _ball_contact_attrs,
    _robot_contact_attrs,
    _shared_mujoco_options,
    _shooting_drive_maps_stable,
    build_stable_shot_pocket_qpos,
)
from .diff_rl_env import (
    OBS_DIM,
    PHYSICS_DT_S,
    DiffShotShootRLCfg,
    DiffShotShootRLEnv,
    _DEFAULT_RESIDUAL_SCALES,
    build_canonical_obs,
    build_diffshot_rl_env_cfg,
    build_leg_extension_seq,
    build_overhead_prior_knots_batched,
    default_entry_angle_deg,
    rl_upper_bounds,
    step_action_alpha,
    world_to_pelvis_vectors,
)
from .scene import (
    DiffShotSceneCfg,
    build_backboard_cfg,
    build_hoop_rim_cfg,
    resolve_unitree_g1_source,
)
from .scoring import (
    HoopGeometryCfg,
    SHOT_TYPE_BANK,
    SHOT_TYPE_NONE,
    SHOT_TYPE_RIM_IN,
    SHOT_TYPE_SWISH,
    ShotScoreTracker,
    compute_min_rim_clearance_m,
)

__all__ = [
    "evaluate_diffshot_rl_policy",
    "load_diffshot_rl_bundle",
    "train_diffshot_rl_policy",
]

_SHOT_LABELS = {
    SHOT_TYPE_NONE: "MISS",
    SHOT_TYPE_SWISH: "SWISH",
    SHOT_TYPE_RIM_IN: "RIM-IN",
    SHOT_TYPE_BANK: "BANK SHOT",
}

# Early-lift shooting-arm actuator perturbation step (t = 20 ms, ball cradled
# on palm prior to the t = 40 ms overhead release snap), using the exact
# right-arm offset amplitudes from diff_mpc_shoot.DEFAULT_ARM_DISTURB_MAP.
DEFAULT_RL_DISTURB_STEPS: tuple[int, ...] = (1,)


def _build_policy(
    *,
    algo: str,
    hidden_sizes: tuple[int, ...],
    device: torch.device,
) -> Policy:
    """Construct an initialized ``ActorOnly`` (APG) or ``ActorCritic`` (SHAC)."""
    actor = MLP(
        OBS_DIM,
        UPPER_DOF_COUNT,
        list(hidden_sizes),
        activation="elu",
        last_activation="tanh",
        use_layernorm=True,
    )
    # Near-zero initial residual actions keep Update 0 cleanly on the overhead prior.
    actor.init_orthogonal([math.sqrt(2.0)] * len(hidden_sizes) + [0.05])
    if algo == "apg":
        return ActorOnly(
            obs_dim=OBS_DIM,
            action_dim=UPPER_DOF_COUNT,
            device=device,
            actor=actor,
        )
    if algo == "shac":
        critic = MLP(
            OBS_DIM, 1, list(hidden_sizes), activation="elu", use_layernorm=True
        )
        critic.init_orthogonal([math.sqrt(2.0)] * len(hidden_sizes) + [1.0])
        return ActorCritic(
            obs_dim=OBS_DIM,
            action_dim=UPPER_DOF_COUNT,
            device=device,
            actor=actor,
            critic=critic,
        )
    raise ValueError(f"Unsupported algorithm {algo!r}; expected 'apg' or 'shac'.")


@torch.no_grad()
def _eval_policy_in_training_env(
    env: DiffShotShootRLEnv,
    policy: Policy,
    obs_normalizer: RunningObservationNormalizer | None,
    *,
    spots: tuple[DiffShotSpot, ...] = OVERHEAD_16_SPOTS,
    yaw_errors_deg: tuple[float, ...] | None = None,
) -> dict[str, Any]:
    """Run a fast deterministic rollout inside the canonical training env.

    Evaluates ``min(len(spots), env.num_envs)`` spots in one GPU pass (padding
    remaining env slots with repeated spots if ``env.num_envs > len(spots)``)
    and returns summary accuracy metrics plus canonical release ``(pos, vel)``
    for the requested spots.
    """
    was_training = policy.training
    policy.eval()
    n_req = len(spots)
    n_env = env.num_envs
    if n_req > n_env:
        spots = spots[:n_env]
        n_req = n_env
    dev = env.device

    dists = torch.tensor(
        [spots[i % n_req].distance_m for i in range(n_env)],
        dtype=torch.float32,
        device=dev,
    )
    if yaw_errors_deg is None:
        yaws = torch.zeros(n_env, dtype=torch.float32, device=dev)
    else:
        yaws = torch.tensor(
            [math.radians(yaw_errors_deg[i % n_req]) for i in range(n_env)],
            dtype=torch.float32,
            device=dev,
        )
    entries = default_entry_angle_deg(dists)

    env.set_eval_mode(True, fixed_targets=(dists, yaws, entries))
    try:
        obs, _ = env.reset()
        term_info: dict[str, Any] = {}
        ep_return = torch.zeros(n_env, dtype=torch.float32, device=dev)
        horizon = env.rl_cfg.horizon_steps
        for _ in range(horizon):
            obs_in = (
                obs_normalizer.normalize(obs) if obs_normalizer is not None else obs
            )
            td = TensorDict({"obs": obs_in}, batch_size=[n_env], device=dev)
            action = policy(td, deterministic=True)["action"].clamp(-1.0, 1.0)
            obs, reward, _term, _trunc, info = env.step(action)
            ep_return = ep_return + reward
            if "rim_err_m" in info:
                term_info = info
    finally:
        env.set_eval_mode(False)
        if was_training:
            policy.train()

    rim_cm = term_info["rim_err_m"][:n_req].detach().cpu().numpy() * 100.0
    entry_deg = term_info["entry_deg"][:n_req].detach().cpu().numpy()
    backspin = term_info["backspin_rad_s"][:n_req].detach().cpu().numpy()
    sep_m = term_info["sep_min_m"][:n_req].detach().cpu().numpy()
    ball_z = term_info["ball_z_world"][:n_req].detach().cpu().numpy()
    success = term_info["success"][:n_req].detach().cpu().numpy()
    return {
        "mean_rim_err_cm": float(np.mean(rim_cm)),
        "max_rim_err_cm": float(np.max(rim_cm)),
        "min_rim_err_cm": float(np.min(rim_cm)),
        "swish_pred_count": int(np.sum(success)),
        "num_eval_spots": n_req,
        "mean_entry_deg": float(np.mean(entry_deg)),
        "mean_backspin_rad_s": float(np.mean(backspin)),
        "mean_sep_m": float(np.mean(sep_m)),
        "mean_ball_z_m": float(np.mean(ball_z)),
        "mean_return": float(ep_return[:n_req].mean().item()),
        "opt_pos": term_info["opt_pos"][:n_req].detach().cpu().numpy(),
        "opt_vel": term_info["opt_vel"][:n_req].detach().cpu().numpy(),
    }


def _save_bundle(
    path: Path,
    *,
    policy: Policy,
    obs_normalizer: RunningObservationNormalizer | None,
    algo: str,
    hidden_sizes: tuple[int, ...],
    rl_cfg: DiffShotShootRLCfg,
    ball_init_pelvis: np.ndarray,
    best_eval: dict[str, Any],
    train_history: list[dict[str, float]],
) -> None:
    """Save a self-contained inference + metadata checkpoint bundle."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "diffshot_rl_policy_v1",
        "algo": algo,
        "hidden_sizes": list(hidden_sizes),
        "obs_dim": OBS_DIM,
        "action_dim": UPPER_DOF_COUNT,
        "rl_cfg": asdict(rl_cfg),
        "ball_init_pelvis": ball_init_pelvis.astype(np.float32).tolist(),
        "policy_state_dict": {
            k: v.detach().cpu() for k, v in policy.state_dict().items()
        },
        "obs_normalizer_state_dict": (
            {
                k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v)
                for k, v in obs_normalizer.state_dict().items()
            }
            if obs_normalizer is not None
            else None
        ),
        "best_eval": {
            k: v for k, v in best_eval.items() if k not in ("opt_pos", "opt_vel")
        },
        "train_history": train_history,
    }
    torch.save(payload, path)


def load_diffshot_rl_bundle(
    path: Path | str, *, device: str | torch.device = "cuda:0"
) -> tuple[
    Policy, RunningObservationNormalizer | None, DiffShotShootRLCfg, dict[str, Any]
]:
    """Load a saved ``best_policy.pt`` inference bundle onto ``device``."""
    dev = torch.device(device)
    payload = torch.load(Path(path), map_location=dev, weights_only=False)
    algo = str(payload["algo"])
    hidden_sizes = tuple(int(h) for h in payload["hidden_sizes"])
    rl_cfg_raw = dict(payload["rl_cfg"])
    if "disturb_steps" in rl_cfg_raw:
        rl_cfg_raw["disturb_steps"] = tuple(int(s) for s in rl_cfg_raw["disturb_steps"])
    rl_cfg = DiffShotShootRLCfg(**rl_cfg_raw)

    policy = _build_policy(algo=algo, hidden_sizes=hidden_sizes, device=dev)
    policy.load_state_dict(payload["policy_state_dict"])
    policy.eval()

    norm_state = payload.get("obs_normalizer_state_dict")
    obs_normalizer: RunningObservationNormalizer | None = None
    if norm_state is not None:
        obs_normalizer = RunningObservationNormalizer(OBS_DIM, dev)
        obs_normalizer.load_state_dict(norm_state)
    return policy, obs_normalizer, rl_cfg, payload


def train_diffshot_rl_policy(
    *,
    num_envs: int = 32,
    num_updates: int = 300,
    algo: str = "apg",
    lr: float = 1.2e-3,
    hidden_sizes: tuple[int, ...] = (256, 256),
    max_yaw_deg: float = 10.0,
    disturb_prob: float = 0.40,
    ball_init_jitter_m: float = 0.004,
    curriculum_warmup_resets: int = 35,
    use_residual_prior: bool = True,
    eval_interval: int = 20,
    seed: int = 42,
    device: str = "cuda:0",
    output_dir: Path = Path("outputs/diffshot_rl"),
) -> dict[str, Any]:
    """Train a closed-loop Unitree G1 shooting policy via Differentiable RL.

    Args:
        num_envs: Parallel DexUni environments per rollout update.
        num_updates: Total APG/SHAC optimizer updates.
        algo: ``"apg"`` (default, full 22-step BPTT with ``ActorOnly``) or
            ``"shac"`` (segmented 11-step TBPTT with ``ActorCritic``).
        lr: Initial Adam learning rate (decayed via cosine schedule).
        hidden_sizes: Hidden MLP layer widths.
        max_yaw_deg: Maximum heading yaw misalignment during training (deg).
        disturb_prob: Probability of injecting a random early-lift arm disturbance.
        ball_init_jitter_m: Initial hand-cradled ball position jitter half-range (m).
        curriculum_warmup_resets: Number of resets over which yaw/disturbance ramp up.
        use_residual_prior: Whether policy predicts residuals over the smooth
            distance-conditioned overhead shooting prior.
        eval_interval: Evaluate on fixed canonical spots every N updates.
        seed: Random seed.
        device: CUDA device string.
        output_dir: Output directory for checkpoints, logs, and evaluation reports.

    Returns:
        Dictionary containing training metrics, checkpoint paths, and canonical
        release states for parity verification.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)

    rl_cfg = DiffShotShootRLCfg(
        horizon_steps=22,
        max_yaw_deg=max_yaw_deg,
        disturb_prob=disturb_prob,
        ball_init_jitter_m=ball_init_jitter_m,
        curriculum_warmup_resets=curriculum_warmup_resets,
        use_residual_prior=use_residual_prior,
    )
    env_cfg = build_diffshot_rl_env_cfg(
        num_envs=num_envs, device=device, task_cfg=rl_cfg
    )

    t0 = time.perf_counter()
    env = DiffShotShootRLEnv(env_cfg)
    try:
        dev = env.device
        policy = _build_policy(algo=algo, hidden_sizes=hidden_sizes, device=dev)

        if algo == "apg":
            algo_cfg = APGCfg(
                device=str(dev),
                gamma=1.0,
                ent_coef=0.0,
                max_grad_norm=0.8,
                skip_nonfinite_updates=True,
                optimizer=OptimizerCfg(name="adam", learning_rate=lr),
                lr_scheduler={"name": "cosine", "kwargs": {"eta_min": lr * 0.035}},
            )
            algorithm: APG = APG(algo_cfg, policy)
            trainer_cfg = DifferentiableTrainerCfg(
                rollout_mode="complete",
                segment_length=rl_cfg.horizon_steps,
                update_horizon=rl_cfg.horizon_steps,
                deterministic_actions=True,
                clip_actions_to_space=True,
                action_adjoint_max_norm=4.0,
                normalize_observations=True,
                rollout_seed=seed,
                checkpoint_dir=str(output_dir / "checkpoints"),
                experiment_name="diffshot_apg",
            )
        else:
            algo_cfg_ac = APGActorCriticCfg(
                device=str(dev),
                gamma=0.99,
                gae_lambda=0.95,
                ent_coef=0.0,
                max_grad_norm=1.0,
                critic_max_grad_norm=1.0,
                critic_epochs=6,
                critic_minibatches=4,
                normalize_return=True,
                skip_nonfinite_updates=True,
                optimizer=OptimizerCfg(name="adam", learning_rate=lr),
                critic_optimizer=OptimizerCfg(name="adam", learning_rate=lr * 2.5),
                lr_scheduler={"name": "cosine", "kwargs": {"eta_min": lr * 0.08}},
            )
            algorithm = APGActorCritic(algo_cfg_ac, policy)
            trainer_cfg = DifferentiableTrainerCfg(
                rollout_mode="segmented",
                segment_length=rl_cfg.horizon_steps // 2,
                update_horizon=rl_cfg.horizon_steps,
                deterministic_actions=False,
                clip_actions_to_space=True,
                action_adjoint_max_norm=4.0,
                normalize_observations=True,
                rollout_seed=seed,
                checkpoint_dir=str(output_dir / "checkpoints"),
                experiment_name="diffshot_shac",
            )

        trainer = DifferentiableTrainer(trainer_cfg, env, policy, algorithm)
        algorithm._prepare_schedule(num_updates, num_updates)

        best_score = -float("inf")
        best_eval: dict[str, Any] = {}
        best_bundle_path = output_dir / "best_policy.pt"
        train_history: list[dict[str, float]] = []

        # Balanced ±max_yaw_deg stress pattern across the 16 canonical spots for
        # joint zero-yaw + yaw-misalignment checkpoint selection.
        yaw_stress_deg: tuple[float, ...] = tuple(
            max_yaw_deg * f
            for f in (
                -1.0,
                +1.0,
                -0.8,
                +0.8,
                -0.6,
                +0.6,
                -0.4,
                +0.4,
                -0.9,
                +0.9,
                -0.7,
                +0.7,
                -0.5,
                +0.5,
                -0.3,
                +0.3,
            )
        )

        # Baseline evaluation before update 0 (measures zero-residual prior).
        init_eval = _eval_policy_in_training_env(
            env, policy, trainer.observation_normalizer
        )
        print(
            f"[DiffRL init  0/{num_updates}] eval_16spot mean_dr={init_eval['mean_rim_err_cm']:5.2f}cm "
            f"max_dr={init_eval['max_rim_err_cm']:5.2f}cm pred_swish={init_eval['swish_pred_count']}/{init_eval['num_eval_spots']} "
            f"entry={init_eval['mean_entry_deg']:4.1f}deg ret={init_eval['mean_return']:+.3f}",
            flush=True,
        )
        best_score = init_eval["mean_return"]
        best_eval = init_eval
        _save_bundle(
            best_bundle_path,
            policy=policy,
            obs_normalizer=trainer.observation_normalizer,
            algo=algo,
            hidden_sizes=hidden_sizes,
            rl_cfg=rl_cfg,
            ball_init_pelvis=env.ball_init_pelvis,
            best_eval=best_eval,
            train_history=train_history,
        )
        trainer.collector.reset(seed=seed)

        for upd in range(num_updates):
            metrics = trainer.update_once()
            row: dict[str, float] = {
                "update": float(upd + 1),
                "loss": float(metrics.get("loss", float("nan"))),
                "objective": float(metrics.get("objective", float("nan"))),
                "grad_norm": float(metrics.get("grad_norm", float("nan"))),
                "skipped": float(metrics.get("skipped_update", 0.0)),
                "lr": float(metrics.get("learning_rate", lr)),
                "adjoint_mean_norm": float(
                    metrics.get("action_adjoint_preclip_mean_norm", 0.0)
                ),
                "elapsed_s": float(time.perf_counter() - t0),
            }

            eff_interval = (
                max(1, eval_interval // 2)
                if (upd + 1) >= int(num_updates * 0.65)
                else max(1, eval_interval)
            )
            do_eval = (
                (upd + 1) % eff_interval == 0 or upd == 0 or upd == num_updates - 1
            )
            if do_eval:
                ev = _eval_policy_in_training_env(
                    env, policy, trainer.observation_normalizer
                )
                ev_yaw = (
                    _eval_policy_in_training_env(
                        env,
                        policy,
                        trainer.observation_normalizer,
                        yaw_errors_deg=yaw_stress_deg,
                    )
                    if max_yaw_deg > 0.0
                    else ev
                )
                row["eval_mean_rim_err_cm"] = ev["mean_rim_err_cm"]
                row["eval_max_rim_err_cm"] = ev["max_rim_err_cm"]
                row["eval_swish_pred"] = float(ev["swish_pred_count"])
                row["eval_entry_deg"] = ev["mean_entry_deg"]
                row["eval_mean_return"] = ev["mean_return"]
                row["eval_yaw_mean_rim_err_cm"] = ev_yaw["mean_rim_err_cm"]
                row["eval_yaw_swish_pred"] = float(ev_yaw["swish_pred_count"])
                joint_score = 0.5 * (
                    ev["mean_return"] + ev_yaw["mean_return"]
                ) + 0.004 * (ev["swish_pred_count"] + ev_yaw["swish_pred_count"])
                improved = joint_score > best_score
                if improved:
                    best_score = joint_score
                    best_eval = ev
                    _save_bundle(
                        best_bundle_path,
                        policy=policy,
                        obs_normalizer=trainer.observation_normalizer,
                        algo=algo,
                        hidden_sizes=hidden_sizes,
                        rl_cfg=rl_cfg,
                        ball_init_pelvis=env.ball_init_pelvis,
                        best_eval=best_eval,
                        train_history=train_history + [row],
                    )
                print(
                    f"[DiffRL upd {upd + 1:3d}/{num_updates}] obj={row['objective']:+7.3f} "
                    f"gnorm={row['grad_norm']:5.2f} skip={int(row['skipped'])} | "
                    f"eval16 dr={ev['mean_rim_err_cm']:5.2f}cm (max={ev['max_rim_err_cm']:5.2f}cm, "
                    f"ent={ev['mean_entry_deg']:4.1f}deg, pred={ev['swish_pred_count']:2d}/16) | "
                    f"yaw±{max_yaw_deg:.0f} dr={ev_yaw['mean_rim_err_cm']:5.2f}cm "
                    f"(pred={ev_yaw['swish_pred_count']:2d}/16) jret={joint_score:+.3f} "
                    f"{'*BEST*' if improved else ''} ({row['elapsed_s']:.1f}s)",
                    flush=True,
                )
                # Ensure clean reset before the next training update.
                trainer.collector.reset()
            train_history.append(row)

        # Save final native EmbodiChain checkpoint as well as refreshed best bundle.
        native_ckpt = trainer.save_checkpoint(output_dir / "trainer_latest.pt")
        # Reload best weights to capture exact canonical release state for parity check.
        best_policy, best_norm, _, _ = load_diffshot_rl_bundle(
            best_bundle_path, device=dev
        )
        final_best_eval = _eval_policy_in_training_env(
            env, best_policy, best_norm, spots=OVERHEAD_16_SPOTS
        )
        _save_bundle(
            best_bundle_path,
            policy=best_policy,
            obs_normalizer=best_norm,
            algo=algo,
            hidden_sizes=hidden_sizes,
            rl_cfg=rl_cfg,
            ball_init_pelvis=env.ball_init_pelvis,
            best_eval=final_best_eval,
            train_history=train_history,
        )
        elapsed_s = time.perf_counter() - t0
        return {
            "algo": algo,
            "num_envs": num_envs,
            "num_updates": num_updates,
            "elapsed_s": round(elapsed_s, 2),
            "num_skipped_updates": int(trainer.num_skipped_updates),
            "best_bundle_path": str(best_bundle_path),
            "native_checkpoint_path": str(native_ckpt),
            "best_canonical_eval": {
                k: v
                for k, v in final_best_eval.items()
                if k not in ("opt_pos", "opt_vel")
            },
            "canonical_16_opt_pos": final_best_eval["opt_pos"],
            "canonical_16_opt_vel": final_best_eval["opt_vel"],
            "train_history": train_history,
        }
    finally:
        env.close()


@torch.no_grad()
def _run_court_closed_loop_eval(
    *,
    policy: Policy,
    obs_normalizer: RunningObservationNormalizer | None,
    rl_cfg: DiffShotShootRLCfg,
    ball_init_pelvis: np.ndarray,
    spots: tuple[DiffShotSpot, ...],
    yaw_errors_deg: tuple[float, ...],
    device: str = "cuda:0",
    total_steps: int = 110,
    disturb_steps: tuple[int, ...] = (),
    open_loop_controls: np.ndarray | None = None,
    canonical_opt_pos: np.ndarray | None = None,
    canonical_opt_vel: np.ndarray | None = None,
    record_full_trajs: bool = False,
) -> dict[str, Any]:
    """Execute closed-loop policy inference inside the independent 16-segment hollow-rim court.

    Every 20 ms during steps ``0 .. horizon_steps - 1``, reads live world-frame
    basketball, wrist, and joint states from the non-differentiable DexUni court,
    transforms them into each robot's canonical pelvis frame via
    :func:`world_to_pelvis_vectors`, queries ``policy(obs, deterministic=True)``,
    and applies the resulting joint targets (with optional unmodeled step-2 arm
    disturbance). After release, holds the final pose while the basketball flies
    under gravity through the 16-segment hollow rim with live contact sensors.
    """
    hoop = HoopGeometryCfg()
    scene_cfg = DiffShotSceneCfg(hoop=hoop)
    g1_path, profile = resolve_unitree_g1_source()
    desc = profile["robot"]
    joint_names = tuple(desc["joint_names"])
    q0_all = build_stable_shot_pocket_qpos(joint_names, profile)
    drives = _shooting_drive_maps_stable(joint_names, desc)

    num_envs = len(spots)
    horizon_steps = rl_cfg.horizon_steps
    sim_cfg = SimulationManagerCfg(
        headless=True,
        device=device,
        num_envs=num_envs,
        arena_space=16.0,
        enable_ground_plane=False,
        render_cfg=RenderCfg(renderer="no-render"),
        physics_cfg=NewtonPhysicsCfg(
            device=device,
            physics_dt=PHYSICS_DT_S,
            num_substeps=4,
            use_cuda_graph=False,
            sync_to_renderer=False,
            collision_cfg=None,
            solver_cfg={
                "solver_type": "dexuni",
                "joint_mode": "dynamic",
                "request_body_acceleration": False,
                "mujoco_options": _shared_mujoco_options(),
            },
        ),
    )

    with SimulationManager(sim_cfg) as sim:
        sim.add_rigid_object(
            RigidObjectCfg(
                uid="court_floor",
                body_type="static",
                init_pos=(0.0, 0.0, 0.0),
                shape=PlaneCfg(size=[14.0, 14.0]),
            )
        )
        sim.add_rigid_object(build_backboard_cfg(scene_cfg))
        sim.add_rigid_object(build_hoop_rim_cfg(scene_cfg))
        robot = sim.add_robot(
            RobotCfg(
                uid="robot",
                fpath=g1_path,
                build_pk_chain=False,
                init_pos=(-2.2, 0.0, PELVIS_HEIGHT_M),
                control_parts={"locomotion": list(joint_names)},
                asset_physics_mode="overlay",
                root_props=ArticulationRootPropertiesCfg(
                    fixed_base=True, self_collision_enabled=False
                ),
                joint_drive_props=JointDrivePropertiesCfg(
                    drive_type="force",
                    target_mode="position",
                    friction=0.0,
                    limit_stiffness=0.0,
                    limit_damping=0.0,
                    **drives,
                ),
                attrs=_robot_contact_attrs(),
            )
        )
        ball = sim.add_rigid_object(
            RigidObjectCfg(
                uid="basketball",
                body_type="dynamic",
                init_pos=(-1.9, 0.0, 1.25),
                shape=SphereCfg(radius=hoop.ball_radius),
                attrs=_ball_contact_attrs(hoop),
            )
        )
        rim_sensor = sim.add_sensor(
            ContactSensorCfg(
                uid="ball_rim_contact",
                rigid_uid_list=["basketball", "hoop_rim"],
                filter_need_both_actor=True,
                max_contacts_per_env=32,
            )
        )
        bb_sensor = sim.add_sensor(
            ContactSensorCfg(
                uid="ball_backboard_contact",
                rigid_uid_list=["basketball", "backboard"],
                filter_need_both_actor=True,
                max_contacts_per_env=32,
            )
        )
        sim.prepare()

        dev = torch.device(sim.device)
        tracker = ShotScoreTracker(num_envs=num_envs, device=dev, hoop=hoop)
        robot_joint_names = tuple(robot.joint_names)
        # Map canonical joint_names <-> robot articulation order.
        j_canon_to_robot = torch.tensor(
            [joint_names.index(n) for n in robot_joint_names],
            dtype=torch.long,
            device=dev,
        )
        j_robot_to_canon = torch.tensor(
            [robot_joint_names.index(n) for n in joint_names],
            dtype=torch.long,
            device=dev,
        )

        # Joint limits in canonical joint_names order: shape (num_envs, dof, 2).
        qpos_lim_r = robot.get_qpos_limits()
        j_low_c = qpos_lim_r[0, j_robot_to_canon, 0].to(device=dev, dtype=torch.float32)
        j_high_c = qpos_lim_r[0, j_robot_to_canon, 1].to(
            device=dev, dtype=torch.float32
        )
        up_low, up_high = rl_upper_bounds(
            j_low_c, j_high_c, dev, max_yaw_deg=rl_cfg.max_yaw_deg
        )

        q0_c = torch.tensor(q0_all, dtype=torch.float32, device=dev)
        q0_upper = q0_c[UPPER_START_IDX:].clone()
        q_legs_seq = build_leg_extension_seq(q0_c[:UPPER_START_IDX], horizon_steps)
        residual_scale = torch.tensor(
            _DEFAULT_RESIDUAL_SCALES, dtype=torch.float32, device=dev
        ).view(1, UPPER_DOF_COUNT)
        arm_disturb_vec = _build_arm_disturb_vector(joint_names, dev)  # (1, 29)

        # Place robots at rotated world half-court poses (with optional yaw_err).
        hoop_center = torch.tensor(
            hoop.rim_center, dtype=torch.float32, device=dev
        ).view(1, 3)
        hoop_xy = np.array(hoop.rim_center[:2], dtype=np.float64)
        rim_z = float(hoop.rim_center[2])

        root_poses = np.zeros((num_envs, 7), dtype=np.float32)
        ball_poses = np.zeros((num_envs, 7), dtype=np.float32)
        yaws_np = np.zeros(num_envs, dtype=np.float64)
        robot_origins = np.zeros((num_envs, 3), dtype=np.float64)

        for i, (spot, yaw_err_d) in enumerate(zip(spots, yaw_errors_deg)):
            az = math.radians(spot.azimuth_deg)
            rx = float(hoop.rim_center[0] - spot.distance_m * math.cos(az))
            ry = float(hoop.rim_center[1] + spot.distance_m * math.sin(az))
            yaw_ideal = math.atan2(hoop.rim_center[1] - ry, hoop.rim_center[0] - rx)
            yaw = yaw_ideal + math.radians(yaw_err_d)
            yaws_np[i] = yaw
            robot_origins[i] = [rx, ry, PELVIS_HEIGHT_M]
            root_poses[i] = [
                rx,
                ry,
                PELVIS_HEIGHT_M,
                0.0,
                0.0,
                math.sin(0.5 * yaw),
                math.cos(0.5 * yaw),
            ]
            cy, sy = math.cos(yaw), math.sin(yaw)
            bx = rx + cy * float(ball_init_pelvis[0]) - sy * float(ball_init_pelvis[1])
            by = ry + sy * float(ball_init_pelvis[0]) + cy * float(ball_init_pelvis[1])
            bz = PELVIS_HEIGHT_M + float(ball_init_pelvis[2])
            ball_poses[i] = [bx, by, bz, 0.0, 0.0, 0.0, 1.0]

        yaws_t = torch.tensor(yaws_np, dtype=torch.float32, device=dev)
        origins_t = torch.tensor(robot_origins, dtype=torch.float32, device=dev)
        hoop_target_pelvis = world_to_pelvis_vectors(
            hoop_center.expand(num_envs, 3), yaws_t, origin_world=origins_t
        )
        dist_t = torch.sqrt((hoop_target_pelvis[:, :2] ** 2).sum(dim=-1) + 1e-8)
        # Observable heading error in pelvis frame: hoop sits at azimuth (-yaw_err).
        yaw_err_obs_t = -torch.atan2(hoop_target_pelvis[:, 1], hoop_target_pelvis[:, 0])
        min_entry_t = default_entry_angle_deg(dist_t)

        # Precompute exact distance- & azimuth-conditioned overhead prior (N, H, 17).
        spline_param = BSplineTrajectoryParam(
            BSplineTrajectorySpec(
                num_steps=horizon_steps,
                num_knots=NUM_KNOTS,
                end_repeat=2,
                pin_start_indices=(0, 1, 2),
            ),
            device=dev,
        )
        knots = build_overhead_prior_knots_batched(
            q0_upper,
            dist_t,
            NUM_KNOTS,
            up_low,
            up_high,
            yaw_err_rad=yaw_err_obs_t,
        )
        q_ref_seq, _ = spline_param.evaluate(
            knots,
            start_values=q0_upper.view(1, 1, UPPER_DOF_COUNT).repeat(num_envs, 1, 1),
            low=up_low.view(1, 1, UPPER_DOF_COUNT),
            high=up_high.view(1, 1, UPPER_DOF_COUNT),
        )

        # Reset robot + ball into initial shot-pocket state.
        env_ids = list(range(num_envs))
        root_t = torch.as_tensor(root_poses, dtype=torch.float32, device=dev)
        ball_t = torch.as_tensor(ball_poses, dtype=torch.float32, device=dev)
        q0_robot = q0_c[j_canon_to_robot].unsqueeze(0).repeat(num_envs, 1)
        zero_v = torch.zeros((num_envs, 3), dtype=torch.float32, device=dev)

        robot.set_state(
            env_ids=env_ids,
            root_pose=root_t,
            qpos=q0_robot,
            target_qpos=q0_robot,
            clear_dynamics=True,
        )
        ball.set_local_pose(ball_t)
        ball.set_velocity(zero_v, zero_v)
        tracker.reset()

        prev_action = torch.zeros(
            (num_envs, UPPER_DOF_COUNT), dtype=torch.float32, device=dev
        )
        last_q_full = q0_c.unsqueeze(0).repeat(num_envs, 1)
        executed_controls = np.zeros(
            (num_envs, horizon_steps, len(joint_names)), dtype=np.float32
        )

        rel_pos_w = np.zeros((num_envs, 3), dtype=np.float64)
        rel_vel_w = np.zeros((num_envs, 3), dtype=np.float64)
        ball_traj = np.zeros((total_steps + 1, num_envs, 3), dtype=np.float64)
        ball_traj[0] = ball_poses[:, :3].astype(np.float64)
        robot_q_rec = (
            np.zeros(
                (total_steps + 1, num_envs, len(robot_joint_names)), dtype=np.float32
            )
            if record_full_trajs
            else None
        )
        if robot_q_rec is not None:
            robot_q_rec[0] = q0_robot.cpu().numpy()

        waist_roll_min = torch.full((num_envs,), float("inf"), device=dev)
        waist_roll_max = torch.full((num_envs,), float("-inf"), device=dev)
        policy_step_ms: list[float] = []
        open_loop_t = (
            torch.as_tensor(open_loop_controls, dtype=torch.float32, device=dev)
            if open_loop_controls is not None
            else None
        )

        # Warm up 1 dummy policy forward pass so latency excludes CUDA lazy init.
        dummy_td = TensorDict(
            {"obs": torch.zeros((num_envs, OBS_DIM), dtype=torch.float32, device=dev)},
            batch_size=[num_envs],
            device=dev,
        )
        _ = policy(dummy_td, deterministic=True)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

        for step in range(total_steps):
            if step < horizon_steps:
                if open_loop_t is not None:
                    q_full = open_loop_t[:, step, :].clone()
                else:
                    bp_w = ball.get_local_pose()[:, :3].detach()
                    bv_w = ball.body_data.lin_vel.detach()
                    bw_w = ball.body_data.ang_vel.detach()
                    rh_w = robot.get_link_pose("right_wrist_yaw_link")[:, :3].detach()
                    q_c = robot.get_qpos().detach()[:, j_robot_to_canon]
                    dq_c = robot.get_qvel().detach()[:, j_robot_to_canon]

                    bp_pelvis = world_to_pelvis_vectors(
                        bp_w, yaws_t, origin_world=origins_t
                    )
                    rh_pelvis = world_to_pelvis_vectors(
                        rh_w, yaws_t, origin_world=origins_t
                    )
                    bv_pelvis = world_to_pelvis_vectors(bv_w, yaws_t)
                    bw_pelvis = world_to_pelvis_vectors(bw_w, yaws_t)

                    step_t = torch.full((num_envs,), step, dtype=torch.long, device=dev)
                    obs = build_canonical_obs(
                        hoop_target_pelvis=hoop_target_pelvis,
                        min_entry_deg=min_entry_t,
                        ball_pos_pelvis=bp_pelvis,
                        right_wrist_pelvis=rh_pelvis,
                        ball_lin_vel_pelvis=bv_pelvis,
                        ball_ang_vel_pelvis=bw_pelvis,
                        q_upper=q_c[:, UPPER_START_IDX:],
                        dq_upper=dq_c[:, UPPER_START_IDX:],
                        q0_upper=q0_upper,
                        prev_action=prev_action,
                        step_idx=step_t,
                        horizon_steps=horizon_steps,
                    )

                    if dev.type == "cuda":
                        torch.cuda.synchronize(dev)
                    t_inf0 = time.perf_counter()
                    obs_in = (
                        obs_normalizer.normalize(obs)
                        if obs_normalizer is not None
                        else obs
                    )
                    td = TensorDict({"obs": obs_in}, batch_size=[num_envs], device=dev)
                    action = policy(td, deterministic=True)["action"].clamp(-1.0, 1.0)
                    if dev.type == "cuda":
                        torch.cuda.synchronize(dev)
                    policy_step_ms.append((time.perf_counter() - t_inf0) * 1000.0)

                    alpha = step_action_alpha(step_t, dtype=action.dtype)
                    base_q = (
                        q_ref_seq[:, step, :]
                        if rl_cfg.use_residual_prior
                        else q0_upper.unsqueeze(0)
                    )
                    q_upper = torch.clamp(
                        base_q + alpha * residual_scale * action,
                        up_low,
                        up_high,
                    )
                    q_legs = q_legs_seq[step].unsqueeze(0).expand(num_envs, -1)
                    q_full = torch.cat((q_legs, q_upper), dim=-1)
                    prev_action = action

                if step in disturb_steps:
                    q_up_d = torch.clamp(
                        q_full[:, UPPER_START_IDX:]
                        + arm_disturb_vec[:, UPPER_START_IDX:],
                        up_low,
                        up_high,
                    )
                    q_full = torch.cat((q_full[:, :UPPER_START_IDX], q_up_d), dim=-1)

                executed_controls[:, step, :] = q_full.detach().cpu().numpy()
                last_q_full = q_full
                waist_roll = q_full[:, UPPER_START_IDX + 1]
                waist_roll_min = torch.minimum(waist_roll_min, waist_roll)
                waist_roll_max = torch.maximum(waist_roll_max, waist_roll)
            else:
                q_full = last_q_full

            robot.set_qpos(q_full[:, j_canon_to_robot], target=True)
            sim.update(step=1, render_final_step=False)

            bp = ball.get_local_pose()[:, :3].detach()
            bv = ball.body_data.lin_vel.detach()
            rim_sensor.update()
            bb_sensor.update()
            r_hit = rim_sensor.get_data()["is_valid"].to(device=dev).any(dim=-1)
            b_hit = bb_sensor.get_data()["is_valid"].to(device=dev).any(dim=-1)
            tracker.update(bp, bv, rim_contact=r_hit, backboard_contact=b_hit)

            ball_traj[step + 1] = bp.cpu().numpy().astype(np.float64)
            if robot_q_rec is not None:
                robot_q_rec[step + 1] = robot.get_qpos().detach().cpu().numpy()
            if step == horizon_steps - 1:
                rel_pos_w = bp.cpu().numpy().astype(np.float64)
                rel_vel_w = bv.cpu().numpy().astype(np.float64)

        parity_vel: float | None = None
        parity_pos: float | None = None
        if (
            canonical_opt_pos is not None
            and canonical_opt_vel is not None
            and len(canonical_opt_pos) == num_envs
        ):
            parity = verify_trajectory_parity(
                canonical_opt_pos,
                canonical_opt_vel,
                rel_pos_w,
                rel_vel_w,
                yaw_rad=yaws_np.tolist(),
                replay_origin=robot_origins,
                pos_tol_m=0.015,
                vel_tol_m_s=0.03,
            )
            parity_vel = round(parity.max_vel_err_m_s, 5)
            parity_pos = round(parity.max_pos_err_m, 5)

        scored = tracker.scored.detach().cpu().numpy().tolist()
        shot_types = tracker.shot_type.detach().cpu().numpy().tolist()
        roll_spans_deg = (
            torch.rad2deg(waist_roll_max - waist_roll_min).detach().cpu().numpy()
        )

        spot_rows: list[dict[str, Any]] = []
        for i, (spot, yaw_err_d) in enumerate(zip(spots, yaw_errors_deg)):
            p_seq = ball_traj[:, i, :]
            dr_cm: float | None = None
            entry_deg_val: float | None = None
            cross_step = total_steps
            for t in range(horizon_steps - 2, total_steps):
                z0, z1 = p_seq[t, 2], p_seq[t + 1, 2]
                if z0 >= rim_z >= z1 and z0 > z1:
                    alpha = (z0 - rim_z) / (z0 - z1)
                    pc = (1.0 - alpha) * p_seq[t] + alpha * p_seq[t + 1]
                    dr_cm = round(float(np.linalg.norm(pc[:2] - hoop_xy)) * 100.0, 2)
                    dv = (p_seq[t + 1] - p_seq[t]) / PHYSICS_DT_S
                    vh = float(np.linalg.norm(dv[:2]))
                    entry_deg_val = round(
                        math.degrees(math.atan2(-dv[2], max(vh, 1e-6))), 1
                    )
                    cross_step = t
                    break
            spot_rows.append(
                {
                    "env": i,
                    "label": spot.label,
                    "distance_m": round(float(spot.distance_m), 3),
                    "azimuth_deg": round(float(spot.azimuth_deg), 1),
                    "yaw_err_deg": round(float(yaw_err_d), 1),
                    "robot_xy": [
                        round(float(robot_origins[i, 0]), 3),
                        round(float(robot_origins[i, 1]), 3),
                    ],
                    "scored": bool(scored[i]),
                    "shot_type": _SHOT_LABELS.get(int(shot_types[i]), "UNKNOWN"),
                    "rim_crossing_dr_cm": dr_cm,
                    "entry_angle_deg": entry_deg_val,
                    "apex_z_m": round(float(p_seq[: cross_step + 1, 2].max()), 2),
                    "waist_roll_span_deg": round(float(roll_spans_deg[i]), 2),
                    "min_rim_clearance_mm": round(
                        compute_min_rim_clearance_m(p_seq, hoop) * 1000.0, 2
                    ),
                }
            )

        drs = [
            r["rim_crossing_dr_cm"]
            for r in spot_rows
            if r["rim_crossing_dr_cm"] is not None
        ]
        result: dict[str, Any] = {
            "num_spots": num_envs,
            "scored_count": sum(1 for r in spot_rows if r["scored"]),
            "swish_count": sum(1 for r in spot_rows if r["shot_type"] == "SWISH"),
            "mean_dr_cm": round(float(np.mean(drs)), 2) if drs else None,
            "max_dr_cm": round(float(np.max(drs)), 2) if drs else None,
            "mean_waist_roll_deg": round(
                float(np.mean([r["waist_roll_span_deg"] for r in spot_rows])), 2
            ),
            "mean_inference_ms_per_step": (
                round(float(np.mean(policy_step_ms)), 3) if policy_step_ms else 0.0
            ),
            "parity_max_vel_err_m_s": parity_vel,
            "parity_max_pos_err_m": parity_pos,
            "spots": spot_rows,
            "executed_controls": executed_controls,
        }
        if record_full_trajs:
            result["ball_traj"] = ball_traj
            result["robot_q_rec"] = robot_q_rec
            result["robot_root_poses"] = root_poses
            result["robot_joint_names"] = list(robot_joint_names)
        return result


def _sample_unseen_continuous_spots(
    num_spots: int, *, max_yaw_deg: float, seed: int = 2026
) -> tuple[tuple[DiffShotSpot, ...], tuple[float, ...]]:
    """Sample deterministic unseen continuous half-court spots + heading yaw errors."""
    rng = np.random.default_rng(seed)
    spots: list[DiffShotSpot] = []
    yaws: list[float] = []
    for i in range(num_spots):
        d = float(rng.uniform(2.00, 3.20))
        az = float(rng.uniform(-62.0, 62.0))
        yaw_err = float(rng.uniform(-max_yaw_deg, max_yaw_deg))
        entry_d = float(np.clip(50.5 - 2.5 * ((d - 2.00) / 1.20), 47.5, 51.0))
        spots.append(
            DiffShotSpot(
                f"Unseen-{i:02d} ({d:.2f}m, {az:+.0f}deg, yaw{yaw_err:+.0f})",
                d,
                az,
                0.0,
                entry_d,
            )
        )
        yaws.append(yaw_err)
    return tuple(spots), tuple(yaws)


def _maybe_save_rl_summary_plot(
    output_dir: Path,
    train_history: list[dict[str, float]],
    eval_16: dict[str, Any],
    eval_unseen: dict[str, Any],
    eval_disturb: dict[str, Any],
) -> Path | None:
    """Save 3-panel training curve + half-court generalization map + disturbance chart."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2), dpi=160)

    # Panel 1: APG training convergence
    ax0 = axes[0]
    ev_pts = [
        (r["update"], r["eval_mean_rim_err_cm"], r["eval_max_rim_err_cm"])
        for r in train_history
        if "eval_mean_rim_err_cm" in r
    ]
    if ev_pts:
        xs = [p[0] for p in ev_pts]
        ys_mean = [p[1] for p in ev_pts]
        ys_max = [p[2] for p in ev_pts]
        ax0.semilogy(
            xs, ys_mean, "-o", markersize=3.5, lw=2.0, label="Mean 16-spot (yaw=0°)"
        )
        ax0.semilogy(xs, ys_max, "--", lw=1.3, alpha=0.75, label="Max 16-spot (yaw=0°)")
        yaw_pts = [
            (r["update"], r["eval_yaw_mean_rim_err_cm"])
            for r in train_history
            if "eval_yaw_mean_rim_err_cm" in r
        ]
        if yaw_pts:
            ax0.semilogy(
                [p[0] for p in yaw_pts],
                [p[1] for p in yaw_pts],
                "-s",
                markersize=3.0,
                lw=1.7,
                color="#f97316",
                label="Mean 16-spot (yaw=±10°)",
            )
    ax0.axhline(
        10.7, color="#16a34a", linestyle=":", lw=1.6, label="10.7 cm swish radius"
    )
    ax0.set_title("Differentiable RL Convergence (APG)")
    ax0.set_xlabel("Update")
    ax0.set_ylabel("Predicted rim error [cm]")
    ax0.grid(True, which="both", alpha=0.25)
    ax0.legend(fontsize=8.5, loc="upper right")

    # Panel 2: Half-court generalization map (16 standard + 32 unseen continuous)
    ax1 = axes[1]
    hoop = HoopGeometryCfg()
    hx, hy = hoop.rim_center[0], hoop.rim_center[1]
    ax1.scatter(
        [hx], [hy], c="#ef4444", s=160, marker="o", zorder=6, label="Hoop (z=3.05m)"
    )
    color_map = {
        "SWISH": "#10b981",
        "RIM-IN": "#f59e0b",
        "BANK SHOT": "#3b82f6",
        "MISS": "#ef4444",
    }
    for row in eval_16["spots"]:
        x, y = row["robot_xy"]
        c = color_map.get(row["shot_type"], "#6b7280")
        ax1.scatter([x], [y], c=c, s=75, edgecolors="#111827", linewidths=0.8, zorder=5)
    for row in eval_unseen["spots"]:
        x, y = row["robot_xy"]
        c = color_map.get(row["shot_type"], "#6b7280")
        ax1.scatter([x], [y], c=c, s=42, marker="^", alpha=0.88, zorder=4)
    # Legend proxies
    ax1.scatter(
        [],
        [],
        c="#10b981",
        s=65,
        edgecolors="#111827",
        label=f"16 Std ({eval_16['scored_count']}/16 made, {eval_16['swish_count']} swish)",
    )
    ax1.scatter(
        [],
        [],
        c="#10b981",
        s=45,
        marker="^",
        label=f"32 Unseen ({eval_unseen['scored_count']}/{eval_unseen['num_spots']} made, {eval_unseen['swish_count']} swish)",
    )
    ax1.scatter([], [], c="#ef4444", s=45, marker="x", label="Miss")
    ax1.set_aspect("equal", adjustable="box")
    ax1.set_title("Half-Court Physical Verification (16-Seg Rim)")
    ax1.set_xlabel("Court X [m]")
    ax1.set_ylabel("Court Y [m]")
    ax1.grid(True, alpha=0.25)
    ax1.legend(fontsize=7.8, loc="lower left")

    # Panel 3: Mid-lift disturbance recovery comparison
    ax2 = axes[2]
    tags = [
        "Open-Loop\n(Nominal)",
        "Open-Loop\n(Disturbed)",
        "DiffRL Policy\n(Disturbed)",
    ]
    vals = [
        eval_disturb["open_loop_nominal"]["mean_dr_cm"] or 0.0,
        eval_disturb["open_loop_disturbed"]["mean_dr_cm"] or 0.0,
        eval_disturb["diffrl_disturbed"]["mean_dr_cm"] or 0.0,
    ]
    swishes = [
        f"{eval_disturb['open_loop_nominal']['swish_count']}/{eval_disturb['open_loop_nominal']['num_spots']} SWISH",
        f"{eval_disturb['open_loop_disturbed']['swish_count']}/{eval_disturb['open_loop_disturbed']['num_spots']} SWISH",
        f"{eval_disturb['diffrl_disturbed']['swish_count']}/{eval_disturb['diffrl_disturbed']['num_spots']} SWISH\n({eval_disturb['diffrl_disturbed']['mean_inference_ms_per_step']:.2f} ms/step)",
    ]
    bars = ax2.bar(tags, vals, color=["#64748b", "#ef4444", "#10b981"], width=0.55)
    ax2.axhline(
        10.7, color="#16a34a", linestyle=":", lw=1.5, label="10.7 cm swish radius"
    )
    for bar, val, txt in zip(bars, vals, swishes):
        ax2.text(
            bar.get_x() + bar.get_width() * 0.5,
            val + max(vals) * 0.03 + 0.4,
            f"{val:.1f} cm\n{txt}",
            ha="center",
            va="bottom",
            fontsize=8.2,
        )
    ax2.set_ylim(0, max(max(vals) * 1.32, 18.0))
    ax2.set_ylabel("Mean rim-crossing error [cm]")
    ax2.set_title("Early-Lift Arm Disturbance Recovery")
    ax2.grid(True, axis="y", alpha=0.25)

    fig.tight_layout()
    out_path = output_dir / "rl_policy_summary.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def evaluate_diffshot_rl_policy(
    bundle_path: Path | str,
    *,
    device: str = "cuda:0",
    num_unseen_spots: int = 32,
    num_disturb_spots: int = 4,
    canonical_16_opt_pos: np.ndarray | None = None,
    canonical_16_opt_vel: np.ndarray | None = None,
    output_dir: Path | None = None,
    export_director_data: bool = False,
) -> dict[str, Any]:
    """Run all 3 independent 16-segment hollow-rim DexUni court benchmarks.

    Args:
        bundle_path: Path to a saved ``best_policy.pt`` bundle.
        device: CUDA device string.
        num_unseen_spots: Number of unseen continuous random spots for Benchmark 2.
        num_disturb_spots: Number of spots (``1..4``) from ``DEFAULT_MPC_G1_SPOTS``
            for Benchmark 3 disturbance recovery.
        canonical_16_opt_pos: Optional canonical release positions for parity check.
        canonical_16_opt_vel: Optional canonical release velocities for parity check.
        output_dir: Optional directory for ``rl_summary.json`` and plots.
        export_director_data: If True and ``output_dir`` is set, also saves
            ``rl_16spots_recordings.npz`` for offline RT rendering.

    Returns:
        Structured summary dictionary covering all three benchmarks.
    """
    policy, obs_normalizer, rl_cfg, payload = load_diffshot_rl_bundle(
        bundle_path, device=device
    )
    ball_init_pelvis = np.asarray(payload["ball_init_pelvis"], dtype=np.float32)

    print(
        "\n=== [Eval 1/3] Standard 16 Half-Court Spots (16-Segment Hollow Rim) ===",
        flush=True,
    )
    eval_16 = _run_court_closed_loop_eval(
        policy=policy,
        obs_normalizer=obs_normalizer,
        rl_cfg=rl_cfg,
        ball_init_pelvis=ball_init_pelvis,
        spots=OVERHEAD_16_SPOTS,
        yaw_errors_deg=(0.0,) * len(OVERHEAD_16_SPOTS),
        device=device,
        canonical_opt_pos=canonical_16_opt_pos,
        canonical_opt_vel=canonical_16_opt_vel,
        record_full_trajs=export_director_data,
    )
    for row in eval_16["spots"]:
        dr_s = (
            f"{row['rim_crossing_dr_cm']:5.2f}cm"
            if row["rim_crossing_dr_cm"] is not None
            else "   N/A"
        )
        ent_s = (
            f"{row['entry_angle_deg']:4.1f}deg"
            if row["entry_angle_deg"] is not None
            else "  N/A"
        )
        print(
            f"  [{row['env']:2d}] {row['label']:30s} | {row['shot_type']:9s} | "
            f"dr={dr_s} | entry={ent_s} | clr={row['min_rim_clearance_mm']:5.1f}mm | "
            f"roll={row['waist_roll_span_deg']:.2f}deg",
            flush=True,
        )
    print(
        f"  -> 16-Spot Total: scored={eval_16['scored_count']}/16 "
        f"(SWISH={eval_16['swish_count']}/16) | mean_dr={eval_16['mean_dr_cm']} cm | "
        f"mean_roll={eval_16['mean_waist_roll_deg']} deg | "
        f"parity_v={eval_16['parity_max_vel_err_m_s']} m/s | "
        f"infer={eval_16['mean_inference_ms_per_step']:.3f} ms/step",
        flush=True,
    )

    print(
        f"\n=== [Eval 2/3] Unseen Continuous {num_unseen_spots}-Spot Generalization "
        f"(r in [2.0, 3.2]m, yaw in [-{rl_cfg.max_yaw_deg:.0f}, +{rl_cfg.max_yaw_deg:.0f}] deg) ===",
        flush=True,
    )
    unseen_spots, unseen_yaws = _sample_unseen_continuous_spots(
        num_unseen_spots, max_yaw_deg=rl_cfg.max_yaw_deg
    )
    eval_unseen = _run_court_closed_loop_eval(
        policy=policy,
        obs_normalizer=obs_normalizer,
        rl_cfg=rl_cfg,
        ball_init_pelvis=ball_init_pelvis,
        spots=unseen_spots,
        yaw_errors_deg=unseen_yaws,
        device=device,
    )
    print(
        f"  -> Unseen {num_unseen_spots}-Spot: scored={eval_unseen['scored_count']}/{num_unseen_spots} "
        f"({100.0 * eval_unseen['scored_count'] / num_unseen_spots:.1f}%, "
        f"SWISH={eval_unseen['swish_count']}/{num_unseen_spots}) | "
        f"mean_dr={eval_unseen['mean_dr_cm']} cm | max_dr={eval_unseen['max_dr_cm']} cm | "
        f"mean_roll={eval_unseen['mean_waist_roll_deg']} deg | "
        f"infer={eval_unseen['mean_inference_ms_per_step']:.3f} ms/step",
        flush=True,
    )

    d_n = max(1, min(len(DEFAULT_MPC_G1_SPOTS), int(num_disturb_spots)))
    disturb_spots = DEFAULT_MPC_G1_SPOTS[:d_n]
    disturb_steps = DEFAULT_RL_DISTURB_STEPS
    print(
        f"\n=== [Eval 3/3] Early-Lift Arm Disturbance Recovery "
        f"({d_n} spots, step={disturb_steps}) ===",
        flush=True,
    )
    ol_nom = _run_court_closed_loop_eval(
        policy=policy,
        obs_normalizer=obs_normalizer,
        rl_cfg=rl_cfg,
        ball_init_pelvis=ball_init_pelvis,
        spots=disturb_spots,
        yaw_errors_deg=(0.0,) * d_n,
        device=device,
    )
    ol_dis = _run_court_closed_loop_eval(
        policy=policy,
        obs_normalizer=obs_normalizer,
        rl_cfg=rl_cfg,
        ball_init_pelvis=ball_init_pelvis,
        spots=disturb_spots,
        yaw_errors_deg=(0.0,) * d_n,
        device=device,
        disturb_steps=disturb_steps,
        open_loop_controls=ol_nom["executed_controls"],
    )
    rl_dis = _run_court_closed_loop_eval(
        policy=policy,
        obs_normalizer=obs_normalizer,
        rl_cfg=rl_cfg,
        ball_init_pelvis=ball_init_pelvis,
        spots=disturb_spots,
        yaw_errors_deg=(0.0,) * d_n,
        device=device,
        disturb_steps=disturb_steps,
    )
    print(
        f"  Open-Loop (Nominal)   | scored={ol_nom['scored_count']}/{d_n} (SWISH={ol_nom['swish_count']}/{d_n}) | mean_dr={ol_nom['mean_dr_cm']} cm",
        flush=True,
    )
    print(
        f"  Open-Loop (Disturbed) | scored={ol_dis['scored_count']}/{d_n} (SWISH={ol_dis['swish_count']}/{d_n}) | mean_dr={ol_dis['mean_dr_cm']} cm",
        flush=True,
    )
    print(
        f"  DiffRL    (Disturbed) | scored={rl_dis['scored_count']}/{d_n} (SWISH={rl_dis['swish_count']}/{d_n}) | mean_dr={rl_dis['mean_dr_cm']} cm | infer={rl_dis['mean_inference_ms_per_step']:.3f} ms/step",
        flush=True,
    )

    def _strip_arrays(d: dict[str, Any]) -> dict[str, Any]:
        return {
            k: v
            for k, v in d.items()
            if k
            not in (
                "executed_controls",
                "ball_traj",
                "robot_q_rec",
                "robot_root_poses",
                "robot_joint_names",
            )
        }

    disturb_summary = {
        "open_loop_nominal": _strip_arrays(ol_nom),
        "open_loop_disturbed": _strip_arrays(ol_dis),
        "diffrl_disturbed": _strip_arrays(rl_dis),
    }
    summary = {
        "bundle_path": str(bundle_path),
        "algo": payload.get("algo"),
        "rl_cfg": payload.get("rl_cfg"),
        "eval_standard_16spots": _strip_arrays(eval_16),
        "eval_unseen_continuous": _strip_arrays(eval_unseen),
        "eval_disturbance_recovery": disturb_summary,
    }

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "rl_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        plot_path = _maybe_save_rl_summary_plot(
            output_dir,
            list(payload.get("train_history", [])),
            summary["eval_standard_16spots"],
            summary["eval_unseen_continuous"],
            disturb_summary,
        )
        if export_director_data and "ball_traj" in eval_16:
            np.savez_compressed(
                output_dir / "rl_16spots_recordings.npz",
                ball_traj=eval_16["ball_traj"].astype(np.float32),
                robot_q=eval_16["robot_q_rec"].astype(np.float32),
                robot_root_poses=eval_16["robot_root_poses"].astype(np.float32),
                robot_joint_names=np.array(eval_16["robot_joint_names"]),
            )
        print(
            f"[DONE] Saved rl_summary.json"
            f"{f' & {plot_path.name}' if plot_path else ''} -> {output_dir}",
            flush=True,
        )
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Train & verify a closed-loop Differentiable RL Unitree G1 shooting policy."
    )
    parser.add_argument("--algo", choices=("apg", "shac"), default="apg")
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--updates", type=int, default=300)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--max-yaw-deg", type=float, default=10.0)
    parser.add_argument("--disturb-prob", type=float, default=0.40)
    parser.add_argument("--ball-jitter", type=float, default=0.004)
    parser.add_argument("--warmup-resets", type=int, default=35)
    parser.add_argument("--no-residual-prior", action="store_true")
    parser.add_argument("--eval-interval", type=int, default=20)
    parser.add_argument("--unseen-spots", type=int, default=32)
    parser.add_argument("--disturb-spots", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument(
        "--eval-only",
        type=Path,
        default=None,
        help="Skip training and evaluate an existing best_policy.pt bundle.",
    )
    parser.add_argument(
        "--export-director-data",
        action="store_true",
        help="Also export 16-spot closed-loop policy trajectories as NPZ.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/diffshot_rl"),
    )
    args = parser.parse_args(argv)

    opt_pos = None
    opt_vel = None
    if args.eval_only is not None:
        bundle_path = args.eval_only
    else:
        train_res = train_diffshot_rl_policy(
            num_envs=args.num_envs,
            num_updates=args.updates,
            algo=args.algo,
            lr=args.lr,
            max_yaw_deg=args.max_yaw_deg,
            disturb_prob=args.disturb_prob,
            ball_init_jitter_m=args.ball_jitter,
            curriculum_warmup_resets=args.warmup_resets,
            use_residual_prior=not args.no_residual_prior,
            eval_interval=args.eval_interval,
            seed=args.seed,
            device=args.device,
            output_dir=args.output,
        )
        bundle_path = Path(train_res["best_bundle_path"])
        opt_pos = train_res["canonical_16_opt_pos"]
        opt_vel = train_res["canonical_16_opt_vel"]

    evaluate_diffshot_rl_policy(
        bundle_path,
        device=args.device,
        num_unseen_spots=args.unseen_spots,
        num_disturb_spots=args.disturb_spots,
        canonical_16_opt_pos=opt_pos,
        canonical_16_opt_vel=opt_vel,
        output_dir=args.output,
        export_director_data=args.export_director_data,
    )


if __name__ == "__main__":
    main()
