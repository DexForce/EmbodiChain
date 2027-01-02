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
"""Run a single manipulation benchmark with fixed validation and held-out episodes."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tensordict import TensorDict

from embodichain.learning.rl.normalization import RunningObservationNormalizer

from .core import runner
from .supermimic.supermimic_algo import (
    SuperMimicActor,
    SuperMimicTrainCfg,
    train_supermimic,
)
from .tasks.panda_pin import PandaPin
from .tasks.table_lift import TableLift, _PRECISION_REWARDS

__all__ = ["main"]
VAL = 610034
TEST = 710035
STEPS = 4194304
N = 512
K = 8


def _loaded_hold(trace: np.ndarray, grasp: np.ndarray, window: int) -> np.ndarray:
    """Reconstruct a continuous lift from opposite forces without a center-distance gate."""
    if window < 1 or trace.shape[:2] != grasp.shape[:2] or len(trace) < window:
        raise ValueError("A full synchronized hold window is required")
    at_goal = trace[-window:, :, 1:3].all(axis=2)
    loaded = grasp[-window:, :, :2].all(axis=2)
    return (loaded & at_goal).all(axis=0)


def _gear_phase_hold(trace: np.ndarray, turn_axial: np.ndarray) -> np.ndarray:
    """Count an equivalent tooth position on the 40-tooth medium gear."""
    if trace.shape[:2] != turn_axial.shape[:2] or len(trace) < 8:
        raise ValueError("The gear check requires eight synchronized terminal steps")
    pitch = 2 * np.pi / 40
    yaw = turn_axial[-8:, :, 0]
    phase = yaw - pitch * np.rint(yaw / pitch)
    # The recorded seated flag already contains the absolute yaw gate.
    # Reconstruct its other conditions from the synchronized measurements.
    held_aligned = trace[-8:, :, :2].all(axis=2)
    axial_mm = turn_axial[-8:, :, 1]
    peak_um = trace[:, :, 7].max(axis=0)
    return (peak_um < 800) & (
        held_aligned & (axial_mm < 0.8) & (np.abs(phase) < 0.05)
    ).all(axis=0)


def _order_contacts(env: TableLift | PandaPin) -> None:
    """Opt in only on the dense, rigid models used here."""
    from mujoco_warp._src import constraint, types

    if not hasattr(constraint, "_order_dense_contacts"):
        raise RuntimeError(
            "The isolated contact overlay is missing. See the DiffMuJoCo README."
        )
    if env.adjoint._mw.is_sparse or env.adjoint._forward_graph is not None:
        raise RuntimeError(
            "Contact ordering requires dense constraints before graph capture."
        )
    opening = getattr(env, "opening_dynamics", None)
    if opening is not None:
        _order_contacts(opening)
    # Preserve native contact sorting enabled by DexSim.
    env.adjoint._mw.opt.deterministic |= int(
        types.DeterminismType.CONSTRAINT | types.DeterminismType.ATOMICS
    )


def _put(path: Path, data: dict) -> None:
    """Publish complete records atomically."""
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(data, allow_nan=False, indent=2))
    tmp.replace(path)


def _guarded_metrics(
    trace: np.ndarray, reference: np.ndarray, extra: dict[str, np.ndarray]
) -> dict[str, int]:
    """Keep the original endpoint distinct from safety and persistence tests."""
    if "pad_wall" in extra:
        clear = ~extra["pad_wall"].any(0)
        held = extra["pad_grip"][-8:].all(0)
        strict = trace[-1, :, 3].astype(bool)
        return dict(
            pad_wall_scenes=int((~clear).sum()),
            true_grip_hits=int(held.sum()),
            clear_hits=int((strict & held & clear).sum()),
            joint_hits=int((reference[-1] & strict & held & clear).sum()),
        )
    valid = extra["seat_valid"]
    loads = extra["load_limit_n"]
    if len(valid) != 600 or len(loads) != 600 or len(reference) != 600:
        raise ValueError("Expected the original 450 steps and a 150-step extension")
    overloaded = loads[..., 0] > loads[..., 1]
    endpoint = valid[442:450].all(0) & ~overloaded[:450].any(0)
    held = valid[442:].all(0) & ~overloaded.any(0)
    return dict(
        reference_450=int(reference[449].sum()),
        safe_450=int(endpoint.sum()),
        uninterrupted=int(held.sum()),
        joint_hits=int((held & reference[449]).sum()),
    )


@torch.no_grad()
def _evaluate(
    ev: TableLift | PandaPin,
    p: torch.nn.Module,
    norm: Any,
    seed: int,
    path: Path,
    *,
    world_model: bool = False,
    sample: bool = False,
    forecast: torch.nn.Module | None = None,
) -> dict:
    """Use unchanged blind table or randomized pin resets. Check all substeps for pin penetration."""
    obs, _ = ev.reset(seed=seed)
    init = ev._phys_state.cpu().numpy().copy()
    if len(np.unique(init, axis=0)) != ev.num_envs:
        raise RuntimeError("Duplicate evaluation initial states")
    if isinstance(ev, TableLift) and ev.curriculum_steps:
        raise ValueError("Evaluation must start at the table")
    was_training = p.training
    p.eval()
    try:
        traj = []
        diagnostics = []
        load_samples = []
        assembly_samples = []
        reference_samples = []
        contacts, seated, pin_forces = [], [], []
        paired_qpos, paired_actions = [], []
        rotation_deltas = []
        opposed_terminal = None
        states, commands = [], []
        for _ in range(ev.max_episode_steps):
            if world_model:
                a = p(obs)
            else:
                x = norm.normalize(obs) if norm is not None else obs
                td = TensorDict({"obs": x}, batch_size=[len(x)], device=ev.device)
                a = p.get_action(td, deterministic=not sample)["action"]
            if forecast is not None:
                states.append(ev.extract_wm_state(ev._phys_state))
                commands.append(a.clamp(-1, 1))
            obs, r, term, tr, i = ev.step(a.clamp(-1, 1))
            if getattr(ev, "persistence", False):
                seated.append(i["held"] > 0)
            if getattr(ev, "clearance", False):
                contacts.append(
                    torch.stack(
                        (
                            i["pad_wall"],
                            i["pad_grip"],
                            i["pad_wall_um"],
                            i["pad_wall_n"],
                            i["pin_wall_um"],
                        ),
                        dim=-1,
                    )
                )
            if "pin_wall_n" in i and getattr(ev, "study_control", None):
                pin_forces.append(i["pin_wall_n"].detach().clone())
            if "isaac_valid" in i:
                if path.stem == "test":
                    # Before automatic reset, both assembly and peg observations
                    # start with the generalized coordinates from this transition.
                    paired_qpos.append(i["terminal_observation"][:, : ev.nq].clone())
                    paired_actions.append(a.clamp(-1, 1))
                reference_samples.append(
                    i["isaac_valid"].detach().reshape(ev.num_envs).bool()
                )
            if "load_n" in i:
                load_samples.append(torch.stack((i["load_n"], i["limit_n"]), 1))
            if "raw_turn_delta" in i:
                rotation_deltas.append(i["raw_turn_delta"])
            if "turn_rad" in i:
                assembly_samples.append(torch.stack((i["turn_rad"], i["axial_mm"]), 1))
            if isinstance(ev, TableLift):
                opposed_terminal = i["opposed_success"]
                # Preserve historical trace channel 3 for paired comparison.
                i = dict(i, success=i["proximity_success"])
                diagnostics.append(
                    torch.stack(
                        [
                            i[m].float()
                            for m in (
                                "left_loaded",
                                "right_loaded",
                                "opposed",
                                "aperture",
                                "vertical",
                                "horizontal",
                                "goal_error",
                            )
                        ]
                        + [(a.abs() > 1).float().mean(1)],
                        1,
                    )
                )
            traj.append(
                torch.stack(
                    [
                        i[m].float()
                        for m in (
                            "near",
                            "lifted",
                            "reached",
                            "success",
                            "height",
                            "finite",
                        )
                    ]
                    + [
                        r,
                        i.get("peak_um", torch.zeros_like(r)),
                        i.get("error_mm", torch.zeros_like(r)),
                    ],
                    1,
                )
            )
    finally:
        p.train(was_training)
    a = torch.stack(traj).cpu().numpy()
    if not (np.isfinite(a).all() and a[:, :, 5].min() == 1 and tr.all()):
        raise RuntimeError("Incomplete or non-finite evaluation")
    window = 8 if ev.robot in ("pin", "cad") else ev.hz // 2
    hits = int(a[-1, :, 3].sum())
    pos = int(a[-window:, :, 1:3].all((0, 2)).sum())
    if not 0 <= hits <= pos <= ev.num_envs:
        raise RuntimeError("Strict successes must satisfy the position criterion")
    extra = {}
    res = dict(
        n=ev.num_envs,
        eval_return=float(a[:, :, 6].sum(0).mean()),
        eval_success=hits / ev.num_envs,
        hits=hits,
        position=pos,
        reached=int(a[:, :, 2].any(0).sum()),
        contact=int(a[:, :, 0].any(0).sum()),
        end_mm=float(a[-1, :, 4].mean() * 1000),
        sha=hashlib.sha256(init.tobytes()).hexdigest(),
    )
    if diagnostics:
        d = torch.stack(diagnostics).cpu().numpy()
        extra["grasp"] = d
        opposed = d[:, :, 2].astype(bool)
        carrying = opposed & a[:, :, 1].astype(bool)
        strict = (carrying[-window:] & a[-window:, :, 2].astype(bool)).all(0)
        loaded = _loaded_hold(a, d, window)
        if (strict & ~loaded).any():
            raise RuntimeError("A strict hold must have two loaded pads at the goal")
        assert not (strict & ~a[-1, :, 3].astype(bool)).any()
        if not np.array_equal(strict, opposed_terminal.cpu().numpy()):
            raise RuntimeError("Opposed-contact counter and terminal window disagree")
        closed = d[: ev.hz, :, 3] < 0.055
        ids = np.flatnonzero(closed.any(0))
        first = d[closed.argmax(0)[ids], ids]
        lifted = carrying.any(0)
        res.update(
            opposed_hits=int(strict.sum()),
            loaded_hold_hits=int(loaded.sum()),
            excluded_by_geometry=int((loaded & ~strict).sum()),
            opposed=int(opposed.any(0).sum()),
            carried=int(lifted.sum()),
            closed_first_second=len(ids),
            close_vertical_mm=(
                float(np.median(first[:, 4]) * 1000) if len(ids) else None
            ),
            close_horizontal_mm=(
                float(np.median(first[:, 5]) * 1000) if len(ids) else None
            ),
            first_carry_s=(
                float(np.median(carrying.argmax(0)[lifted] + 1) / ev.hz)
                if lifted.any()
                else None
            ),
            end_error_mm=float(d[-1, :, 6].mean() * 1000),
            raw_clip_fraction=float(d[:, :, 7].mean()),
        )
        if forecast is not None:
            # Score identical physical commands from disjoint, nonterminal
            # windows. Never compare a terminal prediction to a reset.
            s, u = torch.stack(states), torch.stack(commands)
            starts = torch.arange(0, len(states) - 16, 16, device=ev.device)
            pred = s[starts].flatten(0, 1)
            for h in range(1, 17):
                delta = forecast.predict_delta(pred, u[starts + h - 1].flatten(0, 1))
                pred = ev.wm_integrate(pred, delta)
                if h in (1, 6, 16):
                    err = pred - s[starts + h].flatten(0, 1)
                    res[f"xyz_{h}_mm"] = float(err[:, 9:12].norm(dim=1).mean() * 1000)
                    res[f"load_{h}_mae"] = float(err[:, 31:33].abs().mean())
    gear_pass = None
    if rotation_deltas:
        extra["raw_turn"] = torch.stack(rotation_deltas).cumsum(0).cpu().numpy()
        res["raw_turn_deg"] = float(np.rad2deg(extra["raw_turn"][-1]).mean())
    if reference_samples:
        if len(reference_samples) != len(traj):
            raise RuntimeError("Incomplete reference success trace")
        valid = torch.stack(reference_samples).cpu().numpy()
        extra["isaac_valid"] = valid
        if paired_qpos:
            extra["qpos"] = torch.stack(paired_qpos).cpu().numpy()
            extra["actions"] = torch.stack(paired_actions).cpu().numpy()
        res.update(
            reference_final=int(valid[-1].sum()), reference_ever=int(valid.any(0).sum())
        )
    if "carry_target" in i:
        # Read the terminal transition, never the automatic reset.
        target = i["carry_target"].cpu().numpy()
        passed = i["carry_success"].cpu().numpy()
        if not np.isfinite(target).all() or (passed & (a[-1, :, 3] == 0)).any():
            raise RuntimeError("Invalid carry verdict")
        extra.update(carry_target=target, carry_success=passed)
        res.update(
            carry_hits=int(passed.sum()),
            carry_sha=hashlib.sha256(target.tobytes()).hexdigest(),
        )
    if assembly_samples:
        metrics = torch.stack(assembly_samples).cpu().numpy()
        if not np.isfinite(metrics).all():
            raise RuntimeError("Non-finite CAD evaluation")
        index = ev.parts.index.cpu().numpy()
        extra.update(turn_axial=metrics, part=np.array(ev.parts.names)[index])
        if ev.parts.names == ["gear"]:
            gear_pass = _gear_phase_hold(a, metrics)
            res["gear_phase_hits"] = int(gear_pass.sum())
        res.update(
            peak_pen_p95_um=float(np.percentile(a[-1, :, 7], 95)),
            lateral_mm=float(a[-1, :, 8].mean()),
            axial_mm=float(metrics[-1, :, 1].mean()),
            turn_deg=float(np.rad2deg(metrics[-1, :, 0]).mean()),
            per_part={
                name: dict(
                    n=int((index == k).sum()), hits=int(a[-1, index == k, 3].sum())
                )
                for k, name in enumerate(ev.parts.names)
            },
        )
    if load_samples:
        loads = torch.stack(load_samples).cpu().numpy()
        if not np.isfinite(loads).all():
            raise RuntimeError("Non-finite contact loads")
        extra["load_limit_n"] = loads
        overloaded = (loads[..., 0] > loads[..., 1]).any(0)
        if gear_pass is not None:
            res["gear_phase_safe_hits"] = int((gear_pass & ~overloaded).sum())
        res.update(
            overloaded=int(overloaded.sum()),
            safe_hits=int((~overloaded & a[-1, :, 3].astype(bool)).sum()),
            peak_load_p95_n=float(np.percentile(loads[..., 0].max(0), 95)),
        )
    if contacts or seated:
        if contacts:
            flags = torch.stack(contacts).detach().cpu().numpy()
            extra.update(
                pad_wall=flags[..., 0].astype(bool),
                pad_grip=flags[..., 1].astype(bool),
                pad_wall_um=flags[..., 2],
                pad_wall_n=flags[..., 3],
                pin_wall_um=flags[..., 4],
            )
        if pin_forces:
            extra["pin_wall_n"] = torch.stack(pin_forces).cpu().numpy()
        if seated:
            extra["seat_valid"] = torch.stack(seated).cpu().numpy()
        res.update(_guarded_metrics(a, extra["isaac_valid"], extra))
    np.savez_compressed(path, initial=init, trace=a, **extra)
    if ev.robot == "pin":
        res.update(
            penalty_count=int((a[-1, :, 7] > 57).sum()),
            max_pen_um=float(a[:, :, 7].max()),
            lateral_mm=float(a[-1, :, 8].mean()),
        )
    return res


@torch.no_grad()
def _posture_targets(
    env: TableLift, obs: torch.Tensor, loads: torch.Tensor
) -> torch.Tensor:
    """Label physical training states using two static arm targets and measured support."""
    delta = (obs[:, 31:34] + obs[:, 34:37]) * 0.5
    aligned = (delta[:, 2].abs() < 0.017) & (delta[:, :2].norm(dim=1) < 0.026)
    supported = (loads.amin(1) > 0.62) & (obs[:, 7:9].sum(1) < 0.055)
    # Lead the supported cube by 45 mm rather than commanding an instant jump.
    progress = ((obs[:, 11] + 0.045 - 0.026) / (env.goal[2] - 0.026)).clamp(0, 1)
    arm = torch.lerp(env.low, env.high, (progress * supported)[:, None])
    jaw = torch.where(aligned | supported, -0.55, 0.89)
    return torch.cat((arm, jaw[:, None]), 1)


class _PostureLoss:
    """Train the mean action on recently visited physical states only."""

    def __init__(self, env: TableLift, seed: int) -> None:
        self.env = env
        self.rng = torch.Generator(device=env.device).manual_seed(seed)
        self.rows = env.goal.new_zeros((512, min(128, env.num_envs), env.obs_dim + 2))
        self.count = 0
        self.optimizer = None

    @torch.no_grad()
    def record(self, obs: torch.Tensor, loads: torch.Tensor) -> None:
        """Store post-reset observations paired with the matching measured loads."""
        batch = self.rows[self.count % len(self.rows)]
        batch[:, :-2].copy_(obs[: len(batch)])
        batch[:, -2:].copy_(loads[: len(batch)])
        self.count += 1

    def update(self, policy: torch.nn.Module, normalizer: Any) -> None:
        """Fit the actor after the RL update without altering behavior samples."""
        net = policy.net if isinstance(policy, SuperMimicActor) else policy.actor
        if self.optimizer is None:
            self.optimizer = torch.optim.Adam(net.parameters(), lr=0.001)
        replay = self.rows[: self.count].flatten(0, 1)
        idx = torch.randint(
            len(replay), (6, 1024), generator=self.rng, device=replay.device
        )
        batch = replay[idx.flatten()]
        x = batch[:, :-2]
        targets = _posture_targets(self.env, x, batch[:, -2:])
        # The last stationary hold dominates a uniform sample of a full episode.
        weights = 1 + 4 * (x[:, -1] * self.env.max_episode_steps < self.env.hz)
        if normalizer is not None:
            x = normalizer.normalize(x)
        elif isinstance(policy, SuperMimicActor):
            x = policy.obs_norm(x)
        else:
            x = policy.actor_obs_normalizer(x)
        for obs, target, w in zip(x.chunk(6), targets.chunk(6), weights.chunk(6)):
            error = (net(obs) - target).square().sum(1)
            loss = (w * error).mean()
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)

    def state_dict(self) -> dict:
        """Save the auxiliary optimizer and its private sampler state."""
        return dict(
            optimizer=self.optimizer.state_dict() if self.optimizer else None,
            rng=self.rng.get_state(),
            count=self.count,
            rows=self.rows[: self.count],
        )


def _train(
    env: TableLift | PandaPin,
    ev: TableLift | PandaPin,
    algo: str,
    seed: int,
    root: Path,
    steps: int = STEPS,
    intervals: int = K,
    ordered_contacts: bool = False,
    posture_loss: bool = False,
) -> None:
    """Keep final actors apart from validation and test snapshots."""
    tag = f"{env.robot}_{algo}_{seed}"
    out = root / tag
    out.mkdir(exist_ok=False, parents=True)
    t0 = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    env.reset(seed=seed)
    test = []
    rows = []
    it = steps // intervals
    base = dict(
        task=env.robot,
        algo=algo,
        seed=seed,
        budget=steps,
        worlds=env.num_envs,
        ordered_contacts=ordered_contacts,
    )
    if isinstance(env, TableLift):
        base["lift_reward"] = env.lift_reward
    precision = isinstance(env, TableLift) and env.lift_reward in _PRECISION_REWARDS
    if precision:
        base["lift_reward_version"] = 2
    posture = None
    if posture_loss:
        if not precision or env.lift_reward != "precision":
            raise ValueError(
                "The auxiliary posture loss requires precision lift training"
            )
        posture = _PostureLoss(env, seed)
        env.record_observation = posture.record
        base["posture_loss"] = True
    print("TRAIN", tag, base, flush=True)
    state = {}
    forecast = None

    def capture(data):
        if posture is not None and not rows:
            # A differentiable warm-up step precedes the real training reset.
            posture.count = 0
        state.clear()
        state.update(data)

    def save_training_state(j):
        rng = np.random.get_state()
        path = out / f"train{j}.pt"
        torch.save(
            dict(
                **state,
                posture=posture.state_dict() if posture else None,
                cpu_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state(),
                numpy_rng=(rng[0], rng[1].tolist(), *rng[2:]),
                python_rng=random.getstate(),
                reset_rng=env._reset_rng.get_state(),
                environment=env.capture_checkpoint_state(),
                steps=env.interactions,
            ),
            path.with_suffix(".tmp"),
        )
        path.with_suffix(".tmp").replace(path)

    def snapshot(p, norm, name):
        path = out / (name + ".pt")
        torch.save(
            dict(
                **base,
                actor=p.state_dict(),
                norm=norm.state_dict() if norm else None,
                index=len(rows),
            ),
            path.with_suffix(".tmp"),
        )
        path.with_suffix(".tmp").replace(path)

    def final(p, norm):
        snapshot(p, norm, "final")
        r = _evaluate(
            ev, p, norm, TEST, out / "test.npz", world_model=algo == "supermimic"
        )
        test.append(r)

    def score(p, norm=None):
        j = len(rows)
        r = _evaluate(
            ev,
            p,
            norm,
            VAL,
            out / f"val{j}.npz",
            world_model=algo == "supermimic",
            forecast=forecast,
        )
        if precision:
            save_training_state(j)
            if algo in ("shac", "ppo"):
                # Use common random numbers without consuming training RNG.
                with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    torch.cuda.manual_seed(VAL)
                    sampled = _evaluate(
                        ev, p, norm, VAL, out / f"sample{j}.npz", sample=True
                    )
                r.update(
                    sample_hits=sampled["hits"],
                    sample_opposed_hits=sampled["opposed_hits"],
                    sample_clip_fraction=sampled["raw_clip_fraction"],
                )
        snapshot(p, norm, f"val{j}")
        if precision and (
            not rows or r["opposed_hits"] > max(row["opposed_hits"] for row in rows)
        ):
            snapshot(p, norm, "best")
        metrics = dict(
            **base,
            steps=j * it,
            wall=time.monotonic() - t0,
            active=time.monotonic() - t0,
            counted=env.interactions,
            reset_counts=env.counts.tolist() if isinstance(env, TableLift) else [],
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
            **r,
        )
        if metrics["counted"] != metrics["steps"]:
            raise RuntimeError(f"Unexpected training step count: {metrics}")
        rows.append(metrics)
        _put(out / f"val{j}.json", metrics)
        print("VALID", tag, metrics, flush=True)
        if j == intervals and algo == "supermimic":
            final(p, norm)
        return r

    if algo == "supermimic":
        cfg = SuperMimicTrainCfg(
            total_steps=steps,
            eval_interval_steps=it,
            collect_steps_per_iter=16,
            wm_window=16 if precision else 6,
            fit_real_values=precision,
            horizon=16,
            wm_batch_size=256,
            wm_updates_per_iter=8,
            wm_hidden=(256, 256),
            policy_hidden=(128, 64),
            critic_hidden=(128, 64),
            policy_batch_size=256,
            policy_updates_per_iter=2,
            buffer_steps=512,
            seed=seed,
            use_bf16=False,
        )
        weights = None
        if precision:
            weights = torch.ones(env.wm_delta_dim, device=env.device)
            weights[9:12] = 4.0
            weights[31:33] = 6.0

        def capture_model(data):
            nonlocal forecast
            from .supermimic.supermimic_algo import SuperMimicWorldModel

            capture(data)
            if forecast is None:
                with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    forecast = (
                        SuperMimicWorldModel(
                            env.wm_state_dim,
                            env.action_dim,
                            env.wm_delta_dim,
                            hidden=cfg.wm_hidden,
                            use_bf16=False,
                        )
                        .to(env.device)
                        .eval()
                    )
            forecast.load_state_dict(data["wm"])

        _, records, _ = train_supermimic(
            env,
            score,
            cfg,
            log_fn=lambda r: print("WM", tag, r, flush=True),
            auxiliary_update=posture.update if posture else None,
            training_state_callback=capture_model if precision else None,
            fit_error=env.wm_fit_error if precision else None,
            loss_weights=weights,
        )
    else:
        cfg = runner.BenchConfig(
            task_name=env.robot,
            algo=algo,
            num_envs=env.num_envs,
            eval_envs=ev.num_envs,
            seed=seed,
            total_steps=steps,
            eval_interval_steps=it,
            hidden=(128, 64),
            horizon=16,
            ppo_horizon=16,
            shac_critic_epochs=4,
            cosine_lr=precision,
            actor_lr=0.001 if precision and algo == "shac" else 0.002,
            shac_initial_std=0.14 if precision else 0.3,
            shac_deterministic_fraction=0.25 if precision else 0,
            ppo_initial_std=0.32 if precision else 0.6,
            ppo_ent_coef=0.0 if precision else 0.005,
            out_dir=str(out),
        )

        def callback(e, p, *, obs_normalizer=None, seed=0):
            if e is not ev:
                raise RuntimeError("Expected the evaluation environment")
            return score(p, obs_normalizer)

        records = runner.run_benchmark(
            lambda n, prec, sd: env if sd == seed else ev,
            cfg,
            evaluation_callback=callback,
            checkpoint_callback=final,
            auxiliary_update=posture.update if posture else None,
            training_state_callback=capture if precision else None,
        )["records"]
    if posture is not None:
        env.record_observation = None
    if not (
        len(rows) == intervals + 1
        and len(test) == 1
        and records[-1]["env_steps"] == steps
    ):
        raise RuntimeError("Incomplete training budget or evaluation schedule")
    if len({r["sha"] for r in rows}) != 1 or test[0]["sha"] == rows[0]["sha"]:
        raise RuntimeError("Validation or held-out resets were inconsistent")
    _put(
        out / "complete.json",
        dict(
            **base,
            elapsed=time.monotonic() - t0,
            active=time.monotonic() - t0,
            records=records,
            test=test[0],
            validations=rows,
        ),
    )
    print("DONE", tag, test, flush=True)


def _replay(
    env: TableLift | PandaPin,
    data: dict[str, Any],
    output: Path,
    method: str,
    ordered_contacts: bool,
) -> None:
    """Evaluate a saved actor and its observation statistics without collecting updates."""
    if (data["task"], data["algo"]) != (env.robot, method):
        raise ValueError("Checkpoint task or method does not match the requested run")
    if data.get("ordered_contacts", ordered_contacts) != ordered_contacts:
        raise ValueError("Replay with the contact ordering used for training")
    if method == "supermimic":
        policy = SuperMimicActor(
            env.obs_dim, env.action_dim, hidden=(128, 64), use_bf16=False
        ).to(env.device)
    elif method == "apg":
        policy = runner.build_actor_only(
            env.obs_dim, env.action_dim, env.device, hidden=(128, 64)
        )
    else:
        policy = runner.build_actor_critic(
            env.obs_dim,
            env.action_dim,
            env.device,
            hidden=(128, 64),
            actor_obs_norm=method == "ppo",
            critic_obs_norm=method == "ppo",
        )
    policy.load_state_dict(data["actor"])
    norm = None
    if data["norm"] is not None:
        norm = RunningObservationNormalizer(env.obs_dim, env.device)
        norm.load_state_dict(data["norm"])
    output.mkdir(exist_ok=False, parents=True)
    result = _evaluate(
        env, policy, norm, TEST, output / "test.npz", world_model=method == "supermimic"
    )
    if isinstance(env, TableLift) and env.lift_reward in _PRECISION_REWARDS:
        result["lift_reward_version"] = 2
        result["training_reward_version"] = data.get("lift_reward_version", 1)
        if result["training_reward_version"] != result["lift_reward_version"]:
            print("Replaying a previous reward version. Compare success counts only.")
    _put(output / "replay.json", result)
    print("REPLAY", env.robot, method, result, flush=True)


def main() -> None:
    """Launch one job per process. A fresh output directory protects previous runs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("panda", "openarm", "pin"), required=True)
    parser.add_argument(
        "--method", choices=("apg", "ppo", "shac", "supermimic"), required=True
    )
    parser.add_argument(
        "--replay",
        type=Path,
        help="Evaluate a final actor on held-out resets in a new output directory.",
    )
    parser.add_argument(
        "--lift-reward",
        choices=(*_PRECISION_REWARDS, "contact", "legacy"),
        help="Lift reward for training (default: precision). Replay reads the saved variant.",
    )
    parser.add_argument(
        "--posture-loss",
        action="store_true",
        help="Add state-based action supervision during precision lift training only.",
    )
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--out", type=Path, default=Path("outputs/manipulation"))
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--intervals", type=int, default=K)
    parser.add_argument("--num-envs", type=int, default=N)
    parser.add_argument("--eval-envs", type=int, default=256)
    parser.add_argument(
        "--ordered-contacts",
        action="store_true",
        help="Require the isolated MuJoCo Warp overlay for contact repeatability.",
    )
    args = parser.parse_args()
    if min(
        args.num_envs, args.eval_envs, args.steps, args.intervals
    ) <= 0 or args.steps % (16 * args.num_envs * args.intervals):
        parser.error(
            "Each interval must contain a positive whole number of 16-step rollouts"
        )
    if args.posture_loss and (
        args.replay or args.task == "pin" or args.lift_reward not in (None, "precision")
    ):
        parser.error("--posture-loss only applies to precision lift training")
    if args.task == "pin" and args.lift_reward is not None:
        parser.error("--lift-reward only applies to the two lift tasks")
    if args.task != "pin" and args.lift_reward in (None, *_PRECISION_REWARDS):
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if args.replay is not None:
        data = torch.load(args.replay, map_location="cpu", weights_only=True)
        reward = data.get("lift_reward", "legacy")
        if args.lift_reward is not None and args.lift_reward != reward:
            parser.error("Replay must use the saved lift reward")
        if reward in _PRECISION_REWARDS:
            torch.use_deterministic_algorithms(True)
            torch.set_float32_matmul_precision("highest")
        ev = (
            PandaPin(args.eval_envs)
            if args.task == "pin"
            else TableLift(args.task, args.eval_envs, lift_reward=reward)
        )
        try:
            if args.ordered_contacts:
                _order_contacts(ev)
            _replay(ev, data, args.out, args.method, args.ordered_contacts)
        finally:
            ev.close()
        return
    if args.task == "pin":
        train_env = PandaPin(args.num_envs, seed=args.seed)
        evaluation = PandaPin(args.eval_envs)
    else:
        reward = args.lift_reward or "precision"
        if reward in _PRECISION_REWARDS:
            torch.use_deterministic_algorithms(True)
            torch.set_float32_matmul_precision("highest")
        train_env = TableLift(
            args.task,
            args.num_envs,
            seed=args.seed,
            curriculum_steps=args.steps,
            lift_reward=reward,
        )
        evaluation = TableLift(args.task, args.eval_envs, lift_reward=reward)
    try:
        if args.ordered_contacts:
            for env in (train_env, evaluation):
                _order_contacts(env)
        _train(
            train_env,
            evaluation,
            args.method,
            args.seed,
            args.out,
            args.steps,
            args.intervals,
            args.ordered_contacts,
            args.posture_loss,
        )
    finally:
        train_env.close()
        evaluation.close()


if __name__ == "__main__":
    main()
