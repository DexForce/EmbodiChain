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


"""Compare APG gradient paths, PPO and fixed-budget manipulation controls."""

from __future__ import annotations
import argparse
import copy
import math
import hashlib
import json
import os
import time
from pathlib import Path
import torch
import numpy as np

from .core import runner
from .tasks.perturbed_assembly import PerturbedAssembly
from .core.study_adjoint import _AdjointTrace
from .physical_update import PhysicalUpdate
from .run_manipulation import STEPS, VAL, _evaluate, _order_contacts, _put
from .tasks.gradient_study import ForcePin, StudyLift, StudyPin
from .tasks.material_lift import LIFT_VARIANTS, MaterialLift
from .tasks.cad_assembly import ASSEMBLY_TASKS, CADAssembly

__all__ = ["main"]
# New evaluation scenes, kept separate from all five rounds of method development.
HELD_OUT = 810036
INSERTIONS = {"pin": StudyPin, "forge_pin": ForcePin}
ABLATIONS = (
    "no_load",
    "direct",
    "no_wrench",
    "no_force",
    "short",
    "state_short",
)
CAD = ("automate", "disassemble", "nut", "forge_nut")
RGB = ("soft_camera", "cloth_camera", "cable_camera")


def _threaded(args):
    return args.variant in (
        "r11",
        "r12",
        "r13",
        "r14",
        "paired_assembly",
        "refined_assembly",
        "guarded_assembly",
        "timed_assembly",
        "coordinated_assembly",
    ) and args.task in (
        "nut",
        "forge_nut",
    )


def _study_horizon(args: argparse.Namespace) -> int:
    if (
        args.variant in ("guarded_assembly", "timed_assembly", "coordinated_assembly")
        and args.task == "pin"
        and args.method == "ppo"
    ):
        return 64
    return 64 if _threaded(args) else 16


def _pin_exploration(std: torch.Tensor, fraction: float) -> torch.Tensor:
    """Bound learned standard deviations early and release the floor gradually."""
    remaining = max(0.0, min(1.0, 1.0 - fraction))
    lateral = 0.07 + 0.11 * remaining
    axial = 0.16 + 0.18 * remaining
    return std.new_tensor((lateral, lateral, axial, lateral))


def _ppo_decay(fraction: float) -> float:
    """Leave exploration intact for half the budget, then taper the LR cap."""
    t = min(1.0, max(0.0, 2 * fraction - 1))
    return 0.1 + 0.9 * (1 - t * t * (3 - 2 * t))


def _regressed(current: dict, best: dict, count: int) -> bool:
    """Check a two-percentage-point drop or the return of pad collisions."""
    return any(
        best[k] - current[k] > 0.02 * count for k in ("isaac_timeout", "joint_hits")
    ) or (best.get("pad_wall_scenes", 0) == 0 and current.get("pad_wall_scenes", 0) > 0)


def _validation_rank(row: dict) -> tuple[int, int, int]:
    """Prioritize both the native timeout and safe completion on the same rows."""
    return (
        row["both_endpoints_safe"],
        row["isaac_timeout"],
        -row.get("pad_wall_scenes", 0),
    )


def _timed_metrics(archive: dict, pin: bool) -> dict[str, int]:
    """Report the v3.0.0 timeout and the nominal full duration separately.

    DirectRLEnv increments episode_length_buf before Factory checks
    max_episode_length - 1. Keep the extra local safety gates independent.
    """
    valid = archive["isaac_valid"]
    horizon = 150 if pin else 450
    if len(valid) != (150 if pin else 600):
        raise ValueError("Incomplete timed evaluation")
    timeout, full = valid[horizon - 2 : horizon]
    if pin:
        safe = (
            (archive["trace"][-1, :, 3] > 0)
            & archive["pad_grip"][-8:].all(0)
            & ~archive["pad_wall"].any(0)
        )
    else:
        pair = archive["load_limit_n"]
        safe = archive["seat_valid"][442:].all(0) & (pair[..., 0] <= pair[..., 1]).all(
            0
        )
    return dict(
        isaac_timeout=int(timeout.sum()),
        endpoint_changes=int((timeout != full).sum()),
        both_endpoints_safe=int((timeout & full & safe).sum()),
    )


class _LateralTrust:
    """Bound late PPO actor drift on raw pin training states.

    The reference is the agent's own best safe nominal validation checkpoint.
    Do not condition inference on this reference or use held-out observations.
    The two limits correspond to 30 and 72 micrometres at the nominal
    0.6 mm/action gain, before filtering and travel limits.
    """

    def __init__(self, policy: torch.nn.Module, index: int) -> None:
        self.actor = copy.deepcopy(policy.actor).eval().requires_grad_(False)
        self.norm = (
            copy.deepcopy(policy.actor_obs_normalizer).eval().requires_grad_(False)
        )
        self.index = index

    @torch.no_grad()
    def project(self, policy: torch.nn.Module, raw: torch.Tensor) -> dict[str, float]:
        """Backtrack only the actor, keeping its input scale fixed after qualification."""
        policy.actor_obs_normalizer.load_state_dict(self.norm.state_dict())
        x = self.norm(raw)
        reference = self.actor(x)[:, :2].clamp(-1, 1)

        def drift() -> tuple[float, float, float]:
            delta = (policy.actor(x)[:, :2].clamp(-1, 1) - reference).abs()
            xy = torch.quantile(delta, 0.95, dim=0)
            return tuple(torch.cat((xy, delta.amax().reshape(1))).tolist())

        before = after = drift()
        factor = 1.0
        for k in range(5):
            if not all(math.isfinite(v) for v in after):
                raise FloatingPointError("Invalid pin action drift")
            ratio = max(after[0] / 0.05, after[1] / 0.05, after[2] / 0.12)
            if ratio <= 1.0:
                break
            keep = min(0.75, 0.9 / ratio) if k < 4 else 0.0
            for p, q in zip(
                policy.actor.parameters(), self.actor.parameters(), strict=True
            ):
                p.lerp_(q, 1.0 - keep)
            factor *= keep
            after = drift()
        if not (max(after[:2]) <= 0.05 and after[2] <= 0.12):
            raise RuntimeError("Failed to bound lateral policy drift")
        return dict(
            lateral_factor=factor,
            lateral_anchor=float(self.index),
            x_drift=before[0],
            y_drift=before[1],
            max_drift=before[2],
            x_after=after[0],
            y_after=after[1],
            max_after=after[2],
        )


def _fingerprint(module: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for t in module.state_dict().values():
        h.update(t.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def _restore_apg_anchor(trainer, anchor: tuple[dict, dict, dict]) -> None:
    """Restore the actor, its input scale and Adam moments at a batch boundary.

    Keep the current schedule and physical state. Only subsequent batches can
    use a nominal validation checkpoint. The final checkpoint is never swapped.
    """
    optimizer = trainer.algorithm.optimizer
    rates = [group["lr"] for group in optimizer.param_groups]
    trainer.policy.load_state_dict(anchor[0])
    trainer.observation_normalizer.load_state_dict(anchor[2])
    optimizer.load_state_dict(copy.deepcopy(anchor[1]))
    for group, rate in zip(optimizer.param_groups, rates, strict=True):
        group["lr"] = rate


def _run(args, train, ev, folder):
    method = args.method
    seat_study = getattr(args, "seat_study", None)
    if seat_study == "compensated":
        for env in (train, ev):
            env.enable_position_carry()
    holdout = (
        (1400120 if args.gear_brake else 1400119) if args.variant == "r14" else HELD_OUT
    )
    if args.variant in (
        "paired_assembly",
        "refined_assembly",
        "guarded_assembly",
        "timed_assembly",
        "coordinated_assembly",
    ):
        holdout = {
            "paired_assembly": 2000122,
            "refined_assembly": 2100122,
            "guarded_assembly": 2200122,
            "timed_assembly": 2300122,
            "coordinated_assembly": 2400122,
        }[args.variant]
    if args.gear_impulse:
        holdout = 1400121
    factorial = args.study_control is not None
    if factorial:
        holdout = 2600122
    revised = args.variant != "original"
    horizon = _study_horizon(args)
    if args.gear_credit:
        holdout = 1400123 if args.gear_release else 1400122
        if args.gear_transfer:
            holdout = 1400125 if args.gear_stable else 1400124
            if args.gear_seat:
                holdout = 1400127 if args.gear_feedback else 1400126
        horizon = 32
    segment = 4 if method in ("short", "state_short") else horizon
    if args.variant in ("r11", "r12") and method == "short":
        segment = 16
    timed = args.variant in ("timed_assembly", "coordinated_assembly")
    if timed and method in ("apg", "shac"):
        # Retain the update batch. Limit the graph spanning fine contact
        # substeps, with a frozen normalizer across the accumulated segments.
        segment = args.study_bptt or 16
    cfg = runner.BenchConfig(
        task_name=args.task,
        algo=(
            "apg"
            if method in ABLATIONS
            else "ppo" if method in ("state", "force") else method
        ),
        num_envs=args.num_envs,
        eval_envs=args.eval_envs,
        total_steps=args.steps,
        eval_interval_steps=args.steps // args.intervals,
        horizon=horizon,
        segment_length=segment,
        freeze_update_norm=args.variant
        in (
            "r9",
            "r10",
            "r10_control",
            "r11",
            "r12",
            "r13",
            "r14",
            "paired_assembly",
            "refined_assembly",
            "guarded_assembly",
            "timed_assembly",
            "coordinated_assembly",
        ),
        ppo_horizon=horizon,
        apg_beta1=0.50 if args.gear_credit else 0.90,
        seed=args.seed,
        hidden=(128, 64),
        actor_lr=(
            0.0006 if revised and args.task in (*CAD, "forge_gear", "nist") else 0.002
        ),
        cosine_lr=revised or args.task not in (*INSERTIONS, *ASSEMBLY_TASKS),
        ppo_initial_std=0.6 if args.task in (*INSERTIONS, *ASSEMBLY_TASKS) else 0.32,
        ppo_ent_coef=0.005 if args.task in (*INSERTIONS, *ASSEMBLY_TASKS) else 0.0,
        out_dir=str(folder),
    )
    pin_ppo = (
        args.variant in ("guarded_assembly", "timed_assembly", "coordinated_assembly")
        and args.task == "pin"
        and method == "ppo"
    )
    if pin_ppo:
        cfg.ppo_max_lr = 5e-4
        cfg.ppo_desired_kl = 0.008
        cfg.ppo_minibatches = 8
        cfg.ppo_initial_std = 0.45
    timed_ppo = timed and method == "ppo"
    if timed_ppo and not pin_ppo:
        cfg.ppo_max_lr = 1e-3
        cfg.ppo_desired_kl = 0.01
    if seat_study and cfg.algo == "ppo":
        # The 449 endpoint is often more than 30 controls after drift starts.
        cfg.gae_lambda = 0.99
    if args.gear_feedback and cfg.algo in ("apg", "shac"):
        # Keep the per-row guard for runaway contact adjoints. Ordinary
        # contributions are summed before the actor-wide norm clip at 1.
        cfg.action_adjoint_max_norm = 128.0
    if factorial and cfg.algo in ("apg", "shac") and _threaded(args):
        # A small physical perturbation can switch the active contact set.
        # Restrict the optimizer step independently of the actuator limits.
        cfg.actor_lr = 0.00030
    helper = (
        PhysicalUpdate(train, folder, force_grad=method == "force")
        if method in ("state", "force")
        else None
    )
    meta = dict(
        task=args.task,
        method=method,
        steps=args.steps,
        seed=args.seed,
        worlds=args.num_envs,
        holdout=holdout,
        study_control=args.study_control,
        seat_study=seat_study,
        gae_lambda=cfg.gae_lambda if cfg.algo == "ppo" else None,
        stratified=bool(factorial and args.task == "pin"),
        seat_width_um=args.seat_width_um if factorial and _threaded(args) else None,
        gear_brake=args.gear_brake,
        gear_impulse=args.gear_impulse,
        gear_credit=args.gear_credit,
        gear_release=args.gear_release,
        gear_transfer=args.gear_transfer,
        gear_stable=args.gear_stable,
        gear_seat=args.gear_seat,
        gear_feedback=args.gear_feedback,
        apg_beta1=cfg.apg_beta1 if cfg.algo == "apg" else None,
        algorithm=cfg.algo,
        shac_parameters=(
            dict(
                critic_lr=cfg.critic_lr,
                critic_epochs=cfg.shac_critic_epochs,
                critic_minibatches=cfg.shac_critic_minibatches,
                initial_std=cfg.shac_initial_std,
                gae_lambda=cfg.gae_lambda,
            )
            if method == "shac"
            else None
        ),
        fixed_updates=args.fixed_updates,
        training_episode_steps=train.max_episode_steps,
        **(
            dict(
                control_hz=15,
                physics_substeps=train.control_substeps,
                reference_step=149 if args.task == "pin" else 449,
                nominal_steps=150 if args.task == "pin" else 450,
                segment_discount=cfg.gamma,
                scheduled_ppo=timed_ppo,
                rollbacks=[],
            )
            if timed
            else {}
        ),
        controller=getattr(args, "controller", None),
        load_gradient=(
            method in ("apg", "shac")
            if args.variant == "r14" and args.task == "forge_gear"
            else None
        ),
        variant=args.variant,
        nut_brake=getattr(train, "nut_brake", "off"),
        pin_drift_recovery=args.pin_drift_recovery,
        force_grad=method in ("apg", "shac", "no_load", "force", "short", "no_wrench"),
        wrench_grad=method
        in ("apg", "shac", "no_load", "short", "no_force", "state_short"),
        object_transfer=method not in ("ppo", "direct"),
        direct_only=method == "direct",
        friction_scales=getattr(train, "friction_scales", None),
        perturbations=isinstance(train, PerturbedAssembly),
        normalization_window=(
            horizon
            if args.variant
            in (
                "r9",
                "r10",
                "r10_control",
                "r11",
                "r12",
                "r13",
                "r14",
                "paired_assembly",
                "refined_assembly",
                "guarded_assembly",
                "timed_assembly",
                "coordinated_assembly",
            )
            and cfg.algo in ("apg", "shac")
            else None
        ),
        bptt=cfg.segment_length if cfg.algo in ("apg", "shac") else None,
        update_horizon=horizon,
        ppo_parameters=(
            dict(
                initial_std=cfg.ppo_initial_std,
                min_std_schedule=pin_ppo,
                lr_cap=cfg.ppo_max_lr,
                epochs=cfg.ppo_epochs,
                minibatches=cfg.ppo_minibatches,
                desired_kl=cfg.ppo_desired_kl,
                entropy=cfg.ppo_ent_coef,
            )
            if method == "ppo"
            else None
        ),
        lr=cfg.actor_lr if cfg.algo in ("apg", "shac") else cfg.ppo_lr,
        ordered_contacts=True,
        action_adjoint_max_norm=(
            cfg.action_adjoint_max_norm if cfg.algo in ("apg", "shac") else None
        ),
        action_adjoint_norm_units=(
            "per_environment_return" if cfg.algo in ("apg", "shac") else None
        ),
        action_hook_limit=(
            cfg.action_adjoint_max_norm / args.num_envs
            if cfg.algo in ("apg", "shac")
            else None
        ),
        source=os.getenv("STUDY_SOURCE"),
        engine=os.getenv("STUDY_ENGINE"),
    )
    started = time.perf_counter()
    clock = 0.0
    duration = 0.0
    rows = []
    comparisons = {}
    pending = {}
    time_limit = None
    last_under = None
    if args.variant in ("r13", "r14") and args.match:
        ref = json.loads(
            (args.out / f"{args.task}_apg_{args.seed}" / "complete.json").read_text()
        )
        if any(
            ref[key] != meta[key]
            for key in (
                "task",
                "steps",
                "worlds",
                "seed",
                "variant",
                "source",
                "engine",
                "update_horizon",
            )
        ):
            raise ValueError("APG run differs from PPO configuration")
        if args.variant == "r14" and (
            ref["controller"] != args.controller
            or ref["holdout"] != holdout
            or ref.get("gear_brake", False) != args.gear_brake
            or ref.get("gear_impulse", False) != args.gear_impulse
            or ref.get("gear_credit", False) != args.gear_credit
            or ref.get("gear_release", False) != args.gear_release
            or ref.get("gear_transfer", False) != args.gear_transfer
            or ref.get("gear_seat", False) != args.gear_seat
            or ref.get("gear_feedback", False) != args.gear_feedback
            or ref.get("gear_stable", False) != args.gear_stable
        ):
            raise ValueError("Different controller in time reference")
        time_limit = ref["validations"][-1]["train_seconds"]
    elif args.match:
        for other in ("state", "force"):
            ref = json.loads(
                (
                    args.out / f"{args.task}_{other}_{args.seed}" / "complete.json"
                ).read_text()
            )
            if (
                any(
                    ref[key] != meta[key]
                    for key in ("task", "steps", "worlds", "seed", "source", "engine")
                )
                or ref["method"] != other
            ):
                raise ValueError("Incompatible control budgets")
            m = ref["validations"][-1]
            pending[other + "_time"] = ("seconds", m["train_seconds"])
            pending[other + "_forward"] = ("steps", args.steps + m["extra_steps"])

    def pause():
        nonlocal duration
        torch.cuda.synchronize()
        if clock:
            duration += time.perf_counter() - clock

    def resume():
        nonlocal clock
        torch.cuda.synchronize()
        clock = time.perf_counter()

    def assess(policy, norm, name, seed):
        r = _evaluate(ev, policy, norm, seed, folder / f"{name}.npz")
        r["strict"] = r.get("opposed_hits", r["hits"])
        if timed:
            with np.load(folder / f"{name}.npz") as archive:
                r.update(_timed_metrics(archive, args.task == "pin"))
        if args.task in INSERTIONS:
            with np.load(folder / f"{name}.npz") as values:
                trace = values["trace"]
                r.update(
                    xy_um=r["lateral_mm"] * 1000,
                    xy_p95_um=float(np.percentile(trace[-1, :, 8] * 1000, 95)),
                    pen_p95_um=float(np.percentile(trace[-1, :, 7], 95)),
                )
        return r

    def save(policy, norm, name, step):
        path = folder / f"{name}.pt"
        torch.save(
            dict(
                **meta,
                at_step=step,
                actor=policy.state_dict(),
                norm=norm.state_dict() if norm else None,
            ),
            path.with_suffix(".tmp"),
        )
        path.with_suffix(".tmp").replace(path)

    def evaluate(e, policy, *, obs_normalizer=None, seed=0):
        if e is not ev:
            raise RuntimeError("Unexpected evaluation environment")
        pause()
        i = len(rows)
        step = train.interactions
        if step != i * cfg.eval_interval_steps:
            raise RuntimeError(f"Schedule mismatch {step} {i}")
        if not i:
            if isinstance(train, PerturbedAssembly):
                meta["schedule"] = hashlib.sha256(
                    train.plan.cpu().numpy().tobytes()
                ).hexdigest()
            meta["initial_actor"] = _fingerprint(policy.actor)
            meta["initial_env"] = hashlib.sha256(
                train._phys_state.cpu().numpy().tobytes()
            ).hexdigest()
        r = assess(policy, obs_normalizer, f"val{i}", VAL)
        r.update(
            steps=step,
            train_seconds=duration,
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
            **(helper.metrics() if helper else {"extra_steps": 0}),
        )
        r["elapsed_with_eval"] = time.perf_counter() - started
        save(policy, obs_normalizer, f"val{i}", step)
        rows.append(r)
        _put(folder / f"val{i}.json", r)
        if (
            args.variant
            in (
                "refined_assembly",
                "guarded_assembly",
                "timed_assembly",
                "coordinated_assembly",
            )
            and i > 0
        ):
            # No test or disturbance data enters selection. Pick the first
            # trained policy attaining the best nominal validation count.
            key = "safe_hits" if args.task == "forge_nut" else "hits"
            if args.variant in (
                "guarded_assembly",
                "timed_assembly",
                "coordinated_assembly",
            ):
                key = "joint_hits"

            def rank(row):
                if seat_study:
                    return (row["isaac_timeout"], row["both_endpoints_safe"])
                return _validation_rank(row) if timed else (row[key],)

            if i == 1 or rank(r) > max(rank(x) for x in rows[1:-1]):
                save(policy, obs_normalizer, "best_validation", step)
                meta["selected_validation"] = i
        if step == args.steps:
            save(policy, obs_normalizer, "final", step)
            meta["test"] = assess(policy, obs_normalizer, "test", holdout)
            _put(folder / "test.json", meta["test"])
        print(
            "STUDY", step, r["strict"], round(duration, 2), r["extra_steps"], flush=True
        )
        resume()
        return r

    if args.variant in ("r9", "r10", "r10_control", "r11", "r12") and cfg.algo in (
        "apg",
        "shac",
    ):
        train.study_trace = _AdjointTrace(folder, horizon)

    def after_update(policy, norm):
        nonlocal last_under
        # Some PPO batches are slower than APG. Preserve the last affordable
        # policy even if the budget expires before equal sample count.
        if args.variant == "r14" and time_limit is not None and duration < time_limit:
            pause()
            if duration <= time_limit:
                save(policy, None, "equal_time", train.interactions)
                last_under = (train.interactions, duration)
            resume()
        if pin_ppo:
            with torch.no_grad():
                floor = _pin_exploration(
                    policy.log_std, train.interactions / args.steps
                )
                policy.log_std.clamp_min_(floor.log())
        if helper:
            helper.update(policy, norm)
        if train.interactions % (8 * horizon * args.num_envs) == 0:
            _put(
                folder / "progress.json",
                dict(
                    steps=train.interactions,
                    seconds=duration + time.perf_counter() - clock,
                    **(helper.metrics() if helper else {}),
                ),
            )

    anchor = None
    protect_pin = pin_ppo and args.variant == "coordinated_assembly"
    lateral = None

    def project_pin(policy: torch.nn.Module, raw: torch.Tensor) -> dict[str, float]:
        return lateral.project(policy, raw) if lateral is not None else {}

    def regress(current, best):
        if seat_study:
            return (
                best["isaac_timeout"] - current["isaac_timeout"] > 0.02 * args.eval_envs
            )
        return _regressed(current, best, args.eval_envs)

    def ppo_before_batch(completed: int, algo: runner.PPO) -> None:
        nonlocal anchor, lateral
        # Check the *previous* validation before drawing the next on-policy
        # batch. Never swap a policy after its rollout or replace final scores.
        interval = completed // cfg.eval_interval_steps
        if completed and completed % cfg.eval_interval_steps == 0:
            current = rows[interval]
            if meta["selected_validation"] == interval:
                anchor = copy.deepcopy((algo.policy.state_dict(), algo.state_dict()))
                torch.save(anchor[1], folder / "best_optimizer.pt")
                if (
                    protect_pin
                    and current["both_endpoints_safe"] >= 0.90 * args.eval_envs
                    and current["pad_wall_scenes"] == 0
                ):
                    lateral = _LateralTrust(algo.policy, interval)
                elif lateral is not None and args.pin_drift_recovery:
                    lateral = _restored_trust(algo.policy, interval, current)
            elif anchor is not None and completed >= args.steps // 2:
                best = rows[meta["selected_validation"]]
                if regress(current, best):
                    algo.policy.load_state_dict(anchor[0])
                    algo.load_state_dict(copy.deepcopy(anchor[1]))
                    if protect_pin and args.pin_drift_recovery:
                        lateral = _restored_trust(
                            algo.policy, meta["selected_validation"], best
                        )
                    meta["rollbacks"].append(
                        dict(after=interval, to=meta["selected_validation"])
                    )
                    _put(folder / "rollbacks.json", dict(events=meta["rollbacks"]))
        factor = _ppo_decay(completed / args.steps)
        rate = max(1e-5, cfg.ppo_max_lr * factor * 0.5 ** len(meta["rollbacks"]))
        algo.cfg.maximum_learning_rate = rate
        algo.cfg.desired_kl = cfg.ppo_desired_kl * (0.5 + 0.5 * factor)
        for group in algo.optimizer.param_groups:
            group["lr"] = min(group["lr"], rate)

    def ppo_after_batch(completed: int, metrics: dict[str, float]) -> None:
        if not all(math.isfinite(float(x)) for x in metrics.values()):
            raise FloatingPointError(f"Nonfinite PPO update at {completed}")
        with (folder / "updates.jsonl").open("a") as stream:
            print(json.dumps(dict(steps=completed, **metrics)), file=stream)

    def before_update(index, trainer):
        nonlocal anchor
        if factorial:
            completed = (index - 1) * cfg.horizon * args.num_envs
            interval, remainder = divmod(completed, cfg.eval_interval_steps)
            if interval and remainder == 0:
                pause()
                if meta["selected_validation"] == interval:
                    anchor = copy.deepcopy(
                        (
                            trainer.policy.state_dict(),
                            trainer.algorithm.optimizer.state_dict(),
                            trainer.observation_normalizer.state_dict(),
                        )
                    )
                elif anchor is not None and completed >= args.steps // 2:
                    best = rows[meta["selected_validation"]]
                    if regress(rows[interval], best):
                        _restore_apg_anchor(trainer, anchor)
                        meta["rollbacks"].append(
                            dict(after=interval, to=meta["selected_validation"])
                        )
                        _put(folder / "rollbacks.json", dict(events=meta["rollbacks"]))
                resume()
            # Record an actual update and its optimizer state in each eighth.
            # Never load evaluation scenarios into the training environment.
            if remainder or interval >= args.intervals:
                return
        elif index not in (1, 32, 64, 96, 128, 192, 240):
            return
        pause()
        # Save exactly the state before collecting this batch. The observation
        # normalizer is flushed at the preceding update boundary.
        torch.save(
            dict(
                index=index,
                actor=trainer.policy.state_dict(),
                optimizer=trainer.algorithm.optimizer.state_dict(),
                norm=trainer.observation_normalizer.state_dict(),
                state=train.capture_checkpoint_state(),
                cpu_rng=torch.random.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state(),
                numpy_rng=np.random.get_state(),
            ),
            folder / f"before{index}.pt",
        )
        resume()

    def extend(steps, policy):
        nonlocal last_under
        if time_limit is not None:
            pause()
            if duration <= time_limit:
                # Persist the last in-budget policy including its PPO normalizer.
                # The optimizer, adaptive LR and collector are never reset.
                save(policy, None, "equal_time", steps)
                last_under = (steps, duration)
                resume()
                return True
            if last_under is None:
                raise RuntimeError("PPO sample budget already exceeded reference time")
            comparisons["equal_time"] = dict(
                steps=last_under[0],
                train_seconds=last_under[1],
                target=time_limit,
                first_over=duration,
            )
            _put(folder / "equal_time.json", comparisons["equal_time"])
            resume()
            return False
        if not pending:
            return False
        pause()
        if train.interactions != steps:
            raise RuntimeError("Incorrect extension counter")
        at_checkpoint = None
        for key, (unit, budget) in list(pending.items()):
            if (duration if unit == "seconds" else steps) >= budget:
                save(policy, None, key, steps)
                if at_checkpoint is None:
                    r = assess(policy, None, key, HELD_OUT)
                    at_checkpoint = (key, r.copy())
                else:
                    source, metrics = at_checkpoint
                    (folder / f"{key}.npz").write_bytes(
                        (folder / f"{source}.npz").read_bytes()
                    )
                    r = metrics.copy()
                r.update(steps=steps, train_seconds=duration, unit=unit, target=budget)
                comparisons[key] = r
                del pending[key]
                _put(folder / f"{key}.json", r)
                print("MATCH", key, r["strict"], steps, round(duration, 2), flush=True)
        resume()
        return bool(pending)

    def record_gradients(metrics):
        keys = ("grad_norm", "skipped_update", "objective", "learning_rate")
        record = {
            k: float(v) if np.isfinite(v) else None
            for k, v in metrics.items()
            if k in keys or k.startswith("action_adjoint_")
        }
        if getattr(train, "study_trace", None) is not None:
            record.update(train.study_trace.finish(train.interactions, record))
        with (folder / "gradients.jsonl").open("a") as f:
            print(json.dumps(dict(steps=train.interactions, **record)), file=f)

    torch.cuda.reset_peak_memory_stats()
    runner.run_benchmark(
        lambda n, prec, sd: train if sd == args.seed else ev,
        cfg,
        evaluation_callback=evaluate,
        auxiliary_update=after_update,
        ppo_before_batch=ppo_before_batch if timed_ppo else None,
        ppo_after_batch=ppo_after_batch if timed_ppo else None,
        ppo_project=project_pin if protect_pin else None,
        gradient_callback=record_gradients if revised else None,
        before_update=(
            before_update
            if method == "apg"
            and not args.fixed_updates
            and (factorial or (args.variant == "r13" and _threaded(args)))
            else None
        ),
        stop_at_steps=args.steps // 4 if args.screen else None,
        ppo_continue=extend if args.match else None,
    )
    if args.screen:
        if (
            len(rows) != args.intervals // 4 + 1
            or rows[-1]["steps"] != args.steps // 4
            or len({r["sha"] for r in rows}) != 1
        ):
            raise RuntimeError("Incomplete quarter-budget validation")
        _put(
            folder / "screen.json",
            dict(**meta, at_step=train.interactions, validations=rows),
        )
        return
    if (
        pending
        or len(rows) != args.intervals + 1
        or len({r["sha"] for r in rows}) != 1
        or meta["test"]["sha"] == rows[0]["sha"]
    ):
        raise RuntimeError("Evaluation failed coverage checks")
    if args.gear_release:
        meta["release_batches"] = train.release_batches
        if train.release_metrics:
            values = torch.stack(train.release_metrics).cpu().numpy()
            np.savez_compressed(
                folder / "release.npz",
                mask=values[..., 0],
                cost=values[..., 1],
                peak_n=values[..., 2],
            )
            meta["release_worlds"] = int(values[..., 0].sum())
    _put(
        folder / "complete.json",
        dict(
            **meta,
            validations=rows,
            matched=comparisons,
            wall_seconds=time.perf_counter() - started,
        ),
    )
    print("DONE", method, meta["test"]["strict"], flush=True)


def _restored_trust(
    policy: torch.nn.Module, index: int, best: dict[str, int]
) -> _LateralTrust | None:
    """Anchor only a clean, genuinely successful policy restored after regression."""
    if best["pad_wall_scenes"] or not best["both_endpoints_safe"]:
        return None
    return _LateralTrust(policy, index)


def _paired_assembly(
    task: str,
    count: int,
    seed: int,
    steps: int,
    *,
    refinement: bool = False,
    guarded: bool = False,
    timed: bool = False,
    coordinated: bool = False,
    nut_brake: str = "off",
    study_control: str | None = None,
    seat_width_um: float = 25.0,
) -> CADAssembly | PandaPin:
    """Build the same physical model for all methods, with held-out nominal evaluation."""
    if study_control is not None and (
        not coordinated or task not in ("pin", "forge_nut") or nut_brake != "off"
    ):
        raise ValueError("Choose one coordinated controller without a brake override")
    if coordinated and not timed:
        raise ValueError("Coordinated tasks require the timed protocol")
    if timed and not guarded:
        raise ValueError("Timed tasks require guarded evaluation")
    if guarded and (task not in ("pin", "forge_nut") or not refinement):
        raise ValueError("Guarded training requires the refined pin or FORGE nut task")
    if task == "pin":
        from .tasks.p0_pin import P0Pin

        return P0Pin(
            count,
            seed=seed,
            refinement=refinement,
            clearance=guarded,
            timed=timed,
            coordinated=coordinated,
            study_control=study_control,
            stratified=bool(study_control and steps),
            curriculum_steps=steps // 2 if guarded else 0,
            friction_scales=(1.0, 0.8, 0.9, 1.1) if steps else (1.0,),
        )
    if task in ("nut", "forge_nut"):
        from .tasks.p0_nut import P0Nut

        return P0Nut(
            task,
            count,
            seed=seed,
            refinement=refinement,
            persistence=guarded,
            timed=timed,
            coordinated=coordinated,
            nut_brake=nut_brake,
            study_control=study_control,
            seat_width_um=seat_width_um,
            condition="mixed" if steps else "plain",
            curriculum_steps=steps,
        )
    if task in ("automate", "disassemble"):
        if refinement:
            from .tasks.refined_automate import RefinedAutoMate

            return RefinedAutoMate(task, count, seed=seed, curriculum_steps=steps)
        from .tasks.p0_automate import P0AutoMate

        return P0AutoMate(task, count, seed=seed, curriculum_steps=steps)
    raise ValueError(f"Unsupported assembly task {task}")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Validate the experiment before allocating a simulator or output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task",
        required=True,
        choices=["panda", "openarm", *INSERTIONS, *LIFT_VARIANTS, *ASSEMBLY_TASKS],
    )
    parser.add_argument(
        "--method",
        required=True,
        choices=["apg", "shac", "ppo", "state", "force", *ABLATIONS],
    )
    parser.add_argument(
        "--variant",
        default="original",
        choices=[
            "original",
            "revised",
            "r9",
            "r10",
            "r10_control",
            "r11",
            "r12",
            "r13",
            "r14",
            "paired_assembly",
            "refined_assembly",
            "guarded_assembly",
            "timed_assembly",
            "coordinated_assembly",
            "baseline",
            "control",
            "reward",
            "single",
            "history",
        ],
    )
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--eval-envs", type=int, default=256)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--intervals", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--match", action="store_true")
    parser.add_argument(
        "--screen",
        action="store_true",
        help="Stop at the quarter-budget validation without testing the actor",
    )
    parser.add_argument("--controller", choices=["c0", "c1"])
    parser.add_argument(
        "--gear-brake",
        action="store_true",
        help="Enable the R14 gear braking reward and C0 travel limiter, with a fresh paired test set",
    )
    parser.add_argument(
        "--gear-impulse",
        action="store_true",
        help="Train through the gear hold with integrated impulse, contact duration and release gap costs",
    )
    parser.add_argument(
        "--gear-credit",
        action="store_true",
        help="Use the paired 32-step gear study with predicted preload and terminal clearance",
    )
    parser.add_argument(
        "--gear-release",
        action="store_true",
        help="Train with the continuous hold clock and 100 ms of free release",
    )
    parser.add_argument(
        "--gear-transfer",
        action="store_true",
        help="Balance held impulse and the transfer of support at release",
    )
    parser.add_argument(
        "--gear-seat",
        action="store_true",
        help="Blend gear approach and hold with near-seat sensing and brief preload",
    )
    parser.add_argument(
        "--gear-stable",
        action="store_true",
        help="Keep load observation gradients and refine 25–50 ms of training release",
    )
    parser.add_argument(
        "--gear-feedback",
        action="store_true",
        help="Use low-gain seating feedback and guard only unusually large APG adjoints",
    )
    parser.add_argument(
        "--nut-brake",
        choices=("off", "rates", "stop", "relief", "damped"),
        default="off",
        help="Late nut rate limits. Relief and damped modes allow active axial withdrawal.",
    )
    parser.add_argument(
        "--pin-drift-recovery",
        action="store_true",
        help="Also anchor lateral drift after restoring a clean pin PPO validation best.",
    )
    parser.add_argument(
        "--study-control",
        choices=("c0", "c1"),
        help="Paired control study. C0 uses a basic servo and C1 freezes the enhanced controller.",
    )
    parser.add_argument(
        "--seat-width-um", type=float, choices=(7.0, 25.0, 50.0), default=25.0
    )
    parser.add_argument("--study-bptt", type=int, choices=(16, 32, 64))
    parser.add_argument("--seat-study", choices=("original", "compensated"))
    parser.add_argument(
        "--fixed-updates",
        action="store_true",
        help="Do not restore an earlier APG checkpoint in paired controller comparisons.",
    )
    args = parser.parse_args(argv)
    if args.fixed_updates and args.method not in ("apg", "shac"):
        parser.error("--fixed-updates is for APG and SHAC.")

    if args.seat_study and (
        args.task != "forge_nut" or not args.study_control or args.seed != 11
    ):
        parser.error("--seat-study requires FORGE nut C0/C1 and seed 11")
    if args.study_control and (
        args.variant != "coordinated_assembly"
        or args.task not in ("forge_nut", "pin")
        or args.nut_brake != "off"
        or args.method not in ("apg", "shac", "ppo")
    ):
        parser.error(
            "--study-control requires coordinated_assembly without a brake override"
        )
    if args.study_bptt and (
        not args.study_control
        or args.method not in ("apg", "shac")
        or _study_horizon(args) % args.study_bptt
    ):
        parser.error(
            "--study-bptt must divide the differentiable control study update horizon"
        )
    if args.seat_width_um != 25.0 and (
        not args.study_control or args.task != "forge_nut"
    ):
        parser.error("--seat-width-um applies only to the paired FORGE nut study")
    if args.nut_brake != "off" and (
        args.variant != "coordinated_assembly" or args.task != "forge_nut"
    ):
        parser.error("--nut-brake requires coordinated_assembly and forge_nut")
    if args.pin_drift_recovery and (
        args.variant != "coordinated_assembly"
        or args.task != "pin"
        or args.method != "ppo"
    ):
        parser.error("--pin-drift-recovery requires coordinated_assembly and pin PPO")
    if args.gear_feedback and not args.gear_seat:
        parser.error("--gear-feedback requires --gear-seat")
    if args.gear_seat and not args.gear_stable:
        parser.error("--gear-seat requires --gear-stable")
    if args.gear_stable and not args.gear_transfer:
        parser.error("--gear-stable requires --gear-transfer")
    if args.gear_transfer and not args.gear_release:
        parser.error("--gear-transfer requires --gear-release")
    if args.gear_release and not args.gear_credit:
        parser.error("--gear-release requires --gear-credit")
    if args.gear_credit and not args.gear_impulse:
        parser.error("--gear-credit requires --gear-impulse")
    if args.gear_impulse and not args.gear_brake:
        parser.error("--gear-impulse requires --gear-brake")
    if args.gear_brake and (args.variant != "r14" or args.task != "forge_gear"):
        parser.error("--gear-brake requires R14 forge_gear")
    if args.variant == "r14":
        if (
            args.controller is None
            or args.task not in ("forge_gear", "forge_nut", "pin")
            or not (
                args.method in ("apg", "shac", "ppo")
                or (args.task == "forge_gear" and args.method == "no_load")
            )
        ):
            parser.error(
                "R14 needs a controller, a supported task and its matching method"
            )
    elif args.controller is not None or args.method == "no_load":
        parser.error("Controller selection and load-only ablation require R14")
    if args.method == "direct" and args.variant != "r13":
        parser.error("Direct gradients require the R13 threaded setup")
    if args.variant == "r13":
        if args.task not in ("nut", "forge_nut", "cable", "forge_gear", "nist", "pin"):
            parser.error("No R13 setup for this task")
        if args.method not in ("apg", "shac", "ppo", "direct") or (
            not _threaded(args)
            and (args.method not in ("apg", "shac", "ppo") or args.match)
        ):
            parser.error(
                "R13 ablations and time matching are defined for threaded tasks only"
            )
        if _threaded(args) and args.num_envs % 2:
            parser.error("Matched perturbations require an even training batch")
    if args.variant in ("r11", "r12"):
        if args.task not in ("nut", "forge_nut") or args.method not in (
            "apg",
            "shac",
            "ppo",
            "no_force",
            "no_wrench",
            "short",
        ):
            parser.error(
                "R11/R12 require threaded assembly with APG, SHAC, PPO, or a supported ablation"
            )
    horizon = _study_horizon(args)
    if min(
        args.steps, args.num_envs, args.eval_envs, args.intervals
    ) <= 0 or args.steps % (horizon * args.num_envs * args.intervals):
        parser.error("Each validation interval must contain whole updates")
    if args.match and args.method != "ppo":
        parser.error("Only plain PPO can be extended")
    if args.screen and (args.variant == "original" or args.intervals % 4 or args.match):
        parser.error(
            "Screening requires a revised study and a quarter-budget validation"
        )
    if args.variant in ("r9", "r10", "r10_control", "r11", "r12") and args.task not in (
        "nut",
        "forge_nut",
        "cable",
        *RGB,
    ):
        parser.error("R9 covers threaded assembly and deformable lift only")
    if args.variant in ("r10", "r10_control"):
        allowed = ("cable", "cable_camera")
        if args.variant == "r10":
            allowed += ("nut", "forge_nut")
        if args.task not in allowed:
            parser.error("R10 covers cable control and threaded assembly only")
    if args.method == "state_short" and args.variant != "r9":
        parser.error("state_short requires r9")
    if args.method in ABLATIONS and args.variant not in (
        "revised",
        "r9",
        "r10",
        "r10_control",
        "r11",
        "r12",
        "r13",
        "r14",
        "paired_assembly",
        "refined_assembly",
        "guarded_assembly",
        "timed_assembly",
        "coordinated_assembly",
    ):
        parser.error("Gradient ablations require the complete revised task")
    if args.variant in (
        "paired_assembly",
        "refined_assembly",
        "guarded_assembly",
        "timed_assembly",
        "coordinated_assembly",
    ):
        if (
            args.task not in (*CAD, "pin")
            or (
                args.variant
                in ("guarded_assembly", "timed_assembly", "coordinated_assembly")
                and args.task not in ("pin", "forge_nut")
            )
            or args.method not in ("apg", "shac", "ppo")
            or args.match
        ):
            parser.error(
                "Paired assembly needs an assembly or pin task, APG, SHAC or PPO, and equal samples."
            )
        if _threaded(args) and args.num_envs % 2:
            parser.error("Perturbation training uses an even batch size.")
    if args.variant not in (
        "original",
        "r13",
        "r14",
        "paired_assembly",
        "refined_assembly",
        "guarded_assembly",
        "timed_assembly",
        "coordinated_assembly",
    ):
        if (
            args.task not in (*CAD, *RGB, "cable")
            or args.method in ("state", "force")
            or args.match
        ):
            parser.error("Revised studies require a supported APG, SHAC or PPO task")
        if args.variant in ("single", "history") and args.task not in RGB:
            parser.error("Image comparisons require RGB tasks")
        if args.variant in ("baseline", "control", "reward") and args.task not in CAD:
            parser.error("Control comparisons require assembly tasks")
    elif (
        args.variant == "original"
        and args.task in (*LIFT_VARIANTS, *ASSEMBLY_TASKS, "forge_pin")
        and (args.match or args.method not in {"apg", "shac", "ppo"})
    ):
        parser.error("Extended tasks support paired APG, SHAC and PPO only")
    return args


def main() -> None:
    """Run a paired manipulation trial with optional gradient or task ablations."""
    args = _parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    folder = args.out / f"{args.task}_{args.method}_{args.seed}"
    folder.mkdir(exist_ok=False, parents=True)
    if args.variant in (
        "paired_assembly",
        "refined_assembly",
        "guarded_assembly",
        "timed_assembly",
        "coordinated_assembly",
    ):
        refinement = args.variant != "paired_assembly"
        guarded = args.variant in (
            "guarded_assembly",
            "timed_assembly",
            "coordinated_assembly",
        )
        train = _paired_assembly(
            args.task,
            args.num_envs,
            args.seed,
            args.steps,
            refinement=refinement,
            guarded=guarded,
            timed=args.variant in ("timed_assembly", "coordinated_assembly"),
            coordinated=args.variant == "coordinated_assembly",
            nut_brake=args.nut_brake,
            study_control=args.study_control,
            seat_width_um=args.seat_width_um,
        )
        ev = _paired_assembly(
            args.task,
            args.eval_envs,
            args.seed,
            0,
            refinement=refinement,
            guarded=guarded,
            timed=args.variant in ("timed_assembly", "coordinated_assembly"),
            coordinated=args.variant == "coordinated_assembly",
            nut_brake=args.nut_brake,
            study_control=args.study_control,
            seat_width_um=args.seat_width_um,
        )
    elif args.variant == "r14":
        from .tasks.precision_assembly import precision_pair

        train, ev = precision_pair(
            args.task,
            args.num_envs,
            args.eval_envs,
            args.seed,
            args.controller,
            brake=args.gear_brake,
            impulse=args.gear_impulse,
            credit=args.gear_credit,
            release=args.gear_release,
            transfer=args.gear_transfer,
            stable=args.gear_stable,
            seat=args.gear_seat,
            soft_feedback=args.gear_feedback,
        )
        if args.method == "no_load":
            train.load_gradient = False
    elif args.task in (*ASSEMBLY_TASKS, *LIFT_VARIANTS):
        model = CADAssembly if args.task in ASSEMBLY_TASKS else MaterialLift
        if args.variant == "r13" and _threaded(args):
            train = PerturbedAssembly(
                args.task, args.num_envs, seed=args.seed, curriculum_steps=args.steps
            )
        else:
            train = model(
                args.task,
                args.num_envs,
                seed=args.seed,
                curriculum_steps=args.steps,
                variant=args.variant,
            )
        train.direct_only = args.method == "direct"
        train.wrench_grad = args.method != "no_wrench"
        train.force_grad = args.method not in ("no_force", "state_short")
        ev = model(
            args.task,
            args.eval_envs,
            variant="r12" if isinstance(train, PerturbedAssembly) else args.variant,
        )
    elif args.variant == "r13" and args.task == "pin":
        train = StudyPin(
            args.num_envs,
            seed=args.seed,
            variant="r13",
            friction_scales=(1.0, 0.8, 0.9, 1.1),
        )
        ev = StudyPin(args.eval_envs, variant="r13")
    elif args.task in INSERTIONS:
        train = INSERTIONS[args.task](args.num_envs, seed=args.seed)
        ev = INSERTIONS[args.task](args.eval_envs)
    else:
        train = StudyLift(
            args.task, args.num_envs, seed=args.seed, curriculum_steps=args.steps
        )
        ev = StudyLift(args.task, args.eval_envs)
    try:
        for env in (train, ev):
            _order_contacts(env)
        if args.variant in (
            "r9",
            "r10",
            "r10_control",
            "r11",
            "r12",
            "r13",
        ) and isinstance(train, MaterialLift):
            bank_dir = os.getenv("STUDY_BANKS")
            if bank_dir:
                train._load_curriculum(Path(bank_dir), args.seed)
            else:
                train.prepare_curriculum(args.seed)
            _put(folder / "curriculum.json", train.curriculum_info)
        _run(args, train, ev, folder)
    finally:
        train.close()
        ev.close()


if __name__ == "__main__":
    main()
