# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0
# ----------------------------------------------------------------------------
"""Replay implicit-PD substeps without a policy, reward, critic or backward pass."""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

from ..experiments.substeps import SPEED_LIMIT

__all__ = ["main"]


@contextmanager
def _resolution(model: Any, integrator: int, divisions: int) -> Iterator[None]:
    old = model.opt.integrator, model.opt.timestep
    try:
        model.opt.integrator = integrator
        model.opt.timestep = old[1] / divisions
        yield
    finally:
        model.opt.integrator, model.opt.timestep = old


def _native(
    model: Any,
    states: np.ndarray,
    ctrl: np.ndarray,
    *,
    divisions: int = 1,
    integrator: int | None = None,
    sequence: bool = False,
) -> dict[str, np.ndarray]:
    """Run native MuJoCo from saved states or from just the initial state."""
    import mujoco

    if divisions < 1:
        raise ValueError("Use at least one integration step.")
    data = mujoco.MjData(model)
    observed, contacts, warnings, limits, nonfinite = [], [], [], [], []
    if integrator is None:
        integrator = model.opt.integrator
    with _resolution(model, integrator, divisions):
        for i, (state, target) in enumerate(zip(states, ctrl, strict=True)):
            if i == 0 or not sequence:
                mujoco.mj_resetData(model, data)
                data.qpos[:] = state[: model.nq]
                data.qvel[:] = state[model.nq :]
            data.ctrl[:] = target
            peak = 0.0
            for _ in range(divisions):
                mujoco.mj_step(model, data)
                invalid = not (
                    np.isfinite(data.qvel).all() and np.isfinite(data.qpos).all()
                )
                peak = np.maximum(peak, np.abs(data.qvel[6:]).max())
                if invalid or (
                    sequence and (peak > SPEED_LIMIT or data.warning.number.any())
                ):
                    break
            observed.append(np.concatenate((data.qpos, data.qvel)))
            contacts.append(data.ncon)
            warnings.append(data.warning.number.copy())
            limits.append(peak)
            nonfinite.append(invalid)
            if sequence and (
                invalid or peak > SPEED_LIMIT or data.warning.number.any()
            ):
                break
    return dict(
        state=np.stack(observed),
        ncon=np.array(contacts),
        warnings=np.stack(warnings),
        peak=np.array(limits),
        nonfinite=np.asarray(nonfinite),
    )


def _controls(env: Any, action: np.ndarray) -> np.ndarray:
    import torch

    a = torch.as_tensor(action, device=env.device, dtype=torch.float32)
    return env._action_to_ctrl(a).detach().cpu().numpy()


def _check(env: Any, states: np.ndarray, action: np.ndarray) -> None:
    if env.nq != 7 + env.num_joints or env.nv != 6 + env.num_joints:
        raise ValueError("Expected a floating base and one coordinate per joint.")
    if env._diff_actuator is not None:
        raise ValueError("Substep replay requires an implicit-PD task.")
    if states.ndim != 2 or not len(states) or states.shape[1] != env.nq + env.nv:
        raise ValueError("Expected one MuJoCo position and velocity vector per row.")
    if action.shape != (len(states), env.num_joints):
        raise ValueError("Expected one policy action per input state.")
    if not np.isfinite(states).all() or not np.isfinite(action).all():
        raise ValueError("The recorded state and action must be finite.")
    if np.max(np.abs(action)) > float(env.spec.action_clip):
        raise ValueError("Use actions after clipping to the environment bounds.")


def _limit_targets(model: Any, ctrl: np.ndarray, position: np.ndarray) -> np.ndarray:
    """Bound position targets by the driven joint ranges, leaving other controls alone."""
    joints = model.actuator_trnid[position, 0]
    limited = model.jnt_limited[joints].astype(bool)
    selected = position[limited]
    low, high = model.jnt_range[joints[limited]].T
    result = ctrl.copy()
    result[:, selected] = np.clip(ctrl[:, selected], low, high)
    return result


def _forward(env: Any, states: np.ndarray, ctrl: np.ndarray) -> dict[str, np.ndarray]:
    """Run one open-loop suffix per input row, padding unused environments."""
    import torch

    n = len(states)
    if n > env.num_envs:
        raise ValueError("Provide at least one environment per recorded substep.")
    ix = torch.arange(env.num_envs, device=env.device) % n
    initial = torch.as_tensor(states, device=env.device, dtype=torch.float32)[ix]
    targets = torch.as_tensor(ctrl, device=env.device, dtype=torch.float32)
    x = initial
    length = torch.zeros_like(ix)
    peak = torch.zeros_like(ix, dtype=x.dtype)
    failed = torch.zeros_like(ix, dtype=torch.bool)
    active = ~failed
    output = {}
    with torch.no_grad():
        for offset in range(n):
            target = targets[(ix + offset).clamp_max(n - 1)]
            result, contact = env.functional_dynamics.step_mujoco(
                x, target, params=env._physics_params
            )
            if offset == 0:
                # The first output of every suffix is a matched single step.
                output["state"] = result[:n].cpu().numpy().copy()
                force = contact.normal_force.abs().sum(-1)
                output["contact"] = force[:n].cpu().numpy().copy()
                output["repeat_spread"] = (
                    (result - result[ix]).abs().amax(-1).cpu().numpy()
                )
                if contact.adjoint_valid is not None:
                    output["valid"] = contact.adjoint_valid[:n].cpu().numpy().copy()
            speed = result[:, env.nq + 6 :].abs().amax(-1)
            failed |= active & ~torch.isfinite(result).all(-1)
            peak = torch.where(active, torch.maximum(peak, speed), peak)
            length += active.long()
            active = active & ~failed & (peak <= SPEED_LIMIT) & (ix + offset + 1 < n)
            # Never feed an invalid or excessive state into a further substep.
            x = torch.where(active[:, None], result, initial)
    for key, value in (("length", length), ("peak", peak), ("nonfinite", failed)):
        output[key] = value[:n].cpu().numpy().copy()
    return output


def _replay(env: Any, states: np.ndarray, actions: np.ndarray) -> dict[str, Any]:
    import mujoco

    _check(env, states, actions)
    m = env.mj_model
    if not np.isclose(env.dt, m.opt.timestep, rtol=1e-7, atol=0):
        raise ValueError("Simulation and native model time steps differ.")
    out = dict(
        speed_limit=SPEED_LIMIT,
        dt=m.opt.timestep,
        nq=m.nq,
        nv=m.nv,
        nu=m.nu,
        integrator=int(m.opt.integrator),
        iterations=m.opt.iterations,
        version=mujoco.__version__,
        scale=float(env.spec.action_scale),
        solver=int(m.opt.solver),
    )

    def add(prefix: str, values: dict[str, np.ndarray]) -> None:
        out.update({f"{prefix}_{name}": value for name, value in values.items()})

    original = _controls(env, actions)
    position = env._pos_act_idx.cpu().numpy()
    for label, ctrl in (
        ("original", original),
        ("zero", _controls(env, actions * 0.0)),
        ("half", _controls(env, actions * 0.5)),
        ("fifth", _controls(env, actions * 0.2)),
        ("limited", _limit_targets(m, original, position)),
    ):
        out[label + "_ctrl"] = ctrl
        add(label + "_dex", _forward(env, states, ctrl))
        if label in ("zero", "original"):
            add(label + "_native", _native(m, states, ctrl))
        add(label + "_sequence", _native(m, states, ctrl, sequence=True))
        if label == "original":
            for mode, kw in (
                ("two", dict(divisions=2)),
                ("four", dict(divisions=4)),
                ("implicit", dict(integrator=mujoco.mjtIntegrator.mjINT_IMPLICIT)),
            ):
                add(mode, _native(m, states, ctrl, **kw))
                add(mode + "_sequence", _native(m, states, ctrl, sequence=True, **kw))
    return out


def _schema(env: Any) -> dict[str, Any]:
    m = env.mj_model
    return dict(
        joints=np.asarray(env.joint_names),
        qidx=env._act_qadr.cpu().numpy(),
        vidx=env._act_dadr.cpu().numpy(),
        q0=env._q_default.cpu().numpy(),
        qr=m.jnt_range,
        joint_limited=m.jnt_limited,
        position=env._pos_act_idx.cpu().numpy(),
        gear=m.actuator_gear[:, 0],
        k=m.actuator_gainprm[:, 0],
        bias=m.actuator_biasprm[:, :3],
        armature=m.dof_armature,
        ctrl_range=m.actuator_ctrlrange,
        ctrllimited=m.actuator_ctrllimited,
        force_range=m.actuator_forcerange,
        forcelimited=m.actuator_forcelimited,
        joint_force_range=m.jnt_actfrcrange,
        joint_forcelimited=m.jnt_actfrclimited,
        trnid=m.actuator_trnid,
    )


def main() -> None:
    """Replay recorded physical states and compare one-step and open-loop outcomes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=4096)
    args = parser.parse_args()
    if len({p.stem for p in args.inputs}) != len(args.inputs):
        parser.error("Use distinct input names.")
    if args.num_envs < 1:
        parser.error("Use a positive number of environments.")
    from ..envs.env import IsaacVelocityDiffEnv

    args.out.mkdir(parents=True, exist_ok=False)
    env = IsaacVelocityDiffEnv(
        args.task,
        num_envs=args.num_envs,
        precision_mode="fp32_refined",
        seed=37,
        enable_dr=False,
        enable_obs_noise=False,
        enable_push=False,
        enable_physics_dr=False,
        reward_mode="diff_smooth_v2",
        use_forward_cuda_graph=False,
    )
    try:
        for path in args.inputs:
            with np.load(path, allow_pickle=False) as data:
                if str(data["task"]) != args.task:
                    raise ValueError("Task mismatch.")
                if not np.isclose(float(data["dt"]), env.dt, rtol=1e-7, atol=0):
                    raise ValueError("Time step mismatch.")
                if "joints" in data and not np.array_equal(
                    data["joints"], env.joint_names
                ):
                    raise ValueError("Joint order mismatch.")
                states = data["state"].astype("f4")
                if "recorded" in data:
                    recorded = data["recorded"]
                    if recorded.shape != states.shape or not np.array_equal(
                        recorded[:-1], states[1:]
                    ):
                        raise ValueError(
                            "A reset or external force interrupts this sequence."
                        )
                actions = data["action"].astype("f4")
            out = _replay(env, states, actions)
            out.update(_schema(env))
            with (args.out / (path.stem + ".npz")).open("xb") as f:
                np.savez_compressed(
                    f, task=args.task, initial=states, action=actions, **out
                )
            print(
                args.task,
                path.stem,
                len(states),
                "substeps, peak joint speed from the first state",
                {
                    name: float(out[name + "_dex_peak"][0])
                    for name in ("original", "half", "fifth", "zero", "limited")
                },
            )
    finally:
        env.close()


if __name__ == "__main__":
    main()
