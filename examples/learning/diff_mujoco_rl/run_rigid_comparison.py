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
"""Launch a seed-11 rigid manipulation comparison in the selected environment.

Invoke this file directly with Isaac Lab's Python for the PPO runs. Use the
EmbodiChain environment for APG and SHAC. No process imports both simulators.
"""

from __future__ import annotations

import argparse
from contextlib import chdir
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

__all__ = ["main"]

_ROOT = Path(__file__).resolve().parent
_TASKS = {
    "gear": "Factory-GearMesh-Direct",
    "forge_gear": "Forge-GearMesh-Direct",
    "ur10e_140": "Deploy-GearAssembly-UR10e-2F140",
    "ur10e_85": "Deploy-GearAssembly-UR10e-2F85",
    "rizon4s": "Deploy-GearAssembly-Rizon4s-Grav",
    "pin": "Factory-PegInsert-Direct",
    "forge_pin": "Forge-PegInsert-Direct",
    "nut": "Factory-NutThread-Direct",
    "forge_nut": "Forge-NutThread-Direct",
    "automate": "AutoMate-Assembly-Direct",
    "disassemble": "AutoMate-Disassembly-Direct",
    "nist": "Factory-Franka",
    "cube": "Lift-Cube-Franka",
    "openarm": "Lift-Cube-OpenArm",
    "sheet": "Lift-Cube-Franka",
}
_NIST = tuple(
    f"{name}_insert_{d}mm" for name in ("rod", "peg") for d in (4, 8, 12, 16)
) + ("nut_thread_m16",)
# Smallest multiple of both 4096 x 24 and 1024 x 512 above the old 2**22 steps.
_STEPS = 4_718_592
_METHODS = ("apg", "shac", "ppo_original", "ppo_adapted")


def _diff_command(task: str, method: str, out: Path) -> list[str]:
    sys.path.insert(0, str(_ROOT.parents[2]))
    from examples.learning.diff_mujoco_rl.reproduce import _train

    if method not in ("apg", "shac"):
        raise ValueError(method)
    if task == "cube":
        return [
            sys.executable,
            "-m",
            "examples.learning.diff_mujoco_rl.run_native_cable",
            "--cube-model",
            str(_ROOT / "configs/native_lift/panda_cube_firm_sat.xml"),
            "--cube-drive",
            "legacy_resolve",
            "--linear-actor",
            "--bounded-adjoint",
            "--seed",
            "11",
            "--method",
            method,
            "--steps",
            str(_STEPS),
            "--num-envs",
            "128",
            "--horizon",
            "16",
            "--segment-length",
            "8",
            "--out",
            str(out),
        ]
    label = task + ("_c0" if task in ("pin", "forge_nut") else "") + "_apg"
    record = json.loads((_ROOT / "seed11.json").read_text())[label]
    cmd, _ = _train(record, Path("."), out)
    cmd[cmd.index("--method") + 1] = method
    cmd[cmd.index("--steps") + 1] = str(_STEPS)
    cmd.append("--fixed-updates")
    return cmd


def _configure_sheet(env: Any) -> None:
    from isaaclab.sim.schemas import MassPropertiesCfg
    from isaaclab.sim.spawners.shapes import CuboidCfg
    from isaaclab_physx.sim.schemas import PhysxCollisionCfg

    obj = env.scene.object
    obj.spawn = CuboidCfg(
        size=(0.068, 0.042, 0.006),
        rigid_props=obj.spawn.rigid_props,
        collision_props=PhysxCollisionCfg(),
        mass_props=MassPropertiesCfg(mass=0.052),
    )
    # Only the object is replaced. Both PPO arms share the same resets.
    obj.init_state.pos = (0.5, 0.0, 0.003)


def _lab(
    task: str, method: str, part: str | None, out: Path, run: bool
) -> dict[str, Any]:
    from isaaclab.app import launch_simulation  # noqa: F401
    import isaaclab_tasks  # noqa: F401
    from isaaclab_tasks.utils import resolve_task_config
    import gymnasium as gym

    if version("isaaclab") != "3.0.0":
        raise ValueError("Comparison requires Isaac Lab 3.0.0")
    task_id = "IsaacContrib-" + _TASKS[task]
    if (task == "nist" and part not in _NIST) or (task != "nist" and part is not None):
        raise ValueError("Select a matching NIST preset only for NIST")
    options = [f"presets={part}"] if part else []
    use_rsl = "rsl_rl_cfg_entry_point" in gym.spec(task_id).kwargs
    backend = "rsl_rl" if use_rsl else "rl_games"
    entry = backend + "_cfg_entry_point"
    env, agent = resolve_task_config(task_id, entry, overrides=options)
    if __package__:
        from . import isaaclab_assembly_comparison as assembly
        from . import isaaclab_lift_comparison as lift
    else:
        import isaaclab_assembly_comparison as assembly
        import isaaclab_lift_comparison as lift

    def configure(cfg: Any) -> None:
        if task == "sheet":
            _configure_sheet(cfg)

    configure(env)
    horizon = (
        agent.num_steps_per_env
        if use_rsl
        else agent["params"]["config"]["horizon_length"]
    )
    # The native 4096-world NIST batch would consume one preset's budget
    # in 128 controls, before any world can finish a full 350-control episode.
    # Change parallelism equally for both PPO objectives.
    cap = 128 if part or task in ("ur10e_140", "ur10e_85", "rizon4s") else 512
    n = min(env.scene.num_envs, cap)
    budget = _STEPS // len(_NIST) if part else _STEPS
    iterations, remainder = divmod(budget, n * horizon)
    if remainder or iterations < 1:
        raise ValueError(f"Incompatible rollout size: {n} x {horizon}")
    args = [
        "--task",
        task_id,
        "--agent",
        entry,
        "--num_envs",
        str(n),
        "--max_iterations",
        str(iterations),
        "--seed",
        "11",
        "--device",
        "cuda:0",
        "--viz",
        "none",
        "--run_timestamp",
        "seed11",
        *options,
    ]
    report = dict(
        task=task,
        part=part,
        method=method,
        backend=backend,
        env=type(env).__name__,
        seed=11,
        worlds=n,
        steps=budget,
        horizon=horizon,
        argv=args,
    )
    report["matched_terms"] = json.loads(
        (_ROOT / "isaaclab_reward_map.json").read_text()
    )[task]
    if task == "cube":
        report["reward"] = (
            "FrankaCubeLiftEnvCfg (original and restored rewards coincide)"
        )
    elif method == "ppo_adapted":
        report["reward"] = "Matched terms from isaaclab_reward_map.json only"
    elif task == "sheet":
        report["reward"] = "FrankaCubeLiftEnvCfg on a custom 68 x 42 x 6 mm plate"
    elif task == "disassemble":
        report["reward"] = "DisassemblyEnv (zero reward)"
    else:
        report["reward"] = "registered Isaac Lab reward"
    if use_rsl:
        from isaaclab_rl.entrypoints.backends import train_rsl_rl as train
    else:
        from isaaclab_rl.entrypoints.backends import train_rl_games as train
    if not run:
        return report
    out.mkdir(parents=True, exist_ok=False)
    (out / "job.json").write_text(json.dumps(report, indent=2))
    # Keep the official trainer and its own logging. It resolves its task again
    # after parsing argv, so never reuse a config with stale CLI overrides.
    original = train.resolve_task_config

    def resolve(name: str, key: str) -> tuple[Any, Any]:
        cfg, params = original(name, key)
        if name != task_id or key != entry:
            raise RuntimeError("Unexpected task or trainer")
        configure(cfg)
        return cfg, params

    create = train.create_isaaclab_env

    def make_environment(*args: Any, **kwargs: Any) -> Any:
        wrapped = create(*args, **kwargs)
        try:
            if task in ("openarm", "sheet") and method == "ppo_adapted":
                lift.install_reward(wrapped.unwrapped, task == "sheet")
            elif method == "ppo_adapted" and task != "cube":
                assembly.install_reward(wrapped.unwrapped, task)
        except Exception:
            wrapped.close()
            raise
        return wrapped

    train.create_isaaclab_env = make_environment
    train.resolve_task_config = resolve
    try:
        with chdir(out):
            train.run(args)
    finally:
        train.resolve_task_config = original
        train.create_isaaclab_env = create
    return report


def main() -> None:
    """Validate one job by default. Launch it only on explicit request."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=_TASKS)
    parser.add_argument("method", choices=_METHODS)
    parser.add_argument("--part", choices=_NIST)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--run", action="store_true")
    a = parser.parse_args()
    out = a.out.resolve() / a.task / a.method / (a.part or "seed11")
    if a.run and (
        not os.environ.get("CUDA_VISIBLE_DEVICES")
        or "," in os.environ["CUDA_VISIBLE_DEVICES"]
    ):
        parser.error("Select exactly one GPU for this job")
    if a.method.startswith("ppo_"):
        result = _lab(a.task, a.method, a.part, out, a.run)
    else:
        if a.part:
            parser.error("The differentiable NIST task uses a mixed batch.")
        cmd = _diff_command(a.task, a.method, out)
        result = dict(task=a.task, method=a.method, steps=_STEPS, argv=cmd)
        if a.run:
            out.mkdir(parents=True, exist_ok=False)
            (out / "job.json").write_text(json.dumps(result, indent=2))
            subprocess.run(cmd, cwd=_ROOT.parents[2], check=True)
            if a.task == "forge_gear":
                checkpoint = out / f"forge_gear_{a.method}_11" / "final.pt"
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "examples.learning.diff_mujoco_rl.evaluate_gear_release",
                        str(checkpoint),
                        "--out",
                        str(out / "release"),
                        "--refine-release",
                    ],
                    cwd=_ROOT.parents[2],
                    check=True,
                )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
