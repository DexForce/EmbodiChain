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

"""Paired two-arm reach pilot with synthetic calibration and two wrist cameras.

Run: python -m scripts.benchmark.robotics.calibrated_arms --trials 30 --device cpu
"""

from __future__ import annotations

import argparse
import platform
import time
from pathlib import Path

import numpy as np
import psutil
import torch

from embodichain.data import get_data_path
from embodichain.lab.calibration.profile import CalibrationProfile
from embodichain.lab.calibration.session import CalibrationSession
from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import RobotCfg
from embodichain.lab.sim.sensors import CameraCfg

_MODES = ("off", "nominal", "joint_gaussian")
_ARMS = ("west", "east")
_FOCAL = 244.0
_DT = 1 / 120
_FLIP = np.diag([1.0, -1.0, -1.0, 1.0])
_TCP = np.diag([-1.0, -1.0, 1.0, 1.0])
_TCP[2, 3] = 0.143


def _build(sim: SimulationManager, device: torch.device) -> CalibrationSession:
    """Configure independent roots, 32 correlated parameters and 12 camera residuals."""
    arms = []
    for name, sign in zip(_ARMS, (-1, 1), strict=True):
        mount = _FLIP.copy()
        mount[:3, 3] = [-0.08, 0.0, 0.04]
        camera = CameraCfg(
            uid=name + "_cam",
            width=320,
            height=240,
            intrinsics=(_FOCAL, _FOCAL, 160.0, 120.0),
            extrinsics=CameraCfg.ExtrinsicsCfg(
                parent="link6", pos=tuple(mount[:3, 3]), quat=(0.0, 0.0, 0.0, 1.0)
            ),
        )
        location = (0.0, sign * 0.36, 0.8)
        sim.add_robot(
            RobotCfg(
                uid=name,
                fpath=get_data_path("CobotMagicArm/CobotMagicWithGripperV100.urdf"),
                init_pos=location,
                init_qpos=[-0.3, 1.0, -1.2, 0.0, 0.6, 0.0, 0.05, 0.05],
                control_parts={
                    "arm": [f"joint{i}" for i in range(1, 7)],
                    "eef": ["joint7", "joint8"],
                },
                enable_sensor=True,
                sensors=[camera],
            )
        )
        base = np.eye(4)
        base[:3, 3] = location
        base[0, 3] = sign * 0.002
        mount[1, 3] = sign * 0.001
        arms.append(
            dict(
                arm_id=name,
                robot_uid=name,
                part="arm",
                base_link="arm_base",
                base=base.tolist(),
                joint_names=[f"joint{i}" for i in range(2, 6)],
                zero=[0.003 * sign, -0.002, 0.0, 0.001],
                camera=dict(
                    uid=camera.uid,
                    parent="link6",
                    mount_cv=mount.tolist(),
                    cov_b=(np.eye(6) * 2.5e-7).tolist(),
                ),
            )
        )
    sim.prepare()
    for name in _ARMS:
        sim.get_robot(name).reset()
        sim.get_sensor(name + "_cam").reset()
    sim.sync_render_state()
    cov = np.eye(32) * 1e-6
    cov[3, 19] = cov[19, 3] = 0.7e-6
    profile = CalibrationProfile(
        dict(
            schema="embodichain.calibration/1",
            units=["m", "rad"],
            source="synthetic",
            arms=arms,
            posterior=dict(kind="gaussian", shift=[0.0] * 32, cov_theta=cov.tolist()),
        ),
        device=device,
    )
    return CalibrationSession(sim, profile)


def _poses(session: CalibrationSession) -> tuple[np.ndarray, np.ndarray]:
    """Measure TCP and optical poses in the arena after updating parent transforms."""
    session.sim.sync_render_state()
    wrists = [
        session.robots[k].get_link_pose("link6", to_matrix=True)[0] for k in _ARMS
    ]
    cameras = [session.cameras[k + "_cam"].get_arena_pose(True)[0] for k in _ARMS]
    poses = torch.stack(wrists + cameras).cpu().numpy().astype(np.float64)
    return poses[:2] @ _TCP, poses[2:] @ _FLIP


def _place(session: CalibrationSession, encoder: torch.Tensor) -> None:
    """Initialize the two arms at the same encoder coordinates under each model."""
    session.command(encoder)
    for robot in session.robots.values():
        q = robot.get_qpos(target=True).clone()
        robot.set_state(qpos=q, target_qpos=q, clear_dynamics=True)


def _errors(
    reference: tuple[np.ndarray, np.ndarray], actual: tuple[np.ndarray, np.ndarray]
) -> list[float]:
    """Compare the reach with exact nominal FK and two virtual nine-point grids."""
    target, cameras = reference
    tcp, observed = actual
    offsets = np.linalg.norm(tcp[:, :3, 3] - target[:, :3, 3], axis=-1) * 1000
    relative = np.linalg.inv(tcp[0]) @ tcp[1]
    expected = np.linalg.inv(target[0]) @ target[1]
    delta = np.linalg.inv(expected) @ relative
    angle = np.degrees(np.arccos(np.clip((np.trace(delta[:3, :3]) - 1) / 2, -1, 1)))
    grid = np.array(
        [[x, y, 0.45, 1.0] for x in (-0.04, 0.0, 0.04) for y in (-0.04, 0.0, 0.04)]
    ).T
    points = np.linalg.inv(observed) @ cameras @ grid
    if np.any(points[:, 2] <= 0):
        raise ValueError("Virtual grid behind wrist camera")
    pixels = _FOCAL * (points[:, :2] / points[:, 2:3] - grid[:2] / grid[2])
    rms = np.sqrt(np.mean(np.sum(pixels**2, axis=1), axis=1))
    return [*offsets, np.linalg.norm(delta[:3, 3]) * 1000, angle, *rms]


def _sync(device: torch.device) -> None:
    """Wait for all Torch work on the selected device."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _memory(session: CalibrationSession, mode: str) -> tuple[float, ...]:
    """Measure retained RSS and Torch CUDA allocations for a separate warm reset."""
    device = session.profile.device
    process = psutil.Process()
    _sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        start = torch.cuda.memory_allocated(device)
    rss = process.memory_info().rss
    session.reset(distribution=mode)
    _sync(device)
    cpu = (process.memory_info().rss - rss) / 2**20
    if device.type == "cpu":
        return (cpu,)
    peak = torch.cuda.max_memory_allocated(device)
    return (
        cpu,
        (torch.cuda.memory_allocated(device) - start) / 2**20,
        peak / 2**20,
        (peak - start) / 2**20,
    )


def _measure(session: CalibrationSession, trials: int, seed: int) -> dict[str, dict]:
    """Rotate execution order and replay each frozen encoder path in all modes."""
    device = session.profile.device
    results = {}
    for mode in _MODES:
        session.reset(distribution=mode)
        results[mode] = dict(
            memory=_memory(session, mode), times=[], errors=[], rejected=0
        )
    session.reseed()
    session.reset(distribution="off")
    center = session.pack({k: r.get_qpos() for k, r in session.robots.items()})
    rng = np.random.default_rng(seed)
    for trial in range(trials):
        path = center + center.new_tensor(rng.uniform(-0.045, 0.045, size=(2, 1, 12)))
        start, goal = path.unbind()
        commands = torch.lerp(
            start, goal, torch.linspace(1 / 6, 1, 6, device=device)[:, None, None]
        )
        session.reset(distribution="nominal")
        _place(session, goal)
        target = _poses(session)
        order = trial % len(_MODES)
        for mode in _MODES[order:] + _MODES[:order]:
            row = results[mode]
            _sync(device)
            t0 = time.perf_counter()
            try:
                session.reset(distribution=mode, seed=seed)
            except ValueError as exc:
                if "outside physical joint limits" not in str(exc):
                    raise
                row["rejected"] += 1
                continue
            _sync(device)
            row["times"].append((time.perf_counter() - t0) * 1000)
            _place(session, start)
            for command in commands:
                session.command(command)
                session.sim.update(step=4, render_final_step=False)
            session.sim.update(step=60, render_final_step=False)
            row["errors"].append(_errors(target, _poses(session)))
    return results


def _report(
    results: dict[str, dict], device: torch.device, trials: int, seed: int
) -> str:
    """Summarize paired target tracking, calibration reset cost and memory scope."""
    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else "N/A"
    lines = [
        "# Two independent arms · paired reach pilot",
        "",
        f"{platform.platform()} · {platform.machine()} · Python {platform.python_version()} · PyTorch {torch.__version__} · NumPy {np.__version__} · {device} · {gpu} · {torch.get_num_threads()} CPU threads.",
        "",
        "Calibration uses float64 geometry with float32 simulator state and commands. Each paired path has shape [6, 1, 12].",
        "",
        f"Seed {seed}, {trials} paired trials, one arena, two six-axis CobotMagicArm instances with independent roots. "
        "Each trial uses identical start and end encoder positions across modes, uniformly within ±0.045 rad of the initial configuration. "
        "Each arm follows six linear waypoints at 30 Hz and holds for 0.5 s at 120 Hz physics. Execution order rotates each trial.",
        "",
        "The synthetic nominal model shifts bases by ±2 mm in x and camera mounts by ±1 mm in y and applies constant joint offsets. "
        "Joint sampling uses a 32-dimensional Gaussian with 1 mm or 1 mrad standard deviations, x translation correlation 0.7, plus two independent 6D wrist residuals with half that standard deviation. "
        "The target is exact nominal forward kinematics at the requested final encoder positions. Measured poses include tracking error. "
        "This synthetic pilot does not evaluate a learned policy, grasp success or real hardware.",
        "",
        "## Time & Memory",
        "",
        "Wall time covers a complete CalibrationSession.reset including a batched state snapshot, validation, writes and readback. "
        "Startup, motion, camera image acquisition and metrics are excluded. Two warm resets per mode precede the trials. "
        "CUDA runs synchronize before and after timing. CPU runs use synchronous physics and pose readback. "
        "Separate second warm reset measures retained RSS delta and Torch CUDA allocated delta, total peak and incremental peak in MiB. "
        "Native renderer allocations and CPU transient peaks are unmeasured. Existing scene buffers remain resident.",
        "",
        "| mode | cost_time_ms (median) | p95_ms | cpu_delta_mb | gpu_delta_mb | peak_gpu_mb | incremental_peak_mb |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    metrics = []
    ranking = []
    for mode, row in results.items():
        times = row["times"]
        memory = [f"{v:.3f}" for v in row["memory"]]
        memory.extend(["N/A"] * (4 - len(memory)))
        latency = (
            [f"{value:.3f}" for value in np.percentile(times, [50, 95])]
            if times
            else ["N/A"] * 2
        )
        lines.append("| " + " | ".join([mode, *latency, *memory]) + " |")
        errors = np.asarray(row["errors"]).reshape(-1, 6)
        count = int(np.sum((errors[:, :2].max(axis=1) <= 5) & (errors[:, 3] <= 1)))
        means = (
            [f"{v:.3f}" for v in errors.mean(axis=0)] if len(errors) else ["N/A"] * 6
        )
        rate = f"{count/trials:.1%}"
        metrics.append(
            "| "
            + " | ".join([mode, rate, f"{row['rejected']/trials:.1%}", *means])
            + " |"
        )
        ranking.append((mode, count))
    lines.extend(
        [
            "",
            "## Success & Other Metrics",
            "",
            "Success requires both TCPs within 5 mm and relative orientation within 1° of the target. "
            "Rejected joint-limit samples count as failures. Errors are means over accepted trials. "
            "Reprojection uses a virtual 3 × 3 point grid at 0.45 m for each nominal wrist, fixed in the arena for that trial. "
            "Pixel RMS is geometric and excludes image detection noise.",
            "",
            "| mode | success_rate | rejection_rate | west TCP mm | east TCP mm | relative mm | relative deg | west RMS px | east RMS px |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            *metrics,
            "",
            "## Leaderboard",
            "",
            "Ranked by this reach criterion only. The nominal configuration defines the reference and has an inherent advantage.",
            "",
            "| rank | mode | successes | success_rate |",
            "|---:|---|---:|---:|",
        ]
    )
    for rank, (mode, count) in enumerate(
        sorted(ranking, key=lambda item: -item[1]), start=1
    ):
        lines.append(f"| {rank} | {mode} | {count}/{trials} | {count/trials:.1%} |")
    return "\n".join(lines) + "\n"


def run_all_benchmarks() -> None:
    """Run the three distributions and write one Markdown report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/benchmarks/calibrated_arms.md")
    )
    args = parser.parse_args()
    device = torch.device(args.device)
    if args.trials < 1 or args.seed < 0 or device.type not in ("cpu", "cuda"):
        parser.error(
            "Expected positive trials, nonnegative seed and CPU or CUDA device"
        )
    print(f"=== Paired calibration pilot on {device} ===")
    if device.type == "cuda" and (
        not torch.cuda.is_available()
        or (device.index or 0) >= torch.cuda.device_count()
    ):
        print("Skipped because the selected GPU is unavailable.")
        return
    sim = SimulationManager(
        SimulationManagerCfg(
            headless=True, device=str(device), num_envs=1, physics_dt=_DT
        )
    )
    try:
        session = _build(sim, device)
        results = _measure(session, args.trials, args.seed)
        report = _report(results, device, args.trials, args.seed)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
        print(f"=== Report saved to {args.output.resolve()} ===")
    finally:
        sim.destroy(exit_process=False)
        SimulationManager.flush_cleanup_queue()


if __name__ == "__main__":
    run_all_benchmarks()
