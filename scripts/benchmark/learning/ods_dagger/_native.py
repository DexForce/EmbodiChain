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

"""Fresh-process expert qualification and independent autonomous evaluation."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import time
import traceback
from typing import Any

import numpy as np
import torch

from ._factory import CAMERAS, ModelFactory, _encoder_id, make_environment, observations
from ._gpu import validate_visible_device
from ._protocol import digest, disk_gate, journal, read, write, verify_source

__all__ = ["main", "run"]


def _sha(value: torch.Tensor | np.ndarray) -> str:
    array = (
        value.detach().cpu().contiguous().numpy()
        if isinstance(value, torch.Tensor)
        else np.ascontiguousarray(value)
    )
    return hashlib.sha256(array.tobytes()).hexdigest()


def _tcp_pose(env: Any, qpos: torch.Tensor) -> torch.Tensor:
    arm_ids = env.robot.get_joint_ids("arm")
    solver = env.robot.get_solver("arm")
    arm_names = [env.robot.joint_names[index] for index in arm_ids]
    order = [arm_names.index(name) for name in solver.joint_names]
    return env.robot.compute_fk(qpos[:, arm_ids][:, order], name="arm", to_matrix=True)


def _measure(task: str, env: Any) -> dict[str, torch.Tensor]:
    """Capture independent native state before any reset or teacher advance."""
    names = ("blue", "red") if task == "stack" else ("cube",)
    objects = [env.sim.get_rigid_object(name) for name in names]
    poses = torch.stack([obj.get_local_pose(to_matrix=True) for obj in objects], 1)
    linear = torch.stack([obj.body_data.lin_vel for obj in objects], 1)
    angular = torch.stack([obj.body_data.ang_vel for obj in objects], 1)
    qpos, qvel = env.robot.get_qpos(), env.robot.get_qvel()
    tcp = _tcp_pose(env, qpos)
    fingers = qpos[:, env.robot.get_joint_ids("hand" if task == "stack" else "eef")]
    result = dict(
        qpos=qpos,
        qvel=qvel,
        object_poses=poses,
        object_linear_velocity=linear,
        object_angular_velocity=angular,
        tcp=tcp,
        fingers=fingers,
        elapsed=env.elapsed_steps,
    )
    if task == "stack":
        from embodichain.extensions.tasks.manipulation.stack_cube import (
            stack_cube_metrics,
        )

        metrics = stack_cube_metrics(
            poses[:, :, :3, 3], fingers, linear.norm(dim=-1), angular.norm(dim=-1)
        )
        result.update({"metric_" + key: value for key, value in metrics.items()})
        result["grasp_transform"] = torch.linalg.solve(tcp, poses[:, 1])
    else:
        from embodichain.lab.task_program.integrations.simulation.push_cube_feedback import (
            _push_cube_physical_state,
        )

        success, failure, metrics = _push_cube_physical_state(
            poses[:, 0], env.goal_pose
        )
        result.update({"metric_" + key: value for key, value in metrics.items()})
        result.update(
            metric_baseline_success=success,
            metric_failure=failure,
            goal_pose=env.goal_pose,
        )
    return {key: value.detach().clone() for key, value in result.items()}


def _initial(
    task: str, env: Any, obs: Any, state: dict[str, torch.Tensor]
) -> dict[str, Any]:
    visible = observations(task, env, obs)
    return {
        "qpos": _sha(state["qpos"]),
        "objects": _sha(state["object_poses"]),
        "rgb": {name: _sha(visible["images"][name]) for name in CAMERAS[task]},
        "goal": _sha(state["goal_pose"]) if "goal_pose" in state else None,
    }


class _Video:
    """Bound memory while retaining original acquisition frames for selected cases."""

    def __init__(self, path: Path, task: str, env: Any, obs: Any) -> None:
        self.process: subprocess.Popen | None = None
        self.error: str | None = None
        self.frames = 0
        if not shutil.which("ffmpeg"):
            self.error = "ffmpeg unavailable; physical trace retained"
            return
        frame = self.frame(task, env, obs)
        self.process = subprocess.Popen(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-n",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{frame.shape[1]}x{frame.shape[0]}",
                "-r",
                str(1 / env.step_dt),
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-crf",
                "20",
                "-preset",
                "fast",
                "-pix_fmt",
                "yuv420p",
                str(path),
            ],
            stdin=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    @staticmethod
    def frame(task: str, env: Any, obs: Any) -> np.ndarray:
        images = observations(task, env, obs)["images"]
        return np.concatenate(
            [images[name][0].cpu().numpy() for name in CAMERAS[task]], axis=1
        )

    def append(self, task: str, env: Any, obs: Any) -> None:
        if self.process is not None:
            try:
                self.process.stdin.write(self.frame(task, env, obs).tobytes())
                self.frames += 1
            except BrokenPipeError:
                self.error = "ffmpeg pipe closed; physical trace retained"
                self.close()

    def close(self) -> None:
        if self.process is not None:
            process, self.process = self.process, None
            try:
                process.stdin.close()
            except BrokenPipeError:
                pass
            error = process.stderr.read().decode(errors="replace")
            code = process.wait(timeout=60)
            if code:
                self.error = f"ffmpeg exit {code}: {error[-1000:]}"


def _disturb(
    action: torch.Tensor, env: Any, task: str, name: str, tick: int
) -> tuple[torch.Tensor, str]:
    """Apply actual controller substitutions, never change object poses or labels."""
    disturbed = action.clone()
    reason = "expert"
    hold = (name == "hold17" and (tick + 1) % 17 == 0) or (
        name == "hold_burst"
        and any(start <= tick < start + 20 for start in (40, 100, 180))
    )
    if hold:
        disturbed = env.robot.get_qpos().detach().clone().to(action)
        reason = name
    elif name == "gripper_burst" and any(
        start <= tick < start + 10 for start in (60, 120, 180)
    ):
        disturbed[:, env.robot.get_joint_ids("hand" if task == "stack" else "eef")] = (
            0.04
        )
        reason = name
    elif name == "joint_offset" and (tick + 1) % 17 == 0:
        joint_ids = env.robot.get_joint_ids("arm")
        index = joint_ids[0]
        limits = env.robot.get_qpos_limits(joint_ids=[index])
        disturbed[:, index] = (
            disturbed[:, index] + (0.03 if (tick // 17) % 2 else -0.03)
        ).clamp(limits[:, 0, 0], limits[:, 0, 1])
        reason = name
    return disturbed, reason


def _first(mask: np.ndarray, start: int = 0, consecutive: int = 1) -> int | None:
    for index in range(start, len(mask) - consecutive + 1):
        if bool(mask[index : index + consecutive].all()):
            return index + 1
    return None


def _summarize(
    task: str, arrays: dict[str, np.ndarray], controls: int
) -> dict[str, Any]:
    """Compute final, rather than ever-achieved, physical acceptance."""
    if not controls:
        return {"success": False, "baseline_success": False, "controls": 0}
    baseline = arrays["metric_baseline_success"][1:].astype(bool)
    dropped = arrays["metric_failure"][1:].astype(bool)
    result: dict[str, Any] = {
        "controls": controls,
        "baseline_success": bool(baseline[-1]),
        "first_baseline_success": _first(baseline),
        "dropped": bool(dropped.any()),
    }
    if task == "push":
        final_distance = float(arrays["metric_distance_to_goal"][-1])
        result.update(
            success=bool(baseline[-1]) and controls == 300,
            final_distance=final_distance if np.isfinite(final_distance) else None,
            time_to_success_control=_first(baseline),
        )
    else:
        stable = arrays["metric_stable_frame"][1:].astype(bool)
        positions = arrays["object_poses"][:, :, :3, 3]
        red = positions[1:, 1]
        tcp = arrays["tcp"][1:, :3, 3]
        aligned = (arrays["metric_xy_errors"][1:, 0] < 0.04) & (
            arrays["metric_height_errors"][1:, 0] < 0.005
        )
        predicates = {
            "approach": np.linalg.norm(tcp - red, axis=-1) < 0.04,
            "pickup": red[:, 2] - positions[0, 1, 2] > 0.035,
            "place": aligned,
            "release": aligned & arrays["metric_released"][1:].astype(bool),
        }
        first, start = {}, 0
        for key, value in predicates.items():
            hit = _first(value, start, 3)
            first[key] = hit
            start = controls if hit is None else hit - 1
        result.update(
            success=controls == 300 and bool(stable[-20:].all()) and len(stable) >= 20,
            first_stable_window=_first(stable, consecutive=20),
            first_control_of_three=first,
            pickup=first["pickup"] is not None,
            place=first["place"] is not None,
            release=first["release"] is not None,
            final_released=bool(arrays["metric_released"][-1]),
            failure_category="drop" if dropped.any() else "not_stable",
        )
        if result["success"]:
            result["failure_category"] = None
        elif result["dropped"]:
            result["failure_category"] = "drop"
        elif not result["pickup"]:
            result["failure_category"] = "no_pickup"
        elif not result["place"]:
            result["failure_category"] = "no_place"
        elif not result["release"]:
            result["failure_category"] = "no_release"
    finite = all(
        bool(np.isfinite(arrays[key]).all())
        for key in (
            "qpos",
            "qvel",
            "object_poses",
            "object_linear_velocity",
            "object_angular_velocity",
            "tcp",
            "actions",
        )
    )
    result["finite_motion"] = finite
    result["success"] &= finite
    if not finite:
        result["failure_category"] = "nonfinite_motion"
    return result


def _requests(path: Path | None, scenes: int, seed: int) -> list[dict[str, Any]]:
    if path is None:
        return [
            {"request_id": f"qualification-{seed + index}", "seed": seed + index}
            for index in range(scenes)
        ]
    payload = read(path)
    rows = (
        payload
        if isinstance(payload, list)
        else payload.get("requests", payload.get("scenes"))
    )
    if not isinstance(rows, list) or len(rows) < scenes:
        raise ValueError(
            "Manifest contains fewer requests than the explicit scene budget"
        )
    result = rows[:scenes]
    identities = [row["request_id"] for row in result]
    if len(set(identities)) != len(identities):
        raise ValueError("Duplicate scene identity in evaluation manifest")
    return result


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Execute exactly one task batch in this fresh process, preserving failures."""
    verify_source(args.root)
    from embodichain.lab.gym.envs.types import ControllerAction
    from embodichain.learning.il import (
        CollectionRequest,
        TaskProgramExpert,
        TaskProgramExpertCfg,
    )

    protocol = read(args.root / "protocol.json")
    admission = validate_visible_device(protocol)
    disk_gate(args.root)
    if args.mode == "evaluate" and (
        args.checkpoint is None or args.normalizer is None or args.disturbance != "none"
    ):
        raise ValueError(
            "Autonomous evaluation requires checkpoint/normalizer and no external disturbance"
        )
    output = (
        args.output
        or args.root
        / "native"
        / args.task
        / args.mode
        / args.disturbance
        / f"seed-{args.seed}"
    )
    output.mkdir(parents=True, exist_ok=False)
    requests = _requests(args.manifest, args.scenes, args.seed)
    receipt: dict[str, Any] = {
        "status": "running",
        "task": args.task,
        "mode": args.mode,
        "disturbance": args.disturbance,
        "seed": args.seed,
        "scenes": args.scenes,
        "gpu": admission,
        "checkpoint_sha256": digest(args.checkpoint) if args.checkpoint else None,
        "normalizer_sha256": digest(args.normalizer) if args.normalizer else None,
        "manifest_sha256": digest(args.manifest) if args.manifest else None,
        "query_purity_checks": 0,
        "attempted_queries": 0,
        "valid_labels": 0,
        "actual_substitutions": 0,
        "results": [],
        "unix_started": time.time(),
        "horizon": 300,
        "stable_window": 20,
        "video_selection": "first up to three requested scenes, before viewing",
    }
    write(output / "receipt.json", receipt)
    env, expert = None, None
    try:
        torch.manual_seed(args.seed)
        torch.set_float32_matmul_precision("highest")
        env = make_environment(args.task, seed=args.seed)
        # Native acceptance and all policy episodes cover the entire fixed horizon.
        env.cfg.ignore_terminations = True
        env._demo_no_auto_reset = env._replay_no_auto_reset = True
        ids = torch.tensor([0], dtype=torch.long, device=env.device)
        policy = model = None
        if args.checkpoint:
            if args.normalizer is None:
                raise ValueError(
                    "A checkpoint requires explicit bootstrap normalization"
                )
            reference = protocol.get("action_reference", "absolute")
            include_tcp_fk = bool(protocol.get("include_tcp_fk", False))
            two_view_mosaic = bool(
                protocol.get("two_view_mosaic", False) and len(CAMERAS[args.task]) == 2
            )
            _encoder_id(
                reference,
                include_tcp_fk=include_tcp_fk,
                two_view_mosaic=two_view_mosaic,
            )
            factory = ModelFactory(
                args.task,
                read(args.normalizer),
                action_reference=reference,
                include_tcp_fk=include_tcp_fk,
                two_view_mosaic=two_view_mosaic,
            )
            model = factory.model(pretrained=False)
            saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
            factory._validate_checkpoint(saved)
            if "learner" in saved:
                state = saved["learner"]["model"]
            elif "model" in saved:
                state = saved["model"]
            else:
                raise ValueError("Checkpoint must own an explicit learner/model state")
            model.load_state_dict(state, strict=True)
            policy = factory.policy(
                model.eval(),
                controller_device=env.device,
                controller_dtype=env.robot.get_qpos().dtype,
            )
        receipt["device_contract"] = dict(
            environment_device=str(env.device),
            joint_device=str(env.robot.get_qpos().device),
            joint_dtype=str(env.robot.get_qpos().dtype),
            model_parameter_devices=(
                []
                if model is None
                else sorted({str(p.device) for p in model.parameters()})
            ),
        )
        if args.mode == "expert":
            expert = TaskProgramExpert(env, TaskProgramExpertCfg(mode="feedback"))
            control_env = expert.environment
        else:
            control_env = env
        for index, request in enumerate(requests):
            disk_gate(args.root)
            scene = output / f"scene_{index:03d}"
            scene.mkdir()
            if args.task == "stack" and "objects" in request:
                env.event_manager.get_functor_cfg("requests").func.set_requests(
                    [request]
                )
            if expert:
                expert.begin_collection(
                    CollectionRequest(
                        index,
                        0,
                        1,
                        1.0 if policy is None else 0.0,
                        int(request["seed"]),
                    )
                )
            obs, _ = control_env.reset(
                seed=int(request["seed"]), options={"save_data": False}
            )
            if policy:
                policy.reset(ids)
            records = [_measure(args.task, env)]
            initial = _initial(args.task, env, obs, records[0])
            write(scene / "initial.json", {"request": request, "digests": initial})
            initial_inputs = observations(args.task, env, obs)
            np.savez_compressed(
                scene / "initial.npz",
                qpos=records[0]["qpos"].cpu().numpy(),
                objects=records[0]["object_poses"].cpu().numpy(),
                **{
                    f"rgb_{camera}": image.cpu().numpy()
                    for camera, image in initial_inputs["images"].items()
                },
            )
            actions, labels, sources, statuses, committed, command_poses = (
                [],
                [],
                [],
                [],
                [],
                [],
            )
            error = None
            failure_evidence = None
            first_action_contract = None
            action = target = None
            video = (
                _Video(scene / "native.mp4", args.task, env, obs)
                if index < args.videos
                else None
            )
            started = time.perf_counter()
            try:
                with torch.no_grad():
                    for tick in range(300):
                        if video:
                            video.append(args.task, env, obs)
                        if expert:
                            receipt["attempted_queries"] += 1
                            before = _measure(args.task, env)
                            label = expert.label(obs, ids)
                            repeated = expert.label(obs, ids)
                            after = _measure(args.task, env)
                            if not torch.equal(
                                label.actions, repeated.actions
                            ) or not torch.equal(label.valid, repeated.valid):
                                raise RuntimeError(
                                    "Repeated expert query changed its pending label"
                                )
                            for key in ("qpos", "object_poses", "elapsed"):
                                if not torch.equal(before[key], after[key]):
                                    raise RuntimeError(
                                        f"Expert query mutated native {key}"
                                    )
                            receipt["query_purity_checks"] += 1
                            label.validate(1)
                            receipt["valid_labels"] += 1
                            target = label.actions.clone()
                            labels.append(target[0].cpu().numpy())
                            if policy:
                                action = policy.act(
                                    observations(args.task, env, obs), ids
                                )
                                source = "student_probe"
                            else:
                                action, source = _disturb(
                                    target, env, args.task, args.disturbance, tick
                                )
                            substituted = not torch.equal(action, target)
                        else:
                            action = policy.act(observations(args.task, env, obs), ids)
                            source = "student"
                        if first_action_contract is None:
                            first_action_contract = dict(
                                action_device=str(action.device),
                                action_dtype=str(action.dtype),
                                target_device=(
                                    None if target is None else str(target.device)
                                ),
                                target_dtype=(
                                    None if target is None else str(target.dtype)
                                ),
                            )
                        if (
                            action.shape != env.robot.get_qpos().shape
                            or not torch.isfinite(action).all()
                        ):
                            raise RuntimeError(
                                "Nonfinite or incompatible full-joint action"
                            )
                        actions.append(action[0].detach().cpu().numpy())
                        command_poses.append(
                            _tcp_pose(env, action)[0].detach().cpu().numpy()
                        )
                        sources.append(source)
                        committed.append(False)
                        before_step = int(env.elapsed_steps[0])
                        obs, _, terminated, truncated, _ = control_env.step(
                            action if expert else ControllerAction(action)
                        )
                        if int(env.elapsed_steps[0]) != before_step + 1:
                            raise RuntimeError(
                                "Episode reset or wrong number of physical controller steps"
                            )
                        records.append(_measure(args.task, env))
                        committed[-1] = True
                        if expert:
                            receipt["actual_substitutions"] += int(substituted)
                            status = expert.status()
                            statuses.append(status)
                            if status["failure"]:
                                raise RuntimeError(
                                    f"Expert receipt failed: {status['failure']}"
                                )
                        if tick < 299 and (
                            bool(torch.as_tensor(terminated).any())
                            or bool(torch.as_tensor(truncated).any())
                        ):
                            raise RuntimeError(
                                "Native episode ended before the fixed 300-control horizon"
                            )
            except Exception as problem:
                error = f"{type(problem).__name__}: {problem}"
                failure_evidence = dict(
                    traceback=traceback.format_exc(),
                    environment_device=str(env.device),
                    joint_device=str(env.robot.get_qpos().device),
                    joint_dtype=str(env.robot.get_qpos().dtype),
                    action_device=None if action is None else str(action.device),
                    action_dtype=None if action is None else str(action.dtype),
                    target_device=None if target is None else str(target.device),
                    target_dtype=None if target is None else str(target.dtype),
                    model_parameter_devices=receipt["device_contract"][
                        "model_parameter_devices"
                    ],
                )
                write(scene / "failure.json", failure_evidence)
            finally:
                if video:
                    video.close()
                arrays = {
                    key: torch.stack(
                        [record[key][0].cpu() for record in records]
                    ).numpy()
                    for key in records[0]
                }
                arrays["actions"] = np.asarray(actions, dtype=np.float32).reshape(
                    -1, env.robot.get_qpos().shape[-1]
                )
                arrays["expert_labels"] = np.asarray(labels, dtype=np.float32).reshape(
                    -1, env.robot.get_qpos().shape[-1]
                )
                arrays["command_tcp"] = np.asarray(
                    command_poses, dtype=np.float32
                ).reshape(-1, 4, 4)
                arrays["control_source"] = np.asarray(sources, dtype="U24")
                arrays["controller_step_committed"] = np.asarray(committed, dtype=bool)
                np.savez_compressed(scene / "trace.npz", **arrays)
                result = _summarize(args.task, arrays, len(records) - 1)
                result.update(
                    request_id=request["request_id"],
                    scene_seed=int(request["seed"]),
                    error=error,
                    initial_digests=initial,
                    trace_sha256=digest(scene / "trace.npz"),
                    wall_seconds=time.perf_counter() - started,
                    video_frames=None if video is None else video.frames,
                    video_error=None if video is None else video.error,
                    first_action_contract=first_action_contract,
                    failure_evidence=failure_evidence,
                )
                if error:
                    result["success"] = False
                write(scene / "summary.json", result)
                if expert:
                    write(scene / "expert_status.json", statuses + [expert.status()])
                receipt["results"].append(result)
                write(output / "receipt.json", receipt)
                journal(output / "events.jsonl", result)
            if error:
                raise RuntimeError(f"{request['request_id']}: {error}")
        receipt.update(
            status="complete",
            success=sum(row["success"] for row in receipt["results"]),
            baseline_success=sum(row["baseline_success"] for row in receipt["results"]),
        )
    except Exception as problem:
        receipt.update(status="failed", failure=f"{type(problem).__name__}: {problem}")
        raise
    finally:
        receipt["unix_finished"] = time.time()
        receipt["wall_seconds"] = receipt["unix_finished"] - receipt["unix_started"]
        try:
            if env is not None:
                receipt["joint_names"] = list(env.robot.joint_names)
                receipt["control_dt"] = env.step_dt
                if expert is not None:
                    receipt["expert_id"] = expert.expert_id
                    expert.close()
                env.close()
        except Exception as problem:
            receipt["cleanup_error"] = f"{type(problem).__name__}: {problem}"
            receipt["status"] = "failed"
            raise
        finally:
            write(output / "receipt.json", receipt)
    return receipt


def main() -> None:
    """Run one bounded scene batch under the caller's GPU lease and display."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--task", choices=("push", "stack"), required=True)
    parser.add_argument("--mode", choices=("expert", "evaluate"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--scenes", type=int, default=50)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--normalizer", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--videos", type=int, default=3)
    parser.add_argument(
        "--disturbance",
        choices=("none", "hold17", "hold_burst", "gripper_burst", "joint_offset"),
        default="none",
    )
    args = parser.parse_args()
    if not 1 <= args.scenes <= 50 or not 0 <= args.videos <= 3:
        parser.error("Use 1–50 scenes per fresh process and at most three videos")
    os.environ.setdefault("EMBODICHAIN_SIM_EXIT_PROCESS", "0")
    run(args)


if __name__ == "__main__":
    main()
