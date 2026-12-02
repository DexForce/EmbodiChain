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
"""Evaluate a frozen ACT checkpoint on synchronized native Panda StackCube scenes."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path

import torch
import yaml

from ._policy import (
    CAMS,
    EPISODE_STEPS,
    HORIZON,
    SIDE,
    Transform,
    init,
    load,
    new_policy,
    save,
    sha,
)
from ._stages import summarize
from ._study_gpu import validate_visible_device

__all__ = ["main"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "stats", "manifest", "panda-urdf", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--query-period", type=int, default=1)
    parser.add_argument("--num-envs", type=int, default=10)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    validate_visible_device(load(args.protocol))
    os.environ.setdefault("EMBODICHAIN_SIM_EXIT_PROCESS", "0")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    requests = load(args.manifest)["requests"]
    if args.limit is not None:
        requests = requests[: args.limit]
    if not requests or args.num_envs < 1 or not 1 <= args.query_period <= HORIZON:
        parser.error(
            "Expected scenes, a positive batch size and query period within the action chunk"
        )
    ids = [r["request_id"] for r in requests]
    if len(ids) != len(set(ids)):
        parser.error("Duplicate request IDs")
    from embodichain.lab.gym.envs import EmbodiedEnv
    from embodichain.lab.gym.utils.gym_utils import config_to_cfg, get_manager_modules
    from embodichain.lab.gym.utils.registration import (
        discover_task_packages,
        execute_init_hooks,
    )

    init(611201)
    torch.set_float32_matmul_precision("highest")
    discover_task_packages()
    execute_init_hooks()
    path = Path(__file__).with_name("task.yaml")
    task = yaml.safe_load(path.read_bytes())
    if task["max_episode_steps"] != EPISODE_STEPS:
        raise ValueError("Evaluation horizon disagrees with the ACT time input.")
    task["robot"]["fpath"] = str(args.panda_urdf.resolve(strict=True))
    cfg = config_to_cfg(
        task,
        manager_modules=[*get_manager_modules(), __package__ + "._terms"],
        source_path=str(path),
    )
    cfg.num_envs = min(args.num_envs, len(requests))
    cfg.seed = 0
    cfg.ignore_terminations = True
    cfg.sim_cfg.device = "cuda:0"
    cfg.sim_cfg.gpu_id = 0
    cfg.filter_dataset_saving = True
    metadata = args.checkpoint.parent / "checkpoint.json"
    weight_hash = sha(args.checkpoint)
    stats_hash = sha(args.stats)
    if metadata.exists():
        saved = load(metadata)
        if (
            saved["sha256"] != weight_hash
            or saved.get("stats_sha256", saved.get("norm_sha256")) != stats_hash
        ):
            raise ValueError(
                "Checkpoint weights or normalization differ from the training receipt"
            )
    policy = new_policy()
    policy.load_state_dict(
        torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    )
    policy.eval()
    transform = Transform(args.stats)
    args.output.mkdir(parents=True, exist_ok=False)
    env = EmbodiedEnv(cfg)
    env._replay_no_auto_reset = True
    # Match the two source buffer-attachment captures before the first reset.
    for _ in range(2):
        env.get_obs()
    counts = {}
    results = []
    try:
        for start in range(0, len(requests), cfg.num_envs):
            group = requests[start : start + cfg.num_envs]
            padded = group + [group[-1]] * (cfg.num_envs - len(group))
            env.event_manager.get_functor_cfg("requests").func.set_requests(padded)
            obs, _ = env.reset(seed=int(group[0]["seed"]))
            trace = []
            action_trace = []
            arm_term = env.unwrapped.action_manager.get_term("arm")
            red_object = env.unwrapped.sim.get_rigid_object("red")
            with torch.no_grad():
                for tick in range(EPISODE_STEPS):
                    offset = tick % args.query_period
                    if offset == 0:
                        frames = []
                        for camera in CAMS:
                            image = obs["sensor"][camera]["color"][..., :3]
                            if image.is_floating_point():
                                image = (
                                    image * 255 if image.max() <= 1 else image
                                ).clamp(0, 255)
                            frames.append(image.to(torch.uint8))
                        state = obs["robot"]["eef_state"]
                        if tick == 0:
                            initial = {
                                name: hashlib.sha256(
                                    value.contiguous().cpu().numpy().tobytes()
                                ).hexdigest()
                                for name, value in zip(
                                    ("front", "wrist", "state"),
                                    [*frames, state],
                                    strict=True,
                                )
                            }
                            save(
                                args.output / f"initial_{start}.json",
                                dict(
                                    request_ids=[q["request_id"] for q in group],
                                    digests=initial,
                                ),
                            )
                        # Keep inference precision independent of the simulator's DLS calculations.
                        torch.set_float32_matmul_precision("high")
                        inputs = transform.inputs(
                            frames, state, state.new_full((cfg.num_envs,), tick)
                        )
                        actions = (
                            policy.predict_action_chunk(inputs)
                            * transform.std["actions"]
                            + transform.mean["actions"]
                        )
                        for block, bound in [(slice(0, 3), 0.048), (slice(3, 6), 0.24)]:
                            part = actions[..., block]
                            actions[..., block] = part * (
                                bound / part.norm(dim=-1, keepdim=True).clamp_min(bound)
                            )
                        torch.set_float32_matmul_precision("highest")
                        if not actions.isfinite().all():
                            raise ValueError("Nonfinite action chunk")
                    pre_tcp = arm_term._compute_pose(
                        env.unwrapped.robot.get_qpos()
                    ).clone()
                    issued = actions[:, offset].contiguous()
                    obs, _, _, _, info = env.step(issued)
                    post_tcp = arm_term._compute_pose(
                        env.unwrapped.robot.get_qpos()
                    ).clone()
                    held = red_object.get_local_pose(to_matrix=True).clone()
                    action_trace.append(
                        torch.cat(
                            (
                                issued,
                                pre_tcp.flatten(1),
                                arm_term._target_pose.flatten(1),
                                post_tcp.flatten(1),
                                held.flatten(1),
                                torch.linalg.solve(post_tcp, held).flatten(1),
                            ),
                            dim=1,
                        )[: len(group)].cpu()
                    )
                    m = info["task_outcome"]["conditions"]["success.stacked"]["metrics"]
                    trace.append(
                        torch.cat(
                            (
                                m["positions"].flatten(1),
                                obs["robot"]["eef_state"],
                                m["xy_errors"],
                                m["height_errors"],
                                m["released"][:, None],
                                m["stable_frame"][:, None],
                                m["stable_success"][:, None],
                            ),
                            dim=1,
                        )[: len(group)].clone()
                    )
            trace = torch.stack(trace).cpu()
            torch.save(trace, args.output / f"trace_{start}.pt")
            packed_actions = torch.stack(action_trace)
            if not torch.allclose(
                packed_actions[..., 38], torch.ones_like(packed_actions[..., 38])
            ):
                raise ValueError("A final action target was reset before recording")
            target_error = (
                (
                    packed_actions[..., [26, 30, 34]]
                    - packed_actions[..., [10, 14, 18]]
                    - 0.5 * packed_actions[..., :3]
                )
                .abs()
                .max()
            )
            if float(target_error) >= 2e-6:
                raise ValueError("Recorded target differs from issued request")
            mismatch = (packed_actions[..., [58, 62, 66]] - trace[..., 3:6]).abs().max()
            if float(mismatch) >= 1e-6:
                raise ValueError(
                    "Physical action trace differs from native step metrics"
                )
            torch.save(packed_actions, args.output / f"actions_{start}.pt")
            panel = summarize(trace)
            for k, v in panel["counts"].items():
                counts[k] = counts.get(k, 0) + v
            for i, r in enumerate(group):
                results.append(
                    dict(
                        request_id=r["request_id"],
                        final_stable=panel["final_stable"][i],
                        first_control={
                            k: v[i] for k, v in panel["first_control_of_three"].items()
                        },
                    )
                )
        counts["final_stable"] = sum(row["final_stable"] for row in results)
        save(
            args.output / "score.json",
            dict(
                counts=counts,
                records=results,
                scenes=len(results),
                checkpoint_sha256=weight_hash,
                stats_sha256=stats_hash,
                manifest_sha256=sha(args.manifest),
                query_period=args.query_period,
                camera_input_side=SIDE,
                task_sha256=sha(path),
                controls_per_scene=EPISODE_STEPS,
                fixed_horizon_no_auto_reset=True,
            ),
        )
        print(counts, flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
